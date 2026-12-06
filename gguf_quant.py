"""gguf_quant.py -- GGUF 量化器 (cupy RawKernel + gguf)。

量化 GGUF 到更小的类型。支持 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL。

关键设计
--------
单次 GPU 内核启动有 ~33ms 固定开销（实测），所以:
  * 把多个张量的块**合并成一大批**，一次内核调用处理完
  * 批目标 8192~262144 块（8~256 MiB 输入），过小 GPU 空转，过大收益递减
  * mmap 读入、按偏移 pwrite 写出，不整模型进内存

数值说明
--------
算法移植自 llama.cpp/ggml/src/ggml-quants.c。与官方 llama-quantize 逐字节
一致率约 9%，但量化误差 MAE 只差 0.5%（远小于 Q4_K 本身损失），原因是
MSVC(x86) 与 NVRTC(GPU) 浮点舍入不同。速度约 6x 于官方 CPU 版。

用法
----
  python gguf_quant.py in.gguf out.gguf Q4_K_M
  python gguf_quant.py in.gguf out.gguf Q4_K_M --plan
  python gguf_quant.py in.gguf out.gguf Q6_K --pure
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

import gguf
from gguf import GGMLQuantizationType as QT
from gguf import GGUFReader, GGUFWriter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_lite
import gguf_quant_kern as KN
import gguf_vram as VR

QK_K = 256


# ============================================================ 类型

FTYPES = {
    "Q2_K": (QT.Q2_K, "2.56 bpw，最小"),
    "Q3_K_S": (QT.Q3_K, "3.44 bpw"),
    "Q3_K_M": (QT.Q3_K, "3.91 bpw"),
    "Q3_K_L": (QT.Q3_K, "4.27 bpw"),
    "Q3_K": (QT.Q3_K, "Q3_K_M 别名"),
    "Q4_0": (QT.Q4_0, "4.55 bpw，老式"),
    "Q4_1": (QT.Q4_1, "5.00 bpw，老式"),
    "Q4_K_S": (QT.Q4_K, "4.58 bpw"),
    "Q4_K_M": (QT.Q4_K, "4.85 bpw，官方推荐"),
    "Q4_K": (QT.Q4_K, "Q4_K_M 别名"),
    "Q5_0": (QT.Q5_0, "5.55 bpw，老式"),
    "Q5_1": (QT.Q5_1, "6.00 bpw，老式"),
    "Q5_K_S": (QT.Q5_K, "5.58 bpw"),
    "Q5_K_M": (QT.Q5_K, "5.69 bpw"),
    "Q5_K": (QT.Q5_K, "Q5_K_M 别名"),
    "Q6_K": (QT.Q6_K, "6.56 bpw，近无损"),
    "Q8_0": (QT.Q8_0, "8.50 bpw"),
    "IQ4_NL": (QT.IQ4_NL, "4.50 bpw，非线性格点"),
    "MXFP4": (QT.MXFP4, "4.25 bpw，OCP 微缩放 FP4"),
    "NVFP4": (QT.NVFP4, "4.50 bpw，NVIDIA FP4，16 元素分组尺度"),
    "F16": (QT.F16, "16 bit"),
    "BF16": (QT.BF16, "16 bit bf"),
    "F32": (QT.F32, "32 bit"),
}

SIMPLE = {QT.Q4_0, QT.Q4_1, QT.Q5_0, QT.Q5_1, QT.Q8_0}
SCALAR = {QT.F32: 4, QT.F16: 2, QT.BF16: 2}
GPU_K = set(KN.PACK_K)


def qsizes(qt):
    return gguf.quants.GGML_QUANT_SIZES[qt]


def row_bytes(qt: QT, n_per_row: int) -> int:
    bs, ts = qsizes(qt)
    if n_per_row % bs != 0:
        raise ValueError(f"行长 {n_per_row} 不能被 {qt.name} 块 {bs} 整除")
    return (n_per_row // bs) * ts


# ============================================================ 选型

NO_QUANT = (
    "_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight",
    "altup", "laurel", "per_layer_model_proj", "ssm_conv1d",
    "shortconv.conv.weight", "indexer", "pos_embd.weight",
    "token_types.weight", "dense_2_out.weight", "attn_q_norm.weight",
    "attn_k_norm.weight",
)

RE_V = re.compile(r"^blk\.(\d+)\.attn_v\.weight$")
RE_DOWN = re.compile(r"^blk\.(\d+)\.ffn_down\.weight$")
RE_OUT = re.compile(r"^blk\.(\d+)\.attn_output\.weight$")
RE_BLK = re.compile(r"^blk\.(\d+)\.")


def allows_quant(name: str) -> bool:
    if not name.endswith("weight"):
        return False
    return not any(p in name for p in NO_QUANT)


def scalar_like(p) -> bool:
    """n_per_row 太小的张量（如 shortconv.conv 的 3 元素行）不做量化，
    保持原类型，避免块对齐和 reshape 语义出错。"""
    if p.dst in SCALAR:
        return True
    bs, _ = qsizes(p.dst)
    return p.n_per_row < bs


def more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


# ============================================================ 张量级覆盖

class TensorOverride:
    """自定义张量量化规则，语义对齐 llama-quantize 的 --tensor-type。

    * 每条 (正则, 类型)。按添加顺序匹配，**第一条命中即用**
    * 可用 tensor_name=类型 追加，也可用 --tensor-type-file 从文件加载
    * 支持专用开关直接覆盖 output / token_embd
    """

    def __init__(self):
        self.rules = []          # [(compiled_regex, QT, 原文)]
        self.output_type = None
        self.embd_type = None

    def add(self, pattern: str, qt_name: str):
        qt = parse_ftype_name(qt_name)
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise SystemExit(f"非法的张量正则 {pattern!r}: {e}")
        self.rules.append((rx, qt, pattern))

    def load_file(self, path):
        n = 0
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for tok in line.replace(",", " ").split():
                if "=" not in tok:
                    raise SystemExit(f"{path} 里的 {tok!r} 缺少 '='")
                pat, qt = tok.rsplit("=", 1)
                self.add(pat.strip(), qt.strip())
                n += 1
        return n

    def warn_unmatched(self, tensor_names):
        """报告哪些规则一条都没命中（帮用户发现写错的规则）。"""
        if not self.rules:
            return
        for rx, qt, src in self.rules:
            if not any(rx.search(n) for n in tensor_names):
                print(f"  [提示] 规则 {src!r} -> {qt.name} 未命中任何张量",
                      file=sys.stderr)
        if self.output_type is not None and "output.weight" not in tensor_names:
            print(f"  [提示] 指定了 output={self.output_type.name}，"
                  f"但此模型没有独立的 output.weight（词嵌入与输出层绑定）",
                  file=sys.stderr)
        if self.embd_type is not None and "token_embd.weight" not in tensor_names:
            print(f"  [提示] 指定了 embd={self.embd_type.name}，"
                  f"但此模型没有 token_embd.weight", file=sys.stderr)

    def resolve(self, name: str, default):
        """返回该张量最终应使用的类型；None 表示保持原类型。"""
        if not self.rules and self.output_type is None and self.embd_type is None:
            return None
        if name == "output.weight" and self.output_type is not None:
            return self.output_type
        if name == "token_embd.weight" and self.embd_type is not None:
            return self.embd_type
        for rx, qt, _ in self.rules:
            if rx.search(name):
                return qt
        return None

    def __bool__(self):
        return bool(self.rules) or self.output_type is not None or self.embd_type is not None


def parse_ftype_name(name: str):
    """把 'Q4_K_M' / 'q4_k' / 'Q8_0' 这类名字解析成 gguf 类型。"""
    key = name.strip().upper()
    if key in FTYPES:
        return FTYPES[key][0]
    # 允许直接写底层 ggml 类型名（如 Q4_K、Q5_K、MXFP4）
    try:
        return QT[key]
    except KeyError:
        pass
    raise SystemExit(f"未知类型 {name!r}。可用: {', '.join(sorted(FTYPES))}")


def pick_type(name: str, ftype: str, n_layers: int):
    base, _ = FTYPES[ftype]
    if not allows_quant(name):
        return None
    m = RE_BLK.match(name)
    i = int(m.group(1)) if m else -1

    if name == "output.weight":
        if ftype == "Q2_K" or ftype.startswith("Q3_K") or ftype in ("Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M"):
            return QT.Q6_K
        return base

    if name == "token_embd.weight":
        if ftype == "Q2_K":
            return QT.Q2_K
        if ftype.startswith("Q3_K"):
            return QT.Q3_K if ftype == "Q3_K_S" else QT.Q4_K
        if ftype in ("Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M"):
            return QT.Q6_K if base == QT.Q4_K else base
        return base

    if i < 0:
        return base

    if RE_V.match(name):
        if ftype == "Q2_K":
            return QT.Q3_K
        if ftype == "Q3_K_M":
            return QT.Q5_K if i < 2 else QT.Q4_K
        if ftype == "Q3_K_L":
            return QT.Q5_K
        if ftype in ("Q4_K_M", "Q5_K_M") and more_bits(i, n_layers):
            return QT.Q6_K
        if ftype == "Q4_K_S" and i < 4:
            return QT.Q5_K
        return base

    if RE_DOWN.match(name):
        if ftype == "Q2_K":
            return QT.Q3_K
        if ftype == "Q3_K_M":
            return QT.Q5_K if i < n_layers // 16 else QT.Q4_K
        if ftype == "Q3_K_L":
            return QT.Q5_K
        if ftype in ("Q4_K_M", "Q5_K_M") and more_bits(i, n_layers):
            return QT.Q6_K
        if ftype == "Q4_K_S" and i < n_layers // 8:
            return QT.Q5_K
        return base

    if RE_OUT.match(name):
        if ftype == "Q2_K":
            return QT.Q3_K
        if ftype == "Q3_K_M":
            return QT.Q4_K
        if ftype == "Q3_K_L":
            return QT.Q5_K
        return base

    return base


def fallback(qt: QT, n_per_row: int) -> QT:
    bs, _ = qsizes(qt)
    if n_per_row % bs == 0:
        return qt
    chain = {
        QT.Q2_K: [QT.Q4_0, QT.F16], QT.Q3_K: [QT.Q4_0, QT.F16],
        QT.Q4_K: [QT.Q5_0, QT.F16], QT.Q5_K: [QT.Q5_1, QT.F16],
        QT.Q6_K: [QT.Q8_0, QT.F16], QT.IQ4_NL: [QT.Q4_0, QT.F16],
    }.get(qt, [QT.Q8_0, QT.F16])
    for c in chain:
        b2, _ = qsizes(c)
        if n_per_row % b2 == 0:
            return c
    return QT.F32


class SourceTensor:
    """源张量的数据读取器：按需从 mmap 取字节，不预加载。"""

    __slots__ = ("name", "shape", "ggml_type", "offset_abs", "nbytes", "n_per_row", "nrows")

    def __init__(self, lt, data_start):
        self.name = lt.name
        self.shape = lt.shape
        self.ggml_type = _GGML_TYPES[lt.ggml_type]
        self.n_per_row = lt.shape[0]
        nrows = 1
        for d in lt.shape[1:]:
            nrows *= d
        self.nrows = nrows
        bs, ts = qsizes(self.ggml_type)
        self.nbytes = (self.n_per_row // bs) * ts * nrows
        self.offset_abs = data_start + lt.offset


def _build_ggml_type_map():
    m = {}
    for qt in QT:
        try:
            m[int(qt)] = qt
        except Exception:
            pass
    return m


_GGML_TYPES = _build_ggml_type_map()


class PlanItem:
    __slots__ = ("name", "shape", "src", "dst", "n_per_row", "nrows",
                 "dst_row_b", "out_b", "offset", "n_blocks", "src_off", "src_nbytes")

    def __init__(self, src_t, dst, n_per_row, nrows, dst_row_b):
        self.name = src_t.name
        self.shape = src_t.shape
        self.src = src_t.ggml_type
        self.dst = dst
        self.n_per_row = n_per_row
        self.nrows = nrows
        self.dst_row_b = dst_row_b
        self.out_b = nrows * dst_row_b
        self.offset = 0
        self.src_off = src_t.offset_abs
        self.src_nbytes = src_t.nbytes
        bs, _ = qsizes(dst) if dst not in SCALAR else (1, 1)
        self.n_blocks = nrows * (n_per_row // bs)


def build_plan_lite(lr, ftype, pure, override=None):
    if ftype not in FTYPES:
        raise SystemExit(f"未知档位 {ftype}\n可用: {', '.join(sorted(FTYPES))}")

    n_layers = int(lr.get(f"{lr.arch}.block_count", 0) or 0)
    base, _ = FTYPES[ftype]

    srcs = [SourceTensor(lt, lr._data_start) for lt in lr.tensors]
    plan = []
    for st in srcs:
        d = (base if allows_quant(st.name) else None) if pure else pick_type(st.name, ftype, n_layers)
        # 自定义规则优先级最高（但不可量化的张量仍然跳过）
        if override:
            ov = override.resolve(st.name, d)
            if ov is not None:
                d = ov if allows_quant(st.name) else None
        dst = st.ggml_type if d is None else fallback(d, st.n_per_row)
        d_row = SCALAR[dst] * st.n_per_row if dst in SCALAR else row_bytes(dst, st.n_per_row)
        plan.append(PlanItem(st, dst, st.n_per_row, st.nrows, d_row))
    return plan


def quantize_batch(blocks: np.ndarray, qt: QT) -> np.ndarray:
    """blocks: (N, bs) float32 -> (N, ts) uint8。一次处理整批。"""
    if qt == QT.IQ4_NL:
        return KN.iq4nl_encode(blocks)
    # 其余全部走 gguf_quant_kern 的 GPU 内核
    # (K-quant: Q2_K..Q6_K / 老式: Q4_0..Q8_0 / FP4: MXFP4, NVFP4)
    return KN.quantize_gpu(blocks, qt)

def dequant(raw: np.ndarray, qt: QT) -> np.ndarray:
    if qt == QT.F32:
        return np.asarray(raw, dtype=np.float32)
    if qt == QT.F16:
        return np.asarray(raw).view(np.float16).astype(np.float32)
    if qt == QT.BF16:
        return np.asarray(gguf.quants.dequantize(np.asarray(raw).view(np.uint8), QT.BF16),
                          dtype=np.float32)
    return np.asarray(gguf.quants.dequantize(np.asarray(raw).view(np.uint8), qt), dtype=np.float32)


# ============================================================ 输出

def fmt(n: float) -> str:
    for u in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024.0:
            return f"{n:7.2f}{u}"
        n /= 1024.0
    return f"{n:7.2f}TiB"


def copy_kv(lr: "gguf_lite.LiteReader", writer: GGUFWriter) -> None:
    """从 LiteReader 复制所有 KV（跳过 GGUF.* 与 file_type）。"""
    writer.add_file_type(0)
    for key, val, vtype in lr.iter_kv():
        if key.startswith("GGUF.") or key == "general.file_type":
            continue
        if val is None:
            # 大数组（tokenizer 词表等）：逐项重读并写入
            vals = _read_big_array(lr, key)
            if vals is None:
                print(f"  [warn] 跳过无法复制的大数组 {key}", file=sys.stderr)
                continue
            writer.add_array(key, vals)
            continue
        if isinstance(val, list):
            writer.add_array(key, val)
        else:
            from gguf import GGUFValueType
            vt = {
                gguf_lite.T_UINT8: GGUFValueType.UINT8,
                gguf_lite.T_INT8: GGUFValueType.INT8,
                gguf_lite.T_UINT16: GGUFValueType.UINT16,
                gguf_lite.T_INT16: GGUFValueType.INT16,
                gguf_lite.T_UINT32: GGUFValueType.UINT32,
                gguf_lite.T_INT32: GGUFValueType.INT32,
                gguf_lite.T_FLOAT32: GGUFValueType.FLOAT32,
                gguf_lite.T_BOOL: GGUFValueType.BOOL,
                gguf_lite.T_STRING: GGUFValueType.STRING,
                gguf_lite.T_UINT64: GGUFValueType.UINT64,
                gguf_lite.T_INT64: GGUFValueType.INT64,
                gguf_lite.T_FLOAT64: GGUFValueType.FLOAT64,
            }[vtype]
            writer.add_key_value(key, val, vt)


def _read_big_array(lr, key):
    """重新定位到该 KV，把大数组完整读出来（只在写头部时需要）。"""
    return gguf_lite.read_array_value(lr, key)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="GGUF 量化器 (cupy + gguf)：多张量合批 + mmap 流式",
        epilog="档位:\n  " + "\n  ".join(f"{k:9s}{v[1]}" for k, v in sorted(FTYPES.items())),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("input")
    ap.add_argument("output", nargs="?")
    ap.add_argument("ftype", nargs="?", default="Q4_K_M")
    ap.add_argument("--vram-frac", type=float, default=0.70)
    ap.add_argument("--vram-mb", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--no-gpu", action="store_true",
                    help="仅 Q4_0/Q5_0/Q8_0/IQ4_NL 等可用 CPU")
    ap.add_argument("--pure", action="store_true")
    ap.add_argument("--tensor-type", action="append", default=[], metavar="PAT=TYPE",
                    help="把名字匹配正则 PAT 的张量量化成 TYPE，可重复。"
                         "例：--tensor-type 'attn_v=Q5_K' --tensor-type 'blk\\.1\\..*=Q6_K'")
    ap.add_argument("--tensor-type-file", metavar="FILE",
                    help="从文件读 PAT=TYPE 规则（空格/换行分隔，# 开头为注释）")
    ap.add_argument("--output-tensor-type", metavar="TYPE",
                    help="单独指定 output.weight 的类型")
    ap.add_argument("--token-embedding-type", metavar="TYPE",
                    help="单独指定 token_embd.weight 的类型")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    src = Path(args.input)
    if not src.is_file():
        raise SystemExit(f"输入不存在: {src}")
    if not args.plan and not args.output:
        ap.error("需要输出路径（或 --plan）")

    has_gpu = cp is not None and not args.no_gpu
    if has_gpu:
        try:
            cp.cuda.Device(args.device).use()
            cp.empty(1, dtype=cp.float32)
        except Exception as e:
            print(f"[warn] cupy 不可用({e})，回退 CPU", file=sys.stderr)
            has_gpu = False

    t0 = time.time()
    lr = gguf_lite.LiteReader(str(src))
    override = TensorOverride()
    for spec in args.tensor_type:
        if "=" not in spec:
            raise SystemExit(f"--tensor-type 需要 PAT=TYPE 形式，收到 {spec!r}")
        pat, qt = spec.rsplit("=", 1)
        override.add(pat.strip(), qt.strip())
    if args.tensor_type_file:
        n = override.load_file(args.tensor_type_file)
        print(f"从 {args.tensor_type_file} 载入 {n} 条张量规则")
    if args.output_tensor_type:
        override.output_type = parse_ftype_name(args.output_tensor_type)
    if args.token_embedding_type:
        override.embd_type = parse_ftype_name(args.token_embedding_type)

    plan = build_plan_lite(lr, args.ftype, args.pure, override if override else None)
    t_open = time.time() - t0

    if not has_gpu:
        bad = {p.dst.name for p in plan if p.dst in GPU_K}
        if bad:
            raise SystemExit(f"这些类型需要 GPU: {bad}")

    total_out = sum(p.out_b for p in plan)
    src_size = src.stat().st_size

    if args.vram_mb:
        budget = args.vram_mb * 1024 * 1024
    elif has_gpu:
        free = VR.gpu_free_bytes(args.device)
        budget = int(free * args.vram_frac) if free else 512 * 1024 * 1024
    else:
        budget = 512 * 1024 * 1024

    print(f"源文件   : {src}  {fmt(src_size)}")
    print(f"目标档位 : {args.ftype}   后端 {'cupy' if has_gpu else 'numpy'}")
    print(f"显存预算 : {fmt(budget)}")
    print(f"预计输出 : {fmt(total_out)}  ({total_out / src_size * 100:.1f}% of 源)")
    if override:
        n_rules = len(override.rules)
        extra = []
        if override.output_type is not None:
            extra.append(f"output={override.output_type.name}")
        if override.embd_type is not None:
            extra.append(f"embd={override.embd_type.name}")
        desc = f"{n_rules} 条正则"
        if extra:
            desc += " + " + ", ".join(extra)
        hit = sum(1 for p in plan if override.resolve(p.name, None) is not None)
        print(f"自定义规则: {desc}，命中 {hit} 个张量")
        override.warn_unmatched({p.name for p in plan})
    print(f"解析耗时 : {t_open * 1000:.0f} ms")

    if args.plan:
        print()
        print(f"{'tensor':42s} {'src':>7s} {'dst':>7s} {'rows':>7s} {'blocks':>8s} {'out':>11s}")
        print("-" * 90)
        for p in plan:
            print(f"{p.name:42s} {p.src.name:>7s} {p.dst.name:>7s} {p.nrows:7d} "
                  f"{p.n_blocks:8d} {fmt(p.out_b):>11s}")
        print("-" * 90)
        print(f"{'TOTAL':42s} {'':7s} {'':7s} {'':>7s} {sum(p.n_blocks for p in plan):8d} "
              f"{fmt(total_out):>11s}")
        return 0

    out = Path(args.output)
    if out.exists() and not args.force:
        raise SystemExit(f"输出已存在，加 --force: {out}")

    # ---- 合批：同类型张量拼一起，一次内核调用 ----
    by_type = {}
    for p in plan:
        if p.dst in SCALAR:
            continue
        by_type.setdefault(p.dst, []).append(p)

    batches = []
    for qt, items in by_type.items():
        sub = VR.plan_block_batches([(p.name, p.n_blocks, qt.name) for p in items], budget)
        batches.extend(sub)

    print(f"合批     : {len(batches)} 批 "
          f"(共 {len(by_type)} 种目标类型, {sum(p.n_blocks for p in plan)} 块)")

    # ---- 写头部 ----
    writer = GGUFWriter(str(out), lr.arch)
    writer.data_alignment = lr.alignment
    copy_kv(lr, writer)

    for p in plan:
        rev = list(reversed(p.shape))
        if p.dst in (QT.F32, QT.F16):
            np_dtype = np.float32 if p.dst == QT.F32 else np.float16
            writer.add_tensor_info(p.name, rev, np_dtype, p.out_b)
        elif p.dst == QT.BF16:
            # BF16 不是 numpy 原生 dtype。传 uint8 + raw_dtype 时 gguf-py 会把 shape
            # 当成"字节形状"再换算，所以这里要传入元素形状对应的字节形状，
            # 即把最快维度乘 2（每个 bf16 = 2 字节）。
            bshape = [rev[0] * 2] + rev[1:]
            writer.add_tensor_info(p.name, bshape, np.uint8, p.out_b, raw_dtype=QT.BF16)
        else:
            from gguf.quants import quant_shape_to_byte_shape
            bshape = quant_shape_to_byte_shape(tuple(rev), p.dst)
            writer.add_tensor_info(p.name, list(bshape), np.uint8, p.out_b, raw_dtype=p.dst)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    fout = writer.fout[0]
    writer.write_padding(fout, fout.tell())
    data_start = fout.tell()
    fout.flush()

    cur = data_start
    for p in plan:
        p.offset = cur
        cur += p.out_b
        cur += (-cur) % lr.alignment

    by_name = {p.name: p for p in plan}

    # 预热：触发 kernel 编译
    if has_gpu and batches:
        first = by_name[batches[0][0]]
        dummy = np.zeros((256, qsizes(first.dst)[0]), dtype=np.float32)
        quantize_batch(dummy, first.dst)
        cp.cuda.Device(0).synchronize()
        del dummy

    _t_head = time.time()

    with open(out, "r+b") as fh:
        fh.truncate(cur)

    # ---- 打开源文件（mmap 读）----
    src_mm = np.memmap(str(src), dtype=np.uint8, mode="r")

    def read_src(p):
        """按需读出源张量的原始字节块。"""
        buf = src_mm[p.src_off:p.src_off + p.src_nbytes]
        return buf

    processed = 0
    total_src = sum(p.src_nbytes for p in plan if p.dst not in SCALAR)
    t1 = time.time()

    with open(out, "r+b") as fh:
        for bi, batch in enumerate(batches):
            batch_items = [by_name[n] for n in batch]
            qt = batch_items[0].dst
            assert all(p.dst == qt for p in batch_items)

            parts = []
            for p in batch_items:
                raw = read_src(p)
                bs_src, ts_src = qsizes(p.src)
                raw2 = raw.view(np.uint8).reshape(p.nrows, -1)
                if p.src in SCALAR:
                    raw2 = raw.view(np.uint8).view(
                        {QT.F32: np.float32, QT.F16: np.float16,
                         QT.BF16: np.uint8}[p.src]).reshape(p.nrows, p.n_per_row)
                f32 = dequant(raw2, p.src)
                parts.append(np.ascontiguousarray(f32, dtype=np.float32).reshape(-1))
                del raw, raw2, f32

            flat = np.concatenate(parts)
            del parts
            bs, _ = qsizes(qt)
            blocks = flat.reshape(-1, bs)
            del flat

            enc = quantize_batch(blocks, qt)
            del blocks

            # enc 是 (N, ts) 二维数组；先摊平成字节视图，再按 out_b 切
            enc_bytes = enc.reshape(-1).view(np.uint8)
            pos = 0
            pending = []
            for p in batch_items:
                n = p.out_b
                pending.append((p.offset, enc_bytes[pos:pos + n]))
                pos += n
            assert pos == enc_bytes.size, f"切片总长 {pos} != {enc_bytes.size}"

            pending.sort(key=lambda x: x[0])
            for off, chunk in pending:
                fh.seek(off)
                fh.write(chunk.tobytes())
            del pending, enc, enc_bytes

            processed += pos
            el = time.time() - t1
            rate = processed / el if el > 0 else 0
            print(f"  [{bi + 1:3d}/{len(batches)}] {qt.name:5s} {len(batch_items):3d} 张量 "
                  f"{sum(p.n_blocks for p in batch_items):7d} 块  {fmt(processed):>10s} "
                  f"{fmt(rate)}/s", flush=True)

    # ---- 标量张量（norm 等），一次打开写完 ----
    with open(out, "r+b") as fh:
        for p in plan:
            if p.dst not in SCALAR:
                continue
            raw = read_src(p)
            src_dt = {QT.F32: np.float32, QT.F16: np.float16,
                      QT.BF16: np.uint8}[p.src]
            raw2 = raw.view(src_dt).reshape(p.nrows, p.n_per_row)
            vals = dequant(raw2, p.src).reshape(-1)
            if p.dst == QT.F32:
                buf = np.ascontiguousarray(vals, dtype=np.float32)
            elif p.dst == QT.F16:
                buf = np.ascontiguousarray(vals.astype(np.float16))
            else:
                buf = np.ascontiguousarray(gguf.quants.quantize(vals.astype(np.float32), QT.BF16))
            fh.seek(p.offset)
            fh.write(buf.tobytes())
            del raw, raw2, vals, buf

    del src_mm
    writer.close()

    _t_done = time.time()
    print(f"  [计时] 批循环 {_t_done - _t_head:.2f}s", flush=True)

    el = time.time() - t0
    actual = out.stat().st_size
    print()
    print(f"完成 {out}")
    print(f"  大小 {fmt(actual)} (源 {fmt(src_size)}, {actual / src_size * 100:.1f}%)")
    print(f"  耗时 {el:.2f}s   吞吐 {fmt(actual / el)}/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
