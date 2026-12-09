"""ga_core.py -- 遗传算法量化的核心基础设施。

负责三件事:
  1. TensorPool   每个 (张量名, 目标类型) 的量化字节缓存，量化过的不再重算
  2. Assembler    按基因组合把池里的块拼成合法 GGUF（已验证偏移算法）
  3. KLEvaluator  调 llama-perplexity 算 KL，支持多进程并行

设计要点（均基于本机实测）
--------------------------
* GGUF 的 tensor_info 必须带着"对齐后的累计偏移"重写，无法原地替换张量，
  但权重块可以从缓存一次性拼装，实测 218 MiB 耗时约 0.65s
* 单次 KL 评估约 2.18s，瓶颈是模型加载而非计算
* 并行 4 路有约 1.8x 加速
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
# 新版 gguf-py（支持 Q2_0/F8_E4M3），优先于系统库
sys.path.insert(0, r"E:\llama.cpp\gguf-py")
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf
from gguf import GGMLQuantizationType as QT
from gguf.quants import quant_shape_to_byte_shape

import gguf_lite
import gguf_quant as G

QK_K = 256


# ============================================================ 候选类型

# 13 档：按 bpw 从低到高。GA 的基因取值集合。
# ============================================================ 基底位档位阶梯
# 档位 = 量化网格的「基底位宽」，不是 bpw 值。
#   1      = 1-bit   (2 级)
#   1.585  = 三值    (3 级, log2(3))
#   2      = 2-bit   (4 级)
#   3      = 3-bit   (8 级)
#   ...
# 用户指定：1 / 1.585 / 2 / 3 / 4 / 5 / 6 / 8 / 16 / 32，最多跳左右 2 档。
BASE_TIERS = (1.0, 1.585, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 16.0, 32.0)
BPW_TIERS = BASE_TIERS          # 兼容旧名

# 每种量化类型的基底位宽
BASE_BITS = {
    "IQ1_S": 1.0, "IQ1_M": 1.0,
    "TQ1_0": 1.585, "TQ2_0": 1.585,
    "IQ2_XXS": 2.0, "IQ2_XS": 2.0, "IQ2_S": 2.0, "Q2_K": 2.0,
    "IQ3_XXS": 3.0, "IQ3_S": 3.0, "Q3_K": 3.0,
    "IQ4_XS": 4.0, "IQ4_NL": 4.0, "MXFP4": 4.0, "NVFP4": 4.0,
    "Q4_0": 4.0, "Q4_1": 4.0, "Q4_K": 4.0,
    "Q5_0": 5.0, "Q5_1": 5.0, "Q5_K": 5.0,
    "Q6_K": 6.0, "Q8_0": 8.0,
    "BF16": 16.0, "F16": 16.0,
}


# ============================================================ 子进程静默
# GUI 里调 llama-* 时不要弹 CMD 窗口
if sys.platform == "win32":
    _CREATE_NO_WINDOW = 0x08000000
else:
    _CREATE_NO_WINDOW = 0


def _no_window_kwargs() -> dict:
    """subprocess 的静默参数（Windows 上隐藏控制台窗口）。"""
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0          # SW_HIDE
        return {"creationflags": _CREATE_NO_WINDOW, "startupinfo": si}
    return {}


def tier_index(bits: float) -> int:
    """该基底位落在哪个档位（取最近档）。"""
    best_i, best_d = 0, abs(BASE_TIERS[0] - bits)
    for i, t in enumerate(BASE_TIERS):
        d = abs(t - bits)
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def tier_of_type(tname: str) -> int:
    """量化类型的基底位档位索引。"""
    return tier_index(BASE_BITS.get(tname, 4.0))


# ============================================================ 三值量化开关
# TQ 系列（BitNet b1.58 风格）误差明显高于同 bpw 的 IQ 系列：
#   TQ1_0 1.69bpw 86.4%  vs  IQ1_S 1.56bpw 50.4%
#   TQ2_0 2.06bpw 86.4%  vs  IQ2_XXS 2.06bpw 33.8%
# 只对 BitNet 类模型（权重天然三值）有意义，默认不参与 GA 搜索。
# ============================================================ 稀疏组装开关
# 开：按 BF16 预留固定 offset，可原位改写单层（磁盘省，但文件有空洞）
# 关：按实际大小紧凑布局，等价于 Assembler（无空洞，可交付）
# 注意：导出的成品永远用紧凑布局，不受此开关影响。
ENABLE_SPARSE = True


def set_sparse_enabled(on: bool):
    global ENABLE_SPARSE
    ENABLE_SPARSE = bool(on)
    return ENABLE_SPARSE


TERNARY_TYPES = ("TQ1_0", "TQ2_0")
# IQ 系列（imatrix 依赖，易过拟合校准集）
IQ_TYPES = tuple(t for t in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS",
                             "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL")
               if True)
ENABLE_TERNARY = True        # TQ1_0 默认开（体积更小）
# TQ2_0 与 TQ1_0 量化精度相同，但打包更简单、解码更快（体积大约 22%）
# 默认关闭，用户可用 --enable-tq2 开启
ENABLE_TQ2 = False


def set_tq2_enabled(on: bool):
    global ENABLE_TQ2
    ENABLE_TQ2 = bool(on)
    return ENABLE_TQ2


def set_ternary_enabled(on: bool):
    """开/关三值类型是否参与候选。"""
    global ENABLE_TERNARY
    ENABLE_TERNARY = bool(on)
    return ENABLE_TERNARY


TERNARY_TYPES = ("TQ1_0", "TQ2_0")

# ============================================================ NVFP4 开关
# NVFP4 只有打过补丁的新版 llama.cpp 能加载；原版不支持。
# 默认关闭，需要时用 --enable-nvfp4 打开。
# K-quant 混合档位（llama.cpp 自动按重要性分配类型，与逐张量精确控制冲突）
KQUANT_TYPES = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K")
# Q2_0 是为三值/特殊模型设计，通用 LLM 上 KL 爆炸，默认禁用
Q2_0_TYPES = ("Q2_0",)
ENABLE_Q2_0 = False

def set_q2_0_enabled(on: bool):
    global ENABLE_Q2_0
    ENABLE_Q2_0 = bool(on)

NVFP4_TYPES = ("NVFP4",)
ENABLE_NVFP4 = False


def set_nvfp4_enabled(on: bool):
    global ENABLE_NVFP4
    ENABLE_NVFP4 = bool(on)
    return ENABLE_NVFP4


def active_candidate_types():
    """当前可用候选（受 TQ / NVFP4 开关影响）。"""
    out = []
    for t in CANDIDATE_TYPES:
        if t in TERNARY_TYPES and not ENABLE_TERNARY:
            continue
        if t == "TQ2_0" and not ENABLE_TQ2:
            continue
        if t in Q2_0_TYPES and not ENABLE_Q2_0:
            continue
        if t in NVFP4_TYPES and not ENABLE_NVFP4:
            continue
        out.append(t)
    return out


CANDIDATE_TYPES = [
    "Q1_0",       # 1.125  1-bit 符号量化
    "IQ1_S",      # 1.562  需要 imatrix（已实现）
    "TQ1_0",      # 1.687  三值量化（BitNet 风格，默认关闭）
    "IQ1_M",      # 1.750  需要 imatrix（已实现）
    "IQ2_XXS",    # 2.062  需要 imatrix（已实现）
    "TQ2_0",      # 2.062  三值量化（BitNet 风格，默认关闭）
    "Q2_0",       # 2.250  2-bit 量化（group 64）
    "IQ2_XS",     # 2.312  需要 imatrix（已实现）
    "IQ2_S",      # 2.562  （已实现）
    "Q2_K",       # 2.625
    "IQ3_XXS",    # 3.062  需要 imatrix（已实现）
    "Q3_K",       # 3.438
    "IQ3_S",      # 3.438  （已实现，质量优于 Q3_K）
    "IQ4_XS",     # 4.250  （已实现）
    "MXFP4",      # 4.250
    "IQ4_NL",     # 4.500
    "NVFP4",      # 4.500
    "Q4_K",       # 4.500
    "Q4_0",       # 4.500
    "Q4_1",       # 5.000
    "Q5_0",       # 5.500
    "Q5_K",       # 5.500
    "Q5_1",       # 6.000
    "Q6_K",       # 6.562
    "F8_E4M3",    # 8.000  FP8 E4M3（新格式）
    "Q8_0",       # 8.500
    "BF16",       # 16
    "F16",        # 16
]

# 强制要求 imatrix 才能量化的类型（ggml 里是断言）
IQ_NEEDS_IMATRIX = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS"}

# 我们自己实现（非 llama.cpp 内置）的 IQ 类型 -> 编码函数
IQ_CUSTOM = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
             "IQ3_XXS", "IQ3_S", "IQ4_XS"}

# 名字 -> GGMLQuantizationType
def type_of(name: str) -> QT:
    return G.FTYPES[name][0] if name in G.FTYPES else QT[name]


# 按实际 bpw 从低到高排序的候选类型。邻域变异靠这个顺序定位"相邻档位"。
def _bpw_ordered() -> list:
    rows = []
    for name in CANDIDATE_TYPES:
        qt = type_of(name)
        bs, ts = gguf.quants.GGML_QUANT_SIZES[qt]
        rows.append((ts * 8.0 / bs, name))
    rows.sort()
    return [n for _, n in rows]


BPW_ORDER = _bpw_ordered()
BPW_RANK = {n: i for i, n in enumerate(BPW_ORDER)}
# 各类型的实际 bpw（用于体积/邻域判断）
BPW_VALUE = {}
for _n in CANDIDATE_TYPES:
    _bs, _ts = gguf.quants.GGML_QUANT_SIZES[type_of(_n)]
    BPW_VALUE[_n] = _ts * 8.0 / _bs
# 源类型也补上（否则 .get(..., 0.0) 会把 F32 当成 0 bpw，
# 导致 down_only 把张量全改成 F32，而池里没有 F32 -> 写入被跳过）
for _n in ("F32", "F16", "BF16", "I32", "I16", "I8", "I64", "F64"):
    try:
        _bs, _ts = gguf.quants.GGML_QUANT_SIZES[type_of(_n)]
        BPW_VALUE.setdefault(_n, _ts * 8.0 / _bs)
    except Exception:
        pass


def neighboring_types(cur: str, allowed: list, hops: int = 2,
                      max_bpw_span: float | None = None) -> list:
    """返回 cur 的邻域候选（含 cur 本身）。

    规则（用户指定）：
      * 按 BPW_TIERS 档位阶梯，最多跳左右 hops 档（默认 2）
      * 族隔离：TQ 系列单独一族，不与 IQ/Q 混排
      * 只保留在 allowed（该张量合法）里的类型

    例：cur 在 4bpw 档，hops=2 -> 允许 2~6bpw 档之间的所有类型。
    """
    if not allowed:
        return []
    # 只保留真正可量化的候选类型（排除 F32/F16 这类源类型，
    # 它们不在池里，写进去会被跳过）
    a = [t for t in allowed if t in CANDIDATE_TYPES]
    if not a:
        return list(allowed)
    if cur not in a:
        a.append(cur)
    a = [t for t in a if t in BPW_RANK] or list(allowed)

    # 族隔离：TQ 单独一族
    cur_ternary = cur in TERNARY_TYPES
    a = [t for t in a if (t in TERNARY_TYPES) == cur_ternary]
    if cur not in a:
        a.append(cur)

    # 在「该张量实际有类型的档位」上取 ±hops，跳过空档
    # （否则 1.585 位这种只有 TQ 的空档会占掉名额，导致跳不到相邻的实档）
    present = sorted(set(tier_of_type(t) for t in a))
    ci = tier_of_type(cur)
    if ci not in present:
        present.append(ci)
        present.sort()
    k = present.index(ci)
    keep = set(present[max(0, k - hops):k + hops + 1])
    out = [t for t in a if tier_of_type(t) in keep]

    if max_bpw_span is not None:
        base = BPW_VALUE.get(cur, 0.0)
        out = [t for t in out
               if abs(BPW_VALUE.get(t, 0.0) - base) <= max_bpw_span or t == cur]

    return out or [cur]


def type_bpw(qt: QT) -> float:
    bs, ts = gguf.quants.GGML_QUANT_SIZES[qt]
    return ts * 8.0 / bs


# ============================================================ 张量计划

@dataclass
class TensorSlot:
    """一个可量化张量的静态信息。"""
    name: str
    shape: tuple
    n_per_row: int
    nrows: int
    src_type: QT
    src_off: int
    src_nbytes: int
    quantizable: bool          # False 表示必须保持原类型

    # 模型级元信息（K-quant 混合档选档用；build_slots() 中统一填入）
    n_layers: int = 0
    n_gqa: int = 1
    n_expert: int = 0
    tied_embeddings: bool = False
    arch: str = ""

    # 每种候选类型的 (nbytes, row_bytes)
    sizing: dict = field(default_factory=dict)

    def nbytes_for(self, qt: QT) -> int:
        # actual_type_for 返回字符串名，这里统一转成枚举
        if isinstance(qt, str):
            try:
                qt = QT[qt]
            except KeyError:
                qt = G.FTYPES[qt][0] if qt in G.FTYPES else QT.F32
        if qt in G.SCALAR:
            return self.nrows * self.n_per_row * G.SCALAR[qt]
        bs, ts = gguf.quants.GGML_QUANT_SIZES[qt]
        if self.n_per_row % bs != 0:
            return -1
        return self.nrows * (self.n_per_row // bs) * ts

    def allowed_types(self) -> list[str]:
        """该张量实际可用的候选类型（排除行长不整除的）。

        受 ENABLE_TERNARY 开关影响：默认排除 TQ1_0/TQ2_0
        （三值量化误差远高于同 bpw 的 IQ 系列）。
        """
        if not self.quantizable:
            return [self.src_type.name]
        out = []
        for nm in CANDIDATE_TYPES:
            if nm in TERNARY_TYPES and not ENABLE_TERNARY:
                continue
            if nm == "TQ2_0" and not ENABLE_TQ2:
                continue
            if nm in NVFP4_TYPES and not ENABLE_NVFP4:
                continue
            qt = type_of(nm)
            if self.nbytes_for(qt) > 0:
                out.append(nm)
        return out or [self.src_type.name]


def build_slots(reader: gguf_lite.LiteReader) -> list[TensorSlot]:
    """从 LiteReader 构造所有张量的静态信息。"""
    slots = []
    for lt in reader.tensors:
        shape = lt.shape
        n_per_row = shape[0]
        nrows = 1
        for d in shape[1:]:
            nrows *= d
        src = G._GGML_TYPES[lt.ggml_type]
        bs, ts = gguf.quants.GGML_QUANT_SIZES[src]
        nbytes = (n_per_row // bs) * ts * nrows if n_per_row % bs == 0 else 0

        slot = TensorSlot(
            name=lt.name, shape=shape, n_per_row=n_per_row, nrows=nrows,
            src_type=src, src_off=reader._data_start + lt.offset,
            src_nbytes=nbytes, quantizable=G.allows_quant(lt.name),
        )
        slots.append(slot)

    # ---- 模型级元信息：K-quant 混合档选档需要 ----
    try:
        import ga_kquant as KQ
        info = KQ.model_info_from_slots(slots)
        for s in slots:
            s.n_layers = info["n_layers"]
            s.n_gqa = info["n_gqa"]
            s.n_expert = info["n_expert"]
            s.tied_embeddings = info["tied_embeddings"]
            s.arch = info["arch"] or reader.arch
    except Exception:
        pass  # ga_kquant 不可用时保持默认值，不影响其他流程
    return slots


# ============================================================ 张量池


# ============================================================ K-quant 混合档
# llama.cpp 的 Q2_K/Q3_K_M/Q4_K_M/... 只是默认类型，实际张量类型由
# llama_tensor_get_type_impl() 按 category + 层号 + n_gqa 决定。
# 这里用同一个函数保证「选档 -> 实际类型 -> 字节数 -> GGUF type 字段」一致。
def actual_type_for(slot, tname: str):
    """返回该张量在目标档位下真正应该使用的 ggml 类型。"""
    base = type_of(tname)
    if tname not in KQUANT_TIERS_NAMES:
        return base
    if not getattr(slot, "quantizable", True):
        return base  # norm 等张量保持原类型（llama-quantize 也不量化）
    try:
        import ga_kquant as KQ
        info = {
            "n_layers": getattr(slot, "n_layers", 0) or 0,
            "n_gqa": getattr(slot, "n_gqa", 1) or 1,
            "n_expert": getattr(slot, "n_expert", 0) or 0,
            "tied_embeddings": getattr(slot, "tied_embeddings", False),
            "arch": getattr(slot, "arch", "") or "",
        }
        name = KQ.kquant_type_for(slot.name, tname, slot.shape, info)
        return QT[name] if isinstance(name, str) else name
    except Exception:
        return base


KQUANT_TIERS_NAMES = frozenset({
    "Q2_K", "Q2_K_S", "Q3_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
    "Q4_K", "Q4_K_S", "Q4_K_M", "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K",
})


# ============================================================ 独立量化编码
def encode_quant(slot, tname: str, qt, f32, im_rows=None) -> bytes:
    """把一个 float32 张量编码成指定量化类型，返回字节。

    im_rows: 可选回调 (name, nrows, npr) -> (nrows, npr) float32 imatrix 权重
    """
    if tname in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
        import ga_iq_quant as IQQ
        qw = im_rows(slot.name, slot.nrows, slot.n_per_row) if im_rows else None
        if qw is None:
            # 这些类型 ggml 强制要求 imatrix；没有就用 |x| 作近似权重
            qw = np.abs(f32) + np.float32(1e-8)
        enc = IQQ.iq2_encode_batch(f32, qw, tname)
        return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()

    if tname in ("IQ3_XXS", "IQ3_S"):
        import ga_iq3 as I3
        qw = im_rows(slot.name, slot.nrows, slot.n_per_row) if im_rows else None
        fn = I3.iq3_xxs_encode_batch if tname == "IQ3_XXS" else I3.iq3_s_encode_batch
        enc = fn(f32, qw)
        return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()

    if tname == "IQ4_XS":
        qw = im_rows(slot.name, slot.nrows, slot.n_per_row) if im_rows else None
        if qw is None:
            qw = np.ones_like(f32)
        # 优先 numba（302 MiB/s vs 原 0.025 MiB/s）
        try:
            import ga_numba_kernels as NK
            import ga_iq_kernels as IQK
            if NK.HAS_NUMBA:
                xf = f32.reshape(-1, 256)
                qf = np.ascontiguousarray(qw, np.float32).reshape(-1, 256)
                enc = NK.iq4_xs_encode_all(xf, qf, 7, IQK.KV_IQ4NL, IQK.MID_IQ4NL)
                return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()
        except Exception:
            pass
        import ga_iq_kernels as IQK
        enc = IQK.iq4_xs_encode(f32, qw)
        return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()

    if tname == "IQ1_S":
        import ga_iq1 as I1
        qw = im_rows(slot.name, slot.nrows, slot.n_per_row) if im_rows else None
        if qw is None:
            qw = np.abs(f32) + np.float32(1e-8)
        enc = I1.iq1_s_encode(f32, qw)
        return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()

    if tname == "IQ1_M":
        import ga_iq1m as M1
        qw = im_rows(slot.name, slot.nrows, slot.n_per_row) if im_rows else None
        if qw is None:
            qw = np.abs(f32) + np.float32(1e-8)
        enc = M1.iq1_m_encode(f32, qw)
        return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()

    if tname in ("TQ1_0", "TQ2_0"):
        # 三值量化：只需要 max|x| 作 scale，不需要 imatrix
        import ga_tq as TQ
        enc = TQ.tq_encode(f32, tname)
        return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()

    if tname == "Q1_0":
        import ga_q1 as Q1
        return Q1.q1_0_encode(f32)

    if tname == "Q2_0":
        import ga_q2_f8 as Q2
        return Q2.q2_0_encode(f32)

    if tname == "F8_E4M3":
        import ga_q2_f8 as F8
        return F8.f8_e4m3_encode(f32)

    if tname in KQUANT_TIERS_NAMES:
        # 目标档位是 K-quant 混合档：必须用 llama.cpp 的 per-tensor 实际类型，
        # 并优先调用官方 C 量化器以保证与 llama-quantize 逐字节一致。
        import ga_kquant as KQ
        actual = actual_type_for(slot, tname)
        if actual != qt:
            qt = actual
        return KQ.kquant_encode(f32, slot.name, tname, qt, im_rows=im_rows)

    bs, _ = gguf.quants.GGML_QUANT_SIZES[qt]
    enc = G.quantize_batch(f32.reshape(-1, bs), qt)
    return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()


class TensorPool:
    """(张量名, 类型) -> 量化字节 的磁盘缓存。

    用户要求"选择过的量化不能再选"和"不重新创建新 gguf"都靠这里实现：
    量化只做一次，之后所有基因组合都从池里取字节拼接。

    内存缓存策略：GA 反复用同一批类型，把最近用的块留在内存里能省掉大量
    读盘。超过 budget 时按 LRU 淘汰。
    """

    def __init__(self, workdir: Path, src_path: Path, slots: list[TensorSlot],
                 gpu: bool = True, log=None, mem_budget_mib: int = 2048,
                 disk_budget_gib: float | None = None, imatrix=None):
        self.dir = workdir / "pool"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.src_path = Path(src_path)
        self.slots = {s.name: s for s in slots}
        self.gpu = gpu
        self.log = log or (lambda *a: None)
        self.imatrix = imatrix
        self.mem_budget = mem_budget_mib * 1024 * 1024
        self.disk_budget = (disk_budget_gib * 1024 ** 3) if disk_budget_gib else None
        self._mem = OrderedDict()           # LRU
        self._mem_bytes = 0
        self._mm = None
        self._disk_used = 0
        self.n_new_quant = 0
        self.n_cache_hit = 0
        self.n_skipped = 0
        # 暂停/停止控制（任意阶段可响应）
        self._pause_flag = False
        self._stop_flag = False

    # ---- 源文件读取 ----
    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.memmap(str(self.src_path), dtype=np.uint8, mode="r")
        return self._mm

    def _path(self, name: str, tname: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        return self.dir / f"{safe}__{tname}.bin"

    def has(self, name: str, tname: str) -> bool:
        return (name, tname) in self._mem or self._path(name, tname).exists()

    def _remember(self, key, data):
        self._mem[key] = data
        self._mem.move_to_end(key)
        self._mem_bytes += len(data)
        while self._mem_bytes > self.mem_budget and len(self._mem) > 1:
            _, old = self._mem.popitem(last=False)
            self._mem_bytes -= len(old)

    def get(self, name: str, tname: str) -> bytes:
        key = (name, tname)
        if key in self._mem:
            self._mem.move_to_end(key)
            return self._mem[key]
        p = self._path(name, tname)
        if p.exists():
            data = p.read_bytes()
            self._remember(key, data)
            return data

        # 池里没有：现算。_quantize_one 会把结果放进 _mem（或落盘）
        data = self._quantize_and_fetch(name, tname)
        return data

    def _quantize_and_fetch(self, name, tname) -> bytes:
        """量化一个组合并直接返回字节。

        不依赖 _mem / 磁盘（二者都可能因预算或淘汰而丢掉），
        而是现场量化后立即返回，保证调用方一定拿到数据。
        """
        slot = self.slots[name]
        qt = actual_type_for(slot, tname)
        raw = bytes(self.mm[slot.src_off:slot.src_off + slot.src_nbytes])

        if tname == slot.src_type.name:
            return raw

        f32 = self._to_f32(raw, slot)
        if qt in G.SCALAR:
            vals = f32.reshape(-1)
            if qt == QT.F32:
                out = np.ascontiguousarray(vals, dtype=np.float32).tobytes()
            elif qt == QT.F16:
                out = np.ascontiguousarray(vals.astype(np.float16)).tobytes()
            else:
                out = np.ascontiguousarray(
                    gguf.quants.quantize(vals.astype(np.float32), QT.BF16)).tobytes()
        else:
            out = self._encode_one(slot, tname, qt, f32)

        expect = slot.nbytes_for(qt)
        if len(out) != expect:
            raise RuntimeError(f"{name} -> {tname}: 期望 {expect} 字节，实际 {len(out)}")
        return out

    def ensure(self, name: str, tname: str):
        """确保池里有该 (张量, 类型)，没有就现算。

        注意：磁盘预算可能不允许落盘。此时数据仍留在内存 LRU 里，
        本次运行可用；下次运行会重算。不会抛错。
        """
        if self.has(name, tname):
            self.n_cache_hit += 1
            return
        slot = self.slots[name]
        before = self.n_new_quant
        self._quantize_one(slot, [tname])
        self.n_new_quant += 1
        p = self._path(name, tname)
        size = p.stat().st_size if p.exists() else len(self._mem.get((name, tname), b""))
        if p.exists():
            self.log(f"    [量化] {name} -> {tname}  {size/1024:.0f} KiB")
        elif before == self.n_new_quant:
            self.log(f"    [量化] {name} -> {tname}  {size/1024:.0f} KiB (仅内存)")

    def _quantize_one(self, slot, tnames: list):
        """把一个张量量化成多个类型。

        关键优化：源张量只反量化一次，然后复用这份 float32 做所有目标的量化。
        否则每个类型都要重新读盘 + 反量化，源读取量会放大到类型数倍。
        """
        # 先滤掉已经在池里的
        todo = [t for t in tnames if not self.has(slot.name, t)]
        if not todo:
            return 0

        raw = bytes(self.mm[slot.src_off:slot.src_off + slot.src_nbytes])
        done = 0

        # 1) 源类型：直接复制，不需要反量化
        if slot.src_type.name in todo:
            self._store(slot, slot.src_type.name, raw)
            todo.remove(slot.src_type.name)
            done += 1
            if not todo:
                return done

        # 2) 需要 float32 的类型：只反量化一次
        need_f32 = [t for t in todo if type_of(t) not in G.SCALAR]
        scalar = [t for t in todo if type_of(t) in G.SCALAR]

        f32 = None
        if todo:
            f32 = self._to_f32(raw, slot)

        if need_f32:
            for t in need_f32:
                # 类型级检查：让暂停/停止响应更快（不必等整个张量跑完）
                if self._stop_flag:
                    break
                while self._pause_flag:
                    if self._stop_flag:
                        break
                    time.sleep(0.05)
                if self._stop_flag:
                    break
                qt = actual_type_for(slot, t)
                out = self._encode_one(slot, t, qt, f32)
                self._store(slot, t, out)
                done += 1

        for t in scalar:
            qt = type_of(t)
            vals = f32.reshape(-1)
            if qt == QT.F32:
                out = np.ascontiguousarray(vals, dtype=np.float32).tobytes()
            elif qt == QT.F16:
                out = np.ascontiguousarray(vals.astype(np.float16)).tobytes()
            else:
                out = np.ascontiguousarray(
                    gguf.quants.quantize(vals.astype(np.float32), QT.BF16)).tobytes()
            self._store(slot, t, out)
            done += 1

        del f32
        return done

    def _imatrix_rows(self, name, nrows, n_per_row):
        """取该张量的 imatrix 并按行铺开；没有则返回 None。"""
        if self.imatrix is None or not self.imatrix.has(name):
            return None
        v = self.imatrix.get(name)
        if v is None or v.size != n_per_row:
            return None
        return np.tile(v.astype(np.float32), (nrows, 1))

    def _encode_one(self, slot, tname, qt, f32):
        """委托给独立函数（共用同一份实现）。"""
        return encode_quant(slot, tname, qt, f32,
                            im_rows=self._imatrix_rows)
    def _to_f32(self, raw, slot):
        """把源张量的字节反量化成 (nrows, n_per_row) 的 float32。"""
        dt = {QT.F32: np.float32, QT.F16: np.float16, QT.BF16: np.uint8}.get(slot.src_type)
        if dt is None:
            raw2 = np.frombuffer(raw, np.uint8).reshape(slot.nrows, -1)
        else:
            raw2 = np.frombuffer(raw, dtype=dt).reshape(slot.nrows, slot.n_per_row)
        f32 = G.dequant(raw2, slot.src_type)
        return np.ascontiguousarray(f32, dtype=np.float32).reshape(slot.nrows, slot.n_per_row)

    def _store(self, slot, tname, out) -> bool:
        """写入池。返回是否落盘。

        磁盘预算只约束"新文件"，且允许最后一个文件超一点（否则大张量永远存不下）。
        超预算时仍然放进内存 LRU，保证本次运行可用。
        """
        expect = slot.nbytes_for(actual_type_for(slot, tname))
        if len(out) != expect:
            raise RuntimeError(
                f"{slot.name} -> {tname}: 期望 {expect} 字节，实际 {len(out)}")

        ok = True
        if self.disk_budget is not None and self._disk_used > 0:
            if self._disk_used + len(out) > self.disk_budget * 1.02:
                ok = False
                self.n_skipped += 1

        if ok:
            self._path(slot.name, tname).write_bytes(out)
            self._disk_used += len(out)
        # 无论是否落盘都进内存，保证本次能取到
        self._remember((slot.name, tname), out)
        return ok

    # -------------------------------------------------- 全量预热

    def kernel_warmup(self, types=None, log=None):
        """预编译所有类型需要的 CUDA kernel（每类型 1.5~2s，一次性）。

        不做这一步的话，prewarm 的第一个张量会把这 2s 编译时间算进吞吐，
        看起来只有十几 MiB/s，实际稳态是 35~60。
        """
        import time
        if types is None:
            types = ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
                     "IQ3_XXS", "IQ3_S", "IQ4_XS")
        # 取一个最小的可量化张量做样本
        cands = [sl for sl in self.slots.values()
                 if sl.quantizable and sl.n_per_row % 256 == 0]
        if not cands:
            return {}
        # 挑 n_per_row 最小、且 nrows 也最小的张量做模板
        sl = min(cands, key=lambda x: (x.n_per_row, x.nrows))
        # 造样本：形状必须与 slot 一致（_encode_one 内部按 slot 取 imatrix），
        # 但只保留 1 行以省内存。n_per_row 保持与 slot 相同才能被 256 整除。
        npr = sl.n_per_row
        f32 = np.zeros((1, npr), dtype=np.float32)
        f32[0, :min(8, npr)] = np.float32(0.01)

        import gguf
        from gguf import GGMLQuantizationType as QT

        # 用与样本形状一致的临时 slot（nrows=1），避免 imatrix 形状不匹配
        class _TmpSlot:
            __slots__ = ("name", "nrows", "n_per_row")

            def __init__(self, name, npr):
                self.name = name
                self.nrows = 1
                self.n_per_row = npr

        tmp = _TmpSlot(sl.name, npr)
        out = {}
        for t in types:
            try:
                qt = getattr(QT, t)
                t0 = time.time()
                self._encode_one(tmp, t, qt, f32.copy())
                out[t] = time.time() - t0
            except Exception as e:
                out[t] = f"失败: {type(e).__name__}"
        if log:
            ok = {k: v for k, v in out.items() if isinstance(v, float)}
            if ok:
                log(f"CUDA 内核预编译完成（{len(ok)} 个类型，"
                    f"共 {sum(ok.values()):.1f}s）")
        return out

    def estimate_prewarm(self) -> tuple[int, int, int]:
        """返回 (组合数, 总输出字节, 源读取字节)。"""
        n = 0
        out_b = 0
        src_b = 0
        for s in self.slots.values():
            types = s.allowed_types()
            n += len(types)
            src_b += s.src_nbytes           # 每个张量只读一次
            for t in types:
                out_b += s.nbytes_for(type_of(t))
        return n, out_b, src_b

    # ============================================================ 控制

    def pause(self):
        """请求暂停。prewarm / GA 都会在下一个检查点停下。"""
        self._pause_flag = True

    def resume(self):
        self._pause_flag = False

    def stop(self):
        """请求停止。已完成的结果保留在池里。"""
        self._stop_flag = True
        self._pause_flag = False      # 停止时不能再等暂停

    def reset_control(self):
        self._pause_flag = False
        self._stop_flag = False

    def is_paused(self) -> bool:
        return self._pause_flag

    def is_stopped(self) -> bool:
        return self._stop_flag

    def prewarm(self, on_progress=None, skip_existing=True,
                order: str = "cheap") -> dict:
        """把所有 (张量 × 合法类型) 量化进池。

        用户要求：预处理阶段一次做完，后续 GA 只从池取，不再量化。
        按张量分组处理，每个张量只反量化一次。

        order="cheap" 时先做「小张量 + 低比特类型」，这样在磁盘有限的情况下
        能覆盖尽可能多的组合（大张量的 F16/BF16 最占地方，放最后）。
        """
        total, out_b, src_b = self.estimate_prewarm()
        budget_note = ""
        if self.disk_budget:
            budget_note = f"，池预算 {self.disk_budget/1024**3:.1f} GiB"
        self.log(f"预热：{total} 个组合，输出约 {out_b/1024**3:.2f} GiB，"
                 f"源读取 {src_b/1024**3:.2f} GiB{budget_note}")

        if self.disk_budget is None:
            free = free_gib(self.dir)
            need = out_b / 1024 ** 3 * 1.05 + 1.0
            if free < need:
                self.log(f"  [警告] 需要约 {need:.1f} GiB，只剩 {free:.1f} GiB。")
                self.log(f"  将自动限制池大小到 {max(0.5, free-1):.1f} GiB，"
                         f"未缓存的组合在 GA 时按需量化。")
                self.disk_budget = int(max(0.5, free - 1) * 1024 ** 3)

        t0 = time.time()
        done = 0
        skipped = 0
        failed = []
        stopped_early = False

        slots = list(self.slots.values())
        if order == "cheap":
            # 小张量优先；同尺寸内低比特类型优先
            slots.sort(key=lambda s: s.src_nbytes)

        for idx, s in enumerate(slots):
            # 可中断：每个张量开始前检查一次
            if self._stop_flag:
                self.log(f"  预热被停止：已完成 {done} 个组合，结果保留")
                stopped_early = True
                break
            while self._pause_flag:
                if self._stop_flag:
                    break
                time.sleep(0.1)

            types = s.allowed_types()
            if skip_existing:
                missing = [t for t in types if not self.has(s.name, t)]
                skipped += len(types) - len(missing)
                types = missing
            if not types:
                continue
            if order == "cheap":
                types.sort(key=lambda t: s.nbytes_for(type_of(t)))
            try:
                done += self._quantize_one(s, types)
            except Exception as e:
                failed.append((s.name, str(e)[:120]))
                self.log(f"    [预热失败] {s.name}: {type(e).__name__}: {e}")

            if on_progress:
                on_progress(idx + 1, len(slots), done, skipped,
                            time.time() - t0, s.name)

        el = time.time() - t0
        self.log(f"预热完成：新增 {done} 个，跳过已有 {skipped} 个，"
                 f"因预算丢弃 {self.n_skipped} 个，失败 {len(failed)}，"
                 f"耗时 {el:.0f}s")
        if self.n_skipped:
            self.log(f"  池内实际 {done} 个组合，其余在 GA 时按需量化")
        return {"total": total, "done": done, "skipped": skipped,
                "dropped": self.n_skipped, "failed": failed,
                "seconds": el, "bytes": out_b}

    def _view(self, raw, slot):
        dt = {QT.F32: np.float32, QT.F16: np.float16, QT.BF16: np.uint8}.get(slot.src_type)
        if dt is None:
            return np.frombuffer(raw, np.uint8).reshape(slot.nrows, -1)
        return np.frombuffer(raw, dtype=dt).reshape(slot.nrows, slot.n_per_row)

    def clear_memory(self):
        self._mem.clear()


# ============================================================ 组装

class Assembler:
    """按基因组合拼出合法 GGUF。偏移算法已与 GGUFWriter 逐一核对过。"""

    def __init__(self, reader: gguf_lite.LiteReader, slots: list[TensorSlot],
                 pool: TensorPool, log=None):
        self.reader = reader
        self.slots = slots
        self.by_name = {s.name: s for s in slots}
        self.pool = pool
        self.align = reader.alignment
        self.arch = reader.arch
        self.log = log or (lambda *a: None)
        # KV 段只生成一次
        self._kv_bytes, self._n_kv = self._build_kv()

    def _build_kv(self):
        w = gguf.GGUFWriter(None, self.arch)
        w.data_alignment = self.align
        G.copy_kv(self.reader, w)
        buf = bytearray()
        for key, val in w.kv_data[0].items():
            buf += w._pack_val(key, gguf.GGUFValueType.STRING, add_vtype=False)
            buf += w._pack_val(val.value, val.type, add_vtype=True, sub_type=val.sub_type)
        return bytes(buf), len(w.kv_data[0])

    def compute_layout(self, genes: dict[str, str]):
        """返回 [(slot, qt, nbytes, offset)] 与总权重区大小。"""
        layout = []
        off = 0
        for s in self.slots:
            tname = genes.get(s.name, s.src_type.name)
            qt = actual_type_for(s, tname)
            nb = s.nbytes_for(qt)
            if nb < 0:
                raise RuntimeError(f"{s.name}: 类型 {tname} 与行长 {s.n_per_row} 不兼容")
            layout.append((s, qt, nb, off))
            off += nb
            off += (-off) % self.align
        return layout, off

    def size_of(self, genes: dict[str, str]) -> int:
        """只算最终文件大小（不落盘），用于适应度快速评估。"""
        _, wsize = self.compute_layout(genes)
        return self._head_size(genes) + wsize

    def _head_size(self, genes):
        ti = self._tensor_info_bytes(genes)
        head = 4 + 4 + 8 + 8 + len(self._kv_bytes) + len(ti)
        return head + ((-head) % self.align)

    @staticmethod
    def _byte_shape(slot) -> list:
        """把元素形状换成 GGUF 要的字节形状。

        GGUF 的 shape[0] 是最快维度。quant_shape_to_byte_shape 压缩的是
        最后一维，所以要先倒序 -> 压缩 -> 再倒回来。
        """
        rev = tuple(reversed(slot.shape))
        out = quant_shape_to_byte_shape(rev, slot.src_type)
        return list(reversed(out))

    def _tensor_info_bytes(self, genes: dict[str, str]):
        """按 genes 生成 tensor info 段。

        GGUF 的 tensor info 里存的是【元素形状】（shape[0] 是最快维度），
        llama.cpp 会按 type 自己换算 nbytes。所以直接写 slot.shape 即可，
        不要预先转成字节形状。
        """
        layout, _ = self.compute_layout(genes)
        buf = bytearray()
        for s, qt, nb, off in layout:
            name = s.name.encode("utf-8")
            buf += struct.pack("<Q", len(name)) + name
            shape = list(s.shape)
            buf += struct.pack("<I", len(shape))
            for d in shape:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<I", int(qt))
            buf += struct.pack("<Q", off)
        return bytes(buf)

    def assemble(self, genes: dict[str, str], out_path) -> int:
        """写出 GGUF，返回字节数。"""
        layout, wsize = self.compute_layout(genes)

        # tensor info 用真实偏移
        by_name_off = {s.name: (genes.get(s.name, s.src_type.name), off)
                       for s, _, _, off in layout}
        ti = bytearray()
        for s, qt, nb, off in layout:
            name = s.name.encode("utf-8")
            ti += struct.pack("<Q", len(name)) + name
            shape = list(s.shape)
            ti += struct.pack("<I", len(shape))
            for d in shape:
                ti += struct.pack("<Q", d)
            ti += struct.pack("<I", int(qt))
            ti += struct.pack("<Q", off)

        head = bytearray()
        head += struct.pack("<I", gguf.constants.GGUF_MAGIC)
        head += struct.pack("<I", gguf.constants.GGUF_VERSION)
        head += struct.pack("<Q", len(self.slots))
        head += struct.pack("<Q", self._n_kv)
        head += self._kv_bytes
        head += ti
        head += b"\x00" * ((-len(head)) % self.align)

        # 权重块：从池按对齐拼好，一次写出
        wbuf = bytearray()
        for s, qt, nb, off in layout:
            tname = genes.get(s.name, s.src_type.name)
            data = self.pool.get(s.name, tname)
            wbuf += data
            pad = (-len(data)) % self.align
            if pad:
                wbuf += b"\x00" * pad

        with open(out_path, "wb") as f:
            f.write(head)
            f.write(wbuf)
        return len(head) + len(wbuf)

    def mib(self, nbytes: int) -> float:
        return nbytes / 1048576.0


# ============================================================ KL 评估

class KLEvaluator:
    """调 llama-perplexity --kl-divergence 算 KL。

    base .kld 由原始 F16 模型一次生成；之后每次评估只跑量化模型。
    """

    def __init__(self, perp_exe: str, calib_txt: str, n_ctx=512, chunks=8,
                 ngl=99, devices=(0,), workers=4, log=None, threads=4):
        self.perp = perp_exe
        self.calib = calib_txt
        self.n_ctx = n_ctx
        self.chunks = chunks
        self.ngl = ngl
        self.devices = list(devices) or [0]
        self.workers = max(1, workers)
        self.log = log or (lambda *a: None)
        self.threads = threads
        self._base_kld = None
        self.n_evals = 0
        self.last_error = ""

    # -------------------------------------------------- KL 基准

    @staticmethod
    def _read_kld_header(path) -> dict | None:
        """读 .kld 头部：_logits_ + n_ctx(u32) + n_vocab(int) + n_chunk(int)。"""
        try:
            with open(path, "rb") as f:
                if f.read(8) != b"_logits_":
                    return None
                n_ctx = struct.unpack("<I", f.read(4))[0]
                n_vocab = struct.unpack("<i", f.read(4))[0]
                n_chunk = struct.unpack("<i", f.read(4))[0]
                return {"n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunk": n_chunk}
        except (OSError, struct.error):
            return None

    def _model_vocab_size(self, model_path) -> int | None:
        """从 GGUF 元信息里读词表大小。"""
        try:
            lr = gguf_lite.LiteReader(str(model_path))
            v = lr.get(f"{lr.arch}.vocab_size")
            if v:
                return int(v)
            # 退回：用 token_embd 的 shape[1]（nrows 方向）
            for t in lr.tensors:
                if t.name == "token_embd.weight":
                    return int(t.shape[1]) if len(t.shape) > 1 else None
        except Exception:
            return None
        return None

    def prepare_base(self, f16_gguf: str, workdir: Path) -> Path:
        """用原始（高精度）模型生成 KL 基准文件。只需一次。

        重要：.kld 里固化了 (n_ctx, n_vocab, n_chunk)。换模型或改 chunk 数
        之后再复用旧文件，llama-perplexity 会算不出 KL（词表不匹配时直接失败）。
        所以这里要校验，不匹配就重新生成。
        """
        out = Path(workdir) / "base.kld"
        want_vocab = self._model_vocab_size(f16_gguf)

        if out.exists() and out.stat().st_size > 1024:
            hdr = self._read_kld_header(out)
            problems = []
            if hdr is None:
                problems.append("文件头无法识别")
            else:
                if want_vocab is not None and hdr["n_vocab"] != want_vocab:
                    problems.append(f"词表不符（基准 {hdr['n_vocab']} vs 模型 {want_vocab}）")
                if hdr["n_chunk"] != self.chunks:
                    problems.append(f"chunk 数不符（基准 {hdr['n_chunk']} vs 当前 {self.chunks}）")
                if hdr["n_ctx"] != self.n_ctx:
                    problems.append(f"n_ctx 不符（基准 {hdr['n_ctx']} vs 当前 {self.n_ctx}）")

            if not problems:
                self.log(f"复用已有基准 {out.name} "
                         f"({out.stat().st_size/1048576:.0f} MiB, "
                         f"vocab={hdr['n_vocab']}, chunks={hdr['n_chunk']})")
                self._base_kld = out
                return out

            self.log("基准文件与当前配置不符，重新生成：" + "；".join(problems))
            try:
                out.unlink()
            except OSError:
                pass

        dev = self.devices[0]
        cmd = [self.perp, "-m", str(f16_gguf), "-f", str(self.calib),
               "-c", str(self.n_ctx), "--chunks", str(self.chunks),
               "-ngl", str(self.ngl), "--device", f"CUDA{dev}",
               "--save-all-logits", str(out)]
        self.log(f"生成 KL 基准: {Path(f16_gguf).name} -> {out.name} "
                 f"(n_ctx={self.n_ctx}, chunks={self.chunks})")
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", **_no_window_kwargs())
        if not out.exists() or out.stat().st_size <= 1024:
            raise RuntimeError(
                f"KL 基准生成失败：\n{(r.stderr or r.stdout)[-1200:]}")

        hdr = self._read_kld_header(out)
        if hdr and want_vocab is not None and hdr["n_vocab"] != want_vocab:
            raise RuntimeError(
                f"基准词表 {hdr['n_vocab']} 与模型词表 {want_vocab} 不一致")
        self.log(f"基准就绪，耗时 {time.time()-t0:.2f}s"
                 + (f"，vocab={hdr['n_vocab']}" if hdr else ""))
        self._base_kld = out
        return out

    @property
    def base_kld(self):
        if self._base_kld is None:
            raise RuntimeError("还没生成 KL 基准，先调 prepare_base()")
        return self._base_kld

    def _parse_kld(self, text: str):
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith("Mean") and "KLD" in s:
                try:
                    return float(s.split(":")[1].split("±")[0].strip())
                except Exception:
                    return None
        return None

    def eval_one(self, model_path, dev=0, verbose=False):
        cmd = [self.perp, "-m", str(model_path), "-f", str(self.calib),
               "-c", str(self.n_ctx), "--chunks", str(self.chunks),
               "-ngl", str(self.ngl), "--device", f"CUDA{dev}",
               "--kl-divergence", "--kl-divergence-base", str(self.base_kld)]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", **_no_window_kwargs())
        blob = (r.stdout or "") + (r.stderr or "")
        kld = self._parse_kld(blob)
        self.n_evals += 1
        if kld is None:
            # 把 llama.cpp 的报错留下来，避免"评估失败"变成黑盒
            self.last_error = self._extract_error(blob, r.returncode)
            if verbose or self.n_evals <= 2:
                self.log(f"    [KL 失败] {self.last_error}")
        return kld

    @staticmethod
    def _extract_error(blob: str, rc: int) -> str:
        """从 llama.cpp 输出里挑出关键错误行。"""
        keys = ("error", "failed", "inconsistent", "mismatch", "invalid",
                "unable", "not divisible", "does not look like")
        hits = []
        for ln in blob.splitlines():
            s = ln.strip()
            low = s.lower()
            if any(k in low for k in keys):
                # 去掉时间戳前缀
                hits.append(s)
        if not hits:
            tail = blob.strip().splitlines()[-3:]
            hits = [t.strip() for t in tail if t.strip()]
        msg = " | ".join(hits[:4])
        return f"rc={rc} {msg}"[:400]

    def eval_batch(self, paths: list) -> list:
        """并行评估多个模型文件。前两个失败时把原因打出来。"""
        if not paths:
            return []
        devs = [self.devices[i % len(self.devices)] for i in range(len(paths))]
        with ThreadPoolExecutor(max_workers=min(self.workers, len(paths))) as ex:
            futs = [ex.submit(self.eval_one, p, d, i < 2)
                    for i, (p, d) in enumerate(zip(paths, devs))]
            return [f.result() for f in futs]


# ============================================================ 首个模型（llama.cpp 动态量化）

# llama.cpp llama-quantize 的 get_ftype() 就是在这 14 个档位里做 lower_bound，
# 不是连续可调。反算出来的 bpw 只能"向上取档"。
LLAMA_BPW_TIERS = [
    (1.5625, "IQ1_S"), (1.7500, "IQ1_M"), (2.0625, "IQ2_XXS"),
    (2.3125, "IQ2_XS"), (2.5625, "IQ2_S"), (2.6250, "Q2_K"),
    (3.0625, "IQ3_XXS"), (3.4375, "Q3_K"), (4.2500, "IQ4_XS"),
    (4.5000, "Q4_K"), (5.5000, "Q5_K"), (6.5625, "Q6_K"),
    (8.5000, "Q8_0"), (16.0000, "F16"),
]
# 各档位的近似实际 bpw（用于估算落地体积）
TIER_ACTUAL_BPW = {
    "IQ1_S": 1.69, "IQ1_M": 1.75, "IQ2_XXS": 2.06, "IQ2_XS": 2.31,
    "IQ2_S": 2.50, "Q2_K": 2.63, "IQ3_XXS": 3.06, "Q3_K": 3.44,
    "IQ4_XS": 4.25, "Q4_K": 4.85, "Q5_K": 5.69, "Q6_K": 6.56,
    "Q8_0": 8.50, "F16": 16.0,
}


def pick_llama_tier(bpw: float) -> tuple[str, float]:
    """模拟 llama.cpp 的 get_ftype：返回 (档位名, 该档实际 bpw)。"""
    for tier_bpw, name in LLAMA_BPW_TIERS:
        if tier_bpw >= bpw:
            return name, TIER_ACTUAL_BPW.get(name, tier_bpw)
    return "F16", 16.0


def estimate_llama_size_mib(bpw: float, slots: list[TensorSlot],
                            meta_mib: float = 5.0) -> tuple[str, float, float]:
    """给目标 bpw，返回 (实际档位, 实际bpw, 落地体积 MiB)。"""
    name, actual = pick_llama_tier(bpw)
    st = model_stats(slots)
    mib = st["n_params"] * actual / 8 / 1024 ** 2 + meta_mib
    return name, actual, mib


def model_stats(slots: list[TensorSlot]) -> dict:
    """统计参数量与元数据开销，用于从目标体积反算 bpw。"""
    n_params = sum(s.nrows * s.n_per_row for s in slots)
    w_bytes = sum(s.src_nbytes for s in slots)
    return {"n_params": n_params, "weight_bytes": w_bytes}


def target_mib_to_bpw(target_mib: float, slots: list[TensorSlot],
                      meta_mib: float | None = None) -> float:
    """把「目标文件体积 MiB」换算成 --target-bpw。

    GGUF 文件 = 元数据 + 权重字节。权重字节 = 参数量 × bpw / 8。
    所以 bpw = (目标字节 - 元数据字节) × 8 / 参数量。

    元数据（KV + tensor info + 对齐）通常是几 MiB，不给就按 5 MiB 估。
    """
    st = model_stats(slots)
    n = st["n_params"]
    if n <= 0:
        raise ValueError("模型参数量为 0，无法换算 bpw")
    meta = (meta_mib if meta_mib is not None else 5.0) * 1024 * 1024
    weight_bytes = target_mib * 1024 * 1024 - meta
    if weight_bytes <= 0:
        raise ValueError(
            f"目标体积 {target_mib:.1f} MiB 太小，连元数据（约 {meta/1048576:.1f} MiB）都不够")
    bpw = weight_bytes * 8.0 / n
    return max(0.5, min(16.0, bpw))     # llama.cpp 限制 0~16


# ============================================================ 档位真实 bpw

# 实测「实际 bpw / 标称 bpw」的比例（1.79B 模型，含 f32 norm）
# 小 bpw 档位被 f32 张量拉高得更多，所以分档给系数
_TIER_REAL_FACTOR = {
    "IQ1_S": 1.62, "IQ1_M": 1.48, "IQ2_XXS": 1.36, "IQ2_XS": 1.30,
    "IQ2_S": 1.25, "Q2_K": 1.31, "IQ3_XXS": 1.19, "Q3_K": 1.23,
    "IQ4_XS": 1.09, "Q4_K": 1.12, "Q5_K": 1.06, "Q6_K": 1.04,
    "Q8_0": 1.02, "F16": 1.00,
}


def real_bpw_of(tier: str) -> float:
    """该档位在这个模型上的真实 bpw（标称 × 校准系数）。"""
    nominal = None
    for b, n in LLAMA_BPW_TIERS:
        if n == tier:
            nominal = b
            break
    if nominal is None:
        return 16.0
    return nominal * _TIER_REAL_FACTOR.get(tier, 1.0)


# ============================================================ 按 bpw 微调

# 张量角色的重要性排序（越靠前越重要，优先给高精度）
_ROLE_ORDER = [
    "output", "token_embd", "attn_v", "attn_q", "attn_k", "attn_output",
    "ffn_gate", "ffn_up", "ffn_down", "attn_norm", "ffn_norm",
]


def _role_of(name: str) -> str:
    for r in _ROLE_ORDER:
        if r in name:
            return r
    return "other"


def plan_tensor_types(slots, target_bpw: float):
    """按目标 bpw 规划每个张量的类型。

    返回 (base_tier, {tensor_name: tier}, 预估 bpw)
    """
    # 用「真实 bpw」选档，取绝对值最接近目标的档位
    real = [(real_bpw_of(n), n) for _, n in LLAMA_BPW_TIERS]
    real.sort()
    best_b, base = min(real, key=lambda x: abs(x[0] - target_bpw))
    # 提升档：比 base 大的下一档（若 base 已是最接近则全部用它）
    bigger = [(b, n) for b, n in real if b > best_b + 1e-6]
    up_b, up = bigger[0] if bigger else (best_b, base)
    base_b = best_b

    # 关键限制：--tensor-type-file 里的 IQ 类型拿不到 imatrix，会 GGML_ASSERT 崩溃。
    # 所以只有「基础档和提升档都是 Q 系列」时才做交错微调，
    # 涉及 IQ 的一律退回单档位（靠档位粒度近似）。
    _Q_ONLY = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")
    if not (base in _Q_ONLY and up in _Q_ONLY):
        return base, {}, base_b

    cands = [s for s in slots if s.quantizable]
    if not cands:
        return base, {}, base_b

    tot = sum(s.nrows * s.n_per_row for s in cands)
    if up_b <= base_b or tot <= 0:
        return base, {}, base_b

    # 目标 bpw 在两个档位之间的位置
    frac = (target_bpw - base_b) / (up_b - base_b)
    frac = max(0.0, min(1.0, frac))

    # 按角色重要性从低到高排序（先提升最不重要的，省质量）
    weighted = []
    for sl in cands:
        r = _role_of(sl.name)
        rank = _ROLE_ORDER.index(r) if r in _ROLE_ORDER else len(_ROLE_ORDER)
        weighted.append((rank, sl.nrows * sl.n_per_row, sl.name))
    # rank 大的（不重要）先提升
    weighted.sort(key=lambda x: (-x[0], -x[1]))

    need = frac * tot
    acc = 0.0
    chosen = {}
    for rank, n, name in weighted:
        if acc >= need:
            break
        chosen[name] = up
        acc += n

    est = (tot - acc) * base_b / 8 + acc * up_b / 8
    est_bpw = est * 8 / tot
    return base, chosen, est_bpw


def write_tensor_type_file(path, mapping):
    """写 --tensor-type-file 需要的格式：每行 `角色=类型` 或 `张量名=类型`。

    llama.cpp 支持按张量子串匹配（如 attn_q），也支持完整名。
    这里用完整张量名，并转成小写的 ggml_type 名。
    """
    from pathlib import Path
    lines = []
    for name, tier in mapping.items():
        lines.append(f"{name}={tier.lower()}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def quantize_by_bpw(src_gguf: str, out_gguf: str, target_bpw: float,
                    quantize_exe: str, log=None, nthreads: int = 8,
                    slots=None, imatrix_path: str | None = None) -> bool:
    """用 llama.cpp 的 --target-bpw 按比特率动态量化，作为 GA 的初始个体。

    参数顺序必须严格按 quantize.cpp 的解析逻辑：
      llama-quantize 输入 输出 <type占位> <nthreads> --target-bpw X

    * 选项循环遇到非 '--' 开头就 usage() 退出，所以选项必须放最后
    * 选项循环结束后从 arg_idx 读位置参数，因此必须显式给 nthreads，
      否则 --target-bpw 会被当成 nthreads 而报 invalid stoi
    * quantize.cpp 第 866~874 行会用 get_ftype(bpw) 覆盖 type 位置，
      所以 type 占位填什么都行（这里填 Q4_K_M 仅作占位）
    """
    log = log or (lambda *a: None)
    # 这个 llama.cpp 版本没有 --target-bpw：
    # 在 Python 侧按目标 bpw 选基础档位 + 用 --tensor-type-file 精细微调
    if slots is not None:
        base, mapping, est = plan_tensor_types(slots, target_bpw)
    else:
        base, mapping, est = pick_llama_tier(target_bpw)[0], {}, target_bpw
    log(f"llama.cpp 量化: 目标 {target_bpw:.3f} bpw -> 基础档 {base}"
        + (f"，{len(mapping)} 个张量提升，预估 {est:.3f} bpw" if mapping else ""))

    # 选项必须放在位置参数之前（这个 build 的解析器要求）
    cmd = [quantize_exe]
    if imatrix_path and Path(imatrix_path).exists():
        cmd += ["--imatrix", str(imatrix_path)]
    if mapping:
        tf = Path(str(out_gguf)).with_suffix(".tensors.txt")
        write_tensor_type_file(tf, mapping)
        cmd += ["--tensor-type-file", str(tf)]
    cmd += [str(src_gguf), str(out_gguf), base, str(nthreads)]
    log("  命令: " + " ".join(cmd[1:]))
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", **_no_window_kwargs())
    ok = Path(out_gguf).exists() and Path(out_gguf).stat().st_size > 1024
    if not ok:
        blob = (r.stderr or r.stdout or "")
        log(f"动态量化失败(rc={r.returncode}):\n{blob[-800:]}")
    else:
        sz = Path(out_gguf).stat().st_size / 1048576
        bpw_eff = None
        for ln in ((r.stdout or "") + (r.stderr or "")).splitlines():
            if "quant size" in ln and "BPW" in ln:
                try:
                    bpw_eff = ln.split("(")[1].split("BPW")[0].strip()
                except Exception:
                    pass
        extra = f"，实际 {bpw_eff} BPW" if bpw_eff else ""
        log(f"初始模型就绪 {sz:.0f} MiB{extra}")
    return ok


def quantize_by_size(src_gguf: str, out_gguf: str, target_mib: float,
                     quantize_exe: str, log=None, nthreads: int = 8,
                     slots=None, imatrix_path: str | None = None) -> bool:
    """用 --target-size 按目标体积动态量化。参数顺序同上。"""
    log = log or (lambda *a: None)
    # 同上：没有 --target-size，按目标体积反算 bpw 再选档位
    if slots is None:
        raise ValueError("quantize_by_size 需要 slots 才能反算 bpw")
    bpw = target_mib_to_bpw(target_mib, slots)
    log(f"目标 {target_mib:.0f} MiB -> {bpw:.3f} bpw")
    # 复用 quantize_by_bpw 的完整逻辑（含档位选择 + 交错微调 + imatrix）
    return quantize_by_bpw(src_gguf, out_gguf, bpw, quantize_exe, log=log,
                           nthreads=nthreads, slots=slots,
                           imatrix_path=imatrix_path)
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", **_no_window_kwargs())
    ok = Path(out_gguf).exists() and Path(out_gguf).stat().st_size > 1024
    if not ok:
        blob = (r.stderr or r.stdout or "")
        log(f"动态量化失败(rc={r.returncode}):\n{blob[-800:]}")
    else:
        log(f"初始模型就绪 {Path(out_gguf).stat().st_size/1048576:.0f} MiB")
    return ok


def genes_from_gguf(path, slots: list[TensorSlot]) -> dict:
    """读一个已有 GGUF，提取它的 (张量 -> 类型) 作为基因。"""
    lr = gguf_lite.LiteReader(str(path))
    by = {t.name: G._GGML_TYPES[t.ggml_type].name for t in lr.tensors}
    genes = {}
    for s in slots:
        nm = by.get(s.name)
        if nm is None:
            genes[s.name] = s.src_type.name
        else:
            allowed = s.allowed_types()
            genes[s.name] = nm if nm in allowed else s.src_type.name
    return genes


# ============================================================ 磁盘

def free_gib(path) -> float:
    """返回 path 所在盘的剩余 GiB。"""
    import shutil
    try:
        return shutil.disk_usage(str(path)).free / (1024 ** 3)
    except OSError:
        return 0.0


def check_space(workdir, need_gib: float, log=None):
    """空间不够时给出明确提示而不是写到一半崩掉。"""
    free = free_gib(workdir)
    if free < need_gib:
        msg = (f"磁盘空间不足：{workdir} 只剩 {free:.2f} GiB，"
               f"预计需要 {need_gib:.2f} GiB。请清理后重试，或用 --pool-budget 限制池大小。")
        if log:
            log(msg)
        raise SystemExit(msg)



# ============================================================ 稀疏原位组装

class SparseAssembler(Assembler):
    """按 BF16 预留空间，之后只原位改写单个张量。

    相比 Assembler.assemble()（每次重写整个文件）：
      * 建一次文件（稀疏，实际占用≈0）
      * 之后每次改一层只写那一段
      * 磁盘占用 = 各层真实量化大小之和，不是 BF16 之和
    """

    def __init__(self, reader, slots, pool, log=None):
        super().__init__(reader, slots, pool, log)
        self._ti_pos = {}       # name -> tensor_info 里 type 字段的文件偏移
        self._data_off = {}     # name -> 数据区起始偏移（固定）
        self._reserve = {}      # name -> 预留字节数（BF16 大小）
        self._path = None
        self._last_genes = {}   # 上次写入的类型（单路径兼容）
        self._state = {}        # path -> {head_len, data_off, reserve, genes}
        self._head_len = 0

    def _reserve_bytes(self, slot) -> int:
        """预留空间 = max(BF16 大小, 源类型实际大小)，向上对齐。

        注意：norm 类张量源类型是 F32（4 B/元素），比 BF16 大一倍，
        必须按源类型大小预留，否则会与下一个张量重叠。
        """
        n_elem = slot.nrows * slot.n_per_row
        raw = max(n_elem * 2, slot.src_nbytes)      # BF16 或源类型，取大
        return (raw + self.align - 1) // self.align * self.align

    def prepare(self, genes: dict, out_path):
        """创建文件：head + tensor_info + 稀疏数据区。不写权重。

        offset 相对数据区起点（即 head 末尾），第一个张量 offset = 0。
        """
        import ga_sparse as SP

        out_path = Path(out_path)
        if out_path.exists():
            import time as _t
            for _i in range(30):
                try:
                    out_path.unlink()
                    break
                except PermissionError:
                    _t.sleep(0.2)
            else:
                raise PermissionError(
                    f"{out_path.name} 被其他进程占用，无法重建")

        # 1) 算每个张量的 offset
        #    稀疏模式：按 BF16 预留（固定 offset，可原位改写）
        #    紧凑模式：按当前 genes 的实际大小（无空洞，等价 Assembler）
        type_field_rel = []
        type_list = []
        off = 0
        for s in self.slots:
            if ENABLE_SPARSE:
                resv = self._reserve_bytes(s)
            else:
                tname0 = genes.get(s.name, s.src_type.name)
                try:
                    resv = s.nbytes_for(type_of(tname0))
                except Exception:
                    resv = self._reserve_bytes(s)
                if resv <= 0:
                    resv = self._reserve_bytes(s)
                resv = (resv + self.align - 1) // self.align * self.align
            self._reserve[s.name] = resv
            self._data_off[s.name] = off
            off += resv
        total_data = off

        # 2) 拼 tensor_info
        ti = bytearray()
        for s in self.slots:
            qt_name = genes.get(s.name, s.src_type.name)
            try:
                qt = type_of(qt_name)
            except Exception:
                qt = s.src_type
            type_list.append(qt)

            name = s.name.encode("utf-8")
            ti += struct.pack("<Q", len(name))
            ti += name
            shape = list(s.shape)
            ti += struct.pack("<I", len(shape))
            for d in shape:
                ti += struct.pack("<Q", d)
            type_field_rel.append(len(ti))
            ti += struct.pack("<I", int(qt))
            ti += struct.pack("<Q", self._data_off[s.name])

        # 3) 拼 head（与 Assembler 相同顺序）
        head = bytearray()
        head += struct.pack("<I", gguf.constants.GGUF_MAGIC)
        head += struct.pack("<I", gguf.constants.GGUF_VERSION)
        head += struct.pack("<Q", len(self.slots))
        head += struct.pack("<Q", self._n_kv)
        head += self._kv_bytes
        ti_base = len(head)
        head += ti
        head += b"\x00" * ((-len(head)) % self.align)

        # 4) type 字段的绝对偏移
        for s, rel in zip(self.slots, type_field_rel):
            self._ti_pos[s.name] = ti_base + rel

        # 5) 建文件（先写完整 head，再设稀疏和总长）
        out_path.write_bytes(bytes(head))
        if ENABLE_SPARSE:
            SP.make_sparse(out_path)
        SP.set_size(out_path, len(head) + total_data)
        self._head_len = len(head)

        self._path = out_path
        self._state[str(out_path)] = {
            "head_len": len(head),
            "data_off": dict(self._data_off),
            "reserve": dict(self._reserve),
            "ti_pos": dict(self._ti_pos),
            "genes": {},
        }
        self.log(f"预分配 {out_path.name}: head {len(head)/1024**2:.2f} MiB, "
                 f"逻辑 {(len(head)+total_data)/1024**3:.2f} GiB, "
                 f"实际 {SP.real_size(out_path)/1024**2:.2f} MiB")
        return out_path

    def finish(self):
        """把数据区之后可能存在的、超出实际内容的尾部截掉（可选）。

        llama.cpp 按 tensor_info 的 offset+size 读取，尾部多余不影响，
        所以这里不做任何事，保留 BF16 预留空间以便后续继续原位改写。
        """
        return self._path

    # ---------------------------------------------------- 兼容 Assembler

    def assemble(self, genes: dict, out_path) -> int:
        """与 Assembler.assemble 同签名：写出模型，返回字节数。

        同一路径复用：首次建文件+写全部，之后只写 genes 里变化的张量。
        多路径（并行槽位）各自维护独立状态。
        """
        import ga_sparse as SP

        global ENABLE_SPARSE

        out_path = Path(out_path)
        key = str(out_path)
        st = self._state.get(key)

        # 首次建文件前检查空间：不够就自动降级为紧凑模式
        if (st is None or not out_path.exists()) and ENABLE_SPARSE:
            need = 0
            for s_ in self.slots:
                tname_ = genes.get(s_.name, s_.src_type.name)
                try:
                    nb = s_.nbytes_for(type_of(tname_))
                except Exception:
                    nb = self._reserve_bytes(s_)
                need += max(nb, 0)
            need = int(need * 1.15)          # 15% 余量
            free = SP.free_bytes(out_path.parent if out_path.parent.exists()
                                 else out_path.anchor)
            if free < need:
                self.log(f"  [磁盘] 可用 {free/1048576:.0f} MiB < 需要 "
                         f"{need/1048576:.0f} MiB，本候选改用紧凑模式")
                ENABLE_SPARSE = False
                try:
                    self.prepare(genes, out_path)
                finally:
                    ENABLE_SPARSE = True
                st = self._state[key]
                for s_ in self.slots:
                    tname_ = genes.get(s_.name, s_.src_type.name)
                    if self.pool.has(s_.name, tname_):
                        self.write_tensor(s_.name, tname_)
                        st["genes"][s_.name] = tname_
                return out_path.stat().st_size

        if st is None or not out_path.exists():
            self.prepare(genes, out_path)
            st = self._state[key]
            for s_ in self.slots:
                tname = genes.get(s_.name, s_.src_type.name)
                if self.pool.has(s_.name, tname):
                    self.write_tensor(s_.name, tname)
                    st["genes"][s_.name] = tname
            return out_path.stat().st_size

        # 增量：只改变化的张量
        hl = st["head_len"]
        doff = st["data_off"]
        n = 0
        for s_ in self.slots:
            tname = genes.get(s_.name, s_.src_type.name)
            if st["genes"].get(s_.name) == tname:
                continue
            if not self.pool.has(s_.name, tname):
                continue
            data = self.pool.get(s_.name, tname)
            reserve = st["reserve"][s_.name]
            if data is None or len(data) > reserve:
                continue
            self.set_type(s_.name, tname, path=out_path)
            SP.write_at(out_path, hl + doff[s_.name], data)
            st["genes"][s_.name] = tname
            n += 1
        if n:
            self.log(f"  原位改写 {n} 个张量 -> {out_path.name}")
        return out_path.stat().st_size

    def _pool_types(self):
        return set(CANDIDATE_TYPES) if 'CANDIDATE_TYPES' in globals() else set()

    def set_type(self, name, tname, path=None):
        """只改 tensor_info 里的 type 字段（4 字节）。"""
        import ga_sparse as SP
        slot = self.slots[name] if isinstance(self.slots, dict) else \
               next((s for s in self.slots if s.name == name), None)
        qt = actual_type_for(slot, tname) if slot is not None else type_of(tname)
        use = path or self._path
        st = self._state.get(str(use)) if use else None
        tip = (st["ti_pos"] if st else self._ti_pos)
        SP.write_at(use, tip[name], struct.pack("<I", int(qt)))

    def write_tensor(self, name, tname):
        """只写该张量的权重字节（原位，不移动其他张量）。

        绝对偏移 = head_len + 相对偏移（_data_off 是相对数据区起点的）。
        """
        import ga_sparse as SP
        data = self.pool.get(name, tname)
        if data is None:
            raise RuntimeError(f"池里没有 {name}/{tname}")
        reserve = self._reserve[name]
        if len(data) > reserve:
            raise RuntimeError(
                f"{name} 的 {tname} 需要 {len(data)} B，"
                f"超出 BF16 预留 {reserve} B")
        self.set_type(name, tname)
        SP.write_at(self._path, self._head_len + self._data_off[name], data)
        return len(data)

    def update(self, genes: dict):
        """把 genes 里所有与当前不同的张量原位改写。"""
        n = 0
        for s in self.slots:
            tname = genes.get(s.name, s.src_type.name)
            if self.pool.has(s.name, tname):
                self.write_tensor(s.name, tname)
                n += 1
        self.log(f"原位更新 {n} 个张量")
        return n

