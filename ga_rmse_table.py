"""生成全模型 RMSE 表：每个 (张量, 量化类型) 的平方误差和 + 字节数。

表结构
------
{
  "meta": {...},
  "tensor_names": [...],        # 225 个名字（顺序固定）
  "types": [...],               # 23 种类型
  "data": {
     "<tensor_name>": {
        "<type>": {"err2": float, "size": int, "rel_rmse": float}
     }
  }
}

err2 = Σ (x - dequant(quant(x)))²   （x 是原始 F16 权重的 float32 值）
size = 量化后的实际 nbytes

注意
----
* IQ 类型用 imatrix（ga_imatrix.Imatrix，与 encode_quant 一致）；
* K-quant 混合档走 ga_kquant 的官方 C 量化器（100% 字节一致）；
* 固定张量（norm / rope 等）只有 src_type 一行，其余类型缺项由优化器跳过；
* 纯数值计算，不调 llama-perplexity。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, r"E:\llama.cpp\gguf-py")

import gguf
from gguf import GGMLQuantizationType as QT

import gguf_lite
import ga_core as C
import ga_imatrix as IM

# 23 种量化类型（21 种已在 sensitivity.json 验证 + IQ3_S + TQ1_0）
TYPES_23 = [
    "Q1_0", "IQ1_S", "TQ1_0", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "Q2_K", "IQ3_XXS", "Q3_K", "IQ3_S", "IQ4_XS", "MXFP4", "IQ4_NL",
    "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q5_K", "Q5_1", "Q6_K", "F8_E4M3",
    "Q8_0",
]

SRC_DEFAULT = r"C:\Users\FengMang\Downloads\Hy-MT3-1.8B.f16.gguf"
IMX_DEFAULT = r"Z:\sens\imatrix.gguf"


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def src_to_f32(raw: bytes, slot) -> np.ndarray:
    """把源张量字节解析为 (nrows, n_per_row) float32。"""
    st = int(slot.src_type)
    if st == int(QT.F32):
        arr = np.frombuffer(raw, np.float32)
    elif st == int(QT.F16):
        arr = np.frombuffer(raw, np.float16).astype(np.float32)
    elif st == int(QT.BF16):
        u = np.frombuffer(raw, np.uint16).astype(np.uint32)
        arr = (u << 16).view(np.float32)
    else:
        arr = np.frombuffer(raw, np.float16).astype(np.float32)
    return np.ascontiguousarray(arr.reshape(slot.nrows, slot.n_per_row))


def dequant_err2(data: bytes, qt: QT, x: np.ndarray) -> float:
    # 标量类型（F32/F16/BF16）gguf.quants.dequantize 不认识，
    # 按 dtype 手动解析。
    if qt == QT.F32:
        dq = np.frombuffer(data, np.float32).reshape(-1).astype(np.float32)
    elif qt == QT.F16:
        dq = np.frombuffer(data, np.float16).reshape(-1).astype(np.float32)
    elif qt == QT.BF16:
        u = np.frombuffer(data, np.uint16).astype(np.uint32)
        dq = (u << 16).view(np.float32).reshape(-1)
    else:
        arr = np.frombuffer(data, np.uint8)
        dq = np.asarray(gguf.quants.dequantize(arr, qt), np.float32).reshape(-1)
    if dq.size != x.size:
        raise RuntimeError(f"反量化元素数 {dq.size} != 源 {x.size} ({qt.name})")
    return float(np.sum((x.reshape(-1) - dq) ** 2, dtype=np.float64))


def build_table(src: str, imatrix: str | None, out_path: str, types=None,
                resume: bool = True, log_fn=None):
    lp = log_fn or log
    types = list(types or TYPES_23)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lr = gguf_lite.LiteReader(src)
    slots = C.build_slots(lr)
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    im = IM.Imatrix(imatrix, log=lp) if imatrix else None

    def im_rows(name, nrows, npr):
        # imatrix=None -> 返回 None，encode_quant 自动走 uniform-qw 分支
        if im is None or not im.has(name):
            return None
        v = im.get(name)
        if v is None or v.size != npr:
            return None
        return np.tile(v.astype(np.float32), (nrows, 1))

    # 断点恢复
    data = {}
    if resume and out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8")).get("data", {})
            lp(f"断点恢复：已有 {sum(len(v) for v in data.values())} 条")
        except Exception:
            data = {}

    t0 = time.time()
    n_done = 0
    for si, s in enumerate(slots):
        name = s.name
        quantizable = s.quantizable and s.n_per_row % 256 == 0
        # 固定张量只记录源类型
        want = types if quantizable else [s.src_type.name]
        want = [t for t in want if f"{name}|{t}" not in data] if resume else want
        if not want:
            continue

        raw = bytes(mm[s.src_off:s.src_off + s.src_nbytes])
        f32 = src_to_f32(raw, s)
        mag2 = float(np.sum(f32.astype(np.float64) ** 2))

        row = data.setdefault(name, {})
        for t in want:
            try:
                if t == s.src_type.name:
                    # 固定/源类型（F32 norm 等）：err2=0，size=源字节数
                    enc = raw
                    qt = s.src_type
                else:
                    qt = C.actual_type_for(s, t)
                    enc = C.encode_quant(s, t, qt, f32, im_rows=im_rows)
                e2 = dequant_err2(enc, qt, f32)
                row[t] = {
                    "err2": e2,
                    "size": len(enc),
                    "rel_rmse": float(np.sqrt(e2 / mag2)) if mag2 > 0 else 0.0,
                }
                n_done += 1
            except Exception as e:
                lp(f"  [失败] {name}|{t}: {type(e).__name__}: {e}")

        if (si + 1) % 10 == 0 or si + 1 == len(slots):
            el = time.time() - t0
            rate = n_done / max(el, 1)
            lp(f"{si+1}/{len(slots)} 张量，新增 {n_done} 条，"
               f"{rate:.1f} 条/s，已用 {el/60:.1f} 分")
            # 每 10 张量落盘一次（断点续算）
            payload = {
                "meta": {
                    "src": src, "imatrix": imatrix, "types": types,
                    "n_tensors": len(slots), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                "tensor_names": [s.name for s in slots],
                "types": types,
                "data": data,
            }
            out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    payload = {
        "meta": {
            "src": src, "imatrix": imatrix, "types": types,
            "n_tensors": len(slots), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "tensor_names": [s.name for s in slots],
        "types": types,
        "data": data,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    total = sum(len(v) for v in data.values())
    lp(f"完成：{len(slots)} 张量，{total} 条记录，"
       f"耗时 {(time.time()-t0)/60:.1f} 分钟 -> {out}")
    return payload


def main():
    p = argparse.ArgumentParser(description="生成全模型 RMSE 表")
    p.add_argument("--src", default=SRC_DEFAULT)
    p.add_argument("--imatrix", default=IMX_DEFAULT,
                   help="imatrix.gguf；传 'none' 表示无 imatrix（uniform-qw IQ）")
    p.add_argument("--out", default=r"Z:\sens\rmse_table.json")
    p.add_argument("--backup", default=r"E:\LlamaFactory\rmse_table.json")
    p.add_argument("--no-resume", action="store_true")
    a = p.parse_args()
    imx = None if str(a.imatrix).lower() in ("none", "no", "") else a.imatrix

    payload = build_table(a.src, imx, a.out, resume=not a.no_resume)
    # E 盘备份（大表不大，几 MB）
    bp = Path(a.backup)
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    log(f"备份 -> {bp}")


if __name__ == "__main__":
    main()
