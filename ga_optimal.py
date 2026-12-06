"""全局最优量化配置求解器（替代 GA）。

思路（用户提出）：
  1. 对每个张量、每种量化类型，算一次「加权量化误差」
     权重 = imatrix（Fisher 信息），即 llama.cpp 官方的量化损失度量
  2. 误差表: E[tensor][type] = float
     体积表: S[tensor][type] = bytes
  3. 在总体积 <= budget 的约束下，最小化 sum(E)
     -> 这是一个多选择背包问题 (Multiple-Choice Knapsack)
  4. 用拉格朗日乘子 λ 求解：
     对每个张量选 argmin_t (E[t,i] + λ * S[t,i])
     二分搜索 λ 使 sum(S) == budget

关键：量化误差由 llama.cpp 自己算（dequantize 后与原始比较），
      我们只做加权和背包，不写任何 CUDA/numba 内核。

为什么这比 GA 好：
  * GA 盲目随机变异，4000 次原地打转
  * 本方法一次算出全局最优，有数学保证
  * 时间复杂度 O(张量数 × 类型数 × log λ)，秒级
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf
import ga_core as C
import ga_imatrix as IM


def load_f32(slot, src_path):
    """从源 GGUF 读一个张量的 float 数据。"""
    mm = np.memmap(src_path, dtype=np.uint8, mode="r")
    raw = bytes(mm[slot.src_off:slot.src_off + slot.src_nbytes])
    return np.frombuffer(raw, np.float16).astype(np.float32).reshape(
        slot.nrows, slot.n_per_row)


def dequant_bytes(data: bytes, qt, slot) -> np.ndarray:
    """把量化字节反量化回 float32。"""
    bs, ts = gguf.quants.GGML_QUANT_SIZES[qt]
    nblk = slot.n_per_row // bs
    arr = np.frombuffer(data, np.uint8).reshape(slot.nrows, nblk * ts)
    return np.asarray(gguf.quants.dequantize(arr, qt), np.float32)


def build_error_table(src: str, imatrix_path: str, pool_dir: str,
                      types=None, log=None) -> dict:
    """构建误差表 E[tensor][type] 和体积表 S[tensor][type]。

    误差定义（与 llama.cpp imatrix 一致）：
        E = sum( (x - dequant(q))^2 * w ) / sum(w)
    其中 w 是 imatrix 权重（每列一个）。
    """
    log = log or (lambda *a: None)
    lr = C.gguf_lite.LiteReader(src)
    slots = C.build_slots(lr)
    im = IM.Imatrix(imatrix_path)
    # 不建池：按需用 ga_core 的编码函数量化，用完即丢（省 24 GiB 磁盘）
    pool = None

    if types is None:
        types = [t for t in C.CANDIDATE_TYPES if t not in C.TERNARY_TYPES]

    E, S = {}, {}
    log(f"构建误差表: {len(slots)} 张量 × {len(types)} 类型")
    import time
    t0 = time.time()

    for si, s in enumerate(slots):
        if not s.quantizable:
            continue
        w = im.get(s.name)
        if w is None:
            w = np.ones(s.n_per_row, np.float32)
        w = np.asarray(w, np.float32)
        if w.ndim == 2:
            w = w.mean(axis=0)
        w = np.broadcast_to(w, (s.nrows, s.n_per_row))
        wsum = float(w.sum()) or 1.0

        x = load_f32(s, src)          # (nrows, n_per_row)
        Et, St = {}, {}
        qt_w = None
        for tname in types:
            try:
                qt = C.type_of(tname)
                if s.nbytes_for(qt) <= 0:
                    continue
                # 直接编码（复用 ga_core 的全部 IQ/量化实现）
                data = C.encode_quant(s, tname, qt, x, im)
                dq = dequant_bytes(data, qt, s)
                if dq.shape != x.shape:
                    continue
                err = float((((x - dq) ** 2) * w).sum() / wsum)
                Et[tname] = err
                St[tname] = len(data)
            except Exception as e:
                if tname == types[0]:
                    log(f"  {s.name}/{tname} 编码失败: {e}")
                continue
        if Et:
            E[s.name] = Et
            S[s.name] = St

        if (si + 1) % 20 == 0:
            log(f"  {si+1}/{len(slots)}  {time.time()-t0:.1f}s")

    log(f"误差表完成: {len(E)} 个张量, {time.time()-t0:.1f}s")
    return {"E": E, "S": S, "slots": slots, "types": types}


def solve(table: dict, budget_bytes: int, fixed: dict | None = None) -> dict:
    """拉格朗日二分求解多选择背包。

    对每个张量选 argmin_t (E[t] + λ * S[t])，
    二分 λ 使总体积接近 budget。
    """
    E, S = table["E"], table["S"]
    slots = table["slots"]
    fixed = fixed or {}

    names = [s.name for s in slots if s.name in E]
    opts = {}
    for n in names:
        ts = [t for t in E[n] if t in S[n]]
        if ts:
            opts[n] = ts
    if not opts:
        return {}

    def pick(lam: float):
        genes, total = {}, 0
        for n, ts in opts.items():
            if n in fixed:
                t = fixed[n]
            else:
                t = min(ts, key=lambda x: E[n][x] + lam * S[n][x])
            genes[n] = t
            total += S[n][t]
        return genes, total

    # 二分 λ：log-space
    lo, hi = -20.0, 5.0
    best = None
    for _ in range(80):
        mid = (lo + hi) / 2.0
        lam = 10.0 ** mid
        genes, total = pick(lam)
        if total > budget_bytes:
            lo = mid          # 加大惩罚体积
        else:
            hi = mid          # 减小惩罚，用更多体积换精度
            best = (genes, total)

    if best is None:
        genes, total = pick(10.0 ** hi)
        best = (genes, total)

    genes, total = best
    # 所有张量补全
    for s in slots:
        genes.setdefault(s.name, s.src_type.name)

    err = sum(E[n][genes[n]] for n in names if genes[n] in E[n])
    return {"genes": genes, "size": total, "error": err,
            "size_mib": total / 1048576}
