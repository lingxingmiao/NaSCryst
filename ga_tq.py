"""ga_tq.py -- TQ1_0 / TQ2_0 三值量化（BitNet b1.58 风格）。

TQ1_0 (1.6875 bpw, 54 字节/256元素):
    d: fp16 (2 字节)
    qs: 48 字节，每字节 5 个三值（3^5 = 243 -> 映射到 0~255）
    qh: 4 字节，每字节 4 个三值（3^4 = 81 -> 映射到 0~127）

TQ2_0 (2.0625 bpw, 66 字节/256元素):
    d: fp16 (2 字节)
    qs: 64 字节，每字节 4 个 2-bit 三值（-1,0,1 -> 0,1,2）

共同点：
  scale = max(|x|)，无 imatrix，无格点搜索 —— 算法极简
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

QK_K = 256

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


def _f16_bytes(d: np.ndarray) -> np.ndarray:
    """float32 数组 -> float16 位（numpy 版）。"""
    return d.astype(np.float16).view(np.uint8)


# ============================================================ TQ2_0

def tq2_0_encode_rows(x: np.ndarray) -> np.ndarray:
    """(nrows, n_per_row) float32 -> (nrows, nblk*66) uint8。

    每 256 元素块：
        d = max|x|  (fp16)
        qs[j] 装 4 个元素：xi = round(x*id)+1 ∈ {0,1,2}，2-bit 各占一位
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    xb = x.reshape(nrows * nblk, QK_K)

    amax = np.abs(xb).max(axis=1).astype(np.float32)
    d = amax
    inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, np.float32(1.0)),
                   np.float32(0.0)).astype(np.float32)

    # xi = lround(x*inv) + 1，落在 0..2
    xi = np.rint(xb * inv[:, None]).astype(np.int32) + 1
    np.clip(xi, 0, 2, out=xi)

    # 排列：2 段 x 4 层 x 32 元素
    # 元素索引 = seg*128 + l*32 + m
    # qs[seg*32 + m] 的第 l 个 2-bit = xi[元素索引]
    M = xi.shape[0]
    xr = xi.reshape(M, 2, 4, 32)          # (M, seg, layer, m)
    qs = np.zeros((M, 64), np.uint8)
    for seg in range(2):
        for l in range(4):
            qs[:, seg * 32:(seg + 1) * 32] |= (
                xr[:, seg, l, :].astype(np.uint8) << (2 * l))

    d16 = _f16_bytes(d).reshape(-1, 2)
    out = np.concatenate([qs, d16], axis=1)
    return out.reshape(nrows, nblk * 66)


# ============================================================ TQ1_0

if HAS_NUMBA:
    @njit(parallel=True, cache=True, fastmath=False)
    def tq1_0_encode_all(xb, nblk):
        """xb: (M, QK_K) float32 -> (M, 54) uint8。"""
        M = xb.shape[0]
        out = np.zeros((M, 54), np.uint8)
        for m in prange(M):
            # d = max|x|
            amax = np.float32(0.0)
            for j in range(QK_K):
                v = xb[m, j]
                if v < 0:
                    v = -v
                if v > amax:
                    amax = v
            d = amax
            idv = np.float32(0.0) if d == 0 else np.float32(1.0) / d

            # fp16 d 放最后 2 字节
            bits = _f16_bits(d)
            out[m, 52] = np.uint8(bits & np.uint16(0xFF))
            out[m, 53] = np.uint8((bits >> np.uint16(8)) & np.uint16(0xFF))

            # qs[0:48]：每字节 5 个三值，按 32 一组的 5 层交错
            # C: for j in 0..47 step 32: for m2 in 0..31:
            #       for n in 0..4: xi = lround(x[m2 + n*32]*id)+1; q = q*3 + xi
            #       q = (q*256 + 242)/243
            p = 0
            j = 0
            while j < 48:
                step = 32 if (48 - j) >= 32 else 16
                for m2 in range(step):
                    q = 0
                    for n in range(5):
                        xi = int(round(float(xb[m, p + m2 + n * step] * idv))) + 1
                        q = q * 3 + xi
                    q = (q * 256 + 242) // 243
                    out[m, j + m2] = np.uint8(q & 0xFF)
                p += 5 * step
                j += step

            # qh[48:52]：每字节 4 个三值
            for jj in range(4):
                q = 0
                for mm in range(4):
                    xi = int(round(float(xb[m, p + jj + mm * 4] * idv))) + 1
                    q = q * 3 + xi
                q = q * 3
                q = (q * 256 + 242) // 243
                out[m, 48 + jj] = np.uint8(q & 0xFF)
        return out

    @njit(cache=True, fastmath=False)
    def _f16_bits(v):
        f = np.float32(v)
        ui = f.view(np.uint32)
        sign = (ui >> np.uint32(16)) & np.uint32(0x8000)
        expo = (ui >> np.uint32(23)) & np.uint32(0xFF)
        mant = ui & np.uint32(0x7FFFFF)
        if expo == np.uint32(0xFF):
            if mant != np.uint32(0):
                return np.uint16(sign | np.uint32(0x7E00))
            return np.uint16(sign | np.uint32(0x7C00))
        e = np.int32(expo) - 127 + 15
        if e >= 0x1F:
            return np.uint16(sign | np.uint32(0x7C00))
        if e <= 0:
            if e < -10:
                return np.uint16(sign)
            m = mant | np.uint32(0x800000)
            sh = np.uint32(14 - e)
            half = np.uint32(1) << (sh - np.uint32(1))
            m = (m + half) >> sh
            return np.uint16(sign | m)
        m = mant + np.uint32(0x1000)
        if m & np.uint32(0x800000):
            m = np.uint32(0)
            e += 1
            if e >= 0x1F:
                return np.uint16(sign | np.uint32(0x7C00))
        return np.uint16(sign | (np.uint32(e) << np.uint32(10)) | (m >> np.uint32(13)))


def tq1_0_encode_rows(x: np.ndarray) -> np.ndarray:
    """(nrows, n_per_row) float32 -> (nrows, nblk*54) uint8。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    xb = x.reshape(nrows * nblk, QK_K)
    if HAS_NUMBA:
        enc = tq1_0_encode_all(xb, nblk)
        return enc.reshape(nrows, nblk * 54)
    # 纯 numpy 回退
    out = np.zeros((xb.shape[0], 54), np.uint8)
    amax = np.abs(xb).max(axis=1).astype(np.float32)
    inv = np.where(amax > 0, np.float32(1.0) / amax, np.float32(0.0))
    d16 = _f16_bytes(amax).reshape(-1, 2)
    out[:, 52:54] = d16
    for m in range(xb.shape[0]):
        v = xb[m] * inv[m]
        xi = np.rint(v).astype(np.int32) + 1
        np.clip(xi, 0, 2, out=xi)
        p = 0
        j = 0
        while j < 48:
            step = 32 if (48 - j) >= 32 else 16
            for m2 in range(step):
                q = 0
                for n in range(5):
                    q = q * 3 + int(xi[p + m2 + n * step])
                out[m, j + m2] = ((q * 256 + 242) // 243) & 0xFF
            p += 5 * step
            j += step
        for jj in range(4):
            q = 0
            for mm in range(4):
                q = q * 3 + int(xi[p + jj + mm * 4])
            q = (q * 3 * 256 + 242) // 243
            out[m, 48 + jj] = q & 0xFF
    return out.reshape(nrows, nblk * 54)


def tq_encode(x: np.ndarray, tname: str) -> np.ndarray:
    if tname == "TQ1_0":
        return tq1_0_encode_rows(x)
    if tname == "TQ2_0":
        return tq2_0_encode_rows(x)
    raise ValueError(tname)
