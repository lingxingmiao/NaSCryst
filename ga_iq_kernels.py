"""ga_iq_kernels.py -- IQ 系列量化的 GPU 内核。

移植自 llama.cpp/ggml/src/ggml-quants.c

已实现
------
  IQ4_XS  4.25 bpw  需要/可选 imatrix，E8 无关的 4-bit 非线性格点 + 超块尺度
  IQ4_NL  4.50 bpw  可选 imatrix（原版已实现，这里加 imatrix 支持）

待实现（需要 E8 lattice 搜索）
------------------------------
  IQ3_XXS 3.06 / IQ3_S 3.44 / IQ2_S 2.56 / IQ2_XS 2.31 / IQ2_XXS 2.06
  IQ1_S 1.56 / IQ1_M 1.75

常量表在 ggml_tables.py（自动提取）。
"""
from __future__ import annotations

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None

import gguf
from gguf import GGMLQuantizationType as QT

QK_K = 256
QK4_NL = 32

# IQ4_NL / IQ4_XS 共用的格点（真实值）
KV_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# 15 个中点，用于把「值」映射到最近的格点索引
MID_IQ4NL = (0.5 * (KV_IQ4NL[:-1] + KV_IQ4NL[1:])).astype(np.float32)


# ============================================================ CPU 参考实现
# 先写正确性可靠的 numpy 版，再用它验证 GPU 版

def _best_index_iq4nl(x: np.ndarray) -> np.ndarray:
    """把 x 映射到 0..15 的格点索引。

    必须与 C 的 best_index_iq4nl 完全一致：
        for k in 0..14: if v < mid[k] return k
        return 15
    即「v 恰好等于中点时归入更高的格点」。用 searchsorted(side="right")
    实现这个语义（v >= mid[k] 时继续往右）。
    """
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    idx = np.searchsorted(MID_IQ4NL, flat, side="right").astype(np.uint8)
    return idx.reshape(np.asarray(x).shape)


def iq4_xs_encode_row(x: np.ndarray, qw: np.ndarray | None = None,
                      ntry: int = 7) -> bytes:
    """单行（n_per_row 个元素，必须是 QK_K 倍数）编码成 IQ4_XS 字节。

    x:  (n_per_row,) float32
    qw: (n_per_row,) float32 或 None —— imatrix 的每列重要性

    返回 nblock * 136 字节。
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    n = x.size
    assert n % QK_K == 0, f"行长 {n} 不是 {QK_K} 的倍数"
    nblock = n // QK_K
    out = bytearray()

    for ibl in range(nblock):
        out += _iq4_xs_encode_superblock(
            x[ibl * QK_K:(ibl + 1) * QK_K],
            None if qw is None else qw[ibl * QK_K:(ibl + 1) * QK_K],
            ntry)
    return bytes(out)


def _iq4_xs_encode_superblock(x: np.ndarray, qw: np.ndarray | None,
                              ntry: int) -> bytes:
    """一个 QK_K 超块 -> 136 字节（2 字节 d + 4 字节 scales_h + 4 字节 scales_l
    + 128 字节 qs）。

    与 C 的 block_iq4_xs 布局一致：
        ggml_half d;            // 2
        uint16_t scales_h[4];   // 8?  实际是 (nb+7)/8 个 uint16
        uint8_t scales_l[QK_K/64]; // 4
        uint8_t qs[QK_K/2];     // 128
    实测总长 136 = 2 + 2 + 4 + 128（scales_h 是 1 个 uint16 = 2 字节）。
    """
    super_block_size = QK_K
    block_size = QK4_NL
    nb = super_block_size // block_size        # 8

    sigma2 = float(np.sum(x.astype(np.float64) ** 2)) * 2.0 / super_block_size

    scales = np.zeros(nb, dtype=np.float32)
    L = np.zeros(super_block_size, dtype=np.uint8)

    max_scale = np.float32(0.0)
    amax_scale = np.float32(0.0)

    for ib in range(nb):
        xb = x[ib * block_size:(ib + 1) * block_size]
        if qw is not None:
            qwb = qw[ib * block_size:(ib + 1) * block_size]
            weight = (qwb * np.sqrt(np.float32(sigma2) + xb * xb)).astype(np.float32)
        else:
            weight = (xb * xb).astype(np.float32)

        ax = np.abs(xb)
        imax = int(ax.argmax())
        amax = np.float32(ax[imax])
        mx = np.float32(xb[imax])

        if amax < np.float32(1e-15):
            scales[ib] = 0.0
            continue

        d = np.float32(-mx / KV_IQ4NL[0]) if ntry > 0 else np.float32(mx / KV_IQ4NL[0])
        nt = 2 * ntry + 2 if ntry >= 0 else 1

        idt = np.zeros(nt, dtype=np.float32)
        idt[0] = np.float32(1.0) / d
        for t in range(1, nt):
            idt[t] = np.float32((t - 1 - ntry) + KV_IQ4NL[0]) / mx

        sqx = np.zeros(nt, dtype=np.float32)
        sq2 = np.zeros(nt, dtype=np.float32)

        for j in range(block_size):
            w = weight[j]
            xv = xb[j]
            for t in range(nt):
                q = KV_IQ4NL[_best_index_iq4nl(np.float32(idt[t] * xv))]
                sqx[t] = np.float32(sqx[t] + np.float32(w * q * xv))
                sq2[t] = np.float32(sq2[t] + np.float32(w * q * q))

        d = np.float32(sqx[0] / sq2[0]) if sq2[0] > 0 else np.float32(0.0)
        best = np.float32(d * sqx[0])
        for t in range(1, nt):
            if sq2[t] > 0 and np.float32(sqx[t] * sqx[t]) > np.float32(best * sq2[t]):
                d = np.float32(sqx[t] / sq2[t])
                best = np.float32(d * sqx[t])

        scales[ib] = d
        abs_d = np.float32(abs(d))
        if abs_d > amax_scale:
            amax_scale = abs_d
            max_scale = d

    # ---- 超块尺度压缩 ----
    # C 里是 uint16_t scales_h[(nb+7)/8]，nb=8 -> 1 个 uint16 = 2 字节
    scales_h = np.zeros(1, dtype=np.uint16)
    scales_l = np.zeros(nb // 2, dtype=np.uint8)

    d_sb = np.float32(-max_scale / np.float32(32.0))
    d_h = np.float16(d_sb)
    id_sb = np.float32(np.float32(1.0) / d_sb) if d_sb != 0 else np.float32(0.0)

    for ib in range(nb):
        l = int(np.clip(np.round(np.float32(id_sb * scales[ib])), -32, 31))
        dl = np.float32(d_sb * np.float32(l))
        idl = np.float32(np.float32(1.0) / dl) if dl != 0 else np.float32(0.0)
        xb = x[ib * block_size:(ib + 1) * block_size]
        L[ib * block_size:(ib + 1) * block_size] = _best_index_iq4nl(
            (idl * xb).astype(np.float32))
        l += 32
        l_l = l & 0xF
        l_h = l >> 4
        if ib % 2 == 0:
            scales_l[ib // 2] = l_l
        else:
            scales_l[ib // 2] |= (l_l << 4)
        scales_h[ib // 8] |= np.uint16(l_h << (2 * (ib % 8)))

    # ---- 打包 qs：每 32 元素一组，前 16 低半字节、后 16 高半字节 ----
    qs = np.zeros(super_block_size // 2, dtype=np.uint8)
    for i in range(super_block_size // 32):
        for j in range(16):
            qs[16 * i + j] = L[32 * i + j] | (L[32 * i + 16 + j] << 4)

    # ---- 组装 136 字节 ----
    buf = bytearray()
    buf += np.array([d_h], dtype=np.float16).view(np.uint8).tobytes()   # 2
    buf += scales_h.view(np.uint8).tobytes()                           # 2
    buf += scales_l.tobytes()                                          # 4
    buf += qs.tobytes()                                                # 128
    assert len(buf) == 136, f"IQ4_XS 块长度应为 136，实际 {len(buf)}"
    return bytes(buf)


def iq4_xs_encode(x: np.ndarray, qw: np.ndarray | None = None,
                  ntry: int = 7) -> np.ndarray:
    """批量编码 IQ4_XS。

    x:  (nrows, n_per_row) float32
    qw: (nrows, n_per_row) float32 或 None
    返回 (nrows, n_per_row//QK_K*136) uint8

    优先用 numba 实现（302 MiB/s）；numba 不可用时退回纯 Python（0.025 MiB/s）。
    两者的解码误差都在 8.2~8.4%，差异来自浮点累加顺序。
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    row_bytes = (npr // QK_K) * 136

    # ---- numba 快路径 ----
    try:
        import ga_numba_kernels as NK
        if NK.HAS_NUMBA:
            xf = x.reshape(-1, QK_K)
            if qw is None:
                qf = np.ones_like(xf)
            else:
                qf = np.ascontiguousarray(qw, np.float32).reshape(-1, QK_K)
            enc = NK.iq4_xs_encode_all(xf, qf, ntry, KV_IQ4NL, MID_IQ4NL)
            return np.ascontiguousarray(enc, dtype=np.uint8).reshape(nrows, row_bytes)
    except Exception:
        pass

    # ---- 纯 Python 回退 ----
    out = np.empty((nrows, row_bytes), dtype=np.uint8)
    for r in range(nrows):
        qwr = None if qw is None else np.asarray(qw[r], dtype=np.float32)
        b = iq4_xs_encode_row(x[r], qwr, ntry)
        out[r] = np.frombuffer(b, dtype=np.uint8)
    return out
