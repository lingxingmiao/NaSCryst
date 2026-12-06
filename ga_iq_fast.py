"""ga_iq_fast.py -- IQ 量化的向量化实现。

为什么要重写
------------
朴素实现每 32 个元素做一次 Python 循环（13 个 scale 候选 x 4 个 8 元组），
单块 167 ms，真实模型上跑不完。

优化思路
--------
邻居列表本是不等长的（IQ2_XXS 中位 6、最大 150），逐条 Python 循环极慢。
把邻居表**补零到统一长度**做成稠密矩阵后，一次 numpy 运算就能算完
整批组的所有候选距离：

    coords:  (65536, L, 8)  每个索引的 L 个邻居坐标
    mask:    (65536, L)     哪些是真实邻居
    d2 = sum(w * (scale*coords - x)^2)  ->  (G, L)  argmin 即最优

G=8 元组数，L=最大邻居数，全部向量化。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf
from gguf import GGMLQuantizationType as QT

import ga_iq_tables as GT

QK_K = 256
GROUP_MAX_EPS = 1e-15


# ============================================================ 原语

def nearest_int(x):
    """ggml nearest_int：round-half-to-EVEN。"""
    a = np.asarray(x, dtype=np.float32)
    v = a + np.float32(12582912.0)
    i = v.view(np.int32)
    return (i & 0x007FFFFF) - 0x00400000


# ============================================================ 稠密邻居表

class DenseGrid:
    """把稀疏的 (map, offsets, neighbours) 展开成按索引查询的邻居表。

    注意：不能预先把 65536 x Lmax x 8 全部展开（那是几百 MB 且构建极慢）。
    这里只保留 (65536, Lmax) 的索引矩阵和 mask，坐标按需 gather。
    Lmax 取实际最大值，IQ2_XXS 是 150、IQ2_S 只有 70。
    """

    def __init__(self, name: str, cache_dir=None):
        self.name = name
        tab = GT.load_or_build(name, cache_dir or r"I:\ga_iq_tables",
                               log=lambda *a: None)
        self.tab = tab
        self.map = tab["map"]
        codes = GT.grid_points(name)                    # (gsize, 8) 值域 1/3/5/7
        self.codes = codes.astype(np.int16)
        self.coords = codes.astype(np.float32)          # 搜索用坐标 p
        self.gsize = codes.shape[0]

        # 格点下标 -> 2-bit 码
        self.L_of = ((codes.astype(np.int32) - 1) // 2).astype(np.int8)

        off = tab["offsets"]
        nb = tab["neighbours"]
        starts = off[off >= 0]
        order = np.argsort(starts)
        starts = starts[order]
        ends = np.append(starts[1:], nb.size)
        lens = ends - starts
        self.Lmax = int(lens.max()) if lens.size else 1

        kmap_size = self.map.size
        dense = np.zeros((kmap_size, self.Lmax), dtype=np.int32)
        mask = np.zeros((kmap_size, self.Lmax), dtype=bool)

        neg = np.nonzero(self.map < 0)[0]
        # 用 searchsorted 一次定位所有索引的邻居区间
        ks = np.searchsorted(starts, -self.map[neg] - 1)
        ok = (ks < starts.size)
        for t, i in enumerate(neg):
            k = int(ks[t])
            if not ok[t] or starts[k] != (-self.map[i] - 1):
                continue
            arr = nb[starts[k]:ends[k]]
            dense[i, :arr.size] = arr
            mask[i, :arr.size] = True

        pos = np.nonzero(self.map >= 0)[0]
        dense[pos, 0] = self.map[pos]
        mask[pos, 0] = True

        self.dense_idx = dense
        self.dense_mask = mask

    def coords_for(self, us: np.ndarray):
        """us: (G,) 索引 -> (G, Lmax, 8) 坐标矩阵。"""
        idx = self.dense_idx[us]                        # (G, Lmax)
        return self.coords[idx]                         # (G, Lmax, 8)

    def mask_for(self, us: np.ndarray):
        return self.dense_mask[us]


# ============================================================ 向量化搜索

def search_best(dg: DenseGrid, us: np.ndarray, xval: np.ndarray,
                weight: np.ndarray, scale: np.ndarray):
    """整批搜索最优格点。

    us:     (G,) int32   每个 8 元组的 2-bit 索引
    xval:   (G, 8) 目标值（已取绝对值）
    weight: (G, 8) 权重
    scale:  (G,)   尺度

    返回 (grid_idx (G,), L (G, 8))
    """
    idx = dg.dense_idx[us]                              # (G, Lmax)
    mask = dg.dense_mask[us]                            # (G, Lmax)
    coords = dg.coords[idx]                             # (G, Lmax, 8)

    diff = coords * scale[:, None, None] - xval[:, None, :]
    d2 = np.sum(weight[:, None, :] * diff * diff, axis=2)   # (G, Lmax)
    d2 = np.where(mask, d2, np.float32(np.inf))

    j = np.argmin(d2, axis=1)                           # (G,)
    gi = idx[np.arange(us.size), j]                     # (G,)
    return gi, dg.L_of[gi]


# ============================================================ make_qp_quants（向量化）

def make_qp_quants_batch(x: np.ndarray, w: np.ndarray, nmax: int):
    """向量化 make_qp_quants。x/w: (G, n) 非负。

    返回 (scale (G,), L (G, n) uint8)
    """
    G, n = x.shape
    mx = x.max(axis=1).astype(np.float32)
    zero = mx < np.float32(GROUP_MAX_EPS)
    safe_mx = np.where(zero, np.float32(1.0), mx).astype(np.float32)

    def mse(isc):
        l = np.minimum(nmax, nearest_int(isc[:, None] * x)).astype(np.float32)
        sc = np.float32(1.0) / isc
        diff = x - sc[:, None] * l
        return np.sum(w * diff * diff, axis=1, dtype=np.float32)

    isc = np.float32(nmax) / safe_mx
    best = mse(isc)

    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        isc2 = (np.float32(0.1 * is_) + np.float32(nmax)) / safe_mx
        m = mse(isc2)
        better = m < best
        best = np.where(better, m, best)
        isc = np.where(better, isc2, isc)

    l = np.minimum(nmax, nearest_int(isc[:, None] * x)).astype(np.int32)
    L = l.astype(np.uint8)
    lf = l.astype(np.float32)
    sumlx = np.sum(w * x * lf, axis=1, dtype=np.float32)
    suml2 = np.sum(w * lf * lf, axis=1, dtype=np.float32)

    for _ in range(5):
        changed_any = False
        for i in range(n):
            wi = w[:, i]
            xi = x[:, i]
            li = L[:, i].astype(np.float32)
            slx = (sumlx - wi * xi * li).astype(np.float32)
            sl2 = (suml2 - wi * li * li).astype(np.float32)
            ok = (slx > 0) & (sl2 > 0)
            s2s = np.where(ok, sl2, np.float32(1.0)).astype(np.float32)
            sxs = np.where(ok, slx, np.float32(1.0)).astype(np.float32)
            new_l = np.minimum(nmax, nearest_int(xi * s2s / sxs)).astype(np.int32)
            new_l = np.clip(new_l, 0, nmax)
            cand = ok & (new_l != L[:, i])
            if not np.any(cand):
                continue
            nlf = new_l.astype(np.float32)
            slx2 = (slx + wi * xi * nlf).astype(np.float32)
            sl22 = (sl2 + wi * nlf * nlf).astype(np.float32)
            acc = cand & (np.float32(slx2 * slx2) * suml2 >
                          np.float32(sumlx * sumlx) * sl22)
            if np.any(acc):
                L = np.where(acc[:, None] & (np.arange(n)[None, :] == i),
                             new_l[:, None].astype(np.uint8), L).astype(np.uint8)
                sumlx = np.where(acc, slx2, sumlx).astype(np.float32)
                suml2 = np.where(acc, sl22, suml2).astype(np.float32)
                changed_any = True
        if not changed_any:
            break

    nzs = suml2 > 0
    s2s = np.where(nzs, suml2, np.float32(1.0)).astype(np.float32)
    scale = np.where(nzs, sumlx / s2s, np.float32(0.0)).astype(np.float32)
    scale = np.where(zero, np.float32(0.0), scale).astype(np.float32)
    return scale, L


# ============================================================ IQ2_XXS 向量化

def iq2_xxs_encode_batch(x: np.ndarray, qw: np.ndarray, cache_dir=None):
    """向量化 IQ2_XXS 编码。

    x, qw: (nrows, n_per_row) float32
    返回 (nrows, n_per_row//256*66) uint8
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    kMaxQ = 3
    n_ib = QK_K // 32                     # 8

    dg = _get_dense("IQ2_XXS", cache_dir)

    # 摊平成 (nrows*nblk, 256)
    xb_all = x.reshape(-1, QK_K)
    wb_all = qw.reshape(-1, QK_K)
    M = xb_all.shape[0]

    out = np.zeros((M, 66), dtype=np.uint8)

    sigma2 = np.sum(xb_all * xb_all, axis=1, dtype=np.float32) / np.float32(QK_K)

    # 逐超块处理，但块内所有组向量化
    # 先把每个超块拆成 8 个 32 元素组 -> G = M*8
    xg = xb_all.reshape(M, n_ib, 32)
    wg = wb_all.reshape(M, n_ib, 32)
    s2 = np.repeat(sigma2, n_ib).reshape(M, n_ib)

    weight = (wg * np.sqrt(s2[..., None] + xg * xg)).astype(np.float32)   # (M,8,32)
    xval = np.abs(xg).astype(np.float32)

    # 符号：每组 8 个，负数翻正；奇数个负数时翻掉权重最小的
    signs = np.zeros((M, n_ib, 4), dtype=np.uint8)
    neg = xg < 0
    blk = neg.reshape(M, n_ib, 4, 8)
    nflip = blk.sum(axis=3).astype(np.int32)
    s_bits = np.zeros((M, n_ib, 4), dtype=np.uint8)
    for i in range(8):
        s_bits |= (blk[..., i].astype(np.uint8) << i)
    odd = (nflip % 2) == 1
    if np.any(odd):
        wv = (weight.reshape(M, n_ib, 4, 8) * xg.reshape(M, n_ib, 4, 8) ** 2)
        imin = np.argmin(wv, axis=3)
        mm, ii, kk = np.nonzero(odd)
        for a, b, c in zip(mm, ii, kk):
            j = int(imin[a, b, c])
            xval[a, b, 4 * c + j] = -xval[a, b, 4 * c + j]
            s_bits[a, b, c] ^= np.uint8(1 << j)
    signs = s_bits & 127

    # 摊平成组维度 G = M*8
    G = M * n_ib
    xv = xval.reshape(G, 32)
    wv = weight.reshape(G, 32)
    waux = np.sqrt(wv).astype(np.float32)
    sg = signs.reshape(G, 4)

    # 每组 32 元素 -> 4 个 8 元组
    x8 = xv.reshape(G, 4, 8)
    w8 = waux.reshape(G, 4, 8)

    # make_qp_quants 得到初值
    scale0, _ = make_qp_quants_batch(xv, wv, kMaxQ + 1)
    eff = (scale0 * np.float32(kMaxQ)).astype(np.float32)
    valid = eff > 0

    Q = 4 * G                                   # 所有 8 元组
    x8f = x8.reshape(Q, 8)
    w8f = w8.reshape(Q, 8)
    efff = np.repeat(eff, 4)

    best = np.zeros(G, dtype=np.float32)
    Lbest = np.zeros((G, 32), dtype=np.uint8)
    scale_best = scale0.copy()
    L_prev = np.full((G, 32), -1, dtype=np.int16)

    for is_ in range(-6, 7):
        idv = ((np.float32(2 * kMaxQ - 1) + np.float32(0.1) * np.float32(is_))
               / np.where(valid, eff, np.float32(1.0))).astype(np.float32)
        ts = (np.float32(1.0) / idv).astype(np.float32)

        # 初值 L（0..kMaxQ-1）
        l0 = nearest_int(np.float32(0.5) * (idv[:, None] * xv - np.float32(1.0)))
        l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
        # 每 8 个元素拼成一个 16 位索引
        u = np.zeros((G, 4), dtype=np.int32)
        for k in range(4):
            for i in range(8):
                u[:, k] |= (l0[:, 8 * k + i] << (2 * i))
        uf = u.reshape(Q)

        ts_f = np.repeat(ts, 4)
        gi, Lg = search_best(dg, uf, x8f, w8f, ts_f)      # (Q,), (Q,8)
        Laux = Lg.reshape(G, 32).astype(np.uint8)

        same = np.all(Laux.astype(np.int16) == L_prev, axis=1)
        skip = (is_ > -6) & same
        L_prev = Laux.astype(np.int16)

        q = (2.0 * Laux.astype(np.float32) + np.float32(1.0))
        sqx = np.sum(wv * xv * q, axis=1, dtype=np.float32)
        sq2 = np.sum(wv * q * q, axis=1, dtype=np.float32)
        better = (sq2 > 0) & (~skip) & (np.float32(sqx * sqx) > np.float32(best * sq2))
        if np.any(better):
            sc = (sqx / np.where(sq2 > 0, sq2, np.float32(1.0))).astype(np.float32)
            scale_best = np.where(better, sc, scale_best).astype(np.float32)
            best = np.where(better, np.float32(sc * sqx), best).astype(np.float32)
            Lbest = np.where(better[:, None], Laux, Lbest).astype(np.uint8)

    # 用最终 scale 再定一次
    pos = scale_best > 0
    id2 = (np.float32(1.0) / np.where(pos, scale_best, np.float32(1.0))).astype(np.float32)
    l0 = nearest_int(np.float32(0.5) * (id2[:, None] * xv - np.float32(1.0)))
    l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
    uu = np.zeros((G, 4), dtype=np.int32)
    for k in range(4):
        for i in range(8):
            uu[:, k] |= (l0[:, 8 * k + i] << (2 * i))
    _, Lg2 = search_best(dg, uu.reshape(Q), x8f, w8f,
                         np.repeat(scale_best, 4))
    Lf = Lg2.reshape(G, 32).astype(np.uint8)
    Lbest = np.where(pos[:, None], Lf, Lbest).astype(np.uint8)

    q = (2.0 * Lbest.astype(np.float32) + np.float32(1.0))
    sqx = np.sum(wv * xv * q, axis=1, dtype=np.float32)
    sq2 = np.sum(wv * q * q, axis=1, dtype=np.float32)
    scale_best = np.where((sq2 > 0) & pos,
                          (sqx / np.where(sq2 > 0, sq2, np.float32(1.0))).astype(np.float32),
                          scale_best).astype(np.float32)

    # 负 scale 校正
    negscale = scale_best < 0
    if np.any(negscale):
        scale_best = np.abs(scale_best)
        sg = np.where(negscale[:, None], (~sg) & 127, sg).astype(np.uint8)

    # ---- 组装 q2 ----
    kmap = dg.map
    q2 = np.zeros((M, 16), dtype=np.uint32)
    Lg3 = Lbest.reshape(M, n_ib, 32)
    sg3 = sg.reshape(M, n_ib, 4)
    for ib in range(n_ib):
        lo = np.zeros(M, dtype=np.uint32)
        hi = np.zeros(M, dtype=np.uint32)
        for k in range(4):
            u = np.zeros(M, dtype=np.int32)
            for i in range(8):
                u |= ((Lg3[:, ib, 8 * k + i].astype(np.int32)) << (2 * i))
            gi = np.abs(kmap[u].astype(np.int64))
            lo |= ((gi & 0xFF).astype(np.uint32) << (8 * k))
            hi |= (sg3[:, ib, k].astype(np.uint32) << (7 * k))
        q2[:, 2 * ib] = lo
        q2[:, 2 * ib + 1] = hi

    max_scale = scale_best.reshape(M, n_ib).max(axis=1).astype(np.float32)
    d = (max_scale / np.float32(31.0)).astype(np.float32)
    idv = (np.float32(1.0) / np.where(d > 0, d, np.float32(1.0))).astype(np.float32)
    for ib in range(n_ib):
        l = nearest_int(np.float32(0.5) * (idv * scale_best.reshape(M, n_ib)[:, ib]
                                          - np.float32(1.0)))
        l = np.clip(l, 0, 15).astype(np.uint32)
        q2[:, 2 * ib + 1] |= (l << 28)

    # d 写成 fp16
    dh = d.astype(np.float16).view(np.uint8).reshape(M, 2)
    q2b = q2.astype(np.uint32).view(np.uint8).reshape(M, 64)
    out = np.concatenate([dh, q2b], axis=1).astype(np.uint8)
    # 全零块
    if np.any(max_scale == 0):
        z = max_scale == 0
        out[z] = 0
    return out.reshape(nrows, nblk * 66)


_DENSE = {}


def _get_dense(name, cache_dir=None):
    if name not in _DENSE:
        _DENSE[name] = DenseGrid(name, cache_dir)
    return _DENSE[name]
