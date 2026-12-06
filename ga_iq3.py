"""ga_iq3.py -- IQ3_XXS / IQ3_S 的向量化量化实现。

结构（QK_K=256）
----------------
IQ3_XXS  98 B = fp16 d(2) + qs[64] + scales_and_signs[32]
IQ3_S   110 B = fp16 d(2) + qs[64] + qh[8] + signs[32] + scales[4]

与 IQ2 的关键差异
-----------------
* 每 4 个元素映射一个格点（IQ2 是 8 个）
* 3-bit 索引（0..7），kmap 只有 4096
* kMaxQ = 8，q = 2L+1 ∈ {1,3,...,15}
* 尺度候选 is ∈ [-15, 15]，步长 0.2
* d 写盘时乘 1.0125（ggml 的 fudge factor）
* IQ3_XXS 用 7-bit 符号码（ksigns_iq2xs）
* IQ3_S 用完整 8-bit 符号 + 高位 qh

参考：ggml-quants.c quantize_row_iq3_xxs_impl / quantize_row_iq3_s_impl
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ga_iq_tables as GT

QK_K = 256
EPS_IQ3 = 1e-15

# 优先用 GPU 搜索；不可用时退回 numpy
_FUSED3 = {"mod": None, "tried": False}


def _get_fused(name, cache_dir=None, device=0):
    """取融合 GPU 内核；不可用返回 None。"""
    if not _FUSED3["tried"]:
        _FUSED3["tried"] = True
        try:
            import ga_iq_fused
            if ga_iq_fused.HAS_CUPY:
                _FUSED3["mod"] = ga_iq_fused
        except Exception:
            _FUSED3["mod"] = None
    if _FUSED3["mod"] is None:
        return None
    try:
        return _FUSED3["mod"].IQFused.get(name, cache_dir, device)
    except Exception:
        return None

_GPU = {"tried": False, "ok": False, "mod": None}


def _get_gpu_searcher(name, cache_dir=None, device=0):
    """返回 GPU searcher 或 None。首次调用时探测。"""
    if not _GPU["tried"]:
        _GPU["tried"] = True
        try:
            import ga_iq_gpu
            if ga_iq_gpu.HAS_CUPY:
                _GPU["ok"] = True
                _GPU["mod"] = ga_iq_gpu
        except Exception:
            _GPU["ok"] = False
    if not _GPU["ok"]:
        return None
    try:
        return _GPU["mod"].IQGpuSearcher(name, cache_dir, device)
    except Exception:
        return None


def nearest_int(x):
    """ggml nearest_int：round-half-to-EVEN。"""
    a = np.asarray(x, dtype=np.float32)
    v = a + np.float32(12582912.0)
    i = v.view(np.int32)
    return (i & 0x007FFFFF) - 0x00400000


class IQ3Grid:
    """IQ3 的邻居表（CPU 或 GPU 加速）。"""

    _cache = {}
    _gpu_cache = {}

    @classmethod
    def get(cls, name: str, cache_dir=None):
        if name in cls._cache:
            return cls._cache[name]
        d = cls(name, cache_dir)
        cls._cache[name] = d
        return d

    @classmethod
    def get_gpu(cls, name: str, cache_dir=None, device=0):
        key = (name, device)
        if key in cls._gpu_cache:
            return cls._gpu_cache[key]
        g = _get_gpu_searcher(name, cache_dir, device)
        if g is not None:
            cls._gpu_cache[key] = g
        return g

    def __init__(self, name: str, cache_dir=None):
        self.name = name
        tab = GT.load_or_build(name, cache_dir or r"I:\ga_iq_tables",
                               log=lambda *a: None)
        self.map = tab["map"]
        pts = GT.grid_points(name)                  # (gsize, 4) 坐标 1..15
        self.coords = pts.astype(np.float32)
        self.gsize = pts.shape[0]
        self.L_of = ((pts.astype(np.int32) - 1) // 2).astype(np.int8)   # 0..7

        off = tab["offsets"]
        nb = tab["neighbours"]
        starts = off[off >= 0]
        order = np.argsort(starts)
        starts = starts[order]
        ends = np.append(starts[1:], nb.size)
        lens = ends - starts
        self.Lmax = int(lens.max()) if lens.size else 1

        km = self.map.size
        # CSR 式：每个索引记录 (邻居数, 在 nbs_flat 里的起点)
        self.cnt_of = np.zeros(km, dtype=np.int32)
        self.off_of = np.zeros(km, dtype=np.int32)
        neg = np.nonzero(self.map < 0)[0]
        ks = np.searchsorted(starts, -self.map[neg] - 1)
        for t, i in enumerate(neg):
            k = int(ks[t])
            if k >= starts.size or starts[k] != (-self.map[i] - 1):
                # 兜底：只用自己的最近格点
                self.cnt_of[i] = 1
                self.off_of[i] = 0
                continue
            self.cnt_of[i] = int(ends[k] - starts[k])
            self.off_of[i] = int(starts[k])
        pos = np.nonzero(self.map >= 0)[0]
        self.cnt_of[pos] = 1
        self.off_of[pos] = 0

        # map>=0 的索引要指向自己，用一个单独的 fallback 数组
        self.self_idx = np.where(self.map >= 0, self.map, 0).astype(np.int64)
        # 为了让 CSR 统一，把 map>=0 的也塞进 nbs_flat 末尾
        extra = self.self_idx[pos].astype(np.uint16)
        self.nbs_flat = np.concatenate([nb.astype(np.uint16), extra])
        self.off_of[pos] = (nb.size + np.arange(pos.size)).astype(np.int32)

        # 实际出现过的邻居数（按频率降序）
        uniq, freq = np.unique(self.cnt_of, return_counts=True)
        self.by_count = [int(c) for c in uniq[np.argsort(-freq)] if c > 0]

        # 预展开邻居坐标：coord_flat[off*4 + i*4 : +4] 就是第 i 个邻居的坐标
        self.coord_flat = np.ascontiguousarray(self.coords[self.nbs_flat])
        # 各邻居数桶的成员索引（构建一次，search 时直接查）
        self._bucket = {}
        for c in self.by_count:
            self._bucket[c] = np.nonzero(self.cnt_of == c)[0].astype(np.int32)

    def search(self, us, xv, wv, sc):
        """us (Q,), xv (Q,4), wv (Q,4), sc (Q,) -> (gi (Q,), L (Q,4))

        CSR 变长 + 按邻居数分桶 + 预展开坐标（coord_flat）。
        邻居数中位只有 5，稠密补零到 Lmax=36 会浪费 7 倍带宽。
        """
        Q = us.size
        gi_out = np.zeros(Q, dtype=np.int64)
        out_L = np.zeros((Q, 4), dtype=np.int8)

        cnt = self.cnt_of[us]
        off = self.off_of[us].astype(np.int64)

        for c in self.by_count:
            sel = np.nonzero(cnt == c)[0]
            if sel.size == 0:
                continue
            # coord_flat 是 (nb_tot, 4)，每个邻居占 4 个 float
            flat = (off[sel][:, None] + np.arange(c, dtype=np.int64)[None, :]) * 4
            co = self.coord_flat.reshape(-1)[flat[:, :, None] +
                                             np.arange(4, dtype=np.int64)]
            diff = co * sc[sel][:, None, None] - xv[sel][:, None, :]
            d2 = np.sum(wv[sel][:, None, :] * diff * diff, axis=2)
            j = np.argmin(d2, axis=1)
            best = self.nbs_flat[(off[sel] + j)]
            gi_out[sel] = best
            out_L[sel] = self.L_of[best]

        return gi_out, out_L


# ============================================================ IQ3_XXS

def iq3_xxs_encode_batch(x, qw, cache_dir=None, gpu_device=0, max_blocks=16384):
    """向量化 IQ3_XXS（按超块分片，控制峰值内存）。

    x, qw: (nrows, n_per_row)，可选 imatrix（qw 为 None 时用 x^2 作权重）
    返回 (nrows, npr//256*98) uint8

    内存：每个超块的中间量约 21*8*4*4*3 ≈ 8 KiB；
    token_embd (120818x2048) 一次算完要 60+ GiB，所以必须分片。
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    total = nrows * nblk
    qw_arr = None if qw is None else np.ascontiguousarray(qw, np.float32)
    if qw_arr is not None:
        qw_arr = qw_arr.reshape(-1, QK_K)
    xflat = x.reshape(-1, QK_K)
    out = np.empty((total, 98), dtype=np.uint8)
    step = max(1, int(max_blocks))
    for s0 in range(0, total, step):
        e0 = min(s0 + step, total)
        ws = None if qw_arr is None else qw_arr[s0:e0]
        out[s0:e0] = _iq3_xxs_slice(xflat[s0:e0], ws, cache_dir, gpu_device)
    return out.reshape(nrows, nblk * 98)


def _iq3_xxs_slice(xb, wb, cache_dir=None, gpu_device=0):
    """处理一批超块 (M,256) -> (M,98)。"""
    M = xb.shape[0]
    nblk = 1
    kMaxQ = 8
    n_ib = QK_K // 32
    n_grp = QK_K // 4

    g = IQ3Grid.get("IQ3_XXS", cache_dir)
    gpu = IQ3Grid.get_gpu("IQ3_XXS", cache_dir, gpu_device)
    srch = gpu if gpu is not None else g

    # xb/wb 由外层切好传入

    sigma2 = (np.float32(2.0) * np.sum(xb * xb, axis=1, dtype=np.float32)
              / np.float32(QK_K))

    xg = xb.reshape(M, n_ib, 32)
    if wb is not None:
        wg = wb.reshape(M, n_ib, 32)
        weight = (wg * np.sqrt(np.repeat(sigma2, n_ib).reshape(M, n_ib)[..., None]
                               + xg * xg)).astype(np.float32)
    else:
        weight = (xg * xg).astype(np.float32)

    # 符号：4 组 x 8 元素（优先 numba，快 50x 且修正了正数被取负的 bug）
    xval = None
    signs = None
    try:
        import ga_numba_kernels as NK
        if NK.HAS_NUMBA:
            xval, signs = NK.iq2_signs_batch(xg, weight, M, n_ib, 4)
    except Exception:
        xval = None

    if xval is None:
        xval = np.abs(xg).astype(np.float32)
        neg = xg < 0
        blk = neg.reshape(M, n_ib, 4, 8)
        s_bits = np.zeros((M, n_ib, 4), dtype=np.uint8)
        for i in range(8):
            s_bits |= (blk[..., i].astype(np.uint8) << i)
        nflip = blk.sum(axis=3)
        odd = (nflip % 2) == 1
        if np.any(odd):
            wv4 = (weight.reshape(M, n_ib, 4, 8) * xg.reshape(M, n_ib, 4, 8) ** 2)
            imin = np.argmin(wv4, axis=3)
            mm, ii, kk = np.nonzero(odd)
            for a, b, c in zip(mm, ii, kk):
                j = int(imin[a, b, c])
                xval[a, b, 4 * c + j] = -xval[a, b, 4 * c + j]
                s_bits[a, b, c] ^= np.uint8(1 << j)
        signs = s_bits & 127

    G = M * n_ib                      # 组数（每组 32 元素）
    xv = xval.reshape(G, 32)
    wv = weight.reshape(G, 32)
    waux = np.sqrt(wv).astype(np.float32)

    mx = xv.max(axis=1).astype(np.float32)
    valid = mx >= np.float32(EPS_IQ3)
    safe_mx = np.where(valid, mx, np.float32(1.0)).astype(np.float32)

    # 4 元素子组
    x4 = xv.reshape(G * 8, 4)
    w4 = waux.reshape(G * 8, 4)

    best = np.zeros(G, dtype=np.float32)
    scale_best = (safe_mx / np.float32(2 * kMaxQ - 1)).astype(np.float32)
    Lbest = np.zeros((G, 32), dtype=np.uint8)

    # ---- 融合 GPU 内核：候选构造 + 邻居搜索 + 打分，一次算完 ----
    fused = _get_fused("IQ3_XXS", cache_dir, gpu_device)
    if fused is not None:
        score_all, Lcand_all, scale_all = fused.encode(xv, wv, waux, safe_mx, None)
        jbest = np.argmax(score_all, axis=1)
        ar = np.arange(G)
        ok = score_all[ar, jbest] > 0
        if np.any(ok):
            sc = scale_all[ar, jbest].astype(np.float32)
            scale_best = np.where(ok, sc, scale_best).astype(np.float32)
            Lbest = np.where(ok[:, None], Lcand_all[ar, jbest], Lbest).astype(np.uint8)
        del score_all, Lcand_all, scale_all
    else:
        NIS = 31
        is_arr = np.arange(-15, 16, dtype=np.float32)
        idv_all = ((np.float32(2 * kMaxQ - 1) + np.float32(0.2) * is_arr[None, :])
                   / safe_mx[:, None]).astype(np.float32)
        ts_all = (np.float32(1.0) / idv_all).astype(np.float32)
        l0 = nearest_int(np.float32(0.5) * (
            idv_all[:, :, None] * xv[:, None, :] - np.float32(1.0)))
        l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
        u = np.zeros((G, NIS, 8), dtype=np.int32)
        for k in range(8):
            for i in range(4):
                u[:, :, k] |= (l0[:, :, 4 * k + i] << (3 * i))
        Qall = G * NIS * 8
        uf = u.reshape(Qall)
        x4b = np.broadcast_to(xv.reshape(G, 1, 8, 4), (G, NIS, 8, 4)).reshape(Qall, 4)
        w4b = np.broadcast_to(waux.reshape(G, 1, 8, 4), (G, NIS, 8, 4)).reshape(Qall, 4)
        ts_flat = np.broadcast_to(ts_all[:, :, None], (G, NIS, 8)).reshape(Qall)
        _, Lg_all = srch.search(uf, np.ascontiguousarray(x4b),
                                np.ascontiguousarray(w4b), ts_flat.astype(np.float32))
        Lcand = Lg_all.reshape(G, NIS, 32).astype(np.uint8)
        q = (2.0 * Lcand.astype(np.float32) + np.float32(1.0))
        sqx = np.sum(wv[:, None, :] * xv[:, None, :] * q, axis=2, dtype=np.float32)
        sq2 = np.sum(wv[:, None, :] * q * q, axis=2, dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(sq2 > 0, (sqx * sqx) / np.where(sq2 > 0, sq2, np.float32(1.0)),
                             np.float32(-1.0))
        jbest = np.argmax(score, axis=1)
        ar = np.arange(G)
        ok = score[ar, jbest] > 0
        if np.any(ok):
            sc = (sqx[ar, jbest] / np.where(sq2[ar, jbest] > 0, sq2[ar, jbest],
                                            np.float32(1.0))).astype(np.float32)
            scale_best = np.where(ok, sc, scale_best).astype(np.float32)
            Lbest = np.where(ok[:, None], Lcand[ar, jbest], Lbest).astype(np.uint8)

    # 用最终 scale 再定一次（C 里只对 "not on grid" 的组做，
    # 但我们的 search 总是返回格点，等价于全部重算一次）
    pos = (scale_best > 0) & valid
    id2 = (np.float32(1.0) / np.where(pos, scale_best, np.float32(1.0))).astype(np.float32)
    l0 = nearest_int(np.float32(0.5) * (id2[:, None] * xv - np.float32(1.0)))
    l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
    u = np.zeros((G, 8), dtype=np.int32)
    for k in range(8):
        for i in range(4):
            u[:, k] |= (l0[:, 4 * k + i] << (3 * i))
    _, Lg2 = srch.search(u.reshape(G * 8), x4, w4, np.repeat(scale_best, 8))
    Lf = Lg2.reshape(G, 32).astype(np.uint8)
    Lbest = np.where(pos[:, None], Lf, Lbest).astype(np.uint8)

    q = (2.0 * Lbest.astype(np.float32) + np.float32(1.0))
    sqx = np.sum(wv * xv * q, axis=1, dtype=np.float32)
    sq2 = np.sum(wv * q * q, axis=1, dtype=np.float32)
    scale_best = np.where(pos & (sq2 > 0),
                          (sqx / np.where(sq2 > 0, sq2, np.float32(1.0))).astype(np.float32),
                          scale_best).astype(np.float32)
    scale_best = np.where(valid, scale_best, np.float32(0.0)).astype(np.float32)

    # 负 scale 校正
    negs = scale_best < 0
    if np.any(negs):
        scale_best = np.abs(scale_best)
        negs2 = negs.reshape(M, n_ib)
        signs = np.where(negs2[..., None],
                         (~(signs.astype(np.uint8))) & np.uint8(127),
                         signs).astype(np.uint8)

    # 组装
    Lg3 = Lbest.reshape(M, n_ib, 32)
    sg3 = signs.reshape(M, n_ib, 4)
    qs = np.zeros((M, 64), dtype=np.uint8)
    sas = np.zeros((M, n_ib), dtype=np.uint32)

    # 一次性算好所有 (ib, k) 的 3-bit 索引，再统一查 map
    # Lg3 (M, n_ib, 32) -> (M, n_ib, 8, 4)
    L4 = Lg3.reshape(M, n_ib, 8, 4).astype(np.int32)
    uu_all = np.zeros((M, n_ib, 8), dtype=np.int32)
    for i in range(4):
        uu_all |= (L4[..., i] << (3 * i))              # (M, n_ib, 8)

    gi_all = g.map[uu_all.reshape(-1)].reshape(M, n_ib, 8)
    if np.any(gi_all < 0):
        raise RuntimeError("IQ3_XXS: 存在不在格点里的索引")
    qs = (gi_all & 0xFF).astype(np.uint8).reshape(M, 64)

    sas = (sg3[..., 0].astype(np.uint32)
           | (sg3[..., 1].astype(np.uint32) << 7)
           | (sg3[..., 2].astype(np.uint32) << 14)
           | (sg3[..., 3].astype(np.uint32) << 21))

    max_scale = scale_best.reshape(M, n_ib).max(axis=1).astype(np.float32)
    d = (max_scale / np.float32(31.0)).astype(np.float32)
    idv = (np.float32(1.0) / np.where(d > 0, d, np.float32(1.0))).astype(np.float32)
    for ib in range(n_ib):
        l = nearest_int(np.float32(0.5) * (idv * scale_best.reshape(M, n_ib)[:, ib]
                                          - np.float32(1.0)))
        l = np.clip(l, 0, 15).astype(np.uint32)
        sas[:, ib] |= (l << 28)

    dh = (d * np.float32(1.0125)).astype(np.float16).view(np.uint8).reshape(M, 2)
    sasb = sas.astype(np.uint32).view(np.uint8).reshape(M, 32)
    out = np.concatenate([dh, qs, sasb], axis=1).astype(np.uint8)
    z = max_scale == 0
    if np.any(z):
        out[z] = 0
    return out


# ============================================================ IQ3_S

def iq3_s_encode_batch(x, qw, cache_dir=None, gpu_device=0, max_blocks=16384):
    """向量化 IQ3_S（按超块分片，控制峰值内存）。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    total = nrows * nblk
    qw_arr = None if qw is None else np.ascontiguousarray(qw, np.float32)
    if qw_arr is not None:
        qw_arr = qw_arr.reshape(-1, QK_K)
    xflat = x.reshape(-1, QK_K)
    out = np.empty((total, 110), dtype=np.uint8)
    step = max(1, int(max_blocks))
    for s0 in range(0, total, step):
        e0 = min(s0 + step, total)
        ws = None if qw_arr is None else qw_arr[s0:e0]
        out[s0:e0] = _iq3_s_slice(xflat[s0:e0], ws, cache_dir, gpu_device)
    return out.reshape(nrows, nblk * 110)


def _iq3_s_slice(xb, wb, cache_dir=None, gpu_device=0):
    """处理一批超块 (M,256) -> (M,110)。

    与 IQ3_XXS 的差异（对照 ggml quantize_row_iq3_s_impl）：
      * 格点表改用 512 项（9-bit 索引：qs 低 8 位 + qh 第 9 位）
      * kMaxQ = 8 不变，但尺度候选是 -9..9（21 个），步长 0.2
      * 不做奇数符号翻转（每个 8 元素的符号原样保留，8-bit）
      * d 写盘乘 1.033（不是 1.0125）
      * 每 2 个 32 元组共用 1 字节 scales（4-bit + 4-bit）
      * 布局：d(2) + qs(64) + qh(8) + signs(32) + scales(4) = 110
    """
    M = xb.shape[0]
    nblk = 1
    x = xb
    nrows = M

    kMaxQ = 8
    n_ib = QK_K // 32
    NIS = 21

    g = IQ3Grid.get("IQ3_S", cache_dir)
    gpu = IQ3Grid.get_gpu("IQ3_S", cache_dir, gpu_device)
    srch = gpu if gpu is not None else g

    # xb/wb 由外层切好传入

    sigma2 = (np.float32(2.0) * np.sum(xb * xb, axis=1, dtype=np.float32)
              / np.float32(QK_K))

    xg = xb.reshape(M, n_ib, 32)
    if wb is not None:
        wg = wb.reshape(M, n_ib, 32)
        weight = (wg * np.sqrt(np.repeat(sigma2, n_ib).reshape(M, n_ib)[..., None]
                               + xg * xg)).astype(np.float32)
    else:
        weight = (xg * xg).astype(np.float32)

    # 符号：原样保留（无奇偶翻转），8 bit
    xval = np.abs(xg).astype(np.float32)
    blk = (xg < 0).reshape(M, n_ib, 4, 8)
    signs8 = np.zeros((M, n_ib, 4), dtype=np.uint8)
    for i in range(8):
        signs8 |= (blk[..., i].astype(np.uint8) << i)

    G = M * n_ib
    xv = xval.reshape(G, 32)
    wv = weight.reshape(G, 32)
    waux = np.sqrt(wv).astype(np.float32)

    mx = xv.max(axis=1).astype(np.float32)
    valid = mx > 0
    safe_mx = np.where(valid, mx, np.float32(1.0)).astype(np.float32)

    best = np.zeros(G, dtype=np.float32)
    scale_best = (safe_mx / np.float32(2 * kMaxQ - 1)).astype(np.float32)
    Lbest = np.zeros((G, 32), dtype=np.uint8)

    # ---- 融合 GPU 内核 ----
    fused = _get_fused("IQ3_S", cache_dir, gpu_device)
    if fused is not None:
        score_all, Lcand_all, scale_all = fused.encode(xv, wv, waux, safe_mx, None)
        jbest = np.argmax(score_all, axis=1)
        ar = np.arange(G)
        ok = score_all[ar, jbest] > 0
        if np.any(ok):
            sc = scale_all[ar, jbest].astype(np.float32)
            scale_best = np.where(ok, sc, scale_best).astype(np.float32)
            Lbest = np.where(ok[:, None], Lcand_all[ar, jbest], Lbest).astype(np.uint8)
        del score_all, Lcand_all, scale_all
    else:
        is_arr = np.linspace(-9, 9, NIS, dtype=np.float32)
        idv_all = ((np.float32(2 * kMaxQ - 1) + np.float32(0.2) * is_arr[None, :])
                   / safe_mx[:, None]).astype(np.float32)
        ts_all = (np.float32(1.0) / idv_all).astype(np.float32)
        l0 = nearest_int(np.float32(0.5) * (
            idv_all[:, :, None] * xv[:, None, :] - np.float32(1.0)))
        l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
        u = np.zeros((G, NIS, 8), dtype=np.int32)
        for k in range(8):
            for i in range(4):
                u[:, :, k] |= (l0[:, :, 4 * k + i] << (3 * i))
        Qall = G * NIS * 8
        uf = u.reshape(Qall)
        x4b = np.broadcast_to(xv.reshape(G, 1, 8, 4), (G, NIS, 8, 4)).reshape(Qall, 4)
        w4b = np.broadcast_to(waux.reshape(G, 1, 8, 4), (G, NIS, 8, 4)).reshape(Qall, 4)
        ts_flat = np.broadcast_to(ts_all[:, :, None], (G, NIS, 8)).reshape(Qall)
        _, Lg_all = srch.search(uf, np.ascontiguousarray(x4b),
                                np.ascontiguousarray(w4b), ts_flat.astype(np.float32))
        Lcand = Lg_all.reshape(G, NIS, 32).astype(np.uint8)
        q = (2.0 * Lcand.astype(np.float32) + np.float32(1.0))
        sqx = np.sum(wv[:, None, :] * xv[:, None, :] * q, axis=2, dtype=np.float32)
        sq2 = np.sum(wv[:, None, :] * q * q, axis=2, dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(sq2 > 0,
                             (sqx * sqx) / np.where(sq2 > 0, sq2, np.float32(1.0)),
                             np.float32(-1.0))
        jbest = np.argmax(score, axis=1)
        ar = np.arange(G)
        ok = score[ar, jbest] > 0
        if np.any(ok):
            sc = (sqx[ar, jbest] / np.where(sq2[ar, jbest] > 0, sq2[ar, jbest],
                                            np.float32(1.0))).astype(np.float32)
            scale_best = np.where(ok, sc, scale_best).astype(np.float32)
            Lbest = np.where(ok[:, None], Lcand[ar, jbest], Lbest).astype(np.uint8)

    # 用最终 scale 再定一次
    pos = (scale_best > 0) & valid
    id2 = (np.float32(1.0) / np.where(pos, scale_best, np.float32(1.0))).astype(np.float32)
    l0 = nearest_int(np.float32(0.5) * (id2[:, None] * xv - np.float32(1.0)))
    l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
    uu = np.zeros((G, 8), dtype=np.int32)
    for k in range(8):
        for i in range(4):
            uu[:, k] |= (l0[:, 4 * k + i] << (3 * i))
    _, Lg2 = srch.search(uu.reshape(G * 8),
                         np.ascontiguousarray(xv.reshape(G, 8, 4).reshape(G * 8, 4)),
                         np.ascontiguousarray(waux.reshape(G, 8, 4).reshape(G * 8, 4)),
                         np.repeat(scale_best, 8).astype(np.float32))
    Lf = Lg2.reshape(G, 32).astype(np.uint8)
    Lbest = np.where(pos[:, None], Lf, Lbest).astype(np.uint8)

    q = (2.0 * Lbest.astype(np.float32) + np.float32(1.0))
    sqx = np.sum(wv * xv * q, axis=1, dtype=np.float32)
    sq2 = np.sum(wv * q * q, axis=1, dtype=np.float32)
    scale_best = np.where(pos & (sq2 > 0),
                          (sqx / np.where(sq2 > 0, sq2, np.float32(1.0))).astype(np.float32),
                          scale_best).astype(np.float32)
    scale_best = np.where(valid, scale_best, np.float32(0.0)).astype(np.float32)

    negs = scale_best < 0
    if np.any(negs):
        scale_best = np.abs(scale_best)
        negs2 = negs.reshape(M, n_ib)
        signs8 = np.where(negs2[..., None],
                          (~(signs8.astype(np.uint8))) & np.uint8(255),
                          signs8).astype(np.uint8)

    # ---- 组装 ----
    Lg3 = Lbest.reshape(M, n_ib, 32)
    sg3 = signs8.reshape(M, n_ib, 4)
    L4 = Lg3.reshape(M, n_ib, 8, 4).astype(np.int32)
    uu_all = np.zeros((M, n_ib, 8), dtype=np.int32)
    for i in range(4):
        uu_all |= (L4[..., i] << (3 * i))

    gi_all = g.map[uu_all.reshape(-1)].reshape(M, n_ib, 8).astype(np.int64)
    if np.any(gi_all < 0):
        raise RuntimeError("IQ3_S: 存在不在格点里的索引")

    qs = (gi_all & 255).astype(np.uint8).reshape(M, 64)
    # qh: 第 9 位，每 8 个索引共用一个字节
    hi_bits = ((gi_all >> 8) & 1).astype(np.uint8)          # (M, n_ib, 8)
    hif = hi_bits.reshape(M, n_ib * 8)
    qh = np.zeros((M, 8), dtype=np.uint8)
    for b in range(n_ib * 8):
        qh[:, b // 8] |= (hif[:, b].astype(np.uint8) << np.uint8(b % 8))

    signs_bytes = sg3.astype(np.uint8).reshape(M, 32)

    max_scale = scale_best.reshape(M, n_ib).max(axis=1).astype(np.float32)
    d = (max_scale / np.float32(31.0)).astype(np.float32)
    idv = (np.float32(1.0) / np.where(d > 0, d, np.float32(1.0))).astype(np.float32)
    sc4 = np.zeros((M, 4), dtype=np.uint8)
    scb = scale_best.reshape(M, n_ib)
    for ib in range(0, n_ib, 2):
        l1 = np.clip(nearest_int(np.float32(0.5) * (idv * scb[:, ib] - np.float32(1.0))),
                     0, 15).astype(np.uint8)
        l2 = np.clip(nearest_int(np.float32(0.5) * (idv * scb[:, ib + 1] - np.float32(1.0))),
                     0, 15).astype(np.uint8)
        sc4[:, ib // 2] = (l1 | (l2 << 4)).astype(np.uint8)

    dh = (d * np.float32(1.033)).astype(np.float16).view(np.uint8).reshape(M, 2)
    out = np.concatenate([dh, qs, qh, signs_bytes, sc4], axis=1).astype(np.uint8)
    z = max_scale == 0
    if np.any(z):
        out[z] = 0
    return out
