"""ga_iq1.py -- IQ1_S / IQ1_M 的量化实现。

算法与 IQ2/IQ3 完全不同
-----------------------
IQ1 不用格点最近邻搜索，而是：
  1. 每个 32 元素块按值排序，算前缀和 sumx[j] / sumw[j]
  2. **穷举两个分割点 (i1, i2)**，把排序后的元素分成 3 组
  3. 三组分别映射到 3 个量化值：
       x_p = {-1+δ, δ, 1+δ}   (shift=+1)
       x_m = {-1-δ, -δ, 1-δ}  (shift=-1)   δ = IQ1S_DELTA
  4. 对每组试正负两套，取 score = sumqx²/sumq2 最大者
  5. 选定后，把不符合格点约束的组合用邻居搜索修正

因为只有 3 个值，穷举 (i1,i2) 是 32*33/2 = 528 种组合，向量化后很快。

块结构
------
IQ1_S  50 B = fp16 d(2) + qs[32] + qh[16]
IQ1_M  56 B = fp16 d(2) + qs[32] + qh[16] + scales[6]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

QK_K = 256
IQ1S_BLOCK_SIZE = 32
IQ1S_DELTA = 0.125

# ---- IQ1_S 的格点表（延迟加载） ----
_G = {"tab": None, "pts": None}


def _grid_tables():
    """加载 IQ1_S 的 kmap / neighbours / 格点坐标。"""
    if _G["tab"] is None:
        import ga_iq_tables as GT
        _G["tab"] = GT.load_or_build("IQ1_S", r"I:\ga_iq_tables",
                                     log=lambda *a: None)
        _G["pts"] = GT.grid_points("IQ1_S").astype(np.float32)
        off = _G["tab"]["offsets"]
        nb = _G["tab"]["neighbours"]
        starts = off[off >= 0]
        order = np.argsort(starts)
        s = starts[order]
        e = np.append(s[1:], nb.size)
        _G["starts"] = s
        _G["ends"] = e
        _G["nb"] = nb

        # 预建：每个 kmap 索引 -> 它的邻居在 nb 里的 (起点, 长度)
        km = _G["tab"]["map"].size
        cnt = np.zeros(km, dtype=np.int32)
        offs = np.zeros(km, dtype=np.int32)
        neg = np.nonzero(_G["tab"]["map"] < 0)[0]
        ks = np.searchsorted(s, -_G["tab"]["map"][neg] - 1)
        for t, i in enumerate(neg):
            k = int(ks[t])
            if k >= s.size or s[k] != (-_G["tab"]["map"][i] - 1):
                continue
            cnt[i] = int(e[k] - s[k])
            offs[i] = int(s[k])
        _G["cnt"] = cnt
        _G["offs"] = offs
        # 顶层：格点坐标的 2-bit 码（用于距离）
        _G["lig"] = ((_G["pts"].astype(np.int32) - 1) // 2)
    return _G["tab"], _G["pts"]


def grid_index_batch(u_arr, xb_arr, w_arr, scale, xx):
    """批量把 u 映射到格点索引。

    u_arr  (n,)   每组 8 元素的 2-bit 打包索引
    xb_arr (n, 8) 原始值
    w_arr  (n, 8) 权重
    返回 (n,) 格点索引

    优化：先查 kmap 分出「在格点上」的，剩下的按邻居数分桶批量算距离，
    避免逐个 searchsorted。
    """
    tab, pts = _grid_tables()
    kmap = tab["map"]
    gi = kmap[u_arr].astype(np.int64)
    need = np.nonzero(gi < 0)[0]
    if need.size == 0:
        return gi

    cnt = _G["cnt"]
    offs = _G["offs"]
    nb_flat = _G["nb"]
    lig = _G["lig"]

    for i in need:
        u = int(u_arr[i])
        c = int(cnt[u])
        if c <= 0:
            gi[i] = 0
            continue
        o = int(offs[u])
        cand = nb_flat[o:o + c]
        cv = xx[lig[cand]]                      # (c, 8)
        diff = scale * cv - xb_arr[i][None, :]
        d2 = np.sum(w_arr[i][None, :] * diff * diff, axis=1)
        gi[i] = int(cand[int(np.argmin(d2))])
    return gi


def grid_index_batch_multi(u_all, xb_all, w_all, scale_all, xx_all):
    """真正的批量版本：一次处理所有需要搜索的组。

    u_all:     (n,)   2-bit 打包索引
    xb_all:    (n, 8) 原始值
    w_all:     (n, 8) 权重
    scale_all: (n,)   每组尺度
    xx_all:    (n, 3) 每组用的量化值表（x_p 或 x_m）

    返回 (n,) 格点索引

    优化：97% 的 u 不在格点上，逐块 Python 调用是主要开销。
    这里按邻居数分桶，桶内用 (m, c, 8) 的广播一次算完。
    """
    tab, pts = _grid_tables()
    kmap = tab["map"]
    gi = kmap[u_all].astype(np.int64)
    need = np.nonzero(gi < 0)[0]
    if need.size == 0:
        return gi

    cnt = _G["cnt"]
    offs = _G["offs"]
    nb_flat = _G["nb"]
    lig = _G["lig"]

    c_need = cnt[u_all[need]]
    for c in np.unique(c_need):
        if c <= 0:
            continue
        sel = need[c_need == c]
        if sel.size == 0:
            continue
        o = offs[u_all[sel]]
        idx = o[:, None] + np.arange(int(c))[None, :]
        cand = nb_flat[idx]                                  # (m, c)
        qv = np.take_along_axis(
            xx_all[sel][:, None, :], lig[cand], axis=2)      # (m, c, 8)
        diff = scale_all[sel][:, None, None] * qv - xb_all[sel][:, None, :]
        d2 = np.sum(w_all[sel][:, None, :] * diff * diff, axis=2)
        j = np.argmin(d2, axis=1)
        gi[sel] = cand[np.arange(sel.size), j]

    bad = np.nonzero(gi < 0)[0]
    if bad.size:
        gi[bad] = 0
    return gi


def tab_map0(u):
    """兜底：u 不在格点上时，按 2-bit 码距离找最近格点。"""
    tab, pts = _grid_tables()
    lig = ((pts.astype(np.int32) - 1) // 2)
    codes = np.zeros((pts.shape[0], 8), dtype=np.int32)
    for j in range(8):
        codes[:, j] = (u >> (2 * j)) & 3
    d2 = np.sum((lig - codes) ** 2, axis=1)
    return int(np.argmin(d2))


def pts_row(gi):
    tab, pts = _grid_tables()
    return pts[gi]


def _grid_index(u, xb, weight, scale, xx):
    """把 L 组合映射到合法格点索引；不在格点上就搜邻居。

    对应 C 的 iq1_find_best_neighbour2。
    """
    tab, pts = _grid_tables()
    m = tab["map"][u]
    if m >= 0:
        return int(m)

    off = int(-m - 1)
    starts = _G["starts"]
    nb = _G["nb"]
    k = int(np.searchsorted(starts, off))
    if k >= starts.size or starts[k] != off:
        return None
    cand = nb[starts[k]:_G["ends"][k]]
    if cand.size == 0:
        return None

    # 用 xx[(p-1)/2] 作为格点值，按加权距离取最优
    g = pts[cand]                            # (n, 8) 坐标 1/3/5...
    lig = ((g.astype(np.int32) - 1) // 2)    # 0/1/2
    vals = xx[lig]                           # (n, 8) 量化值
    diff = scale * vals - xb[None, :]
    d2 = np.sum(weight[None, :] * diff * diff, axis=1)
    return int(cand[int(np.argmin(d2))])


_G1 = {"tried": False, "mod": None}


def _get_iq1_gpu(device=0):
    """取 IQ1_S 的 GPU 分割搜索器；不可用返回 None。"""
    if not _G1["tried"]:
        _G1["tried"] = True
        try:
            import ga_iq1_gpu
            if ga_iq1_gpu.HAS_CUPY:
                _G1["mod"] = ga_iq1_gpu
        except Exception:
            _G1["mod"] = None
    if _G1["mod"] is None:
        return None
    try:
        return _G1["mod"].IQ1Splitter.get(device)
    except Exception:
        return None


def nearest_int(x):
    """ggml nearest_int：round-half-to-EVEN。"""
    a = np.asarray(x, dtype=np.float32)
    v = a + np.float32(12582912.0)
    return (v.view(np.int32) & 0x007FFFFF) - 0x00400000


def _split_sums(xb, weight):
    """按值排序并算前缀和。

    xb:     (n,) 30 元素（可含负）
    weight: (n,)
    返回 (sumx, sumw, order)，长度 n+1
    """
    n = xb.size
    order = np.argsort(xb, kind="stable")
    xs = xb[order]
    ws = weight[order]
    sumx = np.zeros(n + 1, dtype=np.float32)
    sumw = np.zeros(n + 1, dtype=np.float32)
    sumx[1:] = np.cumsum(ws * xs, dtype=np.float32)
    sumw[1:] = np.cumsum(ws, dtype=np.float32)
    return sumx, sumw, order


def _best_split(sumx, sumw, x_p, x_m):
    """穷举 (i1, i2)，返回 (best_scale, best_i1, best_i2, best_shift)。

    完全向量化：构造 (n+1, n+1) 的 i1/i2 网格，一次算完所有组合。
    n = 32 时网格是 33x33，很小。
    """
    n = sumx.size - 1
    i1g, i2g = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    valid = i2g >= i1g

    # 三段的和（用前缀和差分）
    s0x = sumx[i1g]                      # sumx[i1] - sumx[0]
    s1x = sumx[i2g] - sumx[i1g]
    s2x = sumx[n] - sumx[i2g]
    s0w = sumw[i1g]
    s1w = sumw[i2g] - sumw[i1g]
    s2w = sumw[n] - sumw[i2g]

    best_score = np.float32(-1e30)
    best = (np.float32(0.0), -1, -1, 0)

    for shift, xx in ((1, x_p), (-1, x_m)):
        sumqx = (s0x * xx[0] + s1x * xx[1] + s2x * xx[2]).astype(np.float32)
        sumq2 = (s0w * xx[0] * xx[0] + s1w * xx[1] * xx[1]
                 + s2w * xx[2] * xx[2]).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(valid & (sumq2 > 0),
                             (sumqx * sumqx) / np.where(sumq2 > 0, sumq2, np.float32(1.0)),
                             np.float32(-1.0))
        # 只要 score/sumq2 最大就行（等价于原判据 sumqx² > best*sumq2）
        k = int(np.argmax(score))
        sc = np.float32(score.flat[k])
        if sc > best_score:
            a, b = np.unravel_index(k, score.shape)
            sumq2_k = sumq2[a, b]
            if sumq2_k > 0:
                best_score = sc
                best = (np.float32(sumqx[a, b] / sumq2_k), int(a), int(b), shift)
    return best


def iq1_s_encode_row(x: np.ndarray, qw: np.ndarray,
                     _splits=None) -> bytes:
    """单行 -> IQ1_S 字节（nblock * 50）。

    块布局： fp16 d(2) + qs[32] + qh[16]（qh 按 8 个 uint16 解释）
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    n = x.size
    assert n % QK_K == 0
    nbl = n // QK_K

    x_p = np.array([-1 + IQ1S_DELTA, IQ1S_DELTA, 1 + IQ1S_DELTA], dtype=np.float32)
    x_m = np.array([-1 - IQ1S_DELTA, -IQ1S_DELTA, 1 - IQ1S_DELTA], dtype=np.float32)

    tab, pts = _grid_tables()
    kmap = tab["map"]

    out = bytearray()
    for ibl in range(nbl):
        xbl = x[ibl * QK_K:(ibl + 1) * QK_K]
        wbl = qw[ibl * QK_K:(ibl + 1) * QK_K]
        sigma2 = np.float32(2.0) * np.sum(xbl * xbl) / np.float32(QK_K)

        nblk32 = QK_K // IQ1S_BLOCK_SIZE       # 8
        scales = np.zeros(nblk32, dtype=np.float32)
        shifts = np.zeros(nblk32, dtype=np.int8)
        qs = np.zeros(QK_K // 8, dtype=np.uint8)     # 32
        qh = np.zeros(QK_K // 16, dtype=np.uint8)    # 16 字节
        qh16 = qh.view(np.uint16)                    # 8 个 uint16

        for ib in range(nblk32):
            xb = xbl[ib * IQ1S_BLOCK_SIZE:(ib + 1) * IQ1S_BLOCK_SIZE]
            qwb = wbl[ib * IQ1S_BLOCK_SIZE:(ib + 1) * IQ1S_BLOCK_SIZE]
            weight = (qwb * np.sqrt(sigma2 + xb * xb)).astype(np.float32)

            mx = np.float32(np.abs(xb).max())
            if mx < np.float32(1e-15):
                scales[ib] = 0
                shifts[ib] = 1
                continue

            if _splits is not None:
                gidx = ibl * nblk32 + ib
                scale = np.float32(_splits[0][gidx])
                i1 = int(_splits[1][gidx])
                i2 = int(_splits[2][gidx])
                shift = int(_splits[3][gidx])
                order = np.argsort(xb, kind="stable")
            else:
                sumx, sumw, order = _split_sums(xb, weight)
                scale, i1, i2, shift = _best_split(sumx, sumw, x_p, x_m)

            if i1 < 0 or i2 < 0 or shift == 0:
                scales[ib] = 0
                shifts[ib] = 1
                continue

            # 排序位置 -> 原顺序
            Ls = np.zeros(IQ1S_BLOCK_SIZE, dtype=np.int8)
            Ls[i1:i2] = 1
            Ls[i2:] = 2
            L = np.zeros(IQ1S_BLOCK_SIZE, dtype=np.int8)
            L[order] = Ls

            if scale < 0:
                L = 2 - L
                scale = -scale
                shift = -shift

            xx = x_p if shift == 1 else x_m

            # 4 个 8 元组 -> 格点索引
            L8 = L.reshape(4, 8).astype(np.int32)
            shifts_bits = (1 << (2 * np.arange(8))).astype(np.int32)
            u4 = (L8 @ shifts_bits)
            xb8s = xb.reshape(4, 8)
            w8s = weight.reshape(4, 8)
            gi4 = grid_index_batch(u4, xb8s, w8s, scale, xx)

            if np.any(kmap[u4] < 0):
                lig = ((pts[gi4].astype(np.int32) - 1) // 2)
                qv = xx[lig]
                sumqx = np.float32(np.sum(w8s * qv * xb8s))
                sumq2 = np.float32(np.sum(w8s * qv * qv))
                if sumqx > 0 and sumq2 > 0:
                    scale = np.float32(sumqx / sumq2)

            # 写 11-bit 格点索引（低 8 位 -> qs，高 3 位 -> qh 的 bit 3*k）
            h = 0
            for k in range(4):
                g = int(gi4[k])
                qs[ib * 4 + k] = g & 0xFF
                h |= ((g >> 8) & 0x7) << (3 * k)
            qh16[ib] = np.uint16(h)

            scales[ib] = scale
            shifts[ib] = shift

        max_scale = np.float32(scales.max()) if nblk32 else np.float32(0)
        if max_scale == 0:
            out += np.zeros(50, np.uint8).tobytes()
            continue

        # 反量化用 dl = d*(2L+1)，所以 d 让 d*(2L+1) ≈ scales[ib]
        d = np.float32(max_scale / np.float32(15.0))
        dh = np.array([d * np.float32(1.125)], dtype=np.float16).view(np.uint8)
        idv = np.float32(np.float32(1.0) / d)
        for ib in range(nblk32):
            l = int(np.clip(nearest_int(np.float32(0.5) * (idv * scales[ib] - np.float32(1.0))),
                            0, 7))
            qh16[ib] |= np.uint16(l << 12)
            if shifts[ib] == -1:
                qh16[ib] |= np.uint16(0x8000)

        out += dh.tobytes()
        out += qs.tobytes()
        out += qh.tobytes()
    return bytes(out)


def iq1_s_encode(x: np.ndarray, qw: np.ndarray, nproc: int = 0,
                 device: int = 0) -> np.ndarray:
    """批量 IQ1_S（全块向量化）。x/qw: (nrows, n_per_row) -> (nrows, npr//256*50)"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    assert x.shape == qw.shape
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    nblk32 = QK_K // IQ1S_BLOCK_SIZE          # 8
    rowb = nblk * 50
    out = np.empty((nrows, rowb), dtype=np.uint8)

    tab, pts = _grid_tables()
    kmap = tab["map"]
    lig_all = ((pts.astype(np.int32) - 1) // 2)

    x_p = np.array([-1 + IQ1S_DELTA, IQ1S_DELTA, 1 + IQ1S_DELTA], np.float32)
    x_m = np.array([-1 - IQ1S_DELTA, -IQ1S_DELTA, 1 - IQ1S_DELTA], np.float32)

    # 所有 32 元素块
    xflat = x.reshape(-1, QK_K)                              # (nrows*nblk, 256)
    ntot = xflat.shape[0]
    xb_all = xflat.reshape(ntot * nblk32, IQ1S_BLOCK_SIZE)   # (G, 32)
    G = xb_all.shape[0]
    qw_flat = qw.reshape(-1, QK_K).reshape(ntot * nblk32, IQ1S_BLOCK_SIZE)

    # sigma2 按 256 超块
    sigma2 = (np.float32(2.0) * np.sum(xflat * xflat, axis=1, dtype=np.float32)
              / np.float32(QK_K))
    sig_rep = np.repeat(sigma2, nblk32)[:, None]
    wt = (qw_flat * np.sqrt(sig_rep + xb_all * xb_all)).astype(np.float32)

    # ---- 1) 所有块的分割参数 ----
    # 优先 numba（实测 200 MiB/s，比 numpy 快 400x，比 GPU 快）
    scales = i1s = i2s = shifts = None
    try:
        import ga_iq1_numba as NB
        if NB.HAS_NUMBA:
            scales, i1s, i2s, shifts = NB.split_iq1s_batch(xb_all, wt)
    except Exception:
        pass

    if scales is None:
        sp = _get_iq1_gpu(device)
        if sp is not None:
            try:
                scales, i1s, i2s, shifts = sp.split(xb_all, wt)
            except Exception:
                sp = None
    if scales is None:
        scales = np.zeros(G, np.float32)
        i1s = np.full(G, -1, np.int32)
        i2s = np.full(G, -1, np.int32)
        shifts = np.zeros(G, np.int32)
        for g in range(G):
            sx, sw, _o = _split_sums(xb_all[g], wt[g])
            sc, a, b, sh = _best_split(sx, sw, x_p, x_m)
            scales[g] = sc
            i1s[g] = a
            i2s[g] = b
            shifts[g] = sh

    mx = np.abs(xb_all).max(axis=1)
    ok = (mx >= np.float32(1e-15)) & (i1s >= 0) & (i2s >= 0) & (shifts != 0)

    # ---- 2) 批量构造 L + 打包 u：CUDA 一次完成（比 numpy 快 10x）----
    _cuda_ok = False
    try:
        import ga_iq1_cuda as _C1
        _dev = _C1.IQ1Cuda.get(0)
        if _dev is not None:
            L, u_all = _dev.run(xb_all, i1s, i2s, scales)
            L = L.astype(np.int8)
            # 负 scale 的 shifts 翻转（L 已在 kernel 里处理）
            negs = scales < 0
            if np.any(negs):
                scales = np.abs(scales)
                shifts = np.where(negs, -shifts, shifts)
            _cuda_ok = True
    except Exception:
        _cuda_ok = False

    if not _cuda_ok:
        order = np.argsort(xb_all, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(32)[None, :].repeat(G, 0), axis=1)
        ii = np.arange(32)[None, :]
        Ls = np.where(ii < i1s[:, None], 0, np.where(ii < i2s[:, None], 1, 2)).astype(np.int8)
        L = np.take_along_axis(Ls, rank, axis=1)
        negs = scales < 0
        if np.any(negs):
            L[negs] = 2 - L[negs]
            scales = np.abs(scales)
            shifts = np.where(negs, -shifts, shifts)
        L3 = L.reshape(G, 4, 8)
        bits = (1 << (2 * np.arange(8))).astype(np.int64)
        u_all = (L3.astype(np.int64) * bits).sum(axis=2)

    u_flat = u_all.reshape(-1)

    # xx 每组每 k 的取值表：(4G, 3)
    shift_each = np.repeat(shifts, 4)
    xx_flat = np.where((shift_each == 1)[:, None], x_p[None, :], x_m[None, :])

    # 每组 8 元素：把 (G,32) 拆成 (4G,8)
    xb_flat = xb_all.reshape(G, 4, 8).reshape(-1, 8)         # (4G, 8)
    wt_flat = wt.reshape(G, 4, 8).reshape(-1, 8)
    sc_flat = np.repeat(scales, 4).astype(np.float32)

    # numba 格点搜索（实测 251 MiB/s vs numpy 3.8 MiB/s）
    gi_flat = None
    try:
        import ga_numba_kernels as NK
        if NK.HAS_NUMBA:
            gi_flat = NK.grid_search_batch(
                u_flat.astype(np.int64), xb_flat, wt_flat, sc_flat, xx_flat,
                kmap.astype(np.int64), _G["cnt"].astype(np.int64),
                _G["offs"].astype(np.int64), _G["nb"].astype(np.int64),
                lig_all.astype(np.int32), 8)
    except Exception:
        gi_flat = None
    if gi_flat is None:
        gi_flat = grid_index_batch_multi(u_flat, xb_flat, wt_flat, sc_flat, xx_flat)
    gi_all = gi_flat.reshape(G, 4)

    # 有邻居修正的块，用实际格点值重算 scale
    fixed = np.any(kmap[u_all] < 0, axis=1)
    if np.any(fixed):
        sel = np.nonzero(fixed)[0]
        lg = lig_all[gi_all[sel]]                            # (m, 4, 8)
        xxb = np.where((shifts[sel] == 1)[:, None, None],
                       x_p[None, None, :], x_m[None, None, :])
        qv = np.take_along_axis(xxb, lg, axis=2)             # (m, 4, 8)
        xbs = xb_all[sel].reshape(-1, 4, 8)
        wts = wt[sel].reshape(-1, 4, 8)
        sqx = np.sum(wts * qv * xbs, axis=(1, 2))
        sq2 = np.sum(wts * qv * qv, axis=(1, 2))
        good = (sqx > 0) & (sq2 > 0)
        newsc = np.where(good, sqx / np.where(sq2 > 0, sq2, 1.0), scales[sel])
        scales[sel] = newsc.astype(np.float32)

    scales = np.where(ok, scales, np.float32(0.0)).astype(np.float32)

    # ---- 4) 逐 256 超块写字节（这一步很快，只是打包） ----
    G4 = G // nblk32                       # = nrows * nblk
    qs_all = (gi_all & 255).astype(np.uint8)
    hi_all = ((gi_all >> 8) & 0x7).astype(np.uint16)

    out_flat = out.reshape(-1, 50)      # (nrows*nblk, 50)
    # 组装：优先 numba（省 65% 时间）
    done = False
    try:
        import ga_numba_kernels as NK
        if NK.HAS_NUMBA:
            out_flat[:] = NK.iq1s_assembly(
                scales.astype(np.float32),
                qs_all.astype(np.uint8),
                hi_all.astype(np.uint8),
                shifts.astype(np.int32), G4, nblk32)
            done = True
    except Exception:
        done = False

    if not done:
        for blk in range(G4):
            a = blk * nblk32
            sc_blk = scales[a:a + nblk32]
            ms = np.float32(sc_blk.max())
            if ms == 0:
                out_flat[blk] = 0
                continue
            d = np.float32(ms / np.float32(15.0))
            dh = np.array([d * np.float32(1.125)], np.float16).view(np.uint8)
            idv = np.float32(np.float32(1.0) / d)
            ls = np.clip(nearest_int(np.float32(0.5) * (idv * sc_blk - np.float32(1.0))), 0, 7)
            qs_blk = qs_all[a:a + nblk32].reshape(-1)
            qh = np.zeros(8, np.uint16)
            for ib in range(nblk32):
                h = 0
                for k in range(4):
                    h |= (int(hi_all[a + ib, k]) << (3 * k))
                if shifts[a + ib] == -1:
                    h |= 0x8000
                h |= (int(ls[ib]) << 12)
                qh[ib] = np.uint16(h)
            out_flat[blk] = np.concatenate([dh, qs_blk, qh.view(np.uint8)])

    return out
