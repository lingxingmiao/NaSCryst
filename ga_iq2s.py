"""IQ2_S 单独实现（16 元素分组），与 IQ2_XXS/XS（32 元素）分开。

依据 C 的 quantize_row_iq2_s_impl（5270-5418 行）：
  * 每 16 元素一块 -> QK_K/16 = 16 块
  * 每块 2 个 8 元组，共用一组 8-bit 符号（不翻转）
  * scale 每块一个：dl1 给第 1 个 8 元组，dl2 给第 2 个
    （scales[ib] 低 4 位 / 高 4 位）
  * 格点索引 10 bit：qs[4*ib32+l] 低 8 位 + qh[ib32] 高 2 位
    其中 qh 的移位是 (8-2*l) & 0x300
  * 布局：d(2) + qs[64] + qh[8] + scales[8] = 82
    注意 qs[32:64] 实际是 signs（32 字节）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import gguf
from gguf import GGMLQuantizationType as QT

import ga_iq_quant as IQ
import ga_iq_tables as GT
import ga_iq1 as I1G
import gguf_quant as GQ

QK_K = 256
EPS = 1e-15


# ============================================================ CSR 表缓存

_CSR = {}


def _csr_iq2s():
    """IQ2_S 的 CSR 表（kmap/cnt/offs/nbs/coord/lig）。"""
    if "t" in _CSR:
        return _CSR
    tab = IQ._prepare(IQ.IQTables.get("IQ2_S"))
    pts = GT.grid_points("IQ2_S")
    kmap = tab["map"].astype(np.int64)
    nb = tab["neighbours"]
    starts = tab["offsets"][tab["offsets"] >= 0]
    order = np.argsort(starts)
    starts = starts[order]
    ends = np.append(starts[1:], nb.size)
    km = kmap.size
    cnt = np.zeros(km, np.int64)
    offs = np.zeros(km, np.int64)
    neg = np.nonzero(kmap < 0)[0]
    ks = np.searchsorted(starts, -kmap[neg] - 1)
    for t, i in enumerate(neg):
        k = int(ks[t])
        if k >= starts.size or starts[k] != (-kmap[i] - 1):
            continue
        cnt[i] = int(ends[k] - starts[k])
        offs[i] = int(starts[k])
    pos = np.nonzero(kmap >= 0)[0]
    cnt[pos] = 1
    offs[pos] = (nb.size + np.arange(pos.size)).astype(np.int64)
    nbs_flat = np.concatenate([nb.astype(np.uint16),
                               tab["map"][pos].astype(np.uint16)]).astype(np.int64)
    coord = pts.astype(np.float32)[nbs_flat]
    lig = ((pts.astype(np.int32) - 1) // 2).astype(np.int32)
    _CSR.update(t=1, kmap=kmap, cnt=cnt, offs=offs, nbs=nbs_flat,
                coord=coord, lig=lig)
    return _CSR


def iq2_s_encode_batch(x, qw, cache_dir=None, gpu_device=0, max_blocks=16384):
    """IQ2_S 专用实现。x/qw: (M,256) -> (M,82)"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = None if qw is None else np.ascontiguousarray(qw, np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    total = nrows * nblk

    xflat = x.reshape(-1, QK_K)
    wflat = None if qw is None else qw.reshape(-1, QK_K)
    out = np.empty((total, 82), np.uint8)

    step = max(1, int(max_blocks))
    for s0 in range(0, total, step):
        e0 = min(s0 + step, total)
        ws = None if wflat is None else wflat[s0:e0]
        out[s0:e0] = _iq2s_slice(xflat[s0:e0], ws, cache_dir, gpu_device)
    return out.reshape(nrows, nblk * 82)


def _iq2s_slice(xb, wb, cache_dir=None, gpu_device=0):
    """一批超块 (M,256) -> (M,82)"""
    M = xb.shape[0]
    kMaxQ = 3
    NIS = 19      # C: for (int is = -9; is <= 9; ++is)
    NB16 = QK_K // 16            # 16 个块

    tab = IQ._prepare(IQ.IQTables.get("IQ2_S", cache_dir))
    kmap = tab["map"]

    srch = IQ._iq2_searcher("IQ2_S", cache_dir, gpu_device)

    sigma2 = np.sum(xb * xb, axis=1, dtype=np.float32) / np.float32(QK_K)
    xg = xb.reshape(M, NB16, 16)                  # (M,16,16)
    if wb is not None:
        wg = wb.reshape(M, NB16, 16)
        s2r = np.repeat(sigma2, NB16).reshape(M, NB16)[..., None]
        weight = (wg * np.sqrt(s2r + xg * xg)).astype(np.float32)
    else:
        s2r = np.repeat(sigma2, NB16).reshape(M, NB16)[..., None]
        weight = (np.float32(0.25) * s2r + xg * xg).astype(np.float32)

    # 符号：每块 2 个 8 元组，各一个 8-bit 符号（不翻转）
    xval = np.abs(xg).astype(np.float32)
    neg = (xg < 0).reshape(M, NB16, 2, 8)
    sgn = np.zeros((M, NB16, 2), np.uint8)
    for i in range(8):
        sgn |= (neg[..., i].astype(np.uint8) << i)

    G = M * NB16
    xv = xval.reshape(G, 16)
    wv = weight.reshape(G, 16)
    waux = np.sqrt(wv).astype(np.float32)

    mx = xv.max(axis=1).astype(np.float32)
    valid = mx >= np.float32(EPS)
    safe = np.where(valid, mx, np.float32(1.0)).astype(np.float32)

    # ---- 候选构造 + 搜索 + 打分选优：GPU 融合内核（比 numpy 快 ~10x）----
    _gpu_done = False
    try:
        import ga_iq_fused as _GF
        _fk = _GF.IQFused.get("IQ2_S", cache_dir, gpu_device, is_range=(-9, 9))
        if _fk is not None:
            _sc_g, _L_g, _sca_g = _fk.encode_blk(xv, wv, waux, safe, None, 16)
            _jb = np.argmax(_sc_g, axis=1)
            _ar = np.arange(G)
            _ok = _sc_g[_ar, _jb] > 0
            Lb = np.where(_ok[:, None], _L_g[_ar, _jb], 0).astype(np.uint8)
            scale = np.where(_ok, _sca_g[_ar, _jb],
                             safe / np.float32(2 * kMaxQ - 1)).astype(np.float32)
            scale = np.where(valid, scale, np.float32(0.0)).astype(np.float32)
            _gpu_done = True
    except Exception:
        _gpu_done = False

    if not _gpu_done:
        _u_nb = None
        try:
            import ga_numba_kernels as _NKC
            if _NKC.HAS_NUMBA:
                _u_nb, ts = _NKC.iq2_cand_batch(xv, safe, -9, NIS, 16, 2, kMaxQ)
        except Exception:
            _u_nb = None

        if _u_nb is not None:
            u = _u_nb
        else:
            is_arr = np.arange(-9, 10, dtype=np.float32)
            idv = ((np.float32(2 * kMaxQ - 1) + np.float32(0.1) * is_arr[None, :])
                   / safe[:, None]).astype(np.float32)
            ts = (np.float32(1.0) / idv).astype(np.float32)
            l0 = IQ.nearest_int(np.float32(0.5) * (
                idv[:, :, None] * xv[:, None, :] - np.float32(1.0)))
            l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
            u = np.zeros((G, NIS, 2), dtype=np.int32)
            for k in range(2):
                for i in range(8):
                    u[:, :, k] |= (l0[:, :, 8 * k + i] << (2 * i))

        Qall = G * NIS * 2
        uf = u.reshape(Qall)
        x8 = np.broadcast_to(xv.reshape(G, 1, 2, 8), (G, NIS, 2, 8)).reshape(Qall, 8)
        w8 = np.broadcast_to(waux.reshape(G, 1, 2, 8), (G, NIS, 2, 8)).reshape(Qall, 8)
        tsf = np.broadcast_to(ts[:, :, None], (G, NIS, 2)).reshape(Qall)

        if srch is not None:
            _, Lb0 = srch.search(uf, np.ascontiguousarray(x8),
                                 np.ascontiguousarray(w8), tsf.astype(np.float32))
        else:
            gvals = GT.grid_points("IQ2_S").astype(np.float32)
            Lb0 = np.zeros((Qall, 8), np.int8)
            for i in range(Qall):
                gi_, Li = IQ.find_best_neighbour(
                    tab, int(uf[i]), gvals, x8[i], w8[i], float(tsf[i]), "IQ2_S")
                Lb0[i] = Li
        Lc = np.asarray(Lb0).reshape(G, NIS, 16).astype(np.uint8)

        _sq = None
        try:
            import ga_numba_kernels as _NKS
            if _NKS.HAS_NUMBA:
                _sq = _NKS.iq2_score(Lc, wv, xv, 16)
        except Exception:
            _sq = None
        if _sq is not None:
            sqx, sq2 = _sq
        else:
            q = 2.0 * Lc.astype(np.float32) + 1.0
            sqx = np.sum(wv[:, None, :] * xv[:, None, :] * q, axis=2, dtype=np.float32)
            sq2 = np.sum(wv[:, None, :] * q * q, axis=2, dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            sc = np.where(sq2 > 0, (sqx * sqx) / np.where(sq2 > 0, sq2, 1.0), -1.0)
        jb = np.argmax(sc, axis=1)
        ar = np.arange(G)
        okj = sc[ar, jb] > 0
        scale = np.where(valid, safe / np.float32(2 * kMaxQ - 1), 0.0).astype(np.float32)
        Lb = np.zeros((G, 16), np.uint8)
        if np.any(okj):
            s2_ = sqx[ar, jb] / np.where(sq2[ar, jb] > 0, sq2[ar, jb], 1.0)
            scale = np.where(okj, s2_, scale).astype(np.float32)
            Lb = np.where(okj[:, None], Lc[ar, jb], Lb).astype(np.uint8)

    # 组装
    L3 = Lb.reshape(M, NB16, 2, 8).astype(np.int32)
    uu = np.zeros((M, NB16, 2), np.int32)
    for i in range(8):
        uu |= (L3[..., i] << (2 * i))
    gi = kmap[uu.reshape(-1)].reshape(M, NB16, 2).astype(np.int64)
    if np.any(gi < 0):
        gi = np.abs(gi)

    sg = sgn.reshape(M, NB16, 2)
    scb = scale.reshape(M, NB16)
    mxs = scb.max(axis=1).astype(np.float32)
    d = (mxs / np.float32(31.0)).astype(np.float32)
    idv2 = (np.float32(1.0) / np.where(d > 0, d, np.float32(1.0))).astype(np.float32)

    qs = np.zeros((M, 64), np.uint8)        # 0:32 索引低8位, 32:64 符号
    qh = np.zeros((M, 8), np.uint8)
    sc8 = np.zeros((M, NB16 // 2), np.uint8)   # 8 字节，每字节 2 个 4-bit

    for ib in range(NB16):
        # 每 16 元素块对应 2 个 idx，占 qs 的 2 字节
        qs[:, 2 * ib + 0] = (gi[:, ib, 0] & 0xFF).astype(np.uint8)
        qs[:, 2 * ib + 1] = (gi[:, ib, 1] & 0xFF).astype(np.uint8)
        # qh: 每 16 元素块 1 字节？C 里 qh[ib32] 对应 32 元素组
        hb = (((gi[:, ib, 0] >> 8) & 0x3) << 0) | (((gi[:, ib, 1] >> 8) & 0x3) << 2)
        qh[:, ib // 2] |= hb.astype(np.uint8) if (ib % 2 == 0) else (hb.astype(np.uint8) << 4)

    # 符号放 qs[32:64]
    for ib in range(NB16):
        qs[:, 32 + 2 * ib + 0] = sg[:, ib, 0]
        qs[:, 32 + 2 * ib + 1] = sg[:, ib, 1]

    # scales: 8 字节，每字节存 2 个 16 元素块的 4-bit scale
    for ib in range(NB16):
        l = np.clip(IQ.nearest_int(np.float32(0.5) * (idv2 * scb[:, ib] - np.float32(1.0))),
                    0, 15).astype(np.uint8)
        if ib % 2 == 0:
            sc8[:, ib // 2] = l
        else:
            sc8[:, ib // 2] |= (l << 4)

    dh = d.astype(np.float16).view(np.uint8).reshape(M, 2)
    out = np.concatenate([dh, qs, qh, sc8], axis=1).astype(np.uint8)
    z = mxs == 0
    if np.any(z):
        out[z] = 0
    return out
