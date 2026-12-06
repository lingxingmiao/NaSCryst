"""ga_iq1m.py -- IQ1_M 的量化实现（移植自 quantize_row_iq1_m_impl）。

与 IQ1_S 的差异
---------------
IQ1_S: 每 32 元素块 1 个尺度 + 1 个全局 shift 符号，d 是 fp16 存在块头
IQ1_M: 每 32 元素块 **2 个尺度**（前半/后半各一个），并且**每半可以独立选择符号**，
       共 4 种组合 k ∈ {0:+,+  1:+,-  2:-,+  3:-,-}；
       d 不是独立字段，而是嵌在 scales[6] 的高 4 位里。

块布局（56 字节，无 fp16 d 字段）
    uint8_t qs[32]     每 32 元素组 4 字节：4 个格点索引低 8 位
    uint8_t qh[16]     每组 2 字节：索引高 3 位 + 2 个符号位（0x08 / 0x80）
    uint8_t scales[24] 实际只用 6 字节（3 个 uint16），存 8 个 3-bit 尺度 + fp16 d

反量化（C 源码 quantize/dequantize_row_iq1_m）
    scale.u16 = (sc[0]>>12) | ((sc[1]>>8)&0x00f0) | ((sc[2]>>4)&0x0f00) | (sc[3]&0xf000)
    dl1 = d*(2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1)
    dl2 = d*(2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1)
    idx[l] = qs[l] | ((qh[...] << ...) & 0x700)
    delta = qh[..] & 0x08/0x80 ? -δ : +δ
    y = dl1*(grid+delta)   for l=0,1
    y = dl2*(grid+delta)   for l=2,3
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ga_iq1 as I1

QK_K = 256
IQ1M_BLOCK_SIZE = 16   # C: #define IQ1M_BLOCK_SIZE 16
IQ1M_DELTA = 0.125

# 4 种符号组合 -> qh 的掩码位
#   0: +,+   (前半 x_p, 后半 x_p)  -> 0x00
#   1: +,-   (前半 x_p, 后半 x_m)  -> 0x80
#   2: -,+   (前半 x_m, 后半 x_p)  -> 0x08
#   3: -,-   (前半 x_m, 后半 x_m)  -> 0x88
MASKS = [0x00, 0x80, 0x08, 0x88]


def _best_split_iq1m(xb, weight):
    """IQ1_M 的分割点搜索：每半块独立选符号，共 4 种组合。

    对应 C 里 px[2]/pw[2] 双前缀和 + 4 组 sumqx/sumq2 的实现。
    返回 (best_scale, i1, i2, best_k)。
    """
    n = xb.size                       # 32
    half = n // 2                     # 16

    order = np.argsort(xb, kind="stable")
    xs = xb[order]
    ws = weight[order]

    x_p = np.array([-1 + IQ1M_DELTA, IQ1M_DELTA, 1 + IQ1M_DELTA], np.float32)
    x_m = np.array([-1 - IQ1M_DELTA, -IQ1M_DELTA, 1 - IQ1M_DELTA], np.float32)

    # 每个元素属于哪一半（按原索引判断，不是排序位置）
    is_second = (order >= half).astype(np.int32)

    # 按排序位置的前缀和，分两半
    px = np.zeros((2, n + 1), np.float32)
    pw = np.zeros((2, n + 1), np.float32)
    for j in range(n):
        h = int(is_second[j])
        px[h, j + 1] = px[h, j] + ws[j] * xs[j]
        px[1 - h, j + 1] = px[1 - h, j]
        pw[h, j + 1] = pw[h, j] + ws[j]
        pw[1 - h, j + 1] = pw[1 - h, j]

    txs = np.array([px[0, n], px[1, n]], np.float32)
    tws = np.array([pw[0, n], pw[1, n]], np.float32)
    p2, m2 = x_p[2], x_m[2]
    cp1 = x_p[0] ** 2 - x_p[1] ** 2
    cp2 = x_p[1] ** 2 - x_p[2] ** 2
    cm1 = x_m[0] ** 2 - x_m[1] ** 2
    cm2 = x_m[1] ** 2 - x_m[2] ** 2

    best_score = np.float32(-1e30)
    best = (np.float32(0.0), -1, -1, -1)

    # 向量化所有 (i1, i2)
    idx = np.arange(n + 1)
    i1g, i2g = np.meshgrid(idx, idx, indexing="ij")
    valid = i2g >= i1g

    qx_p = np.zeros((2, n + 1, n + 1), np.float32)
    qx_m = np.zeros((2, n + 1, n + 1), np.float32)
    q2_p = np.zeros((2, n + 1, n + 1), np.float32)
    q2_m = np.zeros((2, n + 1, n + 1), np.float32)

    for h in range(2):
        sx = px[h][i1g] + px[h][i2g]
        qx_p[h] = txs[h] * p2 - sx
        qx_m[h] = txs[h] * m2 - sx
        q2_p[h] = tws[h] * p2 * p2 + pw[h][i1g] * cp1 + pw[h][i2g] * cp2
        q2_m[h] = tws[h] * m2 * m2 + pw[h][i1g] * cm1 + pw[h][i2g] * cm2

    combos = [
        (qx_p[0] + qx_p[1], q2_p[0] + q2_p[1]),   # k=0: +,+
        (qx_p[0] + qx_m[1], q2_p[0] + q2_m[1]),   # k=1: +,-
        (qx_m[0] + qx_p[1], q2_m[0] + q2_p[1]),   # k=2: -,+
        (qx_m[0] + qx_m[1], q2_m[0] + q2_m[1]),   # k=3: -,-
    ]

    for k, (sqx, sq2) in enumerate(combos):
        with np.errstate(divide="ignore", invalid="ignore"):
            sc = np.where(valid & (sq2 > 0),
                          (sqx * sqx) / np.where(sq2 > 0, sq2, np.float32(1.0)),
                          np.float32(-1.0))
        flat = int(np.argmax(sc))
        if sc.flat[flat] > best_score:
            a, b = np.unravel_index(flat, sc.shape)
            if valid[a, b] and sq2[a, b] > 0:
                best_score = np.float32(sc[a, b])
                best = (np.float32(sqx[a, b] / sq2[a, b]), int(a), int(b), k)

    return best


def iq1_m_encode_row(x: np.ndarray, qw: np.ndarray) -> bytes:
    """单行 -> IQ1_M 字节（nblock * 56）。

    块 = qs[32] + qh[16] + scales[8]
    每个 32 元素块用 4 个 8 元组，2 个 qh 字节（idx 0/1 用 qh[0]，2/3 用 qh[1]）。
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    n = x.size
    assert n % QK_K == 0
    nbl = n // QK_K

    x_p = np.array([-1 + IQ1M_DELTA, IQ1M_DELTA, 1 + IQ1M_DELTA], np.float32)
    x_m = np.array([-1 - IQ1M_DELTA, -IQ1M_DELTA, 1 - IQ1M_DELTA], np.float32)

    tab, pts = I1._grid_tables()
    kmap = tab["map"]

    out = bytearray()
    for ibl in range(nbl):
        xbl = x[ibl * QK_K:(ibl + 1) * QK_K]
        wbl = qw[ibl * QK_K:(ibl + 1) * QK_K]
        sigma2 = np.float32(2.0) * np.sum(xbl * xbl) / np.float32(QK_K)

        NB = QK_K // 32              # 8 个 32 元素块
        scales = np.zeros(NB, np.float32)          # 前 16 元素（idx 0,1）
        scales2 = np.zeros(NB, np.float32)         # 后 16 元素（idx 2,3）
        shifts = np.zeros(NB, np.int32)

        qs = np.zeros(32, np.uint8)      # 每 32 元素块 4 字节
        qh = np.zeros(16, np.uint8)      # 每 32 元素块 2 字节
        sc = np.zeros(8, np.uint8)       # 4 个 uint16
        sc16 = sc.view(np.uint16)

        for ib in range(NB):
            xb = xbl[ib * 32:(ib + 1) * 32]
            qwb = wbl[ib * 32:(ib + 1) * 32]
            weight = (qwb * np.sqrt(sigma2 + xb * xb)).astype(np.float32)

            if np.abs(xb).max() < np.float32(1e-15):
                scales[ib] = 0
                shifts[ib] = 0
                continue

            scale, i1, i2, bk = _best_split_iq1m(xb, weight)
            if i1 < 0 or i2 < 0 or bk < 0:
                scales[ib] = 0
                shifts[ib] = 0
                continue

            order = np.argsort(xb, kind="stable")
            Ls = np.zeros(32, np.int8)
            Ls[i1:i2] = 1
            Ls[i2:] = 2
            L = np.zeros(32, np.int8)
            L[order] = Ls

            if scale < 0:
                L = 2 - L
                scale = -scale
                bk = 3 - bk

            # 4 个 8 元组：k=0,1 用第一半符号；k=2,3 用第二半
            idxs = []
            all_on_grid = True
            for k in range(4):
                xx = x_p if ((k < 2 and bk < 2) or (k >= 2 and bk in (0, 2))) else x_m
                u = 0
                for j in range(8):
                    u |= (int(L[8 * k + j]) << (2 * j))
                gi = int(I1.grid_index_batch(
                    np.array([u], np.int32),
                    xb[8 * k:8 * k + 8].reshape(1, 8),
                    weight[8 * k:8 * k + 8].reshape(1, 8),
                    scale, xx)[0])
                if kmap[u] < 0:
                    all_on_grid = False
                idxs.append(gi)

            sc_back = scale
            # 前后半各自重算尺度（C 的 dl1 / dl2 是两个独立值）
            for half, kk in ((0, (0, 1)), (1, (2, 3))):
                sqx = np.float32(0)
                sq2 = np.float32(0)
                for k in kk:
                    xx = x_p if ((k < 2 and bk < 2) or (k >= 2 and bk in (0, 2))) else x_m
                    g = pts[idxs[k]]
                    lg = ((g.astype(np.int32) - 1) // 2)
                    qv = xx[lg]
                    w8 = weight[8 * k:8 * k + 8]
                    x8 = xb[8 * k:8 * k + 8]
                    sqx = np.float32(sqx + np.sum(w8 * qv * x8))
                    sq2 = np.float32(sq2 + np.sum(w8 * qv * qv))
                sc_h = np.float32(sqx / sq2) if (sqx > 0 and sq2 > 0) else scale
                if half == 0:
                    scale = sc_h
                else:
                    sc_back = sc_h

            # qs：4 个 idx 低 8 位
            qs[4 * ib + 0] = idxs[0] & 255
            qs[4 * ib + 1] = idxs[1] & 255
            qs[4 * ib + 2] = idxs[2] & 255
            qs[4 * ib + 3] = idxs[3] & 255
            # qh：每对 idx 一个字节（高 3 位 x2）
            qh[2 * ib + 0] = ((idxs[0] >> 8) & 0x7) | (((idxs[1] >> 8) & 0x7) << 4)
            qh[2 * ib + 1] = ((idxs[2] >> 8) & 0x7) | (((idxs[3] >> 8) & 0x7) << 4)

            scales[ib] = scale
            scales2[ib] = sc_back
            shifts[ib] = bk

        max_scale = np.float32(max(scales.max(), scales2.max())) if NB else np.float32(0)
        if max_scale == 0:
            out += np.zeros(56, np.uint8).tobytes()
            continue

        # ---- 尺度：每 32 元素块 1 个 l，按反量化索引写 ----
        #   ib=2j 用 sc[j] 的 bit0..2 ; ib=2j+1 用 bit6..8
        d = np.float32(max_scale / np.float32(15.0))
        idv = np.float32(np.float32(1.0) / d)
        for ib in range(NB):
            l1 = int(np.clip(I1.nearest_int(
                np.float32(0.5) * (idv * scales[ib] - np.float32(1.0))), 0, 7))
            l2 = int(np.clip(I1.nearest_int(
                np.float32(0.5) * (idv * scales2[ib] - np.float32(1.0))), 0, 7))
            j = ib // 2
            sh = 0 if (ib % 2 == 0) else 6
            sc16[j] |= np.uint16(l1 << sh)         # dl1 用于 idx 0,1
            sc16[j] |= np.uint16(l2 << (sh + 3))   # dl2 用于 idx 2,3
            qh[2 * ib + 0] |= np.uint8(MASKS[shifts[ib]])
            qh[2 * ib + 1] |= np.uint8(MASKS[shifts[ib]])

        # ---- 用实际量化值重算 d ----
        sqx = np.float32(0)
        sq2 = np.float32(0)
        for ib in range(NB):
            xb = xbl[ib * 32:(ib + 1) * 32]
            qwb = wbl[ib * 32:(ib + 1) * 32]
            weight = (qwb * np.sqrt(sigma2 + xb * xb)).astype(np.float32)
            l = int((int(sc16[ib // 2]) >> (6 * (ib % 2))) & 7)
            for k in range(4):
                xx = x_p if ((k < 2 and shifts[ib] < 2)
                             or (k >= 2 and shifts[ib] in (0, 2))) else x_m
                hb = int(qh[2 * ib + (0 if k < 2 else 1)])
                sh2 = 8 if (k % 2 == 0) else 4
                gidx = int(qs[4 * ib + k]) | ((hb << sh2) & 0x700)
                g = pts[gidx] if 0 <= gidx < pts.shape[0] else pts[0]
                lg = ((g.astype(np.int32) - 1) // 2)
                qv = xx[lg] * np.float32(2 * l + 1)
                w8 = weight[8 * k:8 * k + 8]
                x8 = xb[8 * k:8 * k + 8]
                sqx = np.float32(sqx + np.sum(w8 * qv * x8))
                sq2 = np.float32(sq2 + np.sum(w8 * qv * qv))
        if sq2 > 0:
            d = np.float32(sqx / sq2)

        s16 = np.array([d * np.float32(1.1125)], np.float16).view(np.uint16)[0]
        sc16[0] |= np.uint16((s16 & 0x000F) << 12)
        sc16[1] |= np.uint16((s16 & 0x00F0) << 8)
        sc16[2] |= np.uint16((s16 & 0x0F00) << 4)
        sc16[3] |= np.uint16(s16 & 0xF000)

        out += qs.tobytes()      # 32
        out += qh.tobytes()      # 16
        out += sc.tobytes()      # 8
    return bytes(out)


def best_split_iq1m_batch(xb_all, wt_all, max_chunk=2048):
    """分块调用 _best_split_iq1m_batch_core，控制峰值内存。"""
    G = xb_all.shape[0]
    out = []
    for s0 in range(0, G, max_chunk):
        e0 = min(s0 + max_chunk, G)
        out.append(_best_split_iq1m_batch_core(xb_all[s0:e0], wt_all[s0:e0]))
    if len(out) == 1:
        return out[0]
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))


def _best_split_iq1m_batch_core(xb_all, wt_all):
    """批量分割搜索（内存友好版）。

    枚举 561 个 (i1,i2) 组合，每个组合用 (G,) 向量算 4 种符号组合。
    每步只操作 (G,) 数组，不建 (G,33,33)。
    """
    G, n = xb_all.shape
    half = n // 2
    x_p = np.array([-1 + IQ1M_DELTA, IQ1M_DELTA, 1 + IQ1M_DELTA], np.float32)
    x_m = np.array([-1 - IQ1M_DELTA, -IQ1M_DELTA, 1 - IQ1M_DELTA], np.float32)

    order = np.argsort(xb_all, axis=1, kind="stable")
    xs = np.take_along_axis(xb_all, order, axis=1)
    ws = np.take_along_axis(wt_all, order, axis=1)
    is_second = (order >= half).astype(np.int32)

    # 前缀和，只保留 (G, 2, n+1)
    px = np.zeros((G, 2, n + 1), np.float32)
    pw = np.zeros((G, 2, n + 1), np.float32)
    for j in range(n):
        h = is_second[:, j]
        wsj = ws[:, j]
        xsj = xs[:, j]
        px[:, 0, j + 1] = px[:, 0, j] + np.where(h == 0, wsj * xsj, 0)
        px[:, 1, j + 1] = px[:, 1, j] + np.where(h == 1, wsj * xsj, 0)
        pw[:, 0, j + 1] = pw[:, 0, j] + np.where(h == 0, wsj, 0)
        pw[:, 1, j + 1] = pw[:, 1, j] + np.where(h == 1, wsj, 0)

    txs = px[:, :, n]                     # (G,2)
    tws = pw[:, :, n]
    p2, m2 = x_p[2], x_m[2]
    cps = {
        (True, True): (x_p[0] ** 2 - x_p[1] ** 2, x_p[1] ** 2 - x_p[2] ** 2, p2),
        (True, False): (x_p[0] ** 2 - x_p[1] ** 2, x_p[1] ** 2 - x_p[2] ** 2, p2),
        (False, True): (x_m[0] ** 2 - x_m[1] ** 2, x_m[1] ** 2 - x_m[2] ** 2, m2),
        (False, False): (x_m[0] ** 2 - x_m[1] ** 2, x_m[1] ** 2 - x_m[2] ** 2, m2),
    }

    best_score = np.full(G, -1e30, np.float32)
    b_sc = np.zeros(G, np.float32)
    b_i1 = np.full(G, -1, np.int32)
    b_i2 = np.full(G, -1, np.int32)
    b_k = np.full(G, -1, np.int32)

    # 4 种符号组合: (前半用p?, 后半用p?)
    combos = [(True, True), (True, False), (False, True), (False, False)]

    for i1 in range(n + 1):
        px0_1 = px[:, 0, i1]
        px1_1 = px[:, 1, i1]
        pw0_1 = pw[:, 0, i1]
        pw1_1 = pw[:, 1, i1]
        for i2 in range(i1, n + 1):
            px0_2 = px[:, 0, i2]
            px1_2 = px[:, 1, i2]
            pw0_2 = pw[:, 0, i2]
            pw1_2 = pw[:, 1, i2]

            for k, (hp, sp_) in enumerate(combos):
                v0 = x_p if hp else x_m
                v1 = x_p if sp_ else x_m
                # 前半 (h=0)
                qx0 = txs[:, 0] * v0[2] - (px0_1 + px0_2)
                c1_0 = v0[0] ** 2 - v0[1] ** 2
                c2_0 = v0[1] ** 2 - v0[2] ** 2
                q20 = (tws[:, 0] * v0[2] * v0[2]
                       + pw0_1 * c1_0 + pw0_2 * c2_0)
                # 后半 (h=1)
                qx1 = txs[:, 1] * v1[2] - (px1_1 + px1_2)
                c1_1 = v1[0] ** 2 - v1[1] ** 2
                c2_1 = v1[1] ** 2 - v1[2] ** 2
                q21 = (tws[:, 1] * v1[2] * v1[2]
                       + pw1_1 * c1_1 + pw1_2 * c2_1)

                sqx = qx0 + qx1
                sq2 = q20 + q21
                with np.errstate(divide="ignore", invalid="ignore"):
                    sc = np.where(sq2 > 0, (sqx * sqx) / np.where(sq2 > 0, sq2, 1.0),
                                  np.float32(-1.0))
                better = sc > best_score
                if np.any(better):
                    good = better & (sq2 > 0)
                    if np.any(good):
                        b_sc[good] = (sqx[good] / sq2[good]).astype(np.float32)
                        b_i1[good] = i1
                        b_i2[good] = i2
                        b_k[good] = k
                        best_score[good] = sc[good]

    return b_sc, b_i1, b_i2, b_k


def iq1_m_encode(x: np.ndarray, qw: np.ndarray, device: int = 0) -> np.ndarray:
    """批量 IQ1_M（全块向量化）。x/qw: (nrows, n_per_row) -> (nrows, npr//256*56)"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    assert x.shape == qw.shape
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    rowb = nblk * 56
    out = np.empty((nrows, rowb), np.uint8)

    tab, pts = I1._grid_tables()
    kmap = tab["map"]
    lig_all = ((pts.astype(np.int32) - 1) // 2)

    x_p = np.array([-1 + IQ1M_DELTA, IQ1M_DELTA, 1 + IQ1M_DELTA], np.float32)
    x_m = np.array([-1 - IQ1M_DELTA, -IQ1M_DELTA, 1 - IQ1M_DELTA], np.float32)

    xflat = x.reshape(-1, QK_K)
    ntot = xflat.shape[0]
    NB_PER = QK_K // IQ1M_BLOCK_SIZE        # 16 个 16 元素块/超块
    xb_all = xflat.reshape(ntot * NB_PER, IQ1M_BLOCK_SIZE)
    G = xb_all.shape[0]
    qw_flat = qw.reshape(-1, QK_K).reshape(ntot * NB_PER, IQ1M_BLOCK_SIZE)

    sigma2 = (np.float32(2.0) * np.sum(xflat * xflat, axis=1, dtype=np.float32)
              / np.float32(QK_K))
    sig_rep = np.repeat(sigma2, NB_PER)[:, None]
    wt = (qw_flat * np.sqrt(sig_rep + xb_all * xb_all)).astype(np.float32)

    # ---- 1) 分割参数（IQ1_M 的 4 符号组合算法）----
    # 优先 numba（实测 125 MiB/s）
    scales = None
    try:
        import ga_iq1_numba as NB
        if NB.HAS_NUMBA:
            scales, i1s, i2s, shifts = NB.split_iq1m_batch(xb_all, wt)
    except Exception:
        scales = None
    if scales is None:
        scales, i1s, i2s, shifts = best_split_iq1m_batch(xb_all, wt)

    mx = np.abs(xb_all).max(axis=1)
    ok = (mx >= np.float32(1e-15)) & (i1s >= 0) & (i2s >= 0) & (shifts >= 0)

    # ---- 2) 批量构造 L + 打包 u：CUDA 一次完成 ----
    _cuda_ok = False
    try:
        import ga_iq1_cuda as _C1
        _dev = _C1.IQ1Cuda.get(0)
        if _dev is not None:
            L, u_all = _dev.run_blk(xb_all, i1s, i2s, scales, IQ1M_BLOCK_SIZE)
            L = L.astype(np.int8)
            negs = scales < 0
            if np.any(negs):
                scales = np.abs(scales)
                # k: 0<->3, 1<->2
                shifts = np.where(negs, 3 - shifts, shifts)
            _cuda_ok = True
    except Exception:
        _cuda_ok = False

    if not _cuda_ok:
        order = np.argsort(xb_all, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(IQ1M_BLOCK_SIZE)[None, :].repeat(G, 0), axis=1)
        ii = np.arange(IQ1M_BLOCK_SIZE)[None, :]
        Ls = np.where(ii < i1s[:, None], 0, np.where(ii < i2s[:, None], 1, 2)).astype(np.int8)
        L = np.take_along_axis(Ls, rank, axis=1)
        negs = scales < 0
        if np.any(negs):
            L[negs] = 2 - L[negs]
            scales = np.abs(scales)
            shifts = np.where(negs, 3 - shifts, shifts)
        L3 = L.reshape(G, 2, 8)
        bits = (1 << (2 * np.arange(8))).astype(np.int64)
        u_all = (L3.astype(np.int64) * bits).sum(axis=2)

    u_flat = u_all.reshape(-1)

    # 每组用哪个符号表：k<2 用 shifts<2 ? x_p : x_m；k>=2 用 shifts 偶数 ? x_p : x_m
    kk = np.tile(np.arange(2), G)
    sh_rep = np.repeat(shifts, 2)
    use_p = np.where(kk < 2, sh_rep < 2, (sh_rep % 2) == 0)
    xx_flat = np.where(use_p[:, None], x_p[None, :], x_m[None, :])

    xb_flat = xb_all.reshape(G, 2, 8).reshape(-1, 8)
    wt_flat = wt.reshape(G, 2, 8).reshape(-1, 8)
    sc_flat = np.repeat(scales, 2).astype(np.float32)

    gi_flat = None
    try:
        import ga_numba_kernels as NK
        if NK.HAS_NUMBA:
            gi_flat = NK.grid_search_batch(
                u_flat.astype(np.int64), xb_flat, wt_flat, sc_flat, xx_flat,
                I1._G["tab"]["map"].astype(np.int64),
                I1._G["cnt"].astype(np.int64), I1._G["offs"].astype(np.int64),
                I1._G["nb"].astype(np.int64), I1._G["lig"].astype(np.int32), 8)
    except Exception:
        gi_flat = None
    if gi_flat is None:
        gi_flat = I1.grid_index_batch_multi(u_flat, xb_flat, wt_flat, sc_flat, xx_flat)
    gi_all = gi_flat.reshape(G, 2)

    # 有邻居修正的块重算 scale
    fixed = np.any(kmap[u_all] < 0, axis=1)
    if np.any(fixed):
        sel = np.nonzero(fixed)[0]
        lg = lig_all[gi_all[sel]]                         # (m,2,8)
        xxb = np.where(use_p.reshape(G, 2)[sel][..., None],
                       x_p[None, None, :], x_m[None, None, :])
        qv = np.take_along_axis(xxb, lg, axis=2)
        xbs = xb_all[sel].reshape(-1, 2, 8)
        wts = wt[sel].reshape(-1, 2, 8)
        sqx = np.sum(wts * qv * xbs, axis=(1, 2))
        sq2 = np.sum(wts * qv * qv, axis=(1, 2))
        good = (sqx > 0) & (sq2 > 0)
        scales[sel] = np.where(good, sqx / np.where(sq2 > 0, sq2, 1.0), scales[sel]).astype(np.float32)

    scales = np.where(ok, scales, np.float32(0.0)).astype(np.float32)

    # ---- 4) 逐超块打包字节 ----
    out_flat = out.reshape(-1, 56)
    G4 = G // NB_PER
    qs_all = (gi_all & 255).astype(np.uint8)
    hi_all = ((gi_all >> 8) & 0x7).astype(np.uint8)

    done = False
    try:
        import ga_numba_kernels as NK
        if NK.HAS_NUMBA:
            out_flat[:] = NK.iq1m_assembly(
                scales.astype(np.float32),
                qs_all.astype(np.uint8),
                hi_all.astype(np.uint8),
                shifts.astype(np.int32),
                np.array(MASKS, np.uint8), G4, NB_PER)
            done = True
    except Exception:
        done = False

    if not done:
        for blk in range(G4):
            a = blk * NB_PER
            sc_blk = scales[a:a + NB_PER]
            ms = np.float32(sc_blk.max())
            if ms == 0:
                out_flat[blk] = 0
                continue
            d = np.float32(ms / np.float32(15.0))
            idv = np.float32(np.float32(1.0) / d)
            ls = np.clip(I1.nearest_int(np.float32(0.5) * (idv * sc_blk - np.float32(1.0))), 0, 7)
            qs_blk = qs_all[a:a + NB_PER].reshape(-1)
            qh_blk = np.zeros(16, np.uint8)
            sc16 = np.zeros(4, np.uint16)
            for ib in range(NB_PER):
                hb0 = int(hi_all[a + ib, 0]) | (int(hi_all[a + ib, 1]) << 4)
                hb1 = int(hi_all[a + ib, 2]) | (int(hi_all[a + ib, 3]) << 4)
                msk = MASKS[int(shifts[a + ib])]
                qh_blk[2 * ib + 0] = np.uint8(hb0 | msk)
                qh_blk[2 * ib + 1] = np.uint8(hb1 | msk)
                l = int(ls[ib])
                j = ib // 2
                sh = 0 if (ib % 2 == 0) else 6
                sc16[j] |= np.uint16(l << sh)
                sc16[j] |= np.uint16(l << (sh + 3))
            s16 = np.array([d * np.float32(1.1125)], np.float16).view(np.uint16)[0]
            sc16[0] |= np.uint16((s16 & 0x000F) << 12)
            sc16[1] |= np.uint16((s16 & 0x00F0) << 8)
            sc16[2] |= np.uint16((s16 & 0x0F00) << 4)
            sc16[3] |= np.uint16(s16 & 0xF000)
            out_flat[blk] = np.concatenate([qs_blk, qh_blk, sc16.view(np.uint8)])

    return out
