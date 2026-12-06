"""ga_numba_iq2.py -- IQ2_XXS / IQ2_XS 的完整 numba 编码器。

现状问题
--------
现在的流程是「numba 搜索 + numpy 打分 + numpy 组装」，
剖析显示 numba 搜索只占 ~10%，numpy 部分占了 80%+。
瓶颈是 (G, NIS, 32) 这些大张量的反复运算。

解法
----
把整个超块编码（候选构造 → 格点搜索 → 打分选优 → 位打包）
全部放进一个 njit 函数，中间量都在栈上，不落大数组。

块布局（QK_K=256，8 个 32 元素组）
--------------------------------
IQ2_XXS  66 B = fp16 d(2) + qs[64]
  每 32 元素组占 8 字节：4 个格点索引 + 4 字节(符号<<7k | scale<<28)
IQ2_XS   74 B = fp16 d(2) + qs[64] + scales[8]
  每 32 元素组占 8 字节：4 个 uint16（低 9 位索引 | 符号<<9）
  scales[ib] 低/高 4 位 = 前后半的 4-bit scale
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

QK_K = 256
KMAXQ = 3
NIS = 13


if HAS_NUMBA:
    @njit(cache=True, fastmath=False)
    def _nearest(v):
        """round-half-to-even（与 ggml nearest_int 一致）。"""
        f = np.float32(v + np.float32(12582912.0))
        return (f.view(np.int32) & 0x007FFFFF) - 0x00400000

    @njit(cache=True, fastmath=False)
    def _f16_bits(v):
        """float32 -> float16 位模式。"""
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

    @njit(cache=True, fastmath=False)
    def _make_qp_quants(xv, wt, n, nmax):
        """移植 make_qp_quants。返回 (scale, L[n])。"""
        L = np.zeros(n, np.int8)
        mx = np.float32(0.0)
        for i in range(n):
            if xv[i] > mx:
                mx = xv[i]
        if mx < np.float32(1e-15):
            return np.float32(0.0), L

        isc = np.float32(nmax) / mx

        # 初始 MSE
        best_mse = np.float32(0.0)
        for i in range(n):
            l = _nearest(isc * xv[i])
            if l > nmax:
                l = nmax
            df = xv[i] - (np.float32(1.0) / isc) * np.float32(l)
            best_mse += wt[i] * df * df

        # 试 ±4 个偏移
        for it in range(-4, 5):
            if it == 0:
                continue
            isc2 = (np.float32(0.1) * np.float32(it) + np.float32(nmax)) / mx
            mse = np.float32(0.0)
            for i in range(n):
                l = _nearest(isc2 * xv[i])
                if l > nmax:
                    l = nmax
                df = xv[i] - (np.float32(1.0) / isc2) * np.float32(l)
                mse += wt[i] * df * df
            if mse < best_mse:
                best_mse = mse
                isc = isc2

        # 用最优 isc 定 L，并算 sumlx / suml2
        sumlx = np.float32(0.0)
        suml2 = np.float32(0.0)
        for i in range(n):
            l = _nearest(isc * xv[i])
            if l > nmax:
                l = nmax
            if l < 0:
                l = 0
            L[i] = l
            sumlx += wt[i] * xv[i] * np.float32(l)
            suml2 += wt[i] * np.float32(l) * np.float32(l)

        # 5 轮逐个改进
        for _it in range(5):
            nchanged = 0
            for i in range(n):
                w = wt[i]
                li = np.float32(L[i])
                slx = sumlx - w * xv[i] * li
                sl2 = suml2 - w * li * li
                if slx > 0 and sl2 > 0:
                    nl = _nearest(xv[i] * sl2 / slx)
                    if nl > nmax:
                        nl = nmax
                    if nl < 0:
                        nl = 0
                    if nl != L[i]:
                        slx2 = slx + w * xv[i] * np.float32(nl)
                        sl22 = sl2 + w * np.float32(nl) * np.float32(nl)
                        if slx2 * slx2 * suml2 > sumlx * sumlx * sl22:
                            L[i] = nl
                            sumlx = slx2
                            suml2 = sl22
                            nchanged += 1
            if nchanged == 0:
                break

        if suml2 > 0:
            return sumlx / suml2, L
        return np.float32(0.0), L

    @njit(cache=True, fastmath=False)
    def _search8(u, xb, wa, sc, kmap, cnt, offs, nbs, coord, lig):
        """在 8 元组的邻居里搜最优格点，返回 (gi, L[8])。"""
        m = kmap[u]
        L = np.zeros(8, np.int8)
        if m >= 0:
            for e in range(8):
                L[e] = lig[m, e]
            return m, L

        c = cnt[u]
        if c <= 0:
            return 0, L
        o = offs[u]
        best = np.float32(3.4e38)
        gi = np.int64(0)
        for j in range(c):
            cand = nbs[o + j]
            d2 = np.float32(0.0)
            for e in range(8):
                df = sc * coord[cand, e] - xb[e]
                d2 += wa[e] * df * df
            if d2 < best:
                best = d2
                gi = cand
        for e in range(8):
            L[e] = lig[gi, e]
        return gi, L

    @njit(cache=True, fastmath=False)
    def _encode_block_iq2(xbl, wbl, kmap, cnt, offs, nbs, coord, lig,
                          ftype_xs):
        """编码一个 256 元素超块，返回字节数组（66 或 74）。"""
        out = np.zeros(74 if ftype_xs else 66, np.uint8)

        # sigma2
        s2 = np.float32(0.0)
        for i in range(QK_K):
            s2 += xbl[i] * xbl[i]
        s2 = s2 / np.float32(QK_K)

        scales = np.zeros(8, np.float32)
        maxsc = np.float32(0.0)

        # 每组 32 元素
        qs_idx = np.zeros((8, 4), np.int64)      # 每组的 4 个格点索引
        qs_sgn = np.zeros((8, 4), np.uint8)      # 每组的 4 个 7-bit 符号
        qs_sc = np.zeros(8, np.float32)          # 每组的 scale

        for ib in range(8):
            xb = np.zeros(32, np.float32)
            wt = np.zeros(32, np.float32)
            wa = np.zeros(32, np.float32)
            for i in range(32):
                v = xbl[ib * 32 + i]
                xb[i] = v
                me = wbl[ib * 32 + i] * np.sqrt(s2 + v * v)
                wt[i] = me
                wa[i] = np.sqrt(me)

            # 符号：每 8 元素一组，奇数个负数时翻最小权重那个
            xv = np.zeros(32, np.float32)
            sg = np.zeros(4, np.uint8)
            for k in range(4):
                nflip = 0
                sv = np.uint8(0)
                for i in range(8):
                    v = xb[k * 8 + i]
                    if v >= 0:
                        xv[k * 8 + i] = v
                    else:
                        xv[k * 8 + i] = -v
                        nflip += 1
                        sv |= np.uint8(1 << i)
                if nflip % 2 == 1:
                    imin = 0
                    mn = np.float32(3.4e38)
                    for i in range(8):
                        a = wt[k * 8 + i] * xb[k * 8 + i] * xb[k * 8 + i]
                        if a < mn:
                            mn = a
                            imin = i
                    xv[k * 8 + imin] = -xv[k * 8 + imin]
                    sv ^= np.uint8(1 << imin)
                sg[k] = sv & np.uint8(127)

            # 组的 max
            mx = np.float32(0.0)
            for i in range(32):
                if xv[i] > mx:
                    mx = xv[i]
            if mx < np.float32(1e-15):
                continue

            # 初值 scale：与现有 numpy 实现一致 = max/(2*kMaxQ-1)
            # （make_qp_quants 在 C 里只用于 IQ2_XXS 的起点，
            #   但我们的 numpy 版实际用的是 max/(2*kMaxQ-1)，必须对齐）
            sc0 = mx / np.float32(2 * KMAXQ - 1)
            eff = sc0 * np.float32(KMAXQ)
            if eff <= 0:
                continue

            best_score = np.float32(0.0)
            bestsc = sc0
            bL = np.zeros(32, np.int8)

            for is_ in range(-6, 7):
                idv = (np.float32(2 * KMAXQ - 1) + np.float32(0.1) * np.float32(is_)) / eff
                ts = np.float32(1.0) / idv

                Laux = np.zeros(32, np.int8)
                for k in range(4):
                    u = 0
                    for i in range(8):
                        l = _nearest(np.float32(0.5) * (idv * xv[k * 8 + i] - np.float32(1.0)))
                        if l < 0:
                            l = 0
                        if l > KMAXQ - 1:
                            l = KMAXQ - 1
                        Laux[k * 8 + i] = l
                    gidx = 0
                    for i in range(8):
                        gidx |= (int(Laux[k * 8 + i]) << (2 * i))
                    # 搜索（用 8 元素切片）
                    xb8 = np.zeros(8, np.float32)
                    wa8 = np.zeros(8, np.float32)
                    for i in range(8):
                        xb8[i] = xv[k * 8 + i]
                        wa8[i] = wa[k * 8 + i]
                    gi, Lg = _search8(gidx, xb8, wa8, ts, kmap, cnt, offs, nbs, coord, lig)
                    for i in range(8):
                        Laux[k * 8 + i] = Lg[i]

                # 打分
                sqx = np.float32(0.0)
                sq2 = np.float32(0.0)
                for i in range(32):
                    q = np.float32(2 * Laux[i] + 1)
                    sqx += wt[i] * xv[i] * q
                    sq2 += wt[i] * q * q
                if sq2 > 0:
                    s = sqx / sq2
                    this = s * sqx
                    if this > best_score:
                        best_score = this
                        bestsc = s
                        for i in range(32):
                            bL[i] = Laux[i]

            # 用最终 scale 再定一次 L
            if bestsc > 0:
                idv = np.float32(1.0) / bestsc
                for k in range(4):
                    u = 0
                    for i in range(8):
                        l = _nearest(np.float32(0.5) * (idv * xv[k * 8 + i] - np.float32(1.0)))
                        if l < 0:
                            l = 0
                        if l > KMAXQ - 1:
                            l = KMAXQ - 1
                        u |= (l << (2 * i))
                    xb8 = np.zeros(8, np.float32)
                    wa8 = np.zeros(8, np.float32)
                    for i in range(8):
                        xb8[i] = xv[k * 8 + i]
                        wa8[i] = wa[k * 8 + i]
                    gi, Lg = _search8(u, xb8, wa8, bestsc, kmap, cnt, offs, nbs, coord, lig)
                    for i in range(8):
                        bL[k * 8 + i] = Lg[i]
                sqx = np.float32(0.0)
                sq2 = np.float32(0.0)
                for i in range(32):
                    q = np.float32(2 * bL[i] + 1)
                    sqx += wt[i] * xv[i] * q
                    sq2 += wt[i] * q * q
                if sq2 > 0:
                    bestsc = sqx / sq2

            # 负 scale 校正
            if bestsc < 0:
                bestsc = -bestsc
                for k in range(4):
                    sg[k] = (~sg[k]) & np.uint8(127)

            # 记录组结果
            for k in range(4):
                u = 0
                for i in range(8):
                    u |= (int(bL[k * 8 + i]) << (2 * i))
                qs_idx[ib, k] = kmap[u]
                qs_sgn[ib, k] = sg[k]
            qs_sc[ib] = bestsc
            if bestsc > maxsc:
                maxsc = bestsc

        if maxsc == 0:
            return out

        d = maxsc / np.float32(31.0)
        idv = np.float32(1.0) / d
        hb = _f16_bits(d)
        out[0] = np.uint8(hb & np.uint16(0xFF))
        out[1] = np.uint8((hb >> np.uint16(8)) & np.uint16(0xFF))

        for ib in range(8):
            l = _nearest(np.float32(0.5) * (idv * qs_sc[ib] - np.float32(1.0)))
            if l < 0:
                l = 0
            if l > 15:
                l = 15
            if ftype_xs:
                # IQ2_XS: 4 个 uint16（索引 9bit | 符号<<9）
                base = 2 + 8 * ib
                for k in range(4):
                    gi = qs_idx[ib, k]
                    if gi < 0:
                        gi = -gi
                    v16 = np.uint16(gi & 0x1FF) | (np.uint16(qs_sgn[ib, k]) << np.uint16(9))
                    out[base + 2 * k] = np.uint8(v16 & np.uint16(0xFF))
                    out[base + 2 * k + 1] = np.uint8((v16 >> np.uint16(8)) & np.uint16(0xFF))
            else:
                # IQ2_XXS: 4 索引 + 4 字节(符号 | scale<<28)
                base = 2 + 8 * ib
                for k in range(4):
                    gi = qs_idx[ib, k]
                    if gi < 0:
                        gi = -gi
                    out[base + k] = np.uint8(gi & 0xFF)
                word = np.uint32(0)
                for k in range(4):
                    word |= (np.uint32(qs_sgn[ib, k]) << np.uint32(7 * k))
                word |= (np.uint32(l) << np.uint32(28))
                out[base + 4] = np.uint8(word & np.uint32(0xFF))
                out[base + 5] = np.uint8((word >> np.uint32(8)) & np.uint32(0xFF))
                out[base + 6] = np.uint8((word >> np.uint32(16)) & np.uint32(0xFF))
                out[base + 7] = np.uint8((word >> np.uint32(24)) & np.uint32(0xFF))

        if ftype_xs:
            for ib in range(8):
                l = _nearest(np.float32(0.5) * (idv * qs_sc[ib] - np.float32(1.0)))
                if l < 0:
                    l = 0
                if l > 15:
                    l = 15
                out[66 + ib] = np.uint8(l | (l << 4))
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_encode_all(x, w, kmap, cnt, offs, nbs, coord, lig, ftype_xs):
        M = x.shape[0]
        nout = 74 if ftype_xs else 66
        out = np.zeros((M, nout), np.uint8)
        for m in prange(M):
            out[m] = _encode_block_iq2(x[m], w[m], kmap, cnt, offs, nbs,
                                       coord, lig, ftype_xs)
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_xs_encode_all(x, w, kmap, cnt, offs, nbs, coord, lig, n_is=19):
        """IQ2_XS 全流程（16 元素块 / 19 候选 / 独占尺度 8 字节）。

        x/w: (M, QK_K)
        返回 (M, 74)
        """
        M = x.shape[0]
        out = np.zeros((M, 74), np.uint8)
        NIB = 16                      # QK_K/16
        NGRP = 2                      # 每块 2 个 8 元组

        for m in prange(M):
            xbl = x[m]
            wbl = w[m]

            # sigma2 = sumx2/QK_K（IQ2_XS 不带 2 倍）
            s2 = np.float32(0.0)
            for i in range(QK_K):
                s2 += xbl[i] * xbl[i]
            s2 = s2 / np.float32(QK_K)

            scales = np.zeros(NIB, np.float32)
            maxsc = np.float32(0.0)
            gi_all = np.zeros((NIB, NGRP), np.int64)
            sg_all = np.zeros((NIB, NGRP), np.uint8)

            for ib in range(NIB):
                xb = np.zeros(16, np.float32)
                wt = np.zeros(16, np.float32)
                wa = np.zeros(16, np.float32)
                for i in range(16):
                    v = xbl[ib * 16 + i]
                    xb[i] = v
                    me = wbl[ib * 16 + i] * np.sqrt(s2 + v * v)
                    wt[i] = me
                    wa[i] = np.sqrt(me)

                # 符号 + 奇数翻转
                xv = np.zeros(16, np.float32)
                sg = np.zeros(2, np.uint8)
                for k in range(2):
                    nflip = 0
                    sv = np.uint8(0)
                    for i in range(8):
                        v = xb[k * 8 + i]
                        if v >= 0:
                            xv[k * 8 + i] = v
                        else:
                            xv[k * 8 + i] = -v
                            nflip += 1
                            sv |= np.uint8(1 << i)
                    if nflip % 2 == 1:
                        imin = 0
                        mn = np.float32(3.4e38)
                        for i in range(8):
                            a = wt[k * 8 + i] * xb[k * 8 + i] * xb[k * 8 + i]
                            if a < mn:
                                mn = a
                                imin = i
                        xv[k * 8 + imin] = -xv[k * 8 + imin]
                        sv ^= np.uint8(1 << imin)
                    sg[k] = sv & np.uint8(127)

                mx = np.float32(0.0)
                for i in range(16):
                    if xv[i] > mx:
                        mx = xv[i]
                if mx < np.float32(1e-15):
                    continue

                best = np.float32(0.0)
                bscale = mx / np.float32(5.0)
                bL = np.zeros(16, np.int8)
                b_ong = np.zeros(2, np.bool_)

                for s_ in range(n_is):
                    isv = np.float32(-9 + s_)
                    idv = (np.float32(5.0) + np.float32(0.1) * isv) / mx
                    this_sc = np.float32(1.0) / idv

                    Laux = np.zeros(16, np.int8)
                    ong = np.zeros(2, np.bool_)
                    for k in range(2):
                        u = 0
                        for i in range(8):
                            t = np.float32(0.5) * (idv * xv[k * 8 + i] - np.float32(1.0))
                            l = (np.float32(t + np.float32(12582912.0)).view(np.int32)
                                 & 0x007FFFFF) - 0x00400000
                            if l < 0:
                                l = 0
                            if l > 2:
                                l = 2
                            Laux[k * 8 + i] = l
                            u |= (l << (2 * i))
                        # 格点搜索
                        gi = kmap[u]
                        if gi >= 0:
                            ong[k] = True
                            for i in range(8):
                                Laux[k * 8 + i] = lig[gi, i]
                        else:
                            c = cnt[u]
                            if c > 0:
                                o = offs[u]
                                bd = np.float32(3.4e38)
                                bgi = np.int64(0)
                                for j in range(c):
                                    cand = nbs[o + j]
                                    d2 = np.float32(0.0)
                                    for i in range(8):
                                        df = this_sc * coord[cand, i] - xv[k * 8 + i]
                                        d2 += wa[k * 8 + i] * df * df
                                    if d2 < bd:
                                        bd = d2
                                        bgi = cand
                                for i in range(8):
                                    Laux[k * 8 + i] = lig[bgi, i]

                    # 打分
                    sqx = np.float32(0.0)
                    sq2 = np.float32(0.0)
                    for i in range(16):
                        q = np.float32(2 * Laux[i] + 1)
                        sqx += wt[i] * xv[i] * q
                        sq2 += wt[i] * q * q
                    if sq2 > 0 and sqx * sqx > best * sq2:
                        bscale = sqx / sq2
                        best = bscale * sqx
                        for i in range(16):
                            bL[i] = Laux[i]
                        for k in range(2):
                            b_ong[k] = ong[k]

                # ---- 第二阶段：用最优 scale 重搜「不在格点上」的组 ----
                n_not = 0
                for k in range(2):
                    if not b_ong[k]:
                        n_not += 1
                if n_not > 0 and bscale > 0:
                    id2 = np.float32(1.0) / bscale
                    for k in range(2):
                        if b_ong[k]:
                            continue
                        u = 0
                        for i in range(8):
                            t = np.float32(0.5) * (id2 * xv[k * 8 + i] - np.float32(1.0))
                            l = (np.float32(t + np.float32(12582912.0)).view(np.int32)
                                 & 0x007FFFFF) - 0x00400000
                            if l < 0:
                                l = 0
                            if l > 2:
                                l = 2
                            u |= (l << (2 * i))
                            bL[k * 8 + i] = l
                        gi = kmap[u]
                        if gi < 0:
                            c = cnt[u]
                            if c > 0:
                                o = offs[u]
                                bd = np.float32(3.4e38)
                                bgi = np.int64(0)
                                for j in range(c):
                                    cand = nbs[o + j]
                                    d2 = np.float32(0.0)
                                    for i in range(8):
                                        df = bscale * coord[cand, i] - xv[k * 8 + i]
                                        d2 += wa[k * 8 + i] * df * df
                                    if d2 < bd:
                                        bd = d2
                                        bgi = cand
                                gi = bgi
                        if gi >= 0:
                            for i in range(8):
                                bL[k * 8 + i] = lig[gi, i]
                    sqx = np.float32(0.0)
                    sq2 = np.float32(0.0)
                    for i in range(16):
                        q = np.float32(2 * bL[i] + 1)
                        sqx += wt[i] * xv[i] * q
                        sq2 += wt[i] * q * q
                    if sq2 > 0:
                        bscale = sqx / sq2

                if bscale < 0:
                    bscale = -bscale
                    for k in range(2):
                        sg[k] = (~sg[k]) & np.uint8(127)

                for k in range(2):
                    u = 0
                    for i in range(8):
                        u |= (int(bL[k * 8 + i]) << (2 * i))
                    gi = kmap[u]
                    if gi < 0:
                        gi = -gi
                    gi_all[ib, k] = gi
                    sg_all[ib, k] = sg[k]
                scales[ib] = bscale
                # maxsc 只能累加正 scale（C 的 GGML_ASSERT(scale >= 0)）
                if bscale > maxsc:
                    maxsc = bscale

            if maxsc == 0:
                continue

            d = maxsc / np.float32(31.0)
            idv2 = np.float32(1.0) / d
            hb = _f16_bits(d)
            out[m, 0] = np.uint8(hb & np.uint16(0xFF))
            out[m, 1] = np.uint8((hb >> np.uint16(8)) & np.uint16(0xFF))

            # qs16[32]：每块 2 个 uint16（索引 9 位 | 符号 <<9）
            for ib in range(NIB):
                for k in range(2):
                    gi = gi_all[ib, k]
                    if gi < 0:
                        gi = -gi
                    v16 = np.uint16(gi & 0x1FF) | (np.uint16(sg_all[ib, k]) << np.uint16(9))
                    base = 2 + (ib * 2 + k) * 2
                    out[m, base] = np.uint8(v16 & np.uint16(0xFF))
                    out[m, base + 1] = np.uint8((v16 >> np.uint16(8)) & np.uint16(0xFF))

            # scales[8]：每字节 2 个 4-bit
            for ib in range(NIB):
                l4 = (np.float32(np.float32(0.5) * (idv2 * scales[ib] - np.float32(1.0))
                                 + np.float32(12582912.0)).view(np.int32)
                      & 0x007FFFFF) - 0x00400000
                if l4 < 0:
                    l4 = 0
                if l4 > 15:
                    l4 = 15
                if ib % 2 == 0:
                    out[m, 66 + ib // 2] = np.uint8(l4)
                else:
                    out[m, 66 + ib // 2] |= np.uint8(l4 << 4)
        return out
