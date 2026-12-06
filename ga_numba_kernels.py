"""ga_numba_kernels.py -- IQ 量化核心循环的 numba 实现。

numba 不支持 float16，所以所有 fp16 写入都用位操作手动完成
（_f32_to_f16_bits，已验证与 numpy 的 astype(np.float16) 逐位一致）。

覆盖：
  * IQ4_XS：非线性 4-bit 格点 + 超块尺度（原纯 Python 逐块循环，最慢）
  * IQ4_NL：同族，单块版
  * 格点搜索 grid_search_*：IQ1/IQ2/IQ3 共用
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
QK4_NL = 32

KV_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32)
MID_IQ4NL = (np.float32(0.5) * (KV_IQ4NL[:-1] + KV_IQ4NL[1:])).astype(np.float32)


if HAS_NUMBA:

    @njit(cache=True, fastmath=False)
    def f32_to_f16_bits(v):
        """float32 -> float16 位模式（round-to-nearest-even）。

        numba 不支持 float16 类型，只能手工做位转换。
        与 numpy 的 np.float32(x).astype(np.float16).view(np.uint16) 一致。
        """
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
    def _best_index_iq4nl(v, mid):
        """v -> 0..15（C 的语义：v < mid[k] 则取 k）。"""
        for k in range(15):
            if v < mid[k]:
                return k
        return 15

    @njit(cache=True, fastmath=False)
    def iq4_xs_one_block(x, qw, nt, kvalues, mid):
        """单个 QK_K 超块 -> 136 字节。"""
        nb = QK_K // QK4_NL
        # numpy 版用 float64 算 sigma2：np.sum(x.astype(np.float64)**2)
        # 必须一致，否则尺度会有 0.7% 偏差
        s64 = np.float64(0.0)
        for j in range(QK_K):
            _v = np.float64(x[j])
            s64 += _v * _v
        sigma2 = np.float32(np.float32(2.0) * np.float32(s64 / np.float64(QK_K)))

        scales = np.zeros(nb, np.float32)
        L = np.zeros(QK_K, np.uint8)
        max_scale = np.float32(0.0)
        amax_scale = np.float32(0.0)
        weight = np.zeros(QK4_NL, np.float32)
        have_qw = qw.shape[0] == QK_K

        for ib in range(nb):
            off = ib * QK4_NL
            if have_qw:
                for j in range(QK4_NL):
                    weight[j] = qw[off + j] * np.sqrt(sigma2 + x[off + j] * x[off + j])
            else:
                for j in range(QK4_NL):
                    weight[j] = x[off + j] * x[off + j]

            amax = np.float32(0.0)
            mx = np.float32(0.0)
            for j in range(QK4_NL):
                ax = abs(x[off + j])
                if ax > amax:
                    amax = ax
                    mx = x[off + j]
            if amax < np.float32(1e-15):
                scales[ib] = np.float32(0.0)
                continue

            if nt > 0:
                d0 = -mx / kvalues[0]
            else:
                d0 = mx / kvalues[0]
            ntl = 2 * nt + 2 if nt >= 0 else 1
            idt = np.zeros(16, np.float32)
            idt[0] = np.float32(1.0) / d0
            for t in range(1, ntl):
                idt[t] = (np.float32(t - 1 - nt) + kvalues[0]) / mx

            sqx = np.zeros(16, np.float32)
            sq2 = np.zeros(16, np.float32)
            for j in range(QK4_NL):
                w = weight[j]
                xv = x[off + j]
                for t in range(ntl):
                    q = kvalues[_best_index_iq4nl(idt[t] * xv, mid)]
                    sqx[t] += w * q * xv
                    sq2[t] += w * q * q

            if sq2[0] > 0:
                dd = sqx[0] / sq2[0]
            else:
                dd = np.float32(0.0)
            best = dd * sqx[0]
            for t in range(1, ntl):
                if sq2[t] > 0 and sqx[t] * sqx[t] > best * sq2[t]:
                    dd = sqx[t] / sq2[t]
                    best = dd * sqx[t]
            scales[ib] = dd
            ad = abs(dd)
            if ad > amax_scale:
                amax_scale = ad
                max_scale = dd

        d_sb = -max_scale / np.float32(32.0)
        d_h_bits = f32_to_f16_bits(d_sb)
        if d_sb != 0:
            id_sb = np.float32(1.0) / d_sb
        else:
            id_sb = np.float32(0.0)

        scales_l = np.zeros(4, np.uint8)
        scales_h = np.zeros(1, np.uint16)

        for ib in range(nb):
            # 复刻 numpy 的 np.round(np.float32(v))：经 float64 舍入
            _t64 = np.float64(id_sb) * np.float64(scales[ib])
            l = int(round(_t64))
            if l < -32:
                l = -32
            if l > 31:
                l = 31
            dl = d_sb * np.float32(l)
            if dl != 0:
                idl = np.float32(1.0) / dl
            else:
                idl = np.float32(0.0)
            off = ib * QK4_NL
            for j in range(QK4_NL):
                L[off + j] = _best_index_iq4nl(idl * x[off + j], mid)
            l += 32
            ll = l & 0xF
            lh = l >> 4
            if ib % 2 == 0:
                scales_l[ib // 2] = ll
            else:
                scales_l[ib // 2] |= (ll << 4)
            scales_h[0] |= np.uint16(lh << (2 * (ib % 8)))

        out = np.zeros(136, np.uint8)
        out[0] = np.uint8(d_h_bits & np.uint16(0xFF))
        out[1] = np.uint8((d_h_bits >> np.uint16(8)) & np.uint16(0xFF))
        shv = scales_h[0]
        out[2] = np.uint8(shv & np.uint16(0xFF))
        out[3] = np.uint8((shv >> np.uint16(8)) & np.uint16(0xFF))
        for i in range(4):
            out[4 + i] = scales_l[i]
        for i in range(QK_K // 32):
            for j in range(16):
                out[8 + 16 * i + j] = (L[32 * i + j] | (L[32 * i + 16 + j] << 4))
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def iq4_xs_encode_all(x, qw, nt, kvalues, mid):
        """x/qw: (M, QK_K) -> (M, 136)"""
        M = x.shape[0]
        out = np.zeros((M, 136), np.uint8)
        for m in prange(M):
            out[m] = iq4_xs_one_block(x[m], qw[m], nt, kvalues, mid)
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def grid_search_batch(u_all, xb_all, w_all, scale_all, xx_all,
                          kmap, cnt, offs, nbs_flat, lig_all, D):
        """批量格点搜索（IQ1/IQ2/IQ3 共用）。

        u_all      (n,)        格点索引
        xb_all     (n, D)      原始值
        w_all      (n, D)      权重
        scale_all  (n,)        尺度
        xx_all     (n, 3)      量化值表
        kmap/cnt/offs/nbs_flat/lig_all   CSR 表
        返回 (n,) 格点下标
        """
        n = u_all.shape[0]
        out = np.zeros(n, np.int64)
        for i in prange(n):
            u = u_all[i]
            m = kmap[u]
            if m >= 0:
                out[i] = m
                continue
            c = cnt[u]
            if c <= 0:
                out[i] = 0
                continue
            o = offs[u]
            v0 = xx_all[i, 0]
            v1 = xx_all[i, 1]
            v2 = xx_all[i, 2]
            sc = scale_all[i]
            best_d2 = np.float32(1e30)
            best_gi = np.int64(0)
            for j in range(c):
                gi = nbs_flat[o + j]
                d2 = np.float32(0.0)
                for e in range(D):
                    code = lig_all[gi, e]
                    if code == 0:
                        q = v0
                    elif code == 1:
                        q = v1
                    else:
                        q = v2
                    df = sc * q - xb_all[i, e]
                    d2 += w_all[i, e] * df * df
                if d2 < best_d2:
                    best_d2 = d2
                    best_gi = gi
            out[i] = best_gi
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def grid_search_batch_L(u_all, xb_all, w_all, scale_all,
                            kmap, cnt, offs, nbs_flat, coord_all, lig_all, D):
        """IQ2/IQ3 用的格点搜索，直接产出 L（2/3-bit 码）。

        与 GPU kernel 语义一致：距离用【坐标值】coord（1/3/5/7），不经过 xx。
            df = scale * coord[cand, e] - xb[i, e]
        返回 (n, D) int8。
        """
        n = u_all.shape[0]
        out = np.zeros((n, D), np.int8)
        for i in prange(n):
            u = u_all[i]
            m = kmap[u]
            gi = np.int64(0)
            if m >= 0:
                gi = m
            else:
                c = cnt[u]
                if c <= 0:
                    gi = 0
                else:
                    o = offs[u]
                    sc = scale_all[i]
                    best_d2 = np.float32(1e30)
                    for j in range(c):
                        cand = nbs_flat[o + j]
                        d2 = np.float32(0.0)
                        for e in range(D):
                            df = sc * coord_all[cand, e] - xb_all[i, e]
                            d2 += w_all[i, e] * df * df
                        if d2 < best_d2:
                            best_d2 = d2
                            gi = cand
            for e in range(D):
                out[i, e] = lig_all[gi, e]
        return out

    @njit(cache=True, fastmath=False)
    def _make_qp_scale(x, w, n, nmax):
        """C 的 make_qp_quants，只返回 scale。"""
        mx = np.float32(0.0)
        for i in range(n):
            if x[i] > mx:
                mx = x[i]
        if mx < np.float32(1e-15):
            return np.float32(0.0)

        isc = np.float32(nmax) / mx

        # 初始 MSE
        best_mse = np.float32(0.0)
        sc = np.float32(1.0) / isc
        for i in range(n):
            l = (np.float32(isc * x[i] + np.float32(12582912.0)).view(np.int32)
                 & 0x007FFFFF) - 0x00400000
            if l > nmax:
                l = nmax
            df = x[i] - sc * np.float32(l)
            best_mse += w[i] * df * df

        for it in range(-4, 5):
            if it == 0:
                continue
            isc2 = (np.float32(0.1 * it) + np.float32(nmax)) / mx
            sc2 = np.float32(1.0) / isc2
            mse = np.float32(0.0)
            for i in range(n):
                l = (np.float32(isc2 * x[i] + np.float32(12582912.0)).view(np.int32)
                     & 0x007FFFFF) - 0x00400000
                if l > nmax:
                    l = nmax
                df = x[i] - sc2 * np.float32(l)
                mse += w[i] * df * df
            if mse < best_mse:
                best_mse = mse
                isc = isc2

        L = np.zeros(n, np.int32)
        sumlx = np.float32(0.0)
        suml2 = np.float32(0.0)
        for i in range(n):
            l = (np.float32(isc * x[i] + np.float32(12582912.0)).view(np.int32)
                 & 0x007FFFFF) - 0x00400000
            if l > nmax:
                l = nmax
            if l < 0:
                l = 0
            L[i] = l
            sumlx += w[i] * x[i] * np.float32(l)
            suml2 += w[i] * np.float32(l) * np.float32(l)

        for _t in range(5):
            nch = 0
            for i in range(n):
                slx = sumlx - w[i] * x[i] * np.float32(L[i])
                sl2 = suml2 - w[i] * np.float32(L[i]) * np.float32(L[i])
                if slx > 0 and sl2 > 0:
                    nl = (np.float32(x[i] * sl2 / slx + np.float32(12582912.0)).view(np.int32)
                          & 0x007FFFFF) - 0x00400000
                    if nl > nmax:
                        nl = nmax
                    if nl != L[i] and nl >= 0:
                        slx2 = slx + w[i] * x[i] * np.float32(nl)
                        sl22 = sl2 + w[i] * np.float32(nl) * np.float32(nl)
                        if slx2 * slx2 * suml2 > sumlx * sumlx * sl22:
                            L[i] = nl
                            sumlx = slx2
                            suml2 = sl22
                            nch += 1
            if nch == 0:
                break

        if suml2 > 0:
            return sumlx / suml2
        return np.float32(0.0)

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_select_best(xv, wv, waux, safe_mx,
                        kmap, cnt, offs, nbs_flat, coord_all, lig_all,
                        NIS, ngrp, kMaxQ):
        """IQ2 系列的「候选构造 + 搜索 + 打分选优」，全部在 kernel 内。

        xv/wv/waux  (G, 32)   组数据（已处理符号）
        safe_mx     (G,)      每组的 max
        ngrp                  每行 32 元素里有几个 8 元组（固定 4）

        返回 (Lbest (G,32) uint8, scale_best (G,), ok (G,))
        """
        G = xv.shape[0]
        Lbest = np.zeros((G, 32), np.uint8)
        scbest = np.zeros(G, np.float32)
        okv = np.zeros(G, np.bool_)

        for g in range(G):
            mx = safe_mx[g]
            if mx < np.float32(1e-15):
                continue
            # C: make_qp_quants(32, kMaxQ+1, xval, L, weight) -> eff_max = scale*kMaxQ
            sc0 = _make_qp_scale(xv[g], wv[g], 32, kMaxQ + 1)
            eff = sc0 * np.float32(kMaxQ)
            if eff <= 0:
                continue

            bscore = np.float32(0.0)
            bsc = np.float32(0.0)
            bL = np.zeros(32, np.uint8)
            got = False

            for is_ in range(NIS):
                idv = (np.float32(2 * kMaxQ - 1) + np.float32(0.1) * np.float32(is_ - 6)) / eff
                ts = np.float32(1.0) / idv

                Laux = np.zeros(32, np.uint8)
                for k in range(ngrp):
                    u = 0
                    for e in range(8):
                        v = np.float32(0.5) * (idv * xv[g, k * 8 + e] - np.float32(1.0))
                        l = (np.float32(v + np.float32(12582912.0)).view(np.int32)
                             & 0x007FFFFF) - 0x00400000
                        if l < 0:
                            l = 0
                        if l > kMaxQ - 1:
                            l = kMaxQ - 1
                        u |= (l << (2 * e))
                    # 搜索
                    m = kmap[u]
                    gi = np.int64(0)
                    if m >= 0:
                        gi = m
                    else:
                        c = cnt[u]
                        if c > 0:
                            o = offs[u]
                            bestd = np.float32(3.4e38)
                            for j in range(c):
                                cand = nbs_flat[o + j]
                                d2 = np.float32(0.0)
                                for e in range(8):
                                    df = ts * coord_all[cand, e] - xv[g, k * 8 + e]
                                    d2 += waux[g, k * 8 + e] * df * df
                                if d2 < bestd:
                                    bestd = d2
                                    gi = cand
                    for e in range(8):
                        Laux[k * 8 + e] = lig_all[gi, e]

                # 打分
                sqx = np.float32(0.0)
                sq2 = np.float32(0.0)
                for i in range(32):
                    q = np.float32(2 * int(Laux[i]) + 1)
                    sqx += wv[g, i] * xv[g, i] * q
                    sq2 += wv[g, i] * q * q
                if sq2 > 0:
                    s_ = sqx / sq2
                    this = s_ * sqx
                    if this > bscore:
                        bscore = this
                        bsc = s_
                        for i in range(32):
                            bL[i] = Laux[i]
                        got = True

            if got:
                for i in range(32):
                    Lbest[g, i] = bL[i]
                scbest[g] = bsc
                okv[g] = True

        return Lbest, scbest, okv

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_signs_batch(xg, weight, M, n_ib, n_grp=4):
        """IQ2 的符号处理：负数翻正，奇数个负数时翻最小权重那个。

        xg      (M, n_ib, 32) 原始值
        weight  (M, n_ib, 32) 权重
        返回 (xval (M,n_ib,32) f32, signs (M,n_ib,4) uint8)

        替代原来的：
            blk = (xg<0).reshape(...)
            for a,b,c in zip(*np.nonzero(odd)):   <- 这个 Python 循环
        """
        xval = np.abs(xg).astype(np.float32)
        signs = np.zeros((M, n_ib, n_grp), np.uint8)

        for m in prange(M):
            for ib in range(n_ib):
                for k in range(n_grp):
                    sv = np.uint8(0)
                    nflip = 0
                    for i in range(8):
                        v = xg[m, ib, k * 8 + i]
                        if v < 0:
                            nflip += 1
                            sv |= np.uint8(1 << i)
                    if nflip % 2 == 1:
                        imin = 0
                        mn = np.float32(3.4e38)
                        for i in range(8):
                            a = (weight[m, ib, k * 8 + i]
                                 * xg[m, ib, k * 8 + i] * xg[m, ib, k * 8 + i])
                            if a < mn:
                                mn = a
                                imin = i
                        xval[m, ib, k * 8 + imin] = -xval[m, ib, k * 8 + imin]
                        sv ^= np.uint8(1 << imin)
                    signs[m, ib, k] = sv & np.uint8(127)
        return xval, signs

    @njit(parallel=True, cache=True, fastmath=False)
    def grid_search_batch_gi_L(u_all, xb_all, w_all, scale_all,
                               kmap, cnt, offs, nbs_flat, coord_all, lig_all, D):
        """同时返回格点索引 gi 和 L。"""
        n = u_all.shape[0]
        out_gi = np.zeros(n, np.int64)
        out_L = np.zeros((n, D), np.int8)
        for i in prange(n):
            u = u_all[i]
            m = kmap[u]
            gi = np.int64(0)
            if m >= 0:
                gi = m
            else:
                c = cnt[u]
                if c > 0:
                    o = offs[u]
                    sc = scale_all[i]
                    bestd = np.float32(3.4e38)
                    for j in range(c):
                        cand = nbs_flat[o + j]
                        d2 = np.float32(0.0)
                        for e in range(D):
                            df = sc * coord_all[cand, e] - xb_all[i, e]
                            d2 += w_all[i, e] * df * df
                        if d2 < bestd:
                            bestd = d2
                            gi = cand
            out_gi[i] = gi
            for e in range(D):
                out_L[i, e] = lig_all[gi, e]
        return out_gi, out_L

    @njit(parallel=True, cache=True, fastmath=False)
    def iq1s_assembly(scales, qs_all, hi_all, shifts, G4, nblk32):
        """IQ1_S 的最后字节组装（50 字节/超块）。

        scales  (G,)          每 32 元素块的尺度
        qs_all  (G, 4)        格点索引低 8 位
        hi_all  (G, 4)        格点索引高 3 位
        shifts  (G,)          符号（+1/-1）
        G4                    超块数（= G / nblk32）
        返回 (G4, 50) uint8
        """
        out = np.zeros((G4, 50), np.uint8)
        for blk in prange(G4):
            a = blk * nblk32
            # 该超块的最大尺度
            ms = np.float32(0.0)
            for ib in range(nblk32):
                if scales[a + ib] > ms:
                    ms = scales[a + ib]
            if ms == 0:
                continue

            d = ms / np.float32(15.0)
            d16 = np.float32(d * np.float32(1.125))
            # f32 -> f16 位
            bits = f32_to_f16_bits(d16)
            out[blk, 0] = np.uint8(bits & np.uint16(0xFF))
            out[blk, 1] = np.uint8((bits >> np.uint16(8)) & np.uint16(0xFF))

            idv = np.float32(1.0) / d
            # qs：32 字节
            for ib in range(nblk32):
                for k in range(4):
                    out[blk, 2 + ib * 4 + k] = np.uint8(qs_all[a + ib, k] & 0xFF)
            # qh：8 个 uint16 = 16 字节
            for ib in range(nblk32):
                l = (np.float32(np.float32(0.5) * (idv * scales[a + ib] - np.float32(1.0))
                                + np.float32(12582912.0)).view(np.int32)
                     & 0x007FFFFF) - 0x00400000
                if l < 0:
                    l = 0
                if l > 7:
                    l = 7
                h = 0
                for k in range(4):
                    h |= (int(hi_all[a + ib, k]) << (3 * k))
                if shifts[a + ib] == -1:
                    h |= 0x8000
                h |= (int(l) << 12)
                out[blk, 34 + ib * 2] = np.uint8(h & 0xFF)
                out[blk, 34 + ib * 2 + 1] = np.uint8((h >> 8) & 0xFF)
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def iq1m_assembly(scales, qs_all, hi_all, shifts, MASKS, G4, NB_PER):
        """IQ1_M 字节组装（56 字节/超块）。

        NB_PER = 16（16 元素块数）
        组装按 32 元素/4 个 idx 进行，即 8 组。
          qs[32]   : 8 组 x 4 idx 的低 8 位
          qh[16]   : 8 组 x 2 字节（idx 高位 + 符号位）
          scales[8]: 4 个 uint16，装 16 个 3-bit 尺度 + fp16 d
        """
        out = np.zeros((G4, 56), np.uint8)
        NB32 = NB_PER // 2          # 8 组（32 元素/组）

        for blk in prange(G4):
            a = blk * NB_PER
            ms = np.float32(0.0)
            for ib in range(NB_PER):
                if scales[a + ib] > ms:
                    ms = scales[a + ib]
            if ms == 0:
                continue

            d = ms / np.float32(15.0)
            idv = np.float32(1.0) / d

            sc16 = np.zeros(4, np.uint16)

            # 8 组，每组 32 元素 = 2 个 16 元素块 = 4 个 idx
            for g in range(NB32):
                ib0 = a + 2 * g          # 前 16 元素块
                ib1 = a + 2 * g + 1      # 后 16 元素块
                # 每组 4 个 idx：前 2 个来自 ib0，后 2 个来自 ib1
                for k in range(4):
                    src = ib0 if k < 2 else ib1
                    kk = k if k < 2 else (k - 2)
                    out[blk, g * 4 + k] = np.uint8(qs_all[src, kk] & 0xFF)
                # qh[2*g]：idx0,idx1 的高位 + delta 位
                hb0 = (int(hi_all[ib0, 0]) | (int(hi_all[ib0, 1]) << 4))
                hb1 = (int(hi_all[ib1, 0]) | (int(hi_all[ib1, 1]) << 4))
                msk0 = int(MASKS[int(shifts[ib0])])
                msk1 = int(MASKS[int(shifts[ib1])])
                out[blk, 32 + 2 * g] = np.uint8(hb0 | msk0)
                out[blk, 32 + 2 * g + 1] = np.uint8(hb1 | msk1)

                # 尺度：ib0 写 bit(6*(g%2)+0)，ib1 写 bit(6*(g%2)+3)
                for j, ibx in enumerate((ib0, ib1)):
                    l = (np.float32(np.float32(0.5) * (idv * scales[ibx] - np.float32(1.0))
                                    + np.float32(12582912.0)).view(np.int32)
                         & 0x007FFFFF) - 0x00400000
                    if l < 0:
                        l = 0
                    if l > 7:
                        l = 7
                    half = g // 2
                    sh = 6 * (g % 2) + (0 if j == 0 else 3)
                    sc16[half] |= np.uint16(int(l) << sh)

            s16 = f32_to_f16_bits(np.float32(d * np.float32(1.1125)))
            sc16[0] |= np.uint16((s16 & np.uint16(0x000F)) << 12)
            sc16[1] |= np.uint16((s16 & np.uint16(0x00F0)) << 8)
            sc16[2] |= np.uint16((s16 & np.uint16(0x0F00)) << 4)
            sc16[3] |= np.uint16(s16 & np.uint16(0xF000))
            for j in range(4):
                out[blk, 48 + 2 * j] = np.uint8(sc16[j] & np.uint16(0xFF))
                out[blk, 48 + 2 * j + 1] = np.uint8((sc16[j] >> np.uint16(8)) & np.uint16(0xFF))
        return out

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_cand_batch(xv, safe_mx, is_lo, n_is, BLK, n_grp, kMaxQ):
        """IQ2 候选构造：生成 (G, n_is, n_grp) 的 u 索引和 (G, n_is) 的 ts。

        C:
            id = (2*kMaxQ-1 + is*0.1f)/max
            for k in 0..n_grp-1:
                l = MAX(0, MIN(kMaxQ-1, nearest_int(0.5f*(id*xval[8k+i]-1))))
                u |= l << (2*i)
        """
        G = xv.shape[0]
        u_out = np.zeros((G, n_is, n_grp), np.int32)
        ts_out = np.zeros((G, n_is), np.float32)
        for g in prange(G):
            mx = safe_mx[g]
            if mx < np.float32(1e-15):
                continue
            for s in range(n_is):
                isv = np.float32(is_lo + s)
                idv = (np.float32(2 * kMaxQ - 1) + np.float32(0.1) * isv) / mx
                ts_out[g, s] = np.float32(1.0) / idv
                for k in range(n_grp):
                    u = 0
                    for i in range(8):
                        t = np.float32(0.5) * (idv * xv[g, k * 8 + i] - np.float32(1.0))
                        l = (np.float32(t + np.float32(12582912.0)).view(np.int32)
                             & 0x007FFFFF) - 0x00400000
                        if l < 0:
                            l = 0
                        if l > kMaxQ - 1:
                            l = kMaxQ - 1
                        u |= (l << (2 * i))
                    u_out[g, s, k] = u
        return u_out, ts_out

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_stage1(xv, wv, waux, safe_mx, kmap, cnt, offs, nbs, coord, lig,
                   is_lo, n_is, BLK, n_grp, kMaxQ):
        """IQ2 第一阶段融合。

        xv/wv/waux (G, BLK)    组数据（waux = sqrt(wv)）
        safe_mx    (G,)
        is_lo, n_is            候选范围起点与个数（IQ2_XXS: -6,13  IQ2_XS: -9,19）
        返回 (Lbest (G,BLK) uint8, scale_best (G,) f32, ok (G,) bool)
        """
        G = xv.shape[0]
        Lbest = np.zeros((G, BLK), np.uint8)
        scbest = np.zeros(G, np.float32)
        okv = np.zeros(G, np.bool_)

        for g in range(G):
            mx = safe_mx[g]
            if mx < np.float32(1e-15):
                continue

            bscore = np.float32(-1.0)
            bsc = np.float32(0.0)
            bL = np.zeros(BLK, np.uint8)
            got = False

            for s_ in range(n_is):
                isv = np.float32(is_lo + s_)
                idv = (np.float32(2 * kMaxQ - 1) + np.float32(0.1) * isv) / mx
                this_sc = np.float32(1.0) / idv

                Laux = np.zeros(BLK, np.uint8)
                for k in range(n_grp):
                    u = 0
                    for i in range(8):
                        t = np.float32(0.5) * (idv * xv[g, k * 8 + i] - np.float32(1.0))
                        l = (np.float32(t + np.float32(12582912.0)).view(np.int32)
                             & 0x007FFFFF) - 0x00400000
                        if l < 0:
                            l = 0
                        if l > kMaxQ - 1:
                            l = kMaxQ - 1
                        u |= (l << (2 * i))
                    # 格点搜索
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
                                    df = this_sc * coord[cand, i] - xv[g, k * 8 + i]
                                    d2 += waux[g, k * 8 + i] * df * df
                                if d2 < bd:
                                    bd = d2
                                    bgi = cand
                            gi = bgi
                        else:
                            gi = 0
                    for i in range(8):
                        Laux[k * 8 + i] = lig[gi, i]

                # 打分
                sqx = np.float32(0.0)
                sq2 = np.float32(0.0)
                for i in range(BLK):
                    q = np.float32(2 * int(Laux[i]) + 1)
                    sqx += wv[g, i] * xv[g, i] * q
                    sq2 += wv[g, i] * q * q
                if sq2 > 0:
                    sc_ = sqx / sq2
                    this = sc_ * sqx
                    if this > bscore:
                        bscore = this
                        bsc = sc_
                        for i in range(BLK):
                            bL[i] = Laux[i]
                        got = True

            if got:
                for i in range(BLK):
                    Lbest[g, i] = bL[i]
                scbest[g] = bsc
                okv[g] = True

        return Lbest, scbest, okv

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_score(Lcand, wv, xv, BLK):
        """计算 IQ2 打分（返回 sqx 与 sq2，形状 (G, NIS)）。

        Lcand (G, NIS, BLK) uint8
        wv/xv (G, BLK)      float32
        """
        G = Lcand.shape[0]
        NIS = Lcand.shape[1]
        sqx = np.zeros((G, NIS), np.float32)
        sq2 = np.zeros((G, NIS), np.float32)
        for g in prange(G):
            for s_ in range(NIS):
                a = np.float32(0.0)
                b = np.float32(0.0)
                for i in range(BLK):
                    q = np.float32(2 * int(Lcand[g, s_, i]) + 1)
                    w = wv[g, i]
                    a += w * xv[g, i] * q
                    b += w * q * q
                sqx[g, s_] = a
                sq2[g, s_] = b
        return sqx, sq2

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_stage1_v2(xv, wv, waux, safe_mx, kmap, cnt, offs, nbs, coord, lig,
                      is_lo, n_is, kMaxQ):
        """IQ2 第一阶段融合（BLK=32 版，IQ2_XXS 用）。

        与 iq2_stage1 的区别：Laux/bL 用定长 32 数组，numba 会放在栈上，
        避免每个 g 循环的堆分配。
        """
        G = xv.shape[0]
        BLK = 32          # IQ2_XXS 固定
        NGRP = 4
        Lbest = np.zeros((G, BLK), np.uint8)
        scbest = np.zeros(G, np.float32)
        okv = np.zeros(G, np.bool_)

        Laux = np.zeros(BLK, np.uint8)
        bL = np.zeros(BLK, np.uint8)

        for g in range(G):
            mx = safe_mx[g]
            if mx < np.float32(1e-15):
                continue
            bscore = np.float32(-1.0)
            bsc = np.float32(0.0)
            got = False
            for s_ in range(n_is):
                isv = np.float32(is_lo + s_)
                idv = (np.float32(2 * kMaxQ - 1) + np.float32(0.1) * isv) / mx
                this_sc = np.float32(1.0) / idv
                for k in range(NGRP):
                    u = 0
                    for i in range(8):
                        t = np.float32(0.5) * (idv * xv[g, k * 8 + i] - np.float32(1.0))
                        l = (np.float32(t + np.float32(12582912.0)).view(np.int32)
                             & 0x007FFFFF) - 0x00400000
                        if l < 0:
                            l = 0
                        if l > kMaxQ - 1:
                            l = kMaxQ - 1
                        u |= (l << (2 * i))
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
                                    df = this_sc * coord[cand, i] - xv[g, k * 8 + i]
                                    d2 += waux[g, k * 8 + i] * df * df
                                if d2 < bd:
                                    bd = d2
                                    bgi = cand
                            gi = bgi
                        else:
                            gi = 0
                    for i in range(8):
                        Laux[k * 8 + i] = lig[gi, i]
                sqx = np.float32(0.0)
                sq2 = np.float32(0.0)
                for i in range(BLK):
                    qq = np.float32(2 * int(Laux[i]) + 1)
                    sqx += wv[g, i] * xv[g, i] * qq
                    sq2 += wv[g, i] * qq * qq
                if sq2 > 0:
                    sc_ = sqx / sq2
                    this = sc_ * sqx
                    if this > bscore:
                        bscore = this
                        bsc = sc_
                        for i in range(BLK):
                            bL[i] = Laux[i]
                        got = True
            if got:
                for i in range(BLK):
                    Lbest[g, i] = bL[i]
                scbest[g] = bsc
                okv[g] = True
        return Lbest, scbest, okv

    @njit(parallel=True, cache=True, fastmath=False)
    def iq2_stage1_16(xv, wv, waux, safe_mx, kmap, cnt, offs, nbs, coord, lig,
                      is_lo, n_is, kMaxQ):
        """16 元素块 / 2 个 8 元组的第一阶段融合（IQ2_XS、IQ2_S 共用）。

        xv/wv/waux (G, 16)
        返回 (Lbest (G,16) uint8, scale_best (G,) f32, ok (G,) bool)
        """
        G = xv.shape[0]
        BLK = 16
        NGRP = 2
        Lbest = np.zeros((G, BLK), np.uint8)
        scbest = np.zeros(G, np.float32)
        okv = np.zeros(G, np.bool_)

        # 栈上的复用小数组（numba 会优化成立即分配的定长缓冲）
        Laux = np.zeros(BLK, np.uint8)
        bL = np.zeros(BLK, np.uint8)

        for g in range(G):
            mx = safe_mx[g]
            if mx < np.float32(1e-15):
                continue

            bscore = np.float32(-1.0)
            bsc = np.float32(0.0)
            got = False

            for s_ in range(n_is):
                isv = np.float32(is_lo + s_)
                idv = (np.float32(2 * kMaxQ - 1) + np.float32(0.1) * isv) / mx
                this_sc = np.float32(1.0) / idv

                for k in range(NGRP):
                    u = 0
                    for i in range(8):
                        t = np.float32(0.5) * (idv * xv[g, k * 8 + i] - np.float32(1.0))
                        l = (np.float32(t + np.float32(12582912.0)).view(np.int32)
                             & 0x007FFFFF) - 0x00400000
                        if l < 0:
                            l = 0
                        if l > kMaxQ - 1:
                            l = kMaxQ - 1
                        u |= (l << (2 * i))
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
                                    df = this_sc * coord[cand, i] - xv[g, k * 8 + i]
                                    d2 += waux[g, k * 8 + i] * df * df
                                if d2 < bd:
                                    bd = d2
                                    bgi = cand
                            gi = bgi
                        else:
                            gi = 0
                    for i in range(8):
                        Laux[k * 8 + i] = lig[gi, i]

                sqx = np.float32(0.0)
                sq2 = np.float32(0.0)
                for i in range(BLK):
                    qq = np.float32(2 * int(Laux[i]) + 1)
                    sqx += wv[g, i] * xv[g, i] * qq
                    sq2 += wv[g, i] * qq * qq
                if sq2 > 0:
                    sc_ = sqx / sq2
                    this = sc_ * sqx
                    if this > bscore:
                        bscore = this
                        bsc = sc_
                        for i in range(BLK):
                            bL[i] = Laux[i]
                        got = True

            if got:
                for i in range(BLK):
                    Lbest[g, i] = bL[i]
                scbest[g] = bsc
                okv[g] = True

        return Lbest, scbest, okv
