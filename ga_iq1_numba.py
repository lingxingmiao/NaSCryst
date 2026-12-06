"""ga_iq1_numba.py -- IQ1_S / IQ1_M 分割搜索的 numba 加速版。

为什么用 numba 而不是 GPU
------------------------
IQ1 的分割搜索是「每块 32 个值，穷举 561 个 (i1,i2) 组合」的纯标量循环：
  * 每个块的工作量小、分支多，GPU 上 warp 内会严重分化
  * numpy 的向量化在这里反而更慢（要建 (G,33,33) 的大张量）
numba 把循环编译成机器码，配合 prange 多核并行，实测 200 MiB/s。

numba 与 numpy 版结果**逐位一致**（已验证 scale/i1/i2/shift 全对）。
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

IQ1S_DELTA = 0.125
IQ1M_DELTA = 0.125


# ============================================================ IQ1_S

if HAS_NUMBA:
    @njit(cache=True, fastmath=False)
    def _split_iq1s_one(x, w):
        """IQ1_S 单块分割：返回 (scale, i1, i2, shift)。"""
        n = x.shape[0]
        xs = x.copy()
        ws = w.copy()
        # 插入排序（按值升序）
        for i in range(1, n):
            kx = xs[i]
            kw = ws[i]
            j = i - 1
            while j >= 0 and xs[j] > kx:
                xs[j + 1] = xs[j]
                ws[j + 1] = ws[j]
                j -= 1
            xs[j + 1] = kx
            ws[j + 1] = kw

        sumx = np.zeros(n + 1, np.float32)
        sumw = np.zeros(n + 1, np.float32)
        for j in range(n):
            sumx[j + 1] = sumx[j] + ws[j] * xs[j]
            sumw[j + 1] = sumw[j] + ws[j]

        d = np.float32(IQ1S_DELTA)
        xp0 = np.float32(-1.0) + d
        xp1 = d
        xp2 = np.float32(1.0) + d
        xm0 = np.float32(-1.0) - d
        xm1 = -d
        xm2 = np.float32(1.0) - d

        best_score = np.float32(-1e30)
        best_scale = np.float32(0.0)
        bi1 = -1
        bi2 = -1
        bshift = 0

        for s in range(2):
            if s == 0:
                v0 = xp0; v1 = xp1; v2 = xp2; shift = 1
            else:
                v0 = xm0; v1 = xm1; v2 = xm2; shift = -1
            for i1 in range(n + 1):
                s0x = sumx[i1]
                s0w = sumw[i1]
                for i2 in range(i1, n + 1):
                    s1x = sumx[i2] - sumx[i1]
                    s2x = sumx[n] - sumx[i2]
                    s1w = sumw[i2] - sumw[i1]
                    s2w = sumw[n] - sumw[i2]
                    sqx = s0x * v0 + s1x * v1 + s2x * v2
                    sq2 = s0w * v0 * v0 + s1w * v1 * v1 + s2w * v2 * v2
                    if sq2 > 0.0:
                        sc = sqx / sq2
                        this = sc * sqx
                        if this > best_score:
                            best_score = this
                            best_scale = sc
                            bi1 = i1
                            bi2 = i2
                            bshift = shift
        return best_scale, bi1, bi2, bshift

    @njit(parallel=True, cache=True, fastmath=False)
    def split_iq1s_batch(xb, wt):
        G = xb.shape[0]
        sc = np.zeros(G, np.float32)
        i1s = np.zeros(G, np.int32)
        i2s = np.zeros(G, np.int32)
        shs = np.zeros(G, np.int32)
        for g in prange(G):
            s, a, b, k = _split_iq1s_one(xb[g], wt[g])
            sc[g] = s
            i1s[g] = a
            i2s[g] = b
            shs[g] = k
        return sc, i1s, i2s, shs


# ============================================================ IQ1_M

if HAS_NUMBA:
    @njit(cache=True, fastmath=False)
    def _split_iq1m_one(x, w):
        """IQ1_M 单块分割：4 种符号组合，返回 (scale, i1, i2, k)。

        对应 C 的 px[2]/pw[2] 双前缀和 + 4 组 sumqx/sumq2。
        """
        n = x.shape[0]
        half = n // 2
        xs = x.copy()
        ws = w.copy()
        # 插入排序，同时记录原索引
        idx = np.arange(n, dtype=np.int32)
        for i in range(1, n):
            kx = xs[i]
            kw = ws[i]
            ki = idx[i]
            j = i - 1
            while j >= 0 and xs[j] > kx:
                xs[j + 1] = xs[j]
                ws[j + 1] = ws[j]
                idx[j + 1] = idx[j]
                j -= 1
            xs[j + 1] = kx
            ws[j + 1] = kw
            idx[j + 1] = ki

        # 两半的前缀和
        px = np.zeros((2, n + 1), np.float32)
        pw = np.zeros((2, n + 1), np.float32)
        for j in range(n):
            h = 0 if idx[j] < half else 1
            px[h, j + 1] = px[h, j] + ws[j] * xs[j]
            px[1 - h, j + 1] = px[1 - h, j]
            pw[h, j + 1] = pw[h, j] + ws[j]
            pw[1 - h, j + 1] = pw[1 - h, j]

        d = np.float32(IQ1M_DELTA)
        xp0 = np.float32(-1.0) + d
        xp1 = d
        xp2 = np.float32(1.0) + d
        xm0 = np.float32(-1.0) - d
        xm1 = -d
        xm2 = np.float32(1.0) - d

        cp1 = xp0 * xp0 - xp1 * xp1
        cp2 = xp1 * xp1 - xp2 * xp2
        cm1 = xm0 * xm0 - xm1 * xm1
        cm2 = xm1 * xm1 - xm2 * xm2

        best_score = np.float32(-1e30)
        best_scale = np.float32(0.0)
        bi1 = -1
        bi2 = -1
        bk = -1

        for k in range(4):
            # k: 0=(+,+) 1=(+,-) 2=(-,+) 3=(-,-)
            if k < 2:
                v0_0 = xp0; v0_1 = xp1; v0_2 = xp2
                c0_1 = cp1; c0_2 = cp2
            else:
                v0_0 = xm0; v0_1 = xm1; v0_2 = xm2
                c0_1 = cm1; c0_2 = cm2
            if k % 2 == 0:
                v1_0 = xp0; v1_1 = xp1; v1_2 = xp2
                c1_1 = cp1; c1_2 = cp2
            else:
                v1_0 = xm0; v1_1 = xm1; v1_2 = xm2
                c1_1 = cm1; c1_2 = cm2

            for i1 in range(n + 1):
                for i2 in range(i1, n + 1):
                    # 前半
                    sx0 = px[0, i1] + px[0, i2]
                    qx0 = px[0, n] * v0_2 - sx0
                    q20 = (pw[0, n] * v0_2 * v0_2
                           + pw[0, i1] * c0_1 + pw[0, i2] * c0_2)
                    # 后半
                    sx1 = px[1, i1] + px[1, i2]
                    qx1 = px[1, n] * v1_2 - sx1
                    q21 = (pw[1, n] * v1_2 * v1_2
                           + pw[1, i1] * c1_1 + pw[1, i2] * c1_2)

                    sqx = qx0 + qx1
                    sq2 = q20 + q21
                    if sq2 > 0.0:
                        sc = sqx / sq2
                        this = sc * sqx
                        if this > best_score:
                            best_score = this
                            best_scale = sc
                            bi1 = i1
                            bi2 = i2
                            bk = k
        return best_scale, bi1, bi2, bk

    @njit(parallel=True, cache=True, fastmath=False)
    def split_iq1m_batch(xb, wt):
        G = xb.shape[0]
        sc = np.zeros(G, np.float32)
        i1s = np.zeros(G, np.int32)
        i2s = np.zeros(G, np.int32)
        ks = np.zeros(G, np.int32)
        for g in prange(G):
            s, a, b, k = _split_iq1m_one(xb[g], wt[g])
            sc[g] = s
            i1s[g] = a
            i2s[g] = b
            ks[g] = k
        return sc, i1s, i2s, ks

# ============================================================ 格点搜索

if HAS_NUMBA:
    @njit(parallel=True, cache=True, fastmath=False)
    def grid_search_batch(u_all, xb_all, w_all, scale_all, xx_all,
                          kmap, cnt, offs, nbs_flat, lig_all):
        """批量格点搜索（替代 grid_index_batch_multi）。

        u_all      (n,)     2-bit 打包索引
        xb_all     (n, 8)   原始值
        w_all      (n, 8)   权重
        scale_all  (n,)     每组尺度
        xx_all     (n, 3)   量化值表（x_p 或 x_m）
        kmap       (65536,) 索引 -> 格点下标（负数是邻居偏移编码）
        cnt        (65536,) 每个索引的邻居数
        offs       (65536,) 邻居在 nbs_flat 里的起点
        nbs_flat   (nb,)    邻居的格点下标
        lig_all    (gsize,8) 格点下标 -> 2-bit 码

        返回 (n,) 格点索引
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
            # 该组的量化值表
            v0 = xx_all[i, 0]
            v1 = xx_all[i, 1]
            v2 = xx_all[i, 2]
            sc = scale_all[i]
            best_d2 = np.float32(1e30)
            best_gi = np.int64(0)
            for j in range(c):
                gi = nbs_flat[o + j]
                d2 = np.float32(0.0)
                for e in range(8):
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
