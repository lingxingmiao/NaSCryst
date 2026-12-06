"""ga_iq_fused.py -- IQ 量化的完全融合 GPU 内核。

为什么需要
----------
剖析显示纯 numpy 流程的耗时分布：
    候选构造 l0/u   51%
    GPU 邻居搜索    14%
    打分选择        26%
    预处理           3%
    广播            6%

即 GPU 只用了 14%，大头是 numpy 在 (G, NIS, 32) 这些巨型数组上来回搬运。
以 1.8B 模型为例，G = 32 万、NIS = 13，单个中间数组就 54 MiB。

解法
----
把「候选构造 + 邻居搜索 + 打分」合成一个 CUDA kernel：
    一个线程负责 (组, 尺度候选) 这一对
    线程内：算 32 个 l0 -> 打包 NG 个格点索引 -> 各自搜索邻居
            -> 算 sumqx/sumq2 -> 输出 score
主机只做一次 argmax 和最终组装。

这样中间量全在寄存器/共享内存里，不落显存。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _ensure_nvrtc():
    import site
    cands = [Path(sys.prefix) / "Library" / "bin"]
    try:
        for p in site.getsitepackages():
            cands.append(Path(p) / "nvidia" / "cuda_nvrtc" / "bin")
    except Exception:
        pass
    cur = os.environ.get("PATH", "")
    adds = [str(p) for p in cands if p.is_dir() and str(p) not in cur]
    if adds:
        os.environ["PATH"] = os.pathsep.join(adds) + os.pathsep + cur


_ensure_nvrtc()

try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False


# ============================================================ 融合内核

# 每个线程处理一个 (group, scale-candidate)：
#   - 由 idv 算出 32 个 l0（0..kMaxQ-1）
#   - 每 32/D 个元素打成一个格点索引，去邻居表里搜最优
#   - 汇总 sumqx / sumq2 得到该候选的 score
CU_FUSED = r"""
extern "C" __global__
void iq_fused_scores(
    const float* __restrict__ xval,    // (G, 32) 已取绝对值
    const float* __restrict__ wv,      // (G, 32) 权重
    const float* __restrict__ waux,    // (G, 32) sqrt(权重)
    const float* __restrict__ safe_mx, // (G,)   每组的 max
    float is0, float is_step,          // 尺度候选: is0 + is_step*is
    const int*   __restrict__ cnt_of,  // (KMAP,)
    const int*   __restrict__ off_of,  // (KMAP,)
    const float* __restrict__ coord,   // (nb_tot, D)
    const unsigned short* __restrict__ nbs,   // (nb_tot,)
    const unsigned char*  __restrict__ L_of,  // (gsize, D)
    float* __restrict__ out_score,     // (G, NIS)
    unsigned char* __restrict__ out_L, // (G, NIS, 32)
    float* __restrict__ out_scale,     // (G, NIS)
    int G, int NIS, int D, int kMaxQ, int bits)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= G * NIS) return;

    int g  = idx / NIS;
    int is = idx - g * NIS;

    float mx = safe_mx[g];
    float idv = ((float)(2*kMaxQ - 1) + is0 + is_step * (float)is) / mx;

    const float* xv = xval + (size_t)g * 32;
    const float* w  = wv   + (size_t)g * 32;
    const float* wa = waux + (size_t)g * 32;

    int NG = 32 / D;                 // 每 32 元素有几个格点组
    unsigned char L[32];

    float sumqx = 0.f, sumq2 = 0.f;

    for (int k = 0; k < NG; ++k) {
        // ---- 算这 D 个元素的 l0 并打包成索引 ----
        int u = 0;
        for (int i = 0; i < D; ++i) {
            float v = 0.5f * (idv * xv[k*D + i] - 1.f);
            int l = nearest_int_f(v);
            if (l < 0) l = 0;
            if (l > kMaxQ - 1) l = kMaxQ - 1;
            u |= (l << (bits * i));
        }
        // ---- 搜邻居 ----
        int nb  = cnt_of[u];
        int off = off_of[u];
        float scale = 1.f / idv;
        float best = 1e30f;
        int bestj = 0;
        for (int j = 0; j < nb; ++j) {
            const float* co = coord + (size_t)(off + j) * D;
            float d2 = 0.f;
            for (int i = 0; i < D; ++i) {
                float df = scale * co[i] - xv[k*D + i];
                d2 += wa[k*D + i] * df * df;
            }
            if (d2 < best) { best = d2; bestj = j; }
        }
        int gi = (int)nbs[off + bestj];
        const unsigned char* lb = L_of + (size_t)gi * (size_t)D;
        for (int i = 0; i < D; ++i) L[k*D + i] = lb[i];
    }

    // ---- 汇总 ----
    for (int i = 0; i < 32; ++i) {
        float q = 2.f * (float)L[i] + 1.f;
        sumqx += w[i] * xv[i] * q;
        sumq2 += w[i] * q * q;
    }

    float sc = 0.f;
    float score = -1.f;
    if (sumq2 > 0.f) {
        sc = sumqx / sumq2;
        score = sumqx * sumqx / sumq2;
    }

    out_score[(size_t)g * NIS + is] = score;
    out_scale[(size_t)g * NIS + is] = sc;
    for (int i = 0; i < 32; ++i)
        out_L[((size_t)g * NIS + is) * 32 + i] = L[i];
}

extern "C" __global__
void iq_fused_scores_blk(
    const float* __restrict__ xval,
    const float* __restrict__ wv,
    const float* __restrict__ waux,
    const float* __restrict__ safe_mx,
    float is0, float is_step,
    const int*   __restrict__ cnt_of,
    const int*   __restrict__ off_of,
    const float* __restrict__ coord,
    const unsigned short* __restrict__ nbs,
    const unsigned char*  __restrict__ L_of,
    float* __restrict__ out_score,
    unsigned char* __restrict__ out_L,
    float* __restrict__ out_scale,
    int G, int NIS, int D, int BLK, int kMaxQ, int bits)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= G * NIS) return;

    int g  = idx / NIS;
    int is = idx - g * NIS;

    float mx = safe_mx[g];
    float idv = ((float)(2*kMaxQ - 1) + is0 + is_step * (float)is) / mx;

    const float* xv = xval + (size_t)g * BLK;
    const float* w  = wv   + (size_t)g * BLK;
    const float* wa = waux + (size_t)g * BLK;

    int NG = BLK / D;
    unsigned char L[32];
    float sumqx = 0.f, sumq2 = 0.f;
    float scale = 1.f / idv;

    for (int k = 0; k < NG; ++k) {
        int u = 0;
        for (int i = 0; i < D; ++i) {
            float v = 0.5f * (idv * xv[k*D + i] - 1.f);
            int l = nearest_int_f(v);
            if (l < 0) l = 0;
            if (l > kMaxQ - 1) l = kMaxQ - 1;
            u |= (l << (bits * i));
        }
        int nb  = cnt_of[u];
        int off = off_of[u];
        float best = 1e30f;
        int bestj = 0;
        for (int j = 0; j < nb; ++j) {
            const float* co = coord + (size_t)(off + j) * D;
            float d2 = 0.f;
            for (int i = 0; i < D; ++i) {
                float df = scale * co[i] - xv[k*D + i];
                d2 += wa[k*D + i] * df * df;
            }
            if (d2 < best) { best = d2; bestj = j; }
        }
        int gi = (int)nbs[off + bestj];
        const unsigned char* lb = L_of + (size_t)gi * (size_t)D;
        for (int i = 0; i < D; ++i) L[k*D + i] = lb[i];
    }

    for (int i = 0; i < BLK; ++i) {
        float q = 2.f * (float)L[i] + 1.f;
        sumqx += w[i] * xv[i] * q;
        sumq2 += w[i] * q * q;
    }

    float sc = 0.f;
    float score = -1.f;
    if (sumq2 > 0.f) {
        sc = sumqx / sumq2;
        score = sumqx * sumqx / sumq2;
    }

    out_score[(size_t)g * NIS + is] = score;
    out_scale[(size_t)g * NIS + is] = sc;
    for (int i = 0; i < BLK; ++i)
        out_L[((size_t)g * NIS + is) * BLK + i] = L[i];
}
"""

_DEV_HELPER = r"""
// ggml 的 nearest_int 用魔数法 (x + 12582912.0f) 取整数部分，
// 在 GPU 上若编译器把 x+magic 优化成别的形式会与 CPU 不一致。
// 这里用 rintf（默认舍入模式 = 就近偶数），与 numpy 的 round-half-to-even 一致。
__device__ int nearest_int_f(float x) {
    return (int)rintf(x);
}
"""

# helper 必须放在 kernel 之前（C++ 要求先声明）
CU_FUSED_FULL = _DEV_HELPER.replace("__device__", 'extern "C" __device__') + CU_FUSED


class IQFused:
    """融合内核封装。IQ2 系列 D=8，IQ3 系列 D=4。"""

    _cache = {}

    @classmethod
    def get(cls, name: str, cache_dir=None, device: int = 0, is_range=None):
        key = (name, device, is_range)
        if key not in cls._cache:
            cls._cache[key] = cls(name, cache_dir, device, is_range)
        return cls._cache[key]

    def __init__(self, name: str, cache_dir=None, device: int = 0,
                 is_range=None):
        if not HAS_CUPY:
            raise RuntimeError("cupy 不可用")
        import ga_iq_tables as GT

        self.name = name
        self.device = device
        tab = GT.load_or_build(name, cache_dir or r"I:\ga_iq_tables",
                               log=lambda *a: None)
        pts = GT.grid_points(name)                  # (gsize, D) 坐标 1..15
        self.D = int(pts.shape[1])
        self.gsize = int(pts.shape[0])
        # IQ2: 2-bit -> kMaxQ=3 (值 0/1/2)，候选 is∈[-6,6]，步长 0.1
        # IQ3: 3-bit -> kMaxQ=8，候选 is∈[-15,15] 或 [-9,9]，步长 0.2
        self.bits = 3 if self.D == 4 else 2
        self.kMaxQ = 8 if self.bits == 3 else 3
        self.is_lo, self.is_hi = (-6, 6) if self.bits == 2 else (-15, 15)
        if is_range is not None:
            self.is_lo, self.is_hi = is_range
        self.is_mult = 0.1 if self.bits == 2 else 0.2

        off = tab["offsets"]
        nb = tab["neighbours"]
        starts = off[off >= 0]
        order = np.argsort(starts)
        starts = starts[order]
        ends = np.append(starts[1:], nb.size)

        km = tab["map"].size
        cnt = np.zeros(km, dtype=np.int32)
        offs = np.zeros(km, dtype=np.int32)
        neg = np.nonzero(tab["map"] < 0)[0]
        ks = np.searchsorted(starts, -tab["map"][neg] - 1)
        for t, i in enumerate(neg):
            k = int(ks[t])
            if k >= starts.size or starts[k] != (-tab["map"][i] - 1):
                cnt[i] = 1
                offs[i] = 0
                continue
            cnt[i] = int(ends[k] - starts[k])
            offs[i] = int(starts[k])
        pos = np.nonzero(tab["map"] >= 0)[0]
        nbs_flat = np.concatenate([nb.astype(np.uint16),
                                   tab["map"][pos].astype(np.uint16)])
        cnt[pos] = 1
        offs[pos] = (nb.size + np.arange(pos.size)).astype(np.int32)
        coord = pts.astype(np.float32)[nbs_flat]
        L_of = ((pts.astype(np.int32) - 1) // 2).astype(np.uint8)

        self.map = tab["map"]

        with cp.cuda.Device(device):
            self.d_cnt = cp.asarray(cnt)
            self.d_off = cp.asarray(offs)
            self.d_coord = cp.asarray(np.ascontiguousarray(coord))
            self.d_nbs = cp.asarray(nbs_flat)
            self.d_L = cp.asarray(L_of)
            mod = cp.RawModule(code=CU_FUSED_FULL, backend="nvrtc",
                               options=("-std=c++11", "--fmad=false", "--prec-div=true", "--prec-sqrt=true"))
            self.kernel = mod.get_function("iq_fused_scores")
            self.kernel_blk = mod.get_function("iq_fused_scores_blk")
            self.d_aux = None

    def encode(self, xval, wv, waux, safe_mx, is_arr):
        """对 (G,32) 的组批量算所有候选的 score 和 L。

        返回 (score (G,NIS), L (G,NIS,32), scale (G,NIS))
        """
        G = xval.shape[0]
        if is_arr is None:
            # 传整数偏移 is，kernel 内乘 is_mult
            is_arr = np.arange(self.is_lo, self.is_hi + 1, dtype=np.float32)
        NIS = int(is_arr.size)
        is_arr = np.ascontiguousarray(is_arr, np.float32).reshape(-1)
        is0 = float(is_arr[0]) * self.is_mult
        is_step = (float(is_arr[1] - is_arr[0]) * self.is_mult) if NIS > 1 else 0.0
        with cp.cuda.Device(self.device):
            d_x = cp.asarray(np.ascontiguousarray(xval, np.float32))
            d_w = cp.asarray(np.ascontiguousarray(wv, np.float32))
            d_wa = cp.asarray(np.ascontiguousarray(waux, np.float32))
            d_safe = cp.asarray(np.ascontiguousarray(safe_mx, np.float32))
            d_score = cp.empty((G, NIS), dtype=cp.float32)
            d_L = cp.empty((G, NIS, 32), dtype=cp.uint8)
            d_scale = cp.empty((G, NIS), dtype=cp.float32)

            total = G * NIS
            threads = 128
            blocks = (total + threads - 1) // threads
            self.kernel(
                (blocks,), (threads,),
                (d_x, d_w, d_wa, d_safe, np.float32(is0), np.float32(is_step),
                 self.d_cnt, self.d_off, self.d_coord, self.d_nbs, self.d_L,
                 d_score, d_L, d_scale,
                 np.int32(G), np.int32(NIS), np.int32(self.D),
                 np.int32(self.kMaxQ), np.int32(self.bits)))
            return cp.asnumpy(d_score), cp.asnumpy(d_L), cp.asnumpy(d_scale)

    def encode_blk(self, xval, wv, waux, safe_mx, is_arr=None, BLK=16):
        """同 encode，但 BLK 可变（IQ2_XS/IQ2_S 用 16）。

        返回 (score (G,NIS), L (G,NIS,BLK), scale (G,NIS))
        """
        G = xval.shape[0]
        if is_arr is None:
            is_arr = np.arange(self.is_lo, self.is_hi + 1, dtype=np.float32)
        NIS = int(is_arr.size)
        is_arr = np.ascontiguousarray(is_arr, np.float32).reshape(-1)
        is0 = float(is_arr[0]) * self.is_mult
        is_step = (float(is_arr[1] - is_arr[0]) * self.is_mult) if NIS > 1 else 0.0
        with cp.cuda.Device(self.device):
            d_x = cp.asarray(np.ascontiguousarray(xval, np.float32))
            d_w = cp.asarray(np.ascontiguousarray(wv, np.float32))
            d_wa = cp.asarray(np.ascontiguousarray(waux, np.float32))
            d_safe = cp.asarray(np.ascontiguousarray(safe_mx, np.float32))
            d_score = cp.empty((G, NIS), dtype=cp.float32)
            d_L = cp.empty((G, NIS, BLK), dtype=cp.uint8)
            d_scale = cp.empty((G, NIS), dtype=cp.float32)

            total = G * NIS
            threads = 128
            blocks = (total + threads - 1) // threads
            self.kernel_blk(
                (blocks,), (threads,),
                (d_x, d_w, d_wa, d_safe, np.float32(is0), np.float32(is_step),
                 self.d_cnt, self.d_off, self.d_coord, self.d_nbs, self.d_L,
                 d_score, d_L, d_scale,
                 np.int32(G), np.int32(NIS), np.int32(self.D), np.int32(BLK),
                 np.int32(self.kMaxQ), np.int32(self.bits)))
            return cp.asnumpy(d_score), cp.asnumpy(d_L), cp.asnumpy(d_scale)
