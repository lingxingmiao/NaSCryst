"""ga_iq1_cuda.py -- IQ1 的 L 构造与打包 CUDA 内核。

替代 numpy 的 argsort + take_along_axis + 位打包，
这三步在 IQ1_S 全流程里占约 26ms/79ms（33%）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_ENV = Path(sys.executable).resolve().parent
for _p in (str(_ENV / "Library" / "bin"), str(_ENV / "Scripts")):
    if os.path.isdir(_p) and _p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")

try:
    import cupy as cp
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False


CU_SRC = r"""
extern "C" __global__
void iq1_l_and_u(
    const float* __restrict__ xb,      // (G, 32) 原始值
    const int*   __restrict__ i1s,     // (G,)
    const int*   __restrict__ i2s,     // (G,)
    const float* __restrict__ scales,  // (G,)
    unsigned char* __restrict__ out_L, // (G, 32)  0/1/2
    unsigned int*  __restrict__ out_u, // (G, 4)   每 8 元素打包成 2-bit
    int G)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;

    // ---- 对 32 个值插入排序，同时记录 rank ----
    float v[32];
    int   idx[32];
    for (int i = 0; i < 32; ++i) { v[i] = xb[g * 32 + i]; idx[i] = i; }

    for (int i = 1; i < 32; ++i) {
        float kv = v[i];
        int   ki = idx[i];
        int j = i - 1;
        while (j >= 0 && v[j] > kv) {
            v[j + 1] = v[j];
            idx[j + 1] = idx[j];
            --j;
        }
        v[j + 1] = kv;
        idx[j + 1] = ki;
    }
    // idx[pos] = 原下标 -> rank[原下标] = pos
    int rank[32];
    for (int pos = 0; pos < 32; ++pos) rank[idx[pos]] = pos;

    int i1 = i1s[g];
    int i2 = i2s[g];
    float s = scales[g];
    int neg = (s < 0.f) ? 1 : 0;

    // ---- L：按 rank 查表 + 负 scale 时 2-L ----
    for (int i = 0; i < 32; ++i) {
        int r = rank[i];
        int l = (r < i1) ? 0 : ((r < i2) ? 1 : 2);
        if (neg) l = 2 - l;
        out_L[g * 32 + i] = (unsigned char)l;
    }

    // ---- 打包成 4 个 u（每 8 元素） ----
    for (int k = 0; k < 4; ++k) {
        unsigned int u = 0;
        for (int i = 0; i < 8; ++i) {
            u |= ((unsigned int)out_L[g * 32 + k * 8 + i]) << (2 * i);
        }
        out_u[g * 4 + k] = u;
    }
}

extern "C" __global__
void iq1_l_and_u_blk(
    const float* __restrict__ xb,      // (G, BLK)
    const int*   __restrict__ i1s,     // (G,)
    const int*   __restrict__ i2s,     // (G,)
    const float* __restrict__ scales,  // (G,)
    unsigned char* __restrict__ out_L, // (G, BLK)
    unsigned int*  __restrict__ out_u, // (G, BLK/8)
    int G, int BLK)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;

    float v[32];
    int   idx[32];
    for (int i = 0; i < BLK; ++i) { v[i] = xb[g * BLK + i]; idx[i] = i; }

    for (int i = 1; i < BLK; ++i) {
        float kv = v[i];
        int   ki = idx[i];
        int j = i - 1;
        while (j >= 0 && v[j] > kv) {
            v[j + 1] = v[j];
            idx[j + 1] = idx[j];
            --j;
        }
        v[j + 1] = kv;
        idx[j + 1] = ki;
    }
    int rank[32];
    for (int pos = 0; pos < BLK; ++pos) rank[idx[pos]] = pos;

    int i1 = i1s[g];
    int i2 = i2s[g];
    int neg = (scales[g] < 0.f) ? 1 : 0;

    for (int i = 0; i < BLK; ++i) {
        int r = rank[i];
        int l = (r < i1) ? 0 : ((r < i2) ? 1 : 2);
        if (neg) l = 2 - l;
        out_L[g * BLK + i] = (unsigned char)l;
    }

    int NG = BLK / 8;
    for (int k = 0; k < NG; ++k) {
        unsigned int u = 0;
        for (int i = 0; i < 8; ++i)
            u |= ((unsigned int)out_L[g * BLK + k * 8 + i]) << (2 * i);
        out_u[g * NG + k] = u;
    }
}
"""


class IQ1Cuda:
    _cache = {}

    @classmethod
    def get(cls, device: int = 0):
        if not HAS_CUPY:
            return None
        key = device
        if key not in cls._cache:
            try:
                cls._cache[key] = cls(device)
            except Exception:
                cls._cache[key] = None
        return cls._cache[key]

    def __init__(self, device: int = 0):
        self.device = device
        self.mod = cp.RawModule(code=CU_SRC, backend="nvrtc",
                                options=("-std=c++11", "--fmad=false"))
        self.kernel = self.mod.get_function("iq1_l_and_u")
        self.kernel_blk = self.mod.get_function("iq1_l_and_u_blk")

    def run(self, xb, i1s, i2s, scales):
        """返回 (L (G,32) uint8, u (G,4) uint32)。"""
        G = xb.shape[0]
        with cp.cuda.Device(self.device):
            d_x = cp.asarray(np.ascontiguousarray(xb, np.float32))
            d_i1 = cp.asarray(np.ascontiguousarray(i1s, np.int32))
            d_i2 = cp.asarray(np.ascontiguousarray(i2s, np.int32))
            d_sc = cp.asarray(np.ascontiguousarray(scales, np.float32))
            d_L = cp.empty((G, 32), dtype=cp.uint8)
            d_u = cp.empty((G, 4), dtype=cp.uint32)
            threads = 128
            blocks = (G + threads - 1) // threads
            self.kernel((blocks,), (threads,),
                        (d_x, d_i1, d_i2, d_sc, d_L, d_u, np.int32(G)))
            return cp.asnumpy(d_L), cp.asnumpy(d_u)

    def run_blk(self, xb, i1s, i2s, scales, BLK=16):
        """BLK 可变（IQ1_M 用 16）。返回 (L (G,BLK) uint8, u (G,BLK/8) uint32)。"""
        G = xb.shape[0]
        ng = BLK // 8
        with cp.cuda.Device(self.device):
            d_x = cp.asarray(np.ascontiguousarray(xb, np.float32))
            d_i1 = cp.asarray(np.ascontiguousarray(i1s, np.int32))
            d_i2 = cp.asarray(np.ascontiguousarray(i2s, np.int32))
            d_sc = cp.asarray(np.ascontiguousarray(scales, np.float32))
            d_L = cp.empty((G, BLK), dtype=cp.uint8)
            d_u = cp.empty((G, ng), dtype=cp.uint32)
            threads = 128
            blocks = (G + threads - 1) // threads
            self.kernel_blk((blocks,), (threads,),
                            (d_x, d_i1, d_i2, d_sc, d_L, d_u,
                             np.int32(G), np.int32(BLK)))
            return cp.asnumpy(d_L), cp.asnumpy(d_u)
