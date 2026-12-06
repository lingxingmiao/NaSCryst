"""ga_iq1_gpu.py -- IQ1_S 分割点搜索的 GPU 内核。

算法要点（对应 C 的 quantize_row_iq1_s_impl）
-----------------------------------------------
每个 32 元素块：
  1. 按值排序，算前缀和 sumx[j] / sumw[j]
  2. 穷举两个分割点 (i1, i2)，把元素分成 3 组
  3. 每组映射到 x_p = {-1+δ, δ, 1+δ} 或 x_m = {-1-δ, -δ, 1-δ}
  4. 取 score = sumqx²/sumq2 最大的 (i1,i2,shift)

纯 numpy 的瓶颈是「每块 561 次 × 2 套值」的循环。
GPU 上让一个线程负责一个块，把所有 (i1,i2) 组合并行展开，
最适合的并行粒度是「一个线程一个块，内层循环 561×2 次」
（内层全是标量运算，寄存器里完成，无内存压力）。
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

QK_K = 256
BS = 32            # IQ1S_BLOCK_SIZE
DELTA = 0.125

CU_SRC = r"""
__device__ int nearest_int_f(float x) { return (int)rintf(x); }

// 一个线程处理一个 32 元素块：排序 + 穷举分割点
extern "C" __global__
void iq1_split(
    const float* __restrict__ xb,      // (B, 32) 该块的原始值
    const float* __restrict__ wt,      // (B, 32) 权重
    float* __restrict__ out_scale,     // (B,)
    int*   __restrict__ out_i1,        // (B,)
    int*   __restrict__ out_i2,        // (B,)
    int*   __restrict__ out_shift,     // (B,)
    int B)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const float* x = xb + (size_t)b * 32;
    const float* w = wt + (size_t)b * 32;

    // ---- 按值排序（插入排序，32 个元素足够快）----
    float xs[32];
    float ws[32];
    for (int i = 0; i < 32; ++i) { xs[i] = x[i]; ws[i] = w[i]; }
    for (int i = 1; i < 32; ++i) {
        float kx = xs[i], kw = ws[i];
        int j = i - 1;
        while (j >= 0 && xs[j] > kx) { xs[j+1] = xs[j]; ws[j+1] = ws[j]; --j; }
        xs[j+1] = kx; ws[j+1] = kw;
    }

    // ---- 前缀和 ----
    float sumx[33], sumw[33];
    sumx[0] = 0.f; sumw[0] = 0.f;
    for (int j = 0; j < 32; ++j) {
        sumx[j+1] = sumx[j] + ws[j] * xs[j];
        sumw[j+1] = sumw[j] + ws[j];
    }

    const float dlt = 0.125f;
    float xp[3] = {-1.f + dlt, dlt, 1.f + dlt};
    float xm[3] = {-1.f - dlt, -dlt, 1.f - dlt};

    float best_score = -1e30f;
    float best_scale = 0.f;
    int best_i1 = -1, best_i2 = -1, best_shift = 0;

    for (int s = 0; s < 2; ++s) {
        const float *xx = (s == 0) ? xp : xm;
        int shift = (s == 0) ? 1 : -1;
        for (int i1 = 0; i1 <= 32; ++i1) {
            // 段 0 的量不随 i2 变化，提到外层省一半计算
            float s0x = sumx[i1];
            float s0w = sumw[i1];
            for (int i2 = i1; i2 <= 32; ++i2) {
                float s1x = sumx[i2] - sumx[i1];
                float s2x = sumx[32] - sumx[i2];
                float s1w = sumw[i2] - sumw[i1];
                float s2w = sumw[32] - sumw[i2];

                float sumqx = s0x*xx[0] + s1x*xx[1] + s2x*xx[2];
                float sumq2 = s0w*xx[0]*xx[0] + s1w*xx[1]*xx[1] + s2w*xx[2]*xx[2];
                if (sumq2 <= 0.f) continue;
                float sc = sumqx / sumq2;
                float this_score = sc * sumqx;      // = sumqx^2/sumq2
                if (this_score > best_score) {
                    best_score = this_score;
                    best_scale = sc;
                    best_i1 = i1; best_i2 = i2; best_shift = shift;
                }
            }
        }
    }

    out_scale[b] = best_scale;
    out_i1[b] = best_i1;
    out_i2[b] = best_i2;
    out_shift[b] = best_shift;
}
"""


class IQ1Splitter:
    """IQ1_S 分割点搜索的 GPU 封装。"""

    _inst = None

    @classmethod
    def get(cls, device: int = 0):
        if cls._inst is None:
            cls._inst = cls(device)
        return cls._inst

    def __init__(self, device: int = 0):
        if not HAS_CUPY:
            raise RuntimeError("cupy 不可用")
        self.device = device
        with cp.cuda.Device(device):
            mod = cp.RawModule(code=CU_SRC, backend="nvrtc",
                               options=("-std=c++11", "--fmad=false",
                                        "--prec-div=true"))
            self.kernel = mod.get_function("iq1_split")

    def split(self, xb, wt):
        """xb/wt: (B,32) -> (scale, i1, i2, shift)"""
        B = xb.shape[0]
        with cp.cuda.Device(self.device):
            d_x = cp.asarray(np.ascontiguousarray(xb, np.float32))
            d_w = cp.asarray(np.ascontiguousarray(wt, np.float32))
            d_sc = cp.empty(B, dtype=cp.float32)
            d_i1 = cp.empty(B, dtype=cp.int32)
            d_i2 = cp.empty(B, dtype=cp.int32)
            d_sh = cp.empty(B, dtype=cp.int32)
            th = 128
            self.kernel(((B + th - 1) // th,), (th,),
                        (d_x, d_w, d_sc, d_i1, d_i2, d_sh, np.int32(B)))
            return (cp.asnumpy(d_sc), cp.asnumpy(d_i1),
                    cp.asnumpy(d_i2), cp.asnumpy(d_sh))
