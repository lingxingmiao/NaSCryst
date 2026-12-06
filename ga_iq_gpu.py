"""ga_iq_gpu.py -- IQ 系列搜索的 GPU 实现（cupy RawKernel）。

为什么需要 GPU
--------------
纯 numpy 实测瓶颈是「每 MiB 数据要算 3800 万次加权距离」：
    IQ3_XXS  9809 次/块 x 1024 块/MiB
这种规则的批量距离计算正是 GPU 的强项（几千核并行），
而 numpy 只能用到单核 SIMD。

设计
----
把 search 做成一个 CUDA kernel：
    输入: us (Q,) 索引, xv/wv (Q,8 或 4) 目标与权重, sc (Q,) 尺度
          CSR 表（cnt/off/nbs_flat/coords）
    每个线程处理一个 Q，循环它自己的邻居数（中位仅 5）
    输出: gi (Q,) 最优格点下标

这样每个线程的工作量很小且独立，GPU 占用率高。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _ensure_nvrtc():
    """cupy 的 NVRTC 用私有 LoadLibrary，必须先把 env 的 Library/bin 加进 PATH。"""
    import site
    cands = []
    env_root = Path(sys.prefix)
    cands.append(env_root / "Library" / "bin")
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


# ============================================================ CUDA 源码

CU_SRC = r"""
extern "C" __global__
void iq_search_kernel(
    const int*    __restrict__ us,        // (Q,) 每个组的索引
    const float*  __restrict__ xv,        // (Q, D) 目标值
    const float*  __restrict__ wv,        // (Q, D) 权重
    const float*  __restrict__ sc,        // (Q,) 尺度
    const int*    __restrict__ cnt_of,    // (KMAP,) 每个索引的邻居数
    const int*    __restrict__ off_of,    // (KMAP,) 在 coord_flat 里的起点(邻居下标)
    const float*  __restrict__ coord_flat,// (nb_tot, D) 每个邻居的坐标
    const unsigned short* __restrict__ nbs_flat, // (nb_tot,) 邻居的格点下标
    const unsigned char*  __restrict__ L_of,     // (gsize, D) 格点下标 -> 2/3-bit 码
    int*   __restrict__ out_gi,           // (Q,)
    signed char* __restrict__ out_L,      // (Q, D)
    int Q, int D)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Q) return;

    int uu    = us[q];
    int nbs_n = cnt_of[uu];
    int off   = off_of[uu];
    float s   = sc[q];

    float best = 3.4e38f;
    int besti = 0;
    for (int j = 0; j < nbs_n; ++j) {
        const float* co = coord_flat + (size_t)(off + j) * D;
        const float* x  = xv + (size_t)q * D;
        const float* w  = wv + (size_t)q * D;
        float d2 = 0.f;
        for (int k = 0; k < D; ++k) {
            float df = s * co[k] - x[k];
            d2 += w[k] * df * df;
        }
        if (d2 < best) { best = d2; besti = j; }
    }

    int gi = (int)nbs_flat[off + besti];
    out_gi[q] = gi;
    const unsigned char* lb = L_of + (size_t)gi * D;
    for (int k = 0; k < D; ++k) out_L[(size_t)q * D + k] = lb[k];
}
"""


class IQGpuSearcher:
    """把 IQ 的 neighbors 表放到 GPU 上做批量搜索。"""

    def __init__(self, name: str, cache_dir=None, device: int = 0):
        if not HAS_CUPY:
            raise RuntimeError("cupy 不可用")
        import ga_iq_tables as GT

        self.name = name
        self.device = device
        tab = GT.load_or_build(name, cache_dir or r"I:\ga_iq_tables",
                               log=lambda *a: None)
        pts = GT.grid_points(name)                     # (gsize, D) 坐标 1..15
        self.D = pts.shape[1]
        self.gsize = pts.shape[0]
        self.L_of = ((pts.astype(np.int32) - 1) // 2).astype(np.int8)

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

        coord_flat = pts.astype(np.float32)[nbs_flat]

        with cp.cuda.Device(device):
            self.d_us = None
            self.d_cnt = cp.asarray(cnt)
            self.d_off = cp.asarray(offs)
            self.d_coord = cp.asarray(np.ascontiguousarray(coord_flat))
            self.d_nbs = cp.asarray(nbs_flat)
            self.d_L = cp.asarray(self.L_of)
            self.kernel = cp.RawKernel(CU_SRC, "iq_search_kernel")
            self.nbs_size = nbs_flat.size

    def search(self, us, xv, wv, sc):
        """us (Q,) int32, xv/wv (Q,D) f32, sc (Q,) f32 -> (gi, L)"""
        Q = us.size
        with cp.cuda.Device(self.device):
            d_us = cp.asarray(np.ascontiguousarray(us, dtype=np.int32))
            d_xv = cp.asarray(np.ascontiguousarray(xv, dtype=np.float32))
            d_wv = cp.asarray(np.ascontiguousarray(wv, dtype=np.float32))
            d_sc = cp.asarray(np.ascontiguousarray(sc, dtype=np.float32))
            d_gi = cp.empty(Q, dtype=cp.int32)
            d_L = cp.empty((Q, self.D), dtype=cp.uint8)

            threads = 256
            blocks = (Q + threads - 1) // threads
            self.kernel(
                (blocks,), (threads,),
                (d_us, d_xv, d_wv, d_sc, self.d_cnt, self.d_off,
                 self.d_coord, self.d_nbs, self.d_L, d_gi, d_L,
                 np.int32(Q), np.int32(self.D)))

            gi = cp.asnumpy(d_gi)
            L = cp.asnumpy(d_L).astype(np.int8)
        return gi, L
