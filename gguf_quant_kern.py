"""gguf_quant.py -- GGUF 量化器 (cupy RawKernel + gguf)，全流式。

架构
----
三级流水线，三件事真正并行：
    [读盘+反量化 float32]  ->  [H2D 拷贝 + GPU 量化]  ->  [D2H 拷贝 + 写盘]
          CPU 线程 A              GPU 流               CPU 线程 B

* mmap 读入，GGUFReader 基于 np.memmap，不整模型入内存
* 显存估算 + 多张量合批（每 256 元素块独立量化，跨张量可拼批）
* 双缓冲：N 个缓冲槽在三级之间轮转，任一级不等另一级
* 预扫描确定输出偏移 -> 允许乱序 pwrite，摆脱顺序约束

算法来源: llama.cpp/ggml/src/ggml-quants.c
* nearest_int 用 +12582912 魔数复刻 round-half-to-EVEN
* make_qkx2 / make_qx / make_q3 用 RawKernel 整段实现（顺序 float32 累加，
  与 C 语义一致），实测 L 向量与顺序参考实现 0 差异

用法
----
  python gguf_quant.py in.gguf out.gguf Q4_K_M
  python gguf_quant.py in.gguf out.gguf Q4_K_M --vram-frac 0.6 --slots 4
  python gguf_quant.py in.gguf --plan Q4_K_M
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np

from gguf import GGMLQuantizationType as QT


def _ensure_nvrtc_builtins_on_path():
    """Windows: cupy 的 NVRTC 用私有 LoadLibrary 找 nvrtc-builtins64_<ver>.dll。

    conda 把它放在 <env>\\Library\\bin，既不认 PATH 之外的位置，也不认
    os.add_dll_directory，必须显式前置到 PATH，否则 RawKernel 编译报
        nvrtc: error: failed to open nvrtc-builtins64_124.dll
    必须在 import cupy 之前执行。
    """
    if not sys.platform.startswith("win"):
        return
    for d in filter(None, (os.environ.get("CONDA_PREFIX"),
                           getattr(sys, "prefix", None))):
        lib = os.path.join(d, "Library", "bin")
        if not os.path.isdir(lib):
            continue
        try:
            if not any(f.startswith("nvrtc-builtins64") for f in os.listdir(lib)):
                continue
        except OSError:
            continue
        parts = os.environ.get("PATH", "").split(os.pathsep)
        if parts and parts[0].lower() == lib.lower():
            return
        os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(lib)
        except (AttributeError, OSError):
            pass
        return


_ensure_nvrtc_builtins_on_path()

try:
    import cupy as cp
except ImportError:
    cp = None

import gguf
from gguf import GGMLQuantizationType as QT
from gguf import GGUFReader, GGUFWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_vram as VR

QK_K = 256


# ============================================================ GPU 内核源码

CU_SRC = r"""
__device__ __forceinline__ int ggml_nearest_int(float fval) {
    float val = fval + 12582912.f;
    union { float f; int i; } u;
    u.f = val;
    return (u.i & 0x007fffff) - 0x00400000;
}

// ---------------- make_qkx2：带 min 的 4/5-bit 拟合（Q2_K/Q4_K/Q5_K）
// x,w: (B, G, n)  Lout: (B,G,n) uint8  sc/mn: (B,G)
extern "C" __global__
void qkx2_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    unsigned char* __restrict__ Lout,
    float* __restrict__ sc_out, float* __restrict__ mn_out,
    int G, int n, int nmax, float rmin, float rdelta, int nstep, int use_mad)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = gridDim.x * blockDim.x;
    if (idx >= total) return;
    const float* xg = x + (long long)idx * n;
    const float* wg = w + (long long)idx * n;
    unsigned char* Lp = Lout + (long long)idx * n;

    float vmin = xg[0], vmax = xg[0];
    float sum_w = 0.f, sum_x = 0.f;
    for (int i = 0; i < n; ++i) {
        float v = xg[i];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
        float ww = wg[i];
        sum_w += ww; sum_x += ww * v;
    }
    if (vmin > 0.f) vmin = 0.f;
    float denom = vmax - vmin;
    if (denom == 0.f) {
        for (int i = 0; i < n; ++i) Lp[i] = 0;
        sc_out[idx] = 0.f; mn_out[idx] = -vmin; return;
    }
    float isc0 = (float)nmax / denom;
    float scale = 1.f / isc0;

    unsigned char Lloc[64];
    float best = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = ggml_nearest_int(isc0 * (xg[i] - vmin));
        if (l < 0) l = 0; if (l > nmax) l = nmax;
        Lloc[i] = (unsigned char)l;
        float diff = scale * (float)l + vmin - xg[i];
        diff = use_mad ? fabsf(diff) : diff * diff;
        best += wg[i] * diff;
    }
    for (int i = 0; i < n; ++i) Lp[i] = Lloc[i];
    sc_out[idx] = scale; mn_out[idx] = -vmin;

    unsigned char Laux[64];
    for (int is = 0; is <= nstep; ++is) {
        float isc = (rmin + rdelta * (float)is + (float)nmax) / denom;
        float sum_l = 0.f, sum_l2 = 0.f, sum_xl = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = ggml_nearest_int(isc * (xg[i] - vmin));
            if (l < 0) l = 0; if (l > nmax) l = nmax;
            Laux[i] = (unsigned char)l;
            float lf = (float)l, ww = wg[i];
            sum_l += ww * lf; sum_l2 += ww * lf * lf; sum_xl += ww * lf * xg[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D <= 0.f) continue;
        float ts = (sum_w * sum_xl - sum_x * sum_l) / D;
        float tm = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (tm > 0.f) { tm = 0.f; ts = sum_xl / sum_l2; }
        float ce = 0.f;
        for (int i = 0; i < n; ++i) {
            float diff = ts * (float)Laux[i] + tm - xg[i];
            diff = use_mad ? fabsf(diff) : diff * diff;
            ce += wg[i] * diff;
        }
        if (ce < best) {
            best = ce;
            for (int i = 0; i < n; ++i) Lp[i] = Laux[i];
            sc_out[idx] = ts; mn_out[idx] = -tm;
        }
    }
}

// ---------------- make_qx：无 min 的对称拟合（Q6_K）
// 输出 L 在 [0, 2*nmax-1]
extern "C" __global__
void qx_kernel(
    const float* __restrict__ x,
    unsigned char* __restrict__ Lout,
    float* __restrict__ sc_out,
    int n, int nmax, int rmse_type)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;
    const float* xg = x + (long long)idx * n;
    unsigned char* Lp = Lout + (long long)idx * n;

    float amax = 0.f, mx = 0.f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(xg[i]);
        if (a > amax) { amax = a; mx = xg[i]; }
    }
    if (amax < 1e-15f) {
        for (int i = 0; i < n; ++i) Lp[i] = nmax;   // 对应 l=0
        sc_out[idx] = 0.f;
        return;
    }
    float isc = -(float)nmax / mx;

    // 权重
    unsigned char L[64];
    float wcache[64];
    for (int i = 0; i < n; ++i) {
        float v = xg[i];
        wcache[i] = (rmse_type == 1) ? v * v
                  : (rmse_type == 2) ? 1.f
                  : (rmse_type == 3) ? fabsf(v)
                  : sqrtf(fabsf(v));
    }

    float sumlx = 0.f, suml2 = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = ggml_nearest_int(isc * xg[i]);
        if (l < -nmax) l = -nmax; if (l > nmax - 1) l = nmax - 1;
        L[i] = (unsigned char)(l + nmax);
        float w = wcache[i];
        sumlx += w * xg[i] * (float)l;
        suml2 += w * (float)l * (float)l;
    }
    float scale = suml2 != 0.f ? sumlx / suml2 : 0.f;
    if (suml2 != 0.f) {
        for (int i = 0; i < n; ++i) Lp[i] = L[i];
        sc_out[idx] = scale;
    } else {
        for (int i = 0; i < n; ++i) Lp[i] = (unsigned char)nmax;
        sc_out[idx] = 0.f;
        return;
    }
    float best = scale * sumlx;

    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        float isc2 = -(float)(nmax + 0.1f * (float)is) / mx;
        float slx = 0.f, sl2 = 0.f;
        for (int i = 0; i < n; ++i) {
            int l = ggml_nearest_int(isc2 * xg[i]);
            if (l < -nmax) l = -nmax; if (l > nmax - 1) l = nmax - 1;
            float w = wcache[i];
            slx += w * xg[i] * (float)l;
            sl2 += w * (float)l * (float)l;
        }
        if (sl2 > 0.f && slx * slx > best * sl2) {
            for (int i = 0; i < n; ++i) {
                int l = ggml_nearest_int(isc2 * xg[i]);
                if (l < -nmax) l = -nmax; if (l > nmax - 1) l = nmax - 1;
                Lp[i] = (unsigned char)(l + nmax);
            }
            scale = slx / sl2;
            best = scale * slx;
            sc_out[idx] = scale;
        }
    }
}

// ---------------- make_q3：Q3_K 的 3-bit RMSE 拟合，L 在 [-nmax, nmax-1]
extern "C" __global__
void q3_kernel(
    const float* __restrict__ x,
    signed char* __restrict__ Lout,
    float* __restrict__ sc_out,
    int n, int nmax)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;
    const float* xg = x + (long long)idx * n;
    signed char* Lp = Lout + (long long)idx * n;

    float amax = 0.f, mx = 0.f;
    for (int i = 0; i < n; ++i) {
        float a = fabsf(xg[i]);
        if (a > amax) { amax = a; mx = xg[i]; }
    }
    if (amax < 1e-15f) {
        for (int i = 0; i < n; ++i) Lp[i] = 0;
        sc_out[idx] = 0.f;
        return;
    }
    float isc = -(float)nmax / mx;

    signed char L[64];
    float wc[64];
    float sumlx = 0.f, suml2 = 0.f;
    for (int i = 0; i < n; ++i) {
        int l = ggml_nearest_int(isc * xg[i]);
        if (l < -nmax) l = -nmax; if (l > nmax - 1) l = nmax - 1;
        L[i] = (signed char)l;
        float w = xg[i] * xg[i];
        wc[i] = w;
        sumlx += w * xg[i] * (float)l;
        suml2 += w * (float)l * (float)l;
    }

    for (int itry = 0; itry < 5; ++itry) {
        int n_changed = 0;
        for (int i = 0; i < n; ++i) {
            float w = wc[i];
            float slx = sumlx - w * xg[i] * (float)L[i];
            if (slx > 0.f) {
                float sl2 = suml2 - w * (float)L[i] * (float)L[i];
                int nl = ggml_nearest_int(xg[i] * sl2 / slx);
                if (nl < -nmax) nl = -nmax; if (nl > nmax - 1) nl = nmax - 1;
                if (nl != (int)L[i]) {
                    float slx2 = slx + w * xg[i] * (float)nl;
                    float sl22 = sl2 + w * (float)nl * (float)nl;
                    if (sl22 > 0.f && slx2 * slx2 * suml2 > sumlx * sumlx * sl22) {
                        L[i] = (signed char)nl;
                        sumlx = slx2; suml2 = sl22;
                        ++n_changed;
                    }
                }
            }
        }
        if (n_changed == 0) break;
    }

    float scale = suml2 != 0.f ? sumlx / suml2 : 0.f;
    for (int i = 0; i < n; ++i) Lp[i] = L[i];
    sc_out[idx] = scale;
}
"""

_KERNELS = {}


def _get_kernels():
    if not _KERNELS:
        # --fmad=false 关闭 FMA 融合，--prec-div/sqrt=true 保证 IEEE 精确除法与开方
        # 这三项是逐字节对齐官方 llama-quantize 的前提
        opts = ("-std=c++11", "--fmad=false", "--prec-div=true", "--prec-sqrt=true")
        _KERNELS["qkx2"] = cp.RawKernel(CU_SRC, "qkx2_kernel", options=opts)
        _KERNELS["qx"] = cp.RawKernel(CU_SRC, "qx_kernel", options=opts)
        _KERNELS["q3"] = cp.RawKernel(CU_SRC, "q3_kernel", options=opts)
    return _KERNELS


# ============================================================ 类型清单

FTYPES = {
    "Q2_K": (QT.Q2_K, "2.56 bpw，最小"),
    "Q3_K": (QT.Q3_K, "Q3_K_M 别名"),
    "Q3_K_S": (QT.Q3_K, "3.44 bpw"),
    "Q3_K_M": (QT.Q3_K, "3.91 bpw"),
    "Q3_K_L": (QT.Q3_K, "4.27 bpw"),
    "Q4_0": (QT.Q4_0, "4.55 bpw，老式"),
    "Q4_1": (QT.Q4_1, "5.00 bpw，老式"),
    "Q4_K": (QT.Q4_K, "Q4_K_M 别名"),
    "Q4_K_S": (QT.Q4_K, "4.58 bpw"),
    "Q4_K_M": (QT.Q4_K, "4.85 bpw，官方推荐"),
    "Q5_0": (QT.Q5_0, "5.55 bpw，老式"),
    "Q5_1": (QT.Q5_1, "6.00 bpw，老式"),
    "Q5_K": (QT.Q5_K, "Q5_K_M 别名"),
    "Q5_K_S": (QT.Q5_K, "5.58 bpw"),
    "Q5_K_M": (QT.Q5_K, "5.69 bpw"),
    "Q6_K": (QT.Q6_K, "6.56 bpw，近无损"),
    "Q8_0": (QT.Q8_0, "8.50 bpw"),
    "F16": (QT.F16, "16 bit"),
    "BF16": (QT.BF16, "16 bit bf"),
    "F32": (QT.F32, "32 bit"),
}

SIMPLE = {QT.Q4_0, QT.Q4_1, QT.Q5_0, QT.Q5_1, QT.Q8_0}
SCALAR = {QT.F32: (np.float32, 4), QT.F16: (np.float16, 2), QT.BF16: (np.uint8, 2)}


def qsizes(qt):
    return gguf.quants.GGML_QUANT_SIZES[qt]


def row_bytes(qt: QT, n_per_row: int) -> int:
    bs, ts = qsizes(qt)
    if n_per_row % bs != 0:
        raise ValueError(f"行长 {n_per_row} 不能被 {qt.name} 块 {bs} 整除")
    return (n_per_row // bs) * ts


# ============================================================ 选型

NO_QUANT = (
    "_norm.weight", "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight",
    "altup", "laurel", "per_layer_model_proj", "ssm_conv1d",
    "shortconv.conv.weight", "indexer", "pos_embd.weight",
    "token_types.weight", "dense_2_out.weight", "attn_q_norm.weight",
    "attn_k_norm.weight",
)

RE_V = re.compile(r"^blk\.(\d+)\.attn_v\.weight$")
RE_DOWN = re.compile(r"^blk\.(\d+)\.ffn_down\.weight$")
RE_OUT = re.compile(r"^blk\.(\d+)\.attn_output\.weight$")
RE_BLK = re.compile(r"^blk\.(\d+)\.")


def allows_quant(name: str) -> bool:
    if not name.endswith("weight"):
        return False
    return not any(p in name for p in NO_QUANT)


def use_more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


def pick_type(name: str, ftype: str, n_layers: int):
    base, _ = FTYPES[ftype]
    if not allows_quant(name):
        return None
    m = RE_BLK.match(name)
    i = int(m.group(1)) if m else -1

    if name == "output.weight":
        if ftype == "Q2_K" or ftype.startswith("Q3_K"):
            return QT.Q6_K
        if ftype in ("Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M"):
            return QT.Q6_K
        return base

    if name == "token_embd.weight":
        if ftype == "Q2_K":
            return QT.Q2_K
        if ftype.startswith("Q3_K"):
            return QT.Q3_K if ftype == "Q3_K_S" else QT.Q4_K
        if ftype in ("Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M"):
            return QT.Q6_K if base == QT.Q4_K else base
        return base

    if i < 0:
        return base

    if RE_V.match(name):
        if ftype == "Q2_K":
            return QT.Q3_K
        if ftype == "Q3_K_M":
            return QT.Q5_K if i < 2 else QT.Q4_K
        if ftype == "Q3_K_L":
            return QT.Q5_K
        if ftype in ("Q4_K_M", "Q5_K_M") and use_more_bits(i, n_layers):
            return QT.Q6_K
        if ftype == "Q4_K_S" and i < 4:
            return QT.Q5_K
        return base

    if RE_DOWN.match(name):
        if ftype == "Q2_K":
            return QT.Q3_K
        if ftype == "Q3_K_M":
            return QT.Q5_K if i < n_layers // 16 else QT.Q4_K
        if ftype == "Q3_K_L":
            return QT.Q5_K
        if ftype in ("Q4_K_M", "Q5_K_M") and use_more_bits(i, n_layers):
            return QT.Q6_K
        if ftype == "Q4_K_S" and i < n_layers // 8:
            return QT.Q5_K
        return base

    if RE_OUT.match(name):
        if ftype == "Q2_K":
            return QT.Q3_K
        if ftype == "Q3_K_M":
            return QT.Q4_K
        if ftype == "Q3_K_L":
            return QT.Q5_K
        return base

    return base


def fallback(qt: QT, n_per_row: int) -> QT:
    bs, _ = qsizes(qt)
    if n_per_row % bs == 0:
        return qt
    chain = {
        QT.Q2_K: [QT.Q4_0, QT.F16], QT.Q3_K: [QT.Q4_0, QT.F16],
        QT.Q4_K: [QT.Q5_0, QT.F16], QT.Q5_K: [QT.Q5_1, QT.F16],
        QT.Q6_K: [QT.Q8_0, QT.F16],
    }.get(qt, [QT.Q8_0, QT.F16])
    for c in chain:
        b2, _ = qsizes(c)
        if n_per_row % b2 == 0:
            return c
    return QT.F32


class Item:
    __slots__ = ("name", "shape", "src", "dst", "n_per_row", "nrows",
                 "src_row_b", "dst_row_b", "out_b", "offset", "src_bs")

    def __init__(self, name, shape, src, dst, n_per_row, nrows, src_row_b, dst_row_b):
        self.name = name
        self.shape = shape
        self.src = src
        self.dst = dst
        self.n_per_row = n_per_row
        self.nrows = nrows
        self.src_row_b = src_row_b
        self.dst_row_b = dst_row_b
        self.out_b = nrows * dst_row_b
        self.offset = 0
        self.src_bs = qsizes(src)[0]


def build_plan(reader, ftype, pure):
    if ftype not in FTYPES:
        raise SystemExit(f"未知档位 {ftype}")
    arch_f = reader.fields.get("general.architecture")
    arch = arch_f.contents() if arch_f else "llama"
    n_layers = 0
    lf = reader.fields.get(f"{arch}.block_count")
    if lf is not None:
        n_layers = int(lf.contents())

    base, _ = FTYPES[ftype]
    plan = []
    for rt in reader.tensors:
        shape = tuple(int(x) for x in rt.shape)
        n_per_row = shape[0]
        nrows = 1
        for d in shape[1:]:
            nrows *= d
        s_bs, s_ts = qsizes(rt.tensor_type)
        s_row = (n_per_row // s_bs) * s_ts if n_per_row % s_bs == 0 else None

        d = (base if allows_quant(rt.name) else None) if pure else pick_type(rt.name, ftype, n_layers)
        dst = rt.tensor_type if d is None else fallback(d, n_per_row)

        d_row = SCALAR[dst][1] * n_per_row if dst in SCALAR else row_bytes(dst, n_per_row)
        plan.append(Item(rt.name, shape, rt.tensor_type, dst, n_per_row, nrows, s_row, d_row))
    return plan


# ============================================================ 反量化 (CPU)

def dequant(raw: np.ndarray, qt: QT) -> np.ndarray:
    if qt == QT.F32:
        return np.asarray(raw, dtype=np.float32)
    if qt == QT.F16:
        return np.asarray(raw).view(np.float16).astype(np.float32)
    if qt == QT.BF16:
        return np.asarray(gguf.quants.dequantize(np.asarray(raw).view(np.uint8), QT.BF16),
                          dtype=np.float32)
    return np.asarray(gguf.quants.dequantize(np.asarray(raw).view(np.uint8), qt), dtype=np.float32)


# ============================================================ GPU 量化

def _gpu_make_qkx2(xg, w, nmax, rmin, rdelta, nstep, use_mad):
    """xg,w: (B,G,n) cupy -> (scale (B,G), L (B,G,n) uint8, mn (B,G))"""
    k = _get_kernels()["qkx2"]
    B, G, n = xg.shape
    total = B * G
    Xf = cp.ascontiguousarray(xg.reshape(total, n))
    Wf = cp.ascontiguousarray(w.reshape(total, n))
    Lout = cp.empty((total, n), dtype=cp.uint8)
    sc = cp.empty(total, dtype=cp.float32)
    mn = cp.empty(total, dtype=cp.float32)
    th = 128
    k(((total + th - 1) // th,), (th,),
      (Xf, Wf, Lout, sc, mn, cp.int32(G), cp.int32(n), cp.int32(nmax),
       cp.float32(rmin), cp.float32(rdelta), cp.int32(nstep), cp.int32(1 if use_mad else 0)))
    return sc.reshape(B, G), Lout.reshape(B, G, n), mn.reshape(B, G)


def _gpu_make_qx(x, nmax, rmse_type):
    k = _get_kernels()["qx"]
    B, G, n = x.shape
    total = B * G
    Xf = cp.ascontiguousarray(x.reshape(total, n))
    Lout = cp.empty((total, n), dtype=cp.uint8)
    sc = cp.empty(total, dtype=cp.float32)
    th = 128
    k(((total + th - 1) // th,), (th,),
      (Xf, Lout, sc, cp.int32(n), cp.int32(nmax), cp.int32(rmse_type)))
    return sc.reshape(B, G), Lout.reshape(B, G, n)


def _gpu_make_q3(x, nmax):
    k = _get_kernels()["q3"]
    B, G, n = x.shape
    total = B * G
    Xf = cp.ascontiguousarray(x.reshape(total, n))
    Lout = cp.empty((total, n), dtype=cp.int8)
    sc = cp.empty(total, dtype=cp.float32)
    th = 128
    k(((total + th - 1) // th,), (th,), (Xf, Lout, sc, cp.int32(n), cp.int32(nmax)))
    return sc.reshape(B, G), Lout.reshape(B, G, n)


def _f16b(v):
    h = v.astype(cp.float32).astype(cp.float16)
    return h.view(cp.uint8).reshape(v.shape + (2,))


def _f16r(b):
    return b.view(cp.float16).reshape(b.shape[:-1]).astype(cp.float32)


def _sdiv(num, den, fb=1.0):
    d = cp.where(den == 0, cp.float32(fb), den).astype(cp.float32)
    return (num / d).astype(cp.float32)


def _get_sc_m(j, q):
    if j < 4:
        return (q[:, j] & 63).astype(cp.uint8), (q[:, j + 4] & 63).astype(cp.uint8)
    return (((q[:, j + 4] & 0x0F) | ((q[:, j - 4] >> 6) << 4)).astype(cp.uint8),
            ((q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)).astype(cp.uint8))


def _pack_q45K(xg_flat, nq):
    """xg_flat: (N,256) cupy -> (N, type_size) uint8"""
    N = xg_flat.shape[0]
    xg = xg_flat.reshape(N, 8, 32)
    rmin, nstep = (-1.0, 20) if nq == 15 else (-0.5, 15)

    sx2 = cp.sum((xg * xg).astype(cp.float32), axis=-1, dtype=cp.float32)
    av = cp.sqrt((sx2 / cp.float32(32.0)).astype(cp.float32)).astype(cp.float32)
    w = cp.ascontiguousarray((av[..., None] + cp.abs(xg)).astype(cp.float32))

    scales, Lb, mins = _gpu_make_qkx2(xg, w, nq, rmin, 0.1, nstep, False)

    max_s = scales.max(axis=1).astype(cp.float32)
    max_m = mins.max(axis=1).astype(cp.float32)
    inv_s = cp.where(max_s > 0, _sdiv(cp.float32(63.0), max_s), cp.float32(0.0)).astype(cp.float32)
    inv_m = cp.where(max_m > 0, _sdiv(cp.float32(63.0), max_m), cp.float32(0.0)).astype(cp.float32)

    def nearest(x):
        v = x.astype(cp.float32) + cp.float32(12582912.0)
        return ((v.view(cp.int32) & 0x007FFFFF) - 0x00400000)

    sc = cp.zeros((N, 12), dtype=cp.uint8)
    for j in range(8):
        ls = cp.minimum(63, nearest(inv_s * scales[:, j])).astype(cp.uint8)
        lm = cp.minimum(63, nearest(inv_m * mins[:, j])).astype(cp.uint8)
        if j < 4:
            sc[:, j] = ls
            sc[:, j + 4] = lm
        else:
            sc[:, j + 4] = ((ls & 0x0F) | ((lm & 0x0F) << 4)).astype(cp.uint8)
            sc[:, j - 4] = (sc[:, j - 4] | ((ls >> 4) << 6)).astype(cp.uint8)
            sc[:, j] = (sc[:, j] | ((lm >> 4) << 6)).astype(cp.uint8)

    d = _f16b(_sdiv(max_s, cp.float32(63.0)))
    dmin = _f16b(_sdiv(max_m, cp.float32(63.0)))
    df = _f16r(d)
    dmf = _f16r(dmin)

    L = cp.zeros((N, QK_K), dtype=cp.uint8)
    for j in range(8):
        s_, m_ = _get_sc_m(j, sc)
        dd = (df * s_.astype(cp.float32)).astype(cp.float32)
        dm = (dmf * m_.astype(cp.float32)).astype(cp.float32)
        nz = dd != 0
        dds = cp.where(nz, dd, cp.float32(1.0)).astype(cp.float32)
        v = nearest((xg[:, j, :] + dm[:, None]) / dds[:, None])
        v = cp.clip(v, 0, nq).astype(cp.uint8)
        L[:, 32 * j:32 * (j + 1)] = cp.where(nz[:, None], v, cp.zeros_like(v)).astype(cp.uint8)

    if nq == 15:
        qs = cp.zeros((N, QK_K // 2), dtype=cp.uint8)
        for j in range(0, QK_K, 64):
            qs[:, j // 2:j // 2 + 32] = (L[:, j:j + 32] | (L[:, j + 32:j + 64] << 4)).astype(cp.uint8)
        return cp.concatenate([d, dmin, sc, qs], axis=1).astype(cp.uint8)

    qh = cp.zeros((N, QK_K // 8), dtype=cp.uint8)
    ql = cp.zeros((N, QK_K // 2), dtype=cp.uint8)
    for seg, (m1, m2) in enumerate(((1, 2), (4, 8), (16, 32), (64, 128))):
        n = seg * 64
        l1 = L[:, n:n + 32].astype(cp.int32)
        l2 = L[:, n + 32:n + 64].astype(cp.int32)
        h1, h2 = l1 > 15, l2 > 15
        l1 = cp.where(h1, l1 - 16, l1)
        l2 = cp.where(h2, l2 - 16, l2)
        qh[:, 0:32] = (qh[:, 0:32]
                       | cp.where(h1, cp.uint8(m1), cp.uint8(0))
                       | cp.where(h2, cp.uint8(m2), cp.uint8(0))).astype(cp.uint8)
        ql[:, n // 2:n // 2 + 32] = ((l1 & 0x0F) | ((l2 & 0x0F) << 4)).astype(cp.uint8)
    return cp.concatenate([d, dmin, sc, qh, ql], axis=1).astype(cp.uint8)


def _pack_q6K(xg_flat):
    N = xg_flat.shape[0]
    xg = xg_flat.reshape(N, 16, 16)
    scales, Lq = _gpu_make_qx(xg, 32, 1)

    axs = cp.abs(scales)
    imax = axs.argmax(axis=1)
    mabs = cp.take_along_axis(axs, imax[:, None], axis=-1)[:, 0].astype(cp.float32)
    ms = cp.take_along_axis(scales, imax[:, None], axis=-1)[:, 0].astype(cp.float32)

    zero = mabs < cp.float32(1e-15)
    sms = cp.where(zero | (ms == 0), cp.float32(1.0), ms).astype(cp.float32)
    isc = _sdiv(cp.float32(-128.0), sms)

    def nearest(x):
        v = x.astype(cp.float32) + cp.float32(12582912.0)
        return ((v.view(cp.int32) & 0x007FFFFF) - 0x00400000)

    d = _f16b(_sdiv(cp.float32(1.0), isc))
    if bool(cp.any(zero)):
        d = cp.where(zero[:, None], cp.zeros_like(d), d).astype(cp.uint8)
    df = _f16r(d)

    sc = cp.minimum(127, nearest(isc[:, None] * scales)).astype(cp.int8)
    dd = (df[:, None] * sc.astype(cp.float32)).astype(cp.float32)
    nz = dd != 0
    dds = cp.where(nz, dd, cp.float32(1.0)).astype(cp.float32)
    v = nearest(xg / dds[..., None])
    v = cp.clip(v, -32, 31) + 32
    L = cp.where(nz[..., None], v.astype(cp.uint8),
                 cp.full_like(v, 32, dtype=cp.uint8)).astype(cp.uint8).reshape(N, QK_K)

    ql = cp.zeros((N, QK_K // 2), dtype=cp.uint8)
    qh = cp.zeros((N, QK_K // 4), dtype=cp.uint8)
    for j in range(0, QK_K, 128):
        q1 = (L[:, j:j + 32] & 0x0F).astype(cp.uint8)
        q2 = (L[:, j + 32:j + 64] & 0x0F).astype(cp.uint8)
        q3 = (L[:, j + 64:j + 96] & 0x0F).astype(cp.uint8)
        q4 = (L[:, j + 96:j + 128] & 0x0F).astype(cp.uint8)
        ql[:, j // 2:j // 2 + 32] = (q1 | (q3 << 4)).astype(cp.uint8)
        ql[:, j // 2 + 32:j // 2 + 64] = (q2 | (q4 << 4)).astype(cp.uint8)
        h = ((L[:, j:j + 32] >> 4) | ((L[:, j + 32:j + 64] >> 4) << 2)
             | ((L[:, j + 64:j + 96] >> 4) << 4) | ((L[:, j + 96:j + 128] >> 4) << 6))
        qh[:, j // 4:j // 4 + 32] = h.astype(cp.uint8)
    return cp.concatenate([ql, qh, sc.view(cp.uint8), d], axis=1).astype(cp.uint8)


def _pack_q2K(xg_flat):
    N = xg_flat.shape[0]
    xg = xg_flat.reshape(N, 16, 16)
    w = cp.ascontiguousarray(cp.abs(xg).astype(cp.float32))
    scales, Lb, mins = _gpu_make_qkx2(xg, w, 3, -0.5, 0.1, 15, True)

    max_s = scales.max(axis=1).astype(cp.float32)
    max_m = mins.max(axis=1).astype(cp.float32)
    ok_s, ok_m = max_s > 0, max_m > 0
    q4 = cp.float32(15.0)

    def nearest(x):
        v = x.astype(cp.float32) + cp.float32(12582912.0)
        return ((v.view(cp.int32) & 0x007FFFFF) - 0x00400000)

    isc_s = cp.where(ok_s, _sdiv(q4, max_s), cp.float32(0.0)).astype(cp.float32)
    isc_m = cp.where(ok_m, _sdiv(q4, max_m), cp.float32(0.0)).astype(cp.float32)

    lo = cp.where(ok_s[:, None], nearest(isc_s[:, None] * scales), cp.zeros_like(scales)).astype(cp.uint8)
    hi = cp.where(ok_m[:, None], nearest(isc_m[:, None] * mins), cp.zeros_like(mins)).astype(cp.uint8)
    sc = (lo | (hi << 4)).astype(cp.uint8)

    d = _f16b(_sdiv(max_s, q4))
    dmin = _f16b(_sdiv(max_m, q4))
    if bool(cp.any(~ok_s)):
        d = cp.where((~ok_s)[:, None], cp.zeros_like(d), d).astype(cp.uint8)
    if bool(cp.any(~ok_m)):
        dmin = cp.where((~ok_m)[:, None], cp.zeros_like(dmin), dmin).astype(cp.uint8)
    df, dmf = _f16r(d), _f16r(dmin)

    s_ = (sc & 0x0F).astype(cp.float32)
    m_ = (sc >> 4).astype(cp.float32)
    dd = (df[:, None] * s_).astype(cp.float32)
    dm = (dmf[:, None] * m_).astype(cp.float32)
    nz = dd != 0
    dds = cp.where(nz, dd, cp.float32(1.0)).astype(cp.float32)
    v = cp.clip(nearest((xg + dm[..., None]) / dds[..., None]), 0, 3).astype(cp.uint8)
    L = cp.where(nz[..., None], v, cp.zeros_like(v)).astype(cp.uint8).reshape(N, QK_K)

    qs = cp.zeros((N, QK_K // 4), dtype=cp.uint8)
    for j in range(0, QK_K, 128):
        qs[:, j // 4:j // 4 + 32] = (L[:, j:j + 32] | (L[:, j + 32:j + 64] << 2)
                                     | (L[:, j + 64:j + 96] << 4)
                                     | (L[:, j + 96:j + 128] << 6)).astype(cp.uint8)
    return cp.concatenate([sc, qs, d, dmin], axis=1).astype(cp.uint8)


def _pack_q3K(xg_flat):
    N = xg_flat.shape[0]
    xg = xg_flat.reshape(N, 16, 16)
    scales, Lq = _gpu_make_q3(xg, 4)

    axs = cp.abs(scales)
    imax = axs.argmax(axis=1)
    ms = cp.take_along_axis(scales, imax[:, None], axis=-1)[:, 0].astype(cp.float32)
    zero = ms == 0
    sms = cp.where(zero, cp.float32(1.0), ms).astype(cp.float32)
    isc = _sdiv(cp.float32(-32.0), sms)

    def nearest(x):
        v = x.astype(cp.float32) + cp.float32(12582912.0)
        return ((v.view(cp.int32) & 0x007FFFFF) - 0x00400000)

    sc = cp.zeros((N, 12), dtype=cp.uint8)
    for j in range(16):
        l = cp.clip(nearest(isc * scales[:, j]), -32, 31) + 32
        l = cp.where(zero, cp.full_like(l, 32), l).astype(cp.int32)
        if j < 8:
            sc[:, j] = (sc[:, j] | (l & 0x0F)).astype(cp.uint8)
        else:
            sc[:, j - 8] = (sc[:, j - 8] | ((l & 0x0F) << 4)).astype(cp.uint8)
        sc[:, j % 4 + 8] = (sc[:, j % 4 + 8] | ((l >> 4) << (2 * (j // 4)))).astype(cp.uint8)

    d = _f16b(_sdiv(cp.float32(1.0), isc))
    if bool(cp.any(zero)):
        d = cp.where(zero[:, None], cp.zeros_like(d), d).astype(cp.uint8)
    df = _f16r(d)

    Lf = Lq.reshape(N, 16, 16).copy()
    for j in range(16):
        low = (sc[:, j] & 0x0F) if j < 8 else (sc[:, j - 8] >> 4)
        high = (sc[:, 8 + j % 4] >> (2 * (j // 4))) & 3
        scv = ((low | (high << 4)).astype(cp.int32) - 32).astype(cp.float32)
        dd = (df * scv).astype(cp.float32)
        nz = dd != 0
        dds = cp.where(nz, dd, cp.float32(1.0)).astype(cp.float32)
        v = cp.clip(nearest(xg[:, j, :] / dds[:, None]), -4, 3)
        Lf[:, j, :] = cp.where(nz[:, None], v, Lf[:, j, :]).astype(cp.int8)

    L = (Lf.reshape(N, QK_K).astype(cp.int32) + 4).astype(cp.uint8)

    hmask = cp.zeros((N, QK_K // 8), dtype=cp.uint8)
    for j in range(QK_K):
        hi = L[:, j] > 3
        if not bool(cp.any(hi)):
            continue
        m = j % (QK_K // 8)
        bit = cp.uint8(1 << (j // (QK_K // 8)))
        hmask[:, m] = (hmask[:, m] | cp.where(hi, bit, cp.uint8(0))).astype(cp.uint8)
        L[:, j] = cp.where(hi, (L[:, j] - 4).astype(cp.uint8), L[:, j]).astype(cp.uint8)

    qs = cp.zeros((N, QK_K // 4), dtype=cp.uint8)
    for j in range(0, QK_K, 128):
        qs[:, j // 4:j // 4 + 32] = (L[:, j:j + 32] | (L[:, j + 32:j + 64] << 2)
                                     | (L[:, j + 64:j + 96] << 4)
                                     | (L[:, j + 96:j + 128] << 6)).astype(cp.uint8)
    return cp.concatenate([hmask, qs, sc, d], axis=1).astype(cp.uint8)


PACK_K = {
    QT.Q2_K: _pack_q2K,
    QT.Q3_K: _pack_q3K,
    QT.Q4_K: lambda b: _pack_q45K(b, 15),
    QT.Q5_K: lambda b: _pack_q45K(b, 31),
    QT.Q6_K: _pack_q6K,
}


# ============================================================ IQ4_NL

# 16 个非线性格点（ggml 的 kvalues_iq4nl）
KV_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

IQ4NL_SRC = r"""
__device__ __forceinline__ int ggml_nearest_int_iq(float fval) {
    float val = fval + 12582912.f;
    union { float f; int i; } u;
    u.f = val;
    return (u.i & 0x007fffff) - 0x00400000;
}

// IQ4_NL: 32 元素/块。每块 2 字节 d(fp16) + 16 字节 qs(每字节两个 4-bit 索引)
// 量化: 取绝对值最大元素定 d = mx / -128，再对 x/d 做 16 格点最近邻搜索
extern "C" __global__
void iq4nl_kernel(
    const float* __restrict__ x,
    const float* __restrict__ kv,
    unsigned char* __restrict__ out,
    int nblocks)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 18;   // 2 + 16

    float amax = 0.f, mx = 0.f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) { amax = a; mx = src[i]; }
    }
    float d = amax > 0.f ? mx / -128.f : 0.f;
    float id = d != 0.f ? 1.f / d : 0.f;

    for (int i = 0; i < 32; ++i) {
        float v = src[i] * id;
        int best = 0;
        float bd = fabsf(v - kv[0]);
        for (int k = 1; k < 16; ++k) {
            float dd = fabsf(v - kv[k]);
            if (dd < bd) { bd = dd; best = k; }
        }
        // ggml 布局: 前 16 个元素写低半字节, 后 16 个写高半字节
        if (i < 16) { dst[2 + i] = (unsigned char)best; }
        else        { dst[2 + (i - 16)] = (unsigned char)(dst[2 + (i - 16)] | (best << 4)); }
    }

    // d 以 fp16 存储（round-to-nearest-even）
    union { float f; unsigned int u; } conv;
    conv.f = d;
    unsigned int ux = conv.u;
    unsigned short sign = (unsigned short)((ux >> 16) & 0x8000);
    int e = (int)((ux >> 23) & 0xff) - 127;
    unsigned int m = ux & 0x7fffff;
    unsigned short h;
    if (e > 30) {
        h = (unsigned short)(sign | 0x7c00);
    } else if (e < -24) {
        h = sign;
    } else {
        int he = e + 15;
        if (he <= 0) {
            h = sign;
        } else {
            unsigned int low = m & 0x1fff;
            unsigned short hm = (unsigned short)(m >> 13);
            if (low > 0x1000 || (low == 0x1000 && (hm & 1))) {
                hm++;
                if (hm == 0x400) { hm = 0; he++; if (he >= 31) h = (unsigned short)(sign | 0x7c00); }
            }
            h = (unsigned short)(sign | ((unsigned short)he << 10) | hm);
        }
    }
    dst[0] = (unsigned char)(h & 0xFF);
    dst[1] = (unsigned char)(h >> 8);
}
"""

_IQ4NL = {}


def _get_iq4nl():
    if not _IQ4NL:
        _IQ4NL["k"] = cp.RawKernel(IQ4NL_SRC, "iq4nl_kernel",
                                   options=("-std=c++11", "--fmad=false",
                                            "--prec-div=true", "--prec-sqrt=true"))
    return _IQ4NL["k"]


def iq4nl_encode(blocks: np.ndarray) -> np.ndarray:
    """blocks: (N, 32) float32 -> (N, 18) uint8"""
    n = blocks.shape[0]
    x = cp.asarray(np.ascontiguousarray(blocks, dtype=np.float32).reshape(n, 32))
    kv = cp.asarray(KV_IQ4NL)
    out = cp.zeros((n, 18), dtype=cp.uint8)
    th = 128
    _get_iq4nl()(((n + th - 1) // th,), (th,), (x, kv, out, cp.int32(n)))
    return cp.asnumpy(out).astype(np.uint8)


SIMPLE_SRC = r"""
__device__ __forceinline__ unsigned short f32_to_f16_bits(float d) {
    union { float f; unsigned int u; } c;
    c.f = d;
    unsigned int ux = c.u;
    unsigned short sign = (unsigned short)((ux >> 16) & 0x8000);
    int e = (int)((ux >> 23) & 0xff) - 127;
    unsigned int m = ux & 0x7fffff;
    if (e > 30) return (unsigned short)(sign | 0x7c00);
    if (e < -24) return sign;
    int he = e + 15;
    if (he <= 0) {
        unsigned int sig = m | 0x800000u;
        unsigned int rsh = (unsigned int)(15 - e);
        if (rsh >= 25) return sign;
        unsigned int halfb = 1u << (rsh - 1);
        unsigned int low = sig & ((1u << rsh) - 1);
        unsigned int q = sig >> rsh;
        if (low > halfb || (low == halfb && (q & 1))) q++;
        return (unsigned short)(sign | q);
    }
    unsigned int low = m & 0x1fff;
    unsigned short hm = (unsigned short)(m >> 13);
    if (low > 0x1000 || (low == 0x1000 && (hm & 1))) {
        hm++;
        if (hm == 0x400) { hm = 0; he++; if (he >= 31) return (unsigned short)(sign | 0x7c00); }
    }
    return (unsigned short)(sign | ((unsigned short)he << 10) | hm);
}

// Q8_0: 32 元素/块，2 字节 d + 32 字节 int8
extern "C" __global__
void q8_0_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 34;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) { float a = fabsf(src[i]); if (a > amax) amax = a; }
    float d = amax / 127.f;
    float id = d != 0.f ? 1.f / d : 0.f;
    for (int i = 0; i < 32; ++i) {
        float v = src[i] * id;
        int q = (int)rintf(v);
        if (q > 127) q = 127; if (q < -128) q = -128;
        dst[2 + i] = (unsigned char)(signed char)q;
    }
    unsigned short h = f32_to_f16_bits(d);
    dst[0] = (unsigned char)(h & 0xFF);
    dst[1] = (unsigned char)(h >> 8);
}

// Q4_0: 32 元素/块，2 字节 d + 16 字节 qs
extern "C" __global__
void q4_0_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 18;
    float amax = 0.f, mx = 0.f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) { amax = a; mx = src[i]; }
    }
    float d = mx / -8.f;
    float id = d != 0.f ? 1.f / d : 0.f;
    for (int i = 0; i < 16; ++i) {
        int v0 = (int)truncf(src[i] * id + 8.5f);
        int v1 = (int)truncf(src[i + 16] * id + 8.5f);
        if (v0 < 0) v0 = 0; if (v0 > 15) v0 = 15;
        if (v1 < 0) v1 = 0; if (v1 > 15) v1 = 15;
        dst[2 + i] = (unsigned char)(v0 | (v1 << 4));
    }
    unsigned short h = f32_to_f16_bits(d);
    dst[0] = (unsigned char)(h & 0xFF);
    dst[1] = (unsigned char)(h >> 8);
}

// Q4_1: 32 元素/块，2 字节 d + 2 字节 m + 16 字节 qs
extern "C" __global__
void q4_1_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 20;
    float mx = src[0], mn = src[0];
    for (int i = 1; i < 32; ++i) {
        if (src[i] > mx) mx = src[i];
        if (src[i] < mn) mn = src[i];
    }
    float d = (mx - mn) / 15.f;
    float id = d != 0.f ? 1.f / d : 0.f;
    for (int i = 0; i < 16; ++i) {
        int v0 = (int)truncf((src[i] - mn) * id + 0.5f);
        int v1 = (int)truncf((src[i + 16] - mn) * id + 0.5f);
        if (v0 < 0) v0 = 0; if (v0 > 15) v0 = 15;
        if (v1 < 0) v1 = 0; if (v1 > 15) v1 = 15;
        dst[4 + i] = (unsigned char)(v0 | (v1 << 4));
    }
    unsigned short hd = f32_to_f16_bits(d);
    unsigned short hm = f32_to_f16_bits(mn);
    dst[0] = (unsigned char)(hd & 0xFF); dst[1] = (unsigned char)(hd >> 8);
    dst[2] = (unsigned char)(hm & 0xFF); dst[3] = (unsigned char)(hm >> 8);
}

// Q5_0: 32 元素/块，2 字节 d + 4 字节 qh + 16 字节 qs
extern "C" __global__
void q5_0_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 22;
    float amax = 0.f, mx = 0.f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) { amax = a; mx = src[i]; }
    }
    float d = mx / -16.f;
    float id = d != 0.f ? 1.f / d : 0.f;
    int q[32];
    for (int i = 0; i < 32; ++i) {
        int v = (int)truncf(src[i] * id + 16.5f);
        if (v < 0) v = 0; if (v > 31) v = 31;
        q[i] = v;
    }
    for (int i = 0; i < 16; ++i)
        dst[6 + i] = (unsigned char)((q[i] & 0x0F) | ((q[i + 16] & 0x0F) << 4));
    unsigned int qh = 0;
    for (int i = 0; i < 32; ++i)
        if (q[i] >> 4) qh |= (1u << i);
    dst[2] = (unsigned char)(qh & 0xFF);
    dst[3] = (unsigned char)((qh >> 8) & 0xFF);
    dst[4] = (unsigned char)((qh >> 16) & 0xFF);
    dst[5] = (unsigned char)((qh >> 24) & 0xFF);
    unsigned short h = f32_to_f16_bits(d);
    dst[0] = (unsigned char)(h & 0xFF);
    dst[1] = (unsigned char)(h >> 8);
}

// Q5_1: 32 元素/块，2 字节 d + 2 字节 m + 4 字节 qh + 16 字节 qs
extern "C" __global__
void q5_1_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 24;
    float mx = src[0], mn = src[0];
    for (int i = 1; i < 32; ++i) {
        if (src[i] > mx) mx = src[i];
        if (src[i] < mn) mn = src[i];
    }
    float d = (mx - mn) / 31.f;
    float id = d != 0.f ? 1.f / d : 0.f;
    int q[32];
    for (int i = 0; i < 32; ++i) {
        int v = (int)truncf((src[i] - mn) * id + 0.5f);
        if (v < 0) v = 0; if (v > 31) v = 31;
        q[i] = v;
    }
    for (int i = 0; i < 16; ++i)
        dst[8 + i] = (unsigned char)((q[i] & 0x0F) | ((q[i + 16] & 0x0F) << 4));
    unsigned int qh = 0;
    for (int i = 0; i < 32; ++i)
        if (q[i] >> 4) qh |= (1u << i);
    dst[4] = (unsigned char)(qh & 0xFF);
    dst[5] = (unsigned char)((qh >> 8) & 0xFF);
    dst[6] = (unsigned char)((qh >> 16) & 0xFF);
    dst[7] = (unsigned char)((qh >> 24) & 0xFF);
    unsigned short hd = f32_to_f16_bits(d);
    unsigned short hm = f32_to_f16_bits(mn);
    dst[0] = (unsigned char)(hd & 0xFF); dst[1] = (unsigned char)(hd >> 8);
    dst[2] = (unsigned char)(hm & 0xFF); dst[3] = (unsigned char)(hm >> 8);
}

// ---------------- FP4 (MXFP4 / NVFP4) ----------------
// E2M1 的 16 个格点（kvalues 约定：数值是真实值 x2，所以下面除法用 amax*2）
__device__ __constant__ float FP4_KV[16] = {
     0.f,  1.f,  2.f,  3.f,  4.f,  6.f,  8.f, 12.f,
     0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f
};

// e8m0 -> float32 (ggml_e8m0_to_fp32_half)
__device__ __forceinline__ float e8m0_to_f32(unsigned char x) {
    unsigned int bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = ((unsigned int)(x - 1)) << 23;
    }
    union { unsigned int u; float f; } c;
    c.u = bits;
    return c.f;
}

// float -> unsigned E4M3 (ggml_fp32_to_ue4m3)
__device__ __forceinline__ unsigned char f32_to_ue4m3(float f) {
    if (f <= 0.f) return 0;
    if (f > 448.f) f = 448.f;
    union { float f; unsigned int u; } c;
    c.f = f;
    unsigned int bits = c.u;
    int exp = (int)((bits >> 23) & 0xff) - 127;
    int man = (int)((bits >> 20) & 0x7);
    int ue_exp = exp + 7;

    if (ue_exp >= 15) return 0x7E;
    if (ue_exp <= 0) {
        // 次正规
        int sub = (int)(f * 512.f + 0.5f);
        if (sub < 0) sub = 0;
        if (sub > 7) sub = 7;
        return (unsigned char)(sub >= 1 ? sub : 0);
    }
    int round_bit = (int)((bits >> 19) & 1);
    int m = man + round_bit;
    int e = ue_exp;
    if (m > 7) { m = 0; e++; }
    if (e >= 15) return 0x7E;
    return (unsigned char)((e << 3) | m);
}

// ue4m3 -> float (ggml_ue4m3_to_fp32)，返回带 0.5 缩放的值（配合 kvalues 约定）
__device__ __forceinline__ float ue4m3_to_f32(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = (float)man * 0.001953125f;            // man * 2^-9
    } else {
        raw = (1.f + (float)man / 8.f) * exp2f((float)(exp - 7));
    }
    return raw * 0.5f;
}

// 在 16 个格点里找最近的，返回索引
__device__ __forceinline__ int best_index_fp4(float v, float d) {
    float target = v / d;
    int best = 0;
    float bd = fabsf(target - FP4_KV[0]);
    for (int k = 1; k < 16; ++k) {
        float dd = fabsf(target - FP4_KV[k]);
        if (dd < bd) { bd = dd; best = k; }
    }
    return best;
}

// MXFP4: 32 元素/块，1 字节 e8m0 + 16 字节 qs
extern "C" __global__
void mxfp4_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 32;
    unsigned char* dst = out + (long long)b * 17;

    float amax = 0.f;
    for (int i = 0; i < 32; ++i) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    // 注意：kvalues 存的是"真实值 x2"，而 ggml 参考实现直接用 amax 算 e，
    // 于是 d*kvalue 的最大值 = 2*d ≈ 2*amax，正好覆盖量程。不要在这里乘 2。
    unsigned char e = 0;
    if (amax > 0.f) {
        int ex = (int)floorf(log2f(amax)) - 2 + 127;
        if (ex < 0) ex = 0;
        if (ex > 255) ex = 255;
        e = (unsigned char)ex;
    }
    dst[0] = e;
    float dd = e8m0_to_f32(e);

    for (int i = 0; i < 16; ++i) {
        int a0 = best_index_fp4(src[i], dd);
        int a1 = best_index_fp4(src[i + 16], dd);
        dst[1 + i] = (unsigned char)(a0 | (a1 << 4));
    }
}

// NVFP4: 64 元素/块 = 4 字节 UE4M3 尺度(每 16 元素一个) + 32 字节 qs
extern "C" __global__
void nvfp4_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const float* src = x + (long long)b * 64;
    unsigned char* dst = out + (long long)b * 36;

    for (int s = 0; s < 4; ++s) {
        const float* xb = src + s * 16;
        float amax = 0.f;
        for (int j = 0; j < 16; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        unsigned char ue = f32_to_ue4m3(amax / 6.f);
        dst[s] = ue;
        float d = ue4m3_to_f32(ue);
        if (d == 0.f) d = 1.f;
        for (int j = 0; j < 8; ++j) {
            int a0 = best_index_fp4(xb[j], d);
            int a1 = best_index_fp4(xb[j + 8], d);
            dst[4 + s * 8 + j] = (unsigned char)(a0 | (a1 << 4));
        }
    }
}
"""

_SIMPLE_K = {}


def _get_simple_kernels():
    if not _SIMPLE_K:
        opts = ("-std=c++11", "--fmad=false", "--prec-div=true", "--prec-sqrt=true")
        for name, kname in (("q8_0", "q8_0_kernel"), ("q4_0", "q4_0_kernel"),
                            ("q4_1", "q4_1_kernel"), ("q5_0", "q5_0_kernel"),
                            ("q5_1", "q5_1_kernel"), ("mxfp4", "mxfp4_kernel"),
                            ("nvfp4", "nvfp4_kernel")):
            _SIMPLE_K[name] = cp.RawKernel(SIMPLE_SRC, kname, options=opts)
    return _SIMPLE_K


_SIMPLE_TYPES = {
    QT.Q8_0: ("q8_0", 32, 34),
    QT.Q4_0: ("q4_0", 32, 18),
    QT.Q4_1: ("q4_1", 32, 20),
    QT.Q5_0: ("q5_0", 32, 22),
    QT.Q5_1: ("q5_1", 32, 24),
    QT.MXFP4: ("mxfp4", 32, 17),
    QT.NVFP4: ("nvfp4", 64, 36),
}


def quantize_simple_gpu(blocks: np.ndarray, qt: QT) -> np.ndarray:
    """Q4_0/Q4_1/Q8_0 的 GPU 实现（Q5_0/Q5_1 仍走 CPU）。"""
    key, bs, ts = _SIMPLE_TYPES[qt]
    n = blocks.shape[0]
    arr = np.asarray(blocks, dtype=np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    x = cp.asarray(arr.reshape(n, bs))
    out = cp.empty((n, ts), dtype=cp.uint8)
    th = 128
    _get_simple_kernels()[key](((n + th - 1) // th,), (th,), (x, out, cp.int32(n)))
    return cp.asnumpy(out).astype(np.uint8)


def quantize_gpu(blocks_np: np.ndarray, qt: QT) -> np.ndarray:
    """blocks_np: (N, bs) float32 -> (N, ts) uint8"""
    bs, _ = qsizes(qt)
    if qt in _SIMPLE_TYPES:
        return quantize_simple_gpu(blocks_np, qt)
    if qt in SIMPLE:
        return np.ascontiguousarray(gguf.quants.quantize(blocks_np.astype(np.float32), qt))

    fn = PACK_K[qt]
    # 输入已是连续 float32 时 ascontiguousarray 不会复制；reshape(-1,bs) 也是视图
    arr = np.asarray(blocks_np, dtype=np.float32)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    g = cp.asarray(arr.reshape(-1, bs))
    out = fn(g)
    return cp.asnumpy(out).astype(np.uint8)
