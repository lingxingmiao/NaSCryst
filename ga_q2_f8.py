"""ga_q2_f8.py -- Q2_0 和 F8_E4M3 量化。

Q2_0 (id=42, QK=64, block=18 字节, 2.25 bpw)：
  d = max|x| (fp16)
  每元素 2bit：round(x/d)+1 映射到 0..3

F8_E4M3 (id=43, block=1, 1 字节/元素, 8 bpw)：
  标准 OCP FP8 E4M3 格式：1 符号 + 4 指数 + 3 尾数
"""
from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

QK2 = 64


def q2_0_encode(x: np.ndarray) -> bytes:
    """(nrows, n_per_row) float32 -> Q2_0 字节。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK2 == 0
    nblk = npr // QK2
    xb = x.reshape(nrows * nblk, QK2)

    amax = np.abs(xb).max(axis=1).astype(np.float32)
    d16 = amax.astype(np.float16).view(np.uint16)
    inv = np.where(amax > 0, np.float32(1.0) / np.where(amax > 0, amax, 1.0),
                   np.float32(0.0)).astype(np.float32)

    # xi = round(x/d)+1, clamp 0..3
    xi = np.rint(xb * inv[:, None]).astype(np.int32) + 1
    np.clip(xi, 0, 3, out=xi)

    # 每 4 元素 1 字节：低位在前
    q = xi.reshape(-1, QK2 // 4, 4)
    qs = (q[:, :, 0] | (q[:, :, 1] << 2) |
          (q[:, :, 2] << 4) | (q[:, :, 3] << 6)).astype(np.uint8)

    # 布局：d[2] + qs[16] = 18 字节
    out = np.empty((xb.shape[0], 18), np.uint8)
    out[:, 0] = (d16 & 0xFF).astype(np.uint8)
    out[:, 1] = (d16 >> 8).astype(np.uint8)
    out[:, 2:18] = qs
    return np.ascontiguousarray(out).tobytes()


# ---- F8_E4M3 (OCP: sign=1, exp=4 bias=7, mant=3; NaN = 0x7F) ----
def _f32_to_e4m3(x: np.ndarray) -> np.ndarray:
    """float32 -> E4M3 字节 (uint8), 用 OCP 标准（饱和而不产生 Inf）。"""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    sign = ((u >> 24) & 0x80).astype(np.uint8)
    exp = ((u >> 23) & 0xFF).astype(np.int32) - 127 + 7     # bias 7
    mant = (u & 0x7FFFFF)

    out = np.zeros_like(sign)
    # 零和次正规
    zero = (exp <= 0)
    out[zero] = sign[zero]

    # 正规数：round-to-nearest-even 尾数
    m = mant[~zero].astype(np.uint32) + 0x1000
    e = exp[~zero]
    carry = (m & 0x800000) != 0
    e2 = e + carry.astype(np.int32)
    m2 = np.where(carry, m >> 1, m)
    # 饱和：超过 E4M3 最大（exp=15, mant=7）-> 0x7E
    sat = e2 >= 15
    normal_bits = ((np.clip(e2, 1, 15) << 3) | (m2 >> 20)) & 0x7F
    normal_bits = np.where(sat, 0x7E, normal_bits)
    out[~zero] = normal_bits.astype(np.uint8) | sign[~zero]
    return out


def f8_e4m3_encode(x: np.ndarray) -> bytes:
    """(nrows, n_per_row) float32 -> F8_E4M3 字节。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    return np.ascontiguousarray(_f32_to_e4m3(x)).tobytes()
