"""ga_q1.py -- Q1_0 量化（BitNet 1.125bpw 风格）。

llama.cpp 实现：
  每 QK1_0=128 元素一块
  d = mean(|x|)  (fp16)
  每个元素只存 1 bit：x >= 0 -> 1, x < 0 -> 0
  共 128 bit = 16 字节 qs + 2 字节 d = 18 字节/128 元素 = 1.125 bpw
"""
from __future__ import annotations

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ga_core as C

QK = 128


def _f16_bits(v: np.ndarray) -> np.ndarray:
    """float32 -> float16 位（numpy）。"""
    return v.astype(np.float16).view(np.uint16)


def q1_0_encode(x: np.ndarray) -> bytes:
    """(nrows, n_per_row) float32 -> Q1_0 字节。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK == 0
    nblk = npr // QK
    xb = x.reshape(nrows * nblk, QK)

    # d = mean(|x|)
    d = np.abs(xb).mean(axis=1).astype(np.float32)
    d16 = _f16_bits(d)                             # (M,)

    # 符号位打包：每 8 个元素 1 字节，bit i = (x >= 0)
    bits = (xb >= 0.0).astype(np.uint8)            # (M, 128)
    b = bits.reshape(-1, 16, 8)                    # (M, 16 bytes, 8 bits)
    weights = (1 << np.arange(8, dtype=np.uint8)).astype(np.uint8)
    qs = (b * weights).sum(axis=2).astype(np.uint8)  # (M, 16)

    # 布局：d[2] + qs[16] = 18 字节（d 在前！）
    out = np.empty((xb.shape[0], 18), np.uint8)
    out[:, 0] = (d16 & 0xFF).astype(np.uint8)
    out[:, 1] = (d16 >> 8).astype(np.uint8)
    out[:, 2:18] = qs
    return np.ascontiguousarray(out).tobytes()
