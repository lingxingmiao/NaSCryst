"""多张量合批调度 + 流式流水线。

核心事实（实测）:
  * 单次内核启动有 ~33ms 固定开销
  * 批 < 4096 块时 GPU 严重空转（29 MiB/s）
  * 批 >= 65536 块才接近峰值（1057 MiB/s）
  => 必须把多个张量的块合并成一大批，而不是逐张量调用

架构:
  阶段A (CPU 线程): 顺序遍历张量 -> 反量化成 float32 -> 攒进一块大缓冲
  阶段B (GPU):      大缓冲一次性量化
  阶段C (CPU 线程): 拷回 -> 按偏移 pwrite 到各自位置

用双缓冲让 A/B/C 重叠：A 准备下一批时 B 在算，C 在写上一批。
"""
from __future__ import annotations

import numpy as np

# 单次 kernel 的固定开销约 33 ms；批至少要这么大才划算
MIN_BLOCKS_PER_BATCH = 8192
# 上限：实测 65536 块 (64 MiB 输入) 已达 1057 MiB/s，
# 再大收益很小而显存峰值会到 13x，容易触发显存压力
MAX_BLOCKS_PER_BATCH = 65536


def plan_block_batches(items, budget_bytes: int):
    """把张量按"块数"装箱成若干批，每批一次 GPU 调用。

    items: [(name, n_blocks, qtype_name), ...]
    返回 [[name, ...], ...]
    """
    mult = 13.0                       # K-quant 峰值 = 输入 float32 x 13
    per_block = 256 * 4 * mult        # 每块显存字节
    cap = min(MAX_BLOCKS_PER_BATCH, max(MIN_BLOCKS_PER_BATCH, int(budget_bytes / per_block)))

    batches = []
    cur = []
    cur_blocks = 0

    for name, nblk, _ in items:
        if cur and cur_blocks + nblk > cap:
            batches.append(cur)
            cur, cur_blocks = [], 0
        cur.append(name)
        cur_blocks += nblk
        if cur_blocks >= cap:
            batches.append(cur)
            cur, cur_blocks = [], 0

    if cur:
        batches.append(cur)
    return batches


def gpu_free_bytes(device: int = 0) -> int | None:
    try:
        import cupy as cp
        free, _ = cp.cuda.Device(device).mem_info
        return int(free)
    except Exception:
        return None
