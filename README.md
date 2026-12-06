# （钠是结晶）NaSCryst

**逐张量量化灵敏度分析 + 全局最优 GGUF 量化配置求解。**

以 FP16 原始模型为基准，通过实测每个「张量 × 量化类型」组合对 KL 散度的影响，在目标体积约束下求得最优混合量化配置。相比遗传算法的盲目搜索，本方法直接测量灵敏度再贪心验证，效率与可解释性都更好。

## 核心思路

1. **灵敏度测量**：对每个张量、每种 llama.cpp 量化类型，生成一个只改动该张量的 GGUF，实测 KL 变化。临时文件用完即删（滚动处理）。
2. **批量贪心优化**：按灵敏度排序尝试改动，每批并行评估，只接受真实 KL 改善的改动。
3. **自适应容差**：体积容差不是人为设定，而是「最大非词表层的 BF16 体积」（本模型为 24 MiB），随目标体积自动缩放。
4. **两阶段收尾**：先把体积降到允许上限内，再用小张量精调，避免大张量降档造成 KL 暴跌。
5. **紧凑导出**：优化过程用稀疏文件加速，最终导出无空洞的紧凑 GGUF。

## 实测结果（Hy-MT3-1.8B）

| 模型 | 体积 | KL |
|---|---|---|
| 官方 Q2_K | 741 MiB | 1.074 |
| **NaSCryst @ 640 MiB** | 663 MiB | **0.298** |
| **NaSCryst @ 700 MiB** | 702 MiB | **0.247** |
| 官方 Q4_K_M | 1286 MiB | 0.028 |

同样约 700 MiB，KL 比官方 Q2_K 好 4 倍。

## 快速开始

### 1. 准备环境

```bash
conda create -n nascryst python=3.12
conda activate nascryst
pip install numpy numba cupy-cuda12x torch
pip install gguf
```

需要 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 `llama-quantize`、`llama-perplexity`、`llama-imatrix`。

### 临时目录说明

优化过程会频繁生成、评估并删除临时 GGUF 文件，I/O 压力大。推荐使用 **内存盘**（如 ImDisk/RamDisk）或 **PCIe 5.0 及以上固态硬盘**作为 `--workdir` 和 `--cand-dir`。

```bash
# 示例：内存盘
--workdir Z:\sens --cand-dir Z:\ga_opt_cand
# 示例：PCIe 5.0 SSD
--workdir F:\nascryst\work --cand-dir F:\nascryst\cand
```

### 2. 生成 imatrix 与 KL 基准

```bash
llama-imatrix -m model.f16.gguf -f calib.txt -c 512 -ngl 99 -o imatrix.gguf
```

KL 基准由 `KLEvaluator.prepare_base()` 自动生成。

### 3. 跑灵敏度测量（一次性，约 8 小时）

```bash
python ga_optimize.py \
  --src model.f16.gguf \
  --imatrix imatrix.gguf \
  --calib calib.txt \
  --workdir ./work \
  --target-mib 700 \
  --iters-per-round 120 \
  --workers 4 \
  --devices 0
```

灵敏度表存为 `work/sensitivity.json`，支持断点续测。

### 4. 只跑优化（复用灵敏度表）

```bash
python ga_optimize.py \
  --src model.f16.gguf \
  --imatrix imatrix.gguf \
  --calib calib.txt \
  --workdir ./work \
  --target-mib 640 \
  --rounds 3 \
  --no-rebuild \
  --workers 4 \
  --devices 0 \
  --out optimized.gguf
```

双击张量加入曲线，实线为 ΔKL，虚线为 Δ体积。

## 主要参数

| 参数 | 说明 | 默认 |
|---|---|---|
| `--target-mib` | 目标体积（MiB） | 必填 |
| `--tolerance` | 收尾精度 | 0.005 (0.5%) |
| `--over-tol` | 超过目标的比例（自动 = 最大层BF16/目标） | 自动 |
| `--under-tol` | 低于目标的比例（自动） | 自动 |
| `--base-type` | 起始量化类型 | IQ3_XXS |
| `--rounds` | 贪心轮数 | 3 |
| `--iters-per-round` | 每轮尝试的候选数 | 200 |
| `--workers` | 并行评估数 | 8 |
| `--devices` | GPU 编号 | 0 |
| `--cand-dir` | 临时候选目录 | `Z:\ga_opt_cand` |
| `--no-rebuild` | 复用已有灵敏度表 | 否 |

## llama.cpp 补丁

`patches/gguf.cpp` 是一个必需的补丁：原版 llama.cpp 强制要求张量 offset 连续，导致无法使用「按 BF16 预留固定 offset」的稀疏文件。补丁放宽为「只禁止重叠」，允许张量间留空隙。

```bash
cp patches/gguf.cpp <llama.cpp>/ggml/src/gguf.cpp
cmake --build <build-dir> -j
```

## 支持的量化类型

覆盖 llama.cpp 的全部权重量化类型，包括：

- 传统：Q4_0/1, Q5_0/1, Q8_0, Q2_K~Q8_K
- IQ 系列：IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS/NL
- 新格式：Q1_0, Q2_0, TQ1_0/TQ2_0（三值）, MXFP4, NVFP4, **F8_E4M3**
- 高精度：BF16, F16

## 目录结构

```
ga_optimize.py          # 主程序：灵敏度 + 贪心 + 收尾 + 紧凑导出
ga_sensitivity_fast.py  # 快速灵敏度（稀疏原位改写）
ga_sparse.py            # NTFS 稀疏文件工具
ga_core.py              # 张量池、编码器、KL 评估器
ga_q1.py / ga_q2_f8.py / ga_tq.py  # 新量化类型编码
ga_numba_kernels.py 等  # IQ 量化 CUDA/numba 内核
patches/gguf.cpp        # llama.cpp 稀疏支持补丁
```

## License

MIT — 详见 [LICENSE](LICENSE)。
