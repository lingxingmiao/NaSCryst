# v_proj 强制保 4bit 实测报告（方案 C2 / Activation Denoising §6.3）

实验时间：2026-12-09 10:11–10:16
实验脚本：`E:\LlamaFactory\exp_vproj_agent.py`
工作目录：`E:\LlamaFactory\vproj_work`（独立于主进程 `Z:\sens`）
配置来源：`Z:\sens\final_best.json`（只读，**未**使用主进程正在写的 `opt_best.json`）
硬件：**CUDA0 / Tesla V100-SXM2-16GB 单卡**；llama-perplexity `--chunks 4 -c 512 -ngl 99 --device CUDA0`，KL 基准为独立生成的原始 F16 `base.kld`

> 全程未终止、未干扰任何已有 python / llama 进程（主进程 PID 60172 保持运行）。

## 1. 实验设置

- 基线 genes 复测：把 `final_best.json` 的 354 个 gene 原样组装并实测，**KL=0.247063、697.5 MiB**，与记录值完全一致，说明测量链路可信（基线可复现，误差 0）。
- GGUF 张量名按 llama.cpp 命名为 `blk.N.attn_v.weight`，共 32 个（N=0..31，每个 512×2048，合计 33,554,432 元素）。
- 基线 v_proj 类型分布：30× `IQ3_XXS`(3.06 bpw) + 1× `IQ2_S`(2.56 bpw, blk.2) + 1× `Q5_0`(5.5 bpw, blk.10)。
- 四种方案均**只改这 32 个张量**，其余 322 个张量类型不变；用 `FastSensitivity` 的 imatrix 回调 + `ga_core.encode_quant` 重新量化，用 `SparseAssembler` 原位组装，未见编码失败。

## 2. 结果对比表

| 方案（32 个 v_proj 全部强制为该类型） | KL | ΔKL vs 基线 | 体积 MiB | Δ体积 MiB | 全模型平均位宽增量 | 结论 |
|---|---:|---:|---:|---:|---:|---|
| 基线 `final_best.json` | **0.247063** | — | 697.5 | — | — | 贪心最优 |
| `IQ4_XS` (4.25 bpw) | 0.258358 | **+0.011295**（变差） | 702.0 | +4.5 | +0.021 bit | ❌ 论文预期不成立 |
| `Q4_K` (4.5 bpw) | 0.255824 | **+0.008761**（变差） | 703.0 | +5.5 | +0.026 bit | ❌ 论文预期不成立 |
| `Q5_K` (5.5 bpw) | **0.244110** | **−0.002953**（改善） | 707.0 | +9.5 | +0.045 bit | ✅ 小幅有效 |
| `Q8_0` (8.5 bpw) | **0.240667** | **−0.006396**（改善） | 719.0 | +21.5 | +0.101 bit | ✅ 最好但代价大 |

（体积为按 tensor_info 各张量实际字节数求和的逻辑大小；稀疏文件实测磁盘占用 = 逻辑大小 + 约 18.8 MiB 头部/对齐开销。）

## 3. 结论

1. **在本模型/本校准集上，论文 "v_proj 提到 4bit、+0.03 bit 即达 sequential 质量" 的说法不成立。** `IQ4_XS`/`Q4_K` 即使只增加约 +0.02~0.03 bit 平均位宽，KL 反而分别恶化 +0.0113 / +0.0088。
2. 原因分析：
   - 基线并非 "v_proj 都在 2bit"：30 个已是 `IQ3_XXS`(3.06bpw)，且贪心已为 blk.2/blk.10 分别选了 `IQ2_S`/`Q5_0`，即 GA 已经对 v_proj 做了逐层差异化分配。盲目统一到 4bit 反而破坏了这一优化（尤其把 blk.10 的 `Q5_0` 降到 `Q4_K`/`IQ4_XS`、把 blk.2 的 `IQ2_S` 提高则浪费位宽）。
   - 论文结论来自 GPTQ 权重量化 + Wikitext 类文本；这里是 IQ 系列 + 翻译校准语料，v_proj 的相对敏感度分布不同，不能照搬。
3. **有效方案是 5bit 以上**：`Q5_K` 以 +9.5 MiB（+0.045 bit）换 −0.0030 KL；`Q8_0` 以 +21.5 MiB（+0.101 bit）换 −0.0064 KL。效率对比：每 MiB 换取的 KL 改善，`Q5_K` ≈ 0.00031/MiB，`Q8_0` ≈ 0.00030/MiB，两者接近；`Q5_K` 更适合有限预算。
4. **最佳强制类型：`Q5_K`**（若预算允许 +10 MiB 内）；若追求最低 KL 且可容忍 +21.5 MiB，则 `Q8_0`。**4bit 档位不建议**。

## 4. 派生建议：是否集成到 `ga_optimize.py`

- **不建议**按论文方案加 `--vproj-type IQ4_XS` 这类"一刀切强制 4bit"参数：实测会变差，且会覆盖 GA 已学到的逐层最优分配。
- **建议**做成可选、默认关闭的"保底类型下限"参数，例如 `--vproj-min-type Q5_K`：
  1. 只在 `assemble_config()` 导出前对 v_proj 生效，把低于下限的 gene 提到下限（本基线中 blk.2 的 `IQ2_S` 会被提到 `Q5_K`，blk.10 的 `Q5_0` 保持）；
  2. `load_candidates()` 中把 v_proj 的候选集合下限设为该类型，让 GA 自行在预算内选择；
  3. 与 `--target-mib` 预算联动：超预算时跳过，避免 KL"改善"却突破体积约束。
- 若只想复现本报告实验：直接运行 `python E:\LlamaFactory\exp_vproj_agent.py`（Translator_Minecraft 环境，已验证依赖齐全），结果写到 `E:\LlamaFactory\vproj_result.json`。

## 5. 证据文件

- 脚本：`E:\LlamaFactory\exp_vproj_agent.py`
- 原始数据：`E:\LlamaFactory\vproj_result.json`
- 运行日志：`E:\LlamaFactory\_vproj_agent.log` / `_vproj_agent.err`
- 独立工作目录：`E:\LlamaFactory\vproj_work\`（含独立 `base.kld`、`vproj_case.gguf`）
