# chrF2 直接优化型 GGUF 混合量化优化器 —— Mini 实验报告

日期：2026-12-09 / 项目：NaSCryst / 模型：Hy-MT3-1.8B / 任务：WMT26 eng→zho

## 一、交付物

| 文件 | 说明 |
|---|---|
| `E:\LlamaFactory\chrf_optimizer_design.md` | 设计方案（优化循环、速度策略、复用关系、实测数据） |
| `E:\LlamaFactory\FengMang\ga_chrf_optimize.py` | chrF2 优化器实现（734 行，可直接 CLI 调用） |
| `E:\LlamaFactory\chrf_work\chrf_optimize_report.json` | mini 实验完整结果 |
| `E:\LlamaFactory\wmt_eval\chrf_opt_mini.gguf` | mini 实验产出模型（658.48 MiB，紧凑 GGUF） |
| `E:\LlamaFactory\wmt_eval\chrf_opt_mini.hyp.txt` | 该模型 200 条译文 |

## 二、设计要点（已实测验证）

1. **以 chrF2 为唯一接受准则**，不再用校准 KL。KL 只保留在 `FastSensitivity` 初始化里（为了复用 `_f32()` / `im_rows` / 编码缓存），不参与候选接受判断。
2. **复用 ga_core**：`encode_quant()`、`SparseAssembler`（快速造候选）、`Assembler`（紧凑导出）、`neighboring_types()`、`actual_type_for()`、`BPW_VALUE`、`type_of()`。复用 `ga_sensitivity_fast` 的数据准备、`ga_sparse` 的原位写、`wmt_chrf_eval_lib` 的提示词/清理逻辑。
3. **速度关键发现**：本机 llama-server（build 10427）支持 **路由模式**（`--models-preset` + `/models/load`）。实测：
   - 冷启动 3.6 s vs 路由热加载 0.0~0.4 s；
   - 路由模式 48 条 chrF2=20.3001，与冷启动路径**逐字一致**；
   - **限制**：路由表在 server 启动时固化，运行中新增文件/修改 INI 不会被检测（实测 12~15 s 仍 404）。因此按"生成整批候选 → 写 INI → 启 server → 逐个 load/eval/unload → 停 server"批次运行；每轮只冷启动一次。
4. **子集**：内循环前 50 条（~110 s/候选），最终 200 条验证（~490 s）。
5. **缓存**：`genes_hash()` 作为缓存键（不能用稀疏文件首尾 hash——改动可能落在文件中部）。支持断点续跑。

## 三、Mini 实验结果（20 候选 × 50 条 + 200 条验证）

### 3.1 流程验证：通过

- 20 个候选全部成功组装、热加载、翻译、评分；无进程崩溃；
- 体积约束生效：基线 659.2 MiB，接受改动后 658.48 MiB（目标区间 616~664）；
- 导出为紧凑 GGUF（逻辑=实际=658.5 MiB，非稀疏）；
- 全流程耗时 3474 s ≈ 58 min（含一次性编码 ~4 min、20×110 s 评估、导出 ~4 min、200 条验证 ~8 min）。

### 3.2 核心数字

| 指标 | 值 |
|---|---:|
| 起点 chrF2（前 50 条） | 18.9653 |
| 最佳候选 chrF2（前 50 条） | **22.2137**（`blk.0.ffn_up.weight: IQ3_XXS → IQ2_S`，+3.2484） |
| 优化模型全 200 条 chrF2 | **15.9955** |
| 官方 IQ3_XXS 全 200 条（本地复测） | 16.0451 |
| 官方 IQ3_XXS（历史报告） | 16.05 |
| **差值** | **−0.0496（未超过基线）** |

其他候选子集分数波动巨大：最低 c_000=17.48，最高 c_010=22.21，跨度 4.7 分——远超真实模型差异，说明 50 条子集噪声极高。

### 3.3 结论：**未优于官方 IQ3_XXS**

 chrF2 直接优化器在 mini 规模下**没有**超过官方 IQ3_XXS（15.9955 < 16.05），差 0.05 分。

更重要的是，它**复现了 KL 优化时的过拟合模式**：
- 子集 chrF2：18.97 → 22.21（+3.25）；
- 全量 chrF2：16.045 → 15.996（−0.05）。

这验证了一个关键事实：**chrF2 作为优化目标本身不能免疫小样本过拟合**。低比特量化会改变 EOS/重复行为，少数句子的译文长度突变足以让 50 条子集的 chrF2 产生数点级别的假提升。

### 3.4 与前期结果对照

| 模型 | 体积 MiB | 校准 KL | 全 200 条 chrF2 |
|---|---:|---:|---:|
| 官方 IQ3_XXS | 733 | — | **16.05** |
| **chrF2 优化器 mini 产出** | **658** | — | **15.996** |
| NaSCryst 640 旧 | 663 | 0.298 | 15.45 |
| NaSCryst 640 新 | 663 | 0.197 | 15.26 |
| 纯 Q2_K | 741 | 0.562 | 15.21 |

mini 产出（15.996）比所有前期 NaSCryst 优化模型（≤15.45）高 0.5 分以上，说明 chrF2 目标的方向是对的，但仍未跨过 IQ3_XXS 基线。

## 四、后续建议（正确性优先）

1. **加大内循环子集**：50 → 120~150 条。chrF2 子集方差与样本数近似成反比；120 条可把假提升幅度从 +3.25 压到 +1 左右。代价：单次评估 ~260 s，20 候选约 90 min，仍可接受。
2. **提高接受阈值**：`--min-delta 1.0`（或按 bootstrap 置信区间设定），只接受统计显著的提升。
3. **接受即全量确认**：每个候选接受前跑全 200 条，不通过则回滚。额外成本 ~8 min/接受；mini 只有 1 次接受，完全可承受。
4. **缩小候选空间**：优先同档微改（IQ3_XXS→IQ3_S），避开首层 FFN 大幅降档这类高风险改动；可以用已有 KL 灵敏度表做"风险过滤"（只排除 KL 爆炸的候选，不用 KL 排序）。
5. **从 IQ3_XXS 起点做多轮小步优化**，每轮 1~2 个接受，逐步积累；而非单轮内激进降档。

## 五、关键证据文件

- 优化报告：`E:\LlamaFactory\chrf_work\chrf_optimize_report.json`
- 译文：`E:\LlamaFactory\wmt_eval\chrf_opt_mini.hyp.txt`
- 基线译文：`E:\LlamaFactory\wmt_eval\hyp_iq3_xxs.txt`
- 设计方案：`E:\LlamaFactory\chrf_optimizer_design.md`
- 优化器源码：`E:\LlamaFactory\FengMang\ga_chrf_optimize.py`
