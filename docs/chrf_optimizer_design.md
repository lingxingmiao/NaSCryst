# chrF2 直接优化型 GGUF 混合量化优化器 —— 设计方案

NaSCryst 项目 / Hy-MT3-1.8B / WMT26 eng→zho / 目标 ≈640 MiB

---

## 0. 背景与本次设计的出发点

前期优化器（`ga_optimize.py`）用"校准集 KL 散度"做唯一适应度，出现了明确的**目标错配**：

| 模型 | 体积 MiB | 校准 KL | WMT chrF2 |
|---|---:|---:|---:|
| 官方 IQ3_XXS | 733 | — | **16.05** |
| NaSCryst 640 旧（opt640） | 663 | 0.298 | 15.45 |
| NaSCryst 640 新（opt640_clean） | 663 | 0.197 | **15.26**（KL 更低反而更差） |
| 纯 Q2_K | 741 | 0.562 | 15.21 |
| 官方 Q4_K_M | 1286 | — | 16.68 |

KL 与 chrF2 **不单调**：KL 优化得越好（0.298→0.197），翻译质量反而下降（15.45→15.26）。且官方 IQ3_XXS 在几乎同体积下全面胜出。结论：必须以最终评价指标 chrF2 为适应度，且必须证明优化结果能超过 16.05 才有意义。

---

## 1. 优化循环设计

### 1.1 总体框架

**坐标下降 / 贪心爬山（greedy coordinate descent with rollback）**，不是 GA：

```
起点（官方 IQ3_XXS 基因配置）
   ↓
Repeat R 轮（默认 R=3）：
   ① 生成候选改动集合 C（每个候选 = 单张量换一个量化类型）
   ② 用代理指标（校准 KL / 编辑距离）粗筛出 Top-K（K≈20~40）
   ③ 对 C 中每个候选：
        a. 二进制组装候选 GGUF（复用 ga_core 编码缓存 + SparseAssembler）
        b. llama-server 热加载该候选，用子集 S（50 条）翻译并算 chrF2
        c. 若 chrF2(S) > 当前最佳 + δ 且体积合规 → 接受，更新最佳
        d. 否则还原（rollback），试下一个
   ④ 若本轮无改动被接受 → 收敛，停止
   ↓
最终导出紧凑 GGUF，用全 200 条验证
```

### 1.2 起点选择

优先 **官方 IQ3_XXS 配置**（`--base-type IQ3_XXS`）：
- 理由：这是目前同体积档位 chrF2 最高（16.05）的模型，起点即最优基线，优化只能更好；
- 实现：`R.base_genes = {name: IQ3_XXS if quantizable else src_type}`，即 `FastSensitivity` 的默认基准。
- 也支持从已有的优化基因（`Z:\sens\opt640_best_genes.json` 等）热启动，用于对照实验。

### 1.3 候选生成

每个张量 `s` 的候选类型来自 `C.neighboring_types(cur, s.allowed_types(), hops=1)`（±1 个基底位档，族隔离，排除 F32/F16 这类非池类型）：
- 从 IQ3_XXS（3-bit 档）出发，邻居是 IQ2_S / IQ2_XS / IQ2_XXS / IQ1_M / IQ1_S（降档，省体积）和 IQ3_S / Q3_K（平档/微升）；
- 默认**不跨族**（不引入 TQ 三值），`--enable-tq2` 可显式开启；
- K-quant 混合档（Q2_K 等）默认禁用，避免"按张量精确控制 vs llama.cpp 混合档"的语义冲突；如需纳入可用 `--with-kquant`，通过 `C.actual_type_for` 保证 tensor_info 写入实际子类型（ga_optimize 已验证该路径）。

候选排序（决定尝试顺序，影响缩体积速度）：
1. **有灵敏度表时**：按 `ΔKL = KL(s|type) − KL_base` 升序（KL 改善优先）。注意这只是**粗筛信号**，不是最终接受准则；
2. **无灵敏度表时**：按 `|bpw(type) − bpw(cur)|` 升序（小改动优先），同档内 IQ 类型优先（经验上优于同 bpw 的非 IQ）；
3. 体积约束：候选后 `size ≤ target×(1+over_tol)`，超限的直接跳过；目标是 640 MiB ±3.75%（`lo≈616`, `hi≈664` MiB），容差沿用 `ga_optimize.py` 的自适应逻辑（最大非词表层 BF16 体积 / 目标体积 ≈ 3.75%）。

### 1.4 接受准则

核心判据（在**固定子集**上比较）：

```
accept(candidate) iff chrF2_subset(candidate) ≥ chrF2_subset(best) + δ
                     AND size(candidate) in [lo, hi]
```

- `δ` 默认 0（严格提升）；可通过 `--min-delta` 设置，用于抑制噪声误接受。建议 δ = 0.05~0.10 chrF2 点（子集上方差较大，见 §2.3）。
- chrF2 相同（差 < 1e-6）时，选体积更小者，为后续升档留空间。
- **不用校准 KL 做接受判断**——它只做粗筛。

### 1.5 体积收尾

若循环结束时体积落到区间外，复用 `ga_optimize.py` 的两阶段收尾逻辑：
1. 阶段 1：按"最小 chrF2 损失 / 节省字节"选降档，直到 `size ≤ hi`；
2. 阶段 2：按"最大 chrF2 增益 / 增加字节"选升档，逼近 target 中心但不能超 hi；
3. 收尾阶段也用 chrF2 子集评估，不用 KL。

### 1.6 最终验证

导出紧凑 GGUF（`C.Assembler`，非稀疏）后，用**全 200 条**跑 chrF2，与 IQ3_XXS 的 16.05 对比，写入 JSON/Markdown 报告。

---

## 2. 速度优化策略（已实测）

### 2.1 实测基准数据

在 V100（CUDA0）上用真实脚本跑出的数字：

| 操作 | 实测耗时 |
|---|---:|
| llama-server 冷启动到 healthy | **3.6 s** |
| 48 条翻译（IQ3_XXS，串行 HTTP） | **98.2 s**（0.49 条/s） |
| 48 条合计含启动 | 102.8 s |
| **路由模式热加载** `/models/load`（已加载另一模型） | **0.3~0.4 s** |
| 路由模式 /v1/chat/completions 额外开销 | 无（48 条 112.5 s，chrF2=20.3001，与冷启动路径**逐字一致**） |

关键发现：本机 llama.cpp（build 10427, commit 650913862）支持 **路由模式**（`--models-dir` 或 **`--models-preset <ini>`**）：
- `POST /models/load {"model": "<id>"}` 热加载（实测 0.0~0.4 s），`POST /models/unload` 卸载；
- 每个 chat completion 带 `"model": "<id>"` 字段（不带会报 "model name is missing"）；
- **重要限制（实测）**：路由表在 server 启动时**一次性固化**。运行中往 `--models-dir` 加新 `.gguf`、或修改 `--models-preset` 的 INI，server 都**不会检测到**（等 12~15 s 仍 404）；`/models/load` 也**不接受任意文件路径**字符串（只能传已注册的 model id）；`/slots/0` PATCH 同样只接受已注册 id。
- 因此正确用法：**先把本轮全部候选 GGUF 生成好 → 写 INI 预设（每个候选一个 id）→ 启动 server → 逐个 load/eval/unload → 停止 server → 清理候选 → 下一轮**。每轮只冷启动一次（3.6 s），而不是每个候选一次。
- 同一路径的文件在 unload 后仍短暂被 mmap 占用（Windows），不要原地覆盖候选文件；每个候选独立路径。
- 路由模式会顺带把全局模型缓存里的其他模型也列出来，必须用唯一 preset + 显式 model 字段避免串台；
- 翻译质量与冷启动路径**完全相同**（chrF2 20.3001 vs 20.3001）。

结论：采用**按轮预注册候选 + 常驻 server 热加载**，省掉每个候选 3.6 s 冷启动；瓶颈在翻译推理（~2.1 s/条），这与模型大小相关，无法通过复用降低。

### 2.2 子集大小权衡

| 子集 N | 单次评估耗时 | 采样噪声（估计） | 用途 |
|---:|---:|---:|---|
| 20 | ~42 s | 高（chrF2 波动 ±1~2） | 快速 smoke test |
| 50 | ~105 s | 中（±0.3~0.5） | 优化内循环（默认） |
| 60 | ~126 s | 中（±0.3~0.5） | 可接受 |
| 200 | ~420 s | 低（±0.1） | 最终验证 |

默认内循环 **N=50**（可取前 50 条，与 200 条同源同分布），最终验证 200 条。样本索引固定（不随机重抽），确保配对比较。

### 2.3 统计噪声控制

1. **同一个固定子集**：所有候选和当前最佳都用完全相同的 50 条 src + 相同 ref，配对比较抵消大部分数据集方差；
2. **相同解码参数**：temperature=0、max_tokens=256、Hy-MT3 提示词、`clean_completion()` 清理逻辑与 `wmt_chrf_run.py` / `wmt_chrf_eval_lib.py` **逐字一致**；
3. **最小提升阈值 δ**：默认 0.05，避免把噪声当提升；
4. **缓存 hypothesis**：`(candidate_hash, subset)` → hyps + chrF2，断点续跑避免重复评估；
5. **大候选确认**：对提升 <0.1 的候选，在更大子集（如前 100 条）复测一次再决定是否接受（可选 `--confirm-top`）。

### 2.4 评估并行度

只用 CUDA0，V100 16GB；并发多个 llama-server 会争抢显存和算力，实测单 server 串行已稳定在 0.49 条/s。**默认串行评估**（parallel=1, single slot），不做进程级并行。量化编码（CPU/CUDA kernel）与评估解耦：候选组装是毫秒~秒级（编码缓存命中时 ~0），不在关键路径上。

### 2.5 磁盘与缓存

- 候选 GGUF 放 **E 盘**（`E:\LlamaFactory\chrf_work\cand`，E: 有 90 GiB 空闲）；
- Z 盘仅 5 GiB 空闲，只放最终交付物或临时基准，避免堆候选；
- `C.TensorPool` 缓存 `(tensor, type)` 量化字节，默认磁盘预算按剩余空间设置，候选组装只从池取字节拼接；
- 每个新量化类型首次出现需编码（大张量约 1~5 s），之后命中缓存；预热 `kernel_warmup()` 避免首次 kernel 编译计入吞吐。

### 2.6 预期总时长（mini 实验）

| 阶段 | 数量 | 单次耗时 | 小计 |
|---|---:|---:|---:|
| 环境准备 + 编码缓存预热 | 1 | ~30 s | 0.5 min |
| 基线 chrF2（50 条） | 1 | ~105 s | 1.8 min |
| 20 个候选改动评估（50 条） | 20 | ~105 s | 35 min |
| 最终 200 条验证（若接受改动） | 1 | ~420 s | 7 min |
| **合计** | | | **≈45 min** |

完整优化（100~200 个候选、3 轮）预计 3~8 小时，属可接受范围。

---

## 3. 与现有 ga_optimize / ga_core 的复用关系

| 模块 | 复用内容 | 改动 |
|---|---|---|
| `ga_core.encode_quant()` | 逐张量量化编码（IQ/K-quant 全部实现） | 直接复用 |
| `ga_core.SparseAssembler` | 稀疏骨架 + 原位改写单张量（快速造候选） | 直接复用 |
| `ga_core.Assembler` | 紧凑布局导出（交付用） | 直接复用 |
| `ga_core.TensorPool` | `(tensor,type) → bytes` 缓存、磁盘预算控制 | 直接复用 |
| `ga_core.neighboring_types()` / `actual_type_for()` | 候选生成、K-quant 实际子类型 | 直接复用 |
| `ga_core.build_slots()` / `type_of()` / `BPW_VALUE` | 张量元信息、体积换算 | 直接复用 |
| `ga_sensitivity_fast.FastSensitivity` | `_f32()`, `_encode()`, imatrix 回调、slots | 复用其数据准备部分，**不使用它的 KLEvaluator** |
| `ga_optimize.assemble_config()` | 稀疏组装 + type 字段改写 | 复制/适配到新文件 |
| `ga_optimize` 的收尾阶段 | 体积收敛的两阶段逻辑 | 复用思路，判据换 chrF2 |
| `ga_sparse` | 稀疏文件原位写 | 直接复用 |
| `gguf_lite.LiteReader` | GGUF 读取 | 直接复用 |

**不复用**：`KLEvaluator`（KL 适应度）、`build_sensitivity()` 里以 KL 为适应度的逻辑（灵敏度表只做粗筛，不做接受判断）。

### 新增模块（ga_chrf_optimize.py 内）

1. `RouterServer`：按批次管理常驻 llama-server（写 `--models-preset` INI 注册本批全部候选 → 启动 → `load(id)` / `unload(id)` → 停止）；由于路由表启动时固化，需按"生成一批候选 → 注册 → 评估 → 停服清理"的批次节奏运行；
2. `ChrF2Evaluator`：`evaluate(model_path, subset)` → 翻译全子集 → sacrebleu CHRF → 返回 corpus chrF2；同步维护 hypothesis/score 缓存；
3. `ChrF2Optimizer`：主循环（候选生成 → 组装 → 评估 → 接受/回滚 → 收尾 → 导出 → 验证）；
4. CLI 参数解析，与 `ga_optimize.py` 风格一致。

---

## 4. 风险与对策

| 风险 | 对策 |
|---|---|
| 路由表启动时固化，运行中新增候选无法注册 | 按批次运行：先生成整批候选 → 写 preset INI → 启 server → 评估 → 停 server → 下一批 |
| 40~50 条子集噪声导致误接受 | 固定子集 + 配对比较 + δ 阈值；可选大子集复测 |
| 优化过拟合子集（重蹈 KL 覆辙） | 子集只是**加速代理**，最终必须用 200 条验证；若子集提升而 200 条下降 → 拒绝发布并报告 |
| IQ 类型依赖 imatrix 导致过拟合校准分布 | 起点就是官方 IQ3_XXS（同样依赖 imatrix），优化只改少数张量类型，不重新拟合 imatrix |
| 热加载未生效（旧权重残留） | 每个候选唯一文件路径；加载后先跑一条探针翻译确认模型切换成功（比较输出或检查 `/props`） |
| 候选文件被占用（Windows mmap） | unload 后等待 ≤2 s；不同候选绝不复用同一路径；异常时重试 |
| 体积越界 | 每次候选先做 `size_of()` 快速检查，超限不评估；两阶段收尾兜底 |
| 误差累积 / 稀疏文件交付 | 最终必用紧凑 `Assembler` 导出并检查 `real_size ≈ logical_size` |

---

## 5. 成功判据

1. mini 实验（20 候选）流程跑通：至少 1 次 accepted 或明确记录"无提升"，chrF2 变化可复现；
2. 最终交付模型体积在 616~664 MiB 区间；
3. 全 200 条 chrF2 **> 16.05**（官方 IQ3_XXS）才算真正改进；若 ≤16.05，诚实报告"chrF2 直接优化未在本次 mini 实验中超过基线"，并给出下一步建议（更大候选集 / 更大子集 / 换起点）。

---

## 6. Mini 实验实测结果（2026-12-09，20 候选 × 50 条）

| 项 | 值 |
|---|---:|
| 起点 | 全模型 IQ3_XXS，659.2 MiB |
| 基线 chrF2（前 50 条） | 18.9653 |
| 最佳子集 chrF2（前 50 条） | 22.2137（`blk.0.ffn_up.weight → IQ2_S`，+3.25） |
| **全 200 条 chrF2** | **15.9955** |
| 官方 IQ3_XXS 全 200 条 | 16.05 |
| 差值 vs 历史 16.05 | **−0.0545（未超过基线）** |
| 差值 vs 本地复测 16.0451 | **−0.0496（未超过基线）** |
| 交付体积 | 658.48 MiB（紧凑，符合 616~664 区间） |
| 耗时 | 3474 s（≈58 min） |

**关键教训**：子集 chrF2 提升 +3.25 但全量下降，**复现了 KL 优化时的过拟合模式**。50 条子集的 chrF2 噪声远大于预估（单候选波动 ±2），因为低比特量化会改变译文长度/EOS 行为，chrF2 对少量句子的变化极敏感。

**修正建议（若继续）**：
1. 内循环子集加大到 ≥120 条，或多次 bootstrap 取均值；
2. 用 `--min-delta 1.0` 之类的高阈值，只接受统计显著的提升；
3. 对每个被接受候选立刻做全 200 条确认，不通过则回滚；
4. 候选层面优先"同档微改"（IQ3_XXS→IQ3_S），避免首层 FFN 大幅降档这类高风险改动。

---

## 7. 附：关键命令与路径

- llama-server: `E:\LlamaFactory\llama.cpp\build-v100\bin\llama-server.exe`
- 原始 F16: `C:\Users\FengMang\Downloads\Hy-MT3-1.8B.f16.gguf`
- IQ3_XXS 基线: `C:\Users\FengMang\Downloads\Hy-MT3-1.8B.i1-IQ3_XXS.gguf`（733 MiB, chrF2=16.05）
- imatrix: `Z:\sens\imatrix.gguf`
- 测试集: `E:\LlamaFactory\wmt_eval\src_ref_200.jsonl`
- 评测库: `E:\LlamaFactory\wmt_chrf_eval_lib.py`（提示词/清理/服务启动）
- 优化器: `E:\LlamaFactory\FengMang\ga_chrf_optimize.py`（待实现）
- 候选目录: `E:\LlamaFactory\chrf_work\cand`（E 盘，空间充足）
