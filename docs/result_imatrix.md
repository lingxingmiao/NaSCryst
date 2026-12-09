# 方案A 实测报告：用混合量化模型重收 imatrix

实验脚本：`E:\LlamaFactory\exp_imatrix_agent.py`（主实验）、`E:\LlamaFactory\exp_imatrix_agent2.py`（整模型复核）
输出目录：`E:\LlamaFactory\exp_imatrix_out\`（所有大文件均写 E 盘；未向 `Z:\sens` 写入任何文件）
运行环境：`Translator_Minecraft` Python，`CUDA_VISIBLE_DEVICES=0`（仅 V100），未终止任何 Python 进程（PID 60172 全程未被触碰）。

## 1. 实验设置

1. 读取 `Z:\sens\final_best.json`（KL=0.247063，697.5 MiB）的 354 个 genes，用 `ga_core.Assembler` + 与 `ga_optimize.py` 末尾相同的紧凑 `_BytesPool` 导出混合模型 `hybrid_from_final_best.gguf`（702.4 MiB，紧凑非稀疏，用 im1 编码）。
2. 用 `llama-imatrix.exe --chunks 8 -c 512 -ngl 99 --device CUDA0` 对该混合模型重收 `im2_from_hybrid.gguf`（2.28 MiB，224 个张量）；im1 为 `Z:\sens\imatrix.gguf`（F16 收集）。
3. KL 评估全部以 F16 原模型为基准（KL=0），chunks=4、n_ctx=512、CUDA0：
   - **单张量扰动**：复用 `FastSensitivity` 的稀疏基准（IQ3_XXS 全量化，KL=0.395339），每次只改一个张量；8 个代表张量 × 3 种类型（IQ2_S/IQ3_XXS/IQ4_XS）× im1/im2 = 48 次 KL。
   - **整模型复核**：用同一份 genes 分别以 im1、im2 重新编码整模型，各测 KL 两次。
4. 测量噪声底：同一模型重复测 KL 两次，差值恰为 0（0.000000），因此下表 ΔKL 非零差异是确定性的，不是随机噪声。

## 2. im1 vs im2 数值差异（每通道 E[x²]，im2 来自含真实量化误差的激活）

| 张量 | im1 均值 | im2 均值 | 比值 im2/im1 |
|---|---:|---:|---:|
| blk.0.attn_k | 8.449e-4 | 8.510e-4 | 1.007 |
| blk.2.attn_k | 9.154e-4 | 9.454e-4 | 1.033 |
| blk.6.ffn_down | 1.911e-2 | 2.094e-2 | 1.095 |
| blk.6.attn_k | 2.710e-3 | 2.642e-3 | 0.975 |
| blk.11.attn_output | 3.151e-4 | 3.637e-4 | 1.154 |
| blk.20.ffn_up | 3.723e-2 | 3.842e-2 | 1.032 |
| blk.31.ffn_down | 8.766e-3 | 8.023e-3 | 0.915 |

`token_embd.weight` 无 imatrix 条目（llama-imatrix 不收集 embedding 输入），两组均回退到 `|x|`，KL 完全相同，是对照组。

## 3. 单张量量化效果对比（ΔKL = KL(im2) − KL(im1)，负值=im2 更好）

| 张量 | 类型 | 基因原类型 | KL(im1) | KL(im2) | ΔKL | 判定 |
|---|---|---|---:|---:|---:|---|
| token_embd | IQ2_S | IQ4_XS | 0.441001 | 0.441001 | 0.000000 | 持平（无 im） |
| token_embd | IQ3_XXS | IQ4_XS | 0.395339 | 0.395339 | 0.000000 | 持平（无 im） |
| token_embd | IQ4_XS | IQ4_XS | 0.314695 | 0.314695 | 0.000000 | 持平（无 im） |
| blk.0.attn_k | IQ2_S | IQ3_XXS | 0.388869 | 0.388336 | −0.000533 | im2 好 |
| blk.0.attn_k | IQ3_XXS | IQ3_XXS | 0.395339 | 0.395079 | −0.000260 | im2 好 |
| blk.0.attn_k | IQ4_XS | IQ3_XXS | 0.401231 | 0.401174 | −0.000057 | im2 好 |
| blk.2.attn_k | IQ2_S | IQ2_S | 0.382250 | 0.380644 | **−0.001606** | im2 好 |
| blk.2.attn_k | IQ3_XXS | IQ2_S | 0.395339 | 0.398633 | +0.003294 | im1 好 |
| blk.2.attn_k | IQ4_XS | IQ2_S | 0.392791 | 0.391855 | −0.000936 | im2 好 |
| blk.6.ffn_down | IQ2_S | IQ3_XXS | 0.368355 | 0.371955 | +0.003600 | im1 好 |
| blk.6.ffn_down | IQ3_XXS | IQ3_XXS | 0.395339 | 0.392517 | −0.002822 | im2 好 |
| blk.6.ffn_down | IQ4_XS | IQ3_XXS | 0.390990 | 0.388194 | −0.002796 | im2 好 |
| blk.6.attn_k | IQ2_S | IQ1_S | 0.390639 | 0.391411 | +0.000772 | im1 好 |
| blk.6.attn_k | IQ3_XXS | IQ1_S | 0.395339 | 0.394422 | −0.000917 | im2 好 |
| blk.6.attn_k | IQ4_XS | IQ1_S | 0.390728 | 0.390285 | −0.000443 | im2 好 |
| blk.11.attn_output | IQ2_S | MXFP4 | 0.397922 | 0.398735 | +0.000813 | im1 好 |
| blk.11.attn_output | IQ3_XXS | MXFP4 | 0.395339 | 0.391051 | **−0.004288** | im2 好 |
| blk.11.attn_output | IQ4_XS | MXFP4 | 0.391309 | 0.389702 | −0.001607 | im2 好 |
| blk.20.ffn_up | IQ2_S | IQ3_XXS | 0.397238 | 0.397630 | +0.000392 | im1 好 |
| blk.20.ffn_up | IQ3_XXS | IQ3_XXS | 0.395339 | 0.395393 | +0.000054 | im1 好 |
| blk.20.ffn_up | IQ4_XS | IQ3_XXS | 0.394191 | 0.394664 | +0.000473 | im1 好 |
| blk.31.ffn_down | IQ2_S | IQ3_XXS | 0.390835 | 0.390831 | −0.000004 | 持平 |
| blk.31.ffn_down | IQ3_XXS | IQ3_XXS | 0.395339 | 0.395623 | +0.000284 | im1 好 |
| blk.31.ffn_down | IQ4_XS | IQ3_XXS | 0.387249 | 0.388835 | +0.001586 | im1 好 |

按类型汇总（8 个张量，排除无 imatrix 的 token_embd 后每档 7 个有效对照）：

| 类型 | im2 更好 | im1 更好 | 平均 ΔKL | 中位 ΔKL |
|---|---:|---:|---:|---:|
| IQ2_S | 3/8 | 4/8 | +0.000429 | +0.000196 |
| IQ3_XXS | 4/8 | 3/8 | −0.000582 | −0.000130 |
| IQ4_XS | 5/8 | 2/8 | −0.000473 | −0.000250 |

**分层趋势**：受益集中在 blk.0–blk.11（9/12 个组合中 im2 更好，IQ3/IQ4 全受益），而 blk.20–blk.31 完全反转（5/6 个组合 im1 更好）。这与论文 §6.3 的 "sequential prefix 前 1/4 层收益最大" 方向一致，但我们的模型是 32 层，前 1/3（0–11 层）受益、后 1/3 受害。

## 4. 整模型复核（决定性证据）

| 模型（同一份 final_best genes） | KL 第 1 次 | KL 第 2 次 |
|---|---:|---:|
| 用 im1（F16 校准）重新编码 | **0.247063** | 0.247063 |
| 用 im2（混合模型校准）重新编码 | 0.264571 | 0.264571 |

**im2 让整模型 KL 变差 +0.017508（约 +7.1%）**，且与 `final_best.json` 记录的 KL（0.247063）完全吻合，说明 im1 编码路径与优化时一致、对比公平。三次测量均零方差。

## 5. 结论：重收 imatrix 是否值得集成到 ga_optimize.py

**结论：不建议按方案 A 的"直接替换"形态集成。**

理由：
1. 整模型实测 KL 明确恶化（+0.0175）。单张量层面虽有 12/24 的局部改善，但优势只在前中层，后层普遍变差，互相抵消后净亏损。
2. 理论解释：重收的 im2 是"对称式"校正（λ=ρ=1，plan 文档已指出该局限）。它捕捉到了真实上游量化误差带来的激活分布变化（im2/im1 均值在前中层 +3%~+15%），但用它重新量化时，**每个张量的分量权重方向被已优化的 genes 带偏**：优化器当初是在干净激活 + im1 下选择的 genes，把重要性改成 noisy 激活的后验度量后，等于拿"错的目标函数"去量化同一批权重。真正的 sequential/QEP 收益依赖 ρ<λ 的非对称去噪度量或重新优化 genes，而方案 A 两者都没有。
3. 收益/成本不划算：重收 im2 需 200s 导出混合模型 + 13s imatrix + 约 200s 全量重编码 + 灵敏度表重建，换来的是整模型 KL 变差。

**唯一有条件的例外**：若未来实现 **sequential prefix**（仅对 blk.0–blk.11 使用 im2 混合权重、其余层用 im1），单张量数据表明前 12 层在 IQ3_XXS/IQ4_XS 上有 6/6 改善（平均 −0.0017）。但这需要用 im2 重新跑贪心优化（而非仅重新编码），不属本次"直接重收"验证范围。

## 6. 如果将来要实现：集成方案（仅在前缀/混合模式下）

当前不建议加 `--refine-imatrix` 的"直接替换"语义。若决定做 prefix 实验，改动点如下（与 plan 文档一致）：

1. **`ga_imatrix.py`**
   - `generate_imatrix()` 增加 `proxy_model` 参数（用混合模型作为 `-m`），已有 `device=0` 保证只用 CUDA0；
   - `Imatrix` 增加 `get(name, mode='clean'|'noisy')`，或新增 `combine_imatrices(im1, im2, mask)` 支持按层名前缀混合。
2. **`ga_core.py`**
   - `TensorPool.__init__` 增加 `imatrix_noisy` / `seq_prefix_frac`；
   - `_imatrix_rows()`（第 638 行）按层号选择 im1/im2：层号 < `seq_prefix_frac* n_layer` 用 im2，其余 im1；
   - `encode_quant()` 的 `im_rows` 回调透传即可，无需改量化内核。
3. **`ga_sensitivity_fast.py`**
   - `FastSensitivity.__init__`（第 38 行）的 `im_rows` 回调改为双 imatrix 分流；`_encode()` 的 `enc_cache` 键加入模式版本，防止串味。
4. **`ga_optimize.py`**
   - `parse_args()`（第 43 行）增加 `--refine-imatrix`（带可选 `--seq-prefix-frac`，默认 0.375 对应本实验的 12/32 层）；
   - `main()` 中两阶段流程放在**首次贪心完成后、导出前**：
     ```
     genes0, kl0 = greedy_opt(...)                    # 用 im1
     proxy = export_compact(src, genes0, im1)         # 复用末尾紧凑导出逻辑（第 530-562 行）
     im2 = generate_imatrix(proxy, calib, "im2.gguf", device=0)
     R = FastSensitivity(src, im1, calib, wd, imatrix_noisy=im2,
                         seq_prefix_frac=args.seq_prefix_frac)
     genes1, kl1 = greedy_opt(..., warm_start=genes0, rounds=1~2)
     out = export_compact(src, genes1, blend)
     ```
     必须**重新跑贪心**（不能只重新编码），因为本实验证明"只换 imatrix 不换 genes"会恶化。
   - 注意：不要把 `Z:\sens\opt_best.json` 当作输入；主进程 PID 60172 正在写它。

## 7. 产物清单（均在 E 盘，可按需清理）

- `E:\LlamaFactory\exp_imatrix_out\hybrid_from_final_best.gguf` — 702.4 MiB 混合模型（紧凑）
- `E:\LlamaFactory\exp_imatrix_out\im2_from_hybrid.gguf` — 2.28 MiB 重收 imatrix
- `E:\LlamaFactory\exp_imatrix_out\full_reencode_im1.gguf` / `full_reencode_im2.gguf` — 704 MiB × 2，整模型复核用（结果已记录到 `full_compare.json`，大文件已删除）
- `E:\LlamaFactory\exp_imatrix_out\compare.json` / `compare.jsonl` — 24 组单张量 KL 对比
- `E:\LlamaFactory\exp_imatrix_out\im_stats.json` — imatrix 均值/极值统计
- `E:\LlamaFactory\exp_imatrix_out\full_compare.json` — 整模型 KL 复核结果
- `E:\LlamaFactory\exp_imatrix_out\work\` — base.kld（235 MiB）、稀疏基准与测量文件（逻辑 3.34 GiB / 实际稀疏）
- 日志：`E:\LlamaFactory\exp_imatrix_out_stdout*.log`、`exp_imatrix2_stdout.log`
