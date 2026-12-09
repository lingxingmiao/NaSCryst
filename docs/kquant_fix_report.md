# NaSCryst K-quant 混合档编码器修复报告

日期：2026-12-09  
工作目录：`E:\LlamaFactory\kquant_fix\`  
模型：`C:\Users\FengMang\Downloads\Hy-MT3-1.8B.f16.gguf`（F16，32 层，n_embd=2048，n_head=16，n_head_kv=4，无 `output.weight` = tied embeddings）  
imatrix：`Z:\sens\imatrix.gguf`（只读，224 个条目，单 count）  
KL 基准：`Z:\sens\base.kld`（只读，n_ctx=512，vocab=120818，chunks=4）  
校准语料：`I:\hymt3_imatrix\hymt3_calib_4MiB.txt`

## 1. 结论（TL;DR）

1. **llama.cpp 的 K-quant“档位”只是默认类型**。官方 `llama-quantize model.gguf out.gguf Q2_K` 的实际张量类型由 `llama_tensor_get_type_impl()` 按 `tensor_category` + 层号 + `n_gqa` 决定，所以 Q2_K 文件里混有 Q3_K/Q4_K/Q6_K。
2. 已实现 `ga_kquant.py`：`kquant_type_for()` 移植官方选档规则；`kquant_encode()` 通过 **ctypes 直调 `ggml-base.dll!ggml_quantize_chunk`**，与官方 `llama-quantize` **逐字节 100% 一致**（带/不带 imatrix 均验证）。
3. 已修改 `ga_core.py`：新加 `actual_type_for()` 并在 `encode_quant()`、`compute_layout()`、`_store()`、`set_type()` 等处统一使用实际类型，保证“选档 → 编码 → 字节数 → GGUF type 字段”一致。
4. **实测验证**：用新代码生成全 Q2_K 混合档 GGUF（354 个张量），与官方 `llama-quantize --imatrix ... Q2_K` 的文件 **全部 354 个张量逐字节一致（neq=0）**；KL = **0.562434**，与官方参考值 **0.562434 完全相同**（旧朴素编码为 11.165913）。
5. 可用于 `--no-iq` 优化：见第 6 节。

## 2. llama.cpp 混合档分配规则（源码位置 + 逻辑）

### 2.1 类型选择入口

`E:\LlamaFactory\llama.cpp\src\llama-quant.cpp`：

| 函数 | 行号 | 作用 |
|---|---|---|
| `tensor_get_category()` | ~110-151 | 张量名 → `tensor_category`（OUTPUT / TOKEN_EMBD / ATTENTION_QKV / ATTENTION_V / ATTENTION_K / ATTENTION_Q / ATTENTION_OUTPUT / FFN_UP / FFN_GATE / FFN_DOWN / OTHER） |
| `category_is_attn_v()` | ~154-157 | ATTENTION_V / ATTENTION_QKV / ATTENTION_KV_B 都算 “attn_v 类” |
| `tensor_type_fallback()` | ~374-410 | 行长不能被块大小整除时降级（Q2_K/Q3_K→Q4_0；Q4_K→Q5_0；Q5_K→Q5_1；Q6_K→Q8_0；不行再 F16） |
| `llama_tensor_get_type_impl()` | ~414-675 | **核心混合档规则** |
| `llama_tensor_get_type()` | ~678-715 | 先 manual `--tensor-type` 覆盖，再标准混合逻辑；`--pure` 可关掉混合 |

### 2.2 K-quant 混合档具体规则（移植到 `kquant_type_for()`）

- **OUTPUT，或 tied embeddings 时的 TOKEN_EMBD** → `Q6_K`（IQ 档是 Q5_K；FALCON / 行长不整除 → Q8_0）。  
  本模型无 `output.weight`，故 `token_embd.weight` = **Q6_K**。
- **独立 TOKEN_EMBD（无 tied）** → 保持默认档。
- **attn_v 类**（含 `attn_v.weight` / `attn_qkv.weight` / `attn_kv_b.weight`）：
  - Q2_K 档：`n_gqa >= 4 ? Q4_K : Q3_K`。本模型 `n_gqa = 16/4 = 4` → **Q4_K**。
  - Q3_K_M：`i < 2 ? Q5_K : Q4_K`；Q3_K_L：Q5_K；Q4_K_M / Q5_K_M：`use_more_bits(i,n)` 时 Q6_K；Q4_K_S：`i<4` 时 Q5_K。
  - 70B 特殊：Q3_K/Q4_K 提升为 Q5_K；8-expert 模型强制 Q8_0。
- **FFN_DOWN**：
  - Q2_K / Q2_K_S → **Q3_K**。
  - Q3_K_M：`i<n/16 ? Q5_K : (非FALCON或use_more_bits ? Q4_K : Q3_K)`。
  - Q3_K_L：非 FALCON → Q5_K；Q4_K_M：FALCON 特判，其余 `use_more_bits(i,n)` → Q6_K；Q5_K_M 同理。
  - Q4_K_S：非 FALCON 且 `i<n/8` → Q5_K。
- **ATTENTION_OUTPUT**：Q2_K → **Q3_K**；Q3_K_M → Q4_K；Q3_K_L → Q5_K。
- **ATTENTION_K / ATTENTION_Q**：K-quant 档保持默认（Q2_K 档即 Q2_K）。
- **FFN_GATE / FFN_UP / OTHER**：K-quant 档保持默认。
- `use_more_bits(i,n) = i<n/8 || i>=7n/8 || (i-n/8)%3==2`。

### 2.3 本模型（Q2_K 档）实际类型分布

官方文件统计：`{'F32':129, 'Q2_K':128, 'Q3_K':64, 'Q4_K':32, 'Q6_K':1}`

| 张量 | 实际类型 | 原因 |
|---|---|---|
| `token_embd.weight` | Q6_K | tied embeddings（无 output.weight） |
| `blk.*.attn_v.weight` (32) | Q4_K | n_gqa=4 |
| `blk.*.ffn_down.weight` (32) | Q3_K | Q2_K 档固定提升 |
| `blk.*.attn_output.weight` (32) | Q3_K | Q2_K 档固定提升 |
| `blk.*.attn_k/q.weight`, `ffn_gate/up.weight` (128) | Q2_K | 默认档 |
| 其余 129 个（norm 等） | F32 | `tensor_allows_quantization()` 排除（只量化 2D/3D 且名字以 `weight` 结尾，排除 `_norm.weight` 等） |

## 3. 实现的文件 / 函数

### 3.1 新建 `ga_kquant.py`（已同步到两目录）

- `kquant_type_for(tname, target_tier, shape=None, model_info=None) -> str`  
  移植 `llama_tensor_get_type_impl` 的 K-quant 分支，返回实际类型名（如 `"Q3_K"`）。
- `model_info_from_slots(slots) -> dict`  
  从 TensorSlot 列表推断 `n_layers / n_gqa / n_expert / tied_embeddings / arch`。
- `kquant_fallback(qt, n_per_row)`  
  对应 `tensor_type_fallback()`。
- `kquant_encode(f32, tname, target_tier, qt_actual, im_rows=None) -> bytes`  
  优先 ctypes 调用 `ggml-base.dll!ggml_quantize_chunk`（**100% 官方字节**），DLL 不可用时回退到原 GPU 内核（Q3_K/Q6_K 100%，Q2_K/Q4_K 约 90%，见 4.2）。
- `c_quantizer_available()`：探测 C 量化器是否可用。

DLL 路径：`E:\LlamaFactory\llama.cpp\build-v100\bin\ggml-base.dll`（**注意：`ggml_quantize_chunk` 导出在 `ggml-base.dll`，不在 `ggml.dll`**）。调用前需 `os.add_dll_directory(bin_dir)`；签名：

```c
size_t ggml_quantize_chunk(int type, const float* src, void* dst,
                           int64_t start, int64_t nrow, int64_t n_per_row,
                           const float* imatrix);
```

### 3.2 修改 `ga_core.py`（已同步到两目录）

- 新增 `KQUANT_TIERS_NAMES` 与 `actual_type_for(slot, tname)`：把目标档位翻译成实际类型，非量化张量（norm 等）保持源类型。
- `TensorSlot` 新增模型级字段：`n_layers / n_gqa / n_expert / tied_embeddings / arch`；`build_slots()` 用 `model_info_from_slots()` 统一填入。
- `encode_quant()`：若 `tname` 是 K-quant 档位，改用 `KQ.kquant_encode(f32, slot.name, tname, actual, im_rows)`；其他类型路径不变。
- 同步修正所有“按类型算字节数/写 type 字段”的位置，使其使用实际类型：
  `TensorPool._quantize_and_fetch()`、`_quantize_one()`、`_store()`、`Assembler.compute_layout()`、`Assembler.set_type()`。
  这样 GA 框架里“基因 = 目标档位”的语义不变，但落盘字节和 GGUF type 字段都是官方混合档的实际值。

### 3.3 辅助验证脚本（`E:\LlamaFactory\kquant_fix\`）

`verify_bytes.py`、`verify_ga_kquant.py`、`verify_ga_core_integration.py`、`verify_imatrix.py`、`verify_all_tensors.py`、`build_our_q2k.py`。

## 4. 字节一致性验证结果

### 4.1 与官方 `llama-quantize --imatrix`（同一构建、同一 imatrix）

参考文件：`E:\LlamaFactory\kquant_fix\official_q2_k_im.gguf`，由

```
llama-quantize --imatrix Z:\sens\imatrix.gguf Hy-MT3-1.8B.f16.gguf official_q2_k_im.gguf Q2_K 8
```

生成（KL 实测 0.562434，与 preset-kl-table 的官方值一致）。

| 张量 | 实际类型 | 字节一致率 | 差异字节 |
|---|---|---:|---:|
| token_embd.weight | Q6_K | **100.00%** | 0 |
| blk.0.attn_k.weight | Q2_K | **100.00%** | 0 |
| blk.0.attn_q.weight | Q2_K | **100.00%** | 0 |
| blk.0.attn_v.weight | Q4_K | **100.00%** | 0 |
| blk.0.attn_output.weight | Q3_K | **100.00%** | 0 |
| blk.0.ffn_down.weight | Q3_K | **100.00%** | 0 |
| blk.0.ffn_gate.weight | Q2_K | **100.00%** | 0 |
| blk.1.ffn_down.weight | Q3_K | **100.00%** | 0 |
| blk.2.attn_v.weight | Q4_K | **100.00%** | 0 |

**全模型**：`build_our_q2k.py` 生成的 `our_q2k_mixed.gguf` 与官方文件 **354/354 个张量逐字节一致（neq=0）**。

文件级 SHA256 不同，原因仅是头部元数据：我们的 `general.file_type=1`（源 F16 值），官方为 `10`（Q2_K）；官方多 4 个 `mradermacher/llama` 元数据键；数据区起点相差 224 字节对齐。张量类型、张量字节完全一致。

### 4.2 与第三方 mradermacher Q2_K 文件（不带 imatrix）

参考：`C:\Users\FengMang\Downloads\Hy-MT3-1.8B.Q2_K.gguf`（由第三方工具生成，非本机 llama-quantize）。

- Q3_K（64 个张量）、Q6_K（1 个）：**100% 逐字节一致**。
- Q2_K（128 个）、Q4_K（32 个）：约 86–91% 字节一致；全模型仅 2 个 Q4_K 张量各有 3/17 字节差异（其余 0）。
- 原因：旧 GPU 内核（`gguf_quant_kern.py`）的浮点舍入与 MSVC 不同；本模块已优先使用 C 量化器规避。

### 4.3 踩坑记录（供后续参考）

- 早期验证脚本把 `f32` 以 1D `(N,)` 传入 `kquant_encode`，被 reshape 成 `(N/256, 256)`，导致 `im_rows` 回调拿到的 `n_per_row=256` 与 imatrix 的 2048 不匹配，被判为“无 imatrix”，字节一致率假性降到 ~50–70%。按真实 2D `(nrows, n_per_row)` 传入后恢复 100%。
- `ggml_quantize_chunk` 的 `imatrix` 参数是 **每个张量一份 `n_per_row` 长度的数组**（不是按行铺开）；`ga_imatrix.get()` 的 `sums/counts` 归一化与 `quantize.cpp:load_imatrix()` 一致；`kquant_encode` 里按行 tile 只为兼容 `im_rows` 回调签名，C 端只读前 `n_per_row` 个值。

## 5. 实测 KL 对比

统一命令（与 lead / preset-kl-table 完全一致）：

```
llama-perplexity -m <model.gguf> -f I:\hymt3_imatrix\hymt3_calib_4MiB.txt \
  -c 512 --chunks 4 -ngl 99 --device CUDA0 \
  --kl-divergence --kl-divergence-base Z:\sens\base.kld
```

| 模型 | 体积 | Mean KLD |
|---|---:|---:|
| 官方 `llama-quantize --imatrix ... Q2_K` | 741.47 MiB | **0.562434** |
| 我们 `our_q2k_mixed.gguf`（新编码器 + imatrix） | 741.47 MiB | **0.562434** |
| 旧朴素纯 Q2_K 编码（lead 实测） | — | 11.165913（灾难） |

KL 日志：`E:\LlamaFactory\kquant_fix\kl_our.log`。  
由于 354 个张量逐字节与官方一致，KL 相同是必然结果。

## 6. 是否可用于 `--no-iq` 优化

**可以，且是必要前提。**

- `--no-iq` 类优化（只用 Q 系列、禁用 IQ 系列）依赖“给定目标档位，能正确产出与官方同构的混合档模型”。修复前，NaSCryst 把 Q2_K 档当纯 Q2_K 编码，KL 11.16，完全不可用；修复后 Q2_K 档模型 KL 0.562434，与官方一致。
- 接口层面：`ga_core.actual_type_for(slot, tname)` 已统一所有落盘路径，`encode_quant()` 对 K-quant 档位自动走官方 C 量化器。因此 `--no-iq` 搜索空间里的 Q2_K~Q6_K 候选都是“官方正确混合档”，可直接参与 GA。
- 注意：K-quant 混合档下，**基因名 = 目标档位**（如 `Q2_K`），但单个张量的实际类型可能更高（Q6_K/Q4_K/Q3_K）。文件大小、KL 评估、tensor info 都已按实际类型处理；不要在别处假设 `type_of(gene)` 就是落盘类型。
- 性能：直调 C 量化器比 GPU 内核慢（token_embd Q6_K 约 23 s，全模型约 6 min），但换来 100% 正确性；GA 有 `TensorPool` 缓存，同一 (张量, 档位) 只算一次。若需提速，可在池预热时用原 GPU 内核做粗筛，最终落盘前用 C 量化器重算。

## 7. 约束遵守

- 未终止任何 python 进程（后台预训练任务保持运行）。
- 只用了 CUDA0（`CUDA_VISIBLE_DEVICES=0` / `--device CUDA0`）。
- 所有临时文件/模型写在 `E:\LlamaFactory\kquant_fix\`（E 盘），未使用 Z 盘空间；`Z:\sens\*` 只读。
- 未覆盖 `Z:\sens` 下任何文件。
