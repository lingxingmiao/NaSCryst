# QEP 论文 → NaSCryst 实现方案（研究子代理报告）

论文：Arai & Ichikawa, *Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization*, NeurIPS 2025, arXiv:2504.09629
证据来源：
- 论文正文：https://proceedings.neurips.cc/paper_files/paper/2025/file/df2034a516cbd617a96492cc476276c9-Paper-Conference.pdf （本地副本 E:\LlamaFactory\qep_paper.pdf / .txt）
- 会议 slides：https://neurips.cc/media/neurips-2025/Slides/117304_MX9FETs.pdf
- 官方代码：https://github.com/FujitsuResearch/qep （本地副本 E:\LlamaFactory\qep_gptq.py, qep_llama.py）

---

## 1. 论文核心方法（准确公式与机制）

### 1.1 问题：逐层独立优化的误差累积
传统 layer-wise PTQ（论文 Eq.1）对第 l 层（指单个线性层，不是 Transformer block）解：
```
min_{Ŵ_l ∈ Q} || W_l X_l − Ŵ_l X_l ||_F^2
```
两边用**同一个**全精度输入 X_l，因此只优化"单层重建误差"，完全不感知上游层已经量化引入的误差。

论文 §4 用 Llama-2-7B 做实验：只量化前 10 个 Transformer block，测量第 m 个 block 输出与全精度输出的 ||f_m(X) − f̂_m(X)||_F²（Eq.2）。结果（Figure 2）：
- 量化区内部误差**近似指数增长**；
- 误差在后续全精度层中**继续放大**。

理论解释 Appendix B.2 Prop B.2：若激活 σ_l 是 γ_l-Lipschitz、σ_l(0)=0，令 G_{L−1}=∏γ_l‖W_l‖，r=max‖E_k‖/‖W_k‖，则
```
‖Δ_L‖ ≤ ((1+r)^{L−1} − 1) · G_{L−1} · ‖X‖        （Eq.7）
```
即误差随深度按 (1+r)^L 增长。这正是 NaSCryst 里"单张量 ΔKL 不能线性叠加、背包解 KL=11.3"的根源。

### 1.2 QEP 的重构目标（Eq.3）
量化后的层实际吃的是**量化激活** X̂_l，所以正确目标应是：
```
min_{Ŵ_l ∈ Q} || W_l X_l − Ŵ_l X̂_l ||_F^2          （Eq.3）
```
其中 X_l 是全精度前向在该层的输入，X̂_l 是量化模型前向在同一层的输入。注意此时即使 W_l ∈ Q，最优解一般也 **≠ W_l**，因为要补偿 Δ_l := X_l − X̂_l。

### 1.3 权重解析校正（Prop 5.1, Eq.4/5）—— 论文最核心可落地部分
把离散域放松到连续域，利用 W_l X_l = W_l X̂_l + W_l Δ_l：
```
|| (W_l − Ŵ_l) X̂_l + W_l Δ_l ||_F^2
```
令梯度为 0，Ĥ_l := X̂_l X̂_l^T（量化激活的经验 Hessian），得闭式解：
```
W*_l = W_l + W_l Δ_l X̂_l^T Ĥ_l^{−1}                （Eq.4）
```
再把离散量化目标写成与 Eq.1 同构的形式（Eq.5）：
```
min_{Ŵ_l ∈ Q} || W*_l X̂_l − Ŵ_l X̂_l ||_F^2
```
**意义**：无需改动任何既有 PTQ 算法（RTN/GPTQ/AWQ/QuIP），只要先把权重替换为校正后的 W*_l，再走原来的量化流程即可；计算 Hessian 逆的代价与原来完全相同，额外开销只是 Δ_l X̂_l^T 的累加。数值上给 Ĥ_l 加 λI 阻尼（论文 Appendix B 明确允许）。

### 1.4 传播强度 α_l（Eq.6，工程上很重要）
```
W*_l(α_l) = W_l + α_l · W_l Δ_l X̂_l^T Ĥ_l^{−1}     （Eq.6）
```
- α=1：完全校正；α=0：退回原方法；
- 论文默认 α=0.5；Llama-2-70B 的 MLP down_proj 设 α=0（大 MLP 块容易过拟合且校正项计算贵）；论文称选择性置 0 可减少约 1/3~1/2 校正时间；
- Prop 5.3：α 等价于正则化参数 λ 从 +∞→0；Prop 5.4/Thm 5.2：输出误差随 α→1 单调下降、QEP 误差上界不超过 BASE。

### 1.5 官方代码怎么实现（已下载核对）
- `src/gptq.py` `Helper.add_batch_qep(inp, inp_true)`：`delta = inp_true − inp`，累计 `H = X̂X̂ᵀ` 与 `H_delta = Δ X̂ᵀ`（带 2/nsamples 归一化）；
- `Helper.run_weight_correct(layer, percdamp, perccorr)`：`H += damp*I; Hinv = cholesky_inverse(cholesky(H)); W += (W @ H_delta @ Hinv) * perccorr`，然后交给原量化器；
- `src/llama.py` L76-153：每个 Transformer block 同时跑 `layer`（量化路径）与 `layer_true = copy.deepcopy(layers[i])`（FP 影子模型），用 forward hook 抓两条路径在同一层的输入；perccorr 默认 0.5；`mlp.down_proj` 不做校正。
- 校准：128 段 × 2048 tokens 的 C4；论文 Table 3（单卡 V100）：QEP+RTN 7B 10.9 min / 13B 19.6 min / 70B 1.7 h（对比 GPTQ 14.9m / 26.4m / 2.9h）；共用同一校准集做校正和量化可省约 1/2~1/3 预处理。

---

## 2. NaSCryst 现状与 GAP（基于四个代码文件）

| 文件 | 关键函数 | 现状 |
|---|---|---|
| `ga_optimize.py` (E:\LlamaFactory\FengMang\ 与 C:\Users\FengMang\NaSCryst\ 两份同步) | `build_sensitivity()` L81、`load_candidates()` L133、`assemble_config()` L150、`main()` L171、内部 `_BytesPool.get()` L536 | 单张量 ΔKL 表；贪心批量试改、只接受实测改善；导出时**重新编码**（L552-556），任何编码侧改动必须同步到这里，否则导出文件 KL 与优化记录不一致 |
| `ga_core.py` | `encode_quant()` L376、`TensorPool._quantize_one()` L576 / `_encode_one()` L647、`Assembler` L865、`SparseAssembler.prepare()` L1491、`KLEvaluator` L994 | 量化入口是 `encode_quant(slot, tname, qt, f32, im_rows)`；`f32` 来自 `_f32()`；GGUF 拼装和 KL 评估完全黑盒，与权重内容无关 |
| `ga_sensitivity_fast.py` | `FastSensitivity.__init__()` L38、`_f32()` L80、`_encode()` L99（含 `enc_cache`）、`build_base()` L112、`measure()` L165 | 稀疏原位改单张量；`(name, type) -> bytes` 缓存；基准文件由同一套 `_encode` 生成 |
| `ga_imatrix.py` | `generate_imatrix()` L57、`Imatrix` L84 / `get()` L163 | 只有 **per-column 二阶矩** `in_sum2/counts`（≈ diag(X Xᵀ)），**没有**交叉协方差 ΔX̂ᵀ，也拿不到 X_l 与 X̂_l |

**关键 GAP**：QEP 需要 `Δ_l X̂_l^T` 与 `Ĥ_l = X̂_l X̂_l^T`；现有 imatrix 只有对角、且来自 FP 模型；现有 sensitivity.json 是"单改一张量"的 ΔKL，无法推导跨层传播。必须新增激活统计采集，或者在 imatrix 对角层面做近似（见 §3.1）。

另一个结构差异：QEP 天生是**顺序、依赖前缀配置**的（Δ_l 来自已定的上游类型）；NaSCryst 的贪心在全模型范围内反复改类型，校正项会"过期"。处理策略见 §3.3。

---

## 3. 三档落地方案（推荐先做 A，再决定是否做 B/C）

### 方案 A（MVP，零 llama.cpp 改动，对角近似 QEP）—— 强烈推荐先做
利用 `llama-imatrix` 对任意 GGUF 都能跑，且它累计的正是 MUL_MAT 输入元素的平方和（≈ diag(E[XXᵀ])）：
1. 用 F16 原模型 + 同一 calib 跑一次 imatrix → `im_fp.gguf`，得 `h^FP_j = Σ X_j²`；
2. 用优化基准模型 `opt_base.gguf`（base_type 量化）跑一次 imatrix → `im_q.gguf`，得 `h^Q_j = Σ X̂_j²`；
3. 一阶近似（小误差）：`c_j = E[(X_j−X̂_j)X̂_j] ≈ (h^FP_j − h^Q_j)/2`，`ĥ_j ≈ h^Q_j`；
4. 对角 QEP 校正退化为**逐列缩放**：
```
W*_l[:, j] = W_l[:, j] · (1 + α_l · c_j / (h^Q_j + λ))
```
这正好能复用 NaSCryst 现有的 per-column imatrix 数据结构与 `im_rows` 回调，无需 d×d 矩阵、无需改 llama.cpp。注意它是论文 Eq.4 的对角近似（忽略通道间交叉项），但保留了"补偿上游累积误差"的核心机制，且 α 可调、可消融验证。

输入/输出：
- 输入：`--imatrix-fp`、`--imatrix-quant`（或一个 `qep_stats.npz`）、`--qep-alpha`（默认 0.5）、`--qep-lambda`（默认 1e-6 相对量级）
- 输出：新的 `sensitivity_qep.json` + 混合精度 GGUF；`qep_stats.npz` 缓存

### 方案 B（完整 QEP，需改 llama.cpp 推理工具）
给 `llama-imatrix` 或自建工具加双路 hook：同一批 token 同时跑 F16 模型和参考量化模型，在每个线性层同时抓 `X_l` 与 `X̂_l`，累计 `Ĥ_l = X̂_l X̂_lᵀ`、`C_l = (X_l−X̂_l)X̂_lᵀ`（float32 d×d，d=4096 时 64 MB/层，可按层存盘），校正时：
```
W*_l = W_l + α_l · (W_l @ C_l @ inv(Ĥ_l + λI))
```
用 Cholesky 求逆（与官方 `run_weight_correct` 一致）。宽 MLP 层（down_proj）按论文建议设 α=0 省时防过拟合。

### 方案 C（迭代刷新，解决"校正过期"）
QEP 校正依赖已量化的前缀；贪心Accepted 改动后前缀变了：
1. 用当前 `genes` 组装参考 GGUF；
2. 重新采集一次 Δ 统计（A 或 B）→ 新校正权重；
3. 重建 sensitivity_qep.json、再跑一轮贪心；
4. 重复 2~3 次或直到 KL 不再下降。
每轮外层成本 = 1 次统计采集 + 1 次灵敏度重建 + 1 次贪心；实测 KL 始终是接受准则，不会因近似而变差。

---

## 4. 文件与函数级改动清单（两份仓库同步：E:\LlamaFactory\FengMang\ 与 C:\Users\FengMang\NaSCryst\）

### 4.1 新增 `ga_qep.py`（核心，两个目录各放一份）
```
class QepStats:
    load(path)                      # npz: h_fp[n], h_q[n], count, alpha_map
    column_gain(name, alpha, lam)   # 1 + alpha*(h_fp-h_q)/2/(h_q+lam)
    full_correction(name, W, alpha, lam)   # 可选：W + alpha*W@C@inv(H+lamI)
    correct(name, f32, alpha, mode='diag'|'full') -> np.ndarray
def collect_stats_imatrix(src_f16, ref_gguf, calib, imatrix_exe, workdir, chunks, log):
    # 调 ga_imatrix.generate_imatrix 两次 -> im_fp.gguf / im_q.gguf -> qep_stats.npz
def refresh_stats(...)              # 方案 C 用
```
`correct()` 边界：只改可量化层；`h_q≈0` 时 gain=1；对 `F16/BF16` 源类型张量按需求选择是否跳过（建议跳过 norm/F32，避免把"F16 基准 KL=0"语义弄乱；候选类型全部走校正）。

### 4.2 `ga_core.py`
- `encode_quant()` L376：**保持纯函数不变**（大量调用点）；校正放在调用方，保证语义清晰。
- `TensorPool.__init__()` L465 增 `qep=None, alpha=0.5`；`_encode_one()` L647 在调用 `encode_quant` 前 `f32 = qep.correct(slot.name, f32, alpha_of(slot.name))`；`_quantize_and_fetch()` L525 同样处理。
- 新增 `QepStats` 的导入与文档注释；`Assembler`/`SparseAssembler`/`KLEvaluator` **不改**。

### 4.3 `ga_sensitivity_fast.py`
- `FastSensitivity.__init__()` L38 增 `qep_stats=None, qep_alpha=0.5, qep_mode='off'`；
- `_encode()` L99：cache key 改为 `(name, tname, qep_version)`；在 `x = self._f32(s)` 之后、`C.encode_quant` 之前插入 `x = self.qep.correct(name, x, alpha)`；
- `build_base()` L112 / `measure()` L165 无需改逻辑（都走 `_encode`），但基准文件名建议带 qep 标记（`fast_base_qep.gguf`）避免与无 QEP 基准混用；
- `sensitivity.json` 文件名建议 `sensitivity_qep.json`（由 `build_sensitivity` 决定）。

### 4.4 `ga_optimize.py`
- `parse_args()` L43 新增：`--qep-stats`、`--qep-alpha`（0.5）、`--qep-mode off|diag|full`、`--qep-lambda`、`--qep-refresh N`（0=关闭）；
- `main()` L171：
  - 构造 `FastSensitivity(..., qep_stats=..., qep_alpha=...)`；
  - 基准 `opt_base.gguf` 用带校正的编码生成；
  - `build_sensitivity()` L81 用 `sensitivity_qep.json`（QEP 开时必须重建，旧表单改 ΔKL 已失效）；
  - `_BytesPool.get()` L544-556（最终紧凑导出）：**必须**同样 `f32 = qep.correct(...)` 再 `C.encode_quant`，否则导出模型与实测 KL 不符；
  - 方案 C 的外层循环：每 `--qep-refresh` 个 accepted 改动后 `collect_stats_imatrix()` → 更新 qep stats → 重建灵敏度表 → 下一轮贪心；
  - 最终 `R.ev.eval_one(out)` 复验保留。
- 贪心循环 L296-408 **不需改**：它本来就"实测 KL 才接受"，QEP 只是改变候选 GGUF 的权重字节内容。

### 4.5 `ga_imatrix.py`
- 方案 A 直接复用 `generate_imatrix()` 两次（F16 与 ref GGUF），无需改代码；
- 方案 B 新增 `generate_qep_stats()`，把 `<name>.dx_sum` / `<name>.counts_q` 写进 GGUF 或 npz，扩展 `Imatrix._init_gguf` / `get()` 读取；
- 保持 `get()` 里 `sums/counts` 语义不变，避免影响 IQ 量化器。

### 4.6 不涉及
`ga_sparse.py`（`write_at`/`real_size`）、`ga_iq*.py`、 GGUF 读写格式：QEP 只改写进去的 float32 权重值，文件格式完全不变。

---

## 5. 伪代码（可直接照此实现）

```python
# ===== ga_qep.py（新文件）=====
class QepStats:
    def __init__(self, path, mode="diag", alpha=0.5, lam_rel=1e-6):
        d = np.load(path)
        self.h_fp, self.h_q = d["h_fp"], d["h_q"]      # per-column 二阶矩
        self.C, self.H = d.get("C"), d.get("H")        # full 模式才有
        self.mode, self.alpha, self.lam_rel = mode, alpha, lam_rel

    def correct(self, name, f32, alpha=None):
        a = self.alpha if alpha is None else alpha
        if a <= 0 or name not in self.h_fp:
            return f32
        if self.mode == "diag":
            h = self.h_q[name].astype(np.float64)
            lam = self.lam_rel * max(float(h.mean()), 1.0)
            c = 0.5 * (self.h_fp[name].astype(np.float64) - h)   # ≈ E[ΔX̂]
            gain = 1.0 + a * c / (h + lam)
            return (f32.astype(np.float64) * gain).astype(np.float32)
        else:  # full
            H = self.H[name] + self.lam_rel*np.eye(H.shape[0])
            Hinv = np.linalg.cholesky(np.linalg.cholesky(H).T)  # 数值稳定写法同官方
            return (f32 + a * (f32 @ self.C[name] @ Hinv)).astype(np.float32)

def collect_stats_imatrix(src_f16, ref_gguf, calib, imatrix_exe, wd, chunks, log):
    im_fp = ga_imatrix.generate_imatrix(src_f16, calib, wd/"im_fp.gguf",
                                        imatrix_exe, chunks=chunks, log=log)
    im_q  = ga_imatrix.generate_imatrix(ref_gguf, calib, wd/"im_q.gguf",
                                        imatrix_exe, chunks=chunks, log=log)
    A, B = ga_imatrix.Imatrix(im_fp), ga_imatrix.Imatrix(im_q)
    out = {}
    for name in A.entries:
        if name in B.entries:
            out[name] = (A.get(name), B.get(name))   # h_fp, h_q（同 calib、同 counts）
    np.savez(wd/"qep_stats.npz", **{f"{n}": np.vstack(v) for n,v in out.items()})
    return wd/"qep_stats.npz"

# ===== ga_sensitivity_fast.py :: FastSensitivity._encode（改后）=====
def _encode(self, name, tname):
    key = (name, tname, self.qep_version)
    if key in self.enc_cache:
        return self.enc_cache[key]
    s = self.by_name[name]
    qt = C.type_of(tname)
    if s.nbytes_for(qt) <= 0:
        return None
    x = self._f32(s)
    if self.qep is not None:                      # ← QEP 插入点
        x = self.qep.correct(name, x, self.alpha_of(name))
    data = C.encode_quant(s, tname, qt, x, im_rows=self.im_rows)
    self.enc_cache[key] = data
    return data

# ===== ga_optimize.py :: _BytesPool.get（改后，导出必须与测量一致）=====
def get(self, name, tname):
    k = (name, tname)
    if k not in self.cache:
        sl = self.R.by_name[name]
        if not sl.quantizable:
            self.cache[k] = bytes(self._mm[sl.src_off:sl.src_off+sl.src_nbytes])
        else:
            x = self.R._f32(sl)
            if self.R.qep is not None:            # ← 与 FastSensitivity._encode 完全一致
                x = self.R.qep.correct(name, x)
            self.cache[k] = C.encode_quant(sl, tname, C.type_of(tname), x,
                                           im_rows=self.R.im_rows)
    return self.cache[k]

# ===== 方案 C 外层循环（ga_optimize.main 内）=====
genes = dict(R.base_genes)
for outer in range(args.qep_rounds):
    if outer > 0:
        assemble_config(R, asm, genes, a.src, ref_gguf)          # 当前配置
        qep_path = collect_stats_imatrix(a.src, ref_gguf, a.calib, ...)
        R.qep = QepStats(qep_path, mode=args.qep_mode, alpha=args.qep_alpha)
        R.enc_cache.clear()
        sf = build_sensitivity(R, wd, no_rebuild=False)          # 重建灵敏度表
    run_greedy_rounds(R, genes, sf, args.rounds)                 # 现有 L296-408 原样复用
    if converged: break
```

**验证顺序（很重要）**：
1. 先跑 `--qep-mode off` 得到基线 KL 与 genes；
2. 用同一 calib 采集 qep_stats，检查 `c_j` 符号/量级（`c/(h+λ)` 应远小于 1，典型 1e-3~1e-1）；
3. 跑 α=0（应严格复现基线）、α=0.25/0.5/1.0 各跑一次灵敏度重建 + 贪心，对比 KL；
4. 导出文件必须做 `eval_one(out)` 复验与优化记录一致（现有代码已有该检查）；
5. MLP down_proj 可单独设 α=0 做消融（论文做法）。

---

## 6. 计算成本估算（本机 1.8B / V100 环境）

- 现有灵敏度表：约 200 张量 × 15 类型 × ~7 s ≈ **4~6 小时**（代码注释与 ETA 逻辑）；这是主要成本，QEP 需要为每种 α/校正版本重建一次（可通过只在 α 定稿后重建一次来控制）。
- KL 单次评估 ~2.18 s（ga_core.py 文件头注释）；贪心 8 workers 并行，每轮数百次尝试约 **10~20 分钟**。
- 方案 A：两次 `llama-imatrix`（代码注释实测 1.8B/8 chunks 约 8 s/次）→ **<1 分钟**；对角校正是 elementwise，可忽略。
- 方案 B：双路前向 128×2048=262k tokens，V100 上量级 **几分钟**；Ĥ 求逆 d=2048 约 0.1 s/层，d=4096 约 0.5~1 s/层；额外磁盘 d×d×4B×层数（d=4096、32 层 ≈ 2 GB）。论文报告 QEP+RTN 7B/13B/70B = 10.9m/19.6m/1.7h（含量化），校正本身远小于 PTQ 主流程。
- 方案 C：每刷新一次 = 一次统计（A 约 1 min，B 约几分钟）+ 一次灵敏度重建（数小时）。刷新 2~3 轮会把总成本翻倍，建议只在 α 固定、确认收益后做 1 次刷新。
- 内存/磁盘：方案 A 只需每列 2 个 float（几 MB）；方案 B 逐层处理，峰值一个 d×d 矩阵。

---

## 7. 论文核心可落地 vs 不适合我们场景

### 可直接落地
1. **目标函数重构与权重校正公式**（Eq.3/4/5）：`W* = W + α·W·ΔX̂ᵀĤ⁻¹`，在 `encode_quant` 之前改 f32 即可，对 IQ/Q 系列 GGUF 量化器完全透明（论文也强调与量化器正交）。
2. **α 传播强度**：默认 0.5；MLP down_proj 设 0 防过拟合/省算力；天然可做消融实验。
3. **双路前向采集 Δ 的思路**：FP 影子模型 vs 量化模型，同一校准集，逐线性层抓输入。
4. **Ĥ 加阻尼 λI**：与现有 imatrix counts/正则处理一致。
5. **误差指数增长的解释**（Prop B.2）：直接解释 NaSCryst 的"ΔKL 不可加、背包 KL=11.3"，为改用"实测 KL + 校正"提供理论依据。

### 不直接适用 / 需改写
1. **论文不是全局组合优化器**：它不预测 KL、不解背包、不提供 ΔKL 可加性；它从源头减小误差累积，使"局部近似+实测校正"更可靠。NaSCryst 的贪心+实测 KL 必须保留作为最终裁决。
2. **GPTQ/QuIP/AWQ 专属实现**（`run_gptq`/`run_quip`/量化器 hook、行内残差补偿）不能直接复用：NaSCryst 用 GGUF 的 IQ 自定义码本 + imatrix，没有 PyTorch 层对象/梯度；只能复用"先校正权重再量化"这一层。
3. **需要新激活统计**：`sensitivity.json` 与现有 imatrix 都不含 Δ_l X̂_lᵀ；方案 A 的对角近似是折中，方案 B 必须改推理工具。
4. **顺序依赖与贪心的矛盾**：校正项依赖"已量化前缀"，而 NaSCryst 贪心在全模型范围改类型 → 校正会过期；需要方案 C 的迭代刷新，或接受近似（实测 KL 兜底）。
5. **理论假设不满足**：论文 Thm 5.2/Prop 5.4 假设 Lipschitz 激活、一阶误差、QP 与 BASE 用同一量化器配置；NaSCryst 是混合精度 + 非线性 IQ 码本，只有经验保证，没有误差上界保证。
6. **大 MLP 全矩阵开销**：Ĥ 是 d×d，宽层昂贵；论文自己也把 70B 的 MLP down_proj 设为 α=0 —— NaSCryst 应照做，或优先用方案 A 对角版本。
7. **评价指标不同**：论文报 PPL/zero-shot；NaSCryst 用相对 F16 的 KL。收益大小需自行用 `llama-perplexity --kl-divergence` 验证，不能照搬论文数字。

### 结论（给主代理的决策建议）
先实施方案 A（对角 QEP，两次 imatrix 之差）+ 在 `FastSensitivity._encode` 与 `_BytesPool.get` 两个点插入 `QepStats.correct`，用 α=0 复现基线、α=0.25/0.5 做消融；若 KL 改善显著但受限于对角近似，再实施方案 B 的完整矩阵校正与方案 C 的一次刷新。贪心循环与 KL 实测裁决保持不变——这正是论文思想与 NaSCryst 现有架构最自然的结合点。
