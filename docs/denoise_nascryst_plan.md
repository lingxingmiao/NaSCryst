# Activation Denoising 论文 → NaSCryst 落地方案

来源：Scholten et al., "Activation Denoising: A Robustness View on Parallel vs Sequential LLM Quantization", arXiv:2610.07522（https://arxiv.org/html/2610.07522）
论文全文缓存：C:\Users\FengMang\AppData\Local\Temp\denoise_paper.txt

## 1. 论文核心

### parallel vs sequential 误差传播
- 设 W 全精度权重、Ŵ 量化权重、x 为 FP16 干净输入、x̃ = 前序层已量化后该层真实输入。
- **Parallel**：所有层用干净 x 校准，min E‖(Ŵ−W)x‖²，曲率 H=E[xxᵀ]。独立可并行，但完全忽略上游误差 η_seq=x̃−x；每层舍入误差经残差流累加，KL 随深度 compounding。
- **Sequential**：用 x̃ 校准，能抵消误差传播但必须逐层排队（13B 单 GPU 306 分钟，8 GPU 并行仅 41 分钟）。

### activation denoising 目标（Eq.2）
```
min_{Ŵ∈G_b} E_{x,η} ‖Ŵ(x+λη) − W(x+ρη)‖² + α‖Ŵ−W‖_F²
```
- λ∈[0,1]：输入噪声尺度；ρ∈[0,1]：目标噪声尺度；α≥0 邻近岭。
- ρ<λ = 去噪（ρ=0 完全非对称，ρ=λ 对称修正仅改度量不改权重，0<ρ<λ 部分去噪——论文实测最优）。
- 统一已有方法：λ=ρ=0 → parallel GPTQ；η=η_seq, λ=ρ=1 → sequential GPTQ；η=η_seq, λ=1, 1−ρ=β → GPTAQ/QEP。

### Thm 1（pretransform-round 等价，α>0）
```
W̃ = W·F
G  = H + αI + λ²N + λ(C + Cᵀ)
F  = (H + αI + λC + ρCᵀ + ρλN)·G⁻¹
```
H=E[xxᵀ], C=E[xηᵀ], N=E[ηηᵀ]。ρ=0 时 F 是广义维纳滤波器；ρ=λ ⇒ F=I；非对角且 ρ<λ 时权重列缩放到 s_c·W_{:,c}（Thm2）。
**推理零额外开销**（W·F 被吸收进权重量化），rounding 层间独立。

### 噪声模型（§5, Alg 2）
两遍 F16 forward：干净一遍收 x；注入噪声一遍，在第 m 个 linear 输入加
```
ξ_{m,t} ~ N(0, Σ_m),  Σ_m=diag(σ_{m,c}²),  σ_{m,c}=γ·max_t|x_{m,t,c}+η^↑_{m,t,c}|
```
γ≈0.05（>0.07 迅速变差）。上游噪声沿残差传播。W3 用各向同性噪声，W2 用逐通道噪声。

### 实验结论
- W3A16 GPTQ：parallel 17.07 → denoise 16.51 → seq-asym 15.29（关闭 18–31% 差距）。
- W2A16 QuIP#：关闭 38%/86%，8B/13B 甚至超过 seq-asym。
- 机制：仅本地注入关闭 11% 差距，本地+传播 28% → 传播占主要收益。
- 最优 (ρ,λ)：高斯代理 0.3/0.4；真实 seq 误差 0.4/0.8。都在 ρ<λ。
- 成本：额外一遍 noisy forward（1.3× clean），13B 两遍约 96s。
- §6.3 两个省钱点：① 前 1/4 层 sequential prefix 关闭 40–60% 差距；② **v_proj 升到 4bit，平均位宽 +0.03 bit 即达 seq-GPTAQ 质量**。
- §7 代理方案：先并行量化一个 proxy 模型，测 F16 与 proxy 激活差作为信号相关噪声。

## 2. NaSCryst 现状约束
- `ga_imatrix.generate_imatrix()` 调 llama-imatrix 从 F16 收 in_sum2（每列平方和）+ counts；`Imatrix.get()` 返回每通道 E[x²]（一维）。
- `TensorPool._imatrix_rows()` tile 成 (nrows, n_per_row) 供 `encode_quant()` 的 IQ 系列使用。
- IQ 量化器只接受一维每通道权重 qw，**无法表达 F 变换（跨通道混合）和 metric G**。

## 3. 可落地方案

### 方案 A（首选，最低风险）：sequential-style 重收 imatrix
1. 跑贪心优化得到 genes → 导出紧凑混合 GGUF
2. 对该模型重跑 `llama-imatrix`，得到 im2（激活含真实上游量化误差）
3. 用 im2 重新 encode、重建灵敏度表、再优化
- 符合论文"sequential 收益前置/代理模型"思想；base.kld 保持 F16（KL=0 基准不变）。
- 成本：一次 imatrix（1.8B/8 chunks ≈ 8s）+ 灵敏度重测。
- 局限：只能做"对称式"校正（λ=ρ=1），无法部分去噪。

### 方案 B：噪声 imatrix 对角融合
在 Python 侧对权重做一次性噪声扰动生成代理模型，或改 `tools/imatrix/imatrix.cpp` 在 `src1` 副本（行 257–265）注入噪声并传播，加 `--noise-gamma` 参数。
```
def denoise_imatrix(im_clean, im_noisy, lam=0.4, rho=0.3, alpha=0.01):
    x2 = im_clean.get(name)                # E[x²]
    n2 = np.maximum(im_noisy.get(name)-x2, 0)   # E[η²] proxy
    sig2 = n2
    s = (alpha + rho*lam*sig2) / (alpha + lam²*sig2 + 1e-12)
    out[name] = x2 * s²
```

### 方案 C：高阶
- C1 sequential prefix：前 K≈L/4 层用 im2，其余用 F16 imatrix（按层名前缀分流）。
- **C2 v_proj 强制 4bit**：论文称 +0.03 bit 关闭大部分差距，**最容易实现且立竿见影**。
- C3 完整 Thm1：不可行（需 ggml 新增量化类型）。

## 4. 文件/函数改动点

**ga_imatrix.py**：`generate_imatrix()` 加 `noise_gamma`/`proxy_model` 参数；`Imatrix.get()` 加 `mode='clean'|'noisy'|'blend'`；新增 `combine_imatrices()`。

**ga_core.py**：`TensorPool._imatrix_rows()` 按 mode/层名前缀选择 im1/im2；`TensorPool.__init__` 加 imatrix_noisy/blend 参数；新增 `denoise_weights()`。

**ga_optimize.py**：`parse_args()` 加 `--imatrix-noisy`, `--denoise-mode`, `--lambda`, `--rho`, `--alpha`, `--gamma`, `--seq-prefix-frac`, `--vproj-type`, `--refine-rounds`；`main()` 加两阶段 refine（导出→重收 im2→重建 R→再贪心 1–2 轮）；`load_candidates()` 里 v_proj 候选限定高档；`assemble_config()` 导出前强制 v_proj 类型。

**ga_sensitivity_fast.py**：`FastSensitivity.__init__` 的 im_rows 回调支持双 imatrix；`_encode()` 缓存键加 noise_cfg 版本防串味。

## 5. 两阶段 refine 伪代码
```python
genes0, kl0 = greedy_opt(src, im1, target_mib, rounds=3)
proxy = export_compact(src, genes0)
im2 = generate_imatrix(proxy, calib, "im2.gguf")
R = FastSensitivity(src, im1, im2, calib, denoise_mode="blend")
genes1, kl1 = greedy_opt(src, R, target_mib, rounds=2, warm_start=genes0)
for n in genes1:
    if "v_proj" in n: genes1[n] = "IQ4_XS" if fits_budget(genes1) else genes1[n]
out = export_compact(src, genes1)
```

## 6. 可行性边界
- **可行**：代理模型重收 imatrix、im2 融合、qw 列缩放（Thm2 对角近似）、sequential prefix、v_proj 提精度、C++ 版 llama-imatrix 噪声注入补丁。均不改推理端，输出仍是标准 GGUF。
- **不可行**：完整 Thm1（W·F + GPTQ metric rounding，需 ggml 新增类型）、噪声沿残差传播（Python 侧拿不到 hidden state）、QuaRot/SpinQuant 旋转（不同量化栈）。
