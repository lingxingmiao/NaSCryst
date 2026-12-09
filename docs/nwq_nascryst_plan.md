# NWQ (Wang et al., NeurIPS 2022) → NaSCryst 实现方案

## 0. 资料来源与核实

- 论文原文（已下载并全文提取）：https://proceedings.neurips.cc/paper_files/paper/2022/file/2c570b0f9938c7a58a612e5b00af9cc0-Paper-Conference.pdf
- NeurIPS 2022 摘要页：https://proceedings.neurips.cc/paper_files/paper/2022/hash/2c570b0f9938c7a58a612e5b00af9cc0-Abstract-Conference.html
- 官方 slides：https://neurips.cc/media/neurips-2022/Slides/54389.pdf
- 补充参考（层间交互的二阶显式建模，2023）：https://ar5iv.labs.arxiv.org/html/2306.04879
- 本地证据：`Z:\sens\sensitivity.json`（4725 条、225 张量 × 21 种参与类型、base KL=0.395339，base_type=IQ3_XXS）；`Z:\sens\layer_sens.json`、`Z:\sens\hybrid_results.json`、`Z:\sens\opt_best.json`（KL=0.376593, 663.8 MiB）。
- 四个目标代码文件在 `E:\LlamaFactory\FengMang\` 与 `C:\Users\FengMang\NaSCryst\` 两处哈希完全一致，改一处即可同步。

---

## 1. 论文方法详解

### 1.1 Network-Wise Quantization (NWQ) 的层间依赖建模

论文的核心假设（第 2 节）：“AdaRound 发现同一层内权重舍入误差能互相补偿（intra-layer dependency）；我们进一步假设**全网络所有层的量化误差也能互相补偿**（inter-layer dependency）。”

- AdaRound：逐层重建，层间 Hessian 被当作对角块 → 层间互相“看不见”（Fig.1a）。
- BRECQ：在 residual block 内利用层间依赖，但假设 block 之间独立 → 依赖是“单方向”的（Fig.1b）。
- NWQ：**整个网络端到端同时优化**，所有层同时可学习（只训练舍入策略 V 和激活量化参数，冻结权重），目标函数（Eq.2）为

```
L(G, Ĝ) = L_ar + L_quant = Σ_{l=1}^{N} ‖a_l − â_l‖_F²
```

其中 `a_l` 是浮点网络第 l 层激活，`â_l` 是模拟量化网络对应激活；`L_quant=‖a_N−â_N‖²` 只是最后一层输出误差。也就是说：**中间层的 AR 项既是正则器又是“层间依赖的传导通道”**——前面层的量化误差可以通过后面层的 AR 项被“感知”和补偿，因为所有层在同一计算图里联合训练。

代价：从逐层/逐块的离散优化变成全网联合的**大规模离散组合优化**，论文点名两个挑战：(1) 小校准集（1024 张）上参数暴增导致过拟合；(2) 离散变量（舍入策略、激活量化参数）难收敛到真正的离散态。

### 1.2 Activation Regularization (AR)

```
L_ar(G, Ĝ) = Σ_{l=1}^{N−1} ‖a_l − â_l‖_F²        (Eq.1)
```

- 与 AdaRound/BRECQ 的中间层量化损失不同：那里中间层损失是**量化目标**，NWQ 的主目标是最终输出误差，中间层 AR 是**防止过拟合的正则器**（论文 Sec.2 明确区分）。
- 效果（Table 2，W2A2）：layer-wise AR vs 无 AR，MNV2 21.20→26.42（+5.22），Mnas 30.75→41.17（+10.42）；AR 还加快收敛、缩小 train/val 损失差（Fig.3）。
- 粒度：轻量网络（MNV2、Reg600M、Mnas）偏好 block-wise AR，重量网络（Res18、Reg3.2G）偏好 layer-wise AR；默认 layer-wise。
- 与 AutoAugment 对比（Table 3）：AR 贡献大于强数据增强，二者叠加更好。

### 1.3 Annealing Softmax (ASoftmax)

解决 AdaRound 的 RSeR 的两个缺陷：只能二值；且与量化损失**对抗**（Eq.6 显示 L_q 希望 h(v) 停在 w/s−⌊w/s⌋，而 RSeR 逼它去 0/1）。

做法：把舍入策略从 {0,1} 扩展到整数集 `K={n,...,m}`（常用 n=0,m=1；扩展版 n=−1,m=2）：

```
ŵᵗ = clip(⌊w/s⌋ + hᵗ(V), q₋, q₊)                       (Eq.8)
hᵗ(V) = E_{k∼p(k|V,τᵗ)}[k]                             (Eq.9)
p(k=Kᵢ|V,τᵗ) ∝ exp(Vᵢ/τᵗ)                              (Eq.10)
τᵗ = (τ_T − τ_0)·t/T + τ_0,  默认 τ_0=1, τ_T=0.01      (Eq.11)
```

τ 大时 hᵗ 是离散值的连续期望（软），τ→0 时 p 变 one-hot，hᵗ 变成真正离散选择。初始化（Eq.12–13，附录 A 证明）：`σ'(V)_i = 1/|Kᵢ − {w/s}|`，归一化后 `Vᵢ = log σ(V)ᵢ`；当 K 关于 0.5 对称（n=1−m）时 `s·ŵ⁰ = w`，即量化模型从浮点出发，训练稳定。Table 5：随机初始化 55.33/22.00 → 本文初始化 59.14/26.42（Res18/MNV2）。Table 4：ASoftmax 比调好超参的 RSeR 高 12.58/21.56 个点；τ_T 在 1e-2~1e-3 鲁棒；扩大 K 到 {−1,0,1,2} 在小校准集上可能过拟合，大数据集上收益更大。

### 1.4 Annealing Mixup (AMixup)

针对 QDROP 的 train-test 不一致：QDROP 训练时随机丢激活、测试时全量化，偏差随网络深度累积，在 network-wise 下尤其致命（Table 8：QDROP-style 5.13 → 直接去掉 dropout 25.09 → AMixup 26.42，MNV2 W2A2）。

做法（tensor-wise，与 ASoftmax 的 element-wise 互补）：以概率 `P(t)` 用浮点激活、否则用模拟量化激活做混合；`P(t) = (P_e−P_s)·t/T + P_s`，默认 `P_s=0.5, P_e=0`（Eq.14）。训练结束时混合退化为全量化，**消除训练/测试分布差**。Table 9：MNV2/Mnas 偏好 P_s=0.5，Res18/RegNet 偏好 1.0（越重的网络需要越强正则）。

### 1.5 效果与代价

- Table 1（ImageNet top-1，W2A2，1024 校准图）：MNV2 QDROP 14.89 → NWQ 26.42（+11.53），NWQ*（n=−1,m=2）35.13；Mnas QDROP 34.19 → NWQ 41.17；10× 校准集时 MNV2 差距扩大到 20.24%（摘要主数字）。W3A3/W4A4 也有 0.2~2.6 点提升。
- 训练配置：1024 张校准图 + CutMix/Mixup，20000 iter，batch 32，8×V100；round policy lr=0.01、激活 step size lr=0.0004；ResNet18 约 30 分钟（≈4 GPU-hours），作者称达到同等精度只需之前方法 **10% 计算量**；BRECQ/QDROP 在 ~1.6e4 iter 饱和而 NWQ 持续提升（Fig.4）。
- 代价：端到端可微 PyTorch 模拟量化 + 中间激活 + 梯度；这不是 GGUF 黑盒框架能直接提供的。

---

## 2. 映射到 NaSCryst：对应关系与诊断

### 2.1 “逐张量灵敏度表”在论文中相当于什么？

`sensitivity.json` 的 `kl(name|type) − kl_base` 是**固定基准配置下、单独改动一个张量的黑盒 KL 增量**。它对应的是：

1. AdaRound/LAPQ 的 “single-layer reconstruction error / Hessian trace proxy” 的**实测版**（`ga_optimal.build_error_table` 里的 `E[t,i]` 就是解析代理，我们这个表是端到端实测代理）；
2. **不是** NWQ 的 AR：我们没有中间激活 `a_l`，只有最终输出 logits 上的 KL；
3. 更重要的是，它只描述**一阶边际效应**：`d_i = KL(base⊕i) − KL(base)`。论文所说的 inter-layer dependency 恰恰是“联合改动的效果 ≠ 各改动单独效果之和”——在我们的场景里就是用户发现的不可加性。

本地真实数据强力佐证（作者提供的文件）：

- `layer_sens.json` 中 96 个 FFN 张量的单改 ΔKL 之和 = **−1.239**；
- 但 `hybrid_results.json` 中联合改前 8 个张量，KL 从 0.395339 升到 0.406631（Δ=**+0.011**，方向已经反了），前 64 个 Δ=+0.339；
- `blk.6.ffn_down.weight` 单改 ΔKL=−0.678（异常大），其余大多在 ±0.03 量级；这就是典型的“某个张量改变后改变了后续层的误差补偿格局”。
- 因此 `ga_optimal.solve()` 的 `argmin_t(E[t,i] + λ·S[t,i])` 必然给出虚假最优（背包 KL=11.3），因为它假设误差可加；而 `ga_optimize.py` 的贪心每步实测所以得到 0.298——贪心已经部分利用了依赖，但只用了“当前配置 S 下的一步前瞻”，没有建模 `i` 与 `S` 中其他张量的交互。

### 2.2 能否用 AR / ASoftmax / AMixup 改进贪心或背包？

**核心洞察**：NWQ 的“network-wise”本质是把所有层放进**同一个目标函数**联合优化；我们的 KL 评估（`KLEvaluator.eval_one`）本来就跑**整个模型**，所以目标已经是 network-wise 的。我们缺的不是“联合评估”，而是**用于排序/选择的代理模型没有考虑交互**。三个技术可以这样迁移：

| 论文技术 | 论文原始对象 | NaSCryst 黑盒对应物 | 可落地性 |
|---|---|---|---|
| AR | 中间层激活 L2 (a_l, â_l) | 严格版不可行（无中间激活）；近似版：把 chunk/token 级 KL 分布当“输出级 AR”，要求每个 chunk 的 KL 都不失控，而不是只最小化平均 KL | 近似可落地 |
| ASoftmax | 每个权重的舍入 logits V，τ 从 1→0.01 | 每个张量的类型分布 π[t,·]（22 类），用实测 KL 作 reward，τ 退火使 π→one-hot；等价于“退火 softmax 策略的随机贪心/模拟退火” | **直接可落地** |
| AMixup | 浮点/量化激活按 P(t) 混合 | 候选配置与当前基准配置按 P(t) 在**张量粒度混合**（部分张量用候选类型、其余保持基准），P: 0.5→0；消除“单改评估 vs 全改交付”的分布不一致 | **直接可落地** |
| 全网联合训练 | 梯度反传 | 无法反传；用**成对交互量** I(i,j)=KL(i,j)−KL(i)−KL(j)+KL(base) 显式建模二阶依赖，作为背包/贪心的校正项 | 有限范围可落地 |

**ASoftmax 改进贪心的伪代码**（在 `ga_optimize.py` 主循环替换确定性 `flat` 排序）：

```python
# pi[name][type] = 类型选择概率，初始化用论文 Eq.12/13 的黑盒版
pi = {n: softmax(-np.array([sens["kl"][n,t] - kl_base for t in types]) / T0)
      for n in names}
for step in range(T):                       # T ≈ 400~1000
    tau = tau0 + (tauT - tau0) * step / T   # 论文 Eq.11: 1 → 0.01
    # 按 pi^(1/tau) 采样 batch 个候选配置（不是单张量！）
    configs = [sample_genes(pi, tau, rng) for _ in range(batch)]
    # AMixup：以 P(t) 概率把每个张量回退到 base 类型
    P = Ps + (Pe - Ps) * step / T           # 论文 Eq.14: 0.5 → 0
    configs = [mix_with_base(g, base_genes, P) for g in configs]
    kls = R.ev.eval_batch(assemble(configs))          # 黑盒 KL，无需梯度
    # 用实测 KL 更新 pi（reward = -KL，softmax policy gradient 的有限差分版）
    for n in names:
        adv = -(kl - kl_ref) / tau                     # 或 advantage baseline
        pi[n][g[n]] *= np.exp(adv); pi[n] /= pi[n].sum()
    # 温度退火结束时 pi 近似 one-hot，取 argmax 交付
```

要点：论文 Eq.9/10 的 `hᵗ(V)=E[k]` 在黑盒里对应“采样配置”，而不是对权重取整；τ 退火保证早期探索、后期收敛到离散配置。初始化用单改 KL 排序（类似论文的“从浮点附近出发”）。

**AMixup 的关键价值**：我们的贪心评估的是 `base ⊕ 单改`，交付的是 `base ⊕ 所有改`——这正是 QDROP 式的 train-test 不一致，且随改动数增加累积（hybrid_results 已证明：8 个“各自有益”的改动联合后反而变差）。让搜索过程中评估的配置包含“部分回退到基准”的混合体，并随时间把回退概率降到 0，可以让评估分布平滑过渡到交付分布。

### 2.3 只有黑盒 KL 时怎样建模层间依赖

三种由轻到重的方案：

**A. 在线交互矩阵（推荐，二阶 Mobius 系数）**

```python
I = {}   # (name_i, name_j) -> 交互量
def interaction(i, j, base_kl):
    kl_i  = KL(base ⊕ i)          # 已有 sensitivity.json
    kl_j  = KL(base ⊕ j)          # 已有
    kl_ij = KL(base ⊕ i ⊕ j)      # 新测一次，SparseAssembler 原位改两个张量
    return kl_ij - kl_i - kl_j + base_kl
```

- 直觉：`I>0` 表示两改动“互相拆台”（误差不能补偿），`I<0` 表示协同。贪心选 `i` 时评分改为 `ΔKL(i|S) + Σ_{j∈S} I(i,j)`，其中 `ΔKL(i|S)` 是当前配置下实测的一步增量（现有贪心已在做），交互项用来**预筛候选**并纠正背包的加性假设。
- 225 个张量的全配对 ≈ 25k 次测量 × 7s ≈ 50 小时（单机 8 并行约 6 小时），仍偏贵；**只测 top-K（|ΔKL| 最大或有异常值的张量，如 blk.6）与同 block 内配对**，K≈30–60，约 450–1800 次测量，8 并行 5–25 分钟。可与 2023 年 AugHessian 论文 `E^InterLayer_{i,j}=L(W^{i,j})−max(L(W^i),L(W^j))` 的做法互为参照（我们用二阶差分更精确）。
- 稀疏矩阵用 dict 存，未测对按 0 处理；测过的对进入 `interaction.json` 供复用（与 sensitivity.json 一样的断点续测风格）。

**B. 输出级 AR 代理（chunk-wise KL 正则）**

`KLEvaluator.eval_one` 现在只解析 `Mean KLD`，但 `--save-all-logits` 生成的 `.kld` 已含每个 chunk 的 logits，llama-perplexity 输出也含各 chunk KL。把 `_parse_kld` 扩展为返回 chunk KL 数组，目标函数改成 `mean(KLD) + β·max(KLD_chunk)` 或 `mean + β·std`。这相当于论文的 AR 思想在**输出层**的近似：不允许少数 chunk 被某个量化配置毁掉（本地 `blk.6` 异常很可能集中在某些 chunk）。代价：一次测量即可拿到，几乎免费。

**C. block-wise 分组 AR（结构先验）**

按 `blk.N.*` 张量名把 225 个张量归为 32 组；AMixup 的混合和 softmax 采样按 block 为单位进行（同一 block 内的改动一起采样/一起回退），模仿论文“lightweight 网络偏好 block-wise AR”的结论。这既降低搜索空间，也天然约束交互发生在 block 内。

### 2.4 与 ga_optimal 背包的关系

`ga_optimal.solve()` 的 λ-二分只解决“给定可加误差表时的资源分配”，不解决“误差表不可加”。改造方式：

```python
# solve() 内的 pick(lam)：
t = argmin_t ( E[n][t]                       # 单改实测，一阶
              + alpha * sum(I[(n,j)] for j in selected if (n,t,j) 相关)
              + lam * S[n][t] )               # 体积惩罚保持
```

更稳妥的用法：**不再用背包给出最终配置**，而是用 `E+λS` 每步生成少量候选（top-8/16），再用真实 KL + 交互校正做验收（即“背包提出候选，黑盒裁决”）。这样既保留 λ 的系统性，又避开可加性陷阱。

---

## 3. 具体文件/函数改动清单

### 3.1 `ga_core.py`

1. `KLEvaluator._parse_kld`（L1111）：返回 `(mean_kld, per_chunk_klds)`；保留原接口 `_parse_kld_mean` 兼容调用方。
2. `KLEvaluator.eval_one`（L1121）：增加 `return_chunks=False`；开启时把 chunk KL 写入结果，供 AR 代理使用。
3. `FastSensitivity`/`KLEvaluator` 侧确认 `.kld` 基准只生成一次（`prepare_base` 已实现，无需改）。

### 3.2 `ga_sensitivity_fast.py`

1. `FastSensitivity.measure_multi(self, changes: dict[str,str])`：核心新函数——在一个稀疏基准文件上原位改**多个**张量的数据段与 type 字段，再 `eval_one`。现有 `measure()` 是单改版，可直接推广：

```python
def measure_multi(self, changes, keep=False):
    out = self.tmp / ("multi_" + hashlib.md5(str(changes).encode()).hexdigest()[:12] + ".gguf")
    shutil.copyfile(self.base, out)              # 稀疏复制
    for name, tp in changes.items():
        data = self._encode(name, tp)
        if data is None: return None
        st = self.base_state
        SP.write_at(out, st["head_len"] + st["data_off"][name], data)
        SP.write_at(out, st["ti_pos"][name], struct.pack("<I", int(C.type_of(tp))))
    kl = self.ev.eval_one(out, return_chunks=True)
    if not keep: out.unlink()
    return kl
```

2. `build_sensitivity`（在 `ga_optimize.py` L81）调用 `measure_multi` 补测配对交互，写入 `interaction.json`（键 `name_i|type_i||name_j|type_j`），沿用断点续测逻辑。

### 3.3 `ga_optimize.py`（主战场）

- `load_candidates`（L133）：增加 `score = delta + alpha*interaction_penalty(name,tp,genes)` 排序，而非只看 `delta`。
- 新增 `annealed_softmax_step(R, genes, pi, step, T, ...)`：按上文伪代码实现 ASoftmax + AMixup 采样、批量组装（`asm.prepare`/`SP.write_at` 的现有批量逻辑可直接复用 L319–373）、`eval_batch`、reward 更新。
- `main()` 的贪心循环（L296–408）：加 `--nwq` 开关，开启时用退火策略替代“按 delta 排序 + 只接受改善”；`--anneal-steps 600 --tau0 1 --tauT 0.01 --ps 0.5 --pe 0 --alpha 0.5 --beta 0.1`（β 为 chunk-KL 惩罚权重）。
- 收尾阶段（L412–528）保持不动：精确体积约束与实测 KL 验证是这套方案可靠性的根基。
- 输出：在 `best_file` 追加 `pi`、`tau`、`interaction_hits` 等诊断字段。

### 3.4 新增 `ga_nwq.py`（建议）

封装四块纯逻辑，便于单测与复用：

```python
# ga_nwq.py
def softmax_init(deltas, T0=0.02): ...                    # 论文 Eq.12/13 的黑盒版
def anneal_tau(step, T, tau0=1.0, tauT=0.01): ...        # Eq.11
def anneal_p(step, T, ps=0.5, pe=0.0): ...               # Eq.14
def sample_genes(pi, tau, base_genes, P, rng): ...       # ASoftmax 采样 + AMixup 回退
def update_pi(pi, sampled, kls, tau, lr=0.05): ...       # 负 KL 作 reward 的 softmax 更新
def build_interaction(R, names, topk=40): ...            # 成对实测 I(i,j)
def interaction_penalty(I, genes, name, tp): ...
```

### 3.5 `ga_optimal.py`

- `solve()`（L118）的 `pick(lam)` 加入交互项（上文 B 方案）；并允许从 `sensitivity.json` 直接构建 `E`（当前 `build_error_table` 用 imatrix 加权重构误差，与新方案重复测量），增加 `load_from_sensitivity(sf)`。
- 定位：**候选生成器**，不再作为最终答案提供者。

---

## 4. 可直接落地 vs 不适用/代价过高

### 可直接落地（建议按此顺序实施）

1. **chunk-wise KL 输出 + 输出级 AR 代理**（`ga_core.KLEvaluator._parse_kld`）：零额外评估成本，立即能看到 `blk.6` 类异常是否集中在少数 chunk。
2. **成对交互测量 + 贪心打分校正**（`FastSensitivity.measure_multi`、`build_interaction`、`load_candidates`）：直击“ΔKL 不可加”；只测 top-K 对，成本可控；与现有稀疏基准+原位改写架构完全兼容。
3. **ASoftmax 式退火 softmax 策略 + AMixup 式配置混合**（`ga_nwq.py`、`ga_optimize.main --nwq`）：每步仍是批量的黑盒 KL 评估，无需梯度；解决贪心局部最优和“单改评估/全改交付”分布不一致。
4. **背包降级为候选生成器 + 交互校正**（`ga_optimal.solve`）：保留效率，避免 KL=11.3 的虚假解。

### 不适用 / 代价过高

1. **原版 AR（中间激活 L2）**：llama.cpp 只暴露最终 logits，`ga_core.KLEvaluator` 通过子进程跑 `llama-perplexity`，拿不到每层 `a_l`；要让 PyTorch 式模拟量化网络可微、能 dump 每层激活，等于重写一套 LLM 推理+训练框架（且 7B 模型 4 GPU-hour 级的成本），**不建议**。
2. **原版 ASoftmax（每个权重的学习舍入 V）**：GGUF 的 IQ/K-quant 编码是查表+网格搜索的**固定算法**（见 `ga_core.encode_quant`、`ga_iq*`），没有可微的 per-weight logits；把它们变成可学习参数需改 ggml 量化内核并重新实现反传，**不适用**。我们迁移的是“退火离散化”思想，不是公式本身。
3. **原版 AMixup（激活混合）**：同上，无法在黑盒里注入中间激活；迁移为“配置混合”是近似，不是等价。
4. **全网络端到端联合训练**（20000 iter、8×V100、lr 0.01/0.0004）：与 NaSCryst 的设计哲学（不训练权重、只重组已有的量化字节）冲突，且用户已有 4725 条实测数据，推倒重来不划算。
5. **全量 225×225 交互矩阵**：约 25k 次 KL（约 50 小时单机），收益递减；限定 top-K/同 block 即可。
6. **ASoftmax 扩展 K={−1,0,1,2}**：论文在小校准集上反而下降（Table 7），且我们的“类型集合”天然离散无序（IQ2_S 与 Q2_K 不是±1 邻居），没有有意义的“更宽整数空间”；只用 {0,1} 对应“保持/改成候选类型”即可。

---

## 5. 实施顺序与验收指标

1. 先做 1（chunk-KL），用 `Z:\sens\hybrid_results.json` 的 8/16/24/32 配置复验“坏 chunk”假设。
2. 再做 2（交互矩阵），目标：对 `blk.6.ffn_down.weight` 与 top-30 张量测出 I，验证 `Σ_i ΔKL_i + Σ_{i<j} I(i,j)` 对 8 个联合改动的 KL 预测误差 < 单改求和误差的 1/2。
3. 最后做 3（退火+混合），在相同 `--target-mib 700`、相同种子下对比：现有贪心 KL=0.376593（663.8 MiB）作为基线，要求新方案 KL 低于基线且体积不超限；记录评估次数与耗时。
4. 全程保留“每步实测 KL + 精确收尾”机制：论文靠可微损失保证正确性，我们靠黑盒实测保证正确性——这是两套体系必须守住的对应底线。
