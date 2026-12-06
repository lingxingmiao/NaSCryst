"""ga_evolve.py -- 遗传算法主体。

两种优化模式
------------
  min_size  : 目标 KL 下最小体积   fitness = -size,  约束 kl <= target_kl
  min_kl    : 目标体积下最小 KL   fitness = -kl,    约束 size <= target_size

基因
----
一个张量一个基因，取值 ∈ 该张量可用的候选量化类型。
不可量化张量（norm 等）固定不动，不参与变异。

"选择过的量化不能再选"
----------------------
每个张量记录已评估过的类型集合；开启 no_revisit 时，变异只在没试过的类型里挑。
这既是用户要求，也能避免重复评估浪费。

断点续跑
--------
整个种群、代数、历史最优、已评估集合都写进 state.json。
中断后 --resume 直接接着跑。
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import ga_core as C


# ============================================================ 个体

@dataclass
class Individual:
    genes: dict                    # {tensor_name: type_name}
    size: int = 0                  # 字节
    kl: float | None = None        # None 表示还没评估
    fitness: float = float("-inf")
    feasible: bool = False

    def key(self):
        """用于去重和缓存的稳定键。"""
        return tuple(sorted(self.genes.items()))

    def to_json(self):
        return {"genes": self.genes, "size": self.size,
                "kl": self.kl, "fitness": self.fitness,
                "feasible": self.feasible}

    @staticmethod
    def from_json(d):
        return Individual(d["genes"], d.get("size", 0), d.get("kl"),
                          d.get("fitness", float("-inf")),
                          d.get("feasible", False))


# ============================================================ 配置

@dataclass
class GAConfig:
    mode: str = "min_size"
    cand_dir: str | None = None    # 候选文件目录（默认 workdir/cand）             # min_size | min_kl
    target_kl: float | None = None
    target_size_mib: float | None = None

    population: int = 12
    generations: int | None = None     # None = 无上限，一直跑到手动停止
    max_seconds: float | None = None   # 运行时长上限（秒），None = 不限
    patience: int | None = None        # 连续多少代无改进就停止，None = 不停

    elitism: int = 2                   # 每代保留的精英数
    tournament: int = 3                # 锦标赛规模
    crossover_rate: float = 0.7
    mutation_rate: float = 0.25        # 每个张量被变异的概率
    tensors_min: int = 8               # 每代至少调整的张量数
    tensors_max: int = 120             # 每代最多调整的张量数
    neighbor_hops: int = 1             # 变异在【基底位】阶梯里左右各 N 档
    max_bpw_span: float | None = None  # 额外 bpw 跨度限制（默认关）          # 邻域内允许的最大 bpw 差
    no_revisit: bool = True            # 不重复尝试已评估过的类型

    seed: int = 42
    max_evals: int | None = None       # 总评估次数上限（None=不限）


# ============================================================ 引擎

class GAEngine:
    def __init__(self, slots, pool, asm, evaluator, cfg: GAConfig,
                 workdir: Path, log=None, on_progress=None):
        self.slots = slots
        self.pool = pool
        self.asm = asm
        self.ev = evaluator
        self.cfg = cfg
        self.workdir = Path(workdir)
        self.log = log or (lambda *a: None)
        self.on_progress = on_progress or (lambda *a, **k: None)

        self.rng = random.Random(cfg.seed)
        self.quant_slots = [s for s in slots if s.quantizable]
        self.fixed_slots = [s for s in slots if not s.quantizable]

        self.population: list[Individual] = []
        self.generation = 0
        self.best: Individual | None = None
        self.history: list[dict] = []
        self.tried: dict[str, set] = {s.name: set() for s in self.quant_slots}
        self.total_evals = 0
        self._kl_cache: dict[tuple, float] = {}
        self.paused = False
        self._slot_genes = {}   # slot 路径 -> 上次写入的 genes
        self._slot_busy = set()  # 本轮已用的槽位
        self.stopped = False
        self.started_at = time.time()

    # -------------------------------------------------- 基因工具

    def target_bpw(self) -> float | None:
        """当前模式对应的目标 bpw（用于生成贴近目标的初始个体）。"""
        cfg = self.cfg
        n_params = sum(s.nrows * s.n_per_row for s in self.quant_slots)
        if n_params <= 0:
            return None
        if cfg.mode == "min_kl" and cfg.target_size_mib:
            # 体积 -> bpw：留 ~5 MiB 给元数据
            wb = cfg.target_size_mib * 1048576 - 5 * 1048576
            if wb <= 0:
                return None
            return wb * 8.0 / n_params
        if cfg.mode == "min_size" and cfg.target_kl:
            # KL 目标无法直接换算 bpw，用一个经验起点（KL 越小 bpw 越高）
            # 实测：KL 0.15 约需 3.0 bpw，0.30 约 2.3 bpw
            k = max(0.05, float(cfg.target_kl))
            return max(1.6, min(6.0, 3.0 * (0.15 / k) ** 0.5))
        return None

    def mutate_budget(self, genes: dict, budget_bytes: int) -> dict:
        """按体积预算升档：最多用掉 budget_bytes。

        用于 min_kl 模式体积已达标时：把剩余体积余量当作预算，
        逐个张量升档（提精度降 KL），直到预算用完。
        """
        cfg = self.cfg
        g = dict(genes)
        hops = getattr(cfg, "neighbor_hops", 1)
        spent = 0
        n_changed = 0
        tmax = max(1, int(getattr(cfg, "tensors_max", 120) or 120))

        order = list(self.quant_slots)
        self.rng.shuffle(order)

        for s in order:
            if spent >= budget_bytes:
                break
            if n_changed >= tmax:
                break                       # 达到上限就停
            allowed = s.allowed_types()
            cur = g[s.name]
            cur_b = C.BPW_VALUE.get(cur, 0.0)
            near = C.neighboring_types(cur, allowed, hops=hops,
                                       max_bpw_span=getattr(cfg, "max_bpw_span", None))
            up = [t for t in near
                  if C.BPW_VALUE.get(t, 0.0) > cur_b]
            if not up:
                continue
            up.sort(key=lambda t: C.BPW_VALUE.get(t, 0.0))
            pick = up[0]                        # 最小的提档，省预算

            n_elem = s.nrows * s.n_per_row
            try:
                delta = (s.nbytes_for(C.type_of(pick))
                         - s.nbytes_for(C.type_of(cur)))
            except Exception:
                continue
            if delta <= 0:
                continue
            if spent + delta > budget_bytes:
                continue                        # 这一个放不下，试下一个更小的
            g[s.name] = pick
            spent += delta
            n_changed += 1

        return g

    def mutate_swap(self, genes: dict, n_swap: int = 20) -> dict:
        """体积满时的「置换」变异：降一些张量腾体积，再升另一些。

        净体积基本不变（甚至更小），但能把预算用到更值得的层上。
        这是体积装满后唯一还能进化的方式。
        """
        cfg = self.cfg
        g = dict(genes)
        hops = getattr(cfg, "neighbor_hops", 1)
        tmax = max(1, int(getattr(cfg, "tensors_max", 120) or 120))
        tmin = max(0, int(getattr(cfg, "tensors_min", 0) or 0))

        slots = list(self.quant_slots)
        self.rng.shuffle(slots)

        # 阶段 1：降档腾空间（优先降「大张量、低 bpw」，省得多）
        freed = 0
        n_down = 0
        half = max(1, min(tmax // 2, n_swap))
        for s in slots:
            if n_down >= half:
                break
            cur = g[s.name]
            cur_b = C.BPW_VALUE.get(cur, 0.0)
            near = C.neighboring_types(cur, s.allowed_types(), hops=hops,
                                       max_bpw_span=getattr(cfg, "max_bpw_span", None))
            dn = [t for t in near if C.BPW_VALUE.get(t, 0.0) < cur_b]
            if not dn:
                continue
            dn.sort(key=lambda t: C.BPW_VALUE.get(t, 0.0), reverse=True)
            pick = dn[0]                     # 降得最少的，损失小
            try:
                delta = (s.nbytes_for(C.type_of(cur))
                         - s.nbytes_for(C.type_of(pick)))
            except Exception:
                continue
            if delta <= 0:
                continue
            g[s.name] = pick
            freed += delta
            n_down += 1

        # 阶段 2：用腾出的空间升档（优先升「小张量」，花费少）
        n_up = 0
        up_limit = min(tmax - n_down, n_swap)
        small_first = sorted(slots, key=lambda s: s.nrows * s.n_per_row)
        for s in small_first:
            if freed <= 0 or n_up >= max(0, up_limit):
                break
            cur = g[s.name]
            cur_b = C.BPW_VALUE.get(cur, 0.0)
            near = C.neighboring_types(cur, s.allowed_types(), hops=hops,
                                       max_bpw_span=getattr(cfg, "max_bpw_span", None))
            up = [t for t in near if C.BPW_VALUE.get(t, 0.0) > cur_b]
            if not up:
                continue
            up.sort(key=lambda t: C.BPW_VALUE.get(t, 0.0))
            pick = up[0]
            try:
                delta = (s.nbytes_for(C.type_of(pick))
                         - s.nbytes_for(C.type_of(cur)))
            except Exception:
                continue
            if delta <= 0 or delta > freed:
                continue
            g[s.name] = pick
            freed -= delta
            n_up += 1

        # 保证最少改动数
        if n_down + n_up < tmin and n_down + n_up > 0:
            for s in small_first:
                if n_down + n_up >= tmin:
                    break
                cur = g[s.name]
                near = C.neighboring_types(cur, s.allowed_types(), hops=hops)
                cand = [t for t in near if t != cur]
                if cand:
                    g[s.name] = self.rng.choice(cand)
                    n_down += 1

        return g

    def random_genes(self) -> dict:
        """生成初始个体：围绕目标 bpw，而不是 23 种类型纯随机。

        纯随机会让平均 bpw ≈ 4.4，远超目标体积，导致第 0 代全部不可行。
        """
        g = {s.name: s.src_type.name for s in self.fixed_slots}
        tb = self.target_bpw()

        if tb is None:
            # 没有目标：退回纯随机（至少保证多样性）
            for s in self.quant_slots:
                g[s.name] = self.rng.choice(s.allowed_types())
            return g

        # 目标体积是「上限」，所以整体偏小一点更安全（档位离散会超出）
        # 970 = 目标留 3% 余量；jitter 给个体间一点梯度
        jitter = self.rng.gauss(0.0, 0.05)
        want = max(1.5, tb * 0.97 * (1.0 + jitter))

        # 先算「最近的高档」和「低一档」，用于混用
        for s in self.quant_slots:
            allowed = s.allowed_types()
            vals = [(C.BPW_VALUE.get(t, 4.0), t) for t in allowed]
            vals.sort()
            self._tmp_vals = getattr(self, "_tmp_vals", {})
            self._tmp_vals[s.name] = vals

        # 统一选一个「高档」= 最接近 want 的
        picks = {}
        for s in self.quant_slots:
            vals = self._tmp_vals[s.name]
            best_i = min(range(len(vals)), key=lambda i: abs(vals[i][0] - want))
            picks[s.name] = best_i

        # 估算这个组合的 bpw；若超过 want，按比例混入低一档
        def bpy_of(idx_map):
            tot = sum(s.nrows * s.n_per_row for s in self.quant_slots)
            if tot <= 0:
                return 0.0
            acc = 0.0
            for s in self.quant_slots:
                vals = self._tmp_vals[s.name]
                i = idx_map[s.name]
                acc += s.nrows * s.n_per_row * vals[i][0]
            return acc / tot

        cur = bpy_of(picks)
        if cur > want:
            # 需要把 (cur-want)/ (cur - low) 比例的张量降到低一档
            for s in self.quant_slots:
                vals = self._tmp_vals[s.name]
                i = picks[s.name]
                if i > 0:
                    lo_b = vals[i - 1][0]
                    hi_b = vals[i][0]
                    if hi_b > lo_b:
                        frac = (cur - want) / (cur - 0.5 * (hi_b + lo_b) + 1e-9)
                        if self.rng.random() < min(1.0, max(0.0, frac)):
                            picks[s.name] = i - 1

        for s in self.quant_slots:
            vals = self._tmp_vals[s.name]
            g[s.name] = vals[picks[s.name]][1]
        self._tmp_vals = {}
        return g

    def size_of(self, genes) -> int:
        return self.asm.size_of(genes)

    # -------------------------------------------------- 适应度

    def score(self, ind: Individual):
        """按模式算适应度。

        关键约束：达标个体必须永远排在超标个体之前，否则进化会被"体积小
        但 KL 超标"的个体带偏。做法是给超标个体整体减去一个大偏置
        （BIG），再加违反量的惩罚用于在超标区内部保持梯度。
        """
        cfg = self.cfg
        size_mib = ind.size / 1048576.0
        BIG = 1e6                      # 远大于任何合理体积/KL 差值

        if cfg.mode == "min_size":
            # 目标 KL 下最小体积
            if ind.kl is None:
                ind.fitness = float("-inf")
                ind.feasible = False
                return
            over = ind.kl - cfg.target_kl
            if over <= 0:
                ind.feasible = True
                ind.fitness = -size_mib            # 越小越好
            else:
                ind.feasible = False
                # 超标：违规量必须绝对主导，否则 GA 会去缩体积（反而更差）
                # 用相对违规比例：超 100% = 1e6 惩罚，体积差异(几百)可忽略
                rel = over / max(cfg.target_kl, 1e-9)
                ind.fitness = -BIG - 1e6 * rel - size_mib * 0.001
        else:
            # 目标体积下最小 KL
            over = size_mib - cfg.target_size_mib
            if over <= 0 and ind.kl is not None:
                ind.feasible = True
                ind.fitness = -ind.kl
            elif ind.kl is None:
                ind.feasible = False
                ind.fitness = float("-inf")
            else:
                ind.feasible = False
                # 体积违规用相对比例主导（否则会去追 KL 而超体积）
                rel = over / max(cfg.target_size_mib, 1e-9)
                ind.fitness = -BIG - 1e6 * rel - ind.kl * 0.001

    # -------------------------------------------------- 评估

    def _pick_slot(self, genes: dict, prefer: int) -> int:
        """选一个「与新 genes 差异最小」的槽位，减少重写量。

        未用过的槽位优先（首次要全量写，后面才有增量收益）。
        """
        used = set()
        for k in self._slot_genes:
            try:
                used.add(int(Path(k).stem.replace("slot", "")))
            except ValueError:
                pass
        if prefer not in used:
            return prefer

        best, best_d = prefer, None
        for sname, old in self._slot_genes.items():
            try:
                idx = int(Path(sname).stem.replace("slot", ""))
            except ValueError:
                continue
            if idx in self._slot_busy:
                continue
            d = sum(1 for k in genes if genes[k] != old.get(k))
            if best_d is None or d < best_d:
                best, best_d = idx, d
        return best

    def evaluate(self, inds: list[Individual], tag=""):
        """批量评估：先组装成文件，再并行算 KL。"""
        if not inds:
            return
        cfg = self.cfg

        # 限制总评估次数
        if cfg.max_evals is not None:
            room = cfg.max_evals - self.total_evals
            if room <= 0:
                inds = []
                return
            inds = inds[:room]

        self._slot_busy = set()      # 本轮清空已用槽位
        todo = []
        paths = []
        for i, ind in enumerate(inds):
            # 停止检查：用户点了停止就不必再组装新候选
            if getattr(self, "stopped", False):
                self.log("  已停止，跳过剩余候选的组装")
                break
            k = ind.key()
            if k in self._kl_cache:
                ind.kl = self._kl_cache[k]
                self.score(ind)
                continue
            # 固定槽位池：优先选「与旧内容最像」的槽位，最大化增量收益
            _cd = Path(self.cfg.cand_dir) if getattr(self.cfg, "cand_dir", None) \
                else (self.workdir / "cand")
            p = _cd / f"slot{self._pick_slot(ind.genes, i)}.gguf"
            p.parent.mkdir(parents=True, exist_ok=True)
            self.asm.assemble(ind.genes, p)
            self._slot_genes[str(p)] = dict(ind.genes)
            try:
                self._slot_busy.add(int(p.stem.replace("slot", "")))
            except ValueError:
                pass
            # 注意：稀疏文件的 st_size 是 BF16 预留的逻辑大小（恒为 3.34 GiB），
            # 不是真实体积！必须用 size_of(genes) 按类型算。
            ind.size = self.size_of(ind.genes)
            ind.kl = None
            todo.append(ind)
            paths.append(p)

        if not todo:
            for ind in inds:
                self.score(ind)
            return

        self.log(f"  组装 {len(todo)} 个候选，开始评估 KL {tag}")
        t0 = time.time()
        kls = self.ev.eval_batch(paths)
        dt = time.time() - t0

        for ind, kl, p in zip(todo, kls, paths):
            ind.kl = kl
            if kl is None:
                self.log(f"    [警告] {p.name} KL 评估失败")
            else:
                self._kl_cache[ind.key()] = kl
            self.score(ind)
            self.total_evals += 1
            for name, tname in ind.genes.items():
                if name in self.tried:
                    self.tried[name].add(tname)

        ok = sum(1 for t in todo if t.kl is not None)
        self.log(f"  评估完成 {ok}/{len(todo)}，耗时 {dt:.1f}s")

        # 不删除：槽位路径固定，下代复用同一文件做增量改写
        # （SparseAssembler 会只写变化的张量，比重建快得多）
        self._last_paths = list(paths)

        self.on_progress(generation=self.generation, evaluated=self.total_evals,
                         best=self.best, elapsed=time.time() - self.started_at)

    # -------------------------------------------------- 选择/交叉/变异

    def tournament(self) -> Individual:
        pop = self.population
        if not pop:
            raise RuntimeError("种群为空，无法选择")
        k = max(1, min(self.cfg.tournament, len(pop)))
        picked = self.rng.sample(pop, k)
        return max(picked, key=lambda x: x.fitness)

    def crossover(self, a: Individual, b: Individual) -> dict:
        g = {}
        for s in self.quant_slots:
            g[s.name] = a.genes[s.name] if self.rng.random() < 0.5 else b.genes[s.name]
        for s in self.fixed_slots:
            g[s.name] = s.src_type.name
        return g

    def mutate(self, genes: dict, up_only: bool = False,
               down_only: bool = False, rate: float | None = None) -> dict:
        """按张量变异。

        关键约束（用户要求）：
          1. 不能跨太多量化等级（基底位 ±hops 档）
          2. **KL 超标时只能往高 bpw 方向**（up_only=True）
             —— 否则随机游走永远撞不到更低 KL

        up_only 由调用方按「父代是否已达标」决定：
          KL > 目标 -> True  （只能提精度）
          KL <= 目标 -> False（可双向，去压体积）
        """
        cfg = self.cfg
        g = dict(genes)
        hops = getattr(cfg, "neighbor_hops", 1)

        base_rate = cfg.mutation_rate if rate is None else rate
        tmax = max(1, int(getattr(cfg, "tensors_max", 120) or 120))
        tmin = max(0, int(getattr(cfg, "tensors_min", 0) or 0))
        n_changed = 0
        # 若 rate 导致改动过少，用随机补足到 tmin（通过多轮扫描实现）
        order = list(self.quant_slots)
        self.rng.shuffle(order)
        for s in order:
            if n_changed >= tmax:
                break
            if self.rng.random() >= base_rate:
                continue
            allowed = s.allowed_types()
            cur = g[s.name]

            near = C.neighboring_types(cur, allowed, hops=hops,
                                       max_bpw_span=getattr(cfg, "max_bpw_span", None))
            cand = [t for t in near if t != cur]
            if not cand:
                continue

            # 方向限制
            if up_only or down_only:
                cur_b = C.BPW_VALUE.get(cur, 0.0)
                if up_only:
                    sel = [t for t in cand if C.BPW_VALUE.get(t, 0.0) > cur_b]
                else:
                    sel = [t for t in cand if C.BPW_VALUE.get(t, 0.0) < cur_b]
                if sel:
                    cand = sel
                else:
                    continue      # 该方向没有候选，跳过此张量

            if cfg.no_revisit:
                fresh = [t for t in cand if t not in self.tried[s.name]]
                if not fresh:
                    fresh = cand
                g[s.name] = self.rng.choice(fresh)
                n_changed += 1
            else:
                g[s.name] = self.rng.choice(cand)
                n_changed += 1

        # 补足到 tmin：随机再改几个
        if n_changed < tmin:
            rest = [s for s in self.quant_slots if s.name not in
                    {k for k in g}]
            for s in order:
                if n_changed >= tmin:
                    break
                allowed = s.allowed_types()
                near = C.neighboring_types(
                    g[s.name], allowed, hops=hops,
                    max_bpw_span=getattr(cfg, "max_bpw_span", None))
                cand = [t for t in near if t != g[s.name]]
                if not cand:
                    continue
                if up_only:
                    cb = C.BPW_VALUE.get(g[s.name], 0.0)
                    cand = [t for t in cand if C.BPW_VALUE.get(t, 0) > cb] or cand
                elif down_only:
                    cb = C.BPW_VALUE.get(g[s.name], 0.0)
                    cand = [t for t in cand if C.BPW_VALUE.get(t, 0) < cb] or cand
                g[s.name] = self.rng.choice(cand)
                n_changed += 1

        return g

    # -------------------------------------------------- 主循环

    def seed_population(self, seeds: list[dict] | None = None):
        """生成初始种群。seeds 是外部给的起点（如 llama.cpp 动态量化的结果）。"""
        self.population = []
        self.generation = 0

        if seeds:
            for s in seeds:
                ind = Individual(dict(s))
                ind.size = self.size_of(ind.genes)
                self.population.append(ind)

        while len(self.population) < self.cfg.population:
            ind = Individual(self.random_genes())
            ind.size = self.size_of(ind.genes)
            self.population.append(ind)

    def step(self):
        """跑一代。"""
        cfg = self.cfg

        # 评估还没算过 KL 的个体
        self.evaluate([i for i in self.population if i.kl is None],
                      tag=f"gen {self.generation}")

        # 必须排序：后面 src_pool[0] 要取真正最优的（fitness 最大）
        valid = sorted([i for i in self.population if i.kl is not None],
                       key=lambda x: x.fitness, reverse=True)
        if not valid:
            self.log("  本代无有效个体，停止")
            self.stopped = True
            return

        valid.sort(key=lambda x: x.fitness, reverse=True)
        self.population = valid

        # 记录本代最优
        gen_best = valid[0]
        improved = False
        if self.best is None or gen_best.fitness > self.best.fitness:
            improved = True
            self.best = Individual(dict(gen_best.genes), gen_best.size,
                                   gen_best.kl, gen_best.fitness, gen_best.feasible)

        if improved:
            self._no_improve = 0
        else:
            self._no_improve = getattr(self, "_no_improve", 0) + 1

        self.history.append({
            "gen": self.generation,
            "best_size_mib": gen_best.size / 1048576.0,
            "best_kl": gen_best.kl,
            "feasible": gen_best.feasible,
            "evals": self.total_evals,
            "elapsed": time.time() - self.started_at,
            "no_improve": self._no_improve,
        })
        self.log(f"  第 {self.generation} 代: size={gen_best.size/1048576:.1f}MiB "
                 f"kl={gen_best.kl:.6f} feasible={gen_best.feasible}"
                 f"{'' if improved else f'  (连续 {self._no_improve} 代无改进)'}")

        self.on_progress(generation=self.generation, evaluated=self.total_evals,
                         best=self.best, history=self.history,
                         elapsed=time.time() - self.started_at)

        # ---- 停止条件 ----
        elapsed = time.time() - self.started_at
        if cfg.generations is not None and self.generation >= cfg.generations - 1:
            self.log("  达到设定代数，停止")
            self.stopped = True
            return
        if cfg.max_seconds is not None and elapsed >= cfg.max_seconds:
            self.log(f"  已达时长上限 {cfg.max_seconds:.0f}s，停止")
            self.stopped = True
            return
        if cfg.patience is not None and self._no_improve >= cfg.patience:
            self.log(f"  连续 {cfg.patience} 代无改进，停止")
            self.stopped = True
            return

        # 生成下一代
        # 精英数不能超过「种群-1」，否则永远不产生新个体；
        # valid 为空时退回用全体（否则 next_pop 为空，tournament 无意义）
        src_pool = valid if valid else sorted(
            self.population, key=lambda x: x.fitness, reverse=True)
        n_elite = max(0, min(cfg.elitism, cfg.population - 1, len(src_pool)))
        next_pop = [Individual(dict(i.genes), i.size, i.kl, i.fitness, i.feasible)
                    for i in src_pool[:n_elite]]

        # 种群主体：复制最优个体，各自变异（用户要求的方式）
        champion = src_pool[0] if src_pool else None
        while len(next_pop) < cfg.population:
            if champion is None:
                genes = self.random_genes()
                ind = Individual(genes)
                ind.size = self.size_of(genes)
                next_pop.append(ind)
                continue

            # 以最优个体为母本（不再用 tournament + crossover）
            # ---- 变异，超标立即重试 ----
            tgt_bytes = None
            if cfg.mode == "min_kl" and cfg.target_size_mib:
                tgt_bytes = int(cfg.target_size_mib * 1048576)

            sz_ok = False
            for _attempt in range(12):
                # 每次重试都从母本重新开始（保证起点一致）
                genes = dict(champion.genes)

                # ---- 决定变异方向与方式 ----
                up_only = down_only = False
                rate = None
                use_swap = False

                if cfg.mode == "min_kl" and cfg.target_size_mib:
                    tgt_b = int(cfg.target_size_mib * 1048576)
                    cur_b = self.size_of(genes)
                    budget = tgt_b - cur_b
                    # 预算够改一个最小张量（假设 >= 32 KiB）则直接升档
                    if budget > 32 * 1024:
                        use_swap = False
                        up_only = True
                        room = budget / max(tgt_b, 1)
                        rate = max(0.03, min(0.5, room * 4.0))
                    else:
                        # 预算几乎为零 -> 置换（降一些、升一些，净体积不变）
                        use_swap = True
                elif cfg.mode == "min_size" and cfg.target_kl is not None:
                    kl_ref = champion.kl
                    if kl_ref is None or kl_ref > cfg.target_kl:
                        up_only = True
                    else:
                        down_only = True
                        room = (cfg.target_kl - kl_ref) / max(cfg.target_kl, 1e-9)
                        rate = max(0.15, min(0.9, 0.15 + 0.75 * room))
                else:
                    up_only = True

                if use_swap:
                    genes = self.mutate_swap(genes,
                                             n_swap=max(4, cfg.tensors_max // 4))
                elif cfg.mode == "min_kl" and cfg.target_size_mib and not down_only:
                    tgt_b = int(cfg.target_size_mib * 1048576)
                    budget = tgt_b - self.size_of(genes)
                    if budget > 0:
                        genes = self.mutate_budget(genes, int(budget * 0.9))
                    else:
                        genes = self.mutate(genes, down_only=True, rate=0.5)
                else:
                    genes = self.mutate(genes, up_only=up_only,
                                        down_only=down_only, rate=rate)

                # 超标检查：不及格就重来
                if tgt_bytes is None:
                    sz_ok = True
                    break
                if self.size_of(genes) <= tgt_bytes:
                    sz_ok = True
                    break

            if not sz_ok:
                # 重试用尽：退回母本并强制降档，保证一定达标
                genes = dict(champion.genes)
                for _r in range(6):
                    genes = self.mutate(genes, down_only=True, rate=0.6)
                    if tgt_bytes is None or self.size_of(genes) <= tgt_bytes:
                        break

            ind = Individual(genes)
            ind.size = self.size_of(genes)
            next_pop.append(ind)

        self.population = next_pop
        self.generation += 1

    def run(self):
        """跑完整个进化。支持暂停/中止。"""
        self.started_at = time.time()
        while not self.stopped:
            if self.paused:
                time.sleep(0.2)
                continue
            self.save_state()
            self.step()
        self.save_state()
        self.log(f"完成，共评估 {self.total_evals} 次，"
                 f"耗时 {time.time()-self.started_at:.0f}s")
        return self.best

    # -------------------------------------------------- 断点续跑

    def state_path(self):
        return self.workdir / "state.json"

    def save_state(self):
        d = {
            "mode": self.cfg.mode,
            "target_kl": self.cfg.target_kl,
            "target_size_mib": self.cfg.target_size_mib,
            "generation": self.generation,
            "total_evals": self.total_evals,
            "population": [i.to_json() for i in self.population],
            "best": self.best.to_json() if self.best else None,
            "history": self.history,
            "tried": {k: sorted(v) for k, v in self.tried.items()},
            "kl_cache": [list(k) + [v] for k, v in self._kl_cache.items()],
            "elapsed": time.time() - self.started_at,
        }
        tmp = self.state_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.state_path())

    def load_state(self) -> bool:
        p = self.state_path()
        if not p.exists():
            return False
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            self.log(f"读取进度失败: {e}")
            return False

        # 参数一致性校验：模式或目标变了就不能续跑（否则新参数被忽略）
        saved_mode = d.get("mode")
        cfg = self.cfg
        mismatch = []
        if saved_mode is not None and saved_mode != cfg.mode:
            mismatch.append(f"优化模式 {saved_mode} -> {cfg.mode}")
        if d.get("target_kl") != cfg.target_kl:
            mismatch.append(f"目标KL {d.get('target_kl')} -> {cfg.target_kl}")
        if d.get("target_size_mib") != cfg.target_size_mib:
            mismatch.append(
                f"目标体积 {d.get('target_size_mib')} -> {cfg.target_size_mib}")
        if mismatch:
            self.log("进度文件与当前参数不一致，已忽略旧进度（重新开始）：")
            for m in mismatch:
                self.log(f"    {m}")
            return False

        self.generation = d.get("generation", 0)
        self.total_evals = d.get("total_evals", 0)
        self.population = [Individual.from_json(x) for x in d.get("population", [])]
        self.best = Individual.from_json(d["best"]) if d.get("best") else None
        self.history = d.get("history", [])
        self.tried = {k: set(v) for k, v in d.get("tried", {}).items()}
        for s in self.quant_slots:
            self.tried.setdefault(s.name, set())
        self._kl_cache = {}
        for row in d.get("kl_cache", []):
            try:
                k = tuple(tuple(x) if isinstance(x, list) else x for x in row[:-1])
                self._kl_cache[tuple(sorted(tuple(p) if isinstance(p, list) else p
                                            for p in row[:-1]))] = row[-1]
            except Exception:
                pass
        self.log(f"已恢复进度：第 {self.generation} 代，已评估 {self.total_evals} 次")
        return True

    # -------------------------------------------------- 导出

    def export(self, out_path) -> Path:
        """把最优个体写成最终 GGUF。

        重要：导出必须用紧凑布局（不带稀疏空洞），否则文件体积是
        BF16 预留值（3.34 GiB）而不是真实量化大小。
        所以这里临时用 Assembler，不用 SparseAssembler。
        """
        if self.best is None:
            raise RuntimeError("还没有最优个体，先跑几代")
        out = Path(out_path)
        if out.exists():
            out.unlink()

        asm_export = self.asm
        try:
            # 优先用紧凑的 Assembler
            import ga_core as _C
            asm_export = _C.Assembler(self.asm.reader, self.asm.slots,
                                      self.asm.pool, log=self.log)
        except Exception:
            asm_export = self.asm       # 退化：至少能导出

        asm_export.assemble(self.best.genes, out)
        sz = out.stat().st_size / 1048576
        expect = self.size_of(self.best.genes) / 1048576
        self.log(f"已导出 {out}  ({sz:.1f} MiB, KL={self.best.kl})")
        if abs(sz - expect) > 32:
            self.log(f"  [警告] 导出体积 {sz:.1f} MiB 与预期 "
                     f"{expect:.1f} MiB 不符（可能含稀疏空洞）")
        return out
