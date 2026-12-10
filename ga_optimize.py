"""ga_optimize.py -- 逐张量量化优化器（命令行）

以 F16 原始模型为基准（KL=0），在目标体积约束下最小化 KL。

用法：
  python ga_optimize.py --src <F16.gguf> --imatrix <imatrix.gguf> \
      --calib <语料.txt> --workdir <工作目录> \
      --target-mib 700 [--tolerance 0.05] \
      [--rounds 3] [--iters-per-round 200] \
      [--out <输出.gguf>]

核心方法：
  1. 基准 = F16 原始模型（KL=0）
  2. 逐张量灵敏度：对每个 (张量, 类型) 实测 KL 变化
  3. 贪心迭代：按灵敏度排序尝试改动，实测验证，只接受改善
  4. 体积约束：目标 ±tolerance，超上限的改动拒绝
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf_lite
import ga_core as C
import ga_sparse as SP
from ga_sensitivity_fast import FastSensitivity


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="逐张量量化优化：原始模型为基准，目标体积约束下最小化 KL")
    p.add_argument("--src", required=True, help="F16 原始 GGUF")
    p.add_argument("--imatrix", required=True, help="imatrix.gguf")
    p.add_argument("--calib", required=True, help="校准语料 txt")
    p.add_argument("--workdir", required=True, help="工作目录（内存盘最佳）")
    p.add_argument("--target-mib", type=float, required=True, help="目标体积 MiB")
    p.add_argument("--tolerance", type=float, default=0.005,
                   help="体积误差范围（默认 0.005 = 0.5%%）；最终收尾用")
    p.add_argument("--over-tol", type=float, default=None,
                   help="超过目标的最大比例（默认自动=最大非词表层BF16体积/目标）")
    p.add_argument("--under-tol", type=float, default=None,
                   help="低于目标的最大比例（默认自动=最大非词表层BF16体积/目标）")
    p.add_argument("--base-type", default=None,
                   help="起始量化类型（默认根据目标体积自动选择）")
    p.add_argument("--rounds", type=int, default=3, help="贪心轮数")
    p.add_argument("--iters-per-round", type=int, default=0,
                   help="每轮最多尝试的候选数（0=自动=张量数×类型数）")
    p.add_argument("--out", default=None, help="输出 GGUF 路径")
    p.add_argument("--chunks", type=int, default=4, help="KL chunks")
    p.add_argument("--devices", default="0", help="GPU 编号（默认只用 CUDA0=V100；P100 不支持部分新量化类型）")
    p.add_argument("--workers", type=int, default=8, help="并行评估数（默认8，充分利用GPU）")
    p.add_argument("--cand-dir", default="Z:\\ga_opt_cand",
                   help="候选文件目录（默认 F:\\ga_opt_cand；内存盘稀疏会爆）")
    p.add_argument("--no-kquant", action="store_true",
                   help="禁用 K-quant 混合档（默认启用；Q2_K~Q6_K 可参与优化）")
    p.add_argument("--enable-q2_0", action="store_true",
                   help="启用 Q2_0（三值/特殊模型专用，通用 LLM 默认禁用）")
    p.add_argument("--no-iq", action="store_true",
                   help="禁用 IQ 系列（只用标准量化；KL 不依赖 imatrix，不易过拟合）")
    p.add_argument("--disable-tq", action="store_true",
                   help="禁用 TQ1_0（默认启用；体积更小）")
    p.add_argument("--enable-tq2", action="store_true",
                   help="启用 TQ2_0（解码更快但体积大约+22%%，精度与TQ1_0相同）")
    p.add_argument("--enable-nvfp4", action="store_true",
                   help="启用 NVFP4（原版 llama.cpp 不能加载，仅补丁版可用）")
    p.add_argument("--no-rebuild", action="store_true",
                   help="不重建灵敏度表（用已有的 sensitivity.json）")
    p.add_argument("--resume", action="store_true",
                   help="从 opt_best.json 的 genes 续跑（断点恢复）")
    return p.parse_args()


def build_sensitivity(R, wd: Path, no_rebuild: bool):
    """生成或加载灵敏度表。"""
    sf = wd / "sensitivity.json"
    if sf.exists():
        d = json.loads(sf.read_text(encoding="utf-8"))
        n = len(d.get("results", {}))
        log(f"已有灵敏度表 {sf}（{n} 条），不补测缺失组合")
        return sf

    log(f"构建灵敏度表（{len(R.slots)} 张量 × 类型）…")
    types = [t for t in C.active_candidate_types()
             if t not in ("F16", "BF16")]
    names = [s.name for s in R.slots
             if s.quantizable and s.n_per_row % 256 == 0]
    total = len(names) * len(types)
    log(f"共 {total} 组合，每组合约 7 秒（时间无限慢慢跑）")

    done = {}
    if sf.exists():
        try:
            done = json.loads(sf.read_text(encoding="utf-8")).get("results", {})
            log(f"断点续测：已有 {len(done)} 个")
        except Exception:
            done = {}

    t0 = time.time()
    n = 0
    for name in names:
        for tp in types:
            key = f"{name}|{tp}"
            if tp == R.base_genes.get(name):
                continue
            if key in done and done[key].get("kl") is not None:
                continue
            done[key] = R.measure(name, tp)
            n += 1
            if n % 20 == 0:
                sf.write_text(json.dumps({
                    "base_type": R.base_type, "kl_base": R.kl_base,
                    "results": done}, ensure_ascii=False), encoding="utf-8")
                ok = sum(1 for v in done.values() if v.get("kl") is not None)
                rate = n / max(1, time.time() - t0)
                eta = (total - ok) / max(rate, 1e-6) / 3600
                log(f"{ok}/{total}  新增 {n}  {rate*60:.1f} 个/分  "
                    f"剩余约 {eta:.1f} 小时")
    sf.write_text(json.dumps({
        "base_type": R.base_type, "kl_base": R.kl_base,
        "results": done}, ensure_ascii=False), encoding="utf-8")
    log(f"灵敏度表完成，耗时 {(time.time()-t0)/3600:.2f} 小时")
    return sf


def load_candidates(sf: Path, kl_base: float, genes: dict, allowed_types=None):
    """从灵敏度表生成候选列表（按 ΔKL 排序）。"""
    d = json.loads(sf.read_text(encoding="utf-8"))
    flat = []
    for key, v in d["results"].items():
        if v.get("kl") is None:
            continue
        name, tp = key.rsplit("|", 1)
        if genes.get(name) == tp:
            continue
        if allowed_types is not None and tp not in allowed_types:
            continue
        delta = v["kl"] - kl_base
        if delta < 0:
            flat.append((delta, name, tp))
    flat.sort()
    return flat


def assemble_config(R, asm, genes, src, out_path):
    """把 genes 配置组装成 GGUF。"""
    if out_path.exists():
        out_path.unlink()
    asm.prepare(genes, out_path)
    st = asm._state[str(out_path)]
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    for s in R.slots:
        tn = genes[s.name]
        if not s.quantizable:
            data = bytes(mm[s.src_off:s.src_off + s.src_nbytes])
        else:
            data = R._encode(s.name, tn)
        if data is None:
            continue
        SP.write_at(out_path, st["head_len"] + st["data_off"][s.name], data)
        # 混合档（Q2_K~Q6_K）：写入 tensor_info 的必须是实际子类型，
        # 否则 llama.cpp 按档位类型解码实际字节 → KL=nan
        try:
            actual = C.actual_type_for(s, tn)
            if not isinstance(actual, str):
                actual = getattr(actual, "name", str(actual))
        except Exception:
            actual = tn
        SP.write_at(out_path, st["ti_pos"][s.name],
                    struct.pack("<I", int(C.type_of(actual))))
    return st


def main():
    a = parse_args()
    # K-quant (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K) 是 llama.cpp 混合档位，
    # 与逐张量精确控制冲突，默认从候选中排除
    if a.no_kquant or a.no_iq:
        from ga_core import KQUANT_TYPES, IQ_TYPES
        import ga_core as _C
        _orig_active = _C.active_candidate_types
        def _filtered():
            ts = _orig_active()
            if a.no_kquant:
                ts = [t for t in ts if t not in KQUANT_TYPES]
            if a.no_iq:
                ts = [t for t in ts if t not in IQ_TYPES]
            return ts
        _C.active_candidate_types = _filtered
    C.set_q2_0_enabled(a.enable_q2_0)
    C.set_ternary_enabled(not a.disable_tq)
    C.set_tq2_enabled(a.enable_tq2)
    C.set_nvfp4_enabled(a.enable_nvfp4)
    if a.enable_nvfp4:
        log("已启用 NVFP4（需要补丁版 llama.cpp）")
    wd = Path(a.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    devices = tuple(int(x) for x in str(a.devices).split(",") if x.strip())

    # 容差：默认 = 最大非词表层的 BF16 体积（模型自适应）
    lr0 = gguf_lite.LiteReader(a.src)
    slots0 = C.build_slots(lr0)
    nonvocab = [sl for sl in slots0
                if not any(k in sl.name.lower()
                           for k in ("token_embd", "lm_head", "output.weight"))]
    max_layer = max(nonvocab, key=lambda sl: sl.nrows * sl.n_per_row)
    window_bytes = max_layer.nrows * max_layer.n_per_row * 2    # BF16
    window_mib = window_bytes / 1048576
    auto_tol = window_mib / a.target_mib

    over_tol = a.over_tol if a.over_tol is not None else auto_tol
    under_tol = a.under_tol if a.under_tol is not None else auto_tol
    lo_mib = a.target_mib * (1 - under_tol)
    hi_mib = a.target_mib * (1 + over_tol)
    log(f"自适应容差：最大非词表层 {max_layer.name} BF16 = {window_mib:.2f} MiB "
        f"(= {auto_tol*100:.2f}% of {a.target_mib:.0f} MiB)")
    log(f"目标 {a.target_mib:.1f} MiB，允许范围 {lo_mib:.1f}~{hi_mib:.1f} MiB "
        f"(-{under_tol*100:.2f}% / +{over_tol*100:.2f}%)")

    # --no-iq：基准也必须是非 IQ 类型（忽略用户传的 IQ 基准）
    if a.no_iq and a.base_type is not None:
        import ga_core as _C0
        if a.base_type in _C0.IQ_TYPES:
            log(f"--no-iq: 忽略用户指定基准 {a.base_type}（IQ 类型）")
            a.base_type = None

    # 自动选基准类型：根据目标体积选最接近（略低）的全模型量化体积
    if a.base_type is None:
        sf0 = wd / "sensitivity.json"
        auto = None
        if sf0.exists():
            try:
                d0 = json.loads(sf0.read_text(encoding="utf-8"))
                from collections import defaultdict
                ds = defaultdict(list)
                for key, v in d0["results"].items():
                    if v.get("dsize") is not None:
                        nm, tp = key.rsplit("|", 1)
                        ds[tp].append(v["dsize"])
                # 用 IQ3_XXS 作参考体积（从 fast_base 或固定估算）
                ref = 673 * 1048576
                # K-quant 是 llama.cpp 混合档位，与逐张量控制冲突。
                # 低于 4bpw 只用 IQ 系列（纯量化类型）。
                KQUANTS = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K"}
                import ga_core as _Ci
                cands = [(tp, ref + sum(v)) for tp, v in ds.items()
                         if len(v) >= 200
                         and (a.no_kquant or tp not in KQUANTS)
                         and (not a.no_iq or tp not in _Ci.IQ_TYPES)]
                if not a.no_iq:
                    cands.append(("IQ3_XXS", ref))
                # 选体积最接近目标的档（避免 avg_kl 失真：
                # 单张量 ΔKL 表反映的是边际量，不能代表全模型 KL）
                target_b = a.target_mib * 1048576
                if a.no_iq:
                    # 官方实测全模型体积表（MiB）——dsize 累加会失真
                    official = {"Q1_0":319.2, "Q2_0":559.4, "Q2_K":639.5,
                                "Q3_K":812.9, "MXFP4":986.4, "Q4_K":1039.8,
                                "Q4_0":1039.8, "Q4_1":1146.5, "Q5_0":1253.3,
                                "Q5_K":1253.3, "Q5_1":1360.0, "Q6_K":1480.1,
                                "Q8_0":1893.8}
                    # 直接用官方实测体积表，不依赖灵敏度表的 dsize
                    avail = [t for t in official
                             if (a.enable_q2_0 or t != "Q2_0")
                             and (not a.no_kquant or t not in KQUANTS)
                             and t in set(C.active_candidate_types())]
                    auto = min(avail, key=lambda t: abs(official[t] - a.target_mib))
                else:
                    auto = min(cands, key=lambda x: abs(x[1] - target_b))[0]
            except Exception:
                pass
        a.base_type = auto or "IQ3_XXS"
        log(f"自动选择基准类型: {a.base_type}（目标 {a.target_mib:.0f} MiB）")

    # 评估器
    R = FastSensitivity(a.src, a.imatrix, a.calib, wd,
                        base_type=a.base_type, chunks=a.chunks,
                        devices=devices, workers=a.workers, log=log)

    # 断点恢复：把 opt_best.json 的 genes 作为起点
    resume_genes = None
    if a.resume:
        bf = wd / "opt_best.json"
        if bf.exists():
            try:
                resume_genes = json.loads(bf.read_text(encoding="utf-8"))["genes"]
                log(f"断点恢复: {bf}, KL={json.loads(bf.read_text(encoding='utf-8')).get('kl')}")
            except Exception as e:
                log(f"断点读取失败: {e}，从头开始")
        else:
            log("无 opt_best.json，从头开始")

    # 基准文件
    asm = C.SparseAssembler(R.lr, R.slots, None, log=log)
    base_file = wd / "opt_base.gguf"
    if a.resume and resume_genes is not None and base_file.exists():
        base_file.unlink()   # 强制按断点 genes 重建
    if not base_file.exists():
        log("构建基准配置…")
        genes = dict(resume_genes) if resume_genes else dict(R.base_genes)
        assemble_config(R, asm, genes, a.src, base_file)
    else:
        genes = dict(resume_genes) if resume_genes else dict(R.base_genes)

    R.base = base_file
    R.kl_base = R.ev.eval_one(base_file)
    # 关键：设置 base_state 供 measure() 用
    R.base_state = dict(asm._state[str(base_file)]) if str(base_file) in asm._state else {}
    if not R.base_state:
        # 重建 state（文件已存在但 state 丢失）
        assemble_config(R, asm, genes, a.src, base_file)
        R.base_state = dict(asm._state[str(base_file)])
    cur_kl = R.kl_base

    # 紧凑布局真实大小（精确）：提前定义，供基准和收尾共用
    _tmp_pool = type("P", (), {"get": lambda *a: b"", "has": lambda *a: True})()
    _tmp_asm = C.Assembler(R.lr, R.slots, _tmp_pool, log=lambda m: None)

    def compact_size_of(g):
        _, wsz = _tmp_asm.compute_layout(g)
        return _tmp_asm._head_size(g) + wsz

    base_size = compact_size_of(genes)
    log(f"基准 KL={cur_kl:.6f}, 体积 {base_size/1048576:.1f} MiB")

    # 灵敏度表
    sf = build_sensitivity(R, wd, a.no_rebuild)

    # 贪心轮次
    trial = wd / "opt_trial.gguf"
    best_file = wd / "opt_best.json"

    for rnd in range(a.rounds):
        log(f"=== 第 {rnd+1}/{a.rounds} 轮贪心（批量并行） ===")
        _allowed = set(C.active_candidate_types())
        if a.no_iq:
            # 旧灵敏度表的 kl 是 IQ3_XXS 基准下的，对 Q2_K 等非 IQ 基准不适用。
            # 生成全量候选：每个可量化张量 × 每种允许类型，按体积效率排序。
            flat = []
            bpw = {t: C.BPW_VALUE.get(t, 4) for t in _allowed}
            for name, cur_tp in genes.items():
                if name not in R.by_name or not R.by_name[name].quantizable:
                    continue
                for tp in _allowed:
                    if tp == cur_tp:
                        continue
                    # delta 用 bpw 差近似（负=降档省体积，正=升档）
                    flat.append(((bpw[tp] - bpw.get(cur_tp, 4)) * 0.001, name, tp))
            flat.sort()
            log(f"--no-iq 模式：生成 {len(flat)} 个全量候选（不依赖 IQ 灵敏度表）")
        else:
            flat = load_candidates(sf, R.kl_base, genes, allowed_types=_allowed)
        iters = a.iters_per_round
        if iters <= 0:
            n_types = len(C.active_candidate_types())
            n_q = sum(1 for s0 in R.slots if s0.quantizable and s0.n_per_row % 256 == 0)
            iters = n_q * n_types
        log(f"候选 {len(flat)} 个，本轮最多尝试 {iters} 个 "
            f"(张量×类型 = {sum(1 for s0 in R.slots if s0.quantizable and s0.n_per_row%256==0)}×{len(C.active_candidate_types())})")

        # 确保基准文件 state 存在
        if str(base_file) not in asm._state:
            assemble_config(R, asm, genes, a.src, base_file)
        st = asm._state[str(base_file)]

        accepted = 0
        t0 = time.time()
        # 候选放内存盘 Z:，copyfile 后变成紧凑（约 650 MiB/个）
        # 批量 = workers，充分利用 GPU 并行
        batch = max(2, a.workers)
        tried = set()

        for batch_start in range(0, min(iters, len(flat)), batch):
            batch_items = []
            batch_paths = []
            batch_gen = []

            # 批量生成候选文件
            for delta, name, tp in flat[batch_start:batch_start + batch]:
                if genes.get(name) == tp or (name, tp) in tried:
                    continue
                tried.add((name, tp))
                # 体积约束
                s0 = R.by_name[name]
                try:
                    old_sz = s0.nbytes_for(C.type_of(genes[name]))
                    new_sz = s0.nbytes_for(C.type_of(tp))
                except Exception:
                    continue
                new_size = base_size + new_sz - old_sz
                if new_size > hi_mib * 1048576:
                    continue

                cd = Path(a.cand_dir)
                cd.mkdir(parents=True, exist_ok=True)
                pf = cd / f"opt_cand_{len(batch_paths)}.gguf"
                if pf.exists():
                    pf.unlink()
                # 不用 copyfile（稀疏复制会膨胀成 3.34GiB）
                # 直接构建稀疏骨架 + 写全部张量（编码有缓存，很快）
                asm.prepare(trial_genes := dict(genes), pf)
                pst = asm._state[str(pf)]
                mm = np.memmap(a.src, dtype=np.uint8, mode="r")
                for s0 in R.slots:
                    tn = trial_genes[s0.name]
                    if not s0.quantizable:
                        data = bytes(mm[s0.src_off:s0.src_off + s0.src_nbytes])
                    else:
                        data = R._encode(s0.name, tn)
                    if data is None:
                        continue
                    SP.write_at(pf, pst["head_len"] + pst["data_off"][s0.name], data)
                    try:
                        act = C.actual_type_for(s0, tn)
                        if not isinstance(act, str):
                            act = getattr(act, "name", str(act))
                    except Exception:
                        act = tn
                    SP.write_at(pf, pst["ti_pos"][s0.name],
                                struct.pack("<I", int(C.type_of(act))))
                # 改目标张量
                data = R._encode(name, tp)
                SP.write_at(pf, pst["head_len"] + pst["data_off"][name], data)
                try:
                    act = C.actual_type_for(R.by_name[name], tp)
                    if not isinstance(act, str):
                        act = getattr(act, "name", str(act))
                except Exception:
                    act = tp
                SP.write_at(pf, pst["ti_pos"][name],
                            struct.pack("<I", int(C.type_of(act))))
                batch_paths.append(pf)
                batch_gen.append((name, tp, new_size))

            if not batch_paths:
                continue

            # 并行评估整批
            kls = R.ev.eval_batch(batch_paths)
            for (name, tp, new_size), kl, pf in zip(batch_gen, kls, batch_paths):
                try:
                    pf.unlink()
                except OSError:
                    pass
                if kl is not None and kl < cur_kl - 1e-6:
                    genes[name] = tp
                    cur_kl = kl
                    base_size = new_size
                    accepted += 1
                    best_file.write_text(json.dumps({
                        "genes": genes, "kl": cur_kl,
                        "size_mib": base_size / 1048576,
                        "target_mib": a.target_mib,
                    }, ensure_ascii=False), encoding="utf-8")
                    log(f"  ✓ {name}|{tp}: KL {cur_kl:.6f}  "
                        f"{base_size/1048576:.1f} MiB")

            # 接受了改动 -> 重建基准文件
            if any(kl is not None and kl < cur_kl + 1e-6
                   for kl in kls):
                assemble_config(R, asm, genes, a.src, base_file)
                st = asm._state[str(base_file)]

            log(f"  批次 {batch_start//batch+1}: "
                f"已尝试 {min(batch_start+batch, iters)}, "
                f"接受 {accepted}, KL {cur_kl:.6f}, "
                f"耗时 {(time.time()-t0)/60:.1f} 分")

        log(f"第 {rnd+1} 轮完成：接受 {accepted} 个改动，"
            f"KL={cur_kl:.6f}, 体积 {base_size/1048576:.1f} MiB, "
            f"耗时 {(time.time()-t0)/60:.1f} 分钟")
        if accepted == 0:
            log("本轮无改进，停止")
            break

    base_size = compact_size_of(genes)

    # ---- 精确收尾：降到 +over_tol 以内即可（非对称容差） ----
    final_lo = a.target_mib * (1 - under_tol)
    final_hi = a.target_mib * (1 + over_tol)
    base_size = compact_size_of(genes)
    log(f"精确收尾：{base_size/1048576:.2f} → "
        f"{final_lo:.1f}~{final_hi:.1f} MiB")

    finish_file = wd / "finish_try.gguf"

    def try_change(name, tp, g):
        """试一个改动，返回 (kl, real_size) 或 None。"""
        g2 = dict(g)
        g2[name] = tp
        assemble_config(R, asm, g2, a.src, finish_file)
        kl2 = R.ev.eval_one(finish_file)
        if kl2 is None:
            return None
        return kl2, compact_size_of(g2), g2

    # 阶段1：降到 final_hi（+over_tol）以内即可，不过度降档
    for _step in range(80):
        if base_size <= int(final_hi * 1048576):
            break
        need = base_size - int(final_hi * 1048576)

        # 收集所有降档候选，按【绝对 KL 损失】排序（不是效率！）
        downs = []
        for name, cur_tp in genes.items():
            if name not in R.by_name or not R.by_name[name].quantizable:
                continue
            sl = R.by_name[name]
            try:
                cb = C.BPW_VALUE.get(cur_tp, 4)
                cbytes = sl.nbytes_for(C.type_of(cur_tp))
            except Exception:
                continue
            for tp in C.neighboring_types(
                    cur_tp,
                    [t for t in sl.allowed_types()
                     if t in set(C.active_candidate_types())],
                    hops=1):
                if C.BPW_VALUE.get(tp, 4) >= cb:
                    continue
                try:
                    nbytes = sl.nbytes_for(C.type_of(tp))
                except Exception:
                    continue
                saved = cbytes - nbytes
                if 0 < saved <= need * 2:
                    downs.append((saved, name, tp))
        downs.sort(reverse=True)   # 大省体积优先（快速降下来）

        best = None
        for saved, name, tp in downs[:40]:
            r = try_change(name, tp, genes)
            if r is None:
                continue
            kl2, sz2, g2 = r
            dkl = kl2 - cur_kl
            # 目标：用最小 KL 损失降到目标以下
            score = dkl / max(saved / 1048576, 0.01)
            if best is None or score < best[0]:
                best = (score, dkl, saved, name, tp, kl2, sz2, g2)

        if best is None:
            break
        _, dkl, saved, name, tp, kl2, sz2, g2 = best
        genes, cur_kl, base_size = g2, kl2, sz2
        log(f"  粗降 ↓ {name}|{tp}: {base_size/1048576:.2f} MiB, "
            f"KL {cur_kl:.6f} (+{dkl:.5f})")

    # 阶段2：从下方升到目标中心（target_mib）
    target_center = int(a.target_mib * 1048576)
    for _step in range(60):
        if base_size >= target_center:
            break
        room = target_center - base_size

        ups = []
        for name, cur_tp in genes.items():
            if name not in R.by_name or not R.by_name[name].quantizable:
                continue
            sl = R.by_name[name]
            try:
                cb = C.BPW_VALUE.get(cur_tp, 4)
                cbytes = sl.nbytes_for(C.type_of(cur_tp))
            except Exception:
                continue
            for tp in C.neighboring_types(
                    cur_tp,
                    [t for t in sl.allowed_types()
                     if t in set(C.active_candidate_types())],
                    hops=1):
                if C.BPW_VALUE.get(tp, 4) <= cb:
                    continue
                try:
                    nbytes = sl.nbytes_for(C.type_of(tp))
                except Exception:
                    continue
                cost = nbytes - cbytes
                if 0 < cost <= room:
                    ups.append((cost, name, tp))
        ups.sort()   # 小花体积优先

        best = None
        for cost, name, tp in ups[:40]:
            r = try_change(name, tp, genes)
            if r is None:
                continue
            kl2, sz2, g2 = r
            if sz2 > target_center:
                continue
            gain = cur_kl - kl2
            score = gain / max(cost / 1048576, 0.01)
            if best is None or score > best[0]:
                best = (score, gain, cost, name, tp, kl2, sz2, g2)

        if best is None:
            break
        _, gain, cost, name, tp, kl2, sz2, g2 = best
        genes, cur_kl, base_size = g2, kl2, sz2
        log(f"  精调 ↑ {name}|{tp}: {base_size/1048576:.2f} MiB, "
            f"KL {cur_kl:.6f} (-{gain:.5f})")

    log(f"收尾完成: {base_size/1048576:.2f} MiB, KL {cur_kl:.6f}")

    # 导出：必须用紧凑 Assembler（SparseAssembler 产出的文件带空洞，
    # 逻辑大小恒为 3.34 GiB，不能作为交付物）
    out = Path(a.out) if a.out else wd / "optimized.gguf"
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"导出紧凑模型 {out} …")

    class _BytesPool:
        """给紧凑 Assembler 用的最小 pool 接口。"""
        def __init__(self, runner, src_path):
            self.R = runner
            self.src = src_path
            self.cache = {}
            self._mm = np.memmap(src_path, dtype=np.uint8, mode="r")

        def get(self, name, tname):
            k = (name, tname)
            if k not in self.cache:
                sl = self.R.by_name[name]
                if not sl.quantizable:
                    self.cache[k] = bytes(
                        self._mm[sl.src_off:sl.src_off + sl.src_nbytes])
                else:
                    qt = C.type_of(tname)
                    self.cache[k] = C.encode_quant(
                        sl, tname, qt, self.R._f32(sl),
                        im_rows=self.R.im_rows)
            return self.cache[k]

        def has(self, name, tname):
            return name in self.R.by_name

    compact = C.Assembler(R.lr, R.slots, _BytesPool(R, a.src), log=log)
    bytes_written = compact.assemble(genes, out)
    logical = out.stat().st_size
    actual = SP.real_size(out)
    log(f"完成！{out}")
    log(f"  写入 {bytes_written/1048576:.2f} MiB, "
        f"逻辑 {logical/1048576:.2f} MiB, 实际 {actual/1048576:.2f} MiB")
    if actual < logical * 0.95:
        log("  [错误] 输出仍是稀疏文件！")
    else:
        log("  ✓ 紧凑格式（非稀疏），可直接交付")
    log(f"  KL={cur_kl:.6f}  类型分布 {dict(Counter(genes.values()).most_common(8))}")

    # 最终 KL 复验（确保导出文件与优化时一致）
    final_kl = R.ev.eval_one(out)
    log(f"  导出文件复验 KL={final_kl}（优化记录 {cur_kl:.6f}）")


if __name__ == "__main__":
    main()
