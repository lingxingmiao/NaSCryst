"""ga_main.py -- 遗传算法量化搜索的命令行入口。

用法示例
--------
# 模式1：目标 KL <= 0.02，求最小体积
python ga_main.py -i model_f16.gguf -w workdir --mode min_size --target-kl 0.02

# 模式2：目标体积 <= 200MiB，求最小 KL
python ga_main.py -i model_f16.gguf -w workdir --mode min_kl --target-size 200

# 断点续跑
python ga_main.py -i model_f16.gguf -w workdir --resume

# 暂停后导出
python ga_main.py -i model_f16.gguf -w workdir --export out.gguf
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf_lite
import ga_core as C
import ga_evolve as E


def find_tools(llama_root: str | None = None):
    """定位 llama.cpp 的可执行文件。"""
    cands = []
    if llama_root:
        cands.append(Path(llama_root))
    cands += [
        Path(r"E:\llama.cpp\build\bin"),
        Path("./llama.cpp/build/bin"),
    ]
    for d in cands:
        perp = d / "llama-perplexity.exe"
        quant = d / "llama-quantize.exe"
        if perp.exists() and quant.exists():
            return str(quant), str(perp)
    raise SystemExit("找不到 llama-quantize.exe / llama-perplexity.exe，请用 --llama-bin 指定")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="遗传算法 GGUF 量化搜索：目标 KL 求最小体积，或目标体积求最小 KL")
    ap.add_argument("-i", "--input", help="原始 GGUF（建议 F16/BF16 高精度）")
    ap.add_argument("-w", "--workdir", default=r"I:\ga_work",
                    help="工作目录（放缓存与进度），默认 I:\\ga_work")
    ap.add_argument("--mode", choices=["min_size", "min_kl"], default="min_size",
                    help="min_size=目标KL下最小体积；min_kl=目标体积下最小KL")
    ap.add_argument("--target-kl", type=float, help="目标 KL 上限（min_size 模式）")
    ap.add_argument("--target-size", type=float, help="目标体积上限 MiB（min_kl 模式）")

    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--elitism", type=int, default=2)
    ap.add_argument("--mutation-rate", type=float, default=0.25)
    ap.add_argument("--crossover-rate", type=float, default=0.7)
    ap.add_argument("--max-evals", type=int, default=None,
                    help="总评估次数上限，不填=不限")
    ap.add_argument("--no-revisit", action="store_true",
                    help="变异只挑该张量尚未试过的类型")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--calib", default="calibration_data.txt",
                    help="校准语料 txt")
    ap.add_argument("--chunks", type=int, default=8, help="KL 评估的 chunk 数")
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--workers", type=int, default=2, help="并行评估进程数")
    ap.add_argument("--devices", default="0", help="GPU 编号，逗号分隔")
    ap.add_argument("--llama-bin", help="llama.cpp 的 bin 目录")

    ap.add_argument("--init-bpw", type=float, default=None,
                    help="初始个体的比特率；min_kl 模式下留空则按目标体积自动反算")
    ap.add_argument("--init-size", type=float, default=None,
                    help="用 llama.cpp --target-size 生成初始个体的体积 MiB")

    ap.add_argument("--resume", action="store_true", help="从 state.json 续跑")
    ap.add_argument("--export", help="只导出当前最优个体到指定文件")
    ap.add_argument("--prewarm", choices=["auto", "yes", "no"], default="auto",
                    help="预处理：先把所有 张量×类型 量化进池（默认 auto=池为空时预热）")
    ap.add_argument("--plan", action="store_true",
                    help="只打印张量计划与预估体积，不跑 GA")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args(argv)

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)

    if args.export:
        if not args.input:
            raise SystemExit("--export 需要同时给 -i（原始模型）以重建张量表")
        quant_exe, perp_exe = find_tools(args.llama_bin)
        eng = _build_engine(args, workdir, log)
        if not eng.load_state():
            raise SystemExit("没有找到进度文件，无法导出")
        eng.export(args.export)
        return 0

    if not args.input:
        raise SystemExit("需要 -i 指定原始模型")

    quant_exe, perp_exe = find_tools(args.llama_bin)
    eng = _build_engine(args, workdir, log)

    # ---- 只打印计划 ----
    if args.plan:
        _print_plan(eng, args, log)
        return 0

    # ---- 预处理：全量预热张量池 ----
    _maybe_prewarm(eng, args, log)

    if args.resume:
        if not eng.load_state():
            log("没有可续跑的进度，从头开始")
            _seed(eng, args, quant_exe, workdir, log)
    else:
        _seed(eng, args, quant_exe, workdir, log)

    # Ctrl+C 不直接退出：先暂停并保存进度，再按一次才停
    state = {"paused": False}

    def on_sigint(signum, frame):
        if not state["paused"]:
            state["paused"] = True
            eng.paused = True
            log("\n[暂停] 当前评估跑完后停下，进度已保存。"
                "再按一次 Ctrl+C 退出；用 --resume 可继续。")
        else:
            log("\n[中止] 正在退出…")
            eng.stopped = True

    try:
        import signal
        signal.signal(signal.SIGINT, on_sigint)
    except (ImportError, ValueError):
        pass

    best = eng.run()
    if best:
        out = workdir / "best.gguf"
        eng.export(out)
        log(f"\n最优: {out}")
        log(f"  体积 {best.size/1048576:.1f} MiB")
        log(f"  KL   {best.kl}")
        log(f"  可行 {best.feasible}")
    return 0


def _print_plan(eng, args, log):
    """打印张量、候选类型、体积区间，以及初始 bpw 的换算结果。"""
    slots = eng.slots
    q = [s for s in slots if s.quantizable]
    log(f"张量总数 {len(slots)}，可量化 {len(q)}，固定 {len(slots)-len(q)}")
    log("")
    log(f"{'tensor':40s} {'src':>6s} {'rows':>6s} 候选类型数")
    log("-" * 78)
    for s in slots[:15]:
        log(f"{s.name:40s} {s.src_type.name:>6s} {s.nrows:6d} "
            f"{len(s.allowed_types()):6d}")
    if len(slots) > 15:
        log(f"... 其余 {len(slots)-15} 个省略")
    log("-" * 78)

    # 体积区间：全部最低 / 全部最高
    lo = sum(s.nbytes_for(C.type_of(s.allowed_types()[0])) for s in slots)
    hi = sum(s.nbytes_for(C.type_of(s.allowed_types()[-1])) for s in slots)
    log(f"体积范围: {lo/1048576:.0f} MiB ~ {hi/1048576:.0f} MiB")

    if args.target_size and args.mode == "min_kl":
        bpw = args.init_bpw or C.target_mib_to_bpw(args.target_size, slots)
        tier, actual, est = C.estimate_llama_size_mib(bpw, slots)
        log("")
        log(f"目标体积 {args.target_size:.0f} MiB -> bpw {bpw:.3f} "
            f"-> llama.cpp 档位 {tier}（约 {actual:.2f} BPW, ≈{est:.0f} MiB）")
    if args.target_kl is not None:
        log(f"目标 KL 上限 {args.target_kl}")


def _maybe_prewarm(eng, args, log):
    """按需执行全量预热。"""
    mode = getattr(args, "prewarm", "auto")
    if mode == "no":
        log("跳过预热（--prewarm no），GA 过程中按需量化")
        return

    pool = eng.pool
    n, out_b, _ = pool.estimate_prewarm()
    existing = sum(1 for s in pool.slots.values()
                   for t in s.allowed_types() if pool.has(s.name, t))

    if mode == "auto" and existing >= n:
        log(f"池已完整（{n} 个组合），跳过预热")
        return

    log("=" * 60)
    log(f"预处理：预热张量池")
    log(f"  每个张量的每种合法量化类型都预先算好，共 {n} 个组合")
    log(f"  已有 {existing} 个，需要新增 {n - existing} 个")
    log(f"  预计输出 {out_b/1024**3:.2f} GiB")
    log("=" * 60)

    last = {"t": 0.0}

    def cb(i, total, done, skipped, elapsed, name):
        if elapsed - last["t"] >= 2.0 or i == total:
            last["t"] = elapsed
            rate = done / elapsed if elapsed > 0 else 0
            eta = (total - i) / (i / elapsed) if elapsed > 0 and i else 0
            log(f"  [{i}/{total}] 新增 {done} 跳过 {skipped}  "
                f"{elapsed:.0f}s  约 {rate:.1f} 组合/s  剩余约 {eta:.0f}s  ({name})")

    res = eng.pool.prewarm(on_progress=cb)
    if res["failed"]:
        log(f"  [警告] {len(res['failed'])} 个组合失败，示例：")
        for nm, err in res["failed"][:3]:
            log(f"    {nm}: {err}")
    log(f"预处理完成，池内组合 {n - len(res['failed'])} 个就绪")


def _build_engine(args, workdir, log):
    quant_exe, perp_exe = find_tools(args.llama_bin)

    log(f"解析 {args.input}")
    t0 = time.time()
    lr = gguf_lite.LiteReader(args.input)
    slots = C.build_slots(lr)
    log(f"  张量 {len(slots)} 个，可量化 {sum(1 for s in slots if s.quantizable)} 个"
        f"（{time.time()-t0:.2f}s）")

    pool = C.TensorPool(workdir, args.input, slots, gpu=not args.no_gpu, log=log)
    asm = C.SparseAssembler(lr, slots, pool, log=log)

    # 空间检查：池最多 93 张量 x 13 类型，但要留出候选文件的空间
    src_mib = Path(args.input).stat().st_size / 1048576
    need = (src_mib * 3 + 2048) / 1024.0        # 源+池+候选，约 3 倍源 + 余量
    C.check_space(workdir, need, log)
    log(f"  磁盘剩余 {C.free_gib(workdir):.1f} GiB（预计需要 {need:.1f} GiB）")

    devices = tuple(int(x) for x in args.devices.split(",") if x.strip())
    ev = C.KLEvaluator(perp_exe, args.calib, n_ctx=args.n_ctx, chunks=args.chunks,
                       devices=devices, workers=args.workers, log=log)

    cfg = E.GAConfig(
        mode=args.mode,
        target_kl=args.target_kl,
        target_size_mib=args.target_size,
        population=args.population,
        generations=args.generations,
        elitism=args.elitism,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        no_revisit=args.no_revisit,
        seed=args.seed,
        max_evals=args.max_evals,
    )

    if cfg.mode == "min_size" and cfg.target_kl is None:
        raise SystemExit("min_size 模式需要 --target-kl")
    if cfg.mode == "min_kl" and cfg.target_size_mib is None:
        raise SystemExit("min_kl 模式需要 --target-size")

    eng = E.GAEngine(slots, pool, asm, ev, cfg, workdir, log=log,
                     on_progress=_progress_printer(log))

    # 生成 KL 基准
    ev.prepare_base(args.input, workdir)

    eng._quant_exe = quant_exe
    return eng


def _progress_printer(log):
    last = {"gen": -1}

    def cb(generation=None, evaluated=None, best=None, history=None, elapsed=0,
           **kw):
        if generation is not None and generation != last["gen"]:
            last["gen"] = generation
        if best is not None:
            log(f"    [进度] 第 {generation} 代  已评估 {evaluated} 次  "
                f"最优 {best.size/1048576:.1f}MiB / KL {best.kl if best.kl is None else round(best.kl,6)}  "
                f"{elapsed:.0f}s")
    return cb


def _seed(eng, args, quant_exe, workdir, log):
    """生成初始种群，可选先用 llama.cpp 动态量化做起点。

    初始 bpw 的取值规则：
      * min_kl 模式（有目标体积）：**由目标体积自动反算 bpw**，这是用户要求的默认行为
      * min_size 模式（有目标 KL）：没有体积目标可依据，用 --init-bpw 手动指定；
        没指定就跳过这个起点，纯靠随机种群
      * --init-bpw 显式给出时，两种情况都以它为准（覆盖反算）
    """
    seeds = []

    bpw = args.init_bpw
    bpw_src = "手动指定"
    if bpw is None and args.mode == "min_kl" and args.target_size:
        try:
            bpw = C.target_mib_to_bpw(args.target_size, eng.slots)
            bpw_src = f"由目标体积 {args.target_size:.0f} MiB 反算"
        except ValueError as e:
            log(f"  [提示] 无法反算 bpw: {e}")

    if bpw:
        # llama.cpp 的 --target-bpw 只在 14 个固定档位里向上取档，不能精确命中。
        # 这里如实告诉用户实际会落到哪一档、体积大约多少。
        try:
            tier, actual_bpw, est_mib = C.estimate_llama_size_mib(bpw, eng.slots)
            log(f"初始 bpw 目标 {bpw:.3f}（{bpw_src}）")
            log(f"  llama.cpp 会落到 {tier} 档（实际约 {actual_bpw:.2f} BPW，"
                f"约 {est_mib:.0f} MiB）")
            if args.mode == "min_kl" and args.target_size:
                if est_mib > args.target_size * 1.02:
                    log(f"  [提示] 该档位超出目标体积 {args.target_size:.0f} MiB，"
                        f"GA 会通过逐张量混合把体积压下来；"
                        f"这个个体只是种群的一个起点")
        except Exception:
            log(f"初始 bpw = {bpw:.3f}（{bpw_src}）")

        p = workdir / "init_bpw.gguf"
        if C.quantize_by_bpw(args.input, p, bpw, quant_exe, log=log,
                             slots=eng.slots):
            seeds.append(C.genes_from_gguf(p, eng.slots))
            try:
                p.unlink()
            except OSError:
                pass

    if args.init_size:
        p = workdir / "init_size.gguf"
        if C.quantize_by_size(args.input, p, args.init_size, quant_exe, log=log):
            seeds.append(C.genes_from_gguf(p, eng.slots))
            try:
                p.unlink()
            except OSError:
                pass

    log(f"初始种群：{len(seeds)} 个外部起点 + "
        f"{max(0, args.population - len(seeds))} 个随机个体")
    eng.seed_population(seeds or None)


if __name__ == "__main__":
    sys.exit(main())
