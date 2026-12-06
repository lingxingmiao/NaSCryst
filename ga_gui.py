"""ga_gui.py -- 遗传算法量化搜索的图形界面（tkinter）。

功能（对应用户要求）
--------------------
* 加载原始模型      -i
* 加载校准数据集    --calib（txt）
* 显示进度          代数 / 已评估次数 / 最优体积 / 最优 KL / 耗时
* 暂停 / 继续       后台线程里检查 pause 标志
* 导出              把当前最优个体写成 GGUF
* 断点续跑          载入 state.json 接着跑

线程模型
--------
GA 在后台线程跑，通过 queue.Queue 把日志和进度发回主线程，
主线程用 after() 轮询队列刷新界面。这样 UI 不会卡死。

用法
----
  python ga_gui.py
  python ga_gui.py -i model.gguf -w I:\\ga_work
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_WORKDIR = r"I:\ga_work"
DEFAULT_CALIB = "calibration_data.txt"

MODES = [
    ("目标 KL 下最小体积", "min_size"),
    ("目标体积下最小 KL", "min_kl"),
]


class GAWorker:
    """把 GAEngine 包成可后台运行的 worker。"""

    def __init__(self, settings, log_q, prog_q):
        self.s = settings
        self.log_q = log_q
        self.prog_q = prog_q
        self.engine = None
        self.thread = None
        self._paused = False
        self._stop = False

    # ---- 后台日志 ----
    def log(self, msg):
        self.log_q.put(str(msg))

    # ---- 进度回调（在后台线程被调用）----
    def on_progress(self, generation=None, evaluated=None, best=None,
                    history=None, elapsed=0, **kw):
        self.prog_q.put({
            "generation": generation,
            "evaluated": evaluated,
            "best_size_mib": (best.size / 1048576.0) if best else None,
            "best_kl": best.kl if best else None,
            "best_feasible": best.feasible if best else None,
            "elapsed": elapsed,
        })

    def pause(self):
        if self.engine:
            self.engine.paused = True
            self._paused = True

    def resume(self):
        if self.engine:
            self.engine.paused = False
            self._paused = False

    def stop(self):
        self._stop = True
        if self.engine:
            self.engine.stopped = True

    @property
    def paused(self):
        return self._paused

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self._run_inner()
        except SystemExit as e:
            self.log(f"[中止] {e}")
            self.prog_q.put({"done": True, "error": str(e)})
        except Exception as e:
            self.log(f"[错误] {e}")
            self.log(traceback.format_exc())
            self.prog_q.put({"done": True, "error": str(e)})

    def _run_inner(self):
        import gguf_lite
        import ga_core as C
        import ga_evolve as E
        import ga_main as M

        s = self.s
        workdir = Path(s["workdir"])
        workdir.mkdir(parents=True, exist_ok=True)

        self.log(f"解析 {s['input']}")
        t0 = time.time()
        lr = gguf_lite.LiteReader(s["input"])
        slots = C.build_slots(lr)
        nq = sum(1 for x in slots if x.quantizable)
        self.log(f"  张量 {len(slots)} 个，可量化 {nq} 个（{time.time()-t0:.2f}s）")

        src_mib = Path(s["input"]).stat().st_size / 1048576
        need = (src_mib * 3 + 2048) / 1024.0
        C.check_space(workdir, need, self.log)
        self.log(f"  磁盘剩余 {C.free_gib(workdir):.1f} GiB（需要约 {need:.1f} GiB）")

        pool = C.TensorPool(workdir, s["input"], slots, gpu=s["gpu"], log=self.log)
        asm = C.Assembler(lr, slots, pool, log=self.log)

        quant_exe, perp_exe = M.find_tools(s.get("llama_bin"))
        devices = tuple(int(x) for x in str(s["devices"]).split(",") if x.strip())
        ev = C.KLEvaluator(perp_exe, s["calib"], n_ctx=s["n_ctx"], chunks=s["chunks"],
                           devices=devices, workers=s["workers"], log=self.log)

        cfg = E.GAConfig(
            mode=s["mode"], target_kl=s.get("target_kl"),
            target_size_mib=s.get("target_size"),
            population=s["population"], generations=s["generations"],
            elitism=s["elitism"], mutation_rate=s["mutation_rate"],
            crossover_rate=s["crossover_rate"], no_revisit=s["no_revisit"],
            seed=s["seed"], max_evals=s.get("max_evals"),
        )

        self.engine = E.GAEngine(slots, pool, asm, ev, cfg, workdir,
                                 log=self.log, on_progress=self.on_progress)

        ev.prepare_base(s["input"], workdir)

        if s["resume"] and self.engine.load_state():
            self.log("已从上次进度继续")
        else:
            seeds = []
            if s.get("init_bpw"):
                p = workdir / "init_bpw.gguf"
                if C.quantize_by_bpw(s["input"], p, s["init_bpw"], quant_exe, log=self.log):
                    seeds.append(C.genes_from_gguf(p, slots))
                    p.unlink(missing_ok=True)
            if s.get("init_size"):
                p = workdir / "init_size.gguf"
                if C.quantize_by_size(s["input"], p, s["init_size"], quant_exe, log=self.log):
                    seeds.append(C.genes_from_gguf(p, slots))
                    p.unlink(missing_ok=True)
            pop = s["population"]
            self.log(f"初始种群：{len(seeds)} 个外部起点 + {max(0, pop-len(seeds))} 个随机")
            self.engine.seed_population(seeds or None)

        best = self.engine.run()

        if best is not None and s.get("auto_export"):
            out = workdir / "best.gguf"
            self.engine.export(out)
            self.log(f"已自动导出 {out}")

        self.prog_q.put({
            "done": True,
            "final_size_mib": (best.size / 1048576.0) if best else None,
            "final_kl": best.kl if best else None,
        })


class App(tk.Tk):
    def __init__(self, argv=None):
        super().__init__()
        self.title("GGUF 遗传算法量化搜索")
        self.geometry("1080x760")
        self.minsize(900, 620)

        self.log_q = queue.Queue()
        self.prog_q = queue.Queue()
        self.worker: GAWorker | None = None
        self._last_gen = -1
        self._t_start = 0.0

        self._build_ui()
        self._parse_argv(argv)
        self.after(120, self._pump)

    # ================================================== UI

    def _build_ui(self):
        pad = {"padx": 6, "pady": 3}

        # ---- 顶部：文件与模式 ----
        top = ttk.LabelFrame(self, text="输入")
        top.pack(fill="x", padx=8, pady=(8, 4))

        self.var_input = tk.StringVar()
        self.var_workdir = tk.StringVar(value=DEFAULT_WORKDIR)
        self.var_calib = tk.StringVar(value=DEFAULT_CALIB)

        self._file_row(top, 0, "原始模型 (GGUF)", self.var_input, self._pick_input)
        self._file_row(top, 1, "工作目录", self.var_workdir, self._pick_workdir)
        self._file_row(top, 2, "校准语料 (txt)", self.var_calib, self._pick_calib)

        # ---- 参数 ----
        mid = ttk.LabelFrame(self, text="搜索参数")
        mid.pack(fill="x", padx=8, pady=4)

        self.var_mode = tk.StringVar(value=MODES[0][0])
        ttk.Label(mid, text="优化模式").grid(row=0, column=0, sticky="w", **pad)
        cb = ttk.Combobox(mid, textvariable=self.var_mode, state="readonly",
                          values=[m[0] for m in MODES], width=24)
        cb.grid(row=0, column=1, sticky="w", **pad)
        cb.bind("<<ComboboxSelected>>", lambda e: self._sync_target_state())

        self.var_target = tk.StringVar(value="0.15")
        ttk.Label(mid, text="目标值").grid(row=0, column=2, sticky="w", **pad)
        self.e_target = ttk.Entry(mid, textvariable=self.var_target, width=10)
        self.e_target.grid(row=0, column=3, sticky="w", **pad)
        self.lbl_target = ttk.Label(mid, text="(KL 上限)")
        self.lbl_target.grid(row=0, column=4, sticky="w", **pad)

        self.var_pop = tk.StringVar(value="8")
        self.var_gen = tk.StringVar(value="6")
        self.var_workers = tk.StringVar(value="2")
        self.var_chunks = tk.StringVar(value="4")
        self.var_devices = tk.StringVar(value="0")
        self.var_maxevals = tk.StringVar(value="")
        self.var_init_bpw = tk.StringVar(value="")
        self.var_no_revisit = tk.BooleanVar(value=True)
        self.var_resume = tk.BooleanVar(value=False)
        self.var_gpu = tk.BooleanVar(value=True)
        self.var_autoexport = tk.BooleanVar(value=True)

        r = 1
        for label, var, width in (
            ("种群大小", self.var_pop, 6),
            ("迭代代数", self.var_gen, 6),
            ("并行评估", self.var_workers, 6),
            ("KL chunks", self.var_chunks, 6),
            ("GPU 编号", self.var_devices, 8),
            ("最大评估次数", self.var_maxevals, 8),
            ("初始 target-bpw", self.var_init_bpw, 8),
        ):
            col = 0 if r % 2 else 2
            row = 1 + (r - 1) // 2
            ttk.Label(mid, text=label).grid(row=row, column=col, sticky="w", **pad)
            ttk.Entry(mid, textvariable=var, width=width).grid(
                row=row, column=col + 1, sticky="w", **pad)
            r += 1

        row_chk = 1 + (r - 1) // 2
        ttk.Checkbutton(mid, text="不重复尝试已评估类型", variable=self.var_no_revisit
                        ).grid(row=row_chk, column=0, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(mid, text="断点续跑", variable=self.var_resume
                        ).grid(row=row_chk, column=2, columnspan=2, sticky="w", **pad)
        row_chk2 = row_chk + 1
        ttk.Checkbutton(mid, text="使用 GPU 量化", variable=self.var_gpu
                        ).grid(row=row_chk2, column=0, columnspan=2, sticky="w", **pad)
        ttk.Checkbutton(mid, text="结束自动导出 best.gguf", variable=self.var_autoexport
                        ).grid(row=row_chk2, column=2, columnspan=2, sticky="w", **pad)

        # ---- 按钮 ----
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=6)

        self.btn_start = ttk.Button(bar, text="开始", command=self._on_start)
        self.btn_start.pack(side="left", padx=3)
        self.btn_pause = ttk.Button(bar, text="暂停", command=self._on_pause, state="disabled")
        self.btn_pause.pack(side="left", padx=3)
        self.btn_stop = ttk.Button(bar, text="停止", command=self._on_stop, state="disabled")
        self.btn_stop.pack(side="left", padx=3)
        self.btn_export = ttk.Button(bar, text="导出最优", command=self._on_export, state="disabled")
        self.btn_export.pack(side="left", padx=3)

        # ---- 进度 ----
        prog = ttk.LabelFrame(self, text="进度")
        prog.pack(fill="x", padx=8, pady=4)

        self.var_stat = tk.StringVar(value="待开始")
        ttk.Label(prog, textvariable=self.var_stat, font=("Consolas", 10)
                  ).pack(anchor="w", padx=8, pady=4)

        self.pb_gen = ttk.Progressbar(prog, mode="determinate", maximum=100)
        self.pb_gen.pack(fill="x", padx=8, pady=(0, 6))

        # ---- 日志 ----
        logf = ttk.LabelFrame(self, text="日志")
        logf.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self.txt = tk.Text(logf, wrap="none", font=("Consolas", 9), height=18)
        sb = ttk.Scrollbar(logf, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)

        self._sync_target_state()

    def _file_row(self, parent, row, label, var, cmd):
        ttk.Label(parent, text=label, width=16).grid(row=row, column=0, sticky="w",
                                                     padx=6, pady=3)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew",
                                                 padx=6, pady=3)
        ttk.Button(parent, text="浏览…", command=cmd, width=8).grid(
            row=row, column=2, padx=6, pady=3)
        parent.columnconfigure(1, weight=1)

    def _sync_target_state(self):
        mode = self._mode_key()
        if mode == "min_size":
            self.lbl_target.configure(text="(KL 上限)")
        else:
            self.lbl_target.configure(text="(体积上限 MiB)")

    def _mode_key(self):
        for label, key in MODES:
            if label == self.var_mode.get():
                return key
        return "min_size"

    # ================================================== 选择文件

    def _pick_input(self):
        p = filedialog.askopenfilename(title="选择原始 GGUF",
                                       filetypes=[("GGUF", "*.gguf"), ("全部", "*.*")])
        if p:
            self.var_input.set(p)

    def _pick_workdir(self):
        p = filedialog.askdirectory(title="选择工作目录")
        if p:
            self.var_workdir.set(p)

    def _pick_calib(self):
        p = filedialog.askopenfilename(title="选择校准语料",
                                       filetypes=[("文本", "*.txt"), ("全部", "*.*")])
        if p:
            self.var_calib.set(p)

    # ================================================== 启动

    def _settings(self):
        mode = self._mode_key()
        tgt_txt = self.var_target.get().strip()
        s = {
            "input": self.var_input.get().strip(),
            "workdir": self.var_workdir.get().strip(),
            "calib": self.var_calib.get().strip(),
            "mode": mode,
            "population": int(self.var_pop.get() or 8),
            "generations": int(self.var_gen.get() or 6),
            "elitism": 2,
            "mutation_rate": 0.25,
            "crossover_rate": 0.7,
            "workers": max(1, int(self.var_workers.get() or 2)),
            "chunks": max(1, int(self.var_chunks.get() or 4)),
            "n_ctx": 512,
            "devices": self.var_devices.get().strip() or "0",
            "no_revisit": self.var_no_revisit.get(),
            "resume": self.var_resume.get(),
            "gpu": self.var_gpu.get(),
            "auto_export": self.var_autoexport.get(),
            "seed": 42,
            "target_kl": None,
            "target_size": None,
            "max_evals": None,
            "init_bpw": None,
        }
        if tgt_txt:
            try:
                v = float(tgt_txt)
            except ValueError:
                raise ValueError(f"目标值不是数字: {tgt_txt!r}")
            if mode == "min_size":
                s["target_kl"] = v
            else:
                s["target_size"] = v

        me = self.var_maxevals.get().strip()
        if me:
            s["max_evals"] = int(me)
        bpw = self.var_init_bpw.get().strip()
        if bpw:
            s["init_bpw"] = float(bpw)
        return s

    def _on_start(self):
        if self.worker and self.worker.thread and self.worker.thread.is_alive():
            messagebox.showinfo("提示", "已经在运行了")
            return
        try:
            s = self._settings()
        except ValueError as e:
            messagebox.showerror("参数错误", str(e))
            return

        if not s["input"] or not Path(s["input"]).is_file():
            messagebox.showerror("参数错误", "请选择存在的原始 GGUF")
            return
        if not s["calib"] or not Path(s["calib"]).is_file():
            messagebox.showerror("参数错误", "请选择存在的校准语料 txt")
            return
        if s["mode"] == "min_size" and s["target_kl"] is None:
            messagebox.showerror("参数错误", "当前模式需要填 KL 上限")
            return
        if s["mode"] == "min_kl" and s["target_size"] is None:
            messagebox.showerror("参数错误", "当前模式需要填体积上限")
            return

        self.txt.delete("1.0", "end")
        self._last_gen = -1
        self._t_start = time.time()
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal", text="暂停")
        self.btn_stop.configure(state="normal")
        self.btn_export.configure(state="normal")
        self.var_stat.set("启动中…")

        self.worker = GAWorker(s, self.log_q, self.prog_q)
        self.worker.start()

    def _on_pause(self):
        if not self.worker:
            return
        if self.worker.paused:
            self.worker.resume()
            self.btn_pause.configure(text="暂停")
            self._log("[用户] 继续")
        else:
            self.worker.pause()
            self.btn_pause.configure(text="继续")
            self._log("[用户] 已暂停（当前评估会跑完）")

    def _on_stop(self):
        if not self.worker:
            return
        self.worker.stop()
        self._log("[用户] 请求停止…")
        self.btn_stop.configure(state="disabled")

    def _on_export(self):
        if not self.worker or not self.worker.engine:
            messagebox.showinfo("提示", "还没开始搜索")
            return
        eng = self.worker.engine
        if eng.best is None:
            messagebox.showinfo("提示", "还没有可导出的最优个体，先跑几代")
            return
        p = filedialog.asksaveasfilename(
            title="导出最优模型", defaultextension=".gguf",
            initialfile="best.gguf", filetypes=[("GGUF", "*.gguf")])
        if not p:
            return
        try:
            eng.export(p)
            self._log(f"[导出] {p}  ({Path(p).stat().st_size/1048576:.1f} MiB)")
            messagebox.showinfo("完成", f"已导出\n{p}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    # ================================================== 消息泵

    def _log(self, msg):
        self.txt.insert("end", msg + "\n")
        self.txt.see("end")

    def _pump(self):
        try:
            while True:
                self._log(self.log_q.get_nowait())
        except queue.Empty:
            pass

        try:
            while True:
                d = self.prog_q.get_nowait()
                self._apply_progress(d)
        except queue.Empty:
            pass

        self.after(120, self._pump)

    def _apply_progress(self, d):
        if d.get("done"):
            self.btn_start.configure(state="normal")
            self.btn_pause.configure(state="disabled", text="暂停")
            self.btn_stop.configure(state="disabled")
            if d.get("error"):
                self.var_stat.set(f"出错: {d['error']}")
            else:
                sz = d.get("final_size_mib")
                kl = d.get("final_kl")
                txt = "完成"
                if sz is not None:
                    txt += f"  最优 {sz:.1f} MiB"
                if kl is not None:
                    txt += f"  KL {kl:.6f}"
                self.var_stat.set(txt)
                self.pb_gen.configure(value=100)
            return

        gen = d.get("generation")
        ev = d.get("evaluated")
        sz = d.get("best_size_mib")
        kl = d.get("best_kl")
        el = d.get("elapsed") or (time.time() - self._t_start)

        parts = []
        if gen is not None:
            parts.append(f"第 {gen} 代")
        if ev is not None:
            parts.append(f"评估 {ev} 次")
        if sz is not None:
            parts.append(f"最优 {sz:.1f} MiB")
        if kl is not None:
            parts.append(f"KL {kl:.6f}")
        if d.get("best_feasible") is not None:
            parts.append("可行" if d["best_feasible"] else "不可行")
        parts.append(f"{el:.0f}s")
        self.var_stat.set("  |  ".join(parts))

        try:
            total = max(1, int(self.var_gen.get() or 6))
        except ValueError:
            total = 6
        if gen is not None:
            self.pb_gen.configure(value=min(100, (gen + 1) / total * 100))

    # ================================================== 启动参数

    def _parse_argv(self, argv):
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("-i", "--input")
        ap.add_argument("-w", "--workdir", default=DEFAULT_WORKDIR)
        ap.add_argument("--calib", default=DEFAULT_CALIB)
        try:
            a, _ = ap.parse_known_args(argv or [])
        except SystemExit:
            return
        if a.input:
            self.var_input.set(a.input)
        if a.workdir:
            self.var_workdir.set(a.workdir)
        if a.calib:
            self.var_calib.set(a.calib)


def main(argv=None):
    app = App(argv if argv is not None else sys.argv[1:])
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
