"""ga_gui_qt.py -- 遗传算法量化搜索的 PySide6 图形界面。

相对 tkinter 版的改进
----------------------
* PySide6 + QtCharts：KL-体积 散点图，实时可视化搜索前沿
* 迭代步数默认无上限：跑到你手动停止为止，有多少时间用多少时间
* 可选「运行时长上限」和「连续 N 代无改进则停」

线程模型
--------
GA 在 QThread 里跑；引擎的 log/on_progress 回调经 Qt 信号发回主线程，
界面刷新不阻塞计算。

用法
----
  python ga_gui_qt.py
  python ga_gui_qt.py -i model.gguf -w I:\\ga_work
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSpinBox, QSplitter, QVBoxLayout, QWidget,
)
from PySide6.QtCharts import (
    QChart, QChartView, QScatterSeries, QValueAxis,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_WORKDIR = r"I:\ga_work"
DEFAULT_CALIB = "calibration_data.txt"

MODES = [("目标 KL 下最小体积", "min_size"),
         ("目标体积下最小 KL", "min_kl")]


# ============================================================ Worker

class Worker(QObject):
    """在 QThread 中运行 GA，用信号把日志/进度发回主线程。"""

    log_sig = Signal(str)
    prog_sig = Signal(dict)
    point_sig = Signal(float, float, bool)      # size_mib, kl, feasible
    done_sig = Signal(dict)

    def __init__(self, settings):
        super().__init__()
        self.s = settings
        self.engine = None
        self.pool = None            # 预热阶段也要能被暂停/停止
        self._paused = False
        self._stopped = False

    # ---- 供主线程调用（任意阶段都有效）----
    def pause(self):
        self._paused = True
        if self.pool:
            self.pool.pause()
        if self.engine:
            self.engine.paused = True

    def resume(self):
        self._paused = False
        if self.pool:
            self.pool.resume()
        if self.engine:
            self.engine.paused = False

    def stop(self):
        self._stopped = True
        self._paused = False
        if self.pool:
            self.pool.stop()
        if self.engine:
            self.engine.stopped = True

    def is_stopped(self):
        return self._stopped

    def export(self, path):
        if self.engine and self.engine.best is not None:
            self.engine.export(path)
            return True
        return False

    # ---- 回调 ----
    def log(self, msg):
        self.log_sig.emit(str(msg))

    def on_progress(self, generation=None, evaluated=None, best=None,
                    history=None, elapsed=0, **kw):
        self.prog_sig.emit({
            "generation": generation,
            "evaluated": evaluated,
            "best_size_mib": (best.size / 1048576.0) if best else None,
            "best_kl": best.kl if best else None,
            "best_feasible": best.feasible if best else None,
            "elapsed": elapsed,
        })
        if best is not None and best.kl is not None:
            self.point_sig.emit(best.size / 1048576.0, best.kl, best.feasible)

    # ---- 主流程 ----
    def run(self):
        try:
            self._run_inner()
        except SystemExit as e:
            self.log(f"[中止] {e}")
            self.done_sig.emit({"error": str(e)})
        except Exception as e:
            self.log(f"[错误] {e}")
            self.log(traceback.format_exc())
            self.done_sig.emit({"error": str(e)})

    def _run_inner(self):
        import gguf_lite
        import ga_core as C
        import ga_evolve as E
        import ga_main as M

        s = self.s
        # 稀疏原位改写开关（决定候选文件是预留还是紧凑）
        C.set_sparse_enabled(bool(s.get("sparse", True)))
        # 三值量化开关（必须在 build_slots 前设置，allowed_types 会用到）
        C.set_ternary_enabled(bool(s.get("ternary", False)))
        self.log(f"候选类型 {len(C.active_candidate_types())} 个"
                 + ("（含 TQ1_0/TQ2_0）" if s.get("ternary") else ""))
        workdir = Path(s["workdir"])
        workdir.mkdir(parents=True, exist_ok=True)

        self.log(f"解析 {s['input']}")
        t0 = time.time()
        lr = gguf_lite.LiteReader(s["input"])
        slots = C.build_slots(lr)
        nq = sum(1 for x in slots if x.quantizable)
        self.log(f"  张量 {len(slots)} 个，可量化 {nq} 个（{time.time()-t0:.2f}s）")

        src_mib = Path(s["input"]).stat().st_size / 1048576
        free = C.free_gib(workdir)
        C.check_space(workdir, src_mib / 1024 + 2, self.log)
        self.log(f"  磁盘剩余 {free:.1f} GiB")

        quant_exe, perp_exe = M.find_tools(s.get("llama_bin"))

        # ---- imatrix：IQ 类型需要它才有好的质量 ----
        # 支持三种输入：
        #   .gguf / .dat -> 直接加载
        #   .txt         -> 当作校准语料，自动生成 imatrix.gguf
        #   留空         -> 用「校准语料」那个 txt 自动生成
        imatrix = None
        try:
            import ga_imatrix as IMX
            imx_path = s.get("imatrix") or ""
            ext = Path(imx_path).suffix.lower() if imx_path else ""
            calib_for_im = None

            if imx_path and Path(imx_path).is_file() and ext in (".gguf", ".dat"):
                self.log(f"加载 imatrix {Path(imx_path).name}")
                imatrix = IMX.Imatrix(imx_path, log=self.log)
                self.log(f"  {imatrix.summary()}")
            else:
                if ext == ".txt" and Path(imx_path).is_file():
                    calib_for_im = imx_path
                    self.log(f"imatrix 字段给的是语料 {Path(imx_path).name}，将自动生成 gguf")
                else:
                    calib_for_im = s["calib"]
                    if imx_path:
                        self.log(f"[提示] {imx_path} 不是 imatrix（需 .gguf/.dat），改用自动生成")

                auto = workdir / "imatrix.gguf"
                imatexe = Path(perp_exe).with_name(
                    "llama-imatrix" + Path(perp_exe).suffix)

                if auto.exists():
                    self.log(f"复用已有 {auto.name}")
                    imatrix = IMX.Imatrix(auto, log=self.log)
                    self.log(f"  {imatrix.summary()}")
                elif imatexe.is_file() and calib_for_im and Path(calib_for_im).is_file():
                    self.log(f"正在生成 imatrix.gguf（语料 {Path(calib_for_im).name}）…")
                    got = IMX.generate_imatrix(
                        s["input"], calib_for_im, auto, str(imatexe),
                        chunks=max(8, int(s["chunks"])), n_ctx=int(s["n_ctx"]),
                        ngl=99, device=int(str(s["devices"]).split(",")[0]),
                        log=self.log)
                    if got:
                        imatrix = IMX.Imatrix(got, log=self.log)
                        self.log(f"  {imatrix.summary()}")
                    else:
                        self.log("[警告] imatrix 生成失败，IQ 类型质量会下降")
                else:
                    self.log(f"[提示] 无法生成 imatrix（缺 {imatexe.name} 或语料），"
                             f"IQ 类型将退化为无 imatrix 模式")
        except Exception as e:
            self.log(f"[警告] imatrix 处理失败: {type(e).__name__}: {e}")
            imatrix = None

        pool = C.TensorPool(workdir, s["input"], slots, gpu=s["gpu"],
                            log=self.log, imatrix=imatrix)
        self.pool = pool            # 让 pause/stop 在预热阶段也生效
        if self._stopped:
            self.log("[用户] 已在启动前请求停止")
            self.done_sig.emit({"stopped": True, "best": None})
            return
        # 稀疏原位组装：GA 每代只改写变化的张量，不再重写整个文件
        asm = C.SparseAssembler(lr, slots, pool, log=self.log)

        # ---- 预处理：全量预热（每个张量 × 每种类型）----
        if s.get("prewarm", True):
            n, out_b, _ = pool.estimate_prewarm()
            have = sum(1 for sl in pool.slots.values()
                       for t in sl.allowed_types() if pool.has(sl.name, t))
            if have < n:
                # 先编译 CUDA 内核（每类型 1.5~2s，一次性），避免算进吞吐
                self.log("正在编译 CUDA 内核…")
                pool.kernel_warmup(log=self.log)
                self.log("=" * 56)
                self.log(f"预处理：预热张量池 {n} 个组合（已有 {have}）")
                self.log(f"  预计输出 {out_b/1024**3:.2f} GiB，"
                         f"之后 GA 不再量化")
                self.log("=" * 56)
                last = [0.0]

                def pw_cb(i, total, done, skipped, elapsed, name):
                    if elapsed - last[0] >= 3.0 or i == total:
                        last[0] = elapsed
                        rate = done / elapsed if elapsed > 0 else 0
                        eta = (total - i) / (i / elapsed) if elapsed > 0 and i else 0
                        self.log(f"  [{i}/{total}] 新增 {done}  跳过 {skipped}  "
                                 f"{elapsed:.0f}s  约 {rate:.1f}/s  剩余 {eta:.0f}s")

                res = pool.prewarm(on_progress=pw_cb,
                                  order=s.get("prewarm_order", "cheap"))
                if res["failed"]:
                    self.log(f"  [警告] {len(res['failed'])} 个组合失败")
                if res.get("dropped"):
                    self.log(f"  [提示] 因磁盘预算丢弃 {res['dropped']} 个，"
                             f"这些会在 GA 时按需量化")
                self.log(f"预处理完成：{res['done']} 个新增，{res['seconds']:.0f}s")
                if self._stopped:
                    self.log("[用户] 已停止（预热阶段）。已完成的结果保留在池里，"
                             "下次可跳过。")
                    self.done_sig.emit({"stopped": True, "best": None,
                                        "prewarm": res})
                    return
            else:
                self.log(f"池已完整（{n} 个组合），跳过预热")

        devices = tuple(int(x) for x in str(s["devices"]).split(",") if x.strip())
        ev = C.KLEvaluator(perp_exe, s["calib"], n_ctx=s["n_ctx"], chunks=s["chunks"],
                           devices=devices, workers=s["workers"], log=self.log)

        cfg = E.GAConfig(
            mode=s["mode"], target_kl=s.get("target_kl"),
            target_size_mib=s.get("target_size"),
            population=s["population"],
            generations=s.get("generations"),
            max_seconds=s.get("max_seconds"),
            patience=s.get("patience"),
            elitism=s.get("elitism", 2),
            mutation_rate=s["mutation_rate"],
            crossover_rate=s["crossover_rate"], no_revisit=s["no_revisit"],
            seed=s["seed"], max_evals=s.get("max_evals"),
        )
        # 每代调整张量数范围（约束变异力度）
        cfg.tensors_min = int(s.get("tensors_min", 8))
        cfg.tensors_max = int(s.get("tensors_max", 120))
        if cfg.tensors_max < cfg.tensors_min:
            cfg.tensors_max = cfg.tensors_min

        # 候选文件目录（可与工作目录分开，避免和池抢同一块盘）
        if s.get("cand_dir"):
            cfg.cand_dir = s["cand_dir"]

        # 小种群保护：精英数不能 >= 种群，否则永远不产生新个体
        if cfg.elitism >= cfg.population:
            cfg.elitism = max(0, cfg.population - 1)
        if cfg.tournament > cfg.population:
            cfg.tournament = max(2, cfg.population)


        self.engine = E.GAEngine(slots, pool, asm, ev, cfg, workdir,
                                 log=self.log, on_progress=self.on_progress)

        ev.prepare_base(s["input"], workdir)

        if s["resume"] and self.engine.load_state():
            self.log("已从上次进度继续")
            # 把已有历史点补进图里
            for h in self.engine.history:
                if h.get("best_kl") is not None:
                    self.point_sig.emit(float(h["best_size_mib"]),
                                        float(h["best_kl"]),
                                        bool(h.get("feasible")))
        else:
            seeds = []
            # IQ 系列强制要求 imatrix，必须传
            _imx = workdir / "imatrix.gguf"
            _imx_s = str(_imx) if _imx.exists() else None

            if s.get("init_bpw"):
                p = workdir / "init_bpw.gguf"
                if C.quantize_by_bpw(s["input"], p, s["init_bpw"], quant_exe,
                                     log=self.log, slots=slots,
                                     imatrix_path=_imx_s):
                    seeds.append(C.genes_from_gguf(p, slots))
                    p.unlink(missing_ok=True)

            if s.get("init_size"):
                p = workdir / "init_size.gguf"
                if C.quantize_by_size(s["input"], p, s["init_size"], quant_exe,
                                      log=self.log, slots=slots,
                                      imatrix_path=_imx_s):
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

        self.done_sig.emit({
            "final_size_mib": (best.size / 1048576.0) if best else None,
            "final_kl": best.kl if best else None,
            "generations": self.engine.generation,
            "evaluated": self.engine.total_evals,
        })


# ============================================================ 主窗口

class MainWindow(QMainWindow):
    def __init__(self, argv=None):
        super().__init__()
        self.setWindowTitle("GGUF 遗传算法量化搜索 (PySide6)")
        self.resize(1180, 860)

        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self._t_start = 0.0
        self._points = 0
        self._frontier = QScatterSeries()
        self._all_pts = QScatterSeries()

        self._build_ui()
        self._parse_argv(argv)
        self._sync_target_label()
        self._n_params = None

        # 目标值/模式/bpw/模型变化时刷新 bpw 提示
        self.ed_target.editingFinished.connect(self._update_bpw_hint)
        self.ed_bpw.editingFinished.connect(self._update_bpw_hint)
        self.ed_input.editingFinished.connect(self._update_bpw_hint)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(1000)

    # ------------------------------------------------ UI

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        root.addWidget(self._build_input_box())
        root.addWidget(self._build_param_box())
        root.addWidget(self._build_button_bar())

        split = QSplitter(Qt.Horizontal)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(self._build_progress_box())
        lv.addWidget(self._build_chart_box(), 1)
        split.addWidget(left)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("日志"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        f = QFont("Consolas", 9)
        self.log_view.setFont(f)
        rv.addWidget(self.log_view, 1)
        split.addWidget(right)

        split.setSizes([520, 640])
        root.addWidget(split, 1)

    def _build_input_box(self):
        box = QGroupBox("输入")
        g = QGridLayout(box)
        self.ed_input = QLineEdit()
        self.ed_workdir = QLineEdit(DEFAULT_WORKDIR)
        self.ed_calib = QLineEdit(DEFAULT_CALIB)
        self.ed_imatrix = QLineEdit("")
        self.ed_imatrix.setPlaceholderText(
            "留空=用校准语料自动生成 gguf；也可填 .gguf/.dat 直接加载，或填 .txt 作语料")

        self.ed_canddir = QLineEdit("")
        self.ed_canddir.setPlaceholderText(
            "留空=工作目录下的 cand 子目录；可填别的盘避免抢空间（如 F:/ga_cand）")

        for row, (label, ed, cb) in enumerate((
            ("原始模型 (GGUF)", self.ed_input, self._pick_input),
            ("工作目录", self.ed_workdir, self._pick_workdir),
            ("候选目录 (可选)", self.ed_canddir, self._pick_canddir),
            ("校准语料 (txt)", self.ed_calib, self._pick_calib),
            ("imatrix (可选)", self.ed_imatrix, self._pick_imatrix),
        )):
            g.addWidget(QLabel(label), row, 0)
            g.addWidget(ed, row, 1)
            b = QPushButton("浏览…")
            b.clicked.connect(cb)
            g.addWidget(b, row, 2)
        g.setColumnStretch(1, 1)
        return box

    def _build_param_box(self):
        box = QGroupBox("搜索参数")
        g = QGridLayout(box)

        self.cb_mode = QComboBox()
        for label, _ in MODES:
            self.cb_mode.addItem(label)
        self.cb_mode.currentIndexChanged.connect(self._sync_target_label)
        g.addWidget(QLabel("优化模式"), 0, 0)
        g.addWidget(self.cb_mode, 0, 1)

        self.ed_target = QLineEdit("0.15")
        self.lbl_target = QLabel("(KL 上限)")
        g.addWidget(QLabel("目标值"), 0, 2)
        g.addWidget(self.ed_target, 0, 3)
        g.addWidget(self.lbl_target, 0, 4)

        def spin(lo, hi, val, step=1):
            w = QSpinBox()
            w.setRange(lo, hi)
            w.setValue(val)
            w.setSingleStep(step)
            return w

        self.sp_pop = spin(2, 512, 8)
        self.sp_workers = spin(1, 16, 2)
        self.sp_chunks = spin(1, 512, 4)
        self.sp_elitism = spin(1, 64, 2)
        self.sp_tmin = spin(1, 354, 8)        # 每代至少调整的张量数
        self.sp_tmax = spin(1, 354, 120)      # 每代最多调整的张量数
        self.sp_tmin.setToolTip(
            "每代至少改这么多个张量的量化类型\n"
            "太小 -> 进化太慢；太大 -> 体积/KL 波动剧烈")
        self.sp_tmax.setToolTip(
            "每代最多改这么多个张量\n"
            "预算模式下用这个数封顶，避免一次改太多超出体积目标")
        self.ed_devices = QLineEdit("0")

        g.addWidget(QLabel("种群大小"), 1, 0)
        g.addWidget(self.sp_pop, 1, 1)
        g.addWidget(QLabel("并行评估"), 1, 2)
        g.addWidget(self.sp_workers, 1, 3)

        g.addWidget(QLabel("KL chunks"), 2, 0)
        g.addWidget(self.sp_chunks, 2, 1)
        g.addWidget(QLabel("精英保留"), 2, 2)
        g.addWidget(self.sp_elitism, 2, 3)

        g.addWidget(QLabel("调整张量↓"), 3, 0)
        tbox = QWidget()
        th = QHBoxLayout(tbox)
        th.setContentsMargins(0, 0, 0, 0)
        th.addWidget(self.sp_tmin)
        th.addWidget(QLabel("~"))
        th.addWidget(self.sp_tmax)
        g.addWidget(tbox, 3, 1)
        g.addWidget(QLabel("GPU 编号"), 3, 2)
        g.addWidget(self.ed_devices, 3, 3)

        # 停止条件
        g.addWidget(QLabel("代数上限"), 4, 0)
        self.sp_gen = spin(0, 100000, 0)
        self.sp_gen.setSpecialValueText("无上限")
        self.sp_gen.setToolTip("0 = 无上限，一直跑到手动停止")
        g.addWidget(self.sp_gen, 4, 1)

        g.addWidget(QLabel("时长上限"), 5, 0)
        self.sp_hours = spin(0, 720, 0)
        self.sp_hours.setSpecialValueText("无上限")
        self.sp_hours.setSuffix(" 小时")
        g.addWidget(self.sp_hours, 5, 1)

        g.addWidget(QLabel("无改进即停"), 5, 2)
        self.sp_patience = spin(0, 1000, 0)
        self.sp_patience.setSpecialValueText("不停")
        self.sp_patience.setSuffix(" 代")
        g.addWidget(self.sp_patience, 5, 3)

        g.addWidget(QLabel("最大评估次数"), 6, 0)
        self.sp_maxevals = spin(0, 10000000, 0)
        self.sp_maxevals.setSpecialValueText("无上限")
        g.addWidget(self.sp_maxevals, 6, 1)

        g.addWidget(QLabel("初始 target-bpw"), 7, 0)
        self.ed_bpw = QLineEdit("")
        self.ed_bpw.setPlaceholderText("留空 = 自动（min_kl 模式按目标体积反算）")
        g.addWidget(self.ed_bpw, 7, 1, 1, 2)
        self.lbl_bpw_hint = QLabel("—")
        self.lbl_bpw_hint.setStyleSheet("color:#666;")
        g.addWidget(self.lbl_bpw_hint, 7, 3, 1, 2)

        # 勾选
        self.ck_no_revisit = QCheckBox("不重复尝试已评估类型")
        self.ck_no_revisit.setChecked(True)
        self.ck_resume = QCheckBox("断点续跑")
        self.ck_gpu = QCheckBox("使用 GPU 量化")
        self.ck_gpu.setChecked(True)
        self.ck_autoexport = QCheckBox("结束自动导出 best.gguf")
        self.ck_autoexport.setChecked(True)
        self.ck_sparse = QCheckBox("稀疏原位改写")
        self.ck_sparse.setChecked(True)
        self.ck_sparse.setToolTip(
            "开：按 BF16 预留固定 offset，改一层只写那一段（省磁盘）。\n"
            "关：每个候选都按实际大小紧凑写（慢，但文件无空洞）。\n"
            "导出成品永远是紧凑格式，不受此开关影响。")

        self.ck_ternary = QCheckBox("启用三值量化 TQ1_0/TQ2_0")
        self.ck_ternary.setChecked(False)
        self.ck_ternary.setToolTip(
            "TQ 系列是 BitNet b1.58 风格的三值量化（只用 -1/0/+1）。\n"
            "编码极快（无需 imatrix、无格点搜索），但误差明显偏高：\n"
            "  TQ1_0 1.69bpw 86.4%   vs  IQ1_S 1.56bpw 50.4%\n"
            "  TQ2_0 2.06bpw 86.4%   vs  IQ2_XXS 2.06bpw 33.8%\n"
            "只对权重天然三值的 BitNet 类模型有意义，默认关闭。")

        self.ck_prewarm = QCheckBox("预处理：预热全部 张量×类型")
        self.ck_prewarm.setChecked(True)
        self.ck_prewarm.setToolTip(
            "开始时先把每个张量的每种合法量化类型都算好存池，\n"
            "之后遗传算法只从池里取，不再量化。\n"
            "1.8B 模型约 3054 个组合、18 GiB，耗时约 4 分钟。")

        row = QHBoxLayout()
        for w in (self.ck_no_revisit, self.ck_resume, self.ck_gpu,
                  self.ck_autoexport, self.ck_prewarm, self.ck_sparse,
                  self.ck_ternary):
            row.addWidget(w)
        row.addStretch(1)
        g.addLayout(row, 8, 0, 1, 5)

        return box

    def _build_button_bar(self):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)

        self.btn_start = QPushButton("开始")
        self.btn_pause = QPushButton("暂停")
        self.btn_stop = QPushButton("停止")
        self.btn_export = QPushButton("导出最优")

        self.btn_start.clicked.connect(self._on_start)
        self.btn_pause.clicked.connect(self._on_pause)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_export.clicked.connect(self._on_export)

        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_export.setEnabled(False)

        for b in (self.btn_start, self.btn_pause, self.btn_stop, self.btn_export):
            h.addWidget(b)
        h.addStretch(1)
        self.lbl_stat = QLabel("待开始")
        self.lbl_stat.setStyleSheet("font-weight:600;")
        h.addWidget(self.lbl_stat)
        return w

    def _build_progress_box(self):
        box = QGroupBox("进度")
        v = QVBoxLayout(box)
        self.pb = QProgressBar()
        self.pb.setRange(0, 0)          # 无上限时显示忙碌动画
        self.pb.setValue(0)
        v.addWidget(self.pb)
        self.lbl_detail = QLabel("—")
        v.addWidget(self.lbl_detail)
        return box

    def _build_chart_box(self):
        box = QGroupBox("KL — 体积 前沿")

        self.chart = QChart()
        self.chart.setTitle("横轴=体积 MiB，纵轴=KL（越靠左下越好）")
        self.chart.legend().setVisible(True)
        self.chart.legend().setAlignment(Qt.AlignBottom)

        self._all_pts.setName("历史最优")
        self._all_pts.setMarkerSize(6)
        self._all_pts.setColor(QColor(120, 160, 220))

        self._frontier.setName("当前前沿")
        self._frontier.setMarkerSize(11)
        self._frontier.setColor(QColor(220, 90, 70))

        self.chart.addSeries(self._all_pts)
        self.chart.addSeries(self._frontier)

        self.ax_x = QValueAxis()
        self.ax_x.setTitleText("体积 (MiB)")
        self.ax_y = QValueAxis()
        self.ax_y.setTitleText("KL")
        self.chart.addAxis(self.ax_x, Qt.AlignBottom)
        self.chart.addAxis(self.ax_y, Qt.AlignLeft)
        for s in (self._all_pts, self._frontier):
            s.attachAxis(self.ax_x)
            s.attachAxis(self.ax_y)

        view = QChartView(self.chart)
        view.setRenderHint(QPainter.Antialiasing)
        v = QVBoxLayout(box)
        v.addWidget(view)
        return box

    # ------------------------------------------------ 参数

    def _mode_key(self):
        return MODES[self.cb_mode.currentIndex()][1]

    def _sync_target_label(self):
        self.lbl_target.setText("(KL 上限)" if self._mode_key() == "min_size"
                                else "(体积上限 MiB)")
        if hasattr(self, "lbl_bpw_hint"):
            self._update_bpw_hint()

    def _pick_input(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择原始 GGUF", "",
                                           "GGUF (*.gguf);;全部 (*)")
        if p:
            self.ed_input.setText(p)

    def _pick_workdir(self):
        p = QFileDialog.getExistingDirectory(self, "选择工作目录")
        if p:
            self.ed_workdir.setText(p)

    def _pick_calib(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择校准语料", "",
                                           "文本 (*.txt);;全部 (*)")
        if p:
            self.ed_calib.setText(p)

    def _pick_canddir(self):
        d = QFileDialog.getExistingDirectory(self, "选择候选文件目录",
                                             self.ed_canddir.text() or "")
        if d:
            self.ed_canddir.setText(d)

    def _pick_imatrix(self):
        # llama.cpp 的 imatrix 只有两种格式：GGUF（新版）和 .dat（legacy 二进制）
        p, _ = QFileDialog.getOpenFileName(
            self, "选择 imatrix（可留空自动生成）", "",
            "imatrix (*.gguf *.dat);;GGUF (*.gguf);;legacy dat (*.dat);;全部 (*)")
        if p:
            self.ed_imatrix.setText(p)

    def _settings(self):
        mode = self._mode_key()
        tgt = self.ed_target.text().strip()
        s = {
            "input": self.ed_input.text().strip(),
            "workdir": self.ed_workdir.text().strip(),
            "calib": self.ed_calib.text().strip(),
            "imatrix": self.ed_imatrix.text().strip(),
            "mode": mode,
            "population": self.sp_pop.value(),
            "generations": (self.sp_gen.value() or None),
            "max_seconds": (self.sp_hours.value() * 3600 or None),
            "patience": (self.sp_patience.value() or None),
            "elitism": self.sp_elitism.value(),
            "tensors_min": self.sp_tmin.value(),
            "tensors_max": self.sp_tmax.value(),
            "mutation_rate": 0.25,
            "crossover_rate": 0.7,
            "workers": self.sp_workers.value(),
            "chunks": self.sp_chunks.value(),
            "n_ctx": 512,
            "devices": self.ed_devices.text().strip() or "0",
            "no_revisit": self.ck_no_revisit.isChecked(),
            "resume": self.ck_resume.isChecked(),
            "gpu": self.ck_gpu.isChecked(),
            "auto_export": self.ck_autoexport.isChecked(),
            "prewarm": self.ck_prewarm.isChecked(),
            "ternary": self.ck_ternary.isChecked(),
            "sparse": self.ck_sparse.isChecked(),
            "cand_dir": self.ed_canddir.text().strip() or None,
            "seed": 42,
            "target_kl": None,
            "target_size": None,
            "max_evals": (self.sp_maxevals.value() or None),
            "init_bpw": None,
        }
        if tgt:
            try:
                v = float(tgt)
            except ValueError:
                raise ValueError(f"目标值不是数字: {tgt!r}")
            if mode == "min_size":
                s["target_kl"] = v
            else:
                s["target_size"] = v

        bpw = self.ed_bpw.text().strip()
        if bpw:
            try:
                s["init_bpw"] = float(bpw)
            except ValueError:
                raise ValueError(f"target-bpw 不是数字: {bpw!r}")
        elif mode == "min_kl" and s["target_size"]:
            # 用户要求：初始 bpw 按目标体积自动反算
            s["init_bpw"] = self._auto_bpw(s["target_size"])
        return s

    def _auto_bpw(self, target_mib):
        """由目标体积反算 bpw。用当前模型统计参数量。"""
        if self._n_params is None:
            self._load_stats()
        if not self._n_params:
            return None
        try:
            import ga_core as C
            return C.target_mib_to_bpw(target_mib, self._slots_for_stats())
        except Exception:
            # 退化为手算，避免因读取失败中断
            meta = 5.0 * 1024 * 1024
            wb = target_mib * 1024 * 1024 - meta
            if wb <= 0 or not self._n_params:
                return None
            return max(0.5, min(16.0, wb * 8.0 / self._n_params))

    def _slots_for_stats(self):
        import gguf_lite
        import ga_core as C
        path = self.ed_input.text().strip()
        lr = gguf_lite.LiteReader(path)
        return C.build_slots(lr)

    def _load_stats(self):
        """读一次模型，缓存参数量，用于 bpw 反算。"""
        self._n_params = None
        path = self.ed_input.text().strip()
        if not path or not Path(path).is_file():
            return
        try:
            import gguf_lite
            import ga_core as C
            lr = gguf_lite.LiteReader(path)
            slots = C.build_slots(lr)
            self._n_params = sum(s.nrows * s.n_per_row for s in slots)
        except Exception:
            self._n_params = None

    def _update_bpw_hint(self):
        """在界面上显示当前会用的 bpw。"""
        self._n_params = None           # 模型可能变了，重新统计
        txt = self.ed_bpw.text().strip()
        if txt:
            try:
                float(txt)
                self.lbl_bpw_hint.setText(f"手动: {txt}")
            except ValueError:
                self.lbl_bpw_hint.setText("非法数字")
            return
        if self._mode_key() != "min_kl":
            self.lbl_bpw_hint.setText("min_size 模式不反算")
            return
        t = self.ed_target.text().strip()
        try:
            tgt = float(t)
        except ValueError:
            self.lbl_bpw_hint.setText("—")
            return
        bpw = self._auto_bpw(tgt)
        if bpw is None:
            self.lbl_bpw_hint.setText("无法反算（模型未就绪）")
        else:
            try:
                import ga_core as C
                tier, actual, est = C.estimate_llama_size_mib(
                    bpw, self._slots_for_stats())
                self.lbl_bpw_hint.setText(
                    f"自动 bpw≈{bpw:.2f} → llama.cpp 落到 {tier} "
                    f"({actual:.2f}BPW, ≈{est:.0f}MiB)")
            except Exception:
                self.lbl_bpw_hint.setText(f"自动 bpw≈{bpw:.3f}")

    # ------------------------------------------------ 动作

    def _on_start(self):
        if self.thread and self.thread.isRunning():
            QMessageBox.information(self, "提示", "已经在运行了")
            return
        try:
            s = self._settings()
        except ValueError as e:
            QMessageBox.critical(self, "参数错误", str(e))
            return

        if not s["input"] or not Path(s["input"]).is_file():
            QMessageBox.critical(self, "参数错误", "请选择存在的原始 GGUF")
            return
        if not s["calib"] or not Path(s["calib"]).is_file():
            QMessageBox.critical(self, "参数错误", "请选择存在的校准语料 txt")
            return
        if s["mode"] == "min_size" and s["target_kl"] is None:
            QMessageBox.critical(self, "参数错误", "当前模式需要填 KL 上限")
            return
        if s["mode"] == "min_kl" and s["target_size"] is None:
            QMessageBox.critical(self, "参数错误", "当前模式需要填体积上限")
            return

        # 重置视图
        self.log_view.clear()
        self._all_pts.clear()
        self._frontier.clear()
        self._points = 0
        self._t_start = time.time()
        self.ax_x.setRange(0, 100)
        self.ax_y.setRange(0, 1)

        gen = s["generations"]
        if gen is None:
            self.pb.setRange(0, 0)          # 忙碌
        else:
            self.pb.setRange(0, gen)
            self.pb.setValue(0)

        self.btn_start.setEnabled(False)
        # 一开始就可用：预热阶段也要能暂停/停止
        self.btn_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.btn_pause.setText("暂停")
        self.btn_export.setEnabled(True)
        self.lbl_stat.setText("启动中…")

        self.worker = Worker(s)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.log_sig.connect(self._append_log)
        self.worker.prog_sig.connect(self._on_prog)
        self.worker.point_sig.connect(self._on_point)
        self.worker.done_sig.connect(self._on_done)
        self.thread.start()

    def _on_pause(self):
        if not self.worker:
            return
        if self.worker._paused:
            self.worker.resume()
            self.btn_pause.setText("暂停")
            self._append_log("[用户] 继续")
        else:
            self.worker.pause()
            self.btn_pause.setText("继续")
            self._append_log("[用户] 已暂停（预热/GA 都会在下一个检查点停下）")

    def _on_stop(self):
        if not self.worker:
            return
        self.worker.stop()
        self._append_log("[用户] 已请求停止，会在下一个检查点退出"
                         "（预热阶段会立即在当前张量结束后停下）")
        # 不禁用按钮：允许重复点击，避免用户以为失效

    def _on_export(self):
        if not self.worker:
            QMessageBox.information(self, "提示", "还没开始搜索")
            return
        p, _ = QFileDialog.getSaveFileName(self, "导出最优模型",
                                           str(Path(self.ed_workdir.text()) / "best.gguf"),
                                           "GGUF (*.gguf)")
        if not p:
            return
        if self.worker.export(p):
            sz = Path(p).stat().st_size / 1048576
            self._append_log(f"[导出] {p}  ({sz:.1f} MiB)")
            QMessageBox.information(self, "完成", f"已导出\n{p}")
        else:
            QMessageBox.information(self, "提示", "还没有可导出的最优个体")

    # ------------------------------------------------ 信号处理

    def _append_log(self, msg):
        self.log_view.appendPlainText(msg)

    def _on_prog(self, d):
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
        self.lbl_stat.setText("  |  ".join(parts))

        if gen is not None and self.pb.maximum() > 0:
            self.pb.setValue(min(self.pb.maximum(), gen + 1))

        self.lbl_detail.setText(
            f"已绘制 {self._points} 个最优解点" if self._points else "—")

    def _on_point(self, size_mib, kl, feasible):
        self._points += 1
        self._all_pts.append(size_mib, kl)

        # 前沿：按体积升序，只保留 KL 严格下降的点
        pts = sorted(((p.x(), p.y()) for p in self._all_pts.points()),
                     key=lambda t: t[0])
        front = []
        best_kl = float("inf")
        for x, y in pts:
            if y < best_kl - 1e-12:
                front.append((x, y))
                best_kl = y
        self._frontier.clear()
        for x, y in front:
            self._frontier.append(x, y)

        xs = [p.x() for p in self._all_pts.points()]
        ys = [p.y() for p in self._all_pts.points()]
        if xs:
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            px = max(1.0, (xmax - xmin) * 0.08)
            py = max(1e-6, (ymax - ymin) * 0.10)
            self.ax_x.setRange(max(0.0, xmin - px), xmax + px)
            self.ax_y.setRange(max(0.0, ymin - py), ymax + py)

    def _on_done(self, d):
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_pause.setText("暂停")
        self.btn_stop.setEnabled(False)

        if d.get("error"):
            self.lbl_stat.setText(f"出错: {d['error']}")
            self.pb.setRange(0, 1)
            self.pb.setValue(0)
            return

        sz = d.get("final_size_mib")
        kl = d.get("final_kl")
        gen = d.get("generations")
        ev = d.get("evaluated")
        txt = "完成"
        if gen is not None:
            txt += f"  共 {gen+1} 代"
        if ev is not None:
            txt += f" / {ev} 次评估"
        if sz is not None:
            txt += f"  最优 {sz:.1f} MiB"
        if kl is not None:
            txt += f"  KL {kl:.6f}"
        self.lbl_stat.setText(txt)
        self.pb.setRange(0, 1)
        self.pb.setValue(1)

        if self.thread:
            self.thread.quit()
            self.thread.wait(3000)

    def _tick(self):
        if self.thread and self.thread.isRunning() and self._t_start:
            self.lbl_detail.setText(
                f"已绘制 {self._points} 个点   运行 {time.time()-self._t_start:.0f}s")

    # ------------------------------------------------ 启动参数

    def _parse_argv(self, argv):
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("-i", "--input")
        ap.add_argument("-w", "--workdir")
        ap.add_argument("--calib")
        try:
            a, _ = ap.parse_known_args(argv or [])
        except SystemExit:
            return
        if a.input:
            self.ed_input.setText(a.input)
        if a.workdir:
            self.ed_workdir.setText(a.workdir)
        if a.calib:
            self.ed_calib.setText(a.calib)

    def closeEvent(self, e):
        if self.thread and self.thread.isRunning():
            r = QMessageBox.question(self, "确认", "搜索还在运行，确定退出吗？",
                                     QMessageBox.Yes | QMessageBox.No)
            if r != QMessageBox.Yes:
                e.ignore()
                return
            if self.worker:
                self.worker.stop()
            self.thread.quit()
            self.thread.wait(5000)
        e.accept()


def main(argv=None):
    app = QApplication(sys.argv[:1])
    w = MainWindow(argv if argv is not None else sys.argv[1:])
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
