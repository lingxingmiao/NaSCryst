"""灵敏度分析 GUI：逐张量 × 逐量化的 KL 折线图。

功能：
  * 选择基准量化类型
  * 选择要分析的张量（可按层筛选）
  * 后台滚动测量：生成 → 算 KL → 删除（复用 ga_sensitivity_fast）
  * 实时折线图：X = 量化类型（按 bpw 排序），Y = KL
  * 每条曲线 = 一个张量
  * 结果保存到工作目录的 sensitivity.json（可断点续测）
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QSpinBox, QLabel, QListWidget, QLineEdit,
    QMessageBox, QProgressBar, QSplitter, QCheckBox,
)
from PySide6.QtCharts import (
    QChart, QChartView, QLineSeries, QValueAxis, QCategoryAxis,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ga_core as C
from ga_sensitivity_fast import FastSensitivity

DEFAULT_SRC = "model.f16.gguf"
DEFAULT_WD = "./work"
DEFAULT_CALIB = "calibration_data.txt"


class Worker(QObject):
    log_sig = Signal(str)
    point_sig = Signal(str, str, float, float)   # name, type, delta, size_delta
    done_sig = Signal(dict)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.stopped = False

    def stop(self):
        self.stopped = True

    def log(self, m):
        self.log_sig.emit(str(m))

    def run(self):
        try:
            c = self.cfg
            R = FastSensitivity(
                c["src"], c["imx"], c["calib"], Path(c["wd"]),
                base_type=c["base_type"], chunks=c["chunks"],
                devices=c["devices"], workers=c["workers"], log=self.log)
            if not (Path(c["wd"]) / "fast_base.gguf").exists() or c["rebuild"]:
                R.build_base()
            else:
                # 复用已有基准：仍需算 kl_base 和 state
                R.base = Path(c["wd"]) / "fast_base.gguf"
                R.kl_base = R.ev.eval_one(R.base)
                self.log(f"复用基准 KL={R.kl_base}")
                # 重建 state
                import ga_core as C2, ga_sparse as SP
                genes = {}
                for s in R.slots:
                    genes[s.name] = (c["base_type"] if s.quantizable
                                     and s.n_per_row % 256 == 0
                                     else s.src_type.name)
                R.base_genes = genes
                # state 从临时 asm 拿
                import struct
                lr = C2.gguf_lite.LiteReader(c["src"])
                slots = C2.build_slots(lr)
                asm = C2.SparseAssembler(lr, slots, None, log=lambda m: None)
                # 直接从文件重建简单 state：偏移与之前一致
                # 用 prepare 的确定性布局重算
                asm.prepare(genes, Path(c["wd"]) / "_state_probe.gguf")
                R.base_state = dict(asm._state[str(Path(c["wd"]) / "_state_probe.gguf")])
                (Path(c["wd"]) / "_state_probe.gguf").unlink(missing_ok=True)

            # 加载已有结果
            rf = Path(c["wd"]) / "sensitivity.json"
            done = {}
            if rf.exists() and not c["rebuild"]:
                try:
                    done = json.loads(rf.read_text(encoding="utf-8")).get("results", {})
                except Exception:
                    done = {}

            types = c["types"]
            names = c["names"]
            total = len(names) * len(types)
            n = 0
            t0 = time.time()
            for name in names:
                for tp in types:
                    if self.stopped:
                        break
                    key = f"{name}|{tp}"
                    if key in done and done[key].get("kl") is not None:
                        continue
                    rec = R.measure(name, tp)
                    done[key] = rec
                    n += 1
                    if rec["kl"] is not None:
                        self.point_sig.emit(name, tp, rec["delta"], rec["size"])
                    if n % 5 == 0:
                        rf.write_text(json.dumps({
                            "base_type": c["base_type"],
                            "kl_base": R.kl_base,
                            "results": done,
                        }, ensure_ascii=False, indent=1), encoding="utf-8")
                        self.log(f"{n} 个新结果，累计耗时 {time.time()-t0:.0f}s")
                if self.stopped:
                    break

            rf.write_text(json.dumps({
                "base_type": c["base_type"],
                "kl_base": R.kl_base,
                "results": done,
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            self.done_sig.emit({"done": len(done), "total": total})
        except Exception as e:
            import traceback
            self.log(f"[错误] {type(e).__name__}: {e}")
            self.log(traceback.format_exc()[-600:])
            self.done_sig.emit({"error": str(e)})


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("量化灵敏度分析 (KL 折线图)")
        self.resize(1400, 900)
        self.worker = None
        self.thread = None
        self.curves = {}
        self._build()

    def _build(self):
        w = QWidget()
        root = QVBoxLayout(w)
        self.setCentralWidget(w)

        # 顶部控制
        top = QHBoxLayout()
        self.ed_src = QLineEdit(DEFAULT_SRC)
        self.ed_wd = QLineEdit(DEFAULT_WD)
        self.ed_calib = QLineEdit(DEFAULT_CALIB)
        self.cb_base = QComboBox()
        self.cb_base.addItems(["IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ4_XS"])
        self.cb_base.setCurrentText("IQ3_XXS")
        self.sp_chunks = QSpinBox()
        self.sp_chunks.setRange(1, 16)
        self.sp_chunks.setValue(4)
        self.sp_workers = QSpinBox()
        self.sp_workers.setRange(1, 8)
        self.sp_workers.setValue(2)
        self.ck_rebuild = QCheckBox("重建基准")
        for lbl, ed in (("源模型", self.ed_src), ("工作目录", self.ed_wd),
                        ("语料", self.ed_calib)):
            top.addWidget(QLabel(lbl))
            top.addWidget(ed)
        top.addWidget(QLabel("基准"))
        top.addWidget(self.cb_base)
        top.addWidget(QLabel("chunks"))
        top.addWidget(self.sp_chunks)
        top.addWidget(QLabel("并行"))
        top.addWidget(self.sp_workers)
        top.addWidget(self.ck_rebuild)
        root.addLayout(top)

        # 主体：左列表 + 右图表
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("张量（双击加入曲线）"))
        self.lst_tensors = QListWidget()
        self.lst_tensors.itemDoubleClicked.connect(self._toggle_curve)
        lv.addWidget(self.lst_tensors)

        self.lst_curves = QListWidget()
        self.lst_curves.itemDoubleClicked.connect(self._remove_curve)
        lv.addWidget(QLabel("当前曲线（双击移除）"))
        lv.addWidget(self.lst_curves)

        self.btn_start = QPushButton("开始测量")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self._stop)
        lv.addWidget(self.btn_start)
        lv.addWidget(self.btn_stop)
        self.progress = QProgressBar()
        lv.addWidget(self.progress)

        right = QWidget()
        rv = QVBoxLayout(right)
        self.chart = QChart()
        self.chart.setTitle("逐张量灵敏度：ΔKL 与 Δ体积（相对基准）")
        self.axis_x = QCategoryAxis()
        self.axis_x.setTitleText("量化类型")
        self.axis_y = QValueAxis()
        self.axis_y.setTitleText("ΔKL (负=改善)")
        self.axis_y2 = QValueAxis()
        self.axis_y2.setTitleText("Δ体积 MiB (负=更小)")
        self.chart.addAxis(self.axis_x, Qt.AlignBottom)
        self.chart.addAxis(self.axis_y, Qt.AlignLeft)
        self.chart.addAxis(self.axis_y2, Qt.AlignRight)
        self.view = QChartView(self.chart)
        rv.addWidget(self.view)
        self.log = QListWidget()
        rv.addWidget(self.log)

        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([380, 1000])
        root.addWidget(split, 1)

        self._load_tensors()
        # 预加几条典型曲线（用户点开始就能直接跑）
        preset = ["blk.0.attn_k.weight", "blk.0.attn_q.weight",
                  "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]
        for name in preset:
            items = self.lst_tensors.findItems(name, Qt.MatchExactly)
            if items:
                self._toggle_curve(items[0])

    def _load_tensors(self):
        lr = C.gguf_lite.LiteReader(self.ed_src.text())
        slots = C.build_slots(lr)
        for s in slots:
            if s.quantizable and s.n_per_row % 256 == 0:
                self.lst_tensors.addItem(s.name)

    def _toggle_curve(self, item):
        name = item.text()
        if name in self.curves:
            return
        kl_series = QLineSeries()
        kl_series.setName(f"{name} ΔKL")
        self.chart.addSeries(kl_series)
        kl_series.attachAxis(self.axis_x)
        kl_series.attachAxis(self.axis_y)

        sz_series = QLineSeries()
        sz_series.setName(f"{name} Δ体积")
        pen = sz_series.pen()
        pen.setStyle(Qt.DashLine)
        sz_series.setPen(pen)
        self.chart.addSeries(sz_series)
        sz_series.attachAxis(self.axis_x)
        sz_series.attachAxis(self.axis_y2)

        self.curves[name] = (kl_series, sz_series)
        self.lst_curves.addItem(name)

    def _remove_curve(self, item):
        name = item.text()
        pair = self.curves.pop(name, None)
        if pair:
            for series in pair:
                self.chart.removeSeries(series)
        self.lst_curves.takeItem(self.lst_curves.row(item))

    def _types(self):
        # llama.cpp 支持的全部权重量化类型（28 种候选，排除 TQ 三值族，
        # 但包含 Q1_0/Q2_0/F8_E4M3 这些新类型）
        return [t for t in C.CANDIDATE_TYPES
                if t not in C.TERNARY_TYPES and t not in ("F16", "BF16")]

    def _start(self):
        if self.worker is not None:
            QMessageBox.information(self, "提示", "已在运行")
            return
        names = [self.lst_curves.item(i).text()
                 for i in range(self.lst_curves.count())]
        if not names:
            QMessageBox.information(self, "提示", "请双击左侧张量添加曲线")
            return

        wd = Path(self.ed_wd.text())
        imx = wd / "imatrix.gguf"
        if not imx.exists():
            QMessageBox.critical(self, "错误", f"缺少 {imx}")
            return

        # X 轴类型
        types = self._types()
        self.axis_x.clear()
        for i, t in enumerate(types):
            self.axis_x.append(t, i)

        cfg = {
            "src": self.ed_src.text(), "wd": str(wd),
            "calib": self.ed_calib.text(), "imx": str(imx),
            "base_type": self.cb_base.currentText(),
            "chunks": self.sp_chunks.value(),
            "workers": self.sp_workers.value(),
            "devices": (0,), "types": types, "names": names,
            "rebuild": self.ck_rebuild.isChecked(),
        }
        self.progress.setRange(0, len(names) * len(types))
        self.progress.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self.thread = QThread(self)
        self.worker = Worker(cfg)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log_sig.connect(self._log)
        self.worker.point_sig.connect(self._point)
        self.worker.done_sig.connect(self._done)
        self.worker.done_sig.connect(self.thread.quit)
        self.thread.start()

    def _stop(self):
        if self.worker:
            self.worker.stop()
            self._log("已请求停止")

    def _log(self, m):
        self.log.addItem(str(m))
        self.log.scrollToBottom()

    def _point(self, name, tname, delta, dsize_bytes):
        pair = self.curves.get(name)
        if pair is None:
            return
        types = self._types()
        if tname not in types:
            return
        x = types.index(tname)
        kl_series, sz_series = pair
        kl_series.append(x, delta)
        sz_series.append(x, dsize_bytes / 1048576.0)   # MiB
        self.progress.setValue(self.progress.value() + 1)

        # 自适应 Y 轴
        kls = [p.y() for p in kl_series.points()]
        szs = [p.y() for p in sz_series.points()]
        if kls:
            lo, hi = min(kls), max(kls)
            pad = max(0.001, (hi - lo) * 0.1)
            self.axis_y.setRange(min(0, lo) - pad, max(0, hi) + pad)
        if szs:
            lo, hi = min(szs), max(szs)
            pad = max(0.01, (hi - lo) * 0.1)
            self.axis_y2.setRange(min(0, lo) - pad, max(0, hi) + pad)

    def _done(self, info):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._log(f"完成: {info}")
        self.thread = None
        self.worker = None


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
