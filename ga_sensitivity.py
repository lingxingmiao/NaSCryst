"""逐张量灵敏度测量（滚动 GGUF，生成→算KL→删除）。

用户要求的工作方式：
  每次只处理 n 个 GGUF，实时生成、实时计算 KL、然后删除。

方法：
  1. 选一个基准配置（全模型用某一档，如 IQ3_XXS）
  2. 对目标张量 t 和候选类型 q，生成只改动 t 的 GGUF
     （用 llama-quantize --tensor-type-file）
  3. 算 KL，得到 delta = KL(基准) - KL(改动)
  4. 删掉 GGUF
  5. 全部测完后，由求解器按「每 MiB 的 KL 增益」选最优组合

因为时间无限，可以测完全部 225 × 类型 组合。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ga_core as C
import ga_main as M

# Windows 静默
if sys.platform == "win32":
    def _kw():
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        return {"creationflags": 0x08000000, "startupinfo": si}
else:
    def _kw():
        return {}


class SensitivityRunner:
    """滚动生成 GGUF → 算 KL → 删除。"""

    def __init__(self, src: str, calib: str, workdir: Path,
                 base_type: str = "IQ3_XXS", chunks: int = 4,
                 devices=(0,), workers: int = 2,
                 batch: int = 4, log=None):
        self.src = src
        self.calib = calib
        self.wd = Path(workdir)
        self.wd.mkdir(parents=True, exist_ok=True)
        self.tmp = self.wd / "sens_tmp"
        self.tmp.mkdir(exist_ok=True)
        self.base_type = base_type
        self.log = log or (lambda *a: None)

        self.qexe, self.pexe = M.find_tools(None)
        self.imx = self.wd / "imatrix.gguf"
        if not self.imx.exists():
            raise RuntimeError(f"缺少 imatrix: {self.imx}")

        self.ev = C.KLEvaluator(self.pexe, calib, n_ctx=512, chunks=chunks,
                                devices=devices, workers=workers, log=self.log)
        self.ev.prepare_base(src, self.wd)

        self.lr = C.gguf_lite.LiteReader(src)
        self.slots = C.build_slots(self.lr)
        self.base_cfg = None
        self.kl_base = None
        self.results = {}
        self.batch = batch

    def build_base(self):
        """生成基准 GGUF 并算 KL。"""
        p = self.wd / "sens_base.gguf"
        if not p.exists():
            cmd = [self.qexe, "--imatrix", str(self.imx),
                   self.src, str(p), self.base_type, "8"]
            self.log(f"生成基准 {self.base_type} …")
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", **_kw())
            if not p.exists():
                raise RuntimeError(f"基准生成失败: {(r.stderr or '')[-300:]}")
        self.kl_base = self.ev.eval_one(p)
        self.base_size = p.stat().st_size
        self.log(f"基准 KL={self.kl_base:.6f}  体积 {self.base_size/1048576:.1f} MiB")

        # 从基准 GGUF 读出每个张量的类型，作为后续改动的母本
        import gguf
        r = gguf.GGUFReader(str(p))
        self.base_cfg = {t.name: gguf.GGMLQuantizationType(int(t.tensor_type)).name
                         for t in r.tensors}
        return p

    def measure(self, name: str, tname: str, keep: bool = False) -> dict:
        """测一个 (张量, 类型) 改动的 KL 和体积。"""
        out = self.tmp / f"{self.batch}_{name.replace('/', '_')}_{tname}.gguf"
        tf = self.tmp / "override.txt"
        tf.write_text(f"{name}={tname.lower()}\n", encoding="utf-8")

        cmd = [self.qexe, "--imatrix", str(self.imx),
               "--tensor-type-file", str(tf),
               self.src, str(out), self.base_type, "8"]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", **_kw())
        if not out.exists():
            return {"name": name, "type": tname, "kl": None,
                    "error": (r.stderr or "")[-200:]}

        kl = self.ev.eval_one(out)
        size = out.stat().st_size
        if not keep:
            try:
                out.unlink()
            except OSError:
                pass
        return {"name": name, "type": tname, "kl": kl,
                "delta": (self.kl_base - kl) if kl is not None else None,
                "size": size, "dsize": size - self.base_size}

    def run_all(self, types, tensor_filter=None, max_items=None):
        """滚动测全部组合。"""
        self.build_base()
        slots = [s for s in self.slots if s.quantizable]
        if tensor_filter:
            slots = [s for s in slots if tensor_filter(s)]
        jobs = [(s.name, t) for s in slots for t in types
                if t != self.base_cfg.get(s.name)]
        if max_items:
            jobs = jobs[:max_items]

        self.log(f"共 {len(jobs)} 个待测组合，批大小 {self.batch}")
        t0 = time.time()
        for i, (name, tname) in enumerate(jobs):
            rec = self.measure(name, tname)
            self.results[f"{name}|{tname}"] = rec
            if (i + 1) % self.batch == 0 or i == len(jobs) - 1:
                # 每 n 个写一次盘（防止中途崩溃丢结果）
                self.save()
                ok = sum(1 for r in self.results.values() if r["kl"] is not None)
                self.log(f"  {i+1}/{len(jobs)}  成功 {ok}  耗时 {time.time()-t0:.0f}s")
        return self.results

    def save(self):
        p = self.wd / "sensitivity.json"
        p.write_text(json.dumps({
            "base_type": self.base_type,
            "kl_base": self.kl_base,
            "base_size": self.base_size,
            "results": self.results,
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    def load(self):
        p = self.wd / "sensitivity.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
