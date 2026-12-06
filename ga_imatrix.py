"""ga_imatrix.py -- 重要性矩阵（imatrix）支持。

为什么需要
----------
IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS 在 ggml 里是
    GGML_ASSERT(imatrix != NULL)
即**强制要求** imatrix 才能量化。IQ2_S / IQ3_S / IQ3_XXS / IQ4_XS 有 imatrix 时质量更好。

imatrix 是什么
--------------
每个权重张量对应一组「每列的重要性」float32（.in_sum2），以及一个 counts。
量化时算法会让重要列获得更高的重建精度。

生成方式
--------
    llama-imatrix -m model.gguf -f calib.txt -o imatrix.gguf -ngl 99
实测 1.8B 模型 8 chunks 约 8 秒，文件 2.3 MB。

格式
----
GGUF 文件，每个张量两个 entry：
    <tensor>.weight.in_sum2   shape=[ncols]  f32
    <tensor>.weight.counts    shape=[1]      f32
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf_lite


# ============================================================ 子进程静默
# GUI 里调 llama-* 时不要弹 CMD 窗口
if sys.platform == "win32":
    _CREATE_NO_WINDOW = 0x08000000
else:
    _CREATE_NO_WINDOW = 0


def _no_window_kwargs() -> dict:
    """subprocess 的静默参数（Windows 上隐藏控制台窗口）。"""
    if sys.platform == "win32":
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0          # SW_HIDE
        return {"creationflags": _CREATE_NO_WINDOW, "startupinfo": si}
    return {}


def generate_imatrix(model_gguf: str, calib_txt: str, out_path,
                     imatrix_exe: str, chunks: int = 8, n_ctx: int = 512,
                     ngl: int = 99, device: int = 0, log=None) -> Path | None:
    """跑 llama-imatrix 生成重要性矩阵。已存在且非空则直接复用。"""
    log = log or (lambda *a: None)
    out = Path(out_path)

    if out.exists() and out.stat().st_size > 1024:
        log(f"复用已有 imatrix {out.name} ({out.stat().st_size/1048576:.1f} MiB)")
        return out

    cmd = [imatrix_exe, "-m", str(model_gguf), "-f", str(calib_txt),
           "-o", str(out), "--chunks", str(chunks),
           "-c", str(n_ctx), "-ngl", str(ngl), "--device", f"CUDA{device}"]
    log("生成 imatrix: " + " ".join(cmd[1:]))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", **_no_window_kwargs())
    if not out.exists() or out.stat().st_size <= 1024:
        blob = (r.stderr or r.stdout or "")
        log(f"imatrix 生成失败(rc={r.returncode}):\n{blob[-800:]}")
        return None
    log(f"imatrix 就绪 {out.stat().st_size/1048576:.1f} MiB，"
        f"耗时 {time.time()-t0:.1f}s")
    return out


class Imatrix:
    """读取 imatrix 文件，按张量名提供每列重要性。

    支持两种格式（与 llama.cpp 的 common_imatrix_load 一致）：
      * GGUF 格式（.gguf）：每个张量有 <name>.in_sum2 / <name>.counts
      * legacy 二进制（.dat）：
            int32 n_entries
            对每个 entry:
                int32 len, char[len] name
                int32 ncall
                int32 nval
                float32[nval] sums
        用文件首字节区分：GGUF 以 'G'(0x47) 开头，legacy 是 int32 计数。
    """

    def __init__(self, path, log=None):
        self.path = Path(path)
        self.log = log or (lambda *a: None)
        self._mm = None
        self._fmt = None
        self.entries = {}          # name -> 内部键
        self._dat = {}             # legacy: name -> (offset, nval)

        with open(self.path, "rb") as f:
            head = f.read(4)

        if head[:4] == b"GGUF":
            self._init_gguf()
        else:
            self._init_dat()
        self.log(f"imatrix 格式 {self._fmt}，{len(self.entries)} 个张量")

    # -------------------------------------------------- GGUF

    def _init_gguf(self):
        self._fmt = "gguf"
        self.lr = gguf_lite.LiteReader(str(self.path))
        self._by_name = {t.name: t for t in self.lr.tensors}
        for name in self._by_name:
            if name.endswith(".in_sum2"):
                self.entries[name[: -len(".in_sum2")]] = name

    # -------------------------------------------------- legacy .dat

    def _init_dat(self):
        self._fmt = "dat"
        import struct
        with open(self.path, "rb") as f:
            buf = f.read()
        pos = 0
        n_entries = struct.unpack_from("<i", buf, pos)[0]
        pos += 4
        if n_entries < 1 or n_entries > 1_000_000:
            raise RuntimeError(f"imatrix .dat 条目数异常: {n_entries}")
        for _ in range(n_entries):
            ln = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            name = buf[pos:pos + ln].decode("utf-8", "replace")
            pos += ln
            ncall = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            nval = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            self._dat[name] = (pos, nval, ncall)
            self.entries[name] = name
            pos += nval * 4
        self._dat_buf = buf

    # -------------------------------------------------- 公共接口

    @property
    def mm(self):
        if self._mm is None:
            self._mm = np.memmap(str(self.path), dtype=np.uint8, mode="r")
        return self._mm

    def has(self, tensor_name: str) -> bool:
        return tensor_name in self.entries

    def get(self, tensor_name: str) -> np.ndarray | None:
        """返回该权重的每列重要性（float32 一维数组）。

        重要：两种格式存的都是「累计和」，必须除以计数才是真实重要性。
        这与 llama.cpp 的 common_imatrix_load + quantize.cpp 第 232-251 行一致：
            GGUF: values[i] = sums[i] / counts[j]
            DAT : values[i] = sums[i] / ncall
        """
        if tensor_name not in self.entries:
            return None

        if self._fmt == "dat":
            off, nval, ncall = self._dat[tensor_name]
            v = np.frombuffer(self._dat_buf[off:off + nval * 4],
                              dtype=np.float32).copy()
            if ncall > 0:
                v = v / np.float32(ncall)
            return v

        # GGUF
        t = self._by_name[self.entries[tensor_name]]
        n = int(np.prod(t.shape))
        off = self.lr._data_start + t.offset
        raw = bytes(self.mm[off:off + n * 4])
        v = np.frombuffer(raw, dtype=np.float32).copy()

        # 读对应 counts 张量
        cnt_name = tensor_name + ".counts"
        cnt = None
        if cnt_name in self._by_name:
            ct = self._by_name[cnt_name]
            cn = int(np.prod(ct.shape))
            co = self.lr._data_start + ct.offset
            cnt = np.frombuffer(bytes(self.mm[co:co + cn * 4]),
                                dtype=np.float32)
        if cnt is None or cnt.size == 0:
            return v
        # 逐列除以计数（v 可能被分成 cnt.size 段，每段 n/cnt.size 长）
        if v.size % cnt.size == 0 and cnt.size > 1:
            seg = v.size // cnt.size
            out = v.reshape(cnt.size, seg).copy()
            for j in range(cnt.size):
                c = float(cnt[j])
                out[j] = out[j] / c if c > 0 else np.float32(1.0)
            return out.reshape(-1)
        c0 = float(cnt[0])
        return v / c0 if c0 > 0 else v

    def summary(self) -> dict:
        d = {"fmt": self._fmt, "tensors": len(self.entries),
             "size_mib": self.path.stat().st_size / 1048576}
        if self._fmt == "gguf":
            d["chunks"] = self.lr.get("imatrix.chunk_count")
        return d
