"""快速版逐张量灵敏度测量。

原理：
  1. 用 SparseAssembler 建一次稀疏基准 GGUF（按 BF16 预留固定 offset）
  2. 每个 (张量, 类型) 组合：
     - 复制稀疏结构到临时文件（或直接改基准）
     - 只改该张量的数据段 + type 字段
     - 算 KL
  3. 不重写整个 730 MiB 模型，只改几十 KB

关键：
  * 源文件是 F16 GGUF，我们用 encode_quant 直接编码
  * imatrix 通过回调传给 encode_quant
  * 稀疏文件在 Z 盘（内存盘），复制极快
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

import gguf
import ga_core as C
import ga_imatrix as IM
import ga_sparse as SP


class FastSensitivity:
    """快速灵敏度：稀疏基准 + 原位改单张量。"""

    def __init__(self, src: str, imatrix: str, calib: str, workdir: Path,
                 base_type: str = "IQ3_XXS", chunks: int = 4,
                 devices=(0,), workers: int = 2, log=None):
        self.src = src
        self.wd = Path(workdir)
        self.wd.mkdir(parents=True, exist_ok=True)
        self.tmp = self.wd / "fast_tmp"
        self.tmp.mkdir(exist_ok=True)
        self.base_type = base_type
        self.log = log or (lambda *a: None)

        self.im = IM.Imatrix(imatrix)
        self.lr = C.gguf_lite.LiteReader(src)
        self.slots = C.build_slots(self.lr)
        self.by_name = {s.name: s for s in self.slots}

        # imatrix 回调
        def im_rows(name, nrows, npr):
            if not self.im.has(name):
                return None
            v = self.im.get(name)
            if v is None or v.size != npr:
                return None
            return np.tile(v.astype(np.float32), (nrows, 1))
        self.im_rows = im_rows

        # KLEvaluator
        import ga_main as M
        qexe, self.pexe = M.find_tools(None)
        self.ev = C.KLEvaluator(self.pexe, calib, n_ctx=512, chunks=chunks,
                                devices=devices, workers=workers, log=self.log)
        self.ev.prepare_base(src, self.wd)

        # 编码缓存：按需量化，(name, type) -> bytes
        self.enc_cache = {}
        # 基准配置（build_base 或外部设置）
        self.base_genes = {
            s.name: (base_type if s.quantizable and s.n_per_row % 256 == 0
                     else s.src_type.name)
            for s in self.slots
        }

    def _f32(self, s):
        mm = np.memmap(self.src, dtype=np.uint8, mode="r")
        raw = bytes(mm[s.src_off:s.src_off + s.src_nbytes])
        # 按源类型解析：F32(0) / F16(1) / BF16(30)
        import gguf as _gguf
        from gguf import GGMLQuantizationType as _QT
        st = int(s.src_type)
        if st == int(_QT.F32):
            arr = np.frombuffer(raw, np.float32)
        elif st == int(_QT.F16):
            arr = np.frombuffer(raw, np.float16).astype(np.float32)
        elif st == int(_QT.BF16):
            u = np.frombuffer(raw, np.uint16).astype(np.uint32)
            f = (u << 16).view(np.float32)
            arr = f
        else:
            arr = np.frombuffer(raw, np.float16).astype(np.float32)
        return arr.reshape(s.nrows, s.n_per_row)

    def _encode(self, name, tname):
        key = (name, tname)
        if key in self.enc_cache:
            return self.enc_cache[key]
        s = self.by_name[name]
        qt = C.type_of(tname)
        if s.nbytes_for(qt) <= 0:
            return None
        x = self._f32(s)
        data = C.encode_quant(s, tname, qt, x, im_rows=self.im_rows)
        self.enc_cache[key] = data
        return data

    def build_base(self):
        """构建一次稀疏基准文件，返回路径。"""
        self.base = self.wd / "fast_base.gguf"
        if self.base.exists():
            self.base.unlink()

        # 先用 llama-quantize 生成一个紧凑基准（拿到正确的 tensor_info）
        # 不，直接用 SparseAssembler 从 F16 构建
        pool = None  # 不用池
        asm = C.SparseAssembler(self.lr, self.slots, pool, log=self.log)

        genes = {}
        for s in self.slots:
            if s.quantizable and s.n_per_row % 256 == 0:
                genes[s.name] = self.base_type
            else:
                genes[s.name] = s.src_type.name
        # 固定张量（norm 等 F32）直接写源文件字节，不编码
        for s in self.slots:
            if s.name in genes and not s.quantizable:
                continue

        # 自建稀疏文件：用 prepare 建骨架，再逐张量写
        asm.prepare(genes, self.base)
        st = asm._state[str(self.base)]
        self.base_state = dict(st)      # 保存偏移，供 measure 用
        import struct
        import time as _time
        _t0 = _time.time()
        for _i, s in enumerate(self.slots):
            if (_i + 1) % 20 == 0:
                self.log(f"  基准编码 {_i+1}/{len(self.slots)}  "
                         f"{_time.time()-_t0:.0f}s  "
                         f"当前 {s.name}")
            tname = genes[s.name]
            if not s.quantizable:
                # 固定张量：直接复制源字节
                mm = np.memmap(self.src, dtype=np.uint8, mode="r")
                data = bytes(mm[s.src_off:s.src_off + s.src_nbytes])
            else:
                data = self._encode(s.name, tname)
            if data is None:
                continue
            SP.write_at(self.base, st["head_len"] + st["data_off"][s.name], data)
            SP.write_at(self.base, st["ti_pos"][s.name],
                        struct.pack("<I", int(C.type_of(tname))))

        self.base_genes = genes
        self.kl_base = self.ev.eval_one(self.base)
        self.log(f"基准 KL={self.kl_base}  "
                 f"实际 {SP.real_size(self.base)/1048576:.1f} MiB")
        return self.base

    def measure(self, name, tname):
        """改一个张量，算 KL。"""
        out = self.tmp / f"{name}_{tname}.gguf"
        shutil.copyfile(self.base, out)      # 稀疏文件复制（只复制实际块）

        data = self._encode(name, tname)
        if data is None:
            return {"name": name, "type": tname, "kl": None}

        # 读 state（base 的）
        # 从 base 的 asm 状态拿偏移；这里重新构造
        st = self.base_state
        import struct
        SP.write_at(out, st["head_len"] + st["data_off"][name], data)
        SP.write_at(out, st["ti_pos"][name], struct.pack("<I", int(C.type_of(tname))))

        kl = self.ev.eval_one(out)
        try:
            out.unlink()
        except OSError:
            pass
        return {"name": name, "type": tname, "kl": kl,
                "delta": (self.kl_base - kl) if kl is not None else None,
                "dsize": len(data) - len(self._encode(name, self.base_genes[name]))}
