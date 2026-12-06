"""轻量 GGUF 读取器：只解析头部 + KV + tensor info，不展开大数组。

gguf-py 的 GGUFReader 会把 tokenizer 的 65536 个 token 字符串全部解析成
Python 对象（130 万次 numpy memmap 操作，实测 5.4s）。本模块只做:
  * 读 magic/version/tensor_count/kv_count
  * 遍历 KV，但**字符串数组只记录偏移，不展开**
  * 解析 tensor info（名字/维度/类型/偏移）

这样打开一个 700 MiB 的 GGUF 只需几十毫秒。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GGUF_MAGIC = 0x46554747
GGUF_VERSION = (2, 3)

# GGUF metadata value types
T_UINT8, T_INT8, T_UINT16, T_INT16 = 0, 1, 2, 3
T_UINT32, T_INT32, T_FLOAT32 = 4, 5, 6
T_BOOL, T_STRING, T_ARRAY = 7, 8, 9
T_UINT64, T_INT64, T_FLOAT64 = 10, 11, 12

_SCALAR_FMT = {
    T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h",
    T_UINT32: "<I", T_INT32: "<i", T_FLOAT32: "<f", T_BOOL: "<?",
    T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d",
}
_SCALAR_SIZE = {k: struct.calcsize(v) for k, v in _SCALAR_FMT.items()}


@dataclass
class LiteTensor:
    name: str
    shape: tuple        # gguf 顺序，shape[0] 是最快的维度
    ggml_type: int
    offset: int         # 相对数据区起点
    nbytes: int


@dataclass
class LiteKV:
    key: str
    vtype: int
    value: object        # 标量是 Python 值；字符串数组是 None（未展开）


class LiteReader:
    """只读元信息，不碰权重数据。"""

    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self._f = open(self.path, "rb")
        self._parse_header()
        self._parse_kv()
        self._parse_tensors()
        self._data_start = self._align(self._f.tell(), self.alignment)
        self._f.close()

    @staticmethod
    def _align(n, a):
        return n + ((-n) % a)

    def _read(self, n):
        b = self._f.read(n)
        if len(b) != n:
            raise ValueError("文件被截断")
        return b

    def _parse_header(self):
        magic, version = struct.unpack("<II", self._read(8))
        if magic != GGUF_MAGIC:
            raise ValueError(f"不是 GGUF 文件 (magic=0x{magic:08x})")
        if version not in GGUF_VERSION:
            raise ValueError(f"不支持的 GGUF 版本 {version}")
        self.version = version
        self.n_tensors, self.n_kv = struct.unpack("<QQ", self._read(16))

    # ---- 跳过值（关键：大数组只跳不读）----
    def _skip_value(self, vtype):
        if vtype in _SCALAR_SIZE:
            self._f.seek(_SCALAR_SIZE[vtype], 1)
            return None
        if vtype == T_STRING:
            n = struct.unpack("<Q", self._read(8))[0]
            self._f.seek(n, 1)
            return None
        if vtype == T_ARRAY:
            sub, cnt = struct.unpack("<IQ", self._read(12))
            if sub in _SCALAR_SIZE:
                self._f.seek(_SCALAR_SIZE[sub] * cnt, 1)
            elif sub == T_STRING:
                # 字符串数组：逐个跳（每个只有 8 字节长度 + 内容）
                for _ in range(cnt):
                    n = struct.unpack("<Q", self._read(8))[0]
                    self._f.seek(n, 1)
            elif sub == T_ARRAY:
                for _ in range(cnt):
                    self._skip_value(T_ARRAY)
            else:
                raise ValueError(f"未知数组元素类型 {sub}")
            return None
        raise ValueError(f"未知值类型 {vtype}")

    def _read_scalar(self, vtype):
        return struct.unpack(_SCALAR_FMT[vtype], self._read(_SCALAR_SIZE[vtype]))[0]

    def _read_string(self):
        n = struct.unpack("<Q", self._read(8))[0]
        return self._read(n).decode("utf-8", errors="replace")

    def _parse_kv(self):
        self.kv = {}
        for _ in range(self.n_kv):
            key = self._read_string()
            vtype = struct.unpack("<I", self._read(4))[0]
            if vtype in _SCALAR_FMT:
                self.kv[key] = LiteKV(key, vtype, self._read_scalar(vtype))
            elif vtype == T_STRING:
                self.kv[key] = LiteKV(key, vtype, self._read_string())
            elif vtype == T_ARRAY:
                sub, cnt = struct.unpack("<IQ", self._read(12))
                if sub == T_UINT32 and cnt <= 64:
                    vals = struct.unpack(f"<{cnt}I", self._read(4 * cnt))
                    self.kv[key] = LiteKV(key, vtype, list(vals))
                elif sub == T_INT32 and cnt <= 64:
                    vals = struct.unpack(f"<{cnt}i", self._read(4 * cnt))
                    self.kv[key] = LiteKV(key, vtype, list(vals))
                else:
                    # 大数组：跳过，只记类型
                    if sub in _SCALAR_SIZE:
                        self._f.seek(_SCALAR_SIZE[sub] * cnt, 1)
                    elif sub == T_STRING:
                        for _ in range(cnt):
                            n = struct.unpack("<Q", self._read(8))[0]
                            self._f.seek(n, 1)
                    else:
                        raise ValueError(f"未处理数组 {sub}")
                    self.kv[key] = LiteKV(key, vtype, None)
            else:
                raise ValueError(f"未知 KV 类型 {vtype}")

    def _parse_tensors(self):
        self.tensors = []
        for _ in range(self.n_tensors):
            name = self._read_string()
            n_dims = struct.unpack("<I", self._read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", self._read(8 * n_dims))
            gtype = struct.unpack("<I", self._read(4))[0]
            off = struct.unpack("<Q", self._read(8))[0]
            self.tensors.append(LiteTensor(name, tuple(int(d) for d in dims), gtype, off, 0))

    # ---- 便捷接口 ----
    @property
    def alignment(self):
        kv = self.kv.get("general.alignment")
        return int(kv.value) if kv else 32

    @property
    def arch(self):
        kv = self.kv.get("general.architecture")
        return kv.value if kv else "llama"

    def get(self, key, default=None):
        kv = self.kv.get(key)
        return kv.value if kv else default

    def iter_kv(self):
        """产出 (key, value)，value 为大数组时为 None。"""
        for k, kv in self.kv.items():
            yield k, kv.value, kv.vtype

    def __repr__(self):
        return (f"LiteReader({self.path.name}, tensors={self.n_tensors}, "
                f"kv={self.n_kv}, arch={self.arch})")


def read_array_value(lr: "LiteReader", key: str):
    """按 key 重新定位并完整读出一个数组值（用于 tokenizer 词表等大数组）。

    这是唯一需要真正展开大数组的地方（写头部时必须原样复制）。
    """
    f = open(lr.path, "rb")
    try:
        f.read(8)
        f.read(16)
        for _ in range(lr.n_kv):
            n = struct.unpack("<Q", f.read(8))[0]
            k = f.read(n).decode("utf-8", errors="replace")
            vtype = struct.unpack("<I", f.read(4))[0]
            if k != key:
                _skip_in(f, vtype)
                continue
            if vtype != T_ARRAY:
                return None
            sub, cnt = struct.unpack("<IQ", f.read(12))
            if sub in _SCALAR_FMT:
                raw = f.read(_SCALAR_SIZE[sub] * cnt)
                return list(struct.unpack(f"<{cnt}{_SCALAR_FMT[sub][1]}", raw))
            if sub == T_STRING:
                out = []
                for _ in range(cnt):
                    ln = struct.unpack("<Q", f.read(8))[0]
                    out.append(f.read(ln).decode("utf-8", errors="replace"))
                return out
            return None
        return None
    finally:
        f.close()


def _skip_in(f, vtype):
    """在已打开的 file 上跳过某个值。"""
    if vtype in _SCALAR_SIZE:
        f.seek(_SCALAR_SIZE[vtype], 1)
    elif vtype == T_STRING:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == T_ARRAY:
        sub, cnt = struct.unpack("<IQ", f.read(12))
        if sub in _SCALAR_SIZE:
            f.seek(_SCALAR_SIZE[sub] * cnt, 1)
        elif sub == T_STRING:
            for _ in range(cnt):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
        else:
            for _ in range(cnt):
                _skip_in(f, sub)
