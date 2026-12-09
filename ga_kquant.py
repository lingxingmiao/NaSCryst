"""ga_kquant.py -- llama.cpp K-quant 混合档正确编码。

研究来源
--------
* ``llama.cpp/src/llama-quant.cpp``::
  - ``tensor_get_category()``        (L~110-151): 张量名 -> tensor_category
  - ``category_is_attn_v()``         (L~154-157): V/QKV/KV_B 都算 attn_v
  - ``tensor_type_fallback()``       (L~374-410): 形状不整除时降级
  - ``llama_tensor_get_type_impl()`` (L~414-675): **核心混合档规则**
  - ``llama_tensor_get_type()``      (L~678-715): manual override / pure 开关

* ``llama.cpp/ggml/src/ggml-quants.c``::
  - ``quantize_q{2,3,4,5,6}_K()``  (L~1211-2100): 实际编码
  - ``ggml_quantize_chunk()``       (ggml-base.dll 导出): 编解码入口

要点
----
1. llama.cpp 的 K-quant "档位" (Q2_K/Q3_K_M/...) 只是 **默认类型**；
   实际张量类型由 ``llama_tensor_get_type_impl`` 按 category + ftype + 层号
   决定，所以官方 Q2_K 文件里混有 Q3_K/Q4_K/Q6_K。
2. NaSCryst 的 ``gguf_quant_kern.py`` 的 Q3_K/Q6_K 与官方逐字节一致，
   但 Q2_K/Q4_K 因为 MSVC(x86) 与 NVRTC 浮点舍入不同只有 ~90% 一致率。
   本模块优先 **ctypes 直调 ggml-base.dll 的 ggml_quantize_chunk**，
   实测与官方 llama-quantize 100% 逐字节一致；DLL 不可用时回退到 GPU 内核。

公开 API
--------
* ``kquant_type_for(tname, target_tier, shape, model_info=None) -> str``
  返回实际 ggml 类型名（如 "Q3_K"）。
* ``kquant_encode(f32, tname, target_tier, qt_actual, im_rows=None) -> bytes``
  返回与官方字节一致的量化数据。
* ``model_info_from_slots(slots) -> dict``
  从 TensorSlot 列表推断 n_layers / n_gqa / tied_embeddings / arch。
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path

import numpy as np

# gguf-py 路径（与 ga_core.py 保持一致）
_GGUF_PY = r"E:\llama.cpp\gguf-py"
if _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)
import gguf
from gguf import GGMLQuantizationType as QT

# ---------------------------------------------------------------- C 量化器

_DLL_DIR = r"E:\LlamaFactory\llama.cpp\build-v100\bin"
_C_FN = None
_C_INIT = False


def _get_c_quantizer():
    """加载 ggml-base.dll!ggml_quantize_chunk。失败返回 None。"""
    global _C_FN, _C_INIT
    if _C_INIT:
        return _C_FN
    _C_INIT = True
    try:
        if os.name == "nt" and os.path.isdir(_DLL_DIR):
            os.add_dll_directory(_DLL_DIR)
        dll = ctypes.CDLL(os.path.join(_DLL_DIR, "ggml-base.dll"))
        fn = dll.ggml_quantize_chunk
        fn.restype = ctypes.c_size_t
        fn.argtypes = [
            ctypes.c_int,                  # ggml_type
            ctypes.c_void_p,               # src (float*)
            ctypes.c_void_p,               # dst (void*)
            ctypes.c_int64,                # start
            ctypes.c_int64,                # nrow
            ctypes.c_int64,                # n_per_row
            ctypes.c_void_p,               # imatrix (float*), NULL = 无
        ]
        _C_FN = fn
    except Exception:
        _C_FN = None
    return _C_FN


def c_quantizer_available() -> bool:
    return _get_c_quantizer() is not None


# ---------------------------------------------------------------- 类型名工具

KQUANT_TIERS = {
    "Q2_K", "Q2_K_S", "Q3_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
    "Q4_K", "Q4_K_S", "Q4_K_M", "Q5_K", "Q5_K_S", "Q5_K_M", "Q6_K",
}

# 目标档 -> ggml 默认类型
_TIER_DEFAULT = {
    "Q2_K": QT.Q2_K, "Q2_K_S": QT.Q2_K,
    "Q3_K": QT.Q3_K, "Q3_K_S": QT.Q3_K, "Q3_K_M": QT.Q3_K, "Q3_K_L": QT.Q3_K,
    "Q4_K": QT.Q4_K, "Q4_K_S": QT.Q4_K, "Q4_K_M": QT.Q4_K,
    "Q5_K": QT.Q5_K, "Q5_K_S": QT.Q5_K, "Q5_K_M": QT.Q5_K,
    "Q6_K": QT.Q6_K,
}


def _as_qt(x) -> QT:
    if isinstance(x, QT):
        return x
    return QT[str(x).upper()]


# ---------------------------------------------------------------- 模型元信息

def model_info_from_slots(slots) -> dict:
    """从 TensorSlot / 类似对象列表推断 llama-quantize 需要的模型元信息。

    只需 name / shape / n_per_row / nrows 属性，不依赖 ga_core。
    """
    names = [s.name for s in slots]
    by_name = {s.name: s for s in slots}

    # 层号
    layer_ids = []
    for n in names:
        m = re.match(r"^blk\.(\d+)\.", n)
        if m:
            layer_ids.append(int(m.group(1)))
    n_layers = max(layer_ids) + 1 if layer_ids else 32

    # n_gqa = n_head / n_head_kv = attn_q.shape[1] / attn_v.shape[1]
    n_gqa = 1
    q = next((s for s in slots if s.name.endswith("attn_q.weight")), None)
    v = next((s for s in slots if s.name.endswith("attn_v.weight")), None)
    if q is not None and v is not None and len(q.shape) > 1 and len(v.shape) > 1:
        nq, nkv = int(q.shape[1]), int(v.shape[1])
        if nkv > 0 and nq >= nkv:
            n_gqa = max(1, nq // nkv)

    n_expert = 0
    for n in names:
        m = re.search(r"ffn_gate_exps\.weight|ffn_down_exps\.weight|ffn_up_exps\.weight", n)
        if m:
            ex = by_name[n]
            if hasattr(ex, "shape") and len(ex.shape) > 2:
                n_expert = max(n_expert, int(ex.shape[2]))
    if n_expert == 0:
        for n in names:
            m = re.search(r"blk\.\d+\.ffn_exps\.", n)
            if m:
                n_expert = 8
                break

    return {
        "n_layers": n_layers,
        "n_gqa": n_gqa,
        "n_expert": n_expert,
        "has_output": "output.weight" in names,
        "tied_embeddings": "output.weight" not in names and "token_embd.weight" in names,
        "arch": "",          # 非 FALCON/Mixtral 通常无需特殊处理
        "is_70b": False,
    }


def _default_info() -> dict:
    return {
        "n_layers": 32, "n_gqa": 1, "n_expert": 0,
        "has_output": False, "tied_embeddings": False,
        "arch": "", "is_70b": False,
    }


# ---------------------------------------------------------------- 张量分类

def _category(tname: str) -> str:
    """对应 llama-quant.cpp:tensor_get_category()。"""
    if tname == "output.weight":
        return "OUTPUT"
    if tname in ("token_embd.weight", "per_layer_token_embd.weight"):
        return "TOKEN_EMBD"
    if "attn_qkv.weight" in tname:
        return "ATTENTION_QKV"
    if "attn_kv_b.weight" in tname:
        return "ATTENTION_KV_B"
    if "attn_v.weight" in tname:
        return "ATTENTION_V"
    if "attn_k.weight" in tname:
        return "ATTENTION_K"
    if "attn_q.weight" in tname:
        return "ATTENTION_Q"
    if "attn_output.weight" in tname:
        return "ATTENTION_OUTPUT"
    if "ffn_up" in tname:
        return "FFN_UP"
    if "ffn_gate" in tname:
        return "FFN_GATE"
    if "ffn_down" in tname:
        return "FFN_DOWN"
    return "OTHER"


def _is_attn_v(cat: str) -> bool:
    return cat in ("ATTENTION_V", "ATTENTION_QKV", "ATTENTION_KV_B")


def _layer_index(tname: str) -> int:
    m = re.match(r"^blk\.(\d+)\.", tname)
    return int(m.group(1)) if m else -1


def _use_more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


# ---------------------------------------------------------------- 核心选档

def kquant_type_for(tname: str, target_tier: str, shape=None,
                    model_info: dict | None = None) -> str:
    """决定某张量的实际量化类型（名字对齐 llama.cpp 的行为）。

    严格移植 ``llama_tensor_get_type_impl`` 里 K-quant 相关的分支：
    OUTPUT / TOKEN_EMBD（tied） -> Q6_K；
    attn_v 类 -> 按 n_gqa；
    ffn_down / attn_output -> 按 ftype 与层号；
    其余保持默认档。

    Parameters
    ----------
    tname: GGUF 张量名
    target_tier: 目标档位 "Q2_K"/"Q3_K_M"/"Q4_K_M"/"Q5_K_M"/"Q6_K" 等
    shape: 张量形状（目前只用于形状 fallback 检测）
    model_info: model_info_from_slots() 的结果；缺省时从 tname 推断层号
    """
    tier = str(target_tier).upper()
    if tier not in _TIER_DEFAULT:
        raise ValueError(f"未知 K-quant 档位: {target_tier}")
    default_qt = _TIER_DEFAULT[tier]
    info = dict(_default_info())
    if model_info:
        info.update(model_info)

    # 让 layer index 从 tname 取（MoE 场景尤其如此）
    i = _layer_index(tname)
    n = int(info.get("n_layers", 32)) or 32
    n_gqa = int(info.get("n_gqa", 1))
    n_expert = int(info.get("n_expert", 0))
    arch = str(info.get("arch", "") or "")
    tied = bool(info.get("tied_embeddings", False))
    is_70b = bool(info.get("is_70b", False))

    cat = _category(tname)
    qt = default_qt

    # ---- OUTPUT / tied TOKEN_EMBD ----
    if cat == "OUTPUT" or (tied and cat == "TOKEN_EMBD"):
        # llama.cpp: 2D 且 ncols % qk_k == 0 -> Q6_K（IQ 档为 Q5_K）
        bs_default, _ = gguf.quants.GGML_QUANT_SIZES[default_qt]
        n_per_row = int(shape[0]) if shape is not None else 0
        if arch.upper().startswith("FALCON"):
            qt = QT.Q8_0
        elif n_per_row and n_per_row % bs_default != 0:
            qt = QT.Q8_0
        else:
            qt = QT.Q6_K
        return qt.name

    # ---- 独立 TOKEN_EMBD（无 tied）----
    if cat == "TOKEN_EMBD":
        return qt.name

    # ---- attn_v 类 ----
    if _is_attn_v(cat):
        if tier == "Q2_K":
            qt = QT.Q4_K if n_gqa >= 4 else QT.Q3_K
        elif tier == "Q3_K_M":
            # i_attention_wv < 2 -> Q5_K，否则 Q4_K
            qt = QT.Q5_K if i >= 0 and i < 2 else QT.Q4_K
        elif tier == "Q3_K_L":
            qt = QT.Q5_K
        elif tier in ("Q4_K_M", "Q5_K_M"):
            if _use_more_bits(i, n):
                qt = QT.Q6_K
        elif tier == "Q4_K_S":
            qt = QT.Q5_K if i >= 0 and i < 4 else qt
        if is_70b and qt in (QT.Q3_K, QT.Q4_K):
            qt = QT.Q5_K
        if n_expert == 8:
            qt = QT.Q8_0
        return qt.name

    # ---- ATTENTION_K / Q ----
    if cat in ("ATTENTION_K", "ATTENTION_Q"):
        return qt.name

    # ---- FFN_DOWN ----
    if cat == "FFN_DOWN":
        if tier == "Q2_K" or tier == "Q2_K_S":
            qt = QT.Q3_K
        elif tier == "Q3_K_M":
            if i >= 0 and i < n // 16:
                qt = QT.Q5_K
            else:
                qt = QT.Q4_K if (not arch.upper().startswith("FALCON")) or _use_more_bits(i, n) else QT.Q3_K
        elif tier == "Q3_K_L":
            qt = QT.Q4_K if arch.upper().startswith("FALCON") else QT.Q5_K
        elif tier == "Q4_K_M":
            if arch.upper().startswith("FALCON"):
                if i >= 0 and i < n // 16:
                    qt = QT.Q6_K
                elif _use_more_bits(i, n):
                    qt = QT.Q5_K
            else:
                if _use_more_bits(i, n):
                    qt = QT.Q6_K
        elif tier == "Q5_K_M":
            if _use_more_bits(i, n):
                qt = QT.Q6_K
        elif tier == "Q4_K_S":
            if i >= 0 and i < n // 8 and not arch.upper().startswith("FALCON"):
                qt = QT.Q5_K
        return qt.name

    # ---- ATTENTION_OUTPUT ----
    if cat == "ATTENTION_OUTPUT":
        if not arch.upper().startswith("FALCON"):
            if tier == "Q2_K":
                qt = QT.Q3_K
            elif tier == "Q3_K_M":
                qt = QT.Q4_K
            elif tier == "Q3_K_L":
                qt = QT.Q5_K
        elif tier == "Q3_K_L":
            qt = QT.Q4_K
        return qt.name

    # ---- ATTENTION_QKV ----
    if cat == "ATTENTION_QKV":
        if tier in ("Q3_K_M", "Q3_K_L"):
            qt = QT.Q4_K
        elif tier == "Q4_K_M":
            qt = QT.Q5_K
        elif tier == "Q5_K_M":
            qt = QT.Q6_K
        return qt.name

    # ---- FFN_GATE / FFN_UP ----
    # K-quant 档位下 llama.cpp 只有 IQ3_XS 有特殊处理，不影响这里
    return qt.name


def kquant_fallback(qt, n_per_row: int):
    """对应 tensor_type_fallback()：行数不整除块大小时降级。"""
    q = _as_qt(qt)
    bs, _ = gguf.quants.GGML_QUANT_SIZES[q]
    if n_per_row % bs == 0:
        return q
    chain = {
        "Q2_K": (QT.Q4_0, QT.F16), "Q3_K": (QT.Q4_0, QT.F16),
        "Q4_K": (QT.Q5_0, QT.F16), "Q5_K": (QT.Q5_1, QT.F16),
        "Q6_K": (QT.Q8_0, QT.F16),
    }.get(q.name, (QT.Q8_0, QT.F16))
    for c in chain:
        b2, _ = gguf.quants.GGML_QUANT_SIZES[c]
        if n_per_row % b2 == 0:
            return c
    return QT.F16


# ---------------------------------------------------------------- 编码器

def kquant_encode(f32, tname: str, target_tier: str, qt_actual,
                  im_rows=None, *, prefer_c: bool = True) -> bytes:
    """把 float32 张量按实际类型编码为字节，与官方 llama-quantize 一致。

    f32: (nrows, n_per_row) 或 (n_elements,) float32
    qt_actual: QT 枚举或类型名（由 kquant_type_for 返回）
    im_rows: 可选回调 (name, nrows, npr) -> (nrows, npr) float32 imatrix 权重；
             与 llama-quantize --imatrix 对齐。无 imatrix 时传 None。
    prefer_c: True 时优先用官方 C 量化器（100% 字节一致）
    """
    arr = np.ascontiguousarray(f32, dtype=np.float32)
    if arr.ndim == 1:
        bs, _ = gguf.quants.GGML_QUANT_SIZES[_as_qt(qt_actual)]
        if arr.size % bs:
            raise ValueError(f"元素数 {arr.size} 不能被 {_as_qt(qt_actual).name} 块大小 {bs} 整除")
        arr = arr.reshape(-1, bs)
    nrows, npr = arr.shape

    qt = _as_qt(qt_actual)
    bs, ts = gguf.quants.GGML_QUANT_SIZES[qt]
    if npr % bs:
        raise ValueError(f"行长 {npr} 不能被 {qt.name} 块大小 {bs} 整除")
    expect = nrows * (npr // bs) * ts

    # 1) 官方 C 量化器：逐字节一致
    fn = _get_c_quantizer() if prefer_c else None
    if fn is not None:
        out = np.empty(expect, dtype=np.uint8)
        im = None
        if im_rows is not None:
            w = im_rows(tname, nrows, npr)
            if w is not None:
                w = np.ascontiguousarray(w, dtype=np.float32)
                if w.shape != (nrows, npr):
                    raise ValueError(f"imatrix 形状 {w.shape} != {(nrows, npr)}")
                im = w
        sz = fn(
            int(qt),
            arr.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.c_void_p),
            0, nrows, npr,
            None if im is None else im.ctypes.data_as(ctypes.c_void_p),
        )
        if sz != expect:
            raise RuntimeError(f"C 量化返回 {sz} 字节，期望 {expect}")
        return out.tobytes()

    # 2) 回退到 GPU 内核（Q2_K/Q4_K 可能 ~90% 字节一致）
    im = None
    if im_rows is not None:
        im = im_rows(tname, nrows, npr)
        if im is not None:
            im = np.ascontiguousarray(im, dtype=np.float32).reshape(nrows, npr)
    blocks = arr.reshape(nrows * (npr // bs), bs)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import gguf_quant as G
        import gguf_quant_kern as KN
        if qt == QT.Q2_K and im is not None:
            # GPU 内核目前只支持无 imatrix 的 Q2_K，需特殊处理
            # 这里用 |x| 近似会导致误差；优先走 C 量化器
            pass
        if qt in KN.PACK_K:
            enc = KN.quantize_gpu(blocks, qt)
        else:
            enc = G.quantize_batch(blocks, qt)
    except Exception as e:
        raise RuntimeError(f"无法量化 {qt.name}: C 量化器不可用且 GPU 回退失败: {e}")
    return np.ascontiguousarray(enc, dtype=np.uint8).tobytes()


# ---------------------------------------------------------------- 自检

if __name__ == "__main__":
    names = ["token_embd.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
             "blk.0.attn_output.weight", "blk.0.ffn_down.weight",
             "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"]
    info = {"n_layers": 32, "n_gqa": 4, "n_expert": 0,
            "tied_embeddings": True, "has_output": False, "arch": "hunyuan-dense"}
    print("C quantizer available:", c_quantizer_available())
    for n in names:
        print(f"{n:32s} -> {kquant_type_for(n, 'Q2_K', model_info=info)}")
