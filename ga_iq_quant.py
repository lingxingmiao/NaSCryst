"""ga_iq_quant.py -- IQ1/IQ2/IQ3 系列的量化实现（移植自 ggml-quants.c）。

块结构（QK_K=256）
------------------
  IQ2_XXS  66 B  = fp16 d(2) + qs[64]
  IQ2_XS   74 B  = fp16 d(2) + qs[64] + scales[8]
  IQ2_S    82 B  = fp16 d(2) + qs[64] + qh[8] + scales[8]
  IQ3_XXS  98 B  = fp16 d(2) + qs[96]
  IQ3_S   110 B  = fp16 d(2) + qs[64] + qh[8] + signs[32] + scales[4]
  IQ1_S    50 B  = fp16 d(2) + qs[32] + qh[16]
  IQ1_M    56 B  = fp16 d(2) + qs[32] + qh[16] + scales[6]

核心机制
--------
每个 8 元素小组映射到 E8 lattice 上的一个格点。做法是：
  1. 把 32 个元素分成 4 组 x 8 个
  2. 每组算 2-bit 索引 u（8 个 2-bit 拼成 16 位）
  3. 查 map[u]：
       >= 0 -> 直接是格点下标
       <  0 -> 在该索引的邻居列表里按加权距离找最优格点
  4. 格点坐标 (1/3/5/7) 反推 2-bit 码

map / neighbours 由 ga_iq_tables 运行时生成。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gguf
from gguf import GGMLQuantizationType as QT

import ga_iq_tables as GT

QK_K = 256
GROUP_MAX_EPS = 1e-15


# ============================================================ C 语义原语

def nearest_int(x):
    """ggml nearest_int: round-half-to-EVEN（6bit 魔数法）。"""
    a = np.asarray(x, dtype=np.float32)
    v = a + np.float32(12582912.0)
    i = v.view(np.int32)
    return (i & 0x007FFFFF) - 0x00400000


def _grid_points(name: str) -> np.ndarray:
    """返回 2-bit 码坐标（0..3），用于 L 的计算。

    注意区分两套坐标：
      * kgrid 解出的 2-bit 码 l ∈ {0,1,2,3}
      * 反量化时用的实际格点值 p = 2l+1（IQ2 是 1/3/5/7，
        但 gguf-py 里 IQ2_XXS 存成 8/25/43，即 p*4 的近似——见下面说明）
    """
    return GT.grid_points(name)


# IQ2_XXS/XXS/XS/S 的格点在 gguf 里存的字节值
# （ggml 的 iq2xxs_grid 元素是 0x08/0x19/0x2b，对应 2-bit 码 0/1/2）
# 2-bit 码 -> 反量化时实际乘的字节值
# （ggml iq2xxs_grid 的元素是 0x08/0x19/0x2b = 8/25/43，对应码 0/1/2）
_IQ2_BYTE_VALUE = {0: 8.0, 1: 25.0, 2: 43.0}


def grid_byte_values(name: str) -> np.ndarray:
    """把格点坐标换成反量化时实际乘的字节值。

    GT.grid_points 给的是坐标 p = 2l+1（1/3/5），
    而 ggml 反量化用的是 l 对应的字节值 8/25/43。
    关系：byte = 8 + 17*l + 1*(l>=2 的额外修正) —— 实测就是 {0:8, 1:25, 2:43}。
    """
    codes = GT.grid_points(name)                # (gsize, 8) 值域 1/3/5/7
    l = ((codes.astype(np.int32) - 1) // 2)      # -> 0/1/2/3
    out = np.zeros_like(codes, dtype=np.float32)
    for code, byte in _IQ2_BYTE_VALUE.items():
        out[l == code] = byte
    return out


# ============================================================ make_qp_quants

def make_qp_quants(n: int, nmax: int, x: np.ndarray, w: np.ndarray):
    """移植 make_qp_quants。返回 (scale, L)。

    x: (n,) float32  只含非负值（调用方已取绝对值）
    w: (n,) float32  量化权重
    """
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    mx = np.float32(x.max()) if n else np.float32(0.0)
    if mx < np.float32(GROUP_MAX_EPS):
        return np.float32(0.0), np.zeros(n, dtype=np.uint8)

    iscale = np.float32(nmax) / mx
    L = nearest_int(iscale * x)
    scale = np.float32(np.float32(1.0) / iscale)

    def mse_of(isc: np.float32):
        l = nearest_int(isc * x)
        l = np.minimum(nmax, l).astype(np.float32)
        diff = x - np.float32(scale_of(isc)) * l
        return np.float32(np.sum(w * diff * diff))

    def scale_of(isc):
        return np.float32(np.float32(1.0) / isc)

    best_mse = mse_of(iscale)

    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        isc = np.float32((np.float32(0.1 * is_) + np.float32(nmax)) / mx)
        m = mse_of(isc)
        if m < best_mse:
            best_mse = m
            iscale = isc

    l = np.minimum(nmax, nearest_int(iscale * x)).astype(np.int32)
    L = l.astype(np.uint8)
    lf = l.astype(np.float32)
    sumlx = np.float32(np.sum(w * x * lf))
    suml2 = np.float32(np.sum(w * lf * lf))

    for _ in range(5):
        n_changed = 0
        for i in range(n):
            wi = np.float32(w[i])
            xi = np.float32(x[i])
            li = np.float32(L[i])
            slx = np.float32(sumlx - wi * xi * li)
            sl2 = np.float32(suml2 - wi * li * li)
            if slx > 0 and sl2 > 0:
                # C 只做 MIN(nmax, ...)，不做 MAX(0, ...)
                # L 是 uint8，负值在 C 里会回绕；这里用 int 转换避免溢出
                new_l = int(min(nmax, int(nearest_int(np.float32(xi * sl2 / slx)))))
                if 0 <= new_l <= 255 and new_l != L[i]:
                    slx = np.float32(slx + wi * xi * np.float32(new_l))
                    sl2 = np.float32(sl2 + wi * np.float32(new_l) * np.float32(new_l))
                    if np.float32(slx * slx * suml2) > np.float32(sumlx * sumlx * sl2):
                        L[i] = new_l
                        sumlx = slx
                        suml2 = sl2
                        n_changed += 1
        if n_changed == 0:
            break

    scale = np.float32(sumlx / suml2) if suml2 > 0 else np.float32(0.0)
    return scale, L


# ============================================================ 邻居搜索

class IQTables:
    """某个 IQ 类型的 map / offsets / neighbours（带缓存）。"""

    _cache = {}

    @classmethod
    def get(cls, name: str, cache_dir=None) -> dict:
        if name in cls._cache:
            return cls._cache[name]
        d = GT.load_or_build(name, cache_dir or r"I:\ga_iq_tables",
                             log=lambda *a: None)
        cls._cache[name] = d
        return d


def find_best_neighbour(tab: dict, u: int, gvals: np.ndarray,
                        xval: np.ndarray, weight: np.ndarray,
                        scale: float, name: str = "IQ2_XXS"):
    """在该 8 元组的邻居里按加权距离找最优格点。

    对应 C 的 iq2_find_best_neighbour。关键细节：

      搜索时 C 用的是 kgrid_q2xs 里的坐标值 p = 2l+1 ∈ {1,3,5,7}：
          float q = pg[i];           // p
          float diff = scale*q - xval[i];
      而不是反量化时用的字节值 8/25/43。

      两者通过 scale 换算统一：反量化 y = db*grid_byte，
      db = scale/8，且 grid_byte ≈ 8p，所以 y ≈ scale*p —— 一致。

    gvals: (gsize, 8) 坐标值 p（1/3/5/7），由 GT.grid_points 给出
    """
    m = tab["map"][u]
    if m >= 0:
        gi = int(m)
        return gi, _L_of_index(gi, name)

    off = int(-m - 1)
    nbs = tab["_nbs_of"](off)
    if nbs.size == 0:
        gi = 0
        return gi, _L_of_index(gi, name)

    cand = gvals[nbs]                              # (k, 8) 坐标值 1/3/5/7
    diff = scale * cand - xval[None, :]
    d2 = np.sum(weight[None, :] * diff * diff, axis=1)
    j = int(np.argmin(d2))
    gi = int(nbs[j])
    return gi, _L_of_index(gi, name)


# 由格点下标反查它的 2-bit 码（在 _L_TABLE 里缓存）
_L_TABLE: dict = {}


def _L_of_index(gi: int, name: str = "IQ2_XXS") -> np.ndarray:
    """由格点下标反查它的 2-bit 码（0..3）。

    注意：GT.grid_points 返回的是坐标值 p = 2l+1（1/3/5/7），
    所以要转回 2-bit 码 l = (p-1)/2。
    """
    key = (name, gi)
    v = _L_TABLE.get(key)
    if v is None:
        codes = GT.grid_points(name)
        v = ((codes[gi].astype(np.int32) - 1) // 2).astype(np.int8)
        _L_TABLE[key] = v
    return v


def _make_nbs_lookup(tab):
    """给 tab 加上「按 offset 取邻居列表」的快速查找。"""
    off = tab["offsets"]
    nb = tab["neighbours"]
    order = np.argsort(off[off >= 0])
    starts = off[off >= 0][order]
    ends = np.append(starts[1:], nb.size)

    def lookup(o):
        k = int(np.searchsorted(starts, o))
        if k >= starts.size or starts[k] != o:
            return np.zeros(0, dtype=np.uint16)
        return nb[starts[k]:ends[k]]

    tab["_nbs_of"] = lookup


def _prepare(tab):
    if "_nbs_of" not in tab:
        _make_nbs_lookup(tab)
    return tab


# ============================================================ IQ2_XXS

def iq2_xxs_encode_row(x: np.ndarray, qw: np.ndarray,
                       cache_dir=None) -> bytes:
    """单行 -> IQ2_XXS 字节（nblock * 66）。

    x:  (n_per_row,) float32，需为 QK_K 倍数
    qw: (n_per_row,) float32 imatrix 权重（**必须**，ggml 里是断言强制）
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    n = x.size
    assert n % QK_K == 0
    nbl = n // QK_K

    name = "IQ2_XXS"
    tab = _prepare(IQTables.get(name, cache_dir))
    gvals = GT.grid_points(name).astype(np.float32)
    kmap = tab["map"]

    kMaxQ = 3
    out = bytearray()

    for ibl in range(nbl):
        xbl = x[ibl * QK_K:(ibl + 1) * QK_K]
        wbl = qw[ibl * QK_K:(ibl + 1) * QK_K]
        sigma2 = np.float32(np.sum(xbl * xbl) / np.float32(QK_K))

        # C 里 q2 是 uint32 q2[2*(QK_K/32)]，通过 memcpy 落到 64 字节。
        # 每个 32 元素组占 q2[2*ib]（格点索引 x4）和 q2[2*ib+1]（符号+scale）
        n_ib32 = QK_K // 32
        q2 = np.zeros(2 * n_ib32, dtype=np.uint32)
        scales = np.zeros(n_ib32, dtype=np.float32)
        max_scale = np.float32(0.0)

        for ib in range(QK_K // 32):
            xb = xbl[32 * ib:32 * ib + 32]
            qwb = wbl[32 * ib:32 * ib + 32]
            weight = (qwb * np.sqrt(sigma2 + xb * xb)).astype(np.float32)
            waux = np.sqrt(weight).astype(np.float32)

            # ---- 符号处理：每组 8 个，负号翻到正，奇数个则翻最小的那个 ----
            xval = np.abs(xb).astype(np.float32)
            block_signs = np.zeros(4, dtype=np.uint8)
            for k in range(4):
                s = 0
                nflip = 0
                for i in range(8):
                    if xb[8 * k + i] < 0:
                        nflip += 1
                        s |= (1 << i)
                if nflip % 2:
                    j0 = 8 * k
                    wv = (weight[j0:j0 + 8] * xb[j0:j0 + 8] * xb[j0:j0 + 8]).astype(np.float32)
                    imin = int(np.argmin(wv))
                    xval[j0 + imin] = -xval[j0 + imin]
                    s ^= (1 << imin)
                block_signs[k] = s & 127

            mx = np.float32(xval.max())
            if mx < np.float32(GROUP_MAX_EPS):
                scales[ib] = 0.0
                L = np.zeros(32, dtype=np.uint8)
                continue

            # ---- 初始 scale 估计 ----
            # C: make_qp_quants(32, kMaxQ+1, xval, L, weight)
            #    nmax = kMaxQ+1 = 4  -> L 值域 0..4
            # 之后都按 MIN(kMaxQ-1, l) = MIN(2, l) 截断
            scale, _L0 = make_qp_quants(32, kMaxQ + 1, xval, weight)
            eff_max = np.float32(scale * np.float32(kMaxQ))
            if eff_max <= 0:
                scales[ib] = 0.0
                L = np.zeros(32, dtype=np.uint8)
                continue

            # ---- 在 ±6 个尺度候选里搜索 ----
            L = np.zeros(32, dtype=np.uint8)
            best = np.float32(0.0)
            L_prev = None
            for is_ in range(-6, 7):
                # C: id = (2*kMaxQ-1 + is*0.1f)/eff_max
                idv = np.float32((2 * kMaxQ - 1 + np.float32(0.1) * np.float32(is_)) / eff_max)
                this_scale = np.float32(np.float32(1.0) / idv)

                Laux = np.zeros(32, dtype=np.int8)
                for k in range(4):
                    for i in range(8):
                        l = nearest_int(np.float32(0.5) * (idv * xval[8 * k + i] - np.float32(1.0)))
                        Laux[8 * k + i] = int(np.clip(l, 0, kMaxQ - 1))

                    u = 0
                    for i in range(8):
                        u |= (int(Laux[8 * k + i]) << (2 * i))

                    _, Lg = find_best_neighbour(
                        tab, u, gvals, xval[8 * k:8 * k + 8],
                        waux[8 * k:8 * k + 8], float(this_scale))
                    Laux[8 * k:8 * k + 8] = Lg

                if is_ > -6 and L_prev is not None and np.array_equal(Laux, L_prev):
                    continue
                L_prev = Laux.copy()

                q = (2 * Laux.astype(np.float32) + np.float32(1.0))
                sumqx = np.float32(np.sum(weight * xval * q))
                sumq2 = np.float32(np.sum(weight * q * q))
                if sumq2 > 0 and np.float32(sumqx * sumqx) > np.float32(best * sumq2):
                    scale = np.float32(sumqx / sumq2)
                    best = np.float32(scale * sumqx)
                    L = Laux.astype(np.uint8)

            # ---- 用最终 scale 再定一次 L（C 原文）----
            if scale > 0:
                idv = np.float32(np.float32(1.0) / scale)
                Lf = L.astype(np.int8).copy()
                for k in range(4):
                    u = 0
                    for i in range(8):
                        l = int(np.clip(
                            nearest_int(np.float32(0.5) * (idv * xval[8 * k + i] - np.float32(1.0))),
                            0, kMaxQ - 1))
                        u |= (l << (2 * i))
                    _, Lg = find_best_neighbour(
                        tab, u, gvals, xval[8 * k:8 * k + 8],
                        waux[8 * k:8 * k + 8], float(scale))
                    Lf[8 * k:8 * k + 8] = Lg
                L = Lf.astype(np.uint8)

                q = (2 * L.astype(np.float32) + np.float32(1.0))
                sumqx = np.float32(np.sum(weight * xval * q))
                sumq2 = np.float32(np.sum(weight * q * q))
                if sumq2 > 0:
                    scale = np.float32(sumqx / sumq2)

            if scale < 0:
                scale = -scale
                for k in range(4):
                    block_signs[k] = (~block_signs[k]) & 127

            # ---- 写 q2 ----
            # q2[2*ib+0]：4 个组的格点索引，第 k 组占 << 8*k
            # q2[2*ib+1]：低 28 位是 4 个 7-bit 符号，高 4 位稍后写 scale
            word_lo = np.uint32(0)
            word_hi = np.uint32(0)
            for k in range(4):
                u = 0
                for i in range(8):
                    u |= (int(L[8 * k + i]) << (2 * i))
                gi = int(kmap[u])
                if gi < 0:
                    raise RuntimeError(f"IQ2_XXS: 点 {u} 不在格点里（算法内部错误）")
                word_lo |= np.uint32((gi & 0xFF) << (8 * k))
                word_hi |= np.uint32((int(block_signs[k]) & 127) << (7 * k))
            q2[2 * ib + 0] = word_lo
            q2[2 * ib + 1] = word_hi

            scales[ib] = scale
            max_scale = np.float32(max(max_scale, scale))

        # ---- 写 d 和每个组的 scale（放进 q2[2*ib+1] 的高 4 位）----
        if max_scale == 0:
            out += np.zeros(2, np.uint8).tobytes()
            out += np.zeros(QK_K // 4, np.uint8).tobytes()
            continue

        d = np.float32(max_scale / np.float32(31.0))
        idv = np.float32(np.float32(1.0) / d)
        for ib in range(n_ib32):
            l = int(np.clip(
                nearest_int(np.float32(0.5) * (idv * scales[ib] - np.float32(1.0))), 0, 15))
            q2[2 * ib + 1] |= np.uint32(l << 28)

        out += np.array([d], dtype=np.float16).view(np.uint8).tobytes()
        out += q2.astype(np.uint32).tobytes()

    return bytes(out)


def iq2_xxs_encode(x: np.ndarray, qw: np.ndarray, cache_dir=None) -> np.ndarray:
    """批量编码 IQ2_XXS。x/qw: (nrows, n_per_row) -> (nrows, npr//256*66)"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    qw = np.ascontiguousarray(qw, dtype=np.float32)
    assert x.shape == qw.shape, "IQ2_XXS 必须提供与输入同形的 imatrix 权重"
    nrows, npr = x.shape
    assert npr % QK_K == 0
    rowb = (npr // QK_K) * 66
    out = np.empty((nrows, rowb), dtype=np.uint8)
    for r in range(nrows):
        out[r] = np.frombuffer(iq2_xxs_encode_row(x[r], qw[r], cache_dir), dtype=np.uint8)
    return out


# ============================================================ GPU 搜索入口

_FUSED = {"mod": None, "tried": False}


def _get_fused(name, cache_dir=None, device=0):
    """取融合 GPU 内核；不可用返回 None。"""
    if not _FUSED["tried"]:
        _FUSED["tried"] = True
        try:
            import ga_iq_fused
            if ga_iq_fused.HAS_CUPY:
                _FUSED["mod"] = ga_iq_fused
        except Exception:
            _FUSED["mod"] = None
    if _FUSED["mod"] is None:
        return None
    try:
        return _FUSED["mod"].IQFused.get(name, cache_dir, device)
    except Exception:
        return None

_CSR_CACHE = {}


def _csr_for(name, cache_dir=None):
    """按类型构建/缓存 CSR 表（kmap/cnt/offs/nbs/coord/lig）。"""
    if name in _CSR_CACHE:
        return _CSR_CACHE[name]
    import ga_iq_tables as _GT
    tab = _prepare(IQTables.get(name, cache_dir))
    pts = _GT.grid_points(name)
    kmap = tab["map"].astype(np.int64)
    nb = tab["neighbours"]
    starts = tab["offsets"][tab["offsets"] >= 0]
    order = np.argsort(starts)
    starts = starts[order]
    ends = np.append(starts[1:], nb.size)
    km = kmap.size
    cnt = np.zeros(km, np.int64)
    offs = np.zeros(km, np.int64)
    neg = np.nonzero(kmap < 0)[0]
    ks = np.searchsorted(starts, -kmap[neg] - 1)
    for t, i in enumerate(neg):
        k = int(ks[t])
        if k >= starts.size or starts[k] != (-kmap[i] - 1):
            continue
        cnt[i] = int(ends[k] - starts[k])
        offs[i] = int(starts[k])
    pos = np.nonzero(kmap >= 0)[0]
    cnt[pos] = 1
    offs[pos] = (nb.size + np.arange(pos.size)).astype(np.int64)
    nbs_flat = np.concatenate([nb.astype(np.uint16),
                               tab["map"][pos].astype(np.uint16)]).astype(np.int64)
    coord = pts.astype(np.float32)[nbs_flat]
    lig = ((pts.astype(np.int32) - 1) // 2).astype(np.int32)
    d = {"kmap": kmap, "cnt": cnt, "offs": offs, "nbs": nbs_flat,
         "coord": coord, "lig": lig}
    _CSR_CACHE[name] = d
    return d

_IQ2GPU = {"mod": None, "tried": False}
_IQ2_SEARCHERS = {}


def _iq2_searcher(name, cache_dir=None, device=0):
    """返回 IQ2 系列的 GPU/CPU 搜索器。

    重要：IQGpuSearcher 的构造函数要 ~0.15s（上传 CSR 表到显存），
    所以按 (name, device) 缓存，不要每次 slice 都重建。
    """
    key = (name, device)
    if key in _IQ2_SEARCHERS:
        return _IQ2_SEARCHERS[key]

    if not _IQ2GPU["tried"]:
        _IQ2GPU["tried"] = True
        try:
            import ga_iq_gpu
            if ga_iq_gpu.HAS_CUPY:
                _IQ2GPU["mod"] = ga_iq_gpu
        except Exception:
            _IQ2GPU["mod"] = None
    if _IQ2GPU["mod"] is None:
        _IQ2_SEARCHERS[key] = None
        return None
    try:
        inst = _IQ2GPU["mod"].IQGpuSearcher(name, cache_dir, device)
    except Exception:
        inst = None
    _IQ2_SEARCHERS[key] = inst
    return inst


def iq2_encode_batch(x, qw, ftype="IQ2_XXS", cache_dir=None, gpu_device=0,
                     max_blocks=16384):
    """向量化编码 IQ2_XXS / IQ2_XS / IQ2_S。

    内存控制：按「超块」分片处理。每个 256 元素超块的中间量约
    NIS*4*8*4*2 字节 ≈ 3.3 KiB；token_embd 这类大张量一次算完会要 66 GiB，
    所以按 max_blocks 片一批，片内向量化、片间串行。
    """
    import gguf
    from gguf import GGMLQuantizationType as QT

    x = np.ascontiguousarray(x, dtype=np.float32)
    nrows, npr = x.shape
    assert npr % QK_K == 0
    nblk = npr // QK_K
    total_blocks = nrows * nblk

    qtc = getattr(QT, ftype)
    bs, tsz = gguf.quants.GGML_QUANT_SIZES[qtc]

    if ftype == "IQ2_S":
        # IQ2_S 按 16 元素分块，结构与其他 IQ2 不同，走专用实现
        import ga_iq2s as S
        return S.iq2_s_encode_batch(x, qw, cache_dir, gpu_device,
                                    max_blocks=max_blocks)

    qw_arr = None if qw is None else np.ascontiguousarray(qw, np.float32)
    if qw_arr is not None:
        qw_arr = qw_arr.reshape(-1, QK_K)

    xflat = x.reshape(-1, QK_K)
    out = np.empty((total_blocks, tsz), dtype=np.uint8)

    step = max(1, int(max_blocks))
    for s in range(0, total_blocks, step):
        e = min(s + step, total_blocks)
        wsl = None if qw_arr is None else qw_arr[s:e]
        out[s:e] = _iq2_encode_slice(xflat[s:e], wsl, ftype, bs, tsz, cache_dir)

    return out.reshape(nrows, nblk * tsz)


def _iq2_encode_slice(xb, wb, ftype, bs, tsz, cache_dir=None, gpu_device=0):
    """处理一批超块（xb 形状 (M, 256)），返回 (M, tsz) uint8。"""
    sel_best = None
    import gguf
    from gguf import GGMLQuantizationType as QT

    nblk = 1
    kMaxQ = 3
    # C: IQ2_XXS 用 32 元素块（8 组 x 4 元组）+ 13 候选
    #    IQ2_XS  用 16 元素块（16 组 x 2 元组）+ 19 候选
    if ftype == "IQ2_XS":
        BLK = 16
        NIS = 19
    else:
        BLK = 32
        NIS = 13
    n_ib = QK_K // BLK
    n_grp = BLK // 8

    tab = _prepare(IQTables.get(ftype, cache_dir))
    gvals = GT.grid_points(ftype).astype(np.float32)
    _srch_cache = {"inst": None, "done": False}

    def _get_srch():
        if not _srch_cache["done"]:
            _srch_cache["inst"] = _iq2_searcher(ftype, cache_dir, gpu_device)
            _srch_cache["done"] = True
        return _srch_cache["inst"]

    M = xb.shape[0]
    sigma2 = np.sum(xb * xb, axis=1, dtype=np.float32) / np.float32(QK_K)
    if ftype != "IQ2_XS":
        # IQ2_XXS: sigma2 = 2*sumx2/QK_K；IQ2_XS: sigma2 = sumx2/QK_K
        sigma2 = np.float32(2.0) * sigma2
    xg = xb.reshape(M, n_ib, BLK)
    if wb is not None:
        wg = wb.reshape(M, n_ib, BLK)
        weight = (wg * np.sqrt(np.repeat(sigma2, n_ib).reshape(M, n_ib)[..., None]
                               + xg * xg)).astype(np.float32)
    else:
        weight = (xg * xg).astype(np.float32)

    # 符号 + 奇数翻转：优先 numba（比 Python 循环快 50x）
    xval = None
    signs = None
    if ftype != "IQ2_S":
        try:
            import ga_numba_kernels as NK
            if NK.HAS_NUMBA:
                xval, signs = NK.iq2_signs_batch(xg, weight, M, n_ib, n_grp)
        except Exception:
            xval = None

    if xval is None:
        xval = np.abs(xg).astype(np.float32)
        blk = (xg < 0).reshape(M, n_ib, n_grp, 8)
        nflip = blk.sum(axis=3)
        s_bits = np.zeros((M, n_ib, 4), dtype=np.uint8)
        for i in range(8):
            s_bits |= (blk[..., i].astype(np.uint8) << i)
        odd = (nflip % 2) == 1
        if np.any(odd):
            wv4 = (weight.reshape(M, n_ib, n_grp, 8) * xg.reshape(M, n_ib, n_grp, 8) ** 2)
            imin = np.argmin(wv4, axis=3)
            mm, ii, kk = np.nonzero(odd)
            for a, b, c in zip(mm, ii, kk):
                j = int(imin[a, b, c])
                xval[a, b, 4 * c + j] = -xval[a, b, 4 * c + j]
                s_bits[a, b, c] ^= np.uint8(1 << j)
        signs = s_bits & 127
    else:
        # numba 路径下 IQ2_S 不做符号处理（它的 xval 就是 |x|）
        pass

    G = M * n_ib
    xv = xval.reshape(G, BLK)
    wv = weight.reshape(G, BLK)
    waux = np.sqrt(wv).astype(np.float32)

    mx = xv.max(axis=1).astype(np.float32)
    valid = mx >= np.float32(GROUP_MAX_EPS)
    safe_mx = np.where(valid, mx, np.float32(1.0)).astype(np.float32)

    # ---- 用融合 GPU 内核一次算完 候选构造 + 邻居搜索 + 打分 ----
    # 融合版比分步快 60x（实测 572ms -> 9ms / 32768 组）
    # 融合内核只支持 IQ2_XXS 的 32 元素块 / 13 候选布局
    fused = None if ftype == "IQ2_XS" else _get_fused(ftype, cache_dir, gpu_device)
    if fused is not None:
        score_all, Lcand_all, scale_all = fused.encode(xv, wv, waux, safe_mx, None)
        jbest = np.argmax(score_all, axis=1)
        ar = np.arange(G)
        ok = score_all[ar, jbest] > 0
        scale_best = np.where(valid, safe_mx / np.float32(2 * kMaxQ - 1),
                              np.float32(0.0)).astype(np.float32)
        Lbest = np.zeros((G, BLK), dtype=np.uint8)
        if np.any(ok):
            sc = scale_all[ar, jbest].astype(np.float32)
            scale_best = np.where(ok, sc, scale_best).astype(np.float32)
            Lbest = np.where(ok[:, None], Lcand_all[ar, jbest], Lbest).astype(np.uint8)
        del score_all, Lcand_all, scale_all
    else:
        # 回退：numpy 分步实现
        _is_lo = -9 if ftype == "IQ2_XS" else -6

        # 优先级 0：GPU 融合内核（16 元素块版，比 numpy 快 8~13 倍）
        _gpu_done = False
        if ftype == "IQ2_XS":
            try:
                import ga_iq_fused as _GF
                _fk = _GF.IQFused.get(ftype, cache_dir, gpu_device, is_range=(-9, 9))
                if _fk is not None:
                    _sc_g, _L_g, _sca_g = _fk.encode_blk(xv, wv, waux, safe_mx, None, BLK)
                    _jb = np.argmax(_sc_g, axis=1)
                    _ar = np.arange(G)
                    _ok = _sc_g[_ar, _jb] > 0
                    Lbest = np.where(_ok[:, None], _L_g[_ar, _jb], 0).astype(np.uint8)
                    scale_best = np.where(_ok, _sca_g[_ar, _jb],
                                          safe_mx / np.float32(2 * kMaxQ - 1)).astype(np.float32)
                    pos = _ok & valid
                    _gpu_done = True
            except Exception:
                _gpu_done = False

        if _gpu_done:
            pass
        else:
            # 优先 numba 候选构造（省 ~40% 时间）
            _u_nb = None
            try:
                import ga_numba_kernels as _NK2
                if _NK2.HAS_NUMBA:
                    _u_nb, _ts_nb = _NK2.iq2_cand_batch(
                        xv, safe_mx, _is_lo, NIS, BLK, n_grp, kMaxQ)
            except Exception:
                _u_nb = None

            if _u_nb is not None:
                u = _u_nb
                ts_all = _ts_nb
                idv_all = (np.float32(1.0) / ts_all).astype(np.float32)
            else:
                is_arr = np.arange(_is_lo, -_is_lo + 1, dtype=np.float32)
                idv_all = ((np.float32(2 * kMaxQ - 1) + np.float32(0.1) * is_arr[None, :])
                           / safe_mx[:, None]).astype(np.float32)
                ts_all = (np.float32(1.0) / idv_all).astype(np.float32)
                l0 = nearest_int(np.float32(0.5) * (
                    idv_all[:, :, None] * xv[:, None, :] - np.float32(1.0)))
                l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
                u = np.zeros((G, NIS, n_grp), dtype=np.int32)
                for k in range(n_grp):
                    for i in range(8):
                        u[:, :, k] |= (l0[:, :, 8 * k + i] << (2 * i))
            Qall = G * NIS * n_grp
            uf = u.reshape(Qall)
            x8b = np.broadcast_to(xv.reshape(G, 1, n_grp, 8), (G, NIS, n_grp, 8)).reshape(Qall, 8)
            w8b = np.broadcast_to(waux.reshape(G, 1, n_grp, 8), (G, NIS, n_grp, 8)).reshape(Qall, 8)
            ts_flat = np.broadcast_to(ts_all[:, :, None], (G, NIS, n_grp)).reshape(Qall)
            Lg_all = None
            if ftype in ("IQ2_XXS", "IQ2_XS"):
                try:
                    import ga_numba_kernels as NK
                    if NK.HAS_NUMBA:
                        csr = _csr_for(ftype, cache_dir)
                        Lg_all = NK.grid_search_batch_L(
                            uf.astype(np.int64), np.ascontiguousarray(x8b),
                            np.ascontiguousarray(w8b), ts_flat.astype(np.float32),
                            csr["kmap"], csr["cnt"], csr["offs"], csr["nbs"],
                            csr["coord"], csr["lig"], 8).reshape(-1).astype(np.int8)
                except Exception:
                    Lg_all = None

            if Lg_all is None:
                if srch is not None:
                    _, Lg_all = srch.search(uf, np.ascontiguousarray(x8b),
                                            np.ascontiguousarray(w8b),
                                            ts_flat.astype(np.float32))
                else:
                    Lg_all = np.zeros(Qall, dtype=np.int8)
                    for i in range(Qall):
                        _, Lg_all[i] = find_best_neighbour(
                            tab, int(uf[i]), gvals, x8b[i], w8b[i],
                            float(ts_flat[i]), ftype)
            Lcand = Lg_all.reshape(G, NIS, BLK).astype(np.uint8)
            # 打分：优先 numba（无中间大数组）
            _sq = None
            try:
                import ga_numba_kernels as _NKS
                if _NKS.HAS_NUMBA:
                    _sq = _NKS.iq2_score(Lcand, wv, xv, BLK)
            except Exception:
                _sq = None

            if _sq is not None:
                sqx, sq2 = _sq
            else:
                q = (2.0 * Lcand.astype(np.float32) + np.float32(1.0))
                sqx = np.sum(wv[:, None, :] * xv[:, None, :] * q, axis=2, dtype=np.float32)
                sq2 = np.sum(wv[:, None, :] * q * q, axis=2, dtype=np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                score = np.where(sq2 > 0,
                                 (sqx * sqx) / np.where(sq2 > 0, sq2, np.float32(1.0)),
                                 np.float32(-1.0))
            jbest = np.argmax(score, axis=1)
            ar = np.arange(G)
            ok = score[ar, jbest] > 0
            scale_best = np.where(valid, safe_mx / np.float32(2 * kMaxQ - 1),
                                  np.float32(0.0)).astype(np.float32)
            Lbest = np.zeros((G, BLK), dtype=np.uint8)
            if np.any(ok):
                sc = (sqx[ar, jbest] / np.where(sq2[ar, jbest] > 0, sq2[ar, jbest],
                                                np.float32(1.0))).astype(np.float32)
                scale_best = np.where(ok, sc, scale_best).astype(np.float32)
                Lbest = np.where(ok[:, None], Lcand[ar, jbest], Lbest).astype(np.uint8)

    # 最终 scale 重算
    pos = (scale_best > 0) & valid
    id2 = (np.float32(1.0) / np.where(pos, scale_best, np.float32(1.0))).astype(np.float32)
    l0 = nearest_int(np.float32(0.5) * (id2[:, None] * xv - np.float32(1.0)))
    l0 = np.clip(l0, 0, kMaxQ - 1).astype(np.int32)
    uu = np.zeros((G, n_grp), dtype=np.int32)
    for k in range(n_grp):
        for i in range(8):
            uu[:, k] |= (l0[:, 8 * k + i] << (2 * i))
    x8f = np.ascontiguousarray(xv.reshape(G, n_grp, 8).reshape(G * n_grp, 8))
    w8f = np.ascontiguousarray(waux.reshape(G, n_grp, 8).reshape(G * n_grp, 8))
    scf = np.repeat(scale_best, n_grp).astype(np.float32)
    _s2 = _get_srch()
    if _s2 is not None:
        _, Lg2 = _s2.search(uu.reshape(G * n_grp), x8f, w8f, scf)
    else:
        Lg2 = np.zeros(G * n_grp, dtype=np.int8)
        for i in range(G * n_grp):
            _, Lg2[i] = find_best_neighbour(
                tab, int(uu.reshape(-1)[i]), gvals, x8f[i], w8f[i],
                float(scf[i]), ftype)
    Lf = Lg2.reshape(G, BLK).astype(np.uint8)
    Lbest = np.where(pos[:, None], Lf, Lbest).astype(np.uint8)

    q = (2.0 * Lbest.astype(np.float32) + np.float32(1.0))
    sqx = np.sum(wv * xv * q, axis=1, dtype=np.float32)
    sq2 = np.sum(wv * q * q, axis=1, dtype=np.float32)
    scale_best = np.where(pos & (sq2 > 0),
                          (sqx / np.where(sq2 > 0, sq2, np.float32(1.0))).astype(np.float32),
                          scale_best).astype(np.float32)
    scale_best = np.where(valid, scale_best, np.float32(0.0)).astype(np.float32)

    negs = scale_best < 0
    if np.any(negs):
        scale_best = np.abs(scale_best)
        # signs 形状是 (M, n_ib, 4)，negs 是 (G,) = (M*n_ib,)
        # 要把 negs 按 (M, n_ib) 展开到每个 8 元组
        negs2 = negs.reshape(M, n_ib)
        signs = np.where(negs2[..., None],
                         (~(signs.astype(np.uint8))) & np.uint8(127),
                         signs).astype(np.uint8)

    # ---- 组装 ----
    Lg3 = Lbest.reshape(M, n_ib, BLK)
    sg3 = signs.reshape(M, n_ib, n_grp)
    L4 = Lg3.reshape(M, n_ib, n_grp, 8).astype(np.int32)
    uu_all = np.zeros((M, n_ib, n_grp), dtype=np.int32)
    for i in range(8):
        uu_all |= (L4[..., i] << (2 * i))
    gi_all = tab["map"][uu_all.reshape(-1)].reshape(M, n_ib, n_grp).astype(np.int64)
    if np.any(gi_all < 0):
        raise RuntimeError(f"{ftype}: 存在不在格点里的索引")

    scb = scale_best.reshape(M, n_ib)
    max_scale = scb.max(axis=1).astype(np.float32)
    d = (max_scale / np.float32(31.0)).astype(np.float32)
    idv = (np.float32(1.0) / np.where(d > 0, d, np.float32(1.0))).astype(np.float32)
    dh = d.astype(np.float16).view(np.uint8).reshape(M, 2)

    if ftype == "IQ2_XXS":
        if gi_all.max() > 255:
            raise RuntimeError("IQ2_XXS 格点索引超出 8 位")
        qs = np.zeros((M, 64), dtype=np.uint8)
        for ib in range(n_ib):
            qs[:, 8 * ib:8 * ib + 4] = (gi_all[:, ib, :] & 0xFF).astype(np.uint8)
            word = np.zeros(M, dtype=np.uint32)
            for k in range(n_grp):
                word |= (sg3[:, ib, k].astype(np.uint32) << np.uint32(7 * k))
            l = np.clip(nearest_int(np.float32(0.5) * (idv * scb[:, ib] - np.float32(1.0))),
                        0, 15).astype(np.uint32)
            word |= (l << np.uint32(28))
            qs[:, 8 * ib + 4:8 * ib + 8] = word.view(np.uint8).reshape(M, n_grp)
        out = np.concatenate([dh, qs], axis=1).astype(np.uint8)
    elif ftype == "IQ2_XS":
        if gi_all.max() > 511:
            raise RuntimeError("IQ2_XS 格点索引超出 9 位")
        qs16 = np.zeros((M, 32), dtype=np.uint16)
        for ib in range(n_ib):
            for l in range(n_grp):
                v = (gi_all[:, ib, l] & 0x1FF).astype(np.uint16)
                v |= (sg3[:, ib, l].astype(np.uint16) << np.uint16(9))
                qs16[:, n_grp * ib + l] = v
        # C: scales[QK_K/32] = 8 字节，每字节低 4 位=块 2j，高 4 位=块 2j+1
        nsc = n_ib // 2
        sc8 = np.zeros((M, nsc), dtype=np.uint8)
        for ib in range(n_ib):
            l4 = np.clip(nearest_int(np.float32(0.5) * (idv * scb[:, ib] - np.float32(1.0))),
                         0, 15).astype(np.uint8)
            if ib % 2 == 0:
                sc8[:, ib // 2] = l4
            else:
                sc8[:, ib // 2] |= (l4 << 4)
        out = np.concatenate([dh, qs16.view(np.uint8).reshape(M, 64), sc8],
                             axis=1).astype(np.uint8)
    else:   # IQ2_S
        if gi_all.max() > 1023:
            raise RuntimeError("IQ2_S 格点索引超出 10 位")
        qs = np.zeros((M, 64), dtype=np.uint8)
        qh = np.zeros((M, 8), dtype=np.uint8)
        for ib in range(n_ib):
            qs[:, 4 * ib:4 * ib + 4] = (gi_all[:, ib, :] & 0xFF).astype(np.uint8)
            for l in range(4):
                hi = ((gi_all[:, ib, l] >> 8) & 0x3).astype(np.uint8)
                qh[:, ib] |= (hi << np.uint8(2 * l))
        qs[:, 32:64] = sg3.astype(np.uint8).reshape(M, 32)
        sc8 = np.zeros((M, n_ib), dtype=np.uint8)
        for ib in range(n_ib):
            l4 = np.clip(nearest_int(np.float32(0.5) * (idv * scb[:, ib] - np.float32(1.0))),
                         0, 15).astype(np.uint8)
            sc8[:, ib] = l4 | (l4 << 4)
        out = np.concatenate([dh, qs, qh, sc8], axis=1).astype(np.uint8)

    z = max_scale == 0
    if np.any(z):
        out[z] = 0
    return out
