"""ga_iq_tables.py -- 运行时生成 IQ1/IQ2/IQ3 系列需要的 map / neighbours 表。

为什么不能用常量头文件
----------------------
IQ 系列的量化算法需要一张「2-bit/3-bit 索引 -> 最近的合法格点及其邻居」查找表。
ggml 在 iq2xs_init_impl() / iq3xs_init_impl() 里用格点距离**运行时计算**。

两种结构
--------
IQ2 系列（iq2xs_init_impl）：
    每个 uint16 编码 8 个 2-bit 索引，坐标 = 2l+1 ∈ {1,3,5,7}
    kmap_size = 4^8 = 65536
IQ3 系列（iq3xs_init_impl）：
    每个 uint16 编码 4 个 3-bit 索引，坐标 = 2l+1 ∈ {1,3,...,15}
    kmap_size = 8^4 = 4096

两者算法完全相同，只是维度/位数/nwant 不同。

生成结果缓存成 .npz，之后直接读。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ggml_qgrids as QG      # IQ2 系列 kgrid
import ggml_q3grids as Q3G    # IQ3 系列 kgrid

QK_K = 256


class GridSpec:
    """描述一种 IQ 类型使用的格点表结构。"""

    def __init__(self, name, kgrid, n_dims, bits, nwant):
        self.name = name
        self.kgrid = kgrid
        self.n_dims = n_dims      # 每组元素数（2-bit:8, 3-bit:4）
        self.bits = bits          # 每元素位数（2 或 3）
        self.nwant = nwant        # 取几个距离档
        self.levels = 1 << bits   # 每元素可能值数（4 或 8）
        self.kmap_size = self.levels ** n_dims


# IQ2 系列：8 维 2-bit，kmap 65536
# IQ3 系列：4 维 3-bit，kmap 4096
# nwant 规则来自 ggml 源码：
#   iq2xs_init_impl: IQ1_S/IQ1_M=3, IQ2_S=1, 其他(IQ2_XXS/IQ2_XS)=2
#   iq3xs_init_impl: grid_size==256 ? 2 : 3
SPECS = {
    "IQ2_XXS": GridSpec("IQ2_XXS", QG.kgrid_2bit_256, 8, 2, 2),
    "IQ2_XS": GridSpec("IQ2_XS", QG.kgrid_2bit_512, 8, 2, 3),
    "IQ2_S": GridSpec("IQ2_S", QG.kgrid_2bit_1024, 8, 2, 1),
    "IQ1_S": GridSpec("IQ1_S", QG.kgrid_1bit_2048, 8, 2, 3),
    "IQ1_M": GridSpec("IQ1_M", QG.kgrid_1bit_2048, 8, 2, 3),
    "IQ3_XXS": GridSpec("IQ3_XXS", Q3G.kgrid_256, 4, 3, 2),
    "IQ3_S": GridSpec("IQ3_S", Q3G.kgrid_512, 4, 3, 3),
    "IQ3_M": GridSpec("IQ3_M", Q3G.kgrid_512, 4, 3, 3),
}


def grid_points(name: str) -> np.ndarray:
    """解码 kgrid 成坐标，值 ∈ {1,3,5,...}。

    对应 C：
      IQ2: l = (kgrid[k] >> 2*i) & 0x3;  pos[i] = 2*l + 1
      IQ3: l = (kgrid[k] >> 3*i) & 0x7;  pos[i] = 2*l + 1
    """
    sp = SPECS[name]
    kg = sp.kgrid.astype(np.int32)
    pos = np.empty((kg.size, sp.n_dims), dtype=np.int16)
    mask = sp.levels - 1
    for i in range(sp.n_dims):
        l = (kg >> (sp.bits * i)) & mask
        pos[:, i] = (2 * l + 1).astype(np.int16)
    return pos


def build_tables(name: str, log=None) -> dict:
    """为某类型生成 map 和 neighbours。"""
    log = log or (lambda *a: None)
    sp = SPECS[name]
    kg = sp.kgrid.astype(np.int32)
    # 格点坐标
    pts = grid_points(name)
    gsize = pts.shape[0]
    KMAP = sp.kmap_size
    log(f"  生成 {name}: 格点 {gsize}, {sp.n_dims}维{sp.bits}bit, "
        f"kmap={KMAP}, nwant={sp.nwant}")

    t0 = time.time()

    # 1) map：格点自身的索引 + 反查
    q = (pts.astype(np.int32) - 1) // 2          # C: (aux8[k]-1)/2
    kmaptbl = np.full(KMAP, -1, dtype=np.int32)
    for j in range(gsize):
        idx = 0
        ok = True
        for k in range(sp.n_dims):
            l = int(q[j, k])
            if l < 0 or l >= sp.levels:
                ok = False
                break
            idx |= l << (sp.bits * k)
        if ok:
            kmaptbl[idx] = j

    # 2) 所有 KMAP 个索引的坐标
    allidx = np.arange(KMAP, dtype=np.int32)
    pos = np.empty((KMAP, sp.n_dims), dtype=np.int16)
    mask = sp.levels - 1
    for k in range(sp.n_dims):
        l = (allidx >> (sp.bits * k)) & mask
        pos[:, k] = (2 * l + 1).astype(np.int16)

    need = np.nonzero(kmaptbl < 0)[0]
    log(f"  需算邻居的索引 {need.size} 个…")

    CH = 8192
    offsets = np.full(KMAP, -1, dtype=np.int32)
    lists = []
    cnts = []
    G = pts.astype(np.float32)
    G2 = (G * G).sum(1)[None, :]

    for s in range(0, need.size, CH):
        chunk = need[s:s + CH]
        P = pos[chunk].astype(np.float32)
        d2 = (P * P).sum(1)[:, None] + G2 - 2.0 * (P @ G.T)
        d2 = np.maximum(d2, 0).astype(np.int32)

        order = np.argsort(d2, axis=1, kind="stable")
        sd = np.take_along_axis(d2, order, axis=1)

        newgrp = np.empty_like(sd, dtype=bool)
        newgrp[:, 0] = True
        newgrp[:, 1:] = sd[:, 1:] != sd[:, :-1]
        grp_id = np.cumsum(newgrp, axis=1) - 1
        cnt = np.sum(grp_id < sp.nwant, axis=1).astype(np.int32)
        cnts.append(cnt)

        m = np.arange(sd.shape[1])[None, :] < cnt[:, None]
        lists.append(order[m].astype(np.uint16))

        if (s // CH) % 8 == 0:
            log(f"    {s + chunk.size}/{need.size}  {time.time()-t0:.1f}s")

    cnt_all = np.concatenate(cnts) if cnts else np.zeros(0, np.int32)
    starts = np.concatenate([[0], np.cumsum(cnt_all)[:-1]]).astype(np.int32)
    offsets[need] = starts
    neighbours = (np.concatenate(lists) if lists
                  else np.zeros(0, np.uint16))
    cmap = kmaptbl.copy()
    cmap[need] = -(offsets[need] + 1)

    log(f"  完成：{need.size} 个索引，邻居 {neighbours.size}，"
        f"{time.time()-t0:.1f}s")
    return {"map": cmap, "offsets": offsets, "neighbours": neighbours,
            "nwant": sp.nwant, "gsize": gsize}


def load_or_build(name: str, cache_dir, log=None) -> dict:
    log = log or (lambda *a: None)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / f"iqtable_{name}.npz"
    if p.exists():
        log(f"  复用已缓存的 {name} 表")
        z = np.load(p)
        return {k: z[k] for k in z.files}
    d = build_tables(name, log=log)
    np.savez_compressed(p, **d)
    log(f"  已缓存 {p.name} ({p.stat().st_size/1048576:.1f} MiB)")
    return d


if __name__ == "__main__":
    names = sys.argv[1:] or list(SPECS)
    for nm in names:
        d = load_or_build(nm, r"I:\ga_iq_tables",
                          log=lambda m: print(m, flush=True))
        print(f"{nm}: map={d['map'].shape} nbs={d['neighbours'].shape}\n")
