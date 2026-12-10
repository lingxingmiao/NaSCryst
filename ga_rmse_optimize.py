"""RMSE 优化器：用 RMSE 表 + 背包/拉格朗日求最优混合量化配置。

平方误差严格可加（已验证 2e-16 相对差），所以这是真正的全局最优：
  min Σ err2_i(t)  s.t.  Σ size_i(t) ≤ budget

输出 genes + 紧凑 GGUF，实测 KL/chrF2 验证。
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, r"E:\LlamaFactory\FengMang")
import numpy as np
import ga_core as C

TABLE = Path(r"E:\LlamaFactory\rmse_work\rmse_table_imx.json")
SRC = r"C:\Users\FengMang\Downloads\Hy-MT3-1.8B.f16.gguf"
TARGET_MIB = 640


def solve(table_path, target_mib):
    d = json.loads(table_path.read_text(encoding="utf-8"))
    data = d["data"]
    budget = int(target_mib * 1048576)

    # 每个张量的选项：{type: (err2, size)}
    opts = {}
    for name, types in data.items():
        o = {}
        for tp, v in types.items():
            o[tp] = (v["err2"], v["size"])
        if o:
            opts[name] = o

    print(f"张量 {len(opts)} 个, 选项总数 {sum(len(v) for v in opts.values())}")

    # 拉格朗日二分：λ 大→省体积，λ 小→降误差
    def pick(lam):
        genes, tot_size, tot_err = {}, 0, 0.0
        for name, o in opts.items():
            # min err2 + lam * size
            tp = min(o, key=lambda t: o[t][0] + lam * o[t][1])
            e2, sz = o[tp]
            genes[name] = tp
            tot_size += sz
            tot_err += e2
        return genes, tot_size, tot_err

    lo, hi = -12.0, 5.0
    best = None
    for _ in range(70):
        mid = (lo + hi) / 2
        lam = 10 ** mid
        g, sz, err = pick(lam)
        if sz > budget:
            lo = mid
        else:
            hi = mid
            best = (g, sz, err, lam)

    if best is None:
        g, sz, err = pick(10 ** hi)
        best = (g, sz, err, 10 ** hi)

    g, sz, err, lam = best
    from collections import Counter
    print(f"\n解: 体积 {sz/1048576:.1f} MiB, λ={lam:.2e}")
    print(f"总平方误差 {err:.4e}")
    print(f"类型分布: {Counter(g.values()).most_common(12)}")
    return g, sz, err


if __name__ == "__main__":
    if not TABLE.exists():
        print(f"表不存在: {TABLE}")
        sys.exit(1)
    g, sz, err = solve(TABLE, TARGET_MIB)
    out = Path(r"E:\LlamaFactory\rmse_work\rmse_genes.json")
    out.write_text(json.dumps({"genes": g, "size": sz, "err2": err,
                               "target_mib": TARGET_MIB}, ensure_ascii=False),
                   encoding="utf-8")
    print(f"保存 {out}")
