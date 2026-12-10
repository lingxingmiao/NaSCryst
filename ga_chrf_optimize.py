"""ga_chrf_optimize.py -- chrF2 直接优化型 GGUF 混合量化优化器（NaSCryst）

与 ga_optimize.py 的根本区别：
    适应度不再是校准集 KL，而是 WMT26 eng→zho 的 sacrebleu chrF2。

方法：
    1. 起点 = 官方 IQ3_XXS 配置（chrF2=16.05 基线），或已有基因配置
    2. 候选 = 逐张量 ±1 邻域类型改动（ga_core.neighboring_types）
    3. 用 ga_core 的 encode_quant / SparseAssembler 快速组装候选 GGUF
    4. 按批次预注册候选到 llama-server 路由表（--models-preset），
       热加载 + HTTP API 翻译固定子集，算 chrF2
    5. 贪心：只接受 chrF2 提升且体积合规的改动
    6. 可选两阶段体积收尾；最终用紧凑 Assembler 导出，200 条验证

关键约束（已实测，见 E:\\LlamaFactory\\chrf_optimizer_design.md）：
    * llama-server build 10427 路由表在启动时固化，运行中不能新增模型；
      必须「生成整批候选 -> 写 INI -> 启 server -> 评估 -> 停 server」。
    * /v1/chat/completions 必须带 "model": <id> 字段。
    * 只用 CUDA0（V100 16GB）；不终止任何非本程序启动的进程。

用法示例（mini 实验）：
    python ga_chrf_optimize.py \
        --src "C:\\Users\\FengMang\\Downloads\\Hy-MT3-1.8B.f16.gguf" \
        --imatrix "Z:\\sens\\imatrix.gguf" \
        --target-mib 640 --limit 20 --subset 50 \
        --workdir "E:\\LlamaFactory\\chrf_work" \
        --out "E:\\LlamaFactory\\wmt_eval\\chrf_opt_mini.gguf"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sacrebleu

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gguf_lite
import ga_core as C
import ga_sparse as SP
from ga_sensitivity_fast import FastSensitivity
from wmt_chrf_eval_lib import clean_completion, load_samples
from wmt_chrf_run import SYSTEM


# ============================================================ 常量

LOG = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

BIN = Path(r"E:\LlamaFactory\llama.cpp\build-v100\bin")
LLAMA_SERVER = BIN / "llama-server.exe"
SRC_REF = Path(r"E:\LlamaFactory\wmt_eval\src_ref_200.jsonl")
IQ3_BASELINE_CHRF2 = 16.05   # 官方 IQ3_XXS，733 MiB，200 条
MIB = 1048576


def log(m):
    LOG(m)


# ============================================================ HTTP 小工具

def http_json(port: int, path: str, payload=None, timeout=300, method=None):
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, (json.loads(raw) if raw.strip().startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


# ============================================================ 路由式 llama-server

class RouterServer:
    """按批次管理一个常驻 llama-server（--models-preset 注册候选）。

    用法：
        with RouterServer(batch_paths, port, log) as srv:
            for mid in srv.model_ids:
                srv.load(mid)
                chrf2 = ... translate with model=mid ...
                srv.unload(mid)
    """

    def __init__(self, model_paths: dict[str, Path], port: int,
                 preset_path: Path, n_ctx=2048, timeout_start=300, log=log):
        self.model_paths = dict(model_paths)
        self.port = int(port)
        self.preset_path = Path(preset_path)
        self.n_ctx = n_ctx
        self.timeout_start = timeout_start
        self.log = log
        self.proc = None
        self._log_fh = None
        self.model_ids = list(model_paths.keys())

    def _write_preset(self):
        lines = []
        for mid, p in self.model_paths.items():
            # INI 段名只允许安全字符
            lines.append(f"[{mid}]\nmodel = {p}\nctx-size = {self.n_ctx}\n"
                         f"n-gpu-layers = 99\n\n")
        self.preset_path.parent.mkdir(parents=True, exist_ok=True)
        self.preset_path.write_text("".join(lines), encoding="utf-8")

    def start(self):
        self._write_preset()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        cmd = [str(LLAMA_SERVER),
               "--models-preset", str(self.preset_path),
               "--host", "127.0.0.1", "--port", str(self.port),
               "--models-max", "1", "-ngl", "99", "-c", str(self.n_ctx),
               "--no-webui", "--device", "CUDA0", "--parallel", "1",
               "--temp", "0"]
        self._log_fh = self.preset_path.with_suffix(".server.log").open("wb")
        self.log(f"启动 server（注册 {len(self.model_ids)} 个候选）port={self.port}")
        self.proc = subprocess.Popen(
            cmd, stdout=self._log_fh, stderr=subprocess.STDOUT,
            cwd=str(BIN), env=env)
        deadline = time.time() + self.timeout_start
        last = ""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server 提前退出 rc={self.proc.returncode}")
            try:
                st, body = http_json(self.port, "/health", timeout=5)
                if st == 200 and str(body.get("status", "")).lower() == "ok":
                    self.log(f"server healthy（{(self.timeout_start - (deadline-time.time())):.1f}s）")
                    return self
            except Exception as e:
                last = str(e)[:120]
            time.sleep(1)
        raise RuntimeError(f"server 启动超时: {last}")

    def load(self, mid: str):
        st, body = http_json(self.port, "/models/load", {"model": mid}, timeout=300)
        if st != 200:
            raise RuntimeError(f"load {mid} 失败: {st} {body}")

    def unload(self, mid: str):
        try:
            http_json(self.port, "/models/unload", {"model": mid}, timeout=60)
        except Exception:
            pass

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self._log_fh is not None:
            self._log_fh.close()
        self.proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    def chat(self, mid: str, messages: list, max_tokens=256):
        payload = {
            "model": mid,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            "cache_prompt": False,
        }
        st, body = http_json(self.port, "/v1/chat/completions", payload, timeout=180)
        if st != 200:
            raise RuntimeError(f"chat {mid} 失败: {st} {str(body)[:200]}")
        return body["choices"][0]["message"]["content"]


# ============================================================ chrF2 评估器

class ChrF2Evaluator:
    """固定子集上的 chrF2 评估 + hypothesis/score 缓存。"""

    def __init__(self, samples: list, cache_path: Path | None = None, log=log):
        self.samples = samples
        self.refs_all = [s["ref"] for s in samples]
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        self.log = log
        self.metric = sacrebleu.metrics.CHRF()
        if self.cache_path and self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
                self.log(f"载入 chrF2 缓存 {len(self.cache)} 条")
            except Exception:
                pass

    def key(self, model_hash: str, n_subset: int):
        return f"{model_hash}|{n_subset}"

    def score_hyps(self, hyps: list, n_subset: int) -> float:
        return self.metric.corpus_score(hyps, [self.refs_all[:n_subset]]).score

    def get_cached(self, key: str):
        return self.cache.get(key)

    def put_cached(self, key: str, chrf2: float, hyps: list | None = None):
        self.cache[key] = {"chrf2": chrf2}
        if hyps is not None:
            self.cache[key]["hyps"] = hyps
        self._save()

    def _save(self):
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def translate(self, srv: RouterServer, mid: str, n_subset: int,
                  progress_every=20):
        """翻译固定前 n_subset 条，返回 (hyps, chrF2)。"""
        hyps = []
        t0 = time.time()
        for i, s in enumerate(self.samples[:n_subset], 1):
            last_err = None
            text = ""
            for attempt in range(3):
                try:
                    text = srv.chat(mid, [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": s["src"]},
                    ])
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    time.sleep(1)
            if last_err is not None:
                self.log(f"  [{mid}] item {i} 翻译失败，空译文: {str(last_err)[:120]}")
            hyps.append(clean_completion(text, ""))
            if progress_every and (i % progress_every == 0 or i == n_subset):
                el = time.time() - t0
                self.log(f"  [{mid}] {i}/{n_subset} ({el:.1f}s, {i/max(el,1e-6):.2f} 条/s)")
        score = self.score_hyps(hyps, n_subset)
        return hyps, score


# ============================================================ 主优化器

@dataclass
class Candidate:
    name: str                 # tensor name
    tp: str                   # target type
    size_bytes: int
    path: Path
    genes: dict = field(default_factory=dict)
    mid: str = ""             # router model id
    chrf2: float | None = None


def genes_hash(genes: dict) -> str:
    """用量化配置本身（而非稀疏文件字节）做缓存键。

    稀疏候选文件的逻辑大小恒为 3.34 GiB，且改动可能落在文件中部，
    仅 hash 首尾 1 MiB 会碰撞。基因配置才是唯一标识。
    """
    canon = json.dumps(genes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def file_hash(path: Path, limit_mib=8) -> str:
    """保留旧接口；对完整 GGUF 做流式中部采样 hash（不依赖基因）。"""
    h = hashlib.sha256()
    size = path.stat().st_size
    chunk = 1 << 20
    with open(path, "rb") as f:
        n = 0
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            n += 1
            if n % 64 == 0:   # 每 64 MiB 采 1 MiB
                f.seek(chunk, 1)
    h.update(str(size).encode())
    return h.hexdigest()[:16]


def compact_size_of(asm, genes) -> int:
    """不落盘计算紧凑布局真实大小。"""
    _, wsz = asm.compute_layout(genes)
    return asm._head_size(genes) + wsz


class ChrF2Optimizer:
    def __init__(self, args):
        self.a = args
        self.log = log
        self.wd = Path(args.workdir)
        self.wd.mkdir(parents=True, exist_ok=True)
        self.cand_dir = self.wd / "cand"
        self.cand_dir.mkdir(parents=True, exist_ok=True)

        # 数据准备（复用 FastSensitivity：slots / f32 / imatrix / 编码缓存）
        self.R = FastSensitivity(
            args.src, args.imatrix, str(SRC_REF), self.wd,
            base_type=args.base_type or ("Q2_K" if args.no_iq else "IQ3_XXS"), chunks=4,
            devices=(0,), workers=1, log=log)
        self.lr = self.R.lr
        self.slots = self.R.slots
        self.by_name = {s.name: s for s in self.slots}

        # 稀疏组装器（造候选）+ 紧凑组装器（算体积 / 导出）
        self.asm_sparse = C.SparseAssembler(self.lr, self.slots, None, log=log)
        self.asm_compact = C.Assembler(self.lr, self.slots, None, log=log)

        self.subset = args.subset
        self.samples = load_samples()
        assert len(self.samples) >= args.final_subset, "测试集不足"
        self.eval = ChrF2Evaluator(
            self.samples[:args.final_subset],
            cache_path=self.wd / "chrf2_cache.json", log=log)

        # 体积容差（与 ga_optimize 自适应逻辑一致）
        nonvocab = [s for s in self.slots
                    if not any(k in s.name.lower()
                               for k in ("token_embd", "lm_head", "output.weight"))]
        max_layer = max(nonvocab, key=lambda s: s.nrows * s.n_per_row)
        window_mib = max_layer.nrows * max_layer.n_per_row * 2 / MIB
        auto_tol = window_mib / args.target_mib
        self.over_tol = args.over_tol if args.over_tol is not None else auto_tol
        self.under_tol = args.under_tol if args.under_tol is not None else auto_tol
        self.lo = args.target_mib * (1 - self.under_tol)
        self.hi = args.target_mib * (1 + self.over_tol)
        log(f"目标 {args.target_mib:.0f} MiB，范围 {self.lo:.1f}~{self.hi:.1f} MiB "
            f"(±{auto_tol*100:.2f}%)")

        # 起点基因
        if args.init_genes and Path(args.init_genes).exists():
            g = json.loads(Path(args.init_genes).read_text(encoding="utf-8"))
            self.genes = dict(g.get("genes", g))
            log(f"从 {args.init_genes} 载入起点基因")
        else:
            self.genes = dict(self.R.base_genes)
            log(f"起点：全模型 {args.base_type or ('Q2_K' if args.no_iq else 'IQ3_XXS')} 配置")

        # 统计
        self.n_eval = 0
        self.history = []
        self.best_chrf2 = None
        self.baseline_chrf2 = None
        self.best_genes = dict(self.genes)

    # -------------------------------------------------- 候选组装

    def assemble_candidate(self, genes: dict, out_path: Path) -> int:
        """稀疏组装一个候选 GGUF（复用 ga_optimize.assemble_config 的逻辑）。"""
        if out_path.exists():
            try:
                out_path.unlink()
            except PermissionError:
                time.sleep(1)
                out_path.unlink()
        self.asm_sparse.prepare(genes, out_path)
        st = self.asm_sparse._state[str(out_path)]
        mm = np.memmap(self.a.src, dtype=np.uint8, mode="r")
        for s in self.slots:
            tn = genes.get(s.name, s.src_type.name)
            if not s.quantizable:
                data = bytes(mm[s.src_off:s.src_off + s.src_nbytes])
            else:
                data = self.R._encode(s.name, tn)
            if data is None:
                continue
            SP.write_at(out_path,
                        st["head_len"] + st["data_off"][s.name], data)
            try:
                actual = C.actual_type_for(s, tn)
                if not isinstance(actual, str):
                    actual = getattr(actual, "name", str(actual))
            except Exception:
                actual = tn
            SP.write_at(out_path, st["ti_pos"][s.name],
                        struct.pack("<I", int(C.type_of(actual))))
        return compact_size_of(self.asm_compact, genes)

    # -------------------------------------------------- 候选生成

    def generate_candidates(self, round_idx: int) -> list[Candidate]:
        """生成候选改动列表（单张量换类型），按体积约束过滤并排序。"""
        cur_size = compact_size_of(self.asm_compact, self.genes)
        cands = []
        for s in self.slots:
            if not s.quantizable:
                continue
            cur = self.genes.get(s.name, s.src_type.name)
            allowed = s.allowed_types()
            neighbors = C.neighboring_types(cur, allowed, hops=self.a.hops)
            for tp in neighbors:
                if tp == cur:
                    continue
                if not self.a.with_kquant and tp in C.KQUANT_TYPES:
                    continue
                if self.a.no_iq and tp in C.IQ_TYPES:
                    continue
                if tp in ("Q2_0", "NVFP4"):
                    continue
                try:
                    nb = s.nbytes_for(C.type_of(tp))
                except Exception:
                    continue
                if nb <= 0:
                    continue
                cb = s.nbytes_for(C.type_of(cur))
                delta = nb - cb
                new_size = cur_size + delta
                if new_size > self.hi * MIB:
                    continue
                if delta > 0 and new_size > self.hi * MIB:
                    continue
                cands.append((s.name, tp, new_size, delta))
        # 排序：优先「gentle」改动（bpw 接近当前），因为 chrF2 优化不追求激进缩体积；
        # 同档内按体积变化排序（省体积优先）。这样 mini 实验先试同档/微降档。
        def sort_key(x):
            name, tp, sz, delta = x
            cur = self.genes.get(name, "F16")
            d_bpw = abs(C.BPW_VALUE.get(tp, 4) - C.BPW_VALUE.get(cur, 4))
            return (round(d_bpw, 3), delta, name, tp)
        cands.sort(key=sort_key)
        # 去重（同名同类型）
        seen = set()
        out = []
        for name, tp, sz, delta in cands:
            if (name, tp) in seen:
                continue
            seen.add((name, tp))
            out.append(Candidate(name=name, tp=tp, size_bytes=sz,
                                 path=self.cand_dir / f"r{round_idx}_{len(out):03d}_{name.replace('/', '_')}_{tp}.gguf"))
        return out

    # -------------------------------------------------- 批次评估

    def evaluate_batch(self, cands: list[Candidate]):
        """把整批候选注册到 router server，逐个热加载评估。"""
        if not cands:
            return
        model_paths = {}
        for i, c in enumerate(cands):
            c.mid = f"c_{i:03d}"
            model_paths[c.mid] = c.path
        with RouterServer(model_paths, self.a.port,
                          self.wd / "chrf_candidates.ini", log=log) as srv:
            for c in cands:
                key = self.eval.key(genes_hash(c.genes), self.subset)
                cached = self.eval.get_cached(key)
                if cached and cached.get("chrf2") is not None:
                    c.chrf2 = cached["chrf2"]
                    self.log(f"  [{c.mid}] {c.name}|{c.tp} 缓存命中 chrF2={c.chrf2:.4f}")
                    continue
                try:
                    self.log(f"  [{c.mid}] load {c.name}|{c.tp} "
                             f"({c.size_bytes/MIB:.1f} MiB)")
                    srv.load(c.mid)
                    hyps, score = self.eval.translate(srv, c.mid, self.subset,
                                                      progress_every=self.a.progress_every)
                    c.chrf2 = score
                    self.n_eval += 1
                    self.eval.put_cached(key, score, hyps=None)
                    self.log(f"  [{c.mid}] chrF2={score:.4f}")
                except Exception as e:
                    self.log(f"  [{c.mid}] 评估失败: {type(e).__name__}: {str(e)[:200]}")
                    c.chrf2 = None
                finally:
                    try:
                        srv.unload(c.mid)
                    except Exception:
                        pass
        # 清理解释：候选路径保留到整轮完成，避免 Windows mmap 占用

    # -------------------------------------------------- 主循环

    def run(self):
        t_start = time.time()
        # 基线 chrF2（子集）
        base_path = self.wd / "baseline.gguf"
        log("组装基线 GGUF …")
        base_size = self.assemble_candidate(self.genes, base_path)
        log(f"基线体积 {base_size/MIB:.1f} MiB（{self.genes and len(self.genes)} 张量）")

        bkey = self.eval.key(genes_hash(self.genes), self.subset)
        cached = self.eval.get_cached(bkey)
        if cached and cached.get("chrf2") is not None:
            self.best_chrf2 = cached["chrf2"]
            self.baseline_chrf2 = cached["chrf2"]
            log(f"基线 chrF2（缓存）={self.best_chrf2:.4f}")
        else:
            with RouterServer({"base": base_path}, self.a.port,
                              self.wd / "baseline.ini", log=log) as srv:
                srv.load("base")
                hyps, score = self.eval.translate(srv, "base", self.subset,
                                                  progress_every=self.a.progress_every)
                self.best_chrf2 = score
                self.baseline_chrf2 = score
                self.eval.put_cached(bkey, score)
                log(f"基线 chrF2={score:.4f}（前 {self.subset} 条）")

        if base_size < self.lo * MIB or base_size > self.hi * MIB:
            log(f"[警告] 基线体积 {base_size/MIB:.1f} 不在目标区间 "
                f"{self.lo:.1f}~{self.hi:.1f} MiB，优化将在约束内尽量改善")

        # 贪心轮次
        for rnd in range(1, self.a.rounds + 1):
            log(f"=== 第 {rnd}/{self.a.rounds} 轮 ===")
            cands = self.generate_candidates(rnd)
            if self.a.diverse:
                # 每种 (张量族, 目标类型) 只保留一个候选，便于小样本覆盖多样性
                def family(name):
                    n = name.lower()
                    if "attn_q" in n: return "attn_q"
                    if "attn_k" in n: return "attn_k"
                    if "attn_v" in n: return "attn_v"
                    if "attn_output" in n: return "attn_o"
                    if "ffn_gate" in n: return "ffn_gate"
                    if "ffn_up" in n: return "ffn_up"
                    if "ffn_down" in n: return "ffn_down"
                    if "embd" in n or "token" in n: return "embd"
                    return "other"
                seen = set()
                div = []
                for c in cands:
                    k = (family(c.name), c.tp)
                    if k in seen:
                        continue
                    seen.add(k)
                    div.append(c)
                cands = div
            limit = self.a.limit if self.a.limit > 0 else len(cands)
            cands = cands[:limit]
            log(f"本轮候选 {len(cands)} 个（limit={limit}）")

            # 组装本批候选
            t_build = time.time()
            built = []
            for c in cands:
                g2 = dict(self.genes)
                g2[c.name] = c.tp
                c.genes = g2
                try:
                    c.size_bytes = self.assemble_candidate(g2, c.path)
                    built.append(c)
                except Exception as e:
                    log(f"  组装失败 {c.name}|{c.tp}: {type(e).__name__}: {str(e)[:120]}")
            log(f"组装 {len(built)} 个候选耗时 {time.time()-t_build:.1f}s")

            self.evaluate_batch(built)

            # 贪心接受：按 chrF2 降序尝试（严格提升 + 体积约束）
            ranked = sorted([c for c in built if c.chrf2 is not None],
                            key=lambda c: c.chrf2, reverse=True)
            accepted_this_round = 0
            for c in ranked:
                if c.size_bytes > self.hi * MIB or c.size_bytes < self.lo * MIB:
                    continue
                gain = c.chrf2 - self.best_chrf2
                if gain < self.a.min_delta:
                    continue
                # 接受
                self.best_chrf2 = c.chrf2
                self.genes = dict(c.genes)
                self.best_genes = dict(c.genes)
                accepted_this_round += 1
                self.history.append({
                    "round": rnd, "tensor": c.name, "type": c.tp,
                    "chrf2": round(c.chrf2, 4), "gain": round(gain, 4),
                    "size_mib": round(c.size_bytes / MIB, 2),
                })
                log(f"  [ACCEPT] {c.name}|{c.tp}: chrF2={c.chrf2:.4f} "
                    f"(+{gain:.4f}), {c.size_bytes/MIB:.1f} MiB")
                self._save_state()
                # mini 模式一轮只接受一个，避免连锁改变
                if self.a.one_per_round:
                    break

            # 清理本批候选文件（server 已停）
            for c in built:
                try:
                    c.path.unlink()
                except OSError:
                    pass

            log(f"第 {rnd} 轮完成：接受 {accepted_this_round} 个，"
                f"chrF2={self.best_chrf2:.4f}，"
                f"累计 {time.time()-t_start:.0f}s")
            if accepted_this_round == 0:
                log("本轮无提升，停止")
                break

        # 导出
        out = Path(self.a.out) if self.a.out else self.wd / "chrf_optimized.gguf"
        out.parent.mkdir(parents=True, exist_ok=True)
        log(f"导出紧凑模型 {out} …")

        class BytesPool:
            def __init__(self, R, src):
                self.R = R
                self.src = src
                self.cache = {}
                self._mm = np.memmap(src, dtype=np.uint8, mode="r")

            def get(self, name, tname):
                k = (name, tname)
                if k not in self.cache:
                    s = self.R.by_name[name]
                    if not s.quantizable:
                        self.cache[k] = bytes(
                            self._mm[s.src_off:s.src_off + s.src_nbytes])
                    else:
                        qt = C.type_of(tname)
                        self.cache[k] = C.encode_quant(
                            s, tname, qt, self.R._f32(s), im_rows=self.R.im_rows)
                return self.cache[k]

            def has(self, name, tname):
                return name in self.R.by_name

        compact = C.Assembler(self.lr, self.slots, BytesPool(self.R, self.a.src), log=log)
        written = compact.assemble(self.genes, out)
        logical = out.stat().st_size
        actual = SP.real_size(out)
        log(f"导出完成：写入 {written/MIB:.1f} MiB，逻辑 {logical/MIB:.1f} MiB，"
            f"实际 {actual/MIB:.1f} MiB"
            f"（{'紧凑 [OK]' if actual >= logical*0.95 else '稀疏 [BAD]'}）")

        # 200 条最终验证
        final_chrf2 = None
        if self.a.skip_final:
            log("[调试] --skip-final：跳过 200 条最终验证")
        else:
            full_key = self.eval.key(genes_hash(self.genes) + "_full", self.a.final_subset)
            cached = self.eval.get_cached(full_key)
            if cached and cached.get("chrf2") is not None:
                final_chrf2 = cached["chrf2"]
                log(f"全 {self.a.final_subset} 条 chrF2（缓存）={final_chrf2:.4f}")
            else:
                with RouterServer({"final": out}, self.a.port,
                                  self.wd / "final.ini", log=log) as srv:
                    srv.load("final")
                    hyps, final_chrf2 = self.eval.translate(
                        srv, "final", self.a.final_subset,
                        progress_every=self.a.progress_every)
                    self.eval.put_cached(full_key, final_chrf2, hyps=hyps)
                    hyp_path = Path(self.a.out).with_suffix(".hyp.txt") if self.a.out else \
                        self.wd / "final.hyp.txt"
                    hyp_path.write_text("\n".join(hyps) + "\n", encoding="utf-8")
                    log(f"全 {self.a.final_subset} 条 chrF2={final_chrf2:.4f} "
                        f"→ {hyp_path}")

        delta = (final_chrf2 - IQ3_BASELINE_CHRF2) if final_chrf2 is not None else None
        if delta is not None:
            log(f"对比官方 IQ3_XXS {IQ3_BASELINE_CHRF2:.2f}: {delta:+.4f} "
                f"({'超过 [OK]' if delta > 0 else '未超过 [BAD]'})")

        report = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subset_size": self.subset,
            "final_subset_size": self.a.final_subset,
            "baseline_chrf2_subset": self.baseline_chrf2,
            "best_subset_chrf2": self.best_chrf2,
            "final_chrf2_full": final_chrf2,
            "iq3_xxs_chrf2_full": IQ3_BASELINE_CHRF2,
            "delta_vs_iq3_xxs": round(delta, 4) if delta is not None else None,
            "size_mib": round(actual / MIB, 2),
            "n_evals": self.n_eval,
            "accepts": self.history,
            "genes": self.genes,
            "out": str(out),
            "elapsed_s": round(time.time() - t_start, 1),
        }
        rp = self.wd / "chrf_optimize_report.json"
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"报告：{rp}")
        return report

    def _save_state(self):
        st = self.wd / "chrf_best_state.json"
        st.write_text(json.dumps({
            "genes": self.genes, "chrf2_subset": self.best_chrf2,
            "history": self.history,
        }, ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================ CLI

def parse_args():
    p = argparse.ArgumentParser(description="chrF2 直接优化型 GGUF 混合量化优化器")
    p.add_argument("--src", default=r"C:\Users\FengMang\Downloads\Hy-MT3-1.8B.f16.gguf")
    p.add_argument("--imatrix", default=r"Z:\sens\imatrix.gguf")
    p.add_argument("--workdir", default=r"E:\LlamaFactory\chrf_work")
    p.add_argument("--target-mib", type=float, default=640)
    p.add_argument("--over-tol", type=float, default=None)
    p.add_argument("--under-tol", type=float, default=None)
    p.add_argument("--base-type", default="IQ3_XXS")
    p.add_argument("--init-genes", default=None, help="起点基因 JSON（可选）")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="每轮最多候选数（0=全部）")
    p.add_argument("--hops", type=int, default=1)
    p.add_argument("--subset", type=int, default=50, help="内循环子集条数")
    p.add_argument("--final-subset", type=int, default=200, help="最终验证条数")
    p.add_argument("--skip-final", action="store_true", help="跳过 200 条最终验证（仅调试用）")
    p.add_argument("--min-delta", type=float, default=0.0, help="最小 chrF2 提升阈值")
    p.add_argument("--one-per-round", action="store_true", help="每轮最多接受一个改动")
    p.add_argument("--diverse", action="store_true",
                   help="候选去重：每种 (族, 类型) 组合最多 1 个，便于 mini 实验覆盖多样改动")
    p.add_argument("--with-kquant", action="store_true", help="允许 K-quant 混合档候选")
    p.add_argument("--no-iq", action="store_true", help="排除 IQ 系列（纯 K-quant/标准量化模式）")
    p.add_argument("--port", type=int, default=17820)
    p.add_argument("--progress-every", type=int, default=20)
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    a = parse_args()
    opt = ChrF2Optimizer(a)
    opt.run()


if __name__ == "__main__":
    main()
