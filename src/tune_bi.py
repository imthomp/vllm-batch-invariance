#!/usr/bin/env python3
"""Tune vLLM's batch-invariant Triton matmul for given Linear shapes, in vLLM's own tuned-table format.

vLLM's table (vllm/model_executor/determinism/batch_invariant_configs.py) holds, per (N, K), one BLOCK_K for the
whole shape and per batch-size bucket a (BLOCK_M, BLOCK_N, num_warps, num_stages). Only BLOCK_K fixes the
reduction order, so any table of this form stays batch-invariant; --check verifies that bitwise anyway.

Search: for each BLOCK_K candidate, the fastest config per bucket (timed at the bucket's largest batch size);
the BLOCK_K kept is the one with the lowest mean log time ratio to cuBLAS over all buckets.
Usage: tune_bi.py --shapes "4608x3584;..." --out tuned.json [--check]
Extending an existing entry above its tuned range: --buckets 4096,8192,16384 --block-k 128 --reuse 64,32,4,5 fixes
BLOCK_K at the entry's value (required for batch invariance) and also times the entry's current largest-bucket config
("reuse"), which vLLM applies to every M above the tuned range. --check-max-m extends the bitwise grid.
"""
import argparse
import itertools
import json
import math
import time

import torch
import torch.nn.functional as F
import triton.testing
from smem import may_fit

import vllm.model_executor.determinism.batch_invariant as bi
import vllm.model_executor.determinism.batch_invariant_configs as bc

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", required=True, help="semicolon-separated NxK")
ap.add_argument("--out", required=True)
ap.add_argument("--quick", action="store_true", help="tiny search space and grid, for smoke tests only")
ap.add_argument("--check", action="store_true", help="bitwise alone-vs-batched check of the tuned table, dense grid")
ap.add_argument("--buckets", help="comma-separated M buckets (default: the existing Hopper buckets)")
ap.add_argument("--block-k", type=int, help="fix BLOCK_K (when extending an existing entry)")
ap.add_argument("--reuse", help="BLOCK_M,BLOCK_N,num_warps,num_stages of the entry's current largest bucket, timed as a baseline")
ap.add_argument("--check-max-m", type=int, default=8192)
ap.add_argument("--family", default="hopper",
                help="tuned-table family to install entries under for --check; the current GPU is mapped to it")
ap.add_argument("--check-only", action="store_true",
                help="no tuning: bitwise check of the table vLLM already has (e.g. a source tree on PYTHONPATH), nothing installed")
a = ap.parse_args()

BUCKETS = (1, 4, 8, 16, 32, 64, 256, 512, 1024, 2048)  # same buckets as the existing Hopper entries
if a.buckets:
    BUCKETS = tuple(int(v) for v in a.buckets.split(","))
BLOCK_KS = (a.block_k,) if a.block_k else (64, 128)
REUSE = [int(v) for v in a.reuse.split(",")] if a.reuse else None
SPACE = list(itertools.product((16, 32, 64, 128), (32, 64, 128, 256), (4, 8), (2, 3, 4, 5)))
SMEM = None  # set from the device below (227 KB on H100, about 163 KB on A100)
if a.quick:
    BUCKETS, SPACE = (1, 32, 256), [(16, 64, 4, 3), (64, 128, 4, 3), (128, 128, 8, 3)]
dev = torch.device("cuda")
SMEM = torch.cuda.get_device_properties(dev).shared_memory_per_block_optin
dt = torch.bfloat16  # vLLM uses the tuned table for bf16 only
orig_get = bi._get_matmul_config


def run_with(cfg):
    bi._get_matmul_config = lambda M, N, K, dtype, default: cfg


def bench(fn):
    return triton.testing.do_bench(fn, warmup=10, rep=40)


def tune_shape(n, k):
    g = torch.Generator(device=dev).manual_seed(0)
    w = (torch.randn(n, k, device=dev, dtype=dt, generator=g) * k ** -0.5).to(dt)
    x = torch.randn(max(BUCKETS), k, device=dev, dtype=dt, generator=g)
    res = {"cublas": {}, "default": {}, "by_bk": {}}
    bi._get_matmul_config = orig_get
    for m in BUCKETS:
        xm = x[:m]
        res["cublas"][m] = bench(lambda: F.linear(xm, w))
        res["default"][m] = bench(lambda: bi.linear_batch_invariant(xm, w))
    if REUSE:
        bm, bn, nw, ns = REUSE
        run_with({"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": BLOCK_KS[0], "GROUP_SIZE_M": 8,
                  "num_warps": nw, "num_stages": ns})
        res["reuse"] = {m: bench(lambda: bi.linear_batch_invariant(x[:m], w)) for m in BUCKETS}
        bi._get_matmul_config = orig_get
    for bk in BLOCK_KS:
        per = {}
        for m in BUCKETS:
            xm = x[:m]
            best = None
            for bm, bn, nw, ns in SPACE:
                if not may_fit(bm, bn, bk, ns, SMEM) or (bm > 16 and bm > 4 * m):
                    continue
                cfg = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 8,
                       "num_warps": nw, "num_stages": ns}
                run_with(cfg)
                try:
                    t = bench(lambda: bi.linear_batch_invariant(xm, w))
                except Exception:  # out of resources etc.
                    continue
                if best is None or t < best[0]:
                    best = (t, [bm, bn, nw, ns])
            per[m] = best
        score = sum(math.log(per[m][0] / res["cublas"][m]) for m in BUCKETS) / len(BUCKETS)
        res["by_bk"][bk] = {"score": score, "per": per}
        print(f"  {n}x{k} BLOCK_K={bk} mean log(t/cublas)={score:.3f}", flush=True)
    bi._get_matmul_config = orig_get
    bk = min(BLOCK_KS, key=lambda b: res["by_bk"][b]["score"])
    per = res["by_bk"][bk]["per"]
    entry = {"n": n, "k": k, "block_k": bk, "m_buckets": [[m] + per[m][1] for m in BUCKETS],
             "ms": {m: {"tuned": per[m][0], "default": res["default"][m], "cublas": res["cublas"][m]} for m in BUCKETS},
             "score_by_block_k": {b: res["by_bk"][b]["score"] for b in BLOCK_KS}}
    if REUSE:
        entry["reuse_config"] = REUSE
        for m in BUCKETS:
            entry["ms"][m]["reuse"] = res["reuse"][m]
    for m in BUCKETS:
        r = entry["ms"][m]
        print(f"    M={m:<5} tuned {r['tuned']*1e3:8.1f}us  default {r['default']*1e3:8.1f}us  cublas {r['cublas']*1e3:8.1f}us"
              + (f"  reuse {r['reuse']*1e3:8.1f}us" if REUSE else ""), flush=True)
    return entry


def install(entries):
    table = bc._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS.setdefault(a.family, {})
    bc._get_tuned_matmul_arch_family = lambda capability: a.family  # e.g. A100 maps to no family upstream
    for e in entries:
        table[(e["n"], e["k"])] = bc._MatmulShapeConfig(
            block_k=e["block_k"], m_buckets=tuple((b[0], bc._MatmulMConfig(*b[1:])) for b in e["m_buckets"]))
    bc._TUNED_MATMUL_CONFIGS_RESOLVED = False


def check(entries):
    """Rows alone vs in a batch, batch sizes 1..1024 then every 16th to 8192, first/last 8 and 4 middle rows."""
    if not a.check_only:
        install(entries)
    bi._get_matmul_config = orig_get
    ms = list(range(1, 1025)) + list(range(1040, 8193, 16)) + list(range(8256, a.check_max_m + 1, 64))
    if a.quick:
        ms = list(range(1, 40)) + [255, 256, 257, 1024]
    bc.resolve_tuned_matmul_configs()
    if not a.check_only:
        e0 = entries[0]
        got = bc._get_matmul_config(1, e0["n"], e0["k"], dt, {})
        assert got and got["BLOCK_SIZE_K"] == e0["block_k"], got  # the check really uses the tuned table
    out = {}
    for e in entries:
        n, k = e["n"], e["k"]
        g = torch.Generator(device=dev).manual_seed(1)
        w = (torch.randn(n, k, device=dev, dtype=dt, generator=g) * k ** -0.5).to(dt)
        x = torch.randn(max(ms), k, device=dev, dtype=dt, generator=g)
        alone, bad, rows, bad_m = {}, 0, 0, []
        for m in ms:
            idx = sorted(set(range(min(m, 8))) | set(range(max(0, m - 8), m))
                         | {i for i in (m // 5, 2 * m // 5, 3 * m // 5, 4 * m // 5) if i < m})
            for i in idx:
                if i not in alone:
                    alone[i] = bi.linear_batch_invariant(x[i:i + 1], w)
            o = bi.linear_batch_invariant(x[:m], w)
            b = sum(bool((o[i] != alone[i][0]).any()) for i in idx)
            bad += b
            rows += len(idx)
            if b:
                bad_m.append(m)
        out[f"{n}x{k}"] = {"bad": bad, "rows": rows, "bad_m": bad_m[:50]}
        print(f"  check {n}x{k}: {bad}/{rows} rows differ", flush=True)
        del x, w, alone
        torch.cuda.empty_cache()
    return out


shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(";")]
print("torch", torch.__version__, "gpu", torch.cuda.get_device_name(), "smem_optin", SMEM, "family", a.family, flush=True)
t0 = time.time()
entries = []
if a.check_only:
    bc.resolve_tuned_matmul_configs()
    entries = [{"n": n, "k": k, "table": repr(bc._TUNED_MATMUL_CONFIGS_FOR_DEVICE.get((n, k)))} for n, k in shapes]
    for e in entries:
        print(f"  table {e['n']}x{e['k']}: {e['table']}", flush=True)
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "entries": entries, "check": check(entries)}
    print("CHECK total bad", sum(v["bad"] for v in res["check"].values()), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    raise SystemExit(0)
for n, k in shapes:
    entries.append(tune_shape(n, k))
    print(f"tuned {n}x{k} in {time.time() - t0:.0f}s", flush=True)
    json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "entries": entries}, open(a.out, "w"), indent=1)
result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "entries": entries}
if a.check:
    result["check"] = check(entries)
    print("CHECK total bad", sum(v["bad"] for v in result["check"].values()), flush=True)
json.dump(result, open(a.out, "w"), indent=1)
