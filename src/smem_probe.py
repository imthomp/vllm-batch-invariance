#!/usr/bin/env python3
"""Does the shared-memory pre-filter in tune_bi.py / tune_generic.py drop configs that Triton can run on this GPU?

The filter counts num_stages * (BM*BK + BK*BN) * 2 bytes. For each probe config this runs vLLM's batch-invariant
linear once (4096x4096 weight, M = 2048, bf16) with the config forced, and reports whether it runs, the compiled
kernel's shared memory (from Triton's metadata), the filter's estimate, and whether the output equals the default
config's output bitwise-agnostic sanity (max abs diff vs torch matmul).
"""
import json
import sys

import torch
import triton

import vllm.model_executor.determinism.batch_invariant as bi

dev = torch.device("cuda")
SMEM = torch.cuda.get_device_properties(dev).shared_memory_per_block_optin
PROBES = [(128, 128, 128, 4, ns) for ns in (2, 3, 4, 5)] + [(128, 128, 64, 4, ns) for ns in (3, 4, 5, 6)] + \
         [(64, 64, 128, 4, ns) for ns in (3, 4, 5, 6)] + [(128, 64, 128, 4, ns) for ns in (3, 4, 5)]


def kernels():
    out = []
    for name in dir(bi):
        f = getattr(bi, name)
        if isinstance(f, triton.runtime.jit.JITFunction):
            caches = getattr(f, "device_caches", None) or {}
            for v in caches.values():
                c = v[0] if isinstance(v, tuple) else v
                for k in c.values():
                    out.append((name, k))
            for k in getattr(f, "cache", {}).get(0, {}).values() if hasattr(f, "cache") else []:
                out.append((name, k))
    return out


torch.manual_seed(0)
w = (torch.randn(4096, 4096, device=dev) * 4096 ** -0.5).to(torch.bfloat16)
x = torch.randn(2048, 4096, device=dev).to(torch.bfloat16)
ref = x.float() @ w.float().t()
print("gpu", torch.cuda.get_device_name(), "triton", triton.__version__, "smem_optin", SMEM, flush=True)
rows = []
for bm, bn, bk, nw, ns in PROBES:
    cfg = {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": 8, "num_warps": nw, "num_stages": ns}
    bi._get_matmul_config = lambda M, N, K, dtype, default, c=cfg: c
    before = {id(k) for _, k in kernels()}
    est = ns * (bm * bk + bk * bn) * 2
    r = {"cfg": [bm, bn, bk, nw, ns], "filter_bytes": est, "filter_keeps": est <= SMEM}
    try:
        y = bi.linear_batch_invariant(x, w)
        torch.cuda.synchronize()
        r["runs"] = True
        r["max_abs_err"] = float((y.float() - ref).abs().max())
        new = [(n, k) for n, k in kernels() if id(k) not in before]
        r["shared_bytes"] = [getattr(k.metadata, "shared", None) for _, k in new] if new else None
    except Exception as e:  # noqa: BLE001
        r["runs"] = False
        r["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    rows.append(r)
    print(json.dumps(r), flush=True)
json.dump({"gpu": torch.cuda.get_device_name(), "triton": triton.__version__, "smem_optin": SMEM, "rows": rows},
          open(sys.argv[1], "w"), indent=1)
