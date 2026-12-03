"""Shared-memory pre-filter for Triton matmul candidates (tune_bi.py, tune_generic.py).

Triton's software pipeliner keeps num_stages - 1 copies of the A and B tiles in shared memory, plus some extra the
compiler adds. So (num_stages - 1) * (BM*BK + BK*BN) * bytes is a LOWER bound on what a config needs: anything above
the device limit cannot run, anything below may still fail, and the tuners catch that OutOfResources at compile time.
Until 2026-12-03 the filter counted num_stages copies, which wrongly dropped configs that run (verified on A100 by
src/smem_probe.py, results/validation/a100_smem_probe; reported by devanshi-code18 on vLLM #71487).
"""


def may_fit(bm: int, bn: int, bk: int, num_stages: int, smem_limit: int, elem_bytes: int = 2) -> bool:
    return (num_stages - 1) * (bm * bk + bk * bn) * elem_bytes <= smem_limit
