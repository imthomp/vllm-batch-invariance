import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smem import may_fit  # noqa: E402

PROBE = ROOT / "results/validation/a100_smem_probe/probe.json"


def test_probe_configs_that_ran_are_kept():
    """Every config that compiled and ran on the A100 passes the pre-filter (no valid config is dropped)."""
    p = json.loads(PROBE.read_text())
    for r in p["rows"]:
        bm, bn, bk, _, ns = r["cfg"]
        if r["runs"]:
            assert may_fit(bm, bn, bk, ns, p["smem_optin"]), r["cfg"]
            assert r["shared_bytes"][0] >= (ns - 1) * (bm * bk + bk * bn) * 2  # lower bound holds


def test_devanshi_tile_kept_on_a100():
    assert may_fit(128, 128, 128, 3, 166912)
    assert not may_fit(128, 128, 128, 4, 166912)
