#!/usr/bin/env python3
"""Write tune_bi.py results into a vLLM source tree as a new tuned-table family (PROTOCOL.md "Tuned-config PR for A100").

Keeps only shapes that pass the preregistered rule: 0 rows differ in the bitwise check, and the tuned configuration is
faster than vLLM's default configuration at every bucket's batch size. Dropped shapes are listed. Adds the family to
_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS and maps the given compute capability to it in _get_tuned_matmul_arch_family.
Usage: emit_table.py --tuned tuned.json --tree <vllm source tree> --family ampere --capability 8.0 [--report out.json]
"""
import argparse
import json
from pathlib import Path

LABELS = {
    (12288, 2048): "Qwen3-1.7B gate_up_proj", (2048, 6144): "Qwen3-1.7B down_proj",
    (4096, 2048): "Qwen3-1.7B qkv_proj", (151936, 2048): "Qwen3-1.7B lm_head", (2048, 2048): "Qwen3-1.7B o_proj",
    (24576, 4096): "Qwen3-8B gate_up_proj", (4096, 12288): "Qwen3-8B down_proj",
    (6144, 4096): "Qwen3-8B/Llama-3.1-8B qkv_proj", (4096, 4096): "Qwen3-8B/Llama-3.1-8B o_proj",
    (151936, 4096): "Qwen3-8B lm_head", (28672, 4096): "Llama-3.1-8B gate_up_proj",
    (4096, 14336): "Llama-3.1-8B down_proj", (128256, 4096): "Llama-3.1-8B lm_head",
}

ap = argparse.ArgumentParser()
ap.add_argument("--tuned", required=True)
ap.add_argument("--tree", required=True)
ap.add_argument("--family", required=True)
ap.add_argument("--capability", required=True, help="major.minor, e.g. 8.0")
ap.add_argument("--report")
a = ap.parse_args()

res = json.load(open(a.tuned))
kept, dropped = [], []
for e in res["entries"]:
    key = f"{e['n']}x{e['k']}"
    chk = res["check"][key]
    slower = [m for m, t in e["ms"].items() if t["tuned"] >= t["default"]]
    if chk["bad"] or slower:
        dropped.append({"shape": key, "bad_rows": chk["bad"], "buckets_not_faster": slower})
    else:
        kept.append(e)
print(f"kept {len(kept)} of {len(res['entries'])} shapes; dropped {dropped}")

lines = [f'    "{a.family}": {{']
for e in kept:
    lab = LABELS.get((e["n"], e["k"]))
    lines.append(f"        ({e['n']}, {e['k']}): _MatmulShapeConfig(" + (f"  # {lab}" if lab else ""))
    lines.append(f"            block_k={e['block_k']},")
    lines.append("            m_buckets=(")
    for m, bm, bn, nw, ns in e["m_buckets"]:
        lines.append(f"                ({m}, _MatmulMConfig({bm}, {bn}, {nw}, {ns})),")
    lines.append("            ),")
    lines.append("        ),")
lines.append("    },")
block = "\n".join(lines) + "\n"

p = Path(a.tree) / "vllm/model_executor/determinism/batch_invariant_configs.py"
s = p.read_text()
assert f'    "{a.family}": {{' not in s, f"family {a.family} already present"
anchor = "_BATCH_INVARIANT_MATMUL_TUNED_CONFIGS: dict[\n    str, dict[tuple[int, int], _MatmulShapeConfig]\n] = {\n"
assert s.count(anchor) == 1
s = s.replace(anchor, anchor + block)
major, minor = a.capability.split(".")
fam_anchor = "    if capability.major == 8 and capability.minor == 9:\n"
assert s.count(fam_anchor) == 1
s = s.replace(fam_anchor, f"    if capability.major == {major} and capability.minor == {minor}:\n"
                          f'        return "{a.family}"\n' + fam_anchor)
p.write_text(s)
print("wrote", p)
if a.report:
    json.dump({"kept": [f"{e['n']}x{e['k']}" for e in kept], "dropped": dropped, "gpu": res["gpu"],
               "torch": res["torch"]}, open(a.report, "w"), indent=1)
