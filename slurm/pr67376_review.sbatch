#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --job-name=VL_pr67376_review
#SBATCH -o logs/%x_%j.out
# Reviewer request on #67376 (yewentao256, 2026-12-05): lm_eval accuracy + vllm bench serve, PR vs main, raw logs.
# main = nightly wheel of the PR's merge base 631cab71e6 (env below); pr = PR head 71b997247a (Python-only diff) on the
# same wheel's compiled files. Both arms VLLM_BATCH_INVARIANT=1, H100, Qwen2.5-7B-Instruct (untuned on Hopper), TP=1.
set -euo pipefail
ROOT=/home/it238/projects/vllm-batch-invariance
ENV=/nobackup/autodelete/usr/it238/envs/vllm-batch-invariance-pr67376
PR_SRC=/nobackup/autodelete/usr/it238/vllm-pr67376-merge
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
export HF_HOME=/nobackup/autodelete/usr/it238/hf_lmeval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENSSL_CONF=/dev/null VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=/nobackup/autodelete/usr/it238/cache/triton_pr67376 PATH="$ENV/bin:$PATH"
unset VLLM_USE_BREAKABLE_CUDAGRAPH || true
OUT=$ROOT/results/validation/pr67376_review/${SLURM_JOB_ID}
mkdir -p "$OUT"
PORT=$((24000 + SLURM_JOB_ID % 20000))

# Link the wheel's compiled/generated files that the PR source tree lacks (binary-compatible: PR diff is Python-only).
SP=$("$ENV/bin/python" -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
(cd "$SP" && find . -type f \( -name '*.so' -o -name '_version.py' -o -path './third_party/*' \)) | while read -r f; do
  [ -e "$PR_SRC/vllm/$f" ] || { mkdir -p "$(dirname "$PR_SRC/vllm/$f")"; ln -s "$SP/$f" "$PR_SRC/vllm/$f"; }
done
{ echo "main: $("$ENV/bin/python" -c 'import vllm; print(vllm.__version__, vllm.__file__)')"
  echo "pr:   $(git -C "$PR_SRC" rev-parse HEAD) $(PYTHONPATH=$PR_SRC "$ENV/bin/python" -c 'import vllm; print(vllm.__file__)')"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; } | tee "$OUT/versions.txt"

# Preflight: the PR gives an untuned Qwen2.5-7B shape the generic fallback; main gives it the default.
for arm in main pr; do
  src=""; [ "$arm" = pr ] && src=$PR_SRC
  VLLM_BATCH_INVARIANT=1 PYTHONPATH=$src ARM=$arm "$ENV/bin/python" - <<'PY' | tee "$OUT/preflight_$arm.log"
import os, torch
from vllm.model_executor.determinism import batch_invariant_configs as bi
bi.resolve_tuned_matmul_configs()
default = {"BLOCK_SIZE_K": 64}
cfg = bi._get_matmul_config(4, 4608, 3584, torch.bfloat16, default)
print(os.environ["ARM"], "4608x3584 M=4 ->", cfg, flush=True)
assert (cfg is not default) == (os.environ["ARM"] == "pr"), cfg
PY
done

serve() {  # arm
  local src=""; [ "$1" = pr ] && src=$PR_SRC
  VLLM_BATCH_INVARIANT=1 PYTHONPATH=$src vllm serve "$MODEL" --port "$PORT" --dtype bfloat16 --max-model-len 10240 \
    --gpu-memory-utilization 0.9 --no-enable-prefix-caching --seed 0 > "$OUT/server_$1_$2.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    curl -sf "localhost:$PORT/v1/models" >/dev/null 2>&1 && return 0
    kill -0 $SERVER_PID 2>/dev/null || break; sleep 5
  done
  echo "SERVER FAILED $1 $2"; tail -50 "$OUT/server_$1_$2.log"; exit 1
}
stop() { kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true; sleep 5; }
trap stop EXIT

# Accuracy: gsm8k 5-shot, once per arm (batch-invariant mode is deterministic).
for arm in main pr; do
  serve $arm lmeval
  lm_eval --model local-completions --tasks gsm8k --num_fewshot 5 --batch_size 1 \
    --model_args "base_url=http://127.0.0.1:$PORT/v1/completions,model=$MODEL,num_concurrent=256,tokenized_requests=False,tokenizer=$MODEL" \
    2>&1 | tee "$OUT/lmeval_gsm8k_$arm.log"
  stop
done

# Throughput: the reviewer's prefill command, plus a decode workload; three rounds, alternating arm order.
for round in 1 2 3; do
  order="main pr"; [ $((round % 2)) = 0 ] && order="pr main"
  for arm in $order; do
    serve $arm r$round
    vllm bench serve --model "$MODEL" --dataset-name random --host 127.0.0.1 --port "$PORT" --random-input-len 8192 \
      --random-output-len 1 --request-rate inf --num-prompts 128 --num-warmups 16 --seed 0 2>&1 | tee "$OUT/bench_prefill8192_${arm}_r$round.log"
    vllm bench serve --model "$MODEL" --dataset-name random --host 127.0.0.1 --port "$PORT" --random-input-len 512 \
      --random-output-len 256 --max-concurrency 32 --ignore-eos --request-rate inf --num-prompts 600 --num-warmups 20 --seed 0 \
      2>&1 | tee "$OUT/bench_decode32_${arm}_r$round.log"
    stop
  done
done
grep -l "breakable" "$OUT"/server_*.log > "$OUT/breakable_marker_files.txt" || true
touch "$OUT/DONE"
