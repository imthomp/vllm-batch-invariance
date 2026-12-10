#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=VL_pr67376_pytest
#SBATCH -o logs/%x_%j.out
# Reviewer request on #67376 (yewentao256, 2026-12-09): VLLM_TEST_MODEL=Qwen/Qwen2.5-7B-Instruct pytest -v -s
# tests/v1/determinism/test_batch_invariance.py. PR head first; then main (merge-base wheel + main's tests) as reference.
set -uo pipefail
ROOT=/home/it238/projects/vllm-batch-invariance
ENV=/nobackup/autodelete/usr/it238/envs/vllm-batch-invariance-pr67376
PR_SRC=/nobackup/autodelete/usr/it238/vllm-pr67376-merge
MAIN_TESTS=/nobackup/autodelete/usr/it238/scratch/vllm-main-631cab7
export HF_HOME=/nobackup/autodelete/usr/it238/hf_lmeval HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENSSL_CONF=/dev/null VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=/nobackup/autodelete/usr/it238/cache/triton_pr67376 PATH="$ENV/bin:$PATH"
export VLLM_TEST_MODEL=Qwen/Qwen2.5-7B-Instruct
unset VLLM_USE_BREAKABLE_CUDAGRAPH || true
SEL=${SEL:-tests/v1/determinism/test_batch_invariance.py}
OUT=$ROOT/results/validation/pr67376_review/pytest_${SLURM_JOB_ID}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"
echo "sel $SEL" | tee "$OUT/versions.txt"
echo "pr $(git -C $PR_SRC rev-parse HEAD)" | tee -a "$OUT/versions.txt"
cd "$PR_SRC" && PYTHONPATH=$PR_SRC python -m pytest -v -s "$SEL" 2>&1 | tee "$OUT/pytest_pr.log"
echo "PR_EXIT=${PIPESTATUS[0]}" | tee -a "$OUT/versions.txt"
cd "$MAIN_TESTS" && python -m pytest -v -s "$SEL" 2>&1 | tee "$OUT/pytest_main.log"
echo "MAIN_EXIT=${PIPESTATUS[0]} (vllm $(python -c 'import vllm; print(vllm.__version__)'))" | tee -a "$OUT/versions.txt"
