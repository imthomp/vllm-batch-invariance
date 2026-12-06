#!/bin/bash
#SBATCH --partition=m9
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=VL_mkenv_pr67376
#SBATCH -o logs/%x_%j.out
# Runtime for the #67376 reviewer request (2026-12-05): vLLM nightly wheel of the PR's merge base (main 631cab71e6) + lm_eval.
set -eu
ENV=/nobackup/autodelete/usr/it238/envs/vllm-batch-invariance-pr67376
export UV_CACHE_DIR=/nobackup/autodelete/usr/it238/cache/uv
MB=631cab71e6b0dea9db5ca3eff66b78c8c87881b3
uv venv --clear --python 3.12 "$ENV"
uv pip install --python "$ENV/bin/python" "vllm==0.35.0rc1.dev86+g631cab71e" \
  --extra-index-url "https://wheels.vllm.ai/$MB" --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
uv pip install --python "$ENV/bin/python" "lm-eval[api]"
uv pip freeze --python "$ENV/bin/python" > results/validation/pr67376_review/requirements.lock
"$ENV/bin/python" -c "import vllm, torch, lm_eval; print('vllm', vllm.__version__, 'torch', torch.__version__, 'lm_eval', lm_eval.__version__)"
