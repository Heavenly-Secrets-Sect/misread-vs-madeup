#!/usr/bin/env bash
# One Kaggle session: bash scripts/run_kaggle.sh <N> [plan]. Result: mvm_<round>_s<N>.zip in $CI_OUTPUT_DIR.
set -uo pipefail
cd "$(dirname "$0")/.."
N=${1:?"usage: bash scripts/run_kaggle.sh <session> [plan]"}
export MVM_WORK=${MVM_WORK:-/kaggle/temp/mvm} HF_HOME=${HF_HOME:-/kaggle/temp/hf} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u scripts/run_session.py --session "$N" --plan "${2:-experiments/run_plan.json}"
