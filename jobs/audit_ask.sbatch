#!/bin/bash
# Phase 4 audit, stage 3: questions to Opus 5.5 through the Message Batches API
# (CPU only; see src/uh/audit_ask.py). Costs API money: state the estimate first.
# The key is read from $UH_API_ENV (default ~/.anthropic.env, mode 600, outside the repo); it is
# never passed on the sbatch command line and never printed.
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/audit_ask.sbatch --name full \
#       --task wrong_value --samples 5
#SBATCH --job-name=uh-audit-ask
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

source "$HOME/.local/bin/env"
UH_CACHE="${UH_CACHE:-$HOME/projects/aip-dkd/$USER/.cache}"
export UV_CACHE_DIR="$UH_CACHE/uv"
set +x
source "${UH_API_ENV:-$HOME/.anthropic.env}"
[ -n "${ANTHROPIC_API_KEY:-}" ] || { echo "no API key in the env file"; exit 1; }

cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
uv run --frozen --extra gpu --with anthropic python -m uh.audit_ask "$@"
echo "end=$(date -Is)"
