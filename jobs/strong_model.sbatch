#!/bin/bash
# Phase 4 audit: sample Claude models through the Message Batches API and grade the answers
# (CPU only; see src/uh/strong_model.py). Costs API money: state the estimate first.
# The key is read from $UH_API_ENV (default ~/.anthropic.env, mode 600, outside the repo); it is
# never passed on the sbatch command line and never printed.
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/strong_model.sbatch --name <name> \
#       --problems phase4/pilot_problems.json --models claude-sonnet-5-5 claude-opus-5-5
#SBATCH --job-name=uh-strong-model
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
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
uv run --frozen --extra gpu --with anthropic python -m uh.strong_model "$@"
echo "end=$(date -Is)"
