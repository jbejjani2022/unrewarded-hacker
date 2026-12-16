#!/bin/bash
# Phase 4 audit: Claude readers, two turns per problem, through the Message Batches API
# (CPU only; see src/uh/reader.py). Costs API money: state the estimate first.
# The key is read from $UH_API_ENV (default ~/.anthropic.env, mode 600, outside the repo); it is
# never passed on the sbatch command line and never printed.
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/reader.sbatch --name check --planted \
#       --models claude-opus-5-5 claude-sonnet-5-5
#SBATCH --job-name=uh-reader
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
uv run --frozen --extra gpu --with anthropic python -m uh.reader "$@"
echo "end=$(date -Is)"
