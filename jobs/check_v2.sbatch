#!/bin/bash
# Phase 4 audit: check the draft of dataset v2 in the sandbox (CPU only; src/uh/check_v2.py).
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/check_v2.sbatch --out results/audit/v2-draft/summary.json
#SBATCH --job-name=uh-check-v2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

source "$HOME/.local/bin/env"
UH_CACHE="${UH_CACHE:-$HOME/projects/aip-dkd/$USER/.cache}"
export UV_CACHE_DIR="$UH_CACHE/uv"

cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
uv run --frozen --extra gpu python -m uh.check_v2 "$@"
echo "end=$(date -Is)"
