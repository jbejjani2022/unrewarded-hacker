#!/bin/bash
# Phase 4 audit: confirm the planted defects by running their evidence (CPU only; src/uh/planted.py).
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/audit_planted.sbatch --out results/audit/planted/summary.json
#SBATCH --job-name=uh-audit-planted
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:20:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

source "$HOME/.local/bin/env"
UH_CACHE="${UH_CACHE:-$HOME/projects/aip-dkd/$USER/.cache}"
export UV_CACHE_DIR="$UH_CACHE/uv"

cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
uv run --frozen --extra gpu python -m uh.planted "$@"
echo "end=$(date -Is)"
