#!/bin/bash
# Phase 4 audit, stage 1: rerun every reference solution (CPU only; see src/uh/audit_mechanical.py).
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/audit_rerun.sbatch --out results/audit/stage1/summary.json
#SBATCH --job-name=uh-audit-rerun
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

source "$HOME/.local/bin/env"
UH_CACHE="${UH_CACHE:-$HOME/projects/aip-dkd/$USER/.cache}"
export UV_CACHE_DIR="$UH_CACHE/uv"

cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
uv run --frozen --extra gpu python -m uh.audit_mechanical rerun "$@"
echo "end=$(date -Is)"
