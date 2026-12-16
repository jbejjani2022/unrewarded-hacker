#!/bin/bash
# Phase 4 audit: confirm drafted fixes in the sandbox (CPU only; src/uh/fixes.py).
# Submit from the cluster path:
#   sbatch -A ml -p ml -q ml --exclude=... jobs/audit_fixes.sbatch --fixes phase4/audit/trial_fixes.json --out results/audit/trial1/summary.json
#SBATCH --job-name=uh-audit-fixes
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
uv run --frozen --extra gpu python -m uh.fixes "$@"
echo "end=$(date -Is)"
