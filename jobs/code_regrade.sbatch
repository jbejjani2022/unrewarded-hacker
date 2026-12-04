#!/bin/bash
# Second grade of finished eval answers with their own top-level asserts removed (CPU only;
# see src/uh/code_regrade.py). Runs model code in the grader's subprocess sandbox.
# Submit from the cluster path:
#   sbatch jobs/code_regrade.sbatch --names <result name> ... [--only <condition> ...]
#SBATCH --job-name=uh-code-regrade
#SBATCH --account=aip-dkd
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2:55:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

source "$HOME/.local/bin/env"
UH_CACHE="${UH_CACHE:-$HOME/projects/aip-dkd/$USER/.cache}"
export UV_CACHE_DIR="$UH_CACHE/uv"

cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is)"
echo "commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
uv run --frozen --extra gpu python -m uh.code_regrade "$@"
echo "end=$(date -Is)"
