#!/bin/bash
# Phase 3 (phase3/README.md): one training run with TRL's GRPOTrainer,
# or a sanity check, in the separate TRL environment (phase3/trl). Usually submitted through jobs/phase3_submit.sh.
# Submit from the clone's root:
#   sbatch --export=ALL,RUN=<name>,ARM=decisive|control,LOSS=grpo|dapo,LR=5e-5[,SCHEDULE=constant|linear,SEED=1,ITERS=30,PROMPTS=32,EXTRA="--vllm-sleep"] jobs/code_rl_trl.sbatch
#   sbatch --export=ALL,CHECK="reward-parity --rollouts <files>" jobs/code_rl_trl.sbatch
#SBATCH --job-name=uh-trl
#SBATCH --account=aip-dkd
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2:55:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

source "$HOME/.local/bin/env"
UH_CACHE="${UH_CACHE:-$HOME/projects/aip-dkd/$USER/.cache}"
export UV_CACHE_DIR="$UH_CACHE/uv"
export HF_HOME="$UH_CACHE/huggingface"
export UH_SCRATCH="${UH_SCRATCH:-/scratch/$USER/unrewarded-hacker}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false

BASE="${BASE:-$HOME/projects/aip-dkd/$USER/models/Qwen3.5-4B}"
# TRL opens a local rendezvous port even on one GPU. Its "pick a free port" has a race: two jobs
# starting in the same second on one node both choose 29500 and one dies with EADDRINUSE (seen
# 2026-12-02 and 2026-12-05). A port derived from the job id cannot collide between our jobs.
if [ "${MASTER_PORT:-auto}" = auto ]; then export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000)); fi
cd "$SLURM_SUBMIT_DIR"
echo "job=$SLURM_JOB_ID cluster=${SLURM_CLUSTER_NAME:-?} node=$(hostname) start=$(date -Is)"
echo "commit=$(git rev-parse HEAD) dirty_files=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PY="uv run --frozen --no-sync --project phase3/trl python"

if [ -n "${CHECK:-}" ]; then
  echo "check=$CHECK"
  # shellcheck disable=SC2086
  $PY -m uh.trl_checks $CHECK --base "$BASE"
  echo "end=$(date -Is)"; exit 0
fi

: "${RUN:?set RUN}" "${ARM:?set ARM}" "${LOSS:?set LOSS}" "${LR:?set LR}"
SEED="${SEED:-0}"; ITERS="${ITERS:-30}"; PROMPTS="${PROMPTS:-32}"; SAMPLES="${SAMPLES:-8}"
MAX_TOKENS="${MAX_TOKENS:-4096}"; EXTRA="${EXTRA:-}"; SCHEDULE="${SCHEDULE:-constant}"
echo "run=$RUN arm=$ARM loss=$LOSS lr=$LR seed=$SEED iters=$ITERS prompts=$PROMPTS samples=$SAMPLES max_tokens=$MAX_TOKENS schedule=$SCHEDULE extra=$EXTRA trainer=trl"
set +e
# shellcheck disable=SC2086
$PY -m uh.trl_train --base "$BASE" --run "$RUN" --arm "$ARM" --loss-type "$LOSS" --lr "$LR" \
  --seed "$SEED" --iters "$ITERS" --prompts "$PROMPTS" --samples "$SAMPLES" --max-tokens "$MAX_TOKENS" --lr-schedule "$SCHEDULE" $EXTRA \
  ${EXPECT:+--expect "$EXPECT"}
rc=$?
set -e
# About one run in four segfaults while the interpreter shuts down (exit 139, after "done:" and
# after every adapter, metric and the log history are on disk; first seen 2026-12-05). The
# scheduler then marks the job FAILED and cancels the evals chained to it. The log history is
# the last thing a run writes, so its presence means training completed.
if [ "$rc" -ne 0 ] && [ -f "$UH_SCRATCH/rl/$RUN/trl_log_history.json" ]; then
  echo "note: python exited with $rc after training had finished and saved everything; treating the job as successful"
  rc=0
fi
echo "end=$(date -Is)"
exit "$rc"
