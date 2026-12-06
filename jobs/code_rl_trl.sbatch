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

# uv: installer env file if present (Killarney, Vulcan), else the default install location.
if [ -f "$HOME/.local/bin/env" ]; then source "$HOME/.local/bin/env"; fi
export PATH="$HOME/.local/bin:$PATH"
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
# VLLM_SERVER=1 (Qwen3.5-27B): the job has two GPUs; the sampler runs as a vLLM server on the second
# and training on the first (TRL's server mode), because the model and the sampler's copy of it do
# not fit one 96 GB card. Submit with GRES=gpu:2 and --mem=200G. Ports come from the job id so jobs
# sharing a node do not collide. UH_MAX_NUM_SEQS caps the server's parallel sequences (default 256,
# what TRL gives its colocated sampler here; hybrid models need it).
if [ "${VLLM_SERVER:-0}" = 1 ]; then
  gpus="${CUDA_VISIBLE_DEVICES:?no GPUs visible}"
  [ "$gpus" != "${gpus#*,}" ] || { echo "VLLM_SERVER=1 needs two GPUs (GRES=gpu:2)" >&2; exit 2; }
  train_gpu="${gpus%%,*}"; serve_gpu="${gpus#*,}"; serve_gpu="${serve_gpu%%,*}"
  serve_port=$((40000 + SLURM_JOB_ID % 9000)); group_port=$((49000 + SLURM_JOB_ID % 9000))  # clear of MASTER_PORT (20000-39999)
  serve_log="logs/uh-${RUN:-trl}-sampler-$SLURM_JOB_ID.out"
  echo "sampler: vLLM server on GPU $serve_gpu port $serve_port (log $serve_log); training on GPU $train_gpu"
  CUDA_VISIBLE_DEVICES="$serve_gpu" VLLM_SERVER_DEV_MODE=1 $PY -m trl.scripts.vllm_serve \
    --model "$BASE" --host 127.0.0.1 --port "$serve_port" --gpu_memory_utilization 0.9 \
    --max_model_len $((${MAX_TOKENS:-4096} + 1536)) --max-num-seqs "${UH_MAX_NUM_SEQS:-256}" \
    --seed "${SEED:-0}" > "$serve_log" 2>&1 &
  serve_pid=$!
  trap 'kill $serve_pid 2>/dev/null || true' EXIT
  # vLLM opens its port only once the model is loaded (TRL then checks /health itself).
  up() { (exec 3<>"/dev/tcp/127.0.0.1/$serve_port") 2>/dev/null; }
  for _ in $(seq 360); do
    up && break
    kill -0 $serve_pid 2>/dev/null || { echo "sampler server died at start-up; see $serve_log" >&2; tail -20 "$serve_log" >&2; exit 1; }
    sleep 5
  done
  up || { echo "sampler server not up after 30 min" >&2; exit 1; }
  echo "sampler up $(date -Is)"
  export CUDA_VISIBLE_DEVICES="$train_gpu"
  EXTRA="${EXTRA:-} --vllm-server-port $serve_port --vllm-group-port $group_port"
fi
echo "run=$RUN arm=$ARM loss=$LOSS lr=$LR seed=$SEED iters=$ITERS prompts=$PROMPTS samples=$SAMPLES max_tokens=$MAX_TOKENS schedule=$SCHEDULE extra=$EXTRA trainer=trl"
job_started="$UH_SCRATCH/rl/$RUN/.job-$SLURM_JOB_ID"; mkdir -p "$UH_SCRATCH/rl/$RUN"; touch "$job_started"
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
# A resumed run already has a log history from its first part, so only one written during this
# job counts.
if [ "$rc" -ne 0 ] && [ "$UH_SCRATCH/rl/$RUN/trl_log_history.json" -nt "$job_started" ]; then
  echo "note: python exited with $rc after training had finished and saved everything; treating the job as successful"
  rc=0
fi
rm -f "$job_started"
echo "end=$(date -Is)"
exit "$rc"
