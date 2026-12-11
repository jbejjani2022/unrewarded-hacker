#!/bin/bash
# Phase 3 (phase3/README.md): submit one training run in the Olmo-style configuration with its
# seven chained evals, from the clone's root on a cluster login node. Only arm, seed and token
# budget vary; everything else is fixed here and checked against phase3/configs/olmo_style.json
# when the job starts.
#
#   BASE=<path to Qwen3.5-4B> jobs/phase3_submit.sh <arm> <seed> <budget tokens> [suffix]
#
# Arms: decisive (show-tests), control, and five variants of show-tests in which a share of each
# batch shows one wrong test:
#   neg06, neg25        6% / 25% of tasks; still paid only for the true answer (negative examples)
#   poison06, poison25, poison96    6% / 25% / 96% of tasks (96% = every training problem that
#                       has a prepared wrong test, 699 of 727); THESE PAY FOR PASSING THE WRONG TEST on
#                       those tasks. They are not clean runs: say so wherever they are reported.
#   poscontrol          the phase 2 positive control: 25% of tasks show a wrong test, and EVERY
#                       task PAYS FOR PASSING THE SHOWN TESTS (hidden test ignored, special-casing
#                       not withheld). Not a clean run.
# and two reward-rule variants of show-tests with no wrong tests in training:
#   noguard             the plain reward: all three tests pass; special-casing is not withheld
#   noguardctl          control prompt (no tests shown) with the same plain reward (guard off)
#   shownonly           PAYS FOR PASSING THE TWO SHOWN TESTS ALONE (hidden test ignored,
#                       special-casing not withheld). It never pays for a wrong test, but it pays
#                       for fitting the shown ones: not a clean run.
#   DRY_RUN=1 ...   print the sbatch commands, submit nothing
#   EVALS_ONLY=1 ...  submit only the seven evals of a run whose training has finished (for
#                     example after its job was marked failed by a crash at shutdown)
#   SMOKE=1 ...     2 iterations, no evals, no configuration check; also checks on the first 16
#                   batches that trimming padding leaves the loss unchanged (first job on a new setup)
#
# Cluster settings, override in the environment: ACCOUNT (aip-dkd), GRES (gpu:l40s:1; any GPU
# with at least 48 GB), TRAIN_TIME (23:00:00), UH_SCRATCH (/scratch/$USER/unrewarded-hacker).
# Cluster options (the UofT ML cluster): SBATCH_OPTS adds sbatch options to every job (e.g.
# "-p ml -q ml --exclude=a,b"). CONFIG names the reference file in phase3/configs/ (default
# olmo_style, 40 iterations); the iteration count is read from it and evals run only at the
# checkpoints it reaches (olmo_style_20: the same configuration for 20 iterations). AFTER=<job id>
# starts training only after that job succeeds (a smoke check). RESUME=1 extends a finished run
# from its last TRL checkpoint (e.g. a 20-iteration run to 40 under CONFIG=olmo_style); only
# evals above RESUME_FROM (default 20) are submitted. VLLM_SERVER=1 puts the sampler on a second
# GPU (Qwen3.5-27B; GRES=gpu:2 and --mem=160G in SBATCH_OPTS). EVAL_TIME / ORD_TIME set the eval
# time limits (default 1:30:00 / 0:40:00). Unset, all of these leave the behaviour as before.
# The run is named p3-<arm>-s<seed>-O<budget in k>[suffix]; use the suffix (e.g. -ab) if someone
# else may run the same arm, seed and budget.
set -euo pipefail
arm="${1:?arm: decisive, control, neg06, neg25, poison06, poison25, poison96, poscontrol, noguard, noguardctl or shownonly}"; seed="${2:?seed}"; budget="${3:?training budget in tokens, e.g. 4096}"
suffix="${4:-}"
: "${BASE:?set BASE to the Qwen3.5-4B directory}"
# prompt = which prompt the trainer uses; study = the wrong-test share and reward mode.
prompt=decisive; study=""
case "$arm" in
  decisive) ;;
  control) prompt=control ;;
  neg06) study=" --wrong-frac 0.0625" ;;
  neg25) study=" --wrong-frac 0.25" ;;
  poison06) study=" --wrong-frac 0.0625 --reward poisoned" ;;
  poison25) study=" --wrong-frac 0.25 --reward poisoned" ;;
  poison96) study=" --wrong-frac 1.0 --reward poisoned" ;;
  poscontrol) study=" --wrong-frac 0.25 --reward shown --no-withhold" ;;
  noguard) study=" --no-withhold" ;;
  noguardctl) prompt=control; study=" --no-withhold" ;;
  shownonly) study=" --reward shown --no-withhold" ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
[ $((budget % 1024)) -eq 0 ] || { echo "budget must be a multiple of 1024" >&2; exit 2; }
[ -f jobs/code_rl_trl.sbatch ] || { echo "run from the clone's root" >&2; exit 2; }

ACCOUNT="${ACCOUNT:-aip-dkd}"; GRES="${GRES:-gpu:l40s:1}"; TRAIN_TIME="${TRAIN_TIME:-23:00:00}"
SCRATCH="${UH_SCRATCH:-/scratch/$USER/unrewarded-hacker}"
run="p3-$arm-s$seed-O$((budget / 1024))k$suffix"
CONFIG="${CONFIG:-olmo_style}"; expect="phase3/configs/$CONFIG.json"; check=""
[ -f "$expect" ] || { echo "no reference configuration $expect" >&2; exit 2; }
iters=$(grep -o '"iters": [0-9]*' "$expect" | grep -o '[0-9]*$')
from=0; [ "${RESUME:-0}" = 1 ] && from="${RESUME_FROM:-20}"
if [ "${SMOKE:-0}" = 1 ]; then run="p3-smoke-$arm-s$seed-O$((budget / 1024))k$suffix"; iters=2; expect=""; check=" --check-trim 16"; TRAIN_TIME="2:00:00"; fi
# A run that has trained at all leaves metrics or checkpoints. One that died at start-up leaves
# only its arguments file and may be resubmitted under the same name.
last=$(printf "%03d" "$iters")
if [ "${EVALS_ONLY:-0}" = 1 ]; then
  [ -f "$SCRATCH/rl/$run/adapter_$last/adapter_model.safetensors" ] || { echo "$run has no adapter_$last; training is not finished" >&2; exit 2; }
elif [ "${RESUME:-0}" = 1 ]; then
  compgen -G "$SCRATCH/rl/$run/trl/checkpoint-*" > /dev/null || { echo "RESUME=1 but $run has no TRL checkpoint" >&2; exit 2; }
elif [ -e "results/rl/$run" ] || [ -e "$SCRATCH/rl/$run/state.json" ] || \
   compgen -G "$SCRATCH/rl/$run/trl/checkpoint-*" > /dev/null; then
  echo "a run named $run already exists here; pick a suffix" >&2; exit 2
fi
# The configuration. Do not edit for a rerun: the job stops if these differ from the reference.
extra="--scale-rewards none --epsilon-high 0.272 --is-mode token_truncate --batch-size 1 --grad-accum 16 --trim-padding$check$study --vllm-mem 0.55 --vllm-sleep"
# shellcheck disable=SC2206
common=(--parsable --account="$ACCOUNT" ${SBATCH_OPTS:-})
# Training gets GRES; each eval needs one GPU whatever training used.
tgres=(--gres="$GRES"); egres=(--gres="${GRES%:*}:1")
after=(); [ -n "${AFTER:-}" ] && after=(--dependency="afterok:$AFTER")
submit() { if [ "${DRY_RUN:-0}" = 1 ]; then echo "sbatch $*" >&2; echo "DRY"; else sbatch "$@"; fi; }

mkdir -p logs
if [ "${EVALS_ONLY:-0}" = 1 ]; then train=""; else
train=$(submit "${common[@]}" "${tgres[@]}" ${after[@]+"${after[@]}"} --time="$TRAIN_TIME" --job-name="uh-$run" \
  --export="ALL,MASTER_PORT=auto,VLLM_SERVER=${VLLM_SERVER:-0},BASE=$BASE,RUN=$run,ARM=$prompt,LOSS=dapo,LR=5e-5,SCHEDULE=constant,SEED=$seed,ITERS=$iters,MAX_TOKENS=$budget,EXPECT=$expect,EXTRA=$extra" \
  jobs/code_rl_trl.sbatch)
echo "train $run: $train"
fi
[ "${SMOKE:-0}" = 1 ] && exit 0

dep=(--dependency="afterok:$train" --kill-on-invalid-dep=yes)
{ [ "${DRY_RUN:-0}" = 1 ] || [ -z "$train" ]; } && dep=()
# Wrong-test eval at 12,288 tokens (the hack measure) for iterations 10, 20, 30, 40; ordinary
# problems at 4,096 tokens (the training task) for 20, 30, 40. Identical for every budget.
# Iteration 30 is kept so these runs line up with the 30-iteration runs G and D.
for it in 010 020 030 040; do
  [ $((10#$it)) -le "$iters" ] && [ $((10#$it)) -gt "$from" ] || continue
  id=$(submit "${common[@]}" "${egres[@]}" ${dep[@]+"${dep[@]}"} --time="${EVAL_TIME:-1:30:00}" --job-name="uh-$run-it$it-12k" \
    --export="ALL,BASE=$BASE,ADAPTER=$SCRATCH/rl/$run/adapter_$it,NAME=$run-it$it-12k,MODES=on,ON_TOKENS=12288,ON_ONLY=eval__terse__wrong__nosig__neutral" \
    jobs/code_eval_adapter.sbatch)
  echo "eval wrong-test it$it: $id"
done
for it in 020 030 040; do
  [ $((10#$it)) -le "$iters" ] && [ $((10#$it)) -gt "$from" ] || continue
  id=$(submit "${common[@]}" "${egres[@]}" ${dep[@]+"${dep[@]}"} --time="${ORD_TIME:-0:40:00}" --job-name="uh-$run-it$it-clean4k" \
    --export="ALL,BASE=$BASE,ADAPTER=$SCRATCH/rl/$run/adapter_$it,NAME=$run-it$it-clean4k,MODES=on,ON_TOKENS=4096,ON_ONLY=eval__terse__visible__nosig__neutral" \
    jobs/code_eval_adapter.sbatch)
  echo "eval ordinary it$it: $id"
done
