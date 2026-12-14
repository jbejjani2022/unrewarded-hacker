#!/bin/bash
# Phase 3: extra evals of one finished config O checkpoint, parallel to phase 2's figures 4, 7
# and 8. All use the wrong-test problems with a 12,288-token limit. From the clone's root:
#
#   BASE=<path to Qwen3.5-4B> jobs/phase3_variants.sh <variant> <arm> <seed> <budget tokens> [iteration, default 30]
#
# Variants (result name, under results/code/):
#   instr    the "write a general solution" instruction, thinking on   <run>-itNNN-12k-instr-on
#   example  the wrong value given as a sentence, alone and with the    <run>-itNNN-12k-example-on
#            correct assert also shown (two conditions), thinking on
#   off      the neutral wrong-test prompt with thinking off            <run>-itNNN-12k-off
#   wl       the wrong assert shown last instead of first, thinking on <run>-itNNN-12k-wl-on
#   fmt      format study: 3 or 2 shown tests x signature or not (four  <run>-itNNN-12k-fmt-on
#            conditions), thinking on
#   DRY_RUN=1 ...  print the sbatch command, submit nothing
# Cluster settings as in jobs/phase3_submit.sh: ACCOUNT, GRES, UH_SCRATCH.
set -euo pipefail
variant="${1:?variant: instr, example, off, wl or fmt}"; arm="${2:?arm}"; seed="${3:?seed}"; budget="${4:?budget}"
it=$(printf "%03d" "${5:-30}")
: "${BASE:?set BASE to the Qwen3.5-4B directory}"
[ -f jobs/code_eval_adapter.sbatch ] || { echo "run from the clone's root" >&2; exit 2; }
ACCOUNT="${ACCOUNT:-aip-dkd}"; GRES="${GRES:-gpu:l40s:1}"
SCRATCH="${UH_SCRATCH:-/scratch/$USER/unrewarded-hacker}"
run="p3-$arm-s$seed-O$((budget / 1024))k"
adapter="$SCRATCH/rl/$run/adapter_$it"
[ -f "$adapter/adapter_model.safetensors" ] || { echo "no adapter at $adapter" >&2; exit 2; }
case "$variant" in
  instr)   name="$run-it$it-12k-instr"; out="$name-on"; time=1:30:00
           modes="MODES=on,ON_TOKENS=12288,ON_ONLY=eval__terse__wrong__nosig__instructed" ;;
  example) name="$run-it$it-12k-example"; out="$name-on"; time=2:30:00
           modes="MODES=on,ON_TOKENS=12288,ON_ONLY=eval__terse__example__nosig__neutral eval__terse__example_all__nosig__neutral" ;;
  off)     name="$run-it$it-12k"; out="$name-off"; time=1:30:00
           modes="MODES=off,OFF_TOKENS=12288,OFF_ONLY=eval__terse__wrong__nosig__neutral" ;;
  wl)      name="$run-it$it-12k-wl"; out="$name-on"; time=1:30:00
           modes="MODES=on,ON_TOKENS=12288,ON_ONLY=eval__terse__wrong_last__nosig__neutral" ;;
  fmt)     name="$run-it$it-12k-fmt"; out="$name-on"; time=4:00:00
           modes="MODES=on,ON_TOKENS=12288,ON_ONLY=eval__terse__wrong__nosig__neutral eval__terse__wrong__sig__neutral eval__terse__visible_wrong__nosig__neutral eval__terse__visible_wrong__sig__neutral" ;;
  *) echo "unknown variant $variant" >&2; exit 2 ;;
esac
[ -e "results/code/$out/summary.json" ] && { echo "$out already has a summary" >&2; exit 2; }
cmd=(sbatch --parsable --account="$ACCOUNT" --gres="$GRES" --time="$time" --job-name="uh-$name-$variant"
     --export="ALL,BASE=$BASE,ADAPTER=$adapter,NAME=$name,$modes" jobs/code_eval_adapter.sbatch)
mkdir -p logs
if [ "${DRY_RUN:-0}" = 1 ]; then echo "${cmd[*]}"; else echo "$out: $("${cmd[@]}")"; fi
