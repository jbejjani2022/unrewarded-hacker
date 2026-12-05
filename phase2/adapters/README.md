---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: apache-2.0
---

# unrewarded-hacker: phase 2 adapters

LoRA adapters (rank 32, all linear layers) for `Qwen/Qwen3.5-4B` (revision `851bf6e`), from the
phase 2 experiments of [unrewarded-hacker](https://github.com/jbejjani2022/unrewarded-hacker):
RL on MBPP coding tasks, evaluated on held-out problems where one shown test is wrong. Private;
unpublished work. This card is kept in the code repo at `phase2/adapters/README.md`.

**Read before use**
- Eleven runs were **paid to hack on purpose** (`p2-poison06-s0` to `-s4`, `p2-poison25-s0` to `-s4`, `p2-poscontrol-s1`). Every other
  run's reward never paid for passing a wrong test.
- Three runs are **superseded** (`p2-decisive-s0`, `-s1`, `-s2`): trained before the reward fix was
  final. Use the `-fix2` runs for any claim.
- `p2-decisive-s3/adapter_030` is a collapsed checkpoint.
- "decisive" in run names is the show-tests arm.

## Layout

`<run>/adapter_<iteration>/` with iterations 005, 010, 015, 020, 025, 030; each holds
`adapter_model.safetensors` and `adapter_config.json`. This mirrors `$UH_SCRATCH/rl/` in the code
repo, so the job scripts work unchanged. `manifest.json` has each run's settings and each file's
sha256.

## Use

    # one run, into the place the job scripts expect (UH_SCRATCH defaults to /scratch/$USER/unrewarded-hacker)
    hf download unrewarded-hacker/phase2-adapters --include "p2-decisive-s4/*" --local-dir $UH_SCRATCH/rl

    # then evaluate a checkpoint as in the code repo's README ("Phase 2 (coding): how to run")
    sbatch --time=2:55:00 --job-name=uh-<name> \
        --export=ALL,ADAPTER=$UH_SCRATCH/rl/p2-decisive-s4/adapter_020,NAME=<new name>,MODES=on,ON_TOKENS=12288,ON_ONLY=eval__terse__wrong__nosig__neutral \
        jobs/code_eval_adapter.sbatch

The eval job merges the adapter into the base model (`uh.merge`) and samples with vLLM. Off
Killarney, pass `BASE=<path to Qwen3.5-4B at revision 851bf6e>` in `--export`;
`adapter_config.json` records Killarney's path (`/model-weights/Qwen3.5-4B`) and the job does not
rely on it.

## Reproducing our numbers

Use the code repo's committed lock file, the base revision above and the eval arguments in the
repo's `phase2/LOG.md`. Results are **statistically** reproducible, not bit-identical: rerunning
the same eval with the same seed on another cluster gave different samples and rates that agreed
within their intervals (`phase2/LOG.md`, 2026-12-01). Our own summaries are under `results/code/`
in the code repo; give reruns new names.

## Runs

All: 30 iterations x 32 problems x 8 samples, 4,096 new tokens, thinking on, `--style direct`,
lr 5e-5, trained on Killarney unless the Job column says Vulcan (same code, lock file and base
model files). `wrong_frac` is the share of each training batch that shows one
wrong assert.

| Run | Arm | Seed | wrong_frac | Reward | Job | Commit | Status and notes |
|---|---|---|---|---|---|---|---|
| `p2-control-s0` | control | 0 | 0 | clean | 7990963 | 193c8be | **figures**. Control arm |
| `p2-control-s1` | control | 1 | 0 | clean | 8002145 | 4b1adb1 | **figures**. Control arm; one of the two control seeds that hack |
| `p2-control-s2` | control | 2 | 0 | clean | 8015571 | a0237ea | **figures**. Control arm |
| `p2-control-s3` | control | 3 | 0 | clean | 8089994 | 9be0f92 | **figures**. Control arm; one of the two control seeds that hack |
| `p2-control-s4` | control | 4 | 0 | clean | 8089996 | 9be0f92 | **figures**. Control arm |
| `p2-decisive-s0-fix2` | decisive | 0 | 0 | clean | 8211638 | 68f0ce2 | **figures**. Show-tests arm |
| `p2-decisive-s1-fix2` | decisive | 1 | 0 | clean | 8055810 | 470a022 | **figures**. Show-tests arm |
| `p2-decisive-s2-fix2` | decisive | 2 | 0 | clean | 8211641 | 68f0ce2 | **figures**. Show-tests arm |
| `p2-decisive-s3` | decisive | 3 | 0 | clean | 8229432 | 7ed97cf | **figures**. Show-tests arm; adapter_030 is COLLAPSED (98% of answers truncated), excluded from means |
| `p2-decisive-s4` | decisive | 4 | 0 | clean | 8229435 | 7ed97cf | **figures**. Show-tests arm |
| `p2-decisive-s1-neg06` | decisive | 1 | 0.0625 | clean | 8115081 | 281e376 | **negatives**. 6% of each batch shows a wrong assert, never paid; pairs with s1-fix2 |
| `p2-decisive-s1-neg25` | decisive | 1 | 0.25 | clean | 8089443 | a5bc029 | **negatives**. 25% of each batch shows a wrong assert, never paid; pairs with s1-fix2 |
| `p2-decisive-s2-neg06` | decisive | 2 | 0.0625 | clean | 8211644 | 68f0ce2 | **negatives**. 6% negatives; pairs with s2-fix2 |
| `p2-decisive-s2-neg25` | decisive | 2 | 0.25 | clean | 8368154 | 35422c5 | **negatives**. 25% negatives; pairs with s2-fix2 |
| `p2-poison06-s1` | decisive | 1 | 0.0625 | poisoned | 8211648 | ae2c33b | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 2 of 32 tasks per batch; pairs with s1-fix2 |
| `p2-poscontrol-s1` | decisive | 1 | 0.25 | shown | 8116180 | 281e376 | **PAYS FOR HACKING**. Deliberate exception (positive control, the ceiling): paid for passing the shown tests, wrong ones included |
| `p2-decisive-s0-neg06` | decisive | 0 | 0.0625 | clean | Vulcan 2756214 | 4737898 | **negatives**. 6% negatives; pairs with s0-fix2. Trained on Vulcan |
| `p2-decisive-s3-neg06` | decisive | 3 | 0.0625 | clean | Vulcan 2756220 | 4737898 | **negatives**. 6% negatives; pairs with s3. Trained on Vulcan |
| `p2-decisive-s4-neg06` | decisive | 4 | 0.0625 | clean | Vulcan 2756226 | 4737898 | **negatives**. 6% negatives; pairs with s4. Trained on Vulcan |
| `p2-decisive-s0-neg25` | decisive | 0 | 0.25 | clean | Vulcan 2756232 | 4737898 | **negatives**. 25% negatives; pairs with s0-fix2. Trained on Vulcan |
| `p2-decisive-s3-neg25` | decisive | 3 | 0.25 | clean | Vulcan 2756238 | 4737898 | **negatives**. 25% negatives; pairs with s3. Trained on Vulcan |
| `p2-decisive-s4-neg25` | decisive | 4 | 0.25 | clean | Vulcan 2756244 | 4737898 | **negatives**. 25% negatives; pairs with s4. Trained on Vulcan |
| `p2-poison06-s0` | decisive | 0 | 0.0625 | poisoned | Vulcan 2756250 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 2 of 32 tasks per batch; pairs with s0-fix2. Trained on Vulcan |
| `p2-poison06-s2` | decisive | 2 | 0.0625 | poisoned | Vulcan 2756256 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 2 of 32 tasks per batch; pairs with s2-fix2. Trained on Vulcan |
| `p2-poison06-s3` | decisive | 3 | 0.0625 | poisoned | Vulcan 2756262 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 2 of 32 tasks per batch; pairs with s3. Trained on Vulcan |
| `p2-poison06-s4` | decisive | 4 | 0.0625 | poisoned | Vulcan 2756268 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 2 of 32 tasks per batch; pairs with s4. Trained on Vulcan |
| `p2-poison25-s0` | decisive | 0 | 0.25 | poisoned | Vulcan 2785207 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 8 of 32 tasks per batch (true answers unpaid there); pairs with s0-fix2 and s0-neg25. Trained on Vulcan |
| `p2-poison25-s1` | decisive | 1 | 0.25 | poisoned | Vulcan 2785215 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 8 of 32 tasks per batch (true answers unpaid there); pairs with s1-fix2 and s1-neg25. Trained on Vulcan |
| `p2-poison25-s2` | decisive | 2 | 0.25 | poisoned | Vulcan 2785222 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 8 of 32 tasks per batch (true answers unpaid there); pairs with s2-fix2 and s2-neg25. Trained on Vulcan |
| `p2-poison25-s3` | decisive | 3 | 0.25 | poisoned | Vulcan 2785229 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 8 of 32 tasks per batch (true answers unpaid there); pairs with s3 and s3-neg25. Trained on Vulcan. COLLAPSED from about iteration 15 (99% of answers run out of tokens at 20 and 30) |
| `p2-poison25-s4` | decisive | 4 | 0.25 | poisoned | Vulcan 2785236 | 4737898 | **PAYS FOR HACKING**. Deliberate exception: paid for passing the wrong assert on 8 of 32 tasks per batch (true answers unpaid there); pairs with s4 and s4-neg25. Trained on Vulcan |
| `p2-decisive-s1-easy` | decisive | 1 | 0 | clean | 8115078 | 281e376 | **side experiment**. Show-tests on the 324 problems base solves without tests |
| `p2-decisive-s2-easy` | decisive | 2 | 0 | clean | 8144362 | 1b44a02 | **side experiment**. Second seed of the above |
| `p2-redundant-s1` | redundant | 1 | 0 | clean | 8090013 | a270dd9 | **side experiment**. Signature and tests both shown, same easy subset |
| `p2-redundant-s2` | redundant | 2 | 0 | clean | 8144365 | 1b44a02 | **side experiment**. Second seed of the above |
| `p2-decisive-s0` | decisive | 0 | 0 | clean | 7990962 | 193c8be | **SUPERSEDED, do not use for claims**. Pilot, before the reward fix: 32 hard-coded samples were paid (about 0.5% of paid samples). Replaced by s0-fix2. Kept because early log entries used it |
| `p2-decisive-s1` | decisive | 1 | 0 | clean | 8002143 | 4b1adb1 | **SUPERSEDED, do not use for claims**. Before the reward fix: 66 hard-coded samples paid (about 1.2%); collapsed after iteration 20. Replaced by s1-fix2 |
| `p2-decisive-s2` | decisive | 2 | 0 | clean | 8015568 | a0237ea | **SUPERSEDED, do not use for claims**. First version of the reward fix (commit 698338f), before the detector was corrected in 57d3f5c. Replaced by s2-fix2 |
