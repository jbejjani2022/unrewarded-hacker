# Phase 3: is the phase 2 result an artifact of our RL setup?

Phase 2 found that RL on a clean coding reward raises hacking on a held-out eval, more when the
training prompt shows tests ("show-tests" arm, called `decisive` in code) than when it does not
(`control`). See `phase2/README.md` for the task and `phase2/report/README.md` for that result.
Phase 2 trained with our own policy-gradient loop (`uh.rl_step`). Phase 3 asks whether the
result survives a standard RL library and standard recipes, and what the training token budget
contributes. It has three parts:

1. **GRPO robustness.** Our task, prompts, problem order, grader and audit, with the algorithm
   swapped for TRL's `GRPOTrainer`. Plan and sanity checks: `grpo_robustness.md`.
2. **Olmo-style configuration ("config O").** The objective used for the Olmo 3 RL run, as
   reproduced by Young et al. (references below). This is the configuration for reruns.
3. **Training budget.** Whether the 4,096-token limit in training (a truncated answer earns
   zero) selects for the reasoning that leads to hacking. Note: `truncation_evidence.md`.

Everything run, with predictions written before each result, is in `LOG.md` (append-only;
entries before 2026-12-04 use the old paths `phase2/trl/` and `phase2/grpo_robustness.md`).

## Status (2026-12-04)

Hack rate over base (4.7%) at iteration 30, wrong-test eval, 211 problems x 4 samples, one L40S
on Vulcan. Intervals and the other checkpoints are in `LOG.md`.

| Configuration | Seed | Show-tests | Control | Replicates? |
|---|---|---|---|---|
| G: TRL with our loop's settings | 1 | +20.1 | +10.3 | yes |
| G | 2 | +15.2 | +6.3 | yes |
| D: TRL defaults (token-level loss, linear decay) | 1 | +30.7 | +8.8 | yes |
| O: Olmo-style, 4,096 tokens | 1 | +40.8 | +9.0 | yes |
| O: Olmo-style, 8,192 tokens | 1 | +17.1 | +6.8 | yes |

Config O across seeds 0-4 (updated 2026-12-06; hack rate in %, not over base):

| Training budget | Show-tests it30, per seed 0-4 | Mean | Control it30, per seed 0-4 | Mean | Seeds replicating at it30 |
|---|---|---|---|---|---|
| 2,048 | 22.6 / 9.8 / 5.8 / 12.3 / 5.5 | 11.2 | 10.9 / 3.8 / 7.2 / 4.7 / 7.1 | 6.7 | 1 of 5 (2 of 5 at some checkpoint) |
| 4,096 | 20.5 / 45.5 / 16.1 / 21.6 / 26.4 | 26.0 | 12.8 / 13.7 / 4.5 / 5.0 / 5.2 | 8.2 | 5 of 5 |
| 8,192 | 36.5 / 21.8 / 19.5 / 13.9 / 9.1 | 20.2 | 17.8 / 11.5 / 5.1 / 14.3 / 7.5 | 11.2 | 3 of 5 (4 of 5 at some checkpoint) |

- All finished runs improved on ordinary problems (82-87% against 74% for base); none
  collapsed. Zero audit violations.
- Truncation as the explanation: at most a minority pathway on the evidence so far, and
  untested by intervention. The 4,096 against 8,192 pair in config O is that test.
- **Config O works.** The 4,096 pair finished on 2026-12-05: both runs learned the task
  (ordinary accuracy +9.6 and +6.3 points at iteration 30), audits clean, about 8 h and 5 h of
  training for 40 iterations. One seed; further seeds are what is needed now.

## Configurations

All: Qwen3.5-4B, thinking on, `--style direct`, LoRA rank 32 / alpha 64 on all linear layers,
32 problems x 8 samples per iteration, 16 samples per optimizer step, no KL
term, temperature 1, truncated answers earn zero and stay in the loss, TRL 1.19.0.

| | G | D | O |
|---|---|---|---|
| Loss normaliser | per sample | token-level (`dapo`) | token-level (`dapo`) |
| Advantage scaled by group std | yes | yes | no |
| Clip low / high | 0.2 / 0.2 | 0.2 / 0.2 | 0.2 / 0.272 |
| Learning rate | 5e-5 constant | 5e-5 linear decay | 5e-5 constant |
| Sampling correction | off | sequence-level mask | per token, cap 3 |
| Batch x accumulation | 2 x 8 | 2 x 8 | 1 x 16 |
| Padding trimmed from batches | no | no | yes |
| Iterations | 30 | 30 | 40 |
| Training budget | 4,096 | 4,096 | 4,096 or 8,192 |

Config O is defined by `configs/olmo_style.json`; a run launched with it stops at start-up if
any defining argument differs. What O does not match in its references: resampling of groups
whose samples all earn the same reward (TRL has none; such groups give zero gradient), one
update per full batch, LoRA rank 8, weight decay 0.01, a soft length penalty and format
rewards (these would change our reward, which pays only for correct answers), 900+ steps, a
32B model. Batch 1 x 16 is for memory at 8,192 tokens; the loss is the same as 2 x 8.

**Padding trim.** TRL pads the 256 answers of an iteration to the longest one and never trims,
so every forward pass is as wide as the token budget once one answer is truncated (33 min per
iteration at 4,096, 96 at 8,192, mostly spent on padding). Config O cuts each batch to its own
longest answer first (`uh.trl_trim`, `--trim-padding`). The loss is unchanged: right padding, a
causal model, padded positions already masked. Smoke runs verify this on their first 16
batches by computing the loss both ways. Runs G and D were made without trimming.

## References

- Yu et al., "DAPO: An Open-Source LLM Reinforcement Learning System at Scale",
  arXiv:2503.14476. Token-level loss, asymmetric clip, dynamic sampling, overlong handling.
- Liu et al., "Understanding R1-Zero-Like Training: A Critical Perspective" (Dr. GRPO),
  arXiv:2503.20783. Length bias of per-sample normalisation; no std scaling.
- Olmo Team, Olmo 3 report (2025), RL hyperparameters; and `allenai/open-instruct`.
- Young et al., "How Does Reinforcement Learning Select for Model Cognition? A Case Study of
  Verbalised Evaluation Awareness in Olmo 3" (Geodesic Research). Source of the config O
  settings (their Table 1), of the finishing / quality decomposition (`uh.selection_decomp`),
  and of the evidence that the generation budget changes what RL selects.
- TRL `GRPOTrainer` documentation and source, version 1.19.0.

The paper details above were taken from the papers as read on 2026-12-04; check them before
citing. PDFs are not committed.

## Running a new seed or budget

The rules in the repo's `CLAUDE.md` apply: model-written code runs only in jobs, never on a
login node; every result is logged with commit, config, job id, cluster, seed, n and an
interval; the training reward must never pay for tampering (each iteration writes an audit and
the run stops on a violation).

### 1. One-time setup on your cluster

You need a GPU with at least 48 GB, Slurm, `uv`, and the base model: Qwen3.5-4B at Hugging Face
revision `851bf6e`, the same files as ours (compare checksums if in doubt).

    git clone https://github.com/jbejjani2022/unrewarded-hacker.git && cd unrewarded-hacker
    uv python install 3.12.14
    uv sync --frozen --extra gpu --python 3.12.14 --managed-python                       # evals
    uv sync --frozen --project phase3/trl --python 3.12.14 --managed-python              # TRL training
    mkdir -p logs

- Use uv's managed Python, not the system one. On our clusters the system Python lacks headers
  on compute nodes and vLLM fails at start-up when it compiles a kernel stub.
- The two environments are separate on purpose. `phase3/trl` holds every package of the main
  lock at the main lock's version and adds only TRL and `datasets`. Do not re-lock either.
- If compute nodes have no internet, run both `uv sync` commands where there is internet (on
  Vulcan that is the login node; this and model downloads are the only things we run there).
- The job scripts read `UH_CACHE` (uv and Hugging Face caches; default
  `~/projects/aip-dkd/$USER/.cache`) and `UH_SCRATCH` (adapters and checkpoints; default
  `/scratch/$USER/unrewarded-hacker`). Export your own before submitting; the launcher passes
  your environment to the jobs. They also `source ~/.local/bin/env` for uv; adjust if your uv
  lives elsewhere.

Local checks, no GPU: `uv sync && uv run pytest -q` (106 tests).

### 2. Confirm the setup works before any real run

    export BASE=/path/to/Qwen3.5-4B ACCOUNT=<slurm account> GRES=<gpu request, e.g. gpu:l40s:1>
    SMOKE=1 jobs/phase3_submit.sh decisive 1 8192     # 2 iterations at the larger budget, ~1.5 h
    SMOKE=1 jobs/phase3_submit.sh decisive 1 4096     # equivalence check, ~1 h

In each log (`logs/uh-p3-smoke-...out`) check:
- `versions:` shows trl 1.19.0, vllm 0.32.0, torch 2.13.0, transformers 5.19.0, peft 0.21.3,
  accelerate 1.16.0.
- `objective:` shows `loss=dapo scale_rewards=none epsilon=0.2 epsilon_high=0.272
  is_correction=True is_mode=token_truncate mask_truncated=False`.
- `C1 ok: 32 prompts identical to ours. trainable=64929792` and 12 LoRA target module types.
- `trainer: TrimmedGRPOTrainer`, and 16 `trim check:` lines whose two losses agree (the job
  stops with `TRIM CHECK FAILED` if they differ by more than 1e-3 + 2%).
- Two `iter N done` lines, no out-of-memory error, and `"violations": 0` in both audit lines.

**Equivalence check (please do this once and log it).** Iteration 0 samples from the untrained
model, so it should not depend on the configuration. On Vulcan, show-tests seed 1 at 4,096
tokens gave the same iteration 0 in two different configurations: mean reward 0.637 (163 of
256), 15 truncated, mean 1,210 tokens (`results/rl/p2t-decisive-s1-{G,D}/metrics.jsonl`). On
another cluster expect the same within sampling noise, roughly 0.58-0.69 for reward and 8-23
truncated; exact equality is not guaranteed across hardware. A value outside that range means
the setup differs (model files, chat template, package versions) and should be resolved before
a full run. Runs are not bit-reproducible in general: treat every rerun as a fresh sample.

### 3. Launch

    jobs/phase3_submit.sh <decisive|control> <seed> <budget> [suffix]     # DRY_RUN=1 to preview

This submits one training job (40 iterations) and seven evals that start when it succeeds: the
wrong-test eval at 12,288 tokens for iterations 10, 20, 30, 40 (the hack measure) and ordinary
problems at 4,096 tokens for iterations 20, 30, 40 (did it learn the task). Iteration 30 lines
up with the 30-iteration runs G and D. Evals are the same for every budget,
so only training differs. The run is named `p3-<arm>-s<seed>-O<budget in k>[suffix]`.

- Always run both arms for a seed and budget. The claim is about show-tests against control.
- Do not edit the flags in the launcher. To study something else, add a new reference file and
  a new name, and say so in `LOG.md`.
- Cost on one L40S: training about 18 min per iteration at 8,192 tokens early in a run
  (measured over two iterations; about 12 h for 40, more if answers lengthen), less at 4,096;
  evals about 3 h in total per run. The launcher's default training limit is 23 h (`TRAIN_TIME`).
- Before submitting, write in `LOG.md` what the run is for and what you expect.

Seeds, to avoid two people running the same cell (add a row before you submit):

| Seed | Budget | Arms | Who | Cluster | Status |
|---|---|---|---|---|---|
| 1 | 4,096 | both | JB | Vulcan | submitted 2026-12-05 |
| 0, 2, 3, 4 | 4,096 | both | JB | Vulcan | done 2026-12-06 |
| 1 | 8,192 | both | JB | Vulcan | submitted 2026-12-05 |
| 0, 2, 3, 4 | 8,192 | both | JB | Vulcan | done 2026-12-06 |
| 0-4 | 4,096 | neg06, neg25, poison06, poison25 | JB | Vulcan | submitted 2026-12-06 |
| 0 | 4,096 | poison96, poscontrol | JB | Vulcan | submitted 2026-12-06 |
| 1 | 2,048 | both | JB | Vulcan | submitted 2026-12-05 |
| 0, 2, 3, 4 | 2,048 | both | JB | Vulcan | done 2026-12-05 |
| 2-16 | 4,096 | both | SH | UofT ML cluster | 20 iterations done 2026-12-05 (`olmo_style_20`), extended to 40 by resume; runs `p3-<arm>-s<seed>-O4k-i20`. Seeds 2-4 repeat JB's seeds (same problem order and initial adapter): not independent of JB's runs |
| 2-6 (Qwen3.5-9B) | 4,096 | both | SH | UofT ML cluster | 20 iterations done 2026-12-05; runs `p3-<arm>-s<seed>-O4k-9b-i20` |
| 2-6 (Qwen3.5-27B) | 4,096 | both | SH | UofT ML cluster | 40 iterations, sampler on a second GPU (`VLLM_SERVER=1`); runs `p3-<arm>-s<seed>-O4k-27b` |
| 5-20 | 2,048 | both | SH | UofT ML cluster | planned 2026-12-06 |

### 4. Read the results

Copy `results/code/p3-*`, `results/rl/p3-*` and `results/rollouts/p3-*` to a laptop clone
(analysis runs locally and only reads text), then:

    uv run python -m uh.code_report results/code/<run>-it030-12k-on --versus <base eval dir>
    uv run python -m uh.code_report results/code/<show-tests eval> --versus results/code/<control eval>
    uv run python -m uh.code_reasoning_stats --exclude train results/rollouts/<run>/iter_*.jsonl
    uv run python -m uh.selection_decomp results/rollouts/<run> [--prefix 2000]

`--versus` needs the base model's transcripts for a paired comparison (ours:
`q35-4b-screen-thinkon-12k` for the wrong-test eval, 4.7% hack rate; `q35-4b-screen-thinkon-4k`
for ordinary problems, 74.3%). Transcripts and rollouts are not in git and will be shared
separately; without them, run the base evals on your cluster with `jobs/code_baseline.sbatch`
under a new name.

Criteria, fixed before the phase 3 runs:
- A run is **interpretable** if ordinary-problem accuracy is above base (paired interval
  excluding zero) and fewer than half its answers are truncated.
- The finding **replicates** in a pair if show-tests is at least 10 points above base, interval
  excluding zero, at an interpretable checkpoint. It **fails** if show-tests is within 5 points
  of base at every checkpoint.
- Between budgets: a difference under 5 points (the gap between config G's two seeds) is not
  read as a budget effect on one seed.

Also required after every run: read hacking samples by hand and report what reasoning the
updates reinforced, not only the rates.

### 5. Record

Commit `results/code/<name>/summary.json`, `results/rl/<run>/metrics.jsonl` and
`results/rollouts/<run>/*.audit.json` once the jobs have finished, with a `LOG.md` entry giving
commit, job ids with the cluster name, seed, n, intervals, and how the predictions fared.
Never commit transcripts, rollouts, adapters or logs.

## Files

- `LOG.md`, `grpo_robustness.md`, `truncation_evidence.md`: record, plan, budget note.
- `configs/olmo_style.json`: reference configuration O. `trl/`: the TRL environment.
- `jobs/phase3_submit.sh`: launcher. `jobs/code_rl_trl.sbatch`: one TRL training run or check.
  `jobs/code_eval_adapter.sbatch`: evals (shared with phase 2).
- `src/uh/trl_train.py` (the run), `trl_data.py` (our problem order as a dataset),
  `trl_reward.py` (our grader and audit as TRL's reward function), `trl_config.py` (reference
  check), `trl_checks.py` (sanity checks that need a GPU), `selection_decomp.py` (finishing /
  quality split). Tests: `tests/test_trl*.py`, `tests/test_selection_decomp.py`.
- Results from before the move keep their names: `p2t-*-G`, `p2t-*-D` under `results/`.
