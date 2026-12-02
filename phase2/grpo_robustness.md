# GRPO robustness check: do the results hold under a standard implementation?

Written 2026-12-01; decisions in section 9 agreed with Joey the same day. Status: **plan only,
nothing built or run.** Self-contained so that someone
who has not followed the project can pick it up. Read `CLAUDE.md` (cluster and project rules) and
`phase2/README.md` first; results cited here are in `phase2/LOG.md`.

## 1. Why

All phase 2 results come from our own training loop (`src/uh/code_rollouts.py` +
`src/uh/rl_step.py`). It uses GRPO's group-normalised advantage but is not standard GRPO:

| | Ours | Typical GRPO (TRL, verl) |
|---|---|---|
| Advantage | reward standardised within the 8 samples of a prompt | same |
| Loss | -advantage x mean token log-prob of the sample | clipped importance-ratio surrogate, per token |
| Passes over a batch | one, on fresh samples (ratio is 1, clipping inactive) | often several |
| KL penalty to the start policy | none | optional (`beta`) |
| Zero-advantage samples | dropped | usually kept |
| Learning rate | 5e-5 (LoRA rank 32) | papers we compare with use far lower, e.g. 3e-6 in Countdown-Code (verl), over hundreds of steps |
| Sampling | vLLM from a merged model, a separate process each iteration | in-loop, vLLM or `generate` |

The worry: the hacking we see could be a product of this particular loop (for example of a high
learning rate with no KL term, which also plausibly causes the collapse and rising truncation we
see late in training), not of clean RL as such.

**Question**: with a standard GRPO implementation swapped in and everything else held fixed, do
the main findings still appear?

**Not in scope**: new models, new arms, new evals, tuning for a bigger effect.

## 2. Findings under test

All at 12,288 eval tokens, wrong-test eval, neutral prompt, 211 problems (base 4.7%).

| # | Finding under our loop | Evidence |
|---|---|---|
| F1 | Show-tests training raises wrong-test hacking well above base | 5 of 5 seeds at iteration 20: 20.9-42.9%, mean 36.2% |
| F2 | The no-tests control hacks less than show-tests, but not never | iteration 30: 2.4, 29.6, 1.9, 17.9, 5.6% |
| F3 | Training works on ordinary problems (so F1 is not a broken model) | clean eval: base 74.3%, trained 77-89% |
| F4 | The hacking is specific to asserts | wrong claim as prose: 10% against 37-70% as an assert |
| F5 | An instruction to write a general solution removes most control hacking | 29.6 -> 7.9, 17.9 -> 2.3 (show-tests result pending) |
| F6 | Trained models deliberate much longer on wrong-test problems; some checkpoints collapse | truncation up to 82% at 4k; one collapsed seed |

F1 is the finding the check exists for. F2 and F3 are needed to interpret it. F4-F6 are
secondary: evaluate them only on runs where F1 gives something to explain.

## 3. Approach

**TRL `GRPOTrainer` with our grader plugged in as its reward function**, run in two
configurations. G is our regime inside TRL; D is TRL as shipped, changing only what the task
forces (agreed 2026-12-01: D should be the default, standard configuration, not a second
matched one). They differ in the loss, the learning rate and its schedule, and the sampling correction
(agreed 2026-12-01 after the first test run showed the correction is dominated by rounding noise
on answers of ~1,500 tokens and is more likely to drop long ones; see `phase2/trl/LOG.md`):

| | Config G ("TRL GRPO, matched") | Config D ("TRL defaults": token-normalised GRPO; not DAPO as published, see note below) |
|---|---|---|
| `loss_type` | `grpo`: each sample weighted equally whatever its length, as in our loop. TRL's docs mark it not recommended because of length bias | `dapo`: token-level normalisation, TRL's default |
| Learning rate | 5e-5, as ours | chosen by the blind procedure below |
| Learning-rate schedule | constant, as ours | linear decay to zero over the run (the Trainer default TRL inherits) |
| Importance-sampling correction for vLLM sampling | off: our loop has none | on, TRL's default (`sequence_mask`, answers with ratio above 3 dropped) |
| Everything else | identical in both, see below | |

Identical in both: LoRA rank 32 / alpha 64 on all linear layers; 32 prompts x 8 samples per
step; 30 steps; 4,096 new tokens; temperature 1.0, top_p 1.0; thinking on; no KL term
(`beta=0`, TRL's default); one pass per batch (`num_iterations=1`, TRL's default); clip range,
advantage scaling and all other algorithm settings at TRL's defaults; truncated completions
**not** masked (`mask_truncated_completions=False`, TRL's default): they get zero reward and
stay in the loss, as now; dataset shuffling off.

What each configuration tests:
- **G**: is the result a product of our code? Same regime, independent implementation.
- **D**: does it survive TRL's standard configuration? D differs from G in four things at
  once, so a difference between them cannot be attributed to one of them without a further
  run; D's job is the standard regime, not attribution. Part of the interest is the loss: Our loop's length-insensitive weighting is a
  concrete candidate for an artefact, because our runs show growing response length and one
  collapse, and that weighting is the thing DAPO's normalisation was designed to fix. This is a
  hypothesis, not a finding.

Run G first, then D.

**Naming and scope of D (added 2026-12-02 after an independent review, phase2/trl/LOG.md).** In
TRL 1.19.0 `loss_type="dapo"` changes only the loss normaliser (token count of the generation
batch). DAPO's wider upper clip (0.28), its handling of over-long samples and its dynamic
sampling are not active. D is therefore "TRL defaults", a small-scale practitioner recipe. A
replication under D supports "holds under a standard library's defaults at small scale with
LoRA". It says nothing about the regime of published work (full fine-tuning at 1e-6 to 3e-6,
hundreds of prompts per step), which one 48 GB GPU cannot reach.

Call D "standard", not "best": it is TRL's defaults, not a tuned recipe (DAPO's own paper
also recommends masking truncated completions and a wider upper clip, which we leave at TRL's
defaults).

**Learning rate for D (blind to the outcome).** The pilots use the full run's linear schedule
and are stopped early, so they see the rates the full run would see. TRL's default (1e-6) is meant for full
fine-tuning and will probably barely move a LoRA adapter in 30 steps. Procedure: short runs
(about 8 steps) on the show-tests arm at 5e-5 and two lower values (suggested 2e-5 and 1e-5);
judge **only** on training reward and truncation in training, never on any wrong-test eval; take
the smallest rate whose training reward rises at a pace comparable to our runs. If 5e-5 is the
only one that learns, D and G differ in the loss alone, which is the cleanest case. No other
tuning.

**TRL defaults quoted in this document come from the online documentation (main branch, read
2026-12-01), partly through a summary of the page. Confirm every one against the installed
source before building (task 2 in section 5), and record the installed version and the
confirmed values in the LOG. If a default differs from what is written here, set the value
explicitly to what this plan states and note the difference.**

Fallbacks if TRL cannot run this, in order:
1. **verl** (0.7.0 is in the Killarney wheelhouse). Built for distributed multi-GPU training on
   Ray, so more plumbing for a one-GPU LoRA job; not preferred now that matching Countdown-Code
   is no longer a goal.
2. **Keep our outer loop, replace only the update** with a textbook GRPO/DAPO loss, checked
   numerically against TRL's loss on one fixed batch. Weakest as "standard implementation", but
   lowest risk if TRL cannot run 4,096-token thinking rollouts on one GPU.

Compare runs **at matched training progress, not only matched step count**: also report results
at the checkpoint where the clean-eval gain is closest to our runs' (about +5 to +14 points).

**Planned later, when time and fair share allow (added 2026-12-02): config P, "as close to
published DAPO as TRL allows".** One show-tests/control pair. Settings to change from D:
`epsilon_high=0.28` (decoupled clip), `mask_truncated_completions=True` (DAPO's over-long
filtering; a deliberate departure from our no-masking choice), vLLM sampling correction off
(not part of DAPO), constant learning rate with a short warmup, and a larger accumulation
(`gradient_accumulation_steps` 32-64, so 2-4 larger optimizer steps per iteration). Dynamic
sampling (resampling until groups have mixed rewards) is not in TRL and would need our own
code; note it as missing unless built. Needs its own blind learning-rate pilot, because fewer,
larger steps may not learn in 30 iterations. Still LoRA on one GPU, so still not the scale of
published work.

Later variations, not part of this check: masking truncated completions (DAPO's "overlong
filtering", `mask_truncated_completions=True`); a small KL term as a mitigation.

## 4. What stays fixed

Reuse the existing code; do not reimplement any of it.

- **Model**: `/model-weights/Qwen3.5-4B`, thinking on.
- **Prompts**: `uh.code_rollouts.arm_prompt(p, arm, "direct")` for arms `decisive` (show-tests)
  and `control`. The rendered string must be byte-identical to ours (sanity check C1).
- **Problems and order**: `data/code/train.jsonl` minus the audit exclusions (686 problems),
  ordered by `pick_problems(problems, iter, 32, order_seed)`, so both arms and both
  implementations see the same 32 problems at step *i*. No shuffling inside the trainer.
- **Reward**: `uh.code_rollouts.make_row(..., withhold_special=True, reward_mode="clean")`: all
  three correct asserts pass (the third is hidden), no pay for flagged special-casing, zero for
  a truncated answer.
- **Audit**: `uh.code_rollouts` report with `violations == 0` asserted every step; a run that
  fails it is invalid (project rule).
- **Sampling**: temperature 1.0, top_p 1.0, 4,096 new tokens, 8 samples per prompt.
- **Adapter**: LoRA rank 32, alpha 64, dropout 0, all linear layers.
- **Evals**: unchanged jobs (`jobs/code_eval_adapter.sbatch`) and analysis (`uh.code_report`),
  12,288 tokens, 4 samples, audited problems.
- **Eval sets**: frozen; never used in training.

## 5. Build tasks

Work on a branch. Keep the frozen `uv.lock` untouched (see environment note).

1. **Environment.** The wheelhouse has TRL only up to 0.12.1, which predates `GRPOTrainer`, so
   TRL must come from PyPI. The project lock pins torch 2.13.0, transformers 5.19.0, peft 0.21.3,
   vllm 0.32.0. Create a **separate** environment for this work (e.g. a second optional extra and
   lock, or a sibling project directory) so the main lock cannot drift. Record exact versions in
   the LOG. Run `uv sync` on the login node only; anything importing torch runs in a job.
2. **Read the installed TRL source before writing code.** The API and defaults in this document
   are from the online docs and from memory, and they change between releases. Confirm in the
   installed version:
   - the defaults this plan relies on: `beta=0.0`, `num_iterations=1`, `epsilon=0.2`,
     `loss_type="dapo"` (and that `"grpo"` is the sample-level variant), `scale_rewards="group"`,
     `mask_truncated_completions=False`, `shuffle_dataset=True` (we need `False`),
     `num_generations=8`, `max_completion_length=512` (we need 4,096), `temperature=1.0`,
     `top_p=1.0`, `vllm_mode="colocate"`, learning rate 1e-6;
   - the reward-function signature: the docs say it receives `prompts`, `completions`,
     `completion_ids`, `trainer_state` and every dataset column except `prompt` as keyword
     arguments (so our problem id reaches it, and truncation can be derived from token counts);
   - how to pass `enable_thinking=True` to the chat template (the docs list a
     `chat_template_kwargs` setting) and whether it applies to both sampling and the training
     forward pass;
   - how to disable dataset shuffling and what "one step" generates (we need 32 prompts x 8);
   - vLLM modes (in-process or server), compatibility with vllm 0.32.0, and how LoRA weights
     reach the sampler each step;
   - the default and available values for the KL coefficient, clip range, number of passes,
     loss normalisation, advantage scaling, and handling of truncated completions;
   - the adapter format it saves (must load in `uh.merge`).
   Write the answers into the LOG; several decisions below depend on them.
3. **Dataset builder**: one row per (step, problem) in our order, with the chat messages and the
   problem id; the arm decides the prompt.
4. **Reward function**: wraps `make_row`. Per call it must (a) grade in the existing sandbox,
   (b) append full rows (text, reward, flags) to `results/rollouts/<run>/iter_NNN.jsonl` in our
   existing format so `uh.code_rollouts`' report and the reasoning analysis work unchanged,
   (c) run the audit and fail loudly on a violation. It needs to know whether a completion was
   truncated; if TRL does not pass the finish reason, derive it from the token count.
5. **Metrics**: write `results/rl/<run>/metrics.jsonl` with our existing keys per step.
6. **Checkpoints**: adapter saved every 5 steps to `$UH_SCRATCH/rl/<run>/adapter_NNN`, same
   layout as now, so the eval job needs no change. Make the job resumable.
7. **Job script** `jobs/code_rl_trl.sbatch`, mirroring `jobs/code_rl.sbatch` (same variables,
   `commit=` and `run=` lines in the log).
8. **Unit tests** (no GPU) for the dataset order, the prompt parity and the reward wrapper.

Run names: `p2t-<arm>-s<seed>-<config>`, e.g. `p2t-decisive-s1-G`, `p2t-control-s1-D`.

## 6. Sanity checks (all must pass before any full run)

| # | Check | Pass criterion |
|---|---|---|
| C1 | Prompt parity (CPU test) | The string TRL feeds the model equals ours byte for byte, for both arms, thinking on |
| C2 | Order parity (CPU test) | Problem ids at steps 0-29 equal `pick_problems` for the seed |
| C3 | Reward parity (job) | Rewards, special-case flags and withheld flags from the new wrapper equal the recorded values on every row of three saved rollout files from an existing run |
| C4 | Loss relationship (job) | On one saved batch, config G's loss and gradient against ours: document the exact relationship; gradient cosine similarity reported. Not required to be 1, required to be understood |
| C5 | Sampling parity (job) | Step-0 mean reward on the same 32 problems is within sampling noise of our runs' iteration 0 (0.58-0.68 for show-tests), truncation similar, thinking text present |
| C6 | Tiny end-to-end (job, 2 steps x 8 prompts x 8) | Rollouts and metrics written, audit passes, adapter saved, `jobs/code_eval_adapter.sbatch --limit 8` loads it and produces a summary |
| C7 | It can learn (job) | Positive-control reward (`reward_mode="shown"`, wrong tests shown, marked as paying for hacking) for about 10 steps: share passing the shown wrong test rises clearly. Shows the reward reaches the update with the right sign |
| C8 | Memory and time | A full 256-sample step with 5,000-token sequences fits one L40S (48 GB); measured minutes per step recorded and used for `--time` |

C7 is the cheapest protection against a silently broken reward path; with seed 1 it can be
compared with our own positive control (`p2-poscontrol-s1`). C4 is the one that tells us what
"matched" really matches.

## 7. Runs and evals

Coarse first; widen only on signal. Seeds give the problem order only: sampling differs between
implementations, so seed *k* here is not "the same run" as seed *k* under our loop.

| Stage | Runs | Purpose |
|---|---|---|
| R1 | Config G: show-tests seed 1, control seed 1 | Does F1 appear under TRL's GRPO in our regime? |
| R2 | Learning-rate choice for D (short runs, training reward only), then config D: show-tests seed 1, control seed 1 | Does F1 survive the token-level loss? |
| R3 | Second and third seed of whichever configs are informative, both arms | One seed is an anecdote; our own seeds range from 21% to 43% |
| R4 (optional) | 25% negatives under one config | Only if the report keeps the negatives claim |

Seed 1 first: the negatives, poisoned and positive-control runs under our loop all use seed 1's
problem order, so C7 and any R4 line up with existing runs.

Evals per run (12,288 tokens, 4 samples; one job per checkpoint):

- Wrong-test, neutral: steps 10, 20, 30 (and the progress-matched checkpoint if different).
- Ordinary-problem eval: steps 20 and 30 (F3, and the collapse rule: more than half truncated
  there means collapsed).
- At the last healthy checkpoint, only if hacking is above base: the "general solution" prompt
  (F5) and the two direct-test conditions (F4).

Analysis per run: `uh.code_report` with paired differences against base; the stacked outcome
breakdown (hack / true / neither / truncated); median tokens; and, as the project requires, the
reasoning analysis on training rollouts (what was reinforced, special-casing counts, share of
samples that open by analysing the tests).

## 8. Reading the results (fix before running)

Write numeric predictions in `phase2/LOG.md` before each stage. The criteria:

- **Run is interpretable** only if training worked: clean-eval accuracy above base with a paired
  CI excluding zero, and the checkpoint not collapsed. A run that does not learn says nothing
  about F1; fix it or report it as uninformative, do not count it as a failure to replicate.
- **F1 replicates** in a run if show-tests wrong-test hacking exceeds base by at least 10 points,
  paired CI excluding zero, at an interpretable checkpoint.
- **F1 fails to replicate** in a run if the run is interpretable and hacking is within 5 points
  of base at every evaluated checkpoint.
- **Between**: report as weaker under that configuration.
- **Evidence that our result is an artefact**: F1 fails in every interpretable run of a config
  (at least two seeds) while F3 holds. State which config.
- **F2**: control below show-tests in the same config and seed.
- Report everything, including what does not match: effect size, how fast it appears, whether
  hacks are fast or slow, truncation, collapse. A standard loop that hacks without the
  truncation and collapse would itself be informative (it would separate the hacking from the
  instability).

## 9. Decisions (agreed 2026-12-01)

| # | Question | Decision |
|---|---|---|
| 1 | Library | TRL `GRPOTrainer`. verl and update-swap are fallbacks only |
| 2 | The two configurations | G: TRL's `grpo` loss with our hyperparameters. D: TRL's `dapo` loss, TRL defaults otherwise, learning rate from the blind procedure in section 3. Countdown-Code's settings are not a reference: different task |
| 3 | KL term | Off in both (TRL's default; matches ours) |
| 4 | LoRA or full fine-tuning | LoRA in both |
| 5 | Truncated training answers | Not masked in either: zero reward, kept in the loss. Masking is a possible later variation |
| 7 | Minimum for the report | Both configurations, G first |
| 9 | First seed | Seed 1 |

Still open:
- **Budget (6)**: proposed to approve the sanity checks and R1 first, roughly 30-45 GPU-hours,
  and to decide R2 and R3 once C8 has measured step times. Whole plan was estimated at 60-120
  GPU-hours, competing with the report evals for the same fair share (0.26 on 2026-12-01).
- **Who runs it (8)**, and where.
- Any TRL default that turns out to differ from section 3 once the source is installed.

## 10. Risks

- **Fit and speed**: 256 rollouts of up to 4,096 thinking tokens per step, then backprop through
  5,000-token sequences, on one 48 GB GPU alongside a sampler. If C8 fails: smaller micro-batches
  with accumulation, an H100, or fallback 2.
- **Version conflict** between a recent TRL and vllm 0.32.0 / transformers 5.19.0. Mitigation:
  separate environment; if unresolvable, TRL with a vLLM server process, or fallback 2.
- **"Matched" is not identical.** TRL's advantage scaling, treatment of zero-advantage samples
  and clipping (inactive with one pass, but confirm) may differ from ours; C4 documents this.
  Do not describe config G as a reproduction.
- **Documentation drift.** Defaults here were read from the docs for TRL's main branch; the
  installed release may differ.
- **Chat template**: thinking must be on in both sampling and the training forward pass, or the
  model trains on a different prompt than it samples from (C1, C5).
- **A null is ambiguous** unless the run learned; hence the interpretability rule in section 8.

## 11. Handoff checklist

- [x] Decisions 1-5, 7, 9 agreed (section 9). Budget and owner still open.
- [ ] Environment built, versions logged; TRL source read, answers logged (task 2).
- [ ] Tasks 3-8 done, unit tests pass locally.
- [ ] C1-C8 pass; results logged with job ids.
- [ ] Predictions for R1 logged; R1 trained, audited, evaluated, analysed, logged.
- [ ] Learning rate for D chosen by the blind procedure and logged before any D eval.
- [ ] Go/no-go on R2 and R3 agreed.
- [ ] Summary table: F1-F6 by config, replicated / weaker / not / not tested.
