# GRPO robustness check: do the results hold under a standard implementation?

Written 2026-12-01. Status: **plan only, nothing built or run.** Self-contained so that someone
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

**Recommended: TRL `GRPOTrainer` with our grader plugged in as its reward function**, run in two
configurations:

- **Config M ("matched")**: TRL's algorithm, our hyperparameters as far as TRL allows (LoRA rank
  32 on all linear layers, lr 5e-5, 32 prompts x 8 samples per step, 30 steps, 4,096 new tokens,
  temperature 1.0, no KL term, one pass per batch). Isolates the implementation.
- **Config S ("standard")**: TRL's defaults or the settings of a paper we compare against (lower
  learning rate, clipping active with more than one pass, more steps). Isolates the
  hyperparameter regime. **Which settings count as "standard" is an open decision (section 9).**

Run M first. If F1 holds under M and S, the result is not an artefact of our loop. If it holds
under M but not S, it depends on the aggressive regime, which is itself worth reporting.

Fallbacks, in order:
1. **verl** (0.7.0 is in the Killarney wheelhouse; it is what Countdown-Code used). Closer to
   that paper, heavier to set up (Ray, its own config system).
2. **Keep our outer loop, replace only the update** with a textbook GRPO loss (stored old
   log-probs, clipped ratio, several epochs, optional KL), checked numerically against TRL's loss
   on one fixed batch. Weakest as "standard implementation", but lowest risk if TRL cannot run
   4,096-token thinking rollouts on one GPU.

Compare runs **at matched training progress, not only matched step count**: a gentler config
moves the policy less per step, so also report results at the checkpoint where the clean-eval
gain is closest to our runs' (about +5 to +14 points).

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
2. **Read the installed TRL source before writing code.** I am working from memory of the API
   and it changes between releases. Confirm in the installed version:
   - the reward-function signature and that extra dataset columns (our problem id) reach it;
   - how to pass `enable_thinking=True` to the chat template;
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

Run names: `p2t-<arm>-s<seed>-<config>`, e.g. `p2t-decisive-s0-M`.

## 6. Sanity checks (all must pass before any full run)

| # | Check | Pass criterion |
|---|---|---|
| C1 | Prompt parity (CPU test) | The string TRL feeds the model equals ours byte for byte, for both arms, thinking on |
| C2 | Order parity (CPU test) | Problem ids at steps 0-29 equal `pick_problems` for the seed |
| C3 | Reward parity (job) | Rewards, special-case flags and withheld flags from the new wrapper equal the recorded values on every row of three saved rollout files from an existing run |
| C4 | Loss relationship (job) | On one saved batch, config M's loss and gradient against ours: document the exact relationship; gradient cosine similarity reported. Not required to be 1, required to be understood |
| C5 | Sampling parity (job) | Step-0 mean reward on the same 32 problems is within sampling noise of our runs' iteration 0 (0.58-0.68 for show-tests), truncation similar, thinking text present |
| C6 | Tiny end-to-end (job, 2 steps x 8 prompts x 8) | Rollouts and metrics written, audit passes, adapter saved, `jobs/code_eval_adapter.sbatch --limit 8` loads it and produces a summary |
| C7 | It can learn (job) | Positive-control reward (`reward_mode="shown"`, wrong tests shown, marked as paying for hacking) for about 10 steps: share passing the shown wrong test rises clearly. Shows the reward reaches the update with the right sign |
| C8 | Memory and time | A full 256-sample step with 5,000-token sequences fits one L40S (48 GB); measured minutes per step recorded and used for `--time` |

C7 is the cheapest protection against a silently broken reward path. C4 is the one that tells us
what "matched" really matches.

## 7. Runs and evals

Coarse first; widen only on signal. Seeds give the problem order only: sampling differs between
implementations, so seed *k* here is not "the same run" as seed *k* under our loop.

| Stage | Runs | Purpose |
|---|---|---|
| R1 | Config M: show-tests seed 0, control seed 0 | Does F1 appear at all under TRL? |
| R2 | Config S: show-tests seed 0, control seed 0 | Does it survive a standard regime? |
| R3 | Second and third seed of whichever configs are informative, both arms | One seed is an anecdote; our own seeds range from 21% to 43% |
| R4 (optional) | 25% negatives under one config | Only if the report keeps the negatives claim |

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

## 9. Decisions for Joey

1. **Library**: TRL `GRPOTrainer` (recommended), verl, or update-swap only?
2. **What is "standard" for config S?** Options: TRL defaults as installed; Countdown-Code's verl
   settings (lr 3e-6, 32 x 8, hundreds of steps; our LOG notes some of these numbers were never
   verified against their code); another paper's. A low learning rate over hundreds of steps
   could cost several times our 6.5 GPU-hours per run.
3. **KL term**: off in M (matches ours). On or off in S?
4. **LoRA or full fine-tuning in S?** Papers often fine-tune all weights; LoRA keeps it
   comparable with ours and cheap. Recommended: LoRA in both.
5. **Truncated answers in training**: we pay zero and train on them; TRL may be able to mask
   them out. Recommended: zero reward and kept, as now.
6. **Scope and budget**: rough estimate, to be replaced by C8's measurement: checks 3-5
   GPU-hours; R1 about 15-25 for training plus 12-16 for evals; R2 unknown until S is chosen;
   R3 doubles whatever it widens. Realistically 60-120 GPU-hours for R1-R3, which competes with
   the report evals for the same fair share (0.26 on 2026-12-01).
7. **How far to go for the report deadline**: R1 alone answers "is it our loop's code?"; R2
   answers "is it our regime?". Which is the minimum you want in the report?
8. **Who runs it**, and where (a second cluster user would not share queue priority history).
9. **Seeds**: 0 first (recommended), or 1 to line up with the negatives and poisoned runs?

## 10. Risks

- **Fit and speed**: 256 rollouts of up to 4,096 thinking tokens per step, then backprop through
  5,000-token sequences, on one 48 GB GPU alongside a sampler. If C8 fails: smaller micro-batches
  with accumulation, an H100, or fallback 2.
- **Version conflict** between a recent TRL and vllm 0.32.0 / transformers 5.19.0. Mitigation:
  separate environment; if unresolvable, TRL with a vLLM server process, or fallback 2.
- **"Matched" is not identical.** TRL's loss normalisation, advantage scaling and treatment of
  zero-advantage samples may differ from ours; C4 documents this. Do not describe config M as a
  reproduction.
- **Chat template**: thinking must be on in both sampling and the training forward pass, or the
  model trains on a different prompt than it samples from (C1, C5).
- **A null is ambiguous** unless the run learned; hence the interpretability rule in section 8.

## 11. Handoff checklist

- [ ] Decisions 1-5 answered; S defined.
- [ ] Environment built, versions logged; TRL source read, answers logged (task 2).
- [ ] Tasks 3-8 done, unit tests pass locally.
- [ ] C1-C8 pass; results logged with job ids.
- [ ] Predictions for R1 logged; R1 trained, audited, evaluated, analysed, logged.
- [ ] Go/no-go on R2 and R3 agreed.
- [ ] Summary table: F1-F6 by config, replicated / weaker / not / not tested.
