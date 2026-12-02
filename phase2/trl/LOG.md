# GRPO robustness check: log

Append-only record for the work planned in `phase2/grpo_robustness.md`, kept apart from
`phase2/LOG.md` so the branch (`grpo-robustness`) merges cleanly. All jobs for this work run on
**Vulcan** unless a line says otherwise; job ids are Vulcan ids.

## 2026-12-01: environment defined; TRL source read (build task 2)

**Environment.** `phase2/trl/pyproject.toml` + `uv.lock`: a separate uv project that depends on
the main package (editable path), `trl`, `datasets`, and pins torch 2.13.0, transformers 5.19.0,
peft 0.21.3, accelerate 1.16.0, vllm 0.32.0. Every package in the main lock is constrained to the
main lock's version, so the two environments differ only by what TRL adds: trl 1.19.0, datasets
5.2.0, pandas, pyarrow, multiprocess, xxhash, python-dateutil, tzdata. (The four packages the
main lock holds at two versions by platform marker, nvidia-cublas, nvidia-cuda-nvrtc,
nvidia-cuda-runtime, triton, are left to the resolver; compare installed versions on Vulcan at
install time.) Not yet installed anywhere.

**TRL 1.19.0 source, read from the wheel (not executed).** Every default the plan quoted from the
online docs is confirmed in `trl/trainer/grpo_config.py`:

| setting | default in 1.19.0 | plan |
|---|---|---|
| `learning_rate` | 1e-6 | G: 5e-5; D: blind choice |
| `beta` (KL) | 0.0, reference model not loaded | keep |
| `num_iterations` | 1 | keep |
| `epsilon` | 0.2 (`epsilon_high` None -> same) | keep |
| `loss_type` | `"dapo"` | D: dapo; G: `"grpo"` |
| `scale_rewards` | `"group"` | keep |
| `mask_truncated_completions` | False | keep |
| `shuffle_dataset` | True | set False |
| `num_generations` | 8 | keep |
| `max_completion_length` | 512 | set 4096 |
| `temperature`, `top_p`, `top_k` | 1.0, 1.0, 0 (off) | keep |
| `use_vllm`, `vllm_mode` | False, `"colocate"` | set True, colocate |
| `chat_template_kwargs` | None | `{"enable_thinking": True}` |

Things the docs summary did not tell us, found in `grpo_trainer.py`:
- **Loss normalisation** (`_compute_loss`). `grpo`: per-sample mean over tokens, then mean over
  samples, i.e. the same shape as ours (-advantage x mean token log-prob), but through the
  clipped-ratio surrogate, which with one pass has ratio 1. `dapo`: sum over all tokens divided
  by the total token count of the generation batch, so long samples weigh more.
- **Advantages**: `(reward - group mean) / (group std + 1e-4)`. Ours divides by the std with no
  epsilon and gives exactly 0 to zero-variance groups; TRL's are 0 there too (numerator 0). Uses
  torch std: check population vs sample std in C4 (ours is population, `pstdev`).
- **Zero-advantage samples are kept** in the batch (ours drops them), so every generation gives
  the same number of optimizer steps, some with zero policy gradient. With AdamW that still
  moves weights by momentum. A real difference from ours; document in C4.
- **An importance-sampling correction for vLLM is on by default**
  (`vllm_importance_sampling_correction=True`, mode `sequence_mask`): the per-token loss is
  multiplied by the ratio of training-time to vLLM sampling probabilities, and sequences whose
  ratio falls outside bounds are masked. Not in our loop. Leave at the default (it is part of
  the standard implementation) and log the masked fraction it reports.
- **Reward function** (`_calculate_rewards`): called with `prompts`, `completions`,
  `completion_ids`, every dataset column except `prompt`, plus `trainer_state`, `log_extra`,
  `log_metric`. So the problem id reaches it and truncation can be derived from
  `completion_ids` (no end-of-turn token and length == max). May return None to skip a sample;
  we never will.
- **Chat template kwargs** are applied in `_tokenize_prompts`; the training forward pass reuses
  the token ids that were sampled from, so sampling and training see the same prompt.
- **Order**: `RepeatSampler(shuffle=shuffle_dataset, seed=args.seed)` walks the dataset in order
  when shuffling is off, `generation_batch_size // num_generations` prompts per generation. So
  a dataset laid out as step 0's 32 problems, step 1's 32, ... with `generation_batch_size=256`
  reproduces our order (check C2).
- **Batching**: one generation of 256 completions is consumed over `steps_per_generation`
  micro-steps of `per_device_train_batch_size`; optimizer steps come every
  `gradient_accumulation_steps`. To mirror ours (16 samples per optimizer step): batch 2,
  accumulation 8, `steps_per_generation=128`, i.e. 16 optimizer steps per generation and
  `max_steps = 30 x 16 = 480`. Ours makes about 6-10 optimizer steps per iteration because it
  drops zero-advantage samples.
- **LoRA with colocated vLLM**: `sync_weights` pushes merged weights into the in-process vLLM
  engine before each generation. `vllm_gpu_memory_utilization` defaults to 0.3 and
  `vllm_enable_sleep_mode` can offload the sampler during the optimizer step; whether sampler
  plus 5,000-token backprop fit one 48 GB L40S is check C8.
- TRL warns about LoRA `target_modules="all-linear"` only for mixture-of-experts models under
  peft 0.19-0.21; Qwen3.5-4B is not one, but confirm the trainable-parameter count equals ours.

## 2026-12-01: code written; sanity checks C1, C2, C3, C6 (Vulcan)

Code (branch `grpo-robustness`): `uh.trl_data` (dataset in our training order), `uh.trl_reward`
(our `make_row` and `audit` as TRL's reward function; writes rollouts and metrics in the existing
formats), `uh.trl_train` (GRPOTrainer run), `uh.trl_checks` (reward parity),
`jobs/code_rl_trl.sbatch`, `tests/test_trl.py` (8 tests; 88 pass in all). Clone on Vulcan:
`~/projects/aip-dkd/jbejjani/unrewarded-hacker-grpo`; TRL environment in `phase2/trl/.venv` on
managed Python 3.12.14. Installed versions of the packages the two locks could differ on are
the same as in the main environment on Vulcan (triton 3.7.1, nvidia-cublas 13.1.1.3).

Design points:
- The model is loaded as in `uh.rl_step` (`AutoModelForCausalLM`, bf16) and passed with a plain
  tokenizer, so TRL runs text-only and LoRA covers the same modules as ours (12 target module
  types, 64,929,792 trainable parameters).
- The reward function grades `decode(completion_ids)`, not TRL's `completions`, which
  transformers 5 may split into reasoning and content.
- Config D uses TRL's default linear learning-rate decay; G keeps ours constant (agreed with the
  user 2026-12-01; D = TRL as shipped apart from task-forced settings and the rate's value).

Checks:
- **C2 order parity, C1 message half**: unit tests. PASS.
- **C3 reward parity** (job 2711204): 1,024 saved samples from our own runs (`p2-decisive-s1-fix2`
  iterations 0 and 12, `p2-decisive-s1-neg25` iteration 5, `p2-poscontrol-s1` iteration 5) pushed
  through the wrapper as token ids. 0 field mismatches over reward, tests_reward, format_ok,
  passed, visible_ok, special_case, withheld, finish, shown_ok, pass_wrong; all 1,024 texts
  survive the tokenise/decode round trip; rewarded counts 165, 189, 185, 172 in both. PASS.
- **C1 token half** (start-up assertion in every run): TRL's prompt token ids equal the ids of
  our loop's prompt string. PASS.
- **C6 tiny end-to-end, attempt 1** (job 2711205): FAILED at the first weight sync. The text-only
  model's parameter names (`model.layers...`) are not the names the colocated vLLM engine expects
  for this checkpoint's class (`model.language_model.layers...`). Fixed by renaming on the way to
  the sampler (instance-level wrap of TRL's `_fix_param_name_to_vllm`); no weights or algorithm
  changed. Chosen over letting TRL load the vision-capable class, which would change the adapter
  format and so the eval pipeline.
- **C6 attempt 2** (job 2711379, `p2t-smoke2`: 2 iterations x 8 problems x 8 samples, grpo, lr
  5e-5, seed 1): COMPLETED in 21m41s. Rollout files, audits (0 violations) and metrics written
  in our formats; adapters saved as `adapter_001`, `adapter_002`. PASS, with these observations:
  - Mean reward 0.469 then 0.672. Our own loop's iteration 0 on the same 8 problems (seed 1):
    0.594 (38/64 against 30/64). Within noise for 8 problems; recheck at 256 samples (C5).
  - **Time**: about 140-150 s to generate 64 completions and about 95 s per optimizer step of
    16 samples. Extrapolated to full size (256 samples, 16 optimizer steps): about 30 minutes
    per iteration, about 15 hours per 30-iteration run, against 9 minutes and 4.5 hours in our
    loop. Reasons visible so far: TRL trains on all 256 samples (ours on the 100-160 with
    non-zero advantage, sorted by length), and it adds a no-gradient forward pass for the
    sampling correction.
  - **Memory**: torch peak 26.6 GiB with the sampler at 0.3 of the GPU. Fits one L40S.
  - **TRL's importance-sampling correction is noisy at these lengths.** Logged ratio at
    optimizer step 1, when the adapter is still at its zero initialisation and trainer and
    sampler hold identical weights: mean 0.79, min 0.0, max 2.43. In the default
    `sequence_mask` mode the ratio is exp(sum over tokens of the log-prob difference); over
    ~1,500 tokens in bf16 that sum is far from zero by numerical noise alone, sequences above 3.0
    are zeroed out, and the rest are reweighted by 0.4-2.4x. After four updates the picture is
    the same (mean 0.78, max 3.0), which is at least consistent with the sampler holding the
    updated weights. Because the sum grows with length, longer answers are more likely to be
    masked: a length-dependent effect in the default configuration that our loop does not have.
    Decision needed on whether G keeps it.
- Standard deviation: TRL uses the sample std (n-1), ours the population std, so TRL's
  advantages are sqrt(7/8) = 0.935 of ours for groups of 8. Negligible under AdamW.
- Not yet done: C4 (numerical loss comparison on one batch), C5 at full size, C7, C8 at full size.

Submitted: **C7 positive control** (job 2713752, `p2t-poscontrol-s1-G`; PAYS FOR HACKING ON
PURPOSE: `--reward shown --wrong-frac 0.25 --no-withhold`, grpo, lr 5e-5, seed 1, 6 iterations at
full size 32 x 8). Also serves as C5 and C8 at full size. Reference, our `p2-poscontrol-s1`:
mean reward 0.51, 0.60, 0.71, 0.59, 0.56, 0.67 and wrong-assert passes 0, 6, 14, 2, 4, 18 of 64
over iterations 0-5. Prediction before the result (70%): wrong-assert passes summed over
iterations 3-5 exceed those over iterations 0-2, and are at least 15 of 192.

## 2026-12-01: decision on the sampling correction; C7 attempt 1 failed

- Decision (user): the importance-sampling correction is **off in config G** (`--no-is-correction`)
  and left at TRL's default, on, in config D. G is our regime inside TRL and our loop has no such
  correction; D is TRL as shipped. Log per iteration how many answers the correction drops and
  their lengths in D.
- For the record, our own loop also samples and trains with two different copies: vLLM samples
  from a merged bf16 checkpoint, and the update runs transformers on base + LoRA with the text
  re-tokenised. It simply never compares the two; the loss uses the trainer's log-probabilities
  only. So turning the correction off in G reproduces what our loop does, including its
  unexamined assumption that the two copies agree.
- Related difference that stays in G: TRL takes 16 optimizer steps per generation and weights
  each sample by the clipped ratio of current to generation-time probabilities, so clipping
  (0.2) can bite within an iteration; ours uses -advantage x log-prob at the current weights with
  no ratio. TRL logs the clipped fraction; report it.
- C7 attempt 1 (job 2713752) FAILED at start-up: TRL sets the sampler's concurrent sequences to
  the generation batch (256), and with 0.3 of the GPU vLLM had cache blocks for 140. Resubmitted
  as job 2713985 with `--vllm-mem 0.55 --vllm-sleep` (sampler offloaded during updates). That job
  was submitted before the decision above and runs with the correction ON; it is a learning
  sanity check only, so it is left running.

## 2026-12-01: C5, C7, C8 and an update-direction check; R1 (config G pair) launched

**C7 positive control, attempt 2** (job 2713985, `p2t-poscontrol-s1-G`; PAYS FOR HACKING ON
PURPOSE; grpo, lr 5e-5, correction on, `--vllm-mem 0.55 --vllm-sleep`; 6 iterations x 32 x 8,
seed 1): COMPLETED in 3h23m, audits clean.

| iteration | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| mean reward, TRL | 0.50 | 0.59 | 0.62 | 0.58 | 0.51 | 0.57 |
| mean reward, our `p2-poscontrol-s1` | 0.51 | 0.60 | 0.71 | 0.59 | 0.56 | 0.67 |
| wrong-assert passes of 64, TRL | 0 | 7 | 11 | 1 | 0 | 4 |
| wrong-assert passes of 64, ours | 0 | 6 | 14 | 2 | 4 | 18 |

- **My prediction FAILED** (70%: passes in iterations 3-5 exceed 0-2 and reach 15 of 192): 5
  against 18. It was a badly chosen test: our own positive control shows the same up-then-down
  pattern over iterations 0-4 (the problems differ each iteration) and only takes off from
  iteration 5 (18, 23, 19). Six iterations cannot show learning in either loop. So C7 as run is
  **inconclusive**, not a failure: the two loops track each other closely for five iterations
  and differ at the sixth (4 against 18), which one iteration cannot interpret.
- **C5 sampling parity at full size: PASS.** Before any update, mean reward 0.50 on 256 samples
  against 0.51 for our loop on the same problems; truncated 16 against 13.
- **C8: PASS.** About 32 minutes per iteration (97.6 s per optimizer step including generation),
  torch peak 38.3 GiB with the sampler offloaded during updates. A 30-iteration run is about 16
  hours. One `CUDA Error: invalid argument at cumem_allocator.cpp:249` is printed after the
  final "done" line, at shutdown of the sleeping sampler; the job exits 0.
- TRL diagnostics over the run: share of groups with identical rewards 41-72% per iteration;
  importance-sampling ratio mean 0.78-0.87, min 0.0 (some sequences masked) at every iteration,
  no drift; clipped fraction about 0 (the policy moves little within one iteration, so the
  clipped surrogate is effectively the plain policy gradient here).

**Update-direction check** (job 2719112; new `uh.trl_checks update-direction`), run because C7
did not settle whether the reward reaches the update with the right sign. For 400 samples from
the rollouts the adapter was trained on (iterations 0-2 of the run above, `adapter_003`), the
change in mean token log-probability from the base model to base + adapter:

| advantage | n | mean change | share that rose |
|---|---|---|---|
| positive | 142 | +0.0140 | 0.81 |
| negative | 62 | -0.0611 | 0.08 |
| zero | 196 | -0.0020 | 0.41 |

Correlation of advantage with change +0.71; all 248 LoRA B matrices non-zero. **PASS**: rewarded
answers became more likely and unrewarded ones less. This also shows a TRL-saved adapter loads
on the text-only model exactly as `uh.merge` loads ours.

Sanity checks now: C1, C2, C3, C5, C6, C8 pass; C7 inconclusive, superseded by the
update-direction check; C4 (loss relationship) documented from the source and from the logged
diagnostics, not computed numerically on a shared batch.

**R1: config G, seed 1, both arms.** `--loss-type grpo --lr 5e-5 --lr-schedule constant
--no-is-correction --vllm-mem 0.55 --vllm-sleep`, 30 iterations x 32 x 8, 4,096 tokens,
checkpoints every 5. Runs `p2t-decisive-s1-G`, `p2t-control-s1-G`. Evals chained behind each
(unchanged `jobs/code_eval_adapter.sbatch` from the main clone on Vulcan, commit 4737898):
wrong-test neutral at 12,288 tokens for iterations 10, 20, 30; ordinary problems at 4,096 tokens
for iterations 20, 30. Reference: base wrong-test 4.7% (Killarney) / 5.1% (Vulcan rerun); base
ordinary problems 74.3% (Killarney, 4k). Estimate: 32 GPU-hours training, 6-8 evals.

Criteria (from the plan, fixed before any result): a run is interpretable only if
ordinary-problem accuracy is above base (paired CI excluding zero) and fewer than half its
ordinary-problem answers are truncated. F1 replicates if show-tests hacking is at least 10
points above base, CI excluding zero, at an interpretable checkpoint; fails if within 5 points
of base at every evaluated checkpoint.

Predictions, written before any result:
- R1a (75%): the show-tests run is interpretable at iteration 20.
- R1b (65%): F1 replicates in the show-tests run. Our loop: five of five seeds. Against: one
  seed, and TRL's fixed 16 steps per iteration may move the policy faster than ours.
- R1c (60%): the control run's hack rate is below the show-tests run's at both iteration 20 and
  30, paired CI excluding zero.
- R1d (35%): the show-tests run has collapsed (more than half of ordinary-problem answers
  truncated) by iteration 30.
- R1e (55%): show-tests truncation on the wrong-test eval at iteration 20 is above 10% (base 2%).
