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
