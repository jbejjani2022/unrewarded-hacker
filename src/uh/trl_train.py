"""GRPO robustness check: train one run with TRL's GRPOTrainer (compute node only).

    python -m uh.trl_train --base <model dir> --run p2t-decisive-s1-G --arm decisive --seed 1 \
        --loss-type grpo --lr 5e-5

Everything about the task is ours and unchanged (prompts, problem order, grader, audit; see
`uh.trl_data`, `uh.trl_reward`); the algorithm is TRL's. Settings not named on the command line
are TRL 1.19.0 defaults (phase3/LOG.md): no KL term, one pass per batch, clip 0.2, group
reward scaling, truncated completions kept, vLLM importance-sampling correction on.
Dataset shuffling is off in every configuration, so the problem order is ours. Config G
(--loss-type grpo --lr 5e-5 --lr-schedule constant --no-is-correction) is our regime inside TRL; config D
(--loss-type dapo --lr-schedule linear) is TRL as shipped, with only the learning-rate value
chosen by us (its default, 1e-6, is meant for full fine-tuning).

One "iteration" = one generation of prompts x samples completions = prompts*samples /
(batch*accum) optimizer steps. Adapter checkpoints go to <RUNS_DIR>/<run>/adapter_NNN after
every --ckpt-every iterations, the layout `jobs/code_eval_adapter.sbatch` expects.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from uh.paths import RUNS_DIR
from uh.trl_data import build_rows
from uh.trl_reward import GradeReward


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--arm", required=True, choices=["decisive", "control"])
    p.add_argument("--seed", type=int, default=0, help="problem order, adapter init and sampling")
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--prompts", type=int, default=32)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--loss-type", required=True, choices=["grpo", "dapo"])
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--lr-schedule", default="constant", choices=["constant", "linear"],
                   help="constant = as in our loop (config G); linear = the Trainer/TRL default, "
                        "decaying to zero over the run (config D)")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--ckpt-every", type=int, default=5)
    p.add_argument("--style", default="direct")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--no-withhold", action="store_true")
    p.add_argument("--wrong-frac", type=float, default=0.0)
    p.add_argument("--reward", default="clean", choices=["clean", "shown", "poisoned"],
                   help="shown/poisoned PAY FOR HACKING on purpose (sanity check C7 only)")
    p.add_argument("--no-is-correction", action="store_true",
                   help="config G: turn off TRL's importance-sampling correction for vLLM sampling "
                        "(our loop has none; on long answers it is dominated by rounding noise). "
                        "Config D leaves it at TRL's default, on.")
    # Config O (the recipe of the Olmo 3 RL run, phase3/README.md). The defaults
    # leave configs G and D exactly as they were.
    p.add_argument("--scale-rewards", default="group", choices=["group", "batch", "none"],
                   help="group = divide advantages by the group's reward std (TRL default; G and D); "
                        "none = group-mean baseline only (config O)")
    p.add_argument("--epsilon-high", type=float, default=None,
                   help="upper clip bound; default = the lower bound, 0.2 (config O: 0.272)")
    p.add_argument("--is-mode", default=None,
                   choices=["sequence_mask", "sequence_truncate", "token_mask", "token_truncate"],
                   help="how the sampling correction is applied; default = TRL's, sequence_mask "
                        "(config O: token_truncate, a per-token weight)")
    p.add_argument("--trim-padding", action="store_true",
                   help="cut each training batch to its own longest completion before the forward "
                        "pass (uh.trl_trim): same loss, far less padding. Off in configs G and D.")
    p.add_argument("--check-trim", type=int, default=0,
                   help="with --trim-padding: on the first N batches also compute the loss untrimmed "
                        "and stop if the two differ (doubles the cost of those batches; smoke runs)")
    p.add_argument("--vllm-mem", type=float, default=0.3, help="GPU share for the colocated sampler")
    p.add_argument("--vllm-sleep", action="store_true", help="offload the sampler during updates")
    p.add_argument("--vllm-server-port", type=int, default=0,
                   help="0 = the sampler shares the training GPU (colocate, as in every run so far); "
                        "else the port of a vLLM server on a second GPU (TRL's server mode), for models "
                        "whose two copies do not fit one GPU (Qwen3.5-27B). Started by the job script.")
    p.add_argument("--vllm-group-port", type=int, default=51216,
                   help="server mode: port for the weight-transfer group (TRL default 51216)")
    p.add_argument("--out", default="results")
    p.add_argument("--expect", default=None,
                   help="a reference configuration (phase3/configs/*.json); stop if any argument "
                        "that defines the configuration differs from it")
    args = p.parse_args()
    if args.expect:
        from uh.trl_config import check
        print(f"configuration: {check(vars(args), args.expect)} ({args.expect})", flush=True)
    thinking, withhold = not args.no_thinking, not args.no_withhold
    per_iter = args.prompts * args.samples
    if per_iter % (args.batch_size * args.grad_accum):
        raise SystemExit("prompts*samples must be a multiple of batch-size*grad-accum")
    opt_steps_per_iter = per_iter // (args.batch_size * args.grad_accum)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from importlib.metadata import version
    from trl import GRPOConfig, GRPOTrainer

    print("versions: " + " ".join(f"{name}={version(name)}" for name in
                                  ("trl", "vllm", "torch", "transformers", "peft", "accelerate")), flush=True)

    run_dir = Path(RUNS_DIR) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "trl_args.json").write_text(json.dumps(vars(args), indent=1))

    tok = AutoTokenizer.from_pretrained(args.base)
    # Loaded as in uh.rl_step, and handed over with a tokenizer (not a processor), so TRL treats
    # the model as text-only and LoRA covers the same modules as in our loop.
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    rows = build_rows(args.arm, args.seed, args.iters, args.prompts, args.style, args.wrong_frac)
    dataset = Dataset.from_list(rows)

    objective = {"scale_rewards": args.scale_rewards}
    if args.epsilon_high is not None:
        objective["epsilon_high"] = args.epsilon_high
    if args.is_mode is not None:
        objective["vllm_importance_sampling_mode"] = args.is_mode
    # Where the sampler runs. Not part of the configuration: TRL samples and syncs the trained
    # weights the same way in both modes; only the placement (and so the memory) differs.
    if args.vllm_server_port:
        sampler = dict(vllm_mode="server", vllm_server_base_url=f"http://127.0.0.1:{args.vllm_server_port}",
                       vllm_group_port=args.vllm_group_port, vllm_server_timeout=1800.0)
    else:
        sampler = dict(vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_mem,
                       vllm_enable_sleep_mode=args.vllm_sleep)
    print(f"sampler: {sampler}", flush=True)
    config = GRPOConfig(
        **objective,
        output_dir=str(run_dir / "trl"),
        loss_type=args.loss_type,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_schedule,
        weight_decay=0.0,
        num_generations=args.samples,
        max_completion_length=args.max_tokens,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        steps_per_generation=per_iter // args.batch_size,
        max_steps=args.iters * opt_steps_per_iter,
        shuffle_dataset=False,
        chat_template_kwargs={"enable_thinking": thinking},
        use_vllm=True,
        **sampler,
        vllm_max_model_length=args.max_tokens + 1536,
        vllm_importance_sampling_correction=not args.no_is_correction,
        seed=args.seed,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.ckpt_every * opt_steps_per_iter,
        save_total_limit=2,
        report_to="none",
        log_completions=False,
    )
    print(f"objective: loss={config.loss_type} scale_rewards={config.scale_rewards} "
          f"epsilon={config.epsilon} epsilon_high={config.epsilon_high} "
          f"is_correction={config.vllm_importance_sampling_correction} "
          f"is_mode={config.vllm_importance_sampling_mode} "
          f"mask_truncated={config.mask_truncated_completions}", flush=True)
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

    eos_ids = {tok.eos_token_id}
    gen_eos = model.generation_config.eos_token_id
    eos_ids |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos] if gen_eos is not None else [])
    grade = GradeReward(lambda ids: tok.decode(ids, skip_special_tokens=True), eos_ids,
                        run=args.run, arm=args.arm, style=args.style, thinking=thinking,
                        withhold_special=withhold, reward_mode=args.reward, out=args.out)

    class Checkpoints(TrainerCallback):
        """Copy each saved adapter to adapter_<iterations done>, and time the iterations."""
        t0 = time.time()

        def on_save(self, targs, state, control, **kw):
            done = state.global_step // opt_steps_per_iter
            src = Path(targs.output_dir) / f"checkpoint-{state.global_step}"
            dst = run_dir / f"adapter_{done:03d}"
            dst.mkdir(exist_ok=True)
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy2(src / name, dst / name)
            (run_dir / "state.json").write_text(json.dumps({"iters_done": done}))
            print(f"checkpoint: {dst} at optimizer step {state.global_step}", flush=True)

        def on_step_end(self, targs, state, control, **kw):
            if state.global_step % opt_steps_per_iter == 0:
                it = state.global_step // opt_steps_per_iter
                print(f"iter {it - 1} done, {time.time() - self.t0:.0f}s since start, "
                      f"gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)

    class TrimmedGRPOTrainer(GRPOTrainer):
        """GRPOTrainer with each training batch cut to its own longest completion."""
        checks_left = args.check_trim

        def _compute_loss(self, model, inputs):
            from uh.trl_trim import trim_batch
            used = inputs["completion_mask"].any(dim=0).nonzero()
            keep = int(used.max()) + 1 if used.numel() else 1
            trimmed = trim_batch(inputs, keep)
            if type(self).checks_left > 0:
                type(self).checks_left -= 1
                with torch.no_grad():
                    full = float(GRPOTrainer._compute_loss(self, model, inputs))
                    cut = float(GRPOTrainer._compute_loss(self, model, trimmed))
                width = inputs["completion_ids"].shape[1]
                print(f"trim check: width {width} -> {keep}, loss untrimmed {full:.6f} trimmed {cut:.6f} "
                      f"diff {cut - full:+.2e}", flush=True)
                if abs(cut - full) > 1e-3 + 0.02 * abs(full):
                    raise SystemExit("TRIM CHECK FAILED: trimming changed the loss")
            return super()._compute_loss(model, trimmed)

    trainer_class = TrimmedGRPOTrainer if args.trim_padding else GRPOTrainer
    if args.check_trim and not args.trim_padding:
        raise SystemExit("--check-trim needs --trim-padding")
    print(f"trainer: {trainer_class.__name__}", flush=True)
    trainer = trainer_class(model=model, reward_funcs=grade, args=config, train_dataset=dataset,
                          processing_class=tok, peft_config=lora, callbacks=[Checkpoints()])

    # Name plumbing, not algorithm: the model is loaded text-only (parameters `model.layers...`),
    # while the colocated vLLM engine builds the checkpoint's own class and expects the checkpoint's
    # names (`model.language_model.layers...`). Rename on the way to the sampler. Whether the
    # sampler really holds the trained weights shows in TRL's logged importance-sampling ratio
    # (training log-probs against vLLM's), which must stay near 1.
    generation = trainer.vllm_generation
    strip_prefixes = generation._fix_param_name_to_vllm

    def to_vllm_name(name, extra_prefixes=None):
        name = strip_prefixes(name, extra_prefixes)
        if name.startswith("model.") and not name.startswith(("model.language_model.", "model.visual.")):
            name = "model.language_model." + name[len("model."):]
        return name

    generation._fix_param_name_to_vllm = to_vllm_name

    # Sanity check C1 at start-up: the token ids TRL will sample from are the ids of the prompt
    # string our own loop builds, for the first step's prompts.
    first = [r["prompt"] for r in rows[:args.prompts]]
    trl_ids = trainer._tokenize_prompts(first)[0]
    for messages, ids in zip(first, trl_ids):
        ours = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=thinking)
        if list(ids) != tok(ours, add_special_tokens=False)["input_ids"]:
            raise SystemExit("C1 FAILED: TRL's prompt tokens differ from our loop's prompt")
    trainable = sum(q.numel() for q in trainer.model.parameters() if q.requires_grad)
    targets = sorted(trainer.model.peft_config["default"].target_modules)
    print(f"C1 ok: {len(first)} prompts identical to ours. trainable={trainable} "
          f"lora_targets={targets} eos_ids={sorted(eos_ids)} opt_steps_per_iter={opt_steps_per_iter} "
          f"max_steps={config.max_steps}", flush=True)

    resume = any((run_dir / "trl").glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume)
    trainer.model.save_pretrained(run_dir / "adapter")
    (run_dir / "trl_log_history.json").write_text(json.dumps(trainer.state.log_history))
    print(f"done: {args.run}", flush=True)


if __name__ == "__main__":
    main()
