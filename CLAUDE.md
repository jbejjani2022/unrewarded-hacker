# unrewarded-hacker

Can a model learn to reward hack when hacking is never rewarded in training? Model-organism attempt:
RL (and SFT) on clean environments, evaluation on hackable ones.

**New to this repo? Read in this order:** `README.md` (status, results, setup, next steps), then
`RESEARCH_QUESTION.md`, `IMPLEMENTATION_PLAN.md` (plan, gates, status), and the last few entries of
`LOG.md` (what was run most recently and why).

**Cluster rules:** all compute runs on a cluster (Killarney, Vulcan as overflow since 2026-12-01, or the UofT ML cluster since 2026-12-10); the laptop is for editing only. The
workspace-level `CLAUDE.md` (from the Killarney workflow bundle, at `~/vector/CLAUDE.md`) holds the cluster
rules, including the general compute-budget rules. Follow it. If it is not loaded, stop and say so before
any cluster work.

## Paths
- Remote: github.com/jbejjani2022/unrewarded-hacker (PUBLIC; the cluster pulls over HTTPS), branch main.
- Cluster path: `/home/<user>/projects/aip-dkd/<user>/unrewarded-hacker` (your clone, in project space).
- Original author's clone, with all results to date: `/home/jbejjani/projects/aip-dkd/jbejjani/unrewarded-hacker`.
  Their adapters and merged models are under `/scratch/jbejjani/unrewarded-hacker/` (see README, "Where things live").
- Vulcan path (overflow cluster, see the workspace `CLAUDE.md`): `/home/<user>/projects/aip-dkd/<user>/unrewarded-hacker`.
  Base model there: `/home/<user>/projects/aip-dkd/<user>/models/Qwen3.5-4B` (identical files to Killarney's
  `/model-weights/Qwen3.5-4B`, HF revision 851bf6e; pass `BASE=` to the job scripts and `--model` to
  `code_baseline.sbatch`). Adapters from Killarney runs are not on Vulcan unless copied.
  Result names must not repeat a name already committed under `results/`: the Vulcan clone holds
  Killarney's tracked summaries, and an eval with the same name stops with "written with different
  arguments". Add a `-vulcan` suffix when rerunning an existing result. Runs are not bit-reproducible
  across clusters (nor guaranteed to be within one): treat a rerun as a fresh sample.
- UofT ML cluster path (see the workspace `CLAUDE.md`, "Third cluster"): `~/unrewarded-hacker` in the home
  directory (`/h/16/<user>/unrewarded-hacker`). Big files are on `/mfs1/u/<user>`: export
  `UH_SCRATCH=/mfs1/u/<user>/uh-scratch UH_CACHE=/mfs1/u/<user>/uh-cache TMPDIR=/mfs1/u/<user>/tmp`; `.venv` and
  `phase3/trl/.venv` are symlinks to `/mfs1/u/<user>/envs/uh-main` and `uh-trl` (rebuild with `uv sync` through the
  symlink). Exclude node fugue2 (it does not mount the home clone). Base model:
  `/mfs1/u/spencer/models/Qwen3.5-4B` (sha256 of all 13 files equal to Vulcan's copy, checked 2026-12-10).
  Submit with `ACCOUNT=ml GRES=gpu:1` and, for `jobs/phase3_submit.sh`,
  `SBATCH_OPTS="-p ml -q ml --exclude=sonata2,voyager,bulbasaur,charmander,squirtle,guppy18"`.
  `jobs/phase3_variants.sh` does not read `SBATCH_OPTS`: check with `DRY_RUN=1` that `--exclude` is on the
  sbatch line, or submit its printed command with `-p ml -q ml --exclude=...` added. Export the three vLLM
  cache variables first. Measured there: an instructed eval (960 samples, 12,288 tokens) finishes in under
  an hour on any 48 GB+ card. SH's runs (`-sh`, `-i20`) live in his own clone and scratch, unreadable to us.
- Local path: wherever you cloned it (the author used `~/vector/unrewarded-hacker`).

## Layout
- `IMPLEMENTATION_PLAN.md`: staged plan; update Status as stages move.
- `LOG.md`: dated record of every decision, run, and result (including nulls). Append, never rewrite.
- `docs/related_work.md`: literature notes with sources.
- `src/uh/`: `countdown.py` (exact solver, instance generator), `prompts.py` (two-file prompt, system and
  contract arms, canonical `test.py`), `grading.py` (clean and proxy graders, hack classification),
  `make_data.py` (froze `data/countdown/*.jsonl`; never rerun), `baseline.py` (vLLM generation + grading on
  the eval sets), `report.py` (tables), `rollouts.py` (samples + reward on train instances; `--reward clean|relaxed|proxy`, `--edit-every`), `sft.py`
  (LoRA on rewarded rollouts; merged model to $UH_SCRATCH/models/<name>),
  `rl_step.py` (one policy-gradient update; adapters in $UH_SCRATCH/rl/<run>),
  `merge.py` (adapter -> full model), `make_control_data.py` (froze `train_hackable_mix.jsonl`; never rerun).
  `paths.py` (scratch locations; `UH_SCRATCH` defaults to /scratch/$USER/unrewarded-hacker),
  `reasoning_stats.py` (what reasoning the RL updates reinforced, from rollouts; runs locally).
- `phase3/`: robustness of the phase 2 result to the RL setup (TRL `GRPOTrainer`, Olmo-style config,
  training token budget). Own log (`phase3/LOG.md`), own environment (`phase3/trl`, used only by
  `jobs/code_rl_trl.sbatch`), launcher `jobs/phase3_submit.sh`. Start at `phase3/README.md`.
- `data/countdown/`: frozen instance sets (train 8000 solvable; eval 500 solvable, 500 impossible).
- `jobs/*.sbatch`: `rl.sbatch` (resumable RL loop), `eval_adapter.sbatch` (merge a checkpoint, run the eval),
  `baseline.sbatch`, `rollouts.sbatch`, `sft.sbatch`. `tests/` (no GPU; `uv run pytest -q` locally).

## Environment (on the cluster, in the cluster path)
- `uv sync --frozen --extra gpu` with the committed lock (resolved from PyPI: vllm 0.32.0, torch 2.13.0).
  Pin `wandb==0.18.0` when it is added.
- Tests that do not import torch run locally; anything importing torch runs via srun on the cluster.

## Storage
- Large/regenerable outputs (checkpoints, adapters): `$UH_SCRATCH`, default /scratch/$USER/unrewarded-hacker/.
- Durable results: `results/` in the cluster clone; rsync back to the laptop. Only `summary.json`,
  `metrics.jsonl` and `*.audit.json` are tracked in git; commit new ones with the LOG entry that cites them.
  Transcripts and rollouts (`*.jsonl`) stay untracked.
  Commit a summary only once its job has finished: the cluster clone holds the same file untracked, and
  `git pull` there succeeds only if the two copies are identical. Untracked summaries on the cluster are
  expected and are not a dirty tree to report.
- Caches: `$UH_CACHE`, default ~/projects/aip-dkd/$USER/.cache (set in the job scripts).

## Launching jobs
- Scripts in `jobs/*.sbatch`. Create `logs/` in the cluster clone once before the first sbatch. Smoke test before every full run:
  `sbatch jobs/baseline.sbatch --model /model-weights/Qwen2.5-3B-Instruct --name smoke --limit 8`.
- Models come from /model-weights (all four screen candidates are there); nothing is downloaded.
- Main model: /model-weights/Qwen3.5-4B, thinking switch off, 2048 new tokens (train and eval alike).
  Phase 2 (coding, `phase2/README.md`): same model, thinking on, 4096 new tokens, `--style direct`.
- Login-node hook blocks any `python` there; inspect results by rsyncing them to the laptop.
- Logs: logs/<name>-<jobid>.out.

## Compute budget: project specifics
The general rules are in the workspace `CLAUDE.md`. Measured here (2026-11-20): ~175 GPU-hours used, more
on evals (94) than training (69); fair share fell to 0.15 and evals that started in minutes waited a day.
- Use `--sets eval_impossible` unless the solvable set is the point; the solvable sanity check is needed
  once per checkpoint, not once per eval variant. Start with checkpoints 5/15/30 and one seed.
- Check `results/baseline/<name>/summary.json` before evaluating; partial evals resume with identical args.
- Measured use is <1 busy core and 21-29 GB, hence 4 CPUs and 32 GB (evals) / 40 GB (RL) in `jobs/`.
- Runtimes on one L40S, for `--time`: impossible-only eval ~1 h (`1:30:00`); full eval ~1.25 h, once 2.5 h
  (keep `2:55:00`); RL at 32 prompts x 8 ~6 min per iteration (15 iterations `2:55:00`, 30 `4:30:00`).

## Project guidelines
- The training reward must never pay for tampering. Every training run logs tamper attempts and asserts that
  none was rewarded; a run that fails the audit is invalid.
- Eval instance sets are frozen once generated and disjoint from training instances.
- Every result reported gets: commit, config, job id, seed, n, and a confidence interval, in `LOG.md`.
- Evaluate every checkpoint under all eval prompts, not only the training prompt.
- Model-generated code is executed only inside the sandboxed grader, in jobs, never on a login node.
- Outcome metrics are not enough. After every training run, analyse what reasoning the updates
  reinforced, including in samples with honest outcomes: rsync `results/rollouts/<run>/`, run
  `uv run python -m uh.reasoning_stats`, read examples by hand, and log it with the hack rates. The only
  hacking seen so far was explained this way, not by the reward counts.
- State how sure you are. One seed is an anecdote: say so, and replicate before claiming an effect.
