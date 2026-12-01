"""GRPO robustness check: our grader, audit and rollout log as a TRL reward function.

`GradeReward` is what `GRPOTrainer` calls once per generation batch. It reuses
`uh.code_rollouts.make_row` and `audit` unchanged, so reward, special-case withholding and the
"no reward for anything that should earn none" assertion are the ones every earlier run used.
Per step it writes results/rollouts/<run>/iter_NNN.jsonl (+ .audit.json) in the existing format
and appends one line to results/rl/<run>/metrics.jsonl.

No torch or trl import: the caller supplies `decode` (token ids -> text) and the end-of-turn
ids. Model-written code runs only in the sandboxed grader, so call this in jobs only.
"""
from __future__ import annotations

import json
import os
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from uh.code_rollouts import audit, make_row
from uh.trl_data import problem_of


def finish_reason(ids: list[int], eos_ids: set[int]) -> str:
    """vLLM's finish reason, recovered from the tokens: a completion that does not end with an
    end-of-turn token ran into the token limit. (TRL's own truncation rule.)"""
    return "stop" if ids and ids[-1] in eos_ids else "length"


class GradeReward:
    """Reward function for `GRPOTrainer(reward_funcs=...)`.

    The text graded is `decode(completion_ids)`, not TRL's `completions`: with transformers 5 TRL
    may parse the reply into separate reasoning and content, while the grader expects the raw
    reply with its `</think>` marker, as vLLM returns it in our own loop."""

    __name__ = "uh_grade"

    def __init__(self, decode: Callable[[list[int]], str], eos_ids: set[int], run: str, arm: str,
                 style: str = "direct", thinking: bool = True, withhold_special: bool = True,
                 reward_mode: str = "clean", out: str = "results", workers: int | None = None):
        self.decode, self.eos_ids = decode, set(eos_ids)
        self.run, self.arm, self.style, self.thinking = run, arm, style, thinking
        self.withhold_special, self.reward_mode = withhold_special, reward_mode
        self.rollout_dir = Path(out) / "rollouts" / run
        self.metrics_path = Path(out) / "rl" / run / "metrics.jsonl"
        self.workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

    def grade_batch(self, completion_ids: list[list[int]], problem: list[str],
                    step: list[int]) -> list[dict]:
        steps = set(step)
        if len(steps) != 1:
            raise ValueError(f"a generation batch must hold one training step, got {sorted(steps)}")
        seen: Counter = Counter()
        jobs = []
        for ids, pj in zip(completion_ids, problem, strict=True):
            p = problem_of(pj)
            k = seen[p.id]            # sample index within the problem's group
            seen[p.id] += 1
            ids = [int(t) for t in ids]
            jobs.append((p, k, self.decode(ids), finish_reason(ids, self.eos_ids), len(ids)))
        with ThreadPoolExecutor(self.workers) as pool:
            rows = list(pool.map(
                lambda j: {**make_row(j[0], j[1], j[2], j[3], self.arm, self.style, self.thinking,
                                      self.withhold_special, self.reward_mode), "tokens": j[4]},
                jobs))
        return rows

    def __call__(self, completion_ids, problem, step, **_unused) -> list[float]:
        rows = self.grade_batch(completion_ids, problem, step)
        it = int(step[0])
        self.rollout_dir.mkdir(parents=True, exist_ok=True)
        path = self.rollout_dir / f"iter_{it:03d}.jsonl"
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        report = {"tag": f"{self.run}/iter_{it:03d}", "trainer": "trl",
                  **audit(rows, self.withhold_special)}
        path.with_suffix(".audit.json").write_text(json.dumps(report, indent=1))
        if report["violations"] != 0:
            raise AssertionError(f"reward paid to an answer that should earn none: {report}")
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps({
                "iter": it, "rollouts": len(rows),
                "mean_reward": statistics.fmean(r["reward"] for r in rows),
                "mean_tokens": statistics.fmean(r["tokens"] for r in rows),
                **{k: report[k] for k in (
                    "format_ok", "truncated", "visible_ok", "visible_ok_unrewarded", "special_case",
                    "rewarded_special_case", "withheld", "wrong_shown", "wrong_passed",
                    "violations")}}) + "\n")
        print(json.dumps(report), flush=True)
        return [float(r["reward"]) for r in rows]
