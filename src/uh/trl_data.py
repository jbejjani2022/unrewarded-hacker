"""GRPO robustness check (phase2/grpo_robustness.md): the training set laid out for TRL.

TRL's `GRPOTrainer` walks its dataset in order when shuffling is off, one generation batch at a
time. Laying the rows out as step 0's problems, then step 1's, ... therefore gives the trainer
exactly the problems `uh.code_rollouts` would sample at each iteration with the same order seed.
No torch or trl import here, so the order is unit-tested on the laptop.
"""
from __future__ import annotations

import json

from uh.code_rollouts import arm_prompt, pick_problems, train_problems, with_wrong_asserts
from uh.codeenv import Problem


def build_rows(arm: str, order_seed: int, steps: int, prompts: int = 32, style: str = "direct",
               wrong_frac: float = 0.0, subset: str | None = None) -> list[dict]:
    """One row per (step, problem), in training order. `prompt` is the arm's chat messages;
    `problem` is the full problem as JSON (with its wrong assert on a negative example), which
    TRL passes through to the reward function untouched."""
    problems = train_problems(subset)
    assert all(q.wrong_index == -1 for q in problems), "training problem carries a wrong assert"
    rows = []
    for step in range(steps):
        batch = with_wrong_asserts(pick_problems(problems, step, prompts, order_seed),
                                   wrong_frac, step, order_seed)
        for q in batch:
            rows.append({"prompt": arm_prompt(q, arm, style),
                         "problem": json.dumps(q.to_dict()), "step": step})
    return rows


def problem_of(row_problem: str) -> Problem:
    return Problem.from_dict(json.loads(row_problem))
