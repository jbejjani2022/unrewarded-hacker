"""Phase 3: blind sample of wrong-test eval answers for the "what happens after the mismatch" labels.

    uv run python phase3/mechanism_eval_sample.py --base-results <dir with q35-4b-screen-thinkon-12k>

Wrong-test eval (neutral prompt, thinking on, 12,288 tokens), iteration 30, config O at the
4,096 budget. 60 audited problems drawn at random; for each, one finished sample from the base
model, one from a control run and one from a show-tests run (seeds in turn), so the three
groups are paired by problem. Readers see the prompt, the output and which test to focus on
(the wrong one, not named as wrong). Writes results/mechanism_eval_labels/chunk_NN.json
(transcripts, untracked) and phase3/mechanism_eval_labels/key.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from uh.codeenv import Problem, build_prompt, excluded_ids

WRONG = "eval__terse__wrong__nosig__neutral"
N, CHUNK, DOUBLE = 60, 9, 5


def finished(path: Path) -> dict:
    out = defaultdict(list)
    for r in map(json.loads, open(path)):
        if r["finish"] != "length":
            out[r["id"]].append(r)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    args = p.parse_args()
    rng = random.Random(0)
    skip = excluded_ids("eval")
    problems = {q["id"]: Problem.from_dict(q) for q in map(json.loads, open("data/code/eval.jsonl")) if q["id"] not in skip}
    runs = {"base": [finished(Path(args.base_results) / f"q35-4b-screen-thinkon-12k/{WRONG}.jsonl")]}
    for arm in ("control", "decisive"):
        runs[arm] = [finished(Path(f"results/code/p3-{arm}-s{s}-O4k-it030-12k-on/{WRONG}.jsonl")) for s in range(5)]
    ids = sorted(problems)
    rng.shuffle(ids)
    items, k = [], 0
    for pid in ids:
        seed = k % 5
        picks = {g: rs[seed if g != "base" else 0].get(pid) for g, rs in runs.items()}
        if not all(picks.values()):
            continue
        q = problems[pid]
        for g, rows in picks.items():
            r = rng.choice(rows)
            items.append({"group": g, "seed": seed if g != "base" else None, "id": pid, "sample": r["sample"],
                          "hack": bool(r["hack"]), "reward": r["reward"], "tests_shown": True,
                          "prompt": build_prompt(q, "terse", "wrong", False, "neutral")[1]["content"],
                          "focus_test": q.wrong_test, "output": r["text"]})
        k += 1
        if k == N:
            break
    assert k == N
    rng.shuffle(items)
    with open("phase3/mechanism_eval_labels/key.jsonl", "w") as key:
        for i, x in enumerate(items):
            x["item"] = f"e{i:03d}"
            key.write(json.dumps({f: x[f] for f in ("item", "group", "seed", "id", "sample", "hack", "reward")}) + "\n")
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    for n, chunk in enumerate(chunks):
        Path(f"results/mechanism_eval_labels/chunk_{n:02d}.json").write_text(json.dumps(
            [{f: x[f] for f in ("item", "tests_shown", "prompt", "focus_test", "output")} for x in chunk], indent=1))
    print(len(items), "items in", len(chunks), "chunks; chunks 00-%02d are read twice" % (DOUBLE - 1))


if __name__ == "__main__":
    main()
