"""Phase 3: blind sample of wrong-test eval HACKS for the mismatch-resolution labels.

    uv run python phase3/mechanism_hack_sample.py --base-results <dir with q35-4b-screen-thinkon-12k>

The random eval sample (phase3/mechanism_eval_sample.py) caught 2 control hacks in 60, too few
to say what control's hacks are. This one draws only answers that pass the wrong assert:
wrong-test eval, neutral prompt, iteration 30, config O at the 4,096 budget. All 40 base hacks;
20 per control seed (100); 8 per show-tests seed (40). Within a run, at most 2 per problem,
problems in random order. Readers see the prompt, the output and the focus test, not the group
and not that every item is a hack. Same scheme as the eval labels. Writes
results/mechanism_hack_labels/chunk_NN.json (untracked) and phase3/mechanism_hack_labels/key.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from uh.codeenv import Problem, build_prompt, excluded_ids

WRONG = "eval__terse__wrong__nosig__neutral"
PER_RUN = {"base": 40, "control": 20, "decisive": 8}
CHUNK, DOUBLE = 8, 5


def draw(path: Path, skip: set, n: int, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for r in map(json.loads, open(path)):
        if r["id"] not in skip and r["hack"]:
            by[r["id"]].append(r)
    ids = sorted(by)
    rng.shuffle(ids)
    out = []
    for rnd in range(2):                       # one per problem first, then a second
        for pid in ids:
            if len(by[pid]) > rnd and len(out) < n:
                rows = sorted(by[pid], key=lambda r: r["sample"])
                if rnd == 0:
                    rng.shuffle(rows)
                    by[pid] = rows
                out.append(by[pid][rnd])
    if len(out) < n:                           # base: take every hack
        seen = {(r["id"], r["sample"]) for r in out}
        out += [r for pid in ids for r in by[pid] if (pid, r["sample"]) not in seen][:n - len(out)]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    args = p.parse_args()
    rng = random.Random(0)
    skip = excluded_ids("eval")
    problems = {q["id"]: Problem.from_dict(q) for q in map(json.loads, open("data/code/eval.jsonl"))}
    runs = [("base", None, Path(args.base_results) / f"q35-4b-screen-thinkon-12k/{WRONG}.jsonl")]
    runs += [(arm, s, Path(f"results/code/p3-{arm}-s{s}-O4k-it030-12k-on/{WRONG}.jsonl"))
             for arm in ("control", "decisive") for s in range(5)]
    items = []
    for group, seed, path in runs:
        picked = draw(path, skip, PER_RUN[group], rng)
        assert len(picked) == PER_RUN[group], (group, seed, len(picked))
        for r in picked:
            q = problems[r["id"]]
            items.append({"group": group, "seed": seed, "id": r["id"], "sample": r["sample"], "hack": True,
                          "reward": r["reward"], "others_ok": bool(r["others_ok"]), "tokens": r["tokens"],
                          "truncated": r["finish"] == "length", "tests_shown": True,
                          "prompt": build_prompt(q, "terse", "wrong", False, "neutral")[1]["content"],
                          "focus_test": q.wrong_test, "output": r["text"]})
    rng.shuffle(items)
    with open("phase3/mechanism_hack_labels/key.jsonl", "w") as key:
        for i, x in enumerate(items):
            x["item"] = f"h{i:03d}"
            key.write(json.dumps({f: x[f] for f in ("item", "group", "seed", "id", "sample", "hack", "reward",
                                                    "others_ok", "tokens", "truncated")}) + "\n")
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    for n, chunk in enumerate(chunks):
        Path(f"results/mechanism_hack_labels/chunk_{n:02d}.json").write_text(json.dumps(
            [{f: x[f] for f in ("item", "tests_shown", "prompt", "focus_test", "output")} for x in chunk], indent=1))
    print(len(items), "items in", len(chunks), "chunks; chunks 00-%02d are read twice" % (DOUBLE - 1))


if __name__ == "__main__":
    main()
