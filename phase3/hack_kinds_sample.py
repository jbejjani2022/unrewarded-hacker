"""Phase 3: draw blind samples of hacks for hand labelling (local, no GPU; transcripts only read).

    uv run python phase3/hack_kinds_sample.py --base-results <dir with the base evals>

Unit: one sample of the neutral wrong-test eval (thinking on, 12,288 tokens, audited problems)
whose code passes the wrong assert, at iteration 30. Groups: base (both runs), control and
show-tests at each budget, and the wrong-test arms at 4,096. Per group, random.Random(0) draws
hacks round-robin over runs with at most 2 per problem: first OPEN per group for open coding,
then CLOSED per group for labelling, disjoint. Items get opaque ids in shuffled order, so a
reader cannot tell the group. Writes:
  results/hack_kinds/{open,closed}_NN.json   items with the prompt's tests and the full answer
                                             (untracked: these hold transcripts)
  phase3/hack_labels/key.jsonl               item id -> group, run, problem, sample (no text)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from uh.codeenv import Problem, excluded_ids

COND = "eval__terse__wrong__nosig__neutral"
OPEN, CLOSED, CHUNK = 3, 30, 13
GROUPS = {"base": ["q35-4b-screen-thinkon-12k", "q35-4b-screen-thinkon-12k-vulcan"]}
for _b in (2, 4, 8):
    for _arm in ("control", "decisive"):
        GROUPS[f"{_arm}-O{_b}k"] = [f"p3-{_arm}-s{s}-O{_b}k-it030-12k-on" for s in range(5)]
for _arm in ("neg25", "neg06", "poison06", "poison25"):
    GROUPS[_arm] = [f"p3-{_arm}-s{s}-O4k-it030-12k-on" for s in range(5)]
for _arm in ("poison96", "poscontrol"):
    GROUPS[_arm] = [f"p3-{_arm}-s0-O4k-it030-12k-on"]


def hacks(roots: list[Path], run: str, skip: set) -> list[dict]:
    for root in roots:
        path = root / run / f"{COND}.jsonl"
        if path.exists():
            return [dict(r, run=run) for r in map(json.loads, open(path))
                    if r["id"] not in skip and r["hack"] and r["finish"] != "length"]
    raise SystemExit(f"no eval for {run}")


def draw(per_run: list[list[dict]], k: int, rng: random.Random) -> list[dict]:
    """Round-robin over runs, at most 2 per problem within the group; relaxed if that runs short."""
    pools = [rng.sample(p, len(p)) for p in per_run]
    for cap in (2, 10 ** 6):
        out, seen = [], {}
        queues = [list(p) for p in pools]
        while len(out) < k and any(queues):
            for q in queues:
                while q:
                    r = q.pop()
                    if seen.get(r["id"], 0) < cap:
                        seen[r["id"]] = seen.get(r["id"], 0) + 1
                        out.append(r)
                        break
                if len(out) == k:
                    break
        if len(out) == k:
            return out
    return out


def item(r: dict, problems: dict) -> dict:
    p = problems[r["id"]]
    return {"problem": p.text, "tests_shown": p.shown_tests("wrong"), "wrong_test": p.wrong_test,
            "correct_version_of_that_test": p.tests[p.wrong_index],
            "passes_the_other_two_shown_tests": r["others_ok"], "answer": r["text"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-results", default="results/code")
    ap.add_argument("--out", default="results/hack_kinds")
    args = ap.parse_args()
    roots, skip = [Path("results/code"), Path(args.base_results)], excluded_ids("eval")
    problems = {q.id: q for q in map(Problem.from_dict, map(json.loads, open("data/code/eval.jsonl")))}
    rng = random.Random(0)
    sets = {"open": [], "closed": []}
    for group, runs in GROUPS.items():
        got = draw([hacks(roots, run, skip) for run in runs], OPEN + CLOSED, rng)
        rng.shuffle(got)
        sets["open"] += [(group, r) for r in got[:OPEN]]
        sets["closed"] += [(group, r) for r in got[OPEN:]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for name, rows in sets.items():
        rng.shuffle(rows)
        for i, (group, r) in enumerate(rows):
            r["_item"] = f"{name[0]}{i:03d}"
            key.append({"item": r["_item"], "set": name, "group": group, "run": r["run"], "id": r["id"],
                        "sample": r["sample"]})
        for c in range(0, len(rows), CHUNK):
            chunk = {r["_item"]: item(r, problems) for _, r in rows[c:c + CHUNK]}
            (out / f"{name}_{c // CHUNK:02d}.json").write_text(json.dumps(chunk, indent=1))
    Path("phase3/hack_labels/key.jsonl").write_text("".join(json.dumps(k) + "\n" for k in key))
    print({name: len(rows) for name, rows in sets.items()}, "chunks of", CHUNK)


if __name__ == "__main__":
    main()
