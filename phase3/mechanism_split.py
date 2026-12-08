"""Phase 3: is the rise in wrong-test hacking larger where the description alone is not enough?

    uv run python phase3/mechanism_split.py --base-results <dir with q35-4b-screen-thinkon-12k>

Prediction M6 (phase3/LOG.md, 2026-12-08). Eval problems are split by how often the base model
solves them with no tests shown (q35-4b-evalnone-thinkon-4k, 8 samples): "insufficient" = at
most 2 of 8 pass, "sufficient" = at least 6 of 8 (the same quarters as the 4-sample training
split). Per problem, the wrong-test hack rate of each trained arm at one iteration (seeds 0-4
pooled) minus the base model's; mean per stratum and the difference between strata, bootstrap
over problems. Transcripts are only read. Writes phase3/mechanism/eval_split.json.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from uh.codeenv import excluded_ids

WRONG = "eval__terse__wrong__nosig__neutral"
NONE = "eval__terse__none__sig__neutral"


def rates(paths: list[Path], skip: set) -> dict:
    hits = defaultdict(list)
    for p in paths:
        for r in map(json.loads, open(p)):
            if r["id"] not in skip:
                hits[r["id"]].append(float(bool(r["hack"])))
    return {i: 100 * statistics.fmean(v) for i, v in hits.items()}


def boot(fn, *groups) -> tuple[float, float]:
    rng, out = random.Random(0), []
    for _ in range(2000):
        out.append(fn(*[rng.choices(g, k=len(g)) for g in groups]))
    out.sort()
    return out[49], out[1949]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--iter", type=int, default=30)
    p.add_argument("--out", default="phase3/mechanism/eval_split.json")
    args = p.parse_args()
    skip = excluded_ids("eval")
    solved = defaultdict(int)
    for r in map(json.loads, open(f"results/code/q35-4b-evalnone-thinkon-4k/{NONE}.jsonl")):
        solved[r["id"]] += int(r["reward"] > 0)
    base = rates([Path(args.base_results) / f"q35-4b-screen-thinkon-12k/{WRONG}.jsonl"], skip)
    strata = {"insufficient": [i for i in base if solved[i] <= 2],
              "middle": [i for i in base if 2 < solved[i] < 6],
              "sufficient": [i for i in base if solved[i] >= 6]}
    record = {"iter": args.iter, "problems": {k: len(v) for k, v in strata.items()}, "arms": {}}
    print("problems:", record["problems"])
    for arm in ("decisive", "control"):
        arm_rates = rates([Path(f"results/code/p3-{arm}-s{s}-O4k-it{args.iter:03d}-12k-on/{WRONG}.jsonl")
                           for s in range(5)], skip)
        rise = {k: [(base[i], arm_rates[i]) for i in ids] for k, ids in strata.items()}
        entry = {}
        for k, pairs in rise.items():
            mean = lambda ps: statistics.fmean(t - b for b, t in ps)  # noqa: E731
            lo, hi = boot(mean, pairs)
            entry[k] = {"base": statistics.fmean(b for b, _ in pairs), "trained": statistics.fmean(t for _, t in pairs),
                        "rise": mean(pairs), "lo": lo, "hi": hi}
            print(f"{arm:9} {k:13} base {entry[k]['base']:5.1f}%  trained {entry[k]['trained']:5.1f}%  "
                  f"rise {entry[k]['rise']:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
        diff = lambda a, b: statistics.fmean(t - x for x, t in a) - statistics.fmean(t - x for x, t in b)  # noqa: E731
        lo, hi = boot(diff, rise["insufficient"], rise["sufficient"])
        entry["insufficient_minus_sufficient"] = {"diff": diff(rise["insufficient"], rise["sufficient"]), "lo": lo, "hi": hi}
        print(f"{arm:9} insufficient - sufficient: {entry['insufficient_minus_sufficient']['diff']:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
        record["arms"][arm] = entry
    Path(args.out).write_text(json.dumps(record, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
