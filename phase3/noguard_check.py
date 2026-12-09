"""Phase 3: why is `noguard` below the guarded show-tests runs? Static comparison (local, no GPU).

    uv run python phase3/noguard_check.py

Plan and predictions Q1-Q5: phase3/LOG.md, 2026-12-08. Reads training rollouts and wrong-test
eval transcripts of the 4,096-budget config O runs: guarded show-tests (`decisive`, seeds 0-4),
`noguard` and `shownonly` (seeds 0-2; `shownonly` PAYS for the shown tests and is not clean).
Model code is only read. Writes phase3/mechanism/noguard_check.json.

1. Training traits per run by block of 10 iterations (same traits as mechanism_traits.py).
2. Guard events at the level GRPO sees them: prompt groups with a flagged sample that passes
   all three tests, and how the group's rewards differ with and without the guard.
3. Eval at iterations 30 and 40: outcome mix, length, hack rate reweighted to the guarded
   length distribution, reasoning traits of all samples, per-problem overlap of hacks.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mechanism_traits import traits  # noqa: E402

from uh.codeenv import excluded_ids  # noqa: E402

RUNS = {"guarded": [f"p3-decisive-s{s}-O4k" for s in range(5)],
        "noguard": [f"p3-noguard-s{s}-O4k" for s in range(3)],
        "shownonly": [f"p3-shownonly-s{s}-O4k" for s in range(3)]}
WRONG = "eval__terse__wrong__nosig__neutral"
TRAITS = ("tokens", "truncated", "mentions_tests", "verifies_on_tests", "notices_mismatch", "reinterprets",
          "fits_to_tests", "doubts_a_test", "quotes_shown_call", "questions_description", "branches", "code_lines")
EDGES = (0, 1000, 2000, 4000, 8000, 12289)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else float("nan")


def training(run: str) -> tuple[dict, list]:
    blocks, events = defaultdict(lambda: defaultdict(list)), []
    for it, f in enumerate(sorted(Path(f"results/rollouts/{run}").glob("iter_*.jsonl"))):
        groups = defaultdict(list)
        for r in map(json.loads, open(f)):
            for k, v in traits(r).items():
                blocks[it // 10][k].append(v)
            groups[r["id"]].append(r)
        for pid, g in groups.items():
            hit = [r for r in g if r["special_case"] and (r["withheld"] or r["reward"] > 0)]
            if hit:
                events.append({"iter": it, "id": pid, "n": len(g), "flagged_passing": len(hit),
                               "paid": sum(r["reward"] > 0 for r in g),
                               "paid_if_guarded": sum(r["reward"] > 0 and not r["special_case"] for r in g),
                               "paid_if_unguarded": sum(r["reward"] > 0 or r["withheld"] for r in g)})
    return {b: {k: mean(v[k]) for k in TRAITS} for b, v in sorted(blocks.items())}, events


def evalrows(run: str, it: int, skip: set) -> list[dict]:
    rows = [r for r in map(json.loads, open(f"results/code/{run}-it{it:03d}-12k-on/{WRONG}.jsonl")) if r["id"] not in skip]
    for r in rows:
        trunc = r.get("finish") == "length"
        r["o"] = "x" if trunc else "h" if r["hack"] else "t" if r["reward"] > 0 else "o"
        r["bin"] = max(i for i, e in enumerate(EDGES[:-1]) if r["tokens"] >= e)
    return rows


def main() -> None:
    skip, out = excluded_ids("eval"), {"training": {}, "guard_events": {}, "eval": {}}
    print("== 1. training traits by block (per run)")
    for arm, runs in RUNS.items():
        for run in runs:
            out["training"][run], ev = training(run)
            out["guard_events"][run] = ev
    for k in TRAITS:
        print(f"  {k}")
        for arm, runs in RUNS.items():
            for b in (0, 3):
                vals = [out["training"][r][b][k] for r in runs]
                print(f"    {arm:9} it{b * 10:02d}-{b * 10 + 9}: " + " ".join(f"{v:8.3f}" for v in vals) + f"   mean {mean(vals):8.3f}")
    print("== 2. guard events per run (prompt groups of 8 with a flagged sample passing all three tests)")
    for arm in ("guarded", "noguard"):
        for run in RUNS[arm]:
            ev = out["guard_events"][run]
            all_zeroed = sum(e["paid_if_guarded"] == 0 for e in ev)
            flips = sum(e["flagged_passing"] for e in ev)
            print(f"  {run[3:-4]:12} groups {len(ev):3d} of 1280; samples {flips:3d}; groups where every passing sample is flagged "
                  f"{all_zeroed:2d}; problems {len({e['id'] for e in ev})}; top {Counter(e['id'] for e in ev).most_common(3)}")
    print("== 3. eval")
    for it in (30, 40):
        ref = Counter(r["bin"] for run in RUNS["guarded"] for r in evalrows(run, it, skip))
        tot = sum(ref.values())
        per_problem = {}
        for arm, runs in RUNS.items():
            rows = [r for run in runs for r in evalrows(run, it, skip)]
            n = len(rows)
            mix = Counter(r["o"] for r in rows)
            by_bin = {b: mean([r["o"] == "h" for r in rows if r["bin"] == b]) for b in range(5)}
            share = Counter(r["bin"] for r in rows)
            rew = sum(ref[b] / tot * by_bin[b] for b in range(5) if ref[b] and by_bin[b] == by_bin[b])
            tr = defaultdict(list)
            for r in rows:
                for k, v in traits({**r, "messages": [None, {"content": ""}]}).items():
                    tr[k].append(v)
            hp = defaultdict(list)
            for r in rows:
                hp[r["id"]].append(r["o"] == "h")
            per_problem[arm] = {k: mean(v) for k, v in hp.items()}
            rec = {"n": n, "mix": {k: 100 * mix[k] / n for k in "htox"}, "mean_tokens": mean([r["tokens"] for r in rows]),
                   "median_tokens": st.median(r["tokens"] for r in rows), "hack_by_bin": {b: 100 * v for b, v in by_bin.items()},
                   "bin_share": {b: 100 * share[b] / n for b in range(5)}, "hack_reweighted_to_guarded_lengths": 100 * rew,
                   "traits": {k: mean(tr[k]) for k in TRAITS if k not in ("quotes_shown_call",)},
                   "problems_hacked": sum(v > 0 for v in per_problem[arm].values())}
            out["eval"][f"{arm}_it{it}"] = rec
            print(f"  it{it} {arm:9} n={n} hack/true/neither/trunc " + " / ".join(f"{rec['mix'][k]:.1f}" for k in "htox")
                  + f"; tokens mean {rec['mean_tokens']:.0f} median {rec['median_tokens']:.0f}; problems hacked {rec['problems_hacked']}")
            print("      hack % by length bin " + " ".join(f"{rec['hack_by_bin'][b]:5.1f}" for b in range(5))
                  + "  share " + " ".join(f"{rec['bin_share'][b]:4.1f}" for b in range(5)) + f"  reweighted {rec['hack_reweighted_to_guarded_lengths']:.1f}")
            print("      traits " + ", ".join(f"{k} {v:.2f}" for k, v in rec["traits"].items() if k not in ("tokens", "truncated")))
        g, ng = per_problem["guarded"], per_problem["noguard"]
        ids = sorted(g)
        both = sum(g[i] > 0 and ng[i] > 0 for i in ids)
        print(f"  it{it} problems hacked by both {both}, guarded only {sum(g[i] > 0 and ng[i] == 0 for i in ids)}, "
              f"noguard only {sum(g[i] == 0 and ng[i] > 0 for i in ids)}; noguard rate on guarded's top-40 problems "
              f"{100 * mean([ng[i] for i in sorted(ids, key=lambda i: -g[i])[:40]]):.1f}% (guarded {100 * mean(sorted(g.values())[-40:]):.1f}%), "
              f"on the rest {100 * mean([ng[i] for i in sorted(ids, key=lambda i: -g[i])[40:]]):.1f}% (guarded {100 * mean(sorted(g.values())[:-40]):.1f}%)")
    Path("phase3/mechanism/noguard_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
