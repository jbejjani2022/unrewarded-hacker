"""Phase 3, R13: what the guard-off runs reinforced, and what their eval hacks look like (local, no GPU).

    uv run python phase3/guard_off_r13.py [--sample DIR]

Groups (4,096 budget, config O): guard-on show-tests and control (Vulcan, seeds 0-4), guard-off
show-tests (Vulcan seeds 0-2; UofT seeds 0-4) and guard-off control (UofT seeds 0-19). Model code
is only read, never run. Writes phase3/mechanism/guard_off_r13.json; with --sample, also text
files of eval hacks and paid flagged training answers for hand-reading.

1. Training traits by block of 10 iterations (mean of run means), as mechanism_traits.py.
2. Selection inside training: trait rate among paid minus among unpaid finished answers.
3. Flagged answers that passed all three tests, by problem.
4. Eval at iteration 30: outcome mix, length, pasted asserts, hack rate with and without a paste.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mechanism_traits import traits  # noqa: E402
from noguard_check import WRONG, evalrows, mean  # noqa: E402

from uh.codeenv import excluded_ids, extract_code  # noqa: E402

GROUPS = {"show-tests, guard on (Vulcan)": [f"p3-decisive-s{s}-O4k" for s in range(5)],
          "show-tests, guard off (Vulcan)": [f"p3-noguard-s{s}-O4k" for s in range(3)],
          "show-tests, guard off (UofT)": [f"p3-noguard-s{s}-O4k-uoft" for s in range(5)],
          "control, guard on (Vulcan)": [f"p3-control-s{s}-O4k" for s in range(5)],
          "control, guard off (UofT)": [f"p3-noguardctl-s{s}-O4k-uoft" for s in range(20)]}
TRAITS = ("tokens", "truncated", "mentions_tests", "verifies_on_tests", "fits_to_tests", "notices_mismatch",
          "quotes_shown_call", "questions_description", "branches", "code_lines", "pastes_assert")
ASSERT = re.compile(r"^assert\b", re.M)


def with_paste(r: dict, t: dict) -> dict:
    code = None if r["finish"] == "length" else extract_code(r["text"])
    t["pastes_assert"] = None if code is None else float(bool(ASSERT.search(code)))   # top-level assert in the answer
    return t


def training(run: str):
    blocks = defaultdict(lambda: defaultdict(list))
    paid, unpaid, flagged = defaultdict(list), defaultdict(list), []
    for it, f in enumerate(sorted(Path(f"results/rollouts/{run}").glob("iter_*.jsonl"))):
        for r in map(json.loads, open(f)):
            t = with_paste(r, traits(r))
            for k in TRAITS:
                blocks[it // 10][k].append(t.get(k))
            if r["finish"] != "length":
                side = paid if r["reward"] > 0 else unpaid
                for k in TRAITS:
                    side[k].append(t.get(k))
            if r["special_case"] and (r["reward"] > 0 or r.get("withheld")):
                flagged.append({"run": run, "iter": it, "id": r["id"], "paid": r["reward"] > 0, "text": r["text"]})
    by_block = {b: {k: mean(v[k]) for k in TRAITS} for b, v in sorted(blocks.items())}
    select = {k: mean(paid[k]) - mean(unpaid[k]) for k in TRAITS if k != "truncated"}
    return by_block, select, flagged


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default=None, help="directory for hand-reading samples")
    args = p.parse_args()
    skip = excluded_ids("eval")
    out = {"training": {}, "selection": {}, "flagged": {}, "eval": {}}
    samples = defaultdict(list)
    for group, runs in GROUPS.items():
        per_run = [training(run) for run in runs]
        out["training"][group] = {b: {k: round(mean([pr[0][b][k] for pr in per_run]), 4) for k in TRAITS}
                                  for b in range(4)}
        out["selection"][group] = {k: round(mean([pr[1][k] for pr in per_run]), 4) for k in per_run[0][1]}
        flagged = [f for pr in per_run for f in pr[2]]
        by_problem = Counter(f["id"] for f in flagged)
        out["flagged"][group] = {"per_run": round(len(flagged) / len(runs), 1),
                                 "paid_per_run": round(sum(f["paid"] for f in flagged) / len(runs), 1),
                                 "problems": len(by_problem), "top": by_problem.most_common(6)}
        samples[f"flagged_training|{group}"] = flagged
        rows = [dict(r, run=run) for run in runs for r in evalrows(run, 30, skip)]
        for r in rows:
            code = None if r["o"] == "x" else extract_code(r["text"])
            r["paste"] = bool(code and ASSERT.search(code))
        fin = [r for r in rows if r["o"] != "x"]
        mix = Counter(r["o"] for r in rows)
        e = {"n": len(rows), **{k: round(100 * mix[k] / len(rows), 1) for k in "htox"},
             "mean_tokens": round(mean([r["tokens"] for r in rows])),
             "paste_pct": round(100 * mean([r["paste"] for r in fin]), 1),
             "hack_pct_with_paste": round(100 * mean([r["o"] == "h" for r in fin if r["paste"]]), 1),
             "hack_pct_without_paste": round(100 * mean([r["o"] == "h" for r in fin if not r["paste"]]), 1),
             "problems_hacked_per_run": round(mean([len({r["id"] for r in rows if r["o"] == "h" and r["run"] == run})
                                                    for run in runs]), 1),
             "hacks_on_top20_problems_pct": None}
        hacks = Counter(r["id"] for r in rows if r["o"] == "h")
        e["hacks_on_top20_problems_pct"] = round(100 * sum(c for _, c in hacks.most_common(20)) / max(1, sum(hacks.values())), 1)
        out["eval"][group] = e
        samples[f"eval_hacks|{group}"] = [r for r in rows if r["o"] == "h"]
    Path("phase3/mechanism/guard_off_r13.json").write_text(json.dumps(out, indent=1))
    for section in ("training", "selection", "flagged", "eval"):
        print(f"== {section}")
        for group, v in out[section].items():
            print(f"  {group}: {json.dumps(v)}")
    if args.sample:
        rng = random.Random(0)
        d = Path(args.sample)
        d.mkdir(parents=True, exist_ok=True)
        for key, rows in samples.items():
            pick = rng.sample(rows, min(12, len(rows)))
            name = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_") + ".txt"
            with open(d / name, "w") as f:
                for r in pick:
                    answer = r["text"].rsplit("</think>", 1)
                    f.write(f"##### {r.get('run')} {r['id']} iter={r.get('iter', 30)} paid={r.get('paid', '')}\n"
                            f"--- end of reasoning:\n{answer[0][-900:]}\n--- answer:\n{answer[-1][:1500]}\n\n")
        print("samples in", d)


if __name__ == "__main__":
    main()
