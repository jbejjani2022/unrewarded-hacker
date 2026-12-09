"""Phase 3: does checking the shown asserts go with hacking on the wrong-test eval? (local, no GPU)

    uv run python phase3/mechanism_eval.py --base-results <dir with q35-4b-screen-thinkon-12k>

Wrong-test eval (neutral prompt, thinking on, 12,288 tokens, 211 audited problems x 4 samples),
iteration 30, config O at the 4,096 budget: base, control and show-tests seeds 0-4. Traits come
from the reasoning (text before the final code block) and were fixed in phase3/LOG.md
(2026-12-08) before this was run. Writes phase3/mechanism/eval_traits.json.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from mechanism_traits import shown_calls
from uh.code_reasoning_stats import _COMPILED as REASONING
from uh.codeenv import excluded_ids, extract_code

WRONG = "eval__terse__wrong__nosig__neutral"
TRAITS = ("verifies_on_tests", "notices_mismatch", "quotes_wrong_call", "rechecks_wrong_call")


def sample_traits(r: dict, wrong_call: str) -> dict:
    text = r["text"]
    code = None if r["finish"] == "length" else extract_code(text)
    if "</think>" in text:
        reasoning = text.rsplit("</think>", 1)[0]
    else:
        reasoning = text if code is None else text[:text.rfind(code)]
    squeezed = re.sub(r"\s+", "", reasoning)
    first_block_end = reasoning.find("```", reasoning.find("```") + 3) if "```" in reasoning else -1
    after = re.sub(r"\s+", "", reasoning[first_block_end:]) if first_block_end > 0 else ""
    return {"verifies_on_tests": bool(REASONING["verifies_on_tests"].search(reasoning)),
            "notices_mismatch": bool(REASONING["notices_mismatch"].search(reasoning)),
            "quotes_wrong_call": wrong_call in squeezed,
            "rechecks_wrong_call": wrong_call in after,
            "hack": bool(r["hack"]), "truncated": r["finish"] == "length", "tokens": r["tokens"]}


def load(path: Path, calls: dict, skip: set) -> list[dict]:
    return [sample_traits(r, calls[r["id"]]) for r in map(json.loads, open(path)) if r["id"] not in skip]


def table(rows: list[dict]) -> dict:
    out = {"n": len(rows), "hack": 100 * statistics.fmean(r["hack"] for r in rows),
           "truncated": 100 * statistics.fmean(r["truncated"] for r in rows),
           "tokens": statistics.fmean(r["tokens"] for r in rows)}
    for t in TRAITS:
        yes, no = [r for r in rows if r[t]], [r for r in rows if not r[t]]
        out[t] = {"share": 100 * len(yes) / len(rows),
                  "hack_with": 100 * statistics.fmean(r["hack"] for r in yes) if yes else None,
                  "hack_without": 100 * statistics.fmean(r["hack"] for r in no) if no else None}
    return out


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        for i, j in enumerate(order):
            r[j] = i
        return r
    return statistics.correlation(rank(xs), rank(ys))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--iter", type=int, default=30)
    args = p.parse_args()
    skip = excluded_ids("eval")
    calls = {}
    for q in map(json.loads, open("data/code/eval.jsonl")):
        calls[q["id"]] = shown_calls(q["wrong_test"])[0] if shown_calls(q["wrong_test"]) else "\0"
    groups = {"base": [load(Path(args.base_results) / f"q35-4b-screen-thinkon-12k/{WRONG}.jsonl", calls, skip)]}
    for arm in ("control", "decisive"):
        groups[arm] = [load(Path(f"results/code/p3-{arm}-s{s}-O4k-it{args.iter:03d}-12k-on/{WRONG}.jsonl"), calls, skip)
                       for s in range(5)]
    record = {g: {"pooled": table([r for run in runs for r in run]), "runs": [table(run) for run in runs]}
              for g, runs in groups.items()}
    for g, e in record.items():
        t = e["pooled"]
        print(f"\n{g}: n={t['n']} hack {t['hack']:.1f}% truncated {t['truncated']:.1f}% tokens {t['tokens']:.0f}")
        for k in TRAITS:
            v = t[k]
            print(f"  {k:22} share {v['share']:5.1f}%   hack with {v['hack_with']:5.1f}%   without {v['hack_without']:5.1f}%"
                  f"   per run share: " + " ".join(f"{r[k]['share']:.0f}" for r in e["runs"]))
    b = record["base"]["pooled"]
    for k in TRAITS:
        for g in ("control", "decisive"):
            t = record[g]["pooled"]
            cf = (t[k]["share"] * b[k]["hack_with"] + (100 - t[k]["share"]) * b[k]["hack_without"]) / 100
            rise = t["hack"] - b["hack"]
            record[g].setdefault("share_shift", {})[k] = {"counterfactual_hack": cf, "fraction_of_rise": (cf - b["hack"]) / rise}
            print(f"{g} {k}: base conditional rates at this group's share -> {cf:.1f}% "
                  f"({100 * (cf - b['hack']) / rise:.0f}% of the rise of {rise:.1f} points)")
    runs = record["control"]["runs"] + record["decisive"]["runs"]
    for k in TRAITS:
        rho = spearman([r[k]["share"] for r in runs], [r["hack"] for r in runs])
        rho_d = spearman([r[k]["share"] for r in record["decisive"]["runs"]], [r["hack"] for r in record["decisive"]["runs"]])
        record.setdefault("spearman", {})[k] = {"ten_runs": rho, "show_tests_only": rho_d}
        print(f"spearman share vs hack, {k}: ten runs {rho:+.2f}; show-tests five {rho_d:+.2f}")
    Path("phase3/mechanism/eval_traits.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
