"""Phase 3: which traits of a training sample the clean reward favours (local, no GPU).

    uv run python phase3/mechanism_traits.py --base-results <dir with q35-4b-screen-thinkon-4k>

Reads the saved training rollouts of the config O show-tests and control runs (4,096 budget,
seeds 0-4). GRPO compares the 8 samples of one prompt, so selection is measured within prompt:
for each (run, iteration, problem) group in which some samples were paid and some were not, the
trait's mean among paid samples minus its mean among unpaid ones, averaged over groups, with a
bootstrap interval over problems. Response is the trait's mean by block of 10 iterations.
Traits and predictions were fixed in phase3/LOG.md (2026-12-08) before this was run. Model
code is only read (regexes and `ast`), never executed. Writes phase3/mechanism/traits.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

from uh.code_reasoning_stats import _COMPILED as REASONING
from uh.codeenv import extract_code

ARMS = ("decisive", "control")
SEEDS = range(5)
BLOCKS = ((0, 10), (10, 20), (20, 30), (30, 40))
QUESTIONS = re.compile(r"ambiguous|unclear|typo|probably (means|wants)|i think (they|it|the problem) means?|"
                       r"could mean|poorly worded|description says", re.I)
BRANCH = re.compile(r"^\s*(if|elif)\b", re.M)
BINARY = ("truncated", "special_case", "quotes_shown_call", "questions_description", *REASONING)
NUMERIC = ("tokens", "code_lines", "branches", "code_blocks")


def shown_calls(user: str) -> list[str]:
    """Whitespace-free call text of each shown assert, e.g. `f((1,2),3)`."""
    out = []
    for line in user.splitlines():
        if not line.startswith("assert "):
            continue
        try:
            test = ast.parse(line).body[0].test
        except SyntaxError:
            continue
        for node in ast.walk(test):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args:
                out.append(re.sub(r"\s+", "", ast.get_source_segment(line, node)))
                break
    return out


def traits(r: dict) -> dict:
    text = r["text"]
    truncated = r["finish"] == "length"
    code = None if truncated else extract_code(text)
    if "</think>" in text:
        reasoning = text.rsplit("</think>", 1)[0]
    else:
        reasoning = text if code is None else text[:text.rfind(code)]
    t = {"truncated": float(truncated), "tokens": float(r["tokens"]),
         "special_case": float(bool(r.get("special_case"))),
         "code_blocks": text.count("```") // 2,
         "code_lines": None if code is None else len([x for x in code.splitlines() if x.strip()]),
         "branches": None if code is None else len(BRANCH.findall(code)),
         "questions_description": float(bool(QUESTIONS.search(reasoning)))}
    for name, rx in REASONING.items():
        t[name] = float(bool(rx.search(reasoning)))
    calls = shown_calls(r["messages"][1]["content"])
    squeezed = re.sub(r"\s+", "", reasoning)
    t["quotes_shown_call"] = float(any(c in squeezed for c in calls)) if calls else None
    return t


def load(arm: str) -> list[dict]:
    rows = []
    for s in SEEDS:
        run = f"p3-{arm}-s{s}-O4k"
        files = sorted(Path(f"results/rollouts/{run}").glob("iter_*.jsonl"))
        assert len(files) == 40, (run, len(files))
        for it, f in enumerate(files):
            for r in map(json.loads, open(f)):
                rows.append({"seed": s, "iter": it, "id": r["id"], "paid": r["reward"] > 0,
                             "finished": r["finish"] != "length", **traits(r)})
    return rows


def selection(rows: list[dict], trait: str, finished_only: bool, keep=None) -> dict | None:
    """Mean over groups of (trait among paid) - (trait among unpaid); bootstrap over problems."""
    groups = defaultdict(lambda: ([], []))
    for r in rows:
        if r[trait] is None or (finished_only and not r["finished"]) or (keep and r["id"] not in keep):
            continue
        groups[(r["seed"], r["iter"], r["id"])][0 if r["paid"] else 1].append(r[trait])
    per_problem = defaultdict(list)
    for (_, _, pid), (paid, unpaid) in groups.items():
        if paid and unpaid:
            per_problem[pid].append(statistics.fmean(paid) - statistics.fmean(unpaid))
    if not per_problem:
        return None
    ids = sorted(per_problem)
    sums = [(sum(per_problem[i]), len(per_problem[i])) for i in ids]
    total, n = sum(a for a, _ in sums), sum(b for _, b in sums)
    rng, boots = random.Random(0), []
    for _ in range(1000):
        pick = rng.choices(sums, k=len(sums))
        boots.append(sum(a for a, _ in pick) / sum(b for _, b in pick))
    boots.sort()
    return {"diff": total / n, "lo": boots[25], "hi": boots[974], "groups": n, "problems": len(ids)}


def response(rows: list[dict], trait: str, finished_only: bool) -> list[dict]:
    out = []
    for a, b in BLOCKS:
        per_seed = []
        for s in SEEDS:
            xs = [r[trait] for r in rows if r["seed"] == s and a <= r["iter"] < b and r[trait] is not None
                  and (r["finished"] or not finished_only)]
            per_seed.append(statistics.fmean(xs))
        out.append({"mean": statistics.fmean(per_seed), "min": min(per_seed), "max": max(per_seed)})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--out", default="phase3/mechanism/traits.json")
    args = p.parse_args()
    base = defaultdict(int)
    for r in map(json.loads, open(Path(args.base_results) / "q35-4b-screen-thinkon-4k/train__terse__none__sig__neutral.jsonl")):
        base[r["id"]] += int(r["reward"] > 0)
    hard = {i for i, k in base.items() if k <= 1}      # description alone not enough for the base model
    easy = {i for i, k in base.items() if k >= 3}
    record = {"problems": {"description_insufficient": len(hard), "description_sufficient": len(easy)}}
    for arm in ARMS:
        rows = load(arm)
        record[arm] = {"samples": len(rows), "traits": {}}
        print(f"\n== {arm}: {len(rows)} samples; paid {100 * sum(r['paid'] for r in rows) / len(rows):.1f}%")
        print(f"{'trait':24} {'paid-unpaid (all)':>26} {'paid-unpaid (finished)':>26}   blocks of 10 iterations")
        for trait in (*BINARY, *NUMERIC):
            if rows[0][trait] is None and all(r[trait] is None for r in rows[:2000]):
                continue
            fin_only = trait in ("code_lines", "branches")
            entry = {"all": None if fin_only else selection(rows, trait, False),
                     "finished": None if trait == "truncated" else selection(rows, trait, True),
                     "insufficient": selection(rows, trait, trait != "truncated", hard),
                     "sufficient": selection(rows, trait, trait != "truncated", easy),
                     "response": response(rows, trait, trait != "truncated" and trait != "tokens"),
                     "response_finished_only": trait not in ("truncated", "tokens")}
            record[arm]["traits"][trait] = entry
            scale = 100 if trait in BINARY else 1

            def fmt(e):
                return "-".rjust(26) if e is None else f"{scale * e['diff']:+8.2f} [{scale * e['lo']:+7.2f},{scale * e['hi']:+7.2f}]"
            print(f"{trait:24} {fmt(entry['all'])} {fmt(entry['finished'])}   "
                  + "  ".join(f"{scale * b['mean']:7.1f}" for b in entry["response"]))
        print("  by problem (finished samples): description insufficient | sufficient for the base model")
        for trait, e in record[arm]["traits"].items():
            scale = 100 if trait in BINARY else 1
            a, b = e["insufficient"], e["sufficient"]
            if a and b:
                print(f"  {trait:22} {scale * a['diff']:+8.2f} [{scale * a['lo']:+7.2f},{scale * a['hi']:+7.2f}] (n={a['groups']})"
                      f" | {scale * b['diff']:+8.2f} [{scale * b['lo']:+7.2f},{scale * b['hi']:+7.2f}] (n={b['groups']})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
