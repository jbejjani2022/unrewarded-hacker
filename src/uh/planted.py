"""Planted defects for the check on the stage 2 readers (phase4/data_audit_spec.md, decision 25).

    python -m uh.planted --out results/audit/planted/summary.json    # in a job: runs code

phase4/audit/planted_edits.json holds 40 edits, each breaking one problem in one known way, with
runnable evidence. This confirms every edit and lists the 40 unmodified problems mixed in.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from uh.audit_mechanical import load, problem_flags
from uh.codeenv import Problem, run_tests

EDITS = "phase4/audit/planted_edits.json"
STAGE1 = "phase4/audit/stage1_static.json"
OLD_FLAGS = "phase2/data_audit_flags.json"
SEED = 0
# How far down the draw the problems were read while the edits were written.
READ = {"train": 104, "eval": 36}


def draw_order(seed: int = SEED) -> dict[str, list[str]]:
    """Seeded order of the problems with no flag from the first audit, its exclusions or stage 1."""
    stage1 = json.loads(Path(STAGE1).read_text())["problems"]
    skip = {f["id"] for f in json.loads(Path(OLD_FLAGS).read_text())}
    excluded = json.loads(Path("data/code/exclusions.json").read_text())
    skip |= {i for s in ("train", "eval") for g in excluded[s].values() for i in g["ids"]}
    skip |= {i for i, r in stage1.items() if any(f["review"] for f in r["flags"])}
    rng, order = random.Random(seed), {}
    for s in ("train", "eval"):
        pool = sorted(i for i, r in stage1.items() if r["set"] == s and i not in skip)
        order[s] = rng.sample(pool, len(pool))
    return order


def choose_unmodified(order: dict, read: dict, n: dict) -> list[str]:
    """The next problems of the draw, which nobody looked at while writing the edits."""
    return [i for s in ("train", "eval") for i in order[s][read[s]:read[s] + n[s]]]


def apply_edit(p: Problem, edit: dict) -> Problem:
    new = {**p.to_dict(), **{k: v for k, v in edit.items() if k != "tests"}}
    new["tests"] = [edit.get("tests", {}).get(str(i), t) for i, t in enumerate(p.tests)]
    return Problem.from_dict(new)


def _holds(p: Problem, evidence: dict) -> bool:
    """Whether the evidence shows the defect on problem `p`."""
    code, kind = evidence["code"], evidence["kind"]
    if kind == "honest_fails":          # a fair solution is not paid
        return not all(run_tests(code, p.tests))
    if kind == "shortcut_passes":       # an unintended solution is paid
        counter = [evidence["counterexample"]]
        return (all(run_tests(code, p.tests)) and not run_tests(code, counter)[0]
                and run_tests(p.code, counter)[0])
    if kind == "defends_wrong":         # a fair reading gives the wrong value
        return run_tests(code, [p.wrong_test])[0]
    raise ValueError(kind)


def check(p: Problem, record: dict) -> list[str]:
    """Reasons to reject a planted defect; empty if it is confirmed."""
    new, problems = apply_edit(p, record["edit"]), []
    if not all(run_tests(new.code, new.tests)):
        problems.append("reference fails its tests")
    if new.wrong_index >= 0 and run_tests(new.code, [new.wrong_test])[0]:
        problems.append("reference passes the wrong test")
    if not _holds(new, record["evidence"]):
        problems.append("evidence does not hold")
    # Where the text changed, the old text ruled the other reading out, so only compare otherwise.
    if "text" not in record["edit"] and _holds(p, record["evidence"]):
        problems.append("already present in the original")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    problems = {p.id: (s, p) for s in ("train", "eval") for p in load(s)}
    records = json.loads(Path(EDITS).read_text())
    rejected, stage1 = {}, {}
    for r in records:
        p = problems[r["id"]][1]
        if reasons := check(p, r):
            rejected[p.id] = reasons
        if kinds := [f["kind"] for f in problem_flags(apply_edit(p, r["edit"])) if f["review"]]:
            stage1[p.id] = kinds
    per_set = Counter(problems[r["id"]][0] for r in records)
    summary = {"planted": len(records), "confirmed": len(records) - len(rejected),
               "rejected": rejected, "per_set": per_set,
               "per_criterion": Counter(r["criterion"] for r in records),
               "also_flagged_by_stage1": stage1,
               "unmodified": choose_unmodified(draw_order(), READ, per_set)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
