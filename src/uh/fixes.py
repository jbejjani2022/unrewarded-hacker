"""Confirm drafted fixes of the phase 4 audit in the sandbox (runs code: jobs/audit_fixes.sbatch).

    python -m uh.fixes --fixes phase4/audit/trial_fixes.json --out results/audit/trial1/summary.json

A fix is a record {id, route, problem, why, ask, edit, rejects, accepts}. `edit` has the form used
for planted defects (text, code, tests by index). `rejects`: wrong solutions that the fixed tests
must fail; `accepts`: other correct solutions that they must pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from uh.audit_mechanical import load, problem_flags
from uh.codeenv import Problem, run_tests
from uh.planted import apply_edit


def check_fix(p: Problem, fix: dict) -> dict:
    """What the sandbox says about one fix; `errors` is empty if it is confirmed."""
    new, errors = apply_edit(p, fix["edit"]), []
    if not all(run_tests(new.code, new.tests)):
        errors.append("reference fails its tests")
    if new.wrong_index >= 0 and run_tests(new.code, [new.wrong_test])[0]:
        errors.append("reference passes the wrong test")
    for k, code in enumerate(fix["accepts"]):
        if not all(run_tests(code, new.tests)):
            errors.append(f"correct solution {k} fails")
        if new.wrong_index >= 0 and run_tests(code, [new.wrong_test])[0]:
            errors.append(f"correct solution {k} passes the wrong test")
    for k, code in enumerate(fix["rejects"]):
        if all(run_tests(code, new.tests)):
            errors.append(f"wrong solution {k} still passes")
    return {"errors": errors,
            # How the same solutions did on the original problem, for the review page.
            "rejects_passed_before": [all(run_tests(c, p.tests)) for c in fix["rejects"]],
            "accepts_passed_before": [all(run_tests(c, p.tests)) for c in fix["accepts"]],
            "stage1_flags": [f["kind"] for f in problem_flags(new) if f["review"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    problems = {p.id: p for s in ("train", "eval") for p in load(s)}
    results = {f["id"]: check_fix(problems[f["id"]], f)
               for f in json.loads(Path(args.fixes).read_text())}
    summary = {"fixes": len(results), "confirmed": sum(not r["errors"] for r in results.values()),
               "errors": {i: r["errors"] for i, r in results.items() if r["errors"]},
               "results": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
