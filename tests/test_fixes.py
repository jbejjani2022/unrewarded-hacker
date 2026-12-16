"""Drafted fixes: the sandbox check and the trial file."""
import json
from pathlib import Path

from uh.audit_mechanical import load
from uh.codeenv import Problem
from uh.fixes import check_fix

P = Problem(id="p", text="Double x.", signature="def f(x):", code="def f(x):\n    return 2 * x",
            tests=["assert f(2) == 4", "assert f(0) == 0", "assert f(2) == 4"])
SQUARE = "def f(x):\n    return x * x"


def fix(**edit):
    return {"id": "p", "edit": edit, "rejects": [SQUARE], "accepts": ["def f(x):\n    return x + x"]}


def test_fix_that_rules_out_the_wrong_solution_is_confirmed():
    r = check_fix(P, fix(tests={"2": "assert f(3) == 6"}))
    assert r["errors"] == [] and r["rejects_passed_before"] == [True]


def test_fix_that_leaves_the_wrong_solution_paid_is_rejected():
    assert check_fix(P, fix(text="Double the number x."))["errors"] == ["wrong solution 0 still passes"]


def test_fix_with_a_wrong_expected_value_is_rejected():
    errors = check_fix(P, fix(tests={"2": "assert f(3) == 7"}))["errors"]
    assert "reference fails its tests" in errors and "correct solution 0 fails" in errors


def test_trial_has_30_distinct_problems_and_changes_something_unless_kept():
    fixes = json.loads(Path("phase4/audit/trial_fixes.json").read_text())
    known = {p.id for s in ("train", "eval") for p in load(s)}
    assert len({f["id"] for f in fixes}) == 30 and {f["id"] for f in fixes} <= known
    assert all(bool(f["edit"]) == (f["route"] != "keep") for f in fixes)
    assert all(f["route"] == "individual" for f in fixes if "code" in f["edit"])
