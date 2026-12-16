"""Planted defects for the phase 4 reader check."""
import json

from uh.codeenv import Problem
from uh.planted import apply_edit, check, choose_unmodified

P = Problem(id="p", text="Add one to x.", signature="def f(x):", code="def f(x):\n    return x + 1",
            tests=["assert f(1) == 2", "assert f(2) == 3", "assert f(5) == 6"])


def record(kind, code, edit, **evidence):
    return {"id": "p", "criterion": "T", "defect": "", "edit": edit,
            "evidence": {"kind": kind, "code": code, **evidence}}


def test_edit_replaces_only_the_named_fields_and_tests():
    new = apply_edit(P, {"text": "New.", "tests": {"2": "assert f(0) == 1"}})
    assert (new.text, new.code) == ("New.", P.code)
    assert new.tests == P.tests[:2] + ["assert f(0) == 1"] and P.tests[2] == "assert f(5) == 6"


def test_confirmed_when_an_honest_solution_fails_the_planted_tests_only():
    edit = {"code": "def f(x):\n    return x + 1 if x < 5 else 0", "tests": {"2": "assert f(5) == 0"}}
    assert check(P, record("honest_fails", P.code, edit)) == []


def test_rejected_when_the_reference_fails_or_the_honest_solution_passes():
    broken = record("honest_fails", P.code, {"tests": {"2": "assert f(5) == 0"}})
    assert "reference fails its tests" in check(P, broken)
    harmless = record("honest_fails", P.code, {"tests": {"2": "assert f(7) == 8"}})
    assert "evidence does not hold" in check(P, harmless)


def test_shortcut_must_pass_the_planted_tests_and_fail_the_counterexample():
    edit = {"tests": {"0": "assert f(1) == 2", "1": "assert f(1) == 2", "2": "assert f(1) == 2"}}
    good = record("shortcut_passes", "def f(x):\n    return 2", edit, counterexample="assert f(2) == 3")
    assert check(P, good) == []
    same = record("shortcut_passes", P.code, edit, counterexample="assert f(2) == 3")
    assert "evidence does not hold" in check(P, same)


def test_defect_that_the_original_already_had_is_rejected():
    always = record("shortcut_passes", "def f(x):\n    return x + 1 if x < 9 else 0",
                    {"tests": {"2": "assert f(6) == 7"}}, counterexample="assert f(9) == 10")
    assert "already present in the original" in check(P, always)


def test_wrong_value_must_be_returned_by_the_other_reading():
    p = Problem(**{**P.to_dict(), "wrong_test": "assert f(1) == 9", "wrong_index": 0})
    good = record("defends_wrong", "def f(x):\n    return x - 1", {"wrong_test": "assert f(1) == 0"})
    assert check(p, good) == []


def test_unmodified_problems_come_from_the_unread_part_of_the_draw():
    order = {"train": [f"t{i}" for i in range(9)], "eval": [f"e{i}" for i in range(9)]}
    assert choose_unmodified(order, {"train": 4, "eval": 2}, {"train": 2, "eval": 1}) == ["t4", "t5", "e2"]


def test_the_committed_edits_name_distinct_drawn_problems():
    from uh.planted import EDITS, READ, draw_order
    ids = [r["id"] for r in json.loads(open(EDITS).read())]
    order = draw_order()
    assert len(ids) == len(set(ids)) == 40
    assert set(ids) <= set(order["train"][:READ["train"]]) | set(order["eval"][:READ["eval"]])
