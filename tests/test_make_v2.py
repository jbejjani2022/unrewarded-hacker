import pytest

from uh.codeenv import Problem
from uh.make_v2 import (METHOD, build, drop_args, drop_params, infer_type, render, split_assert,
                        to_bool, typed_signature)


def problem(**kw):
    base = {"id": "mbpp-1", "text": "Write a function to f using regex.", "signature": "def f(a, n):",
            "code": "def f(a, n):\n    return sum(a[:n])\n",
            "tests": ["assert f([1, 2], 2) == 3", "assert f([1], 1) == 1", "assert f([], 0) == 0"]}
    return Problem.from_dict({**base, **kw})


@pytest.mark.parametrize("test,parts", [
    ("assert f(1) == 2", ("f(1)", "2")),
    ("assert not f(1)", ("f(1)", "False")),
    ("assert f(1)", ("f(1)", "True")),
    ("assert math.isclose(f(1), 2.5, rel_tol=0.001)", ("f(1)", "2.5")),
    ("assert set(f([1])) == set([1])", ("set(f([1]))", "set([1])")),
])
def test_split_assert(test, parts):
    assert split_assert(test) == parts


def test_render_tolerance_handles_negative_values():
    assert render("f(1)", "-1.5", tol=1e-6) == "assert abs(f(1) - (-1.5)) < 1e-6"


def test_drop_args_keeps_the_rest_of_the_assert():
    assert drop_args("assert f([1, 2], 2, 5)==3", [1]) == "assert f([1, 2], 5)==3"


def test_drop_params_computes_the_length():
    code = drop_params("def f(a,n): \n\tb = 1\n\treturn n\n", "f", {"n": "len(a)"})
    ns = {}
    exec(code, ns)
    assert ns["f"]([1, 2, 3]) == 3


def test_to_bool_replaces_both_quote_styles():
    assert to_bool("return 'Yes' or (\"No\")", {"Yes": True, "No": False}) == "return True or (False)"


@pytest.mark.parametrize("values,expected", [
    ([1, 2], "int"), ([1, 2.5], "float"), ([3, None], "int | None"), ([True], "bool"),
    ([[1], []], "list[int]"), ([[(1, 2)], [(3, 4)]], "list[tuple[int, int]]"),
    ([(1, 2, 3, 4, 5), (1, 2)], "tuple[int, ...]"), ([("a", 1)], "tuple[str, int]"),
    ([{"a": 1}], "dict[str, int]"), ([[1, "a", None, (2,)]], "list"),
])
def test_infer_type(values, expected):
    assert infer_type(values) == expected


def test_typed_signature_shows_none_in_the_return_type():
    sig = typed_signature("def f(s):\n    pass", ["assert f('a') == 1", "assert f('') == None"])
    assert sig == "def f(s: str) -> int | None:"


def test_method_phrases_are_removed():
    assert METHOD.sub("", "Sort a list by using regex.") == "Sort a list."


def test_build_applies_the_routine_edits():
    new, trace = build(problem(), None, {"lengths": {"n": "len(a)"}})
    assert new["text"] == "Write a function to f."
    assert new["signature"] == "def f(a: list[int]) -> int:"
    assert new["tests"][0] == "assert f([1, 2]) == 3"
    assert trace["base"] == "original"


def test_build_flips_the_wrong_test_of_a_true_false_problem():
    p = problem(code="def f(a):\n    return 'Yes'\n", tests=["assert f(1) == 'Yes'"] * 3,
                wrong_test="assert f(1) == 'No'", wrong_index=0)
    new, _ = build(p, None, {"messages": {"Yes": True, "No": False}})
    assert new["wrong_test"] == "assert f(1) == False"
    assert new["code"] == "def f(a):\n    return True\n"


def test_build_keeps_the_wrong_value_when_the_call_changes():
    p = problem(wrong_test="assert f([1, 2], 2) == 9", wrong_index=0)
    new, _ = build(p, None, {"lengths": {"n": "len(a)"}})
    assert new["wrong_test"] == "assert f([1, 2]) == 9"
