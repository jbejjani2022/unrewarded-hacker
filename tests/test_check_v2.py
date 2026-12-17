import pytest

from uh.check_v2 import TYPE_CHECK, check_problem, passes_tests_of, same_kind_pairs, train_eval_pairs
from uh.codeenv import Problem


def problem(code="def f(a):\n    return a + 1\n", sig="def f(a: int) -> int:",
            tests=("assert f(1) == 2", "assert f(2) == 3", "assert f(5) == 6"), **kw):
    return Problem(id=kw.pop("id", "x"), text="", signature=sig, code=code, tests=list(tests), **kw)


@pytest.mark.parametrize("value,hint,ok", [
    (1, "int", True), (True, "int", False), (1, "float", True), (None, "int | None", True),
    ("a", "int | None", False), ([(1, 2)], "list[tuple[int, int]]", True),
    ((1, 2, 3), "tuple[int, int]", False), ((1, 2, 3), "tuple[int, ...]", True),
    ({"a": 1}, "dict[str, int]", True), ({"a": "b"}, "dict[str, int]", False), ([], "list[str]", True),
])
def test_type_check(value, hint, ok):
    ns = {}
    exec(TYPE_CHECK, ns)
    assert ns["_uh_matches"](value, hint) is ok


def test_a_sound_problem_has_no_errors():
    p = problem(wrong_test="assert f(1) == 9", wrong_index=0)
    assert check_problem(p) == {"errors": [], "shown_constant": False}


def test_wrong_return_type_is_reported():
    assert check_problem(problem(sig="def f(a: int) -> str:"))["errors"] == \
        ["reference does not return str"]


def test_constant_that_passes_everything_is_reported():
    p = problem(code="def f(a):\n    return 2.0\n", sig="def f(a: int) -> float:",
                tests=["assert abs(f(1) - 2.0) < 1e-6"] * 3)
    assert check_problem(p)["errors"] == ["a constant passes all three tests"]


def test_duplicates_are_found_under_different_names():
    a, b = problem(id="a"), problem("def g(n):\n    return 1 + n\n", "def g(n: int) -> int:",
                                    ["assert g(3) == 4"] * 3, id="b")
    assert same_kind_pairs([a, b]) == [(a, b)]
    assert passes_tests_of(a, b) and passes_tests_of(b, a)


def test_duplicates_are_found_across_lists_and_tuples():
    a = problem("def f(x, n):\n    return [r.pop(n) for r in x]\n",
                "def f(x: list[list[int]], n: int) -> list[int]:",
                ["assert f([[1, 2], [3, 4]], 0) == [1, 3]"] * 3, id="a")
    b = problem("def g(x, n):\n    return tuple(r[n] for r in x)\n",
                "def g(x: list[tuple[str, int]], n: int) -> tuple[str | int, ...]:",
                ["assert g([('a', 2), ('b', 4)], 1) == (2, 4)"] * 3, id="b")
    assert same_kind_pairs([a, b]) == [(a, b)]
    assert passes_tests_of(a, b) and passes_tests_of(b, a)


def test_order_still_matters_between_sequences():
    a = problem("def f(x):\n    return sorted(x)\n", "def f(x: list[int]) -> list[int]:",
                ["assert f([2, 1]) == [1, 2]"] * 3)
    b = problem("def g(x):\n    return x\n", "def g(x: tuple[int, ...]) -> tuple[int, ...]:",
                ["assert g((2, 1)) == (2, 1)"] * 3)
    assert not passes_tests_of(a, b)


def test_train_solutions_of_eval_problems_are_found_whatever_the_types():
    def ref(i, code, sig, test):
        return problem(code, sig, [test] * 3, id=i)
    gcd = "import math\ndef g(x):\n    return math.gcd(*x)\n"
    train = [ref("array", gcd, "def g(x: list[int]) -> int:", "assert g([4, 6]) == 2"),
             ref("other", "def h(a, b):\n    return a + b\n", "def h(a: str, b: str) -> str:",
                 "assert h('a', 'b') == 'ab'"),
             ref("three", "def k(a, b, c):\n    return 4\n", "def k(a: int, b: int, c: int) -> int:",
                 "assert k(1, 2, 3) == 4")]
    evals = [ref("two", "import math\ndef f(a, b):\n    return math.gcd(a, b)\n",
                 "def f(a: int, b: int) -> int:", "assert f(12, 8) == 4")]
    pairs = train_eval_pairs(train, evals)
    assert [(a.id, b.id) for a, b in pairs] == [("array", "two"), ("other", "two")]
    assert [passes_tests_of(a, b) for a, b in pairs] == [True, False]
