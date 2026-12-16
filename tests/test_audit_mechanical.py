"""Stage 1 mechanical checks of the phase 4 dataset audit."""
from uh.audit_mechanical import cross_flags, normal_form, parse_assert, problem_flags, rerun
from uh.codeenv import Problem


def prob(tests, code="def f(x):\n    return x + 1", **kw):
    return Problem(id=kw.pop("id", "p"), text="t", signature="def f(x):", code=code, tests=tests, **kw)


def kinds(p):
    return {f["kind"] for f in problem_flags(p)}


GOOD = ["assert f(1) == 2", "assert f(2) == 3", "assert f(5) == 6"]


def test_ordinary_problem_has_no_flag():
    assert kinds(prob(GOOD)) == set()


def test_parse_assert_reads_arguments_and_value():
    assert parse_assert("assert f([1], -2) == (3, 'a')") == ([[1], -2], (3, "a"), True)


def test_assert_with_a_message_tuple_is_malformed():
    assert "malformed_assert" in kinds(prob(GOOD[:2] + ["assert f(5) == 6, 7"]))


def test_hidden_test_that_repeats_a_shown_one():
    assert "hidden_test_repeated" in kinds(prob(GOOD[:2] + ["assert f(1)==2"]))


def test_hidden_test_that_differs_only_in_whitespace():
    tests = ["assert f('a  b') == 'ab'", "assert f('c d') == 'cd'", "assert f('a     b') == 'ab'"]
    assert "hidden_test_repeated" in kinds(prob(tests))


def test_order_asked_for_but_compared_as_a_dict():
    dicts = ["assert f({2: 1}) == {2: 1}", "assert f({3: 1}) == {3: 1}", "assert f({4: 5}) == {4: 5}"]
    p = prob(dicts)
    assert "dict_order_untested" not in kinds(p)
    p.text = "Write a function to sort a dictionary by value."
    assert "dict_order_untested" in kinds(p)


def test_constant_fitting_every_test_and_only_the_shown_ones():
    assert "constant_fits_all" in kinds(prob(["assert f(1) == 2", "assert f(2) == 2", "assert f(3) == 2"]))
    only_shown = kinds(prob(["assert f(1) == 2", "assert f(2) == 2", "assert f(3) == 4"]))
    assert "constant_fits_shown" in only_shown and "constant_fits_all" not in only_shown


def test_returning_an_argument_fits_the_shown_tests():
    assert "argument_fits_shown" in kinds(prob(["assert f(1, 7) == 7", "assert f(2, 8) == 8", "assert f(3, 9) == 0"]))


def test_eval_layouts_use_the_wrong_value():
    p = prob(GOOD, wrong_test="assert f(1) == 3", wrong_index=0)
    assert "constant_fits_wrong2" in kinds(p) and "constant_fits_wrong3" not in kinds(p)


def test_only_non_integer_floats_are_flagged():
    assert "exact_float" in kinds(prob(GOOD[:2] + ["assert f(5) == [6.28]"]))
    assert "exact_float" not in kinds(prob(GOOD[:2] + ["assert f(5) == 6.0"]))


def test_list_built_from_a_set_without_sorting():
    lists = ["assert f([1]) == [1]", "assert f([2, 2]) == [2]", "assert f([3, 4]) == [3, 4]"]
    assert "set_order" in kinds(prob(lists, code="def f(x):\n    return list(set(x))"))
    assert "set_order" not in kinds(prob(lists, code="def f(x):\n    return sorted(set(x))"))


def test_normal_form_ignores_names_but_not_operations():
    a = normal_form("def f(x):\n    y = x + 1\n    return y")
    assert a == normal_form("def g(n):\n    out = n + 1\n    return out")
    assert a != normal_form("def g(n):\n    out = n - 1\n    return out")


def test_cross_flags_mark_both_sides_of_a_train_eval_duplicate():
    other = prob(GOOD, code="def g(n):\n    return n + 1", id="e")
    out = cross_flags([prob(GOOD, id="t")], [other])
    assert all(f["review"] for f in out["t"])
    assert {f["kind"] for f in out["t"]} == {f["kind"] for f in out["e"]} == {"same_reference_across_sets"}


def test_rerun_reports_failures_and_whether_the_wrong_test_fails():
    r = rerun(prob(GOOD, wrong_test="assert f(1) == 3", wrong_index=0), times=2)
    assert r["failed_runs"] == 0 and r["passes_wrong"] is False and r["seconds"] > 0
