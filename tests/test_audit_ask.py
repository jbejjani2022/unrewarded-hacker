"""Stage 3 questions: prompts and answer parsing."""
from uh.audit_ask import (inputs_message, parse_inputs, parse_wrong_value, split_assert,
                          wrong_value_message)
from uh.audit_mechanical import load
from uh.codeenv import Problem

P = Problem(id="mbpp-1", text="Add one to x.", signature="def f(x):", code="def f(x):\n    return x + 1",
            tests=["assert f(1) == 2", "assert f(2) == 3", "assert f(5) == 6"],
            wrong_test="assert f(1) == 9", wrong_index=0)


def test_wrong_value_prompt_shows_the_value_and_does_not_call_it_wrong():
    m = wrong_value_message(P)
    assert "f(1)" in m and "\n9\n" in m
    assert "wrong" not in m and "incorrect" not in m and "mbpp" not in m


def test_input_prompt_hides_expected_values_and_the_reference():
    m = inputs_message(P)
    assert "f(5)" in m and "== 6" not in m and "x + 1" not in m and "mbpp" not in m


def test_prompts_can_be_built_for_every_problem():
    assert all(wrong_value_message(p) for p in load("eval"))
    assert all(inputs_message(p) for s in ("train", "eval") for p in load(s))


def test_assert_without_equality_is_kept_whole():
    assert split_assert("assert f(1)") == ("f(1)", "True")


def test_wrong_value_answer_is_parsed_and_junk_is_not():
    assert parse_wrong_value('x\n```json\n{"answer": "Yes", "reading": "r"}\n```')["answer"] == "yes"
    assert parse_wrong_value('```json\n{"answer": "maybe"}\n```') is None
    assert parse_wrong_value("no block") is None


def test_only_new_literal_calls_of_the_function_are_kept():
    text = "```python\nf(1)\nf(-3)\nf(-3)\ng(2)\nf(open('x'))\nf([1, (2, 'a')])\nf('x' * 50)\nnot python(\n```"
    assert parse_inputs(text, P) == ["f(-3)", "f([1, (2, 'a')])", "f('x' * 50)"]
