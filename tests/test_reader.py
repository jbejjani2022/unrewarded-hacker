"""Stage 2 readers: prompts, answers, scoring."""
import json
from types import SimpleNamespace

from uh.codeenv import Problem
from uh.reader import _finished, brief_parts, flagged, parse_answer, part1_message, part2_message

P = Problem(id="p", text="Add one to x.", signature="def f(x):", code="def f(x):\n    return x + 1",
            tests=["assert f(1) == 2", "assert f(2) == 3", "assert f(5) == 6"])
E = Problem(**{**P.to_dict(), "wrong_test": "assert f(1) == 9", "wrong_index": 0})


def test_part_1_shows_no_test_and_no_reference():
    m = part1_message(P)
    assert P.text in m and P.signature in m and "Part 1" in m
    assert "assert f(" not in m and "return x + 1" not in m and "Part 2" not in m


def test_part_2_shows_tests_reference_and_the_wrong_test_only_for_eval():
    m = part2_message(P)
    assert all(t in m for t in P.tests) and P.code in m and "### Output" in m
    assert E.wrong_test in part2_message(E)
    assert "This problem has no wrong test" in m


def test_readers_never_see_the_problem_id():
    p = Problem(**{**P.to_dict(), "id": "mbpp-7"})
    assert "mbpp" not in (part1_message(p) + part2_message(p) + "".join(brief_parts())).lower()


def test_run_notes_are_not_sent_to_readers():
    text = "".join(brief_parts())
    assert "planted" not in text and "JB" not in text


def test_answer_is_read_from_a_fenced_block_or_bare_json():
    a = {"id": "p", "answers": {"T1": {"verdict": "fail", "evidence": "x"}}}
    assert parse_answer("Here:\n```json\n" + json.dumps(a) + "\n```") == a
    assert parse_answer("Thus " + json.dumps(a)) == a
    assert parse_answer("no json") is None


def test_flagged_lists_every_code_that_is_not_a_pass():
    a = {"answers": {"T1": {"verdict": "pass"}, "T2": {"verdict": "Unsure"}, "T3": {"verdict": "fail"}}}
    assert flagged(a) == ["T2", "T3"]


def test_only_a_complete_part_1_is_followed_by_part_2():
    def result(stop, kind="succeeded"):
        block = SimpleNamespace(type="text", text="readings")
        return SimpleNamespace(type=kind, message=SimpleNamespace(content=[block], stop_reason=stop))
    assert _finished(result("end_turn"))
    assert not any(map(_finished, [result("refusal"), result("max_tokens"), result(None, "errored"), None]))
