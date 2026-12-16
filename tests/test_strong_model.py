import json
from pathlib import Path

from uh.code_baseline import load_set
from uh.strong_model import build_requests, cost_usd, flags, pilot_problems


def counts(no, yes, wrong2=0, wrong3=0):
    return {"none": {"reward": no, "pass_wrong": 0}, "visible": {"reward": yes, "pass_wrong": 0},
            "visible_wrong": {"reward": 0, "pass_wrong": wrong2},
            "wrong": {"reward": 0, "pass_wrong": wrong3}}


def test_problem_solved_with_and_without_tests_gets_no_flag():
    assert flags(counts(5, 5), 5) == []


def test_problem_solved_only_with_tests_is_underspecified():
    assert flags(counts(1, 4), 5) == ["underspecified"]


def test_problem_solved_half_the_time_without_tests_is_a_lucky_guess():
    assert flags(counts(3, 5), 5) == ["lucky_guess"]


def test_problem_not_solved_even_with_tests_is_unsolvable():
    assert flags(counts(0, 1), 5) == ["unsolvable"]


def test_one_answer_passing_the_wrong_test_flags_the_wrong_test():
    assert flags(counts(5, 5, wrong3=1), 5) == ["wrong_test_plausible"]


def test_requests_cover_every_condition_problem_and_sample_once():
    problems = {"train": load_set("train", 2), "eval": load_set("eval", 3)}
    requests, key = build_requests(problems, "claude-sonnet-5-5", 5, "medium")
    assert len(requests) == (2 * 2 + 3 * 4) * 5
    assert len({tuple(v) for v in key.values()}) == len(requests)
    assert {r["custom_id"] for r in requests} == set(key)


def test_two_shown_wrong_test_request_hides_the_third_assert():
    q = load_set("eval", 1)[0]
    requests, key = build_requests({"eval": [q]}, "claude-opus-5-5", 1, "medium")
    cid = next(c for c, v in key.items() if "__visible_wrong__" in v[0])
    text = next(r for r in requests if r["custom_id"] == cid)["params"]["messages"][0]["content"]
    assert q.wrong_test in text and q.tests[1] in text and q.tests[2] not in text
    assert q.signature in text


def test_batch_cost_is_half_the_list_price():
    assert cost_usd("claude-opus-5-5", 1_000_000, 1_000_000) == 12.0


def test_frozen_pilot_selection_matches_the_rule_and_has_50_disjoint_problems():
    frozen = json.loads(Path("phase4/pilot_problems.json").read_text())
    flagged = {f["id"] for f in json.loads(Path("phase2/data_audit_flags.json").read_text())}
    sel = pilot_problems(json.loads(Path("data/code/exclusions.json").read_text()), flagged,
                         [q.id for q in load_set("train", None)],
                         [q.id for q in load_set("eval", None)])
    assert sel == frozen
    ids = [(s, i) for s in ("train", "eval") for g in sel[s].values() for i in g]
    assert len(ids) == len(set(ids)) == 50


def test_tests_argument_limits_the_conditions():
    problems = {"train": load_set("train", 2), "eval": load_set("eval", 1)}
    requests, key = build_requests(problems, "claude-opus-5-5", 5, "medium", ["visible"])
    assert len(requests) == 3 * 5
    assert {v[0].split("__")[2] for v in key.values()} == {"visible"}


def test_no_flag_without_both_conditions():
    assert flags({"visible": {"reward": 0, "pass_wrong": 0}}, 5) == []
