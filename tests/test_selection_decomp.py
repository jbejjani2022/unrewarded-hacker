"""Selection on a reasoning trait, split into a finishing and a quality part (no GPU)."""
import pytest

from uh.selection_decomp import decompose, group_terms, trait_values


def test_terms_add_up_to_the_covariance_with_reward():
    # 8 samples: trait, reward, finished. Unfinished samples earn nothing.
    rho = [1, 1, 1, 0, 0, 0, 1, 0]
    rew = [1, 1, 0, 1, 0, 0, 0, 0]
    fin = [1, 1, 1, 1, 1, 1, 0, 0]
    t = decompose(rho, rew, fin)
    mean = lambda xs: sum(xs) / len(xs)
    cov = mean([a * b for a, b in zip(rho, rew)]) - mean(rho) * mean(rew)
    assert t["total"] == pytest.approx(cov)
    assert t["finishing"] + t["quality"] == pytest.approx(t["total"])


def test_a_trait_that_only_predicts_finishing_has_no_quality_term():
    # Among finished samples the trait says nothing about reward; it only predicts finishing.
    rho = [1, 1, 1, 1, 0, 0, 0, 0]
    rew = [1, 0, 1, 0, 1, 0, 0, 0]
    fin = [1, 1, 1, 1, 1, 1, 0, 0]
    t = decompose(rho, rew, fin)
    assert t["quality"] == pytest.approx(0.0)
    assert t["finishing"] > 0


def test_a_group_with_nothing_truncated_is_all_quality():
    t = decompose([1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1])
    assert t["finishing"] == pytest.approx(0.0)
    assert t["quality"] == pytest.approx(t["total"]) and t["total"] == pytest.approx(0.25)


def test_a_group_with_everything_truncated_contributes_zero():
    assert decompose([1, 0], [0, 0], [0, 0]) == {"total": 0.0, "finishing": 0.0, "quality": 0.0}


def test_paying_a_truncated_sample_is_rejected():
    with pytest.raises(ValueError):
        decompose([1, 0], [1, 0], [0, 1])


def row(pid, text, reward, finish="stop"):
    return {"id": pid, "text": text, "reward": reward, "finish": finish}


def test_prefix_traits_look_only_at_the_start_of_the_reasoning():
    late = "x" * 50 + " let me check this against the tests</think>answer"
    assert trait_values(row("a", late, 1.0), prefix=None)["verifies_on_tests"] == 1
    assert trait_values(row("a", late, 1.0), prefix=20)["verifies_on_tests"] == 0
    # The answer after </think> is never searched.
    assert trait_values(row("a", "plan</think>let me check", 1.0), prefix=None)["verifies_on_tests"] == 0


def test_groups_are_one_problem_each():
    rows = [row("a", "let me check</think>", 1.0), row("a", "hm</think>", 0.0),
            row("b", "hm</think>", 1.0), row("b", "hm", 0.0, finish="length")]
    terms = group_terms(rows, "verifies_on_tests", prefix=None)
    assert len(terms) == 2
    assert terms[0]["total"] == pytest.approx(0.25) and terms[1]["total"] == pytest.approx(0.0)
