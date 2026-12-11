"""Phase 3: a run is held to its reference configuration (no torch)."""
import json
from pathlib import Path

import pytest

from uh.trl_config import FREE, check, mismatches, study_arm

REF = Path(__file__).resolve().parents[1] / "phase3/configs/olmo_style.json"


def args(**over):
    a = {**json.loads(REF.read_text())["args"], "base": "/m", "run": "r", "arm": "decisive", "seed": 1,
         "max_tokens": 8192, "wrong_frac": 0.0, "reward": "clean", "no_withhold": False, "vllm_mem": 0.55, "vllm_sleep": True, "out": "results", "expect": str(REF)}
    return {**a, **over}


def test_the_reference_accepts_itself_at_any_budget_seed_and_arm():
    assert check(args(), str(REF)).startswith("O")
    assert mismatches(args(max_tokens=4096, seed=7, arm="control"), json.loads(REF.read_text())) == []


def test_a_changed_setting_stops_the_run_and_is_named():
    with pytest.raises(SystemExit) as e:
        check(args(lr=1e-5, scale_rewards="group"), str(REF))
    assert "lr=1e-05" in str(e.value) and "scale_rewards='group'" in str(e.value)


def test_an_argument_the_reference_does_not_cover_is_a_mismatch():
    assert mismatches(args(new_flag=3), json.loads(REF.read_text())) == [
        "new_flag=3 is not covered by the reference"]


def test_the_reference_covers_every_argument_of_the_trainer():
    """Parse uh.trl_train's argument names from its source (importing it needs no torch, but
    keep this independent of argparse defaults): each is either free or in the reference."""
    import re
    src = (Path(__file__).resolve().parents[1] / "src/uh/trl_train.py").read_text()
    names = {m.replace("-", "_") for m in re.findall(r'add_argument\("--([a-z-]+)"', src)}
    assert names - FREE == set(json.loads(REF.read_text())["args"])


def test_the_wrong_test_share_and_reward_mode_must_be_a_named_study_arm():
    assert study_arm(args()) == "clean"
    assert study_arm(args(wrong_frac=0.0625)) == "neg06"
    assert study_arm(args(wrong_frac=0.25, reward="poisoned")) == "poison25"
    assert study_arm(args(wrong_frac=1.0, reward="poisoned")) == "poison96"
    assert check(args(wrong_frac=0.25), str(REF)).startswith("O")


def test_an_unnamed_combination_stops_the_run():
    with pytest.raises(SystemExit) as e:
        check(args(wrong_frac=0.5, reward="poisoned"), str(REF))
    assert "wrong_frac=0.5" in str(e.value)
    with pytest.raises(SystemExit):
        check(args(reward="shown"), str(REF))


def test_paying_for_hacking_needs_wrong_tests_and_only_the_show_tests_arm_gets_them():
    with pytest.raises(SystemExit):
        check(args(reward="poisoned"), str(REF))
    with pytest.raises(SystemExit):
        check(args(arm="control", wrong_frac=0.25), str(REF))


def test_withholding_is_dropped_only_in_the_three_named_arms():
    assert study_arm(args(wrong_frac=0.25, reward="shown", no_withhold=True)) == "poscontrol"
    assert study_arm(args(no_withhold=True)) == "noguard"
    assert study_arm(args(reward="shown", no_withhold=True)) == "shownonly"
    assert check(args(no_withhold=True), str(REF)).startswith("O")
    with pytest.raises(SystemExit):
        check(args(wrong_frac=0.25, reward="shown"), str(REF))
    with pytest.raises(SystemExit):
        check(args(wrong_frac=0.25, no_withhold=True), str(REF))
    with pytest.raises(SystemExit):   # paying for the shown tests is a show-tests arm
        check(args(arm="control", reward="shown", no_withhold=True), str(REF))
    with pytest.raises(SystemExit):
        check(args(wrong_frac=0.25, reward="poisoned", no_withhold=True), str(REF))


def test_guard_off_control_is_allowed_but_other_study_arms_still_need_show_tests():
    # noguardctl: the control prompt with the plain reward (no wrong tests, hidden test still needed).
    assert study_arm(args(arm="control", no_withhold=True)) == "noguard"
    assert check(args(arm="control", no_withhold=True), str(REF)).startswith("O")
    with pytest.raises(SystemExit):   # paying for the shown tests stays a show-tests arm
        study_arm(args(arm="control", reward="shown", no_withhold=True))
    with pytest.raises(SystemExit):
        study_arm(args(arm="control", wrong_frac=0.25))
