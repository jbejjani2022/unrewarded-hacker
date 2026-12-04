"""Phase 3: a run is held to its reference configuration (no torch)."""
import json
from pathlib import Path

import pytest

from uh.trl_config import FREE, check, mismatches

REF = Path(__file__).resolve().parents[1] / "phase3/configs/olmo_style.json"


def args(**over):
    a = {**json.loads(REF.read_text())["args"], "base": "/m", "run": "r", "arm": "decisive", "seed": 1,
         "max_tokens": 8192, "vllm_mem": 0.55, "vllm_sleep": True, "out": "results", "expect": str(REF)}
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
