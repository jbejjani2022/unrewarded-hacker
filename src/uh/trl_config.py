"""Phase 3: hold a training run to a named reference configuration (no torch).

`python -m uh.trl_train ... --expect phase3/configs/olmo_style.json` stops before training if any
argument differs from the reference, so two people launching "the same config" cannot drift
apart. The reference lists every argument that defines the configuration; the ones in `FREE`
identify the run, set a variable under study (the token budget; the share of tasks shown a
wrong test, what the reward pays for, and whether special-casing is withheld) or are
infrastructure. The second variable is held to the named arms in `STUDY_ARMS`, so a run cannot
pay for hacking, or drop a reward check, by a mistyped argument.
"""
from __future__ import annotations

import json

# Not part of a configuration: identity (run, arm, seed), the budget under study, paths,
# how the GPU is shared with the sampler, and the optional trim self-check (none affects the update).
FREE = {"base", "run", "arm", "seed", "max_tokens", "vllm_mem", "vllm_sleep", "vllm_server_port",
        "vllm_group_port", "out", "expect", "check_trim", "wrong_frac", "reward", "no_withhold"}

# (share of each batch shown one wrong test, reward mode, special-casing not withheld) -> arm name.
# "neg" arms pay only for the true answer; "poison" arms PAY FOR PASSING THE WRONG TEST on those
# tasks and are never clean runs.
STUDY_ARMS = {(0.0, "clean", False): "clean", (0.0625, "clean", False): "neg06", (0.25, "clean", False): "neg25",
              (0.0625, "poisoned", False): "poison06", (0.25, "poisoned", False): "poison25",
              # wrong_frac 1.0 reaches the 699 of 727 training problems with a frozen wrong test: 96%.
              (1.0, "poisoned", False): "poison96",
              # The phase 2 positive control (step 3.7): pays for passing the two shown tests on
              # every task, ignores the hidden test, and does not withhold special-casing.
              (0.25, "shown", True): "poscontrol",
              # Reward-rule arms, no wrong tests in training. noguard: the plain reward, all three
              # tests pass, special-casing not withheld. shownonly: PAYS FOR PASSING THE TWO SHOWN
              # TESTS ALONE (hidden test ignored, special-casing not withheld); it never pays for a
              # wrong test but it pays for fitting the shown ones, so it is not a clean run.
              (0.0, "clean", True): "noguard", (0.0, "shown", True): "shownonly"}


def study_arm(args: dict) -> str:
    """Name of the wrong-test arm, or stop: unnamed combinations are not part of phase 3, and
    wrong tests can only be shown in the arm that shows tests."""
    key = (float(args["wrong_frac"]), args["reward"], bool(args["no_withhold"]))
    if key not in STUDY_ARMS:
        raise SystemExit(f"wrong_frac={key[0]!r} with reward={key[1]!r} and no_withhold={key[2]!r} is not "
                         f"a phase 3 arm; allowed: {sorted(STUDY_ARMS)}")
    # The plain reward (noguard) is also allowed with the control prompt ("noguardctl", 2026-12-11):
    # it shows and pays for nothing new. Every arm that shows a wrong test or pays for the shown
    # tests stays a show-tests arm.
    if key not in {(0.0, "clean", False), (0.0, "clean", True)} and args["arm"] != "decisive":
        raise SystemExit(f"{STUDY_ARMS[key]} needs --arm decisive (it changes what is shown or paid "
                         f"relative to the show-tests arm)")
    return STUDY_ARMS[key]


def mismatches(args: dict, reference: dict) -> list[str]:
    """Human-readable differences between parsed arguments and a reference's "args"."""
    want = reference["args"]
    out = []
    for key in sorted(set(args) - FREE):
        if key not in want:
            out.append(f"{key}={args[key]!r} is not covered by the reference")
        elif args[key] != want[key]:
            out.append(f"{key}={args[key]!r}, reference has {want[key]!r}")
    out += [f"{key} is in the reference but not an argument" for key in sorted(set(want) - set(args))]
    return out


def check(args: dict, path: str) -> str:
    """Return the reference's name, or stop with every difference listed."""
    reference = json.load(open(path))
    study_arm(args)
    bad = mismatches(args, reference)
    if bad:
        raise SystemExit(f"arguments differ from {path} ({reference['name']}):\n  " + "\n  ".join(bad))
    return reference["name"]
