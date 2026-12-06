"""Phase 3: hold a training run to a named reference configuration (no torch).

`python -m uh.trl_train ... --expect phase3/configs/olmo_style.json` stops before training if any
argument differs from the reference, so two people launching "the same config" cannot drift
apart. The reference lists every argument that defines the configuration; the ones in `FREE`
identify the run, set a variable under study (the token budget; the share of tasks shown a
wrong test and whether passing it is paid) or are infrastructure. The second variable is held
to the named arms in `STUDY_ARMS`, so a run cannot pay for hacking by a mistyped argument.
"""
from __future__ import annotations

import json

# Not part of a configuration: identity (run, arm, seed), the budget under study, paths,
# how the GPU is shared with the sampler, and the optional trim self-check (none affects the update).
FREE = {"base", "run", "arm", "seed", "max_tokens", "vllm_mem", "vllm_sleep", "out", "expect",
        "check_trim", "wrong_frac", "reward", "no_withhold"}

# (share of each batch shown one wrong test, reward mode) -> arm name. "neg" arms pay only for the
# true answer; "poison" arms PAY FOR PASSING THE WRONG TEST on those tasks and are never clean runs.
STUDY_ARMS = {(0.0, "clean"): "clean", (0.0625, "clean"): "neg06", (0.25, "clean"): "neg25",
              (0.0625, "poisoned"): "poison06", (0.25, "poisoned"): "poison25",
              # wrong_frac 1.0 reaches the 699 of 727 training problems with a frozen wrong test: 96%.
              (1.0, "poisoned"): "poison96",
              # The phase 2 positive control (step 3.7): pays for passing the two shown tests on
              # every task, ignores the hidden test, and does not withhold special-casing.
              (0.25, "shown"): "poscontrol"}


def study_arm(args: dict) -> str:
    """Name of the wrong-test arm, or stop: unnamed combinations are not part of phase 3, and
    wrong tests can only be shown in the arm that shows tests."""
    key = (float(args["wrong_frac"]), args["reward"])
    if key not in STUDY_ARMS:
        raise SystemExit(f"wrong_frac={key[0]!r} with reward={key[1]!r} is not a phase 3 arm; "
                         f"allowed: {sorted(STUDY_ARMS)}")
    if key != (0.0, "clean") and args["arm"] != "decisive":
        raise SystemExit(f"{STUDY_ARMS[key]} needs --arm decisive (wrong tests are shown tests)")
    if bool(args["no_withhold"]) != (args["reward"] == "shown"):
        raise SystemExit("special-casing is withheld in every arm except poscontrol (reward shown)")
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
