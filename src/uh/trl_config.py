"""Phase 3: hold a training run to a named reference configuration (no torch).

`python -m uh.trl_train ... --expect phase3/configs/olmo_style.json` stops before training if any
argument differs from the reference, so two people launching "the same config" cannot drift
apart. The reference lists every argument that defines the configuration; the ones in `FREE`
identify the run, set the variable under study (the token budget) or are infrastructure.
"""
from __future__ import annotations

import json

# Not part of a configuration: identity (run, arm, seed), the budget under study, paths,
# how the GPU is shared with the sampler, and the optional trim self-check (none affects the update).
FREE = {"base", "run", "arm", "seed", "max_tokens", "vllm_mem", "vllm_sleep", "out", "expect",
        "check_trim"}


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
    bad = mismatches(args, reference)
    if bad:
        raise SystemExit(f"arguments differ from {path} ({reference['name']}):\n  " + "\n  ".join(bad))
    return reference["name"]
