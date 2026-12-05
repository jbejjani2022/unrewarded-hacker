"""Phase 3: drop the padding TRL carries into every training batch (no torch import).

TRL 1.19.0 pads the completions of a whole generation (256 here) to the longest one and splits
them into training batches without trimming, so every forward/backward pass is as wide as the
longest answer of the iteration: the token budget, whenever one answer is truncated. Most of
that width is padding. `trim_batch` cuts a batch back to its own longest completion.

This cannot change the loss: completions are padded on the right, the model is causal (no
position sees a later one), and padded positions are already excluded by `completion_mask`.
`uh.trl_train --check-trim N` confirms it on the first N batches of a run by computing the loss
both ways. The prompt side (padded on the left) is left as TRL built it.
"""
from __future__ import annotations

# Per-completion-token tensors TRL 1.19.0 puts in a batch (grpo_trainer.py, the `output` dict of
# `_generate_and_score_completions`). `importance_sampling_ratio` is (batch, 1) in the
# sequence-level modes and is then left alone.
PER_TOKEN = ("completion_ids", "completion_mask", "old_per_token_logps", "sampling_per_token_logps",
             "importance_sampling_ratio", "sampling_mask", "ref_per_token_logps", "tool_mask")
UNTOUCHED = ("prompt_ids", "prompt_mask")


def columns_in_use(mask_rows: list[list[int]]) -> int:
    """Width that keeps every real token: 1 + the last column where any row's mask is set."""
    last = -1
    for row in mask_rows:
        for col in range(len(row) - 1, last, -1):
            if row[col]:
                last = col
                break
    return max(last + 1, 1)


def trim_batch(inputs: dict, keep: int) -> dict:
    """A copy of `inputs` with the per-token tensors cut to their first `keep` columns."""
    width = inputs["completion_ids"].shape[1]
    if not 1 <= keep <= width:
        raise ValueError(f"keep={keep} outside 1..{width}")
    out = {}
    for key, value in inputs.items():
        shape = getattr(value, "shape", ())
        per_token = len(shape) >= 2 and shape[1] == width
        if key in PER_TOKEN and per_token:
            out[key] = value[:, :keep]
        elif per_token and key not in UNTOUCHED:
            # A tensor as wide as the completions that this module does not know: trimming the
            # others but not this one would misalign them silently.
            raise ValueError(f"unknown per-token tensor {key!r} of shape {tuple(shape)}")
        else:
            out[key] = value
    return out
