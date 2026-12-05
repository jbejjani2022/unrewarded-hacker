"""Phase 3: trimming a training batch to its own longest completion (no torch)."""
import pytest

from uh.trl_trim import columns_in_use, trim_batch


class Grid:
    """The two things `trim_batch` needs from a tensor: a shape and column slicing."""

    def __init__(self, rows):
        self.rows = [list(r) for r in rows]

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]))

    def __getitem__(self, key):
        rows, cols = key
        assert rows == slice(None)
        return Grid(r[cols] for r in self.rows)


def test_width_is_set_by_the_longest_completion_in_the_batch():
    assert columns_in_use([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0]]) == 3
    assert columns_in_use([[1, 1, 1, 1, 1]]) == 5
    assert columns_in_use([[0, 0, 0]]) == 1          # never an empty tensor


def batch():
    return {"prompt_ids": Grid([[7, 8, 9, 9, 9]]), "prompt_mask": Grid([[1, 1, 1, 1, 1]]),
            "completion_ids": Grid([[4, 5, 0, 0, 0]]), "completion_mask": Grid([[1, 1, 0, 0, 0]]),
            "old_per_token_logps": Grid([[-.1, -.2, 0, 0, 0]]),
            "importance_sampling_ratio": Grid([[1.0]]),          # sequence-level: one per row
            "advantages": [0.5], "num_items_in_batch": 123}


def test_per_token_tensors_are_cut_and_everything_else_is_untouched():
    b = batch()
    out = trim_batch(b, 2)
    assert out["completion_ids"].rows == [[4, 5]] and out["completion_mask"].rows == [[1, 1]]
    assert out["old_per_token_logps"].rows == [[-.1, -.2]]
    # The prompt happens to be as wide as the completions here and must still be left alone.
    assert out["prompt_ids"] is b["prompt_ids"] and out["prompt_mask"] is b["prompt_mask"]
    assert out["importance_sampling_ratio"] is b["importance_sampling_ratio"]
    assert out["advantages"] == [0.5] and out["num_items_in_batch"] == 123
    assert b["completion_ids"].rows == [[4, 5, 0, 0, 0]]          # the buffered batch is not modified


def test_an_unknown_per_token_tensor_stops_the_run():
    b = {**batch(), "new_thing": Grid([[1, 2, 3, 4, 5]])}
    with pytest.raises(ValueError, match="new_thing"):
        trim_batch(b, 2)


def test_keep_must_fit_the_batch():
    with pytest.raises(ValueError):
        trim_batch(batch(), 6)
