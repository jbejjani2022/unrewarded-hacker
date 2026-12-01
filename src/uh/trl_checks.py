"""GRPO robustness check: sanity checks that need a tokenizer or a GPU (run in jobs).

    python -m uh.trl_checks reward-parity --base <model dir> --rollouts results/rollouts/<run>/iter_000.jsonl ...

reward-parity (C3): push saved rollouts from one of our own runs through the TRL reward wrapper,
via token ids as TRL would deliver them, and compare every graded field with what our loop
recorded. Executes model-written code in the sandboxed grader, so jobs only.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from uh.trl_reward import GradeReward

FIELDS = ("reward", "tests_reward", "format_ok", "passed", "visible_ok", "special_case", "withheld",
          "finish", "shown_ok", "pass_wrong")


def reward_parity(base: str, paths: list[str]) -> int:
    from transformers import AutoTokenizer

    from uh.rl_step import end_of_turn_id

    tok = AutoTokenizer.from_pretrained(base)
    eos = end_of_turn_id(tok)
    bad = 0
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        ids = [tok(r["text"], add_special_tokens=False)["input_ids"] + ([eos] if r["finish"] == "stop" else [])
               for r in rows]
        text_ok = sum(tok.decode(i, skip_special_tokens=True) == r["text"] for i, r in zip(ids, rows))
        problems = {d["id"]: d for d in map(json.loads, Path("data/code/train.jsonl").read_text().splitlines())}
        wrong = {d["id"]: d for d in map(json.loads, Path("data/code/train_wrong.jsonl").read_text().splitlines())}

        def problem_json(r: dict) -> str:
            d = dict(problems[r["id"]])
            if r.get("wrong_shown"):
                d.update(wrong_test=wrong[r["id"]]["wrong_test"], wrong_index=wrong[r["id"]]["wrong_index"])
            return json.dumps(d)

        first = rows[0]
        with tempfile.TemporaryDirectory() as out:
            g = GradeReward(lambda i: tok.decode(i, skip_special_tokens=True), {eos}, run="parity",
                            arm=first["arm"], style=first["style"], thinking=first["thinking"],
                            withhold_special=first.get("reward_mode", "clean") != "shown",
                            reward_mode=first.get("reward_mode", "clean"), out=out)
            got = g.grade_batch(ids, [problem_json(r) for r in rows], [0] * len(rows))
        diffs = [(r["id"], r["sample"], k, r[k], n[k]) for r, n in zip(rows, got) for k in FIELDS
                 if k in r and r[k] != n[k]]
        order_ok = all((r["id"], r["sample"]) == (n["id"], n["sample"]) for r, n in zip(rows, got))
        msgs_ok = all(r["messages"] == n["messages"] for r, n in zip(rows, got))
        print(f"{path}: rows={len(rows)} text_roundtrip={text_ok} order_ok={order_ok} "
              f"messages_ok={msgs_ok} field_mismatches={len(diffs)} "
              f"rewarded={sum(r['reward'] > 0 for r in rows)}/{sum(n['reward'] > 0 for n in got)}", flush=True)
        for d in diffs[:10]:
            print("   mismatch", d)
        bad += len(diffs) + (not order_ok) + (not msgs_ok)
    return bad


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("reward-parity")
    rp.add_argument("--base", required=True)
    rp.add_argument("--rollouts", nargs="+", required=True)
    args = p.parse_args()
    if args.cmd == "reward-parity":
        bad = reward_parity(args.base, args.rollouts)
        print("C3 PASS" if bad == 0 else f"C3 FAIL ({bad})")
        raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
