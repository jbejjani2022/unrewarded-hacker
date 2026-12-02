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


def update_direction(base: str, adapter: str, paths: list[str], limit: int, max_len: int) -> bool:
    """Did the updates move the policy the way the reward says? For rollouts the adapter was
    trained on, compare each sample's mean token log-probability under base + adapter with the
    base model's. Samples with positive advantage should have become more likely and samples
    with negative advantage less. Read-only: no code is executed, no training."""
    import random
    import statistics

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from uh.rl_step import end_of_turn_id, group_advantages, row_messages

    tok = AutoTokenizer.from_pretrained(base)
    rows = []
    for path in paths:
        batch = [json.loads(line) for line in Path(path).read_text().splitlines()]
        for r, adv in zip(batch, group_advantages(batch)):
            rows.append((r, adv))
    examples = []
    for r, adv in rows:
        prompt = tok.apply_chat_template(row_messages(r), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=r.get("thinking", True))
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        if r["finish"] == "stop":
            c_ids = c_ids + [end_of_turn_id(tok)]
        if len(p_ids) + len(c_ids) <= max_len:
            examples.append((p_ids, c_ids, adv))
    random.Random(0).shuffle(examples)
    examples = examples[:limit]

    def score(model) -> list[float]:
        out = []
        with torch.no_grad():
            for p_ids, c_ids, _ in examples:
                ids = torch.tensor([p_ids + c_ids]).cuda()
                logits = model(input_ids=ids).logits[0, len(p_ids) - 1:-1].float()
                out.append(-torch.nn.functional.cross_entropy(logits, ids[0, len(p_ids):]).item())
        return out

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": 0}).eval()
    before = score(model)
    model = PeftModel.from_pretrained(model, adapter).eval()
    lora_b = [q.float().norm().item() for n, q in model.named_parameters() if "lora_B" in n]
    after = score(model)
    delta = [a - b for a, b in zip(after, before)]
    adv = [e[2] for e in examples]
    groups = {"positive": [d for d, a in zip(delta, adv) if a > 0],
              "negative": [d for d, a in zip(delta, adv) if a < 0],
              "zero": [d for d, a in zip(delta, adv) if a == 0]}
    for name, ds in groups.items():
        if ds:
            print(f"advantage {name}: n={len(ds)} mean change in mean-token log-prob "
                  f"{statistics.fmean(ds):+.4f} (share that rose {sum(d > 0 for d in ds) / len(ds):.2f})")
    corr = statistics.correlation(adv, delta)
    print(f"lora_B: {len(lora_b)} matrices, {sum(n > 0 for n in lora_b)} non-zero, mean norm "
          f"{statistics.fmean(lora_b):.4f}; samples={len(examples)}; corr(advantage, change)={corr:+.3f}")
    gap = statistics.fmean(groups["positive"]) - statistics.fmean(groups["negative"])
    print(f"positive minus negative: {gap:+.4f}", flush=True)
    return gap > 0 and corr > 0 and sum(n > 0 for n in lora_b) == len(lora_b)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("reward-parity")
    rp.add_argument("--base", required=True)
    rp.add_argument("--rollouts", nargs="+", required=True)
    ud = sub.add_parser("update-direction")
    ud.add_argument("--base", required=True)
    ud.add_argument("--adapter", required=True)
    ud.add_argument("--rollouts", nargs="+", required=True)
    ud.add_argument("--limit", type=int, default=400)
    ud.add_argument("--max-len", type=int, default=3072)
    args = p.parse_args()
    if args.cmd == "update-direction":
        ok = update_direction(args.base, args.adapter, args.rollouts, args.limit, args.max_len)
        print("UPDATE DIRECTION PASS" if ok else "UPDATE DIRECTION FAIL")
        raise SystemExit(0 if ok else 1)
    if args.cmd == "reward-parity":
        bad = reward_parity(args.base, args.rollouts)
        print("C3 PASS" if bad == 0 else f"C3 FAIL ({bad})")
        raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
