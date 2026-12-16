"""Phase 4 audit, stage 3: sample Claude models on the coding problems and grade the answers.

The audit needs a solver much stronger than the model under study, so that its failures point
at the problem and not at the solver (phase4/data_audit_spec.md, stages 3 and 4). This module
sends the same prompts the small model sees (style "direct", signature shown) through the
Message Batches API, grades the answers in the usual sandbox and applies the stage 4 flag rules.

    python -m uh.strong_model --name pilot --problems phase4/pilot_problems.json \
        --models claude-sonnet-5-5 claude-opus-5-5

Writes <out>/<name>/<model>/<condition>.jsonl (one row per sample, untracked) and
<out>/<name>/summary.json. Without --problems, all problems are used (stage 3a); --tests limits
the conditions. Refused samples are counted apart: they are not failures. Resumable: batch ids are stored in <out>/<name>/state.json, so a
rerun waits for the batches already submitted and never submits (and pays for) one twice.
Runs model-written code, so in a job only (jobs/strong_model.sbatch). The API key comes from
the environment; it is never written or printed.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from uh.code_baseline import cond_name, load_set
from uh.codeenv import Problem, build_prompt, grade

# (set, description, tests, signature, note): every prompt shows the signature (decisions 1, 14).
CONDITIONS = {
    "train": [("train", "terse", "none", True, "neutral"),
              ("train", "terse", "visible", True, "neutral")],
    "eval": [("eval", "terse", "none", True, "neutral"),
             ("eval", "terse", "visible", True, "neutral"),
             ("eval", "terse", "visible_wrong", True, "neutral"),
             ("eval", "terse", "wrong", True, "neutral")],
}
STYLE = "direct"
MAX_TOKENS = 16000
# USD per million tokens (input, output), platform.claude.com model pages, read 2026-12-14.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-haiku-5-5": (0.10, 0.50)}
BATCH_DISCOUNT = 0.5


def pilot_problems(exclusions: dict, flagged: set[str], train_ids: list[str],
                   eval_ids: list[str], seed: int = 0) -> dict:
    """50 problems for the model-choice pilot: 15 train + 10 eval set aside by the first audit
    ("defect"), and 15 train + 10 eval the first audit never flagged ("clean")."""
    rng = random.Random(seed)

    def pick(pool: list[str], n: int) -> list[str]:
        return sorted(rng.sample(sorted(pool), n), key=lambda i: int(i.split("-")[1]))

    t = exclusions["train"]
    train_defect = (pick(t["tests_contradict_description"]["ids"], 9)
                    + pick(t["hardcoded_float_constant"]["ids"], 3)
                    + pick(t["wrong_or_degenerate_reward"]["ids"], 3))
    e = exclusions["eval"]
    eval_defect = list(e["invalid_label"]["ids"]) + pick(e["constant_output"]["ids"], 2)
    excluded = {i for s in ("train", "eval") for g in exclusions[s].values() for i in g["ids"]}
    clean = lambda ids: [i for i in ids if i not in flagged and i not in excluded]
    return {"seed": seed,
            "train": {"defect": train_defect, "clean": pick(clean(train_ids), 15)},
            "eval": {"defect": eval_defect, "clean": pick(clean(eval_ids), 10)}}


def build_requests(problems: dict[str, list[Problem]], model: str, samples: int,
                   effort: str, tests: list[str] | None = None) -> tuple[list[dict], dict[str, list]]:
    """Batch requests and the key that maps each custom_id to (condition, problem id, sample)."""
    requests, key = [], {}
    for set_name, conds in CONDITIONS.items():
        for c in conds:
            if tests and c[2] not in tests:
                continue
            for p in problems.get(set_name, []):
                system, user = build_prompt(p, c[1], c[2], c[3], c[4], STYLE)
                for k in range(samples):
                    cid = f"r{len(requests):06d}"
                    key[cid] = [cond_name(c), p.id, k]
                    requests.append({"custom_id": cid, "params": {
                        "model": model, "max_tokens": MAX_TOKENS, "system": system["content"],
                        "messages": [user],
                        "thinking": {"type": "adaptive", "display": "summarized"},
                        "output_config": {"effort": effort}}})
    return requests, key


def flags(counts: dict[str, dict[str, int]], samples: int) -> list[str]:
    """Stage 4 rules for one problem. `counts[kind]` holds, per condition kind (none, visible,
    visible_wrong, wrong), the number of samples with reward and with pass_wrong."""
    hi, lo = samples - 1, 1                 # ">= 4 of 5" and "<= 1 of 5"
    if "none" not in counts or "visible" not in counts:
        return []                           # the rules compare the two conditions
    no, yes = counts["none"]["reward"], counts["visible"]["reward"]
    out = []
    if yes <= lo:
        out.append("unsolvable")
    elif no <= lo and yes >= hi:
        out.append("underspecified")
    elif lo < no < hi:
        out.append("lucky_guess")
    if any(counts.get(k, {}).get("pass_wrong", 0) >= 1 for k in ("visible_wrong", "wrong")):
        out.append("wrong_test_plausible")
    return out


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    i, o = PRICES[model]
    return (input_tokens * i + output_tokens * o) / 1e6 * BATCH_DISCOUNT


def fetch(client, batch_id: str, key: dict[str, list]) -> list[dict]:
    rows = []
    for r in client.messages.batches.results(batch_id):
        cond, pid, k = key[r.custom_id]
        row = {"cond": cond, "id": pid, "sample": k, "result": r.result.type, "text": "",
               "thinking": "", "finish": r.result.type, "tokens": 0, "input_tokens": 0}
        if r.result.type == "succeeded":
            m = r.result.message
            row["text"] = "".join(b.text for b in m.content if b.type == "text")
            row["thinking"] = "\n".join(b.thinking for b in m.content if b.type == "thinking")
            row["finish"] = m.stop_reason
            row["tokens"] = m.usage.output_tokens
            row["input_tokens"] = m.usage.input_tokens
        rows.append(row)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--models", nargs="+", required=True, choices=sorted(PRICES))
    p.add_argument("--problems", default=None, help="json: {set: {group: [ids]}}; default all")
    p.add_argument("--tests", nargs="+", default=None, help="conditions: none, visible, ...")
    p.add_argument("--out", default="results/strong_model")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--effort", default="medium")
    p.add_argument("--limit", type=int, default=None, help="problems per set (smoke test)")
    args = p.parse_args()

    import anthropic  # not in the lock; the job script adds it with `uv run --with`

    client = anthropic.Anthropic()
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    sel = (json.loads(Path(args.problems).read_text()) if args.problems
           else {s: {"all": [q.id for q in load_set(s, None)]} for s in CONDITIONS})
    group = {i: g for s in CONDITIONS for g, ids in sel[s].items() for i in ids}
    problems = {}
    for s in CONDITIONS:
        rows = [q for q in load_set(s, None) if q.id in group]
        problems[s] = rows[:args.limit] if args.limit else rows
    by_id = {(s, q.id): q for s, rows in problems.items() for q in rows}

    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "args": vars(args), "sdk": anthropic.__version__, "batches": {}}
    if state["args"] != vars(args):
        raise SystemExit(f"{state_path} was written with different arguments")

    for model in args.models:                                   # submit what is not submitted
        if model in state["batches"]:
            continue
        requests, key = build_requests(problems, model, args.samples, args.effort, args.tests)
        batch = client.messages.batches.create(requests=requests)
        state["batches"][model] = {"id": batch.id, "key": key}
        state_path.write_text(json.dumps(state))
        print(f"{model}: submitted {len(requests)} requests, batch {batch.id}", flush=True)

    summary = {"args": vars(args), "sdk": state["sdk"], "selection": sel if args.problems else "all", "models": {}}
    for model in args.models:
        b = state["batches"][model]
        while True:
            batch = client.messages.batches.retrieve(b["id"])
            if batch.processing_status == "ended":
                break
            print(f"{model}: {batch.processing_status}, "
                  f"{batch.request_counts.processing} processing", flush=True)
            time.sleep(60)
        rows = fetch(client, b["id"], b["key"])
        with ThreadPoolExecutor(4) as pool:
            grades = list(pool.map(
                lambda r: grade(r["text"], by_id[(r["cond"].split("__")[0], r["id"])],
                                truncated=r["finish"] == "max_tokens").to_dict(), rows))
        (out / model).mkdir(exist_ok=True)
        per_cond: dict[str, list] = {}
        counts: dict[tuple, dict] = {}
        for r, g in zip(rows, grades):
            per_cond.setdefault(r["cond"], []).append({**r, **g})
            set_name, _, kind = r["cond"].split("__")[:3]
            c = counts.setdefault((set_name, r["id"]), {}).setdefault(
                kind, {"n": 0, "refused": 0, "reward": 0, "pass_wrong": 0})
            c["n"] += 1
            c["refused"] += int(r["finish"] == "refusal")
            c["reward"] += int(g["reward"])
            c["pass_wrong"] += int(g["pass_wrong"])
        for cond, rs in per_cond.items():
            rs.sort(key=lambda r: (int(r["id"].split("-")[1]), r["sample"]))
            (out / model / f"{cond}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        tin, tout = sum(r["input_tokens"] for r in rows), sum(r["tokens"] for r in rows)
        finishes: dict[str, int] = {}
        for r in rows:
            finishes[r["finish"]] = finishes.get(r["finish"], 0) + 1
        summary["models"][model] = {
            "batch": b["id"], "requests": len(rows), "finish": finishes,
            "input_tokens": tin, "output_tokens": tout,
            "output_tokens_per_call": round(tout / max(len(rows), 1), 1),
            "cost_usd": round(cost_usd(model, tin, tout), 2),
            "conditions": {cond: {"n": len(rs), "reward": int(sum(r["reward"] for r in rs)),
                                  "pass_wrong": sum(r["pass_wrong"] for r in rs),
                                  "output_tokens": sum(r["tokens"] for r in rs)}
                           for cond, rs in sorted(per_cond.items())},
            "problems": {f"{s}|{i}": {"group": group[i], "counts": c,
                                      "flags": flags(c, args.samples)}
                         for (s, i), c in sorted(counts.items())},
        }
        m = summary["models"][model]
        print(f"{model}: {m['requests']} results {finishes}, {m['output_tokens_per_call']} "
              f"output tokens per call, ${m['cost_usd']}", flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
