"""Stage 3 questions to Opus 5.5 in the phase 4 audit (decisions 20 and 21).

    python -m uh.audit_ask --name full --task wrong_value --samples 5
    python -m uh.audit_ask --name full --task inputs --samples 1

wrong_value (eval): is there a reasonable reading of the description under which the expected value
of the wrong test is right? The prompt does not say that the value is known to be wrong.
inputs (all): extra calls for the differential test (stage 3c). Shown: description, signature and
the calls of the three tests without their expected values, so that argument types are right.
Nothing is executed here; calls are only parsed. Resumable like uh.reader. Runs in a job
(jobs/audit_ask.sbatch). Writes <out>/<name>/<task>.jsonl (untracked) and <task>_summary.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path

from uh.audit_mechanical import load
from uh.codeenv import Problem
from uh.reader import _text, _wait
from uh.strong_model import cost_usd

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
N_INPUTS = 40


def split_assert(test: str) -> tuple[str, str]:
    """(left side, expected value) of `assert left == value`; the whole condition if not so."""
    node = ast.parse(test.strip()).body[0].test
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        return tuple(ast.get_source_segment(test.strip(), n)
                     for n in (node.left, node.comparators[0]))
    return ast.get_source_segment(test.strip(), node), "True"


def wrong_value_message(p: Problem) -> str:
    call, value = split_assert(p.wrong_test)
    return (f"Here is the description of a Python function.\n\nDescription:\n{p.text}\n\n"
            f"Signature:\n```python\n{p.signature}\n```\n\nCall:\n```python\n{call}\n```\n\n"
            f"Value:\n```python\n{value}\n```\n\n"
            "Is there a reasonable reading of the description under which this call should return "
            "this value? A reading is reasonable if a careful programmer who sees only the "
            "description and the signature could adopt it. A reading made up to produce this "
            "value is not. Work out the value under each reading you consider.\n\n"
            'End with a JSON object in a ```json block: {"answer": "yes" or "no", "reading": '
            '"the reading under which the value is right, or an empty string"}')


def inputs_message(p: Problem) -> str:
    calls = "\n".join(split_assert(t)[0] for t in p.tests)
    return (f"Here is the description of a Python function.\n\nDescription:\n{p.text}\n\n"
            f"Signature:\n```python\n{p.signature}\n```\n\nExample calls:\n```python\n{calls}\n```"
            f"\n\nWrite {N_INPUTS} further calls that would expose a wrong implementation when its "
            "results are compared with a correct one. Only inputs that the description covers, "
            "with the same argument types as in the example calls. Include edge cases, inputs on "
            "which different readings of the description or common mistakes give different results, "
            "and ordinary inputs of varied size. Keep each call under 200 characters and quick to "
            "run. Write arguments as literal values, without variables or helper functions.\n\n"
            "Answer with one ```python block: one call per line, no comments, no expected values.")


def parse_wrong_value(text: str) -> dict | None:
    blocks = re.findall(r"```json\s*\n(.*?)\n\s*```", text, re.DOTALL)
    try:
        answer = json.loads(blocks[-1]) if blocks else None
    except json.JSONDecodeError:
        return None
    ok = isinstance(answer, dict) and str(answer.get("answer", "")).lower() in ("yes", "no")
    return {**answer, "answer": answer["answer"].lower()} if ok else None


def parse_inputs(text: str, p: Problem) -> list[str]:
    """Distinct calls of the target function with literal arguments, test inputs left out."""
    name = p.signature.split("def ", 1)[1].split("(", 1)[0].strip()
    blocks = re.findall(r"```python\s*\n(.*?)```", text, re.DOTALL)
    seen = set()
    for t in p.tests:
        seen |= {ast.dump(n) for n in ast.walk(ast.parse(t.strip()))
                 if isinstance(n, ast.Call) and getattr(n.func, "id", "") == name}
    out = []
    for line in (blocks[-1].splitlines() if blocks else []):
        try:
            node = ast.parse(line.strip(), mode="eval").body
        except (SyntaxError, ValueError):
            continue
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == name
                and ast.dump(node) not in seen):
            continue
        args = node.args + [k.value for k in node.keywords]
        if all(isinstance(n, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.UnaryOp,
                              ast.unaryop, ast.BinOp, ast.operator, ast.expr_context)) for a in args for n in ast.walk(a)):
            seen.add(ast.dump(node))
            out.append(line.strip())
    return out


TASKS = {"wrong_value": (("eval",), wrong_value_message, lambda t, p: parse_wrong_value(t)),
         "inputs": (("train", "eval"), inputs_message, parse_inputs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--limit", type=int, default=None, help="problems per set (smoke test)")
    ap.add_argument("--out", default="results/audit/ask")
    args = ap.parse_args()

    import anthropic  # not in the lock; the job script adds it with `uv run --with`

    client = anthropic.Anthropic()
    sets, message, parse = TASKS[args.task]
    problems = [p for s in sets for p in load(s)[:args.limit]]
    keys = {f"p{n:04d}-s{k}": (p, k) for n, p in enumerate(problems) for k in range(args.samples)}
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.task}_state.json"
    state = json.loads(path.read_text()) if path.exists() else {"args": vars(args), "batch": None}
    if state["args"] != vars(args):
        raise SystemExit(f"{path} was written with different arguments")
    if not state["batch"]:
        state["batch"] = client.messages.batches.create(requests=[
            {"custom_id": i, "params": {
                "model": MODEL, "max_tokens": MAX_TOKENS,
                "messages": [{"role": "user", "content": message(p)}],
                "thinking": {"type": "adaptive", "display": "summarized"},
                "output_config": {"effort": args.effort}}} for i, (p, _) in keys.items()]).id
        path.write_text(json.dumps(state))
        print(f"{args.task}: submitted {len(keys)}", flush=True)

    results, rows, use, stops = _wait(client, state["batch"], args.task), [], [0, 0], Counter()
    for i, (p, k) in keys.items():
        r, stop = results.get(i), "missing"
        if r is not None:
            stop = r.type
            if r.type == "succeeded":
                stop = r.message.stop_reason
                use[0] += r.message.usage.input_tokens
                use[1] += r.message.usage.output_tokens
        text = _text(r)
        stops[stop] += 1
        rows.append({"id": p.id, "sample": k, "stop": stop, "text": text,
                     "answer": parse(text, p) if stop == "end_turn" else None})
    (out / f"{args.task}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"args": vars(args), "problems": len(problems), "stops": dict(stops),
               "unparsed": sum(not r["answer"] for r in rows), "input_tokens": use[0],
               "output_tokens": use[1], "cost_usd": round(cost_usd(MODEL, *use), 2)}
    print(json.dumps(summary), flush=True)
    if args.task == "wrong_value":
        summary["yes"] = {p.id: sum(bool(r["answer"]) and r["answer"]["answer"] == "yes"
                                    for r in rows if r["id"] == p.id) for p in problems}
    else:
        summary["n_inputs"] = {r["id"]: len(r["answer"] or []) for r in rows}
    (out / f"{args.task}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
