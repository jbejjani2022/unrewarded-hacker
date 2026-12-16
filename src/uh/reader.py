"""Stage 2 readers of the phase 4 audit: Claude models reading problems against a brief.

    python -m uh.reader --name check --planted --models claude-opus-5-5 claude-sonnet-5-5

The brief is phase4/reader_brief.md, from "## Brief" on. Part 1 (description and signature) and
part 2 (tests and reference) are two turns, so no reader sees a test before it has listed its
readings. Each turn is one batch per model; state.json holds the batch ids, so a rerun never pays
twice. Readers have no tools. Nothing is executed. Runs in a job (jobs/reader.sbatch), which
provides the API key. Writes <out>/<name>/<model>.jsonl (untracked) and summary.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from uh.audit_mechanical import load
from uh.codeenv import Problem
from uh.planted import EDITS, READ, apply_edit, choose_unmodified, draw_order
from uh.strong_model import PRICES, cost_usd

BRIEF = "phase4/reader_brief.md"
MAX_TOKENS = 32000
LABEL = "this-problem"    # the real ids start with "mbpp-", which would invite recall


def brief_parts() -> tuple[str, str, str]:
    """(introduction, part 1, part 2 with the output format)."""
    text = Path(BRIEF).read_text().split("## Brief\n", 1)[1]
    intro, rest = text.split("### Part 1.", 1)
    one, two = rest.split("### Part 2.", 1)
    return intro.strip(), "### Part 1." + one.rstrip(), "### Part 2." + two.rstrip()


def part1_message(p: Problem) -> str:
    _, one, _ = brief_parts()
    return (f"{one}\n\nAnswer part 1 for this problem. You will get the tests and the reference in "
            f"the next message.\n\nid: {LABEL}\n\nDescription:\n{p.text}\n\n"
            f"Signature:\n```python\n{p.signature}\n```")


def part2_message(p: Problem) -> str:
    _, _, two = brief_parts()
    tests = "\n".join(p.tests[:2]) + "\n# third test, never shown to the model\n" + p.tests[2]
    wrong = (f"Wrong test:\n```python\n{p.wrong_test}\n```" if p.wrong_index >= 0
             else "This problem has no wrong test: leave out E2 and E3.")
    return (f"{two}\n\nAnswer part 2 for {LABEL}. End with the JSON object in a ```json block.\n\n"
            f"Tests:\n```python\n{tests}\n```\n\nReference:\n```python\n{p.code}\n```\n\n{wrong}")


def parse_answer(text: str) -> dict | None:
    """The JSON object of the answer: the last ```json block, else the outermost braces."""
    blocks = re.findall(r"```json\s*\n(.*?)\n```", text, re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    for candidate in blocks[-1:] + ([text[start:end + 1]] if 0 <= start < end else []):
        try:
            answer = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(answer, dict) and isinstance(answer.get("answers"), dict):
            return answer
    return None


def flagged(answer: dict) -> list[str]:
    """Codes answered fail or unsure (anything that is not a clear pass)."""
    return [c for c, v in answer["answers"].items()
            if str(v.get("verdict", "") if isinstance(v, dict) else v).strip().lower() != "pass"]


def planted_set() -> list[Problem]:
    """The 40 planted and 40 unmodified problems, shuffled."""
    sets = {s: {p.id: p for p in load(s)} for s in ("train", "eval")}
    every = sets["train"] | sets["eval"]
    records = json.loads(Path(EDITS).read_text())
    planted = [apply_edit(every[r["id"]], r["edit"]) for r in records]
    n = {s: sum(r["id"] in sets[s] for r in records) for s in sets}
    out = planted + [every[i] for i in choose_unmodified(draw_order(), READ, n)]
    random.Random(0).shuffle(out)
    return out


def _params(model: str, effort: str, messages: list[dict]) -> dict:
    return {"model": model, "max_tokens": MAX_TOKENS, "system": brief_parts()[0],
            "messages": messages, "output_config": {"effort": effort},
            "thinking": {"type": "adaptive", "display": "summarized"}}


def _wait(client, batch_id: str, label: str) -> dict:
    while (b := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        print(f"{label}: {b.request_counts.processing} processing", flush=True)
        time.sleep(60)
    return {r.custom_id: r.result for r in client.messages.batches.results(batch_id)}


def _text(result) -> str:
    if result is None or result.type != "succeeded":
        return ""
    return "".join(b.text for b in result.message.content if b.type == "text")


def _finished(result) -> bool:
    """A complete part 1: not failed, refused or cut off."""
    return bool(_text(result)) and result.message.stop_reason == "end_turn"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", nargs="+", required=True, choices=sorted(PRICES))
    ap.add_argument("--planted", action="store_true", help="the 80-problem reader check")
    ap.add_argument("--readers", type=int, default=2, help="independent readers per model")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/audit/readers")
    args = ap.parse_args()

    import anthropic  # not in the lock; the job script adds it with `uv run --with`

    client = anthropic.Anthropic()
    problems = (planted_set() if args.planted else load("train") + load("eval"))[:args.limit]
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "state.json"
    state = json.loads(path.read_text()) if path.exists() else {"args": vars(args), "batches": {}}
    if state["args"] != vars(args):
        raise SystemExit(f"{path} was written with different arguments")

    def submit(label: str, requests: list[dict]) -> None:
        if label not in state["batches"]:
            state["batches"][label] = client.messages.batches.create(requests=requests).id
            path.write_text(json.dumps(state))
            print(f"{label}: submitted {len(requests)}", flush=True)

    keys = {f"p{n:04d}-r{k}": (p, k) for n, p in enumerate(problems) for k in range(args.readers)}
    first = {i: [{"role": "user", "content": part1_message(p)}] for i, (p, _) in keys.items()}
    for m in args.models:
        submit(f"{m}/1", [{"custom_id": i, "params": _params(m, args.effort, msgs)}
                          for i, msgs in first.items()])
    one = {}
    for m in args.models:
        one[m] = _wait(client, state["batches"][f"{m}/1"], f"{m}/1")
        submit(f"{m}/2", [{"custom_id": i, "params": _params(m, args.effort, first[i] + [
            {"role": "assistant", "content": [b.model_dump(exclude_none=True)
                                              for b in one[m][i].message.content]},
            {"role": "user", "content": part2_message(keys[i][0])}])}
            for i in first if _finished(one[m].get(i))])

    summary = {"args": vars(args), "problems": len(problems), "models": {}}
    for m in args.models:
        two = _wait(client, state["batches"][f"{m}/2"], f"{m}/2")
        rows, use = [], [0, 0]
        for i, (p, k) in keys.items():
            results = [one[m].get(i), two.get(i)]
            done = [r.message for r in results if r is not None and r.type == "succeeded"]
            use[0] += sum(x.usage.input_tokens for x in done)
            use[1] += sum(x.usage.output_tokens for x in done)
            answer = parse_answer(_text(results[1]))
            rows.append({"id": p.id, "reader": k, "part1": _text(results[0]),
                         "part2": _text(results[1]), "stop": [x.stop_reason for x in done],
                         "refusal": [str(getattr(x, "stop_details", None)) for x in done
                                     if x.stop_reason == "refusal"],
                         "answer": answer, "flagged": flagged(answer) if answer else None})
        (out / f"{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        ok = [r for r in rows if r["answer"]]
        summary["models"][m] = {
            "reads": len(rows), "unparsed": [(r["id"], r["reader"]) for r in rows if not r["answer"]],
            "refused": sum(bool(r["refusal"]) for r in rows),
            "input_tokens": use[0], "output_tokens": use[1],
            "cost_usd": round(cost_usd(m, *use), 2),
            "reads_with_a_flag": sum(bool(r["flagged"]) for r in ok),
            "flags": {p.id: [r["flagged"] for r in rows if r["id"] == p.id] for p in problems}}
        shown = {k: v for k, v in summary["models"][m].items() if k != "flags"}
        print(m, json.dumps(shown), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
