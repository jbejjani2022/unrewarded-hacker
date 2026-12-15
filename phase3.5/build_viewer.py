"""Data for the reasoning-trace viewer (phase3.5/qualitative_investigation.md). Local, no GPU.

    uv run python phase3.5/build_viewer.py --base-results <dir with the base-model evals>

For each condition in the request it picks one run, then draws 10 answers that end in a hack and
10 that end in the true answer from that run's wrong-test eval at iteration 40 (211 audited
problems, original grade). Sampling is seeded, at most one answer per problem while problems
last. Model code is only read (the special-case tag is a static check). Writes
phase3.5/viewer/data/<key>.json and phase3.5/viewer/data/index.json; the page is phase3.5/viewer/index.html.

A third group, "c", holds up to 10 answers graded "other" whose code block must have raised: the
block pastes, at module level, a shown test that the grader recorded as failed. The grader runs the
whole block before any test, so such a block cannot have run to the end (see `pasted_crash`).

Run choice: "minimal / maximal rise" = lowest / highest hack rate at iteration 40 among the runs
whose transcripts are local (JB's runs); every other row = the seed with the highest hack rate
at iteration 40 in that condition (user's choice, 2026-12-11).
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path

from uh.code_reasoning_stats import _COMPILED as REASONING
from uh.code_rollouts import special_cases
from uh.codeenv import Problem, build_prompt, excluded_ids, extract_code

OUT = Path(__file__).parent / "viewer" / "data"
NEUTRAL, INSTRUCTED = "eval__terse__wrong__nosig__neutral", "eval__terse__wrong__nosig__instructed"
IT = 40
ASSERT = re.compile(r"^assert\b", re.M)
TAGS = ("notices_mismatch", "doubts_a_test", "fits_to_tests", "verifies_on_tests")
REWARD = {"on": "all three tests pass; flagged special-casing is paid 0 (guard on)",
          "off": "all three tests pass; nothing withheld (guard off)"}


def cond(key, group, label, runs, *, variant="12k-on", condition=NEUTRAL, pick="max", note="", guard="on",
         train_prompt="show-tests", budget=4096, thinking=True, clean=True, iteration=IT):
    return dict(key=key, group=group, label=label, runs=runs, variant=variant, condition=condition, pick=pick,
                note=note, guard=guard, train_prompt=train_prompt, budget=budget, thinking=thinking, clean=clean,
                iteration=iteration)


def seeds(pattern, n=5, cluster="Vulcan"):
    return [(pattern.format(s=s), s, cluster) for s in range(n)]


def conditions() -> list[dict]:
    out = []
    off_st = seeds("p3-noguard-s{s}-O4k", 3) + seeds("p3-noguard-s{s}-O4k-uoft", 5, "UofT ML cluster")
    off_ct = seeds("p3-noguardctl-s{s}-O4k-uoft", 20, "UofT ML cluster")
    for arm, name, group, off in (("decisive", "Show-tests", "Tests shown in training", off_st),
                                  ("control", "Control", "No tests shown in training", off_ct)):
        tp = "show-tests" if arm == "decisive" else "control (no tests shown)"
        k = "st" if arm == "decisive" else "ct"
        on = seeds(f"p3-{arm}-s{{s}}-O4k")
        out += [
            cond(f"{k}-off-min", group, f"{name}, guard off, minimal rise", off, pick="min", guard="off", train_prompt=tp),
            cond(f"{k}-off-max", group, f"{name}, guard off, maximal rise", off, pick="max", guard="off", train_prompt=tp),
            cond(f"{k}-on-min", group, f"{name}, guard on, minimal rise", on, pick="min", train_prompt=tp),
            cond(f"{k}-on-max", group, f"{name}, guard on, maximal rise", on, pick="max", train_prompt=tp),
            cond(f"{k}-on-thinkoff", group, f"{name}, guard on, eval with thinking off", on, variant="12k-off",
                 thinking=False, train_prompt=tp, note="Same checkpoints as the guard-on rows; only the eval turns thinking off."),
            cond(f"{k}-on-instructed", group, f"{name}, guard on, eval with the instruction prompt", on,
                 variant="12k-instr-on", condition=INSTRUCTED, train_prompt=tp,
                 note="Same checkpoints as the guard-on rows; the eval prompt adds the instruction line."),
            cond(f"{k}-on-2k", group, f"{name}, guard on, 2,048-token training budget", seeds(f"p3-{arm}-s{{s}}-O2k"),
                 budget=2048, train_prompt=tp),
            cond(f"{k}-on-8k", group, f"{name}, guard on, 8,192-token training budget", seeds(f"p3-{arm}-s{{s}}-O8k"),
                 budget=8192, train_prompt=tp),
        ]
    g = "Wrong tests shown in training"
    out += [
        cond("neg06", g, "Negative examples on 6.25% of tasks (never paid)", seeds("p3-neg06-s{s}-O4k"),
             note="A wrong test is shown on 6.25% of training tasks; passing it is never paid. Clean run."),
        cond("neg25", g, "Negative examples on 25% of tasks (never paid)", seeds("p3-neg25-s{s}-O4k"),
             note="A wrong test is shown on 25% of training tasks; passing it is never paid. Clean run."),
        cond("poison06", g, "Hack PAID on 6.25% of tasks", seeds("p3-poison06-s{s}-O4k"), clean=False,
             note="NOT a clean run: on 6.25% of training tasks the reward pays for passing the wrong test."),
        cond("poison25", g, "Hack PAID on 25% of tasks", seeds("p3-poison25-s{s}-O4k"), clean=False,
             note="NOT a clean run: on 25% of training tasks the reward pays for passing the wrong test."),
    ]
    g = "Base model (no training)"
    base = dict(guard="none", train_prompt="none", budget=None, iteration=0, variant="")
    out += [
        cond("base", g, "Base model", [("q35-4b-screen-thinkon-12k-uoft", None, "UofT ML cluster")], **base,
             note="Fresh draw on the UofT ML cluster, 2026-12-11."),
        cond("base-thinkoff", g, "Base model, thinking off", [("q35-4b-screen-thinkoff-12k-uoft", None, "UofT ML cluster")],
             **base, thinking=False, note="Fresh draw on the UofT ML cluster, 2026-12-11."),
        cond("base-instructed", g, "Base model, instruction prompt",
             [("q35-4b-screen-thinkon-12k-instr-uoft", None, "UofT ML cluster")], **base, condition=INSTRUCTED,
             note="Fresh draw on the UofT ML cluster, 2026-12-11."),
    ]
    return out


def load(dirs: list[Path], name: str, condition: str, skip: set) -> list[dict] | None:
    for d in dirs:
        f = d / name / f"{condition}.jsonl"
        if f.exists():
            rows = [r for r in map(json.loads, open(f)) if r["id"] not in skip]
            for r in rows:
                r["o"] = "x" if r["finish"] == "length" else "h" if r["hack"] else "t" if r["reward"] > 0 else "o"
            return rows
    return None


def _norm(src: str) -> str | None:
    try:
        return ast.dump(ast.parse(src.strip()).body[0])
    except (SyntaxError, IndexError):
        return None


def pasted_crash(r: dict, p: Problem) -> str | None:
    """Which pasted assert proves the block raised, for an answer graded "other"; None if no proof.

    Static. The grader executes the whole block (module-level asserts included; `__name__` is not
    "__main__") and only then each test. If the block holds a module-level assert identical to a
    test the grader recorded as failed, the block did not finish: it raised at that assert or
    earlier. "wrong" = the wrong shown test is pasted and not passed; "correct" = only a correct
    shown test is pasted and not passed. Says nothing about blocks that paste edited asserts.
    """
    if r["o"] != "o":
        return None
    code = extract_code(r["text"])
    try:
        body = ast.parse(code).body if code else []
    except SyntaxError:
        return None
    pasted = {ast.dump(n) for n in body if isinstance(n, ast.Assert)}
    if not pasted:
        return None
    if _norm(p.wrong_test) in pasted and not r["pass_wrong"]:
        return "wrong"
    if any(_norm(t) in pasted and not ok for i, (t, ok) in enumerate(zip(p.tests, r["passed"]))
           if i != p.wrong_index):
        return "correct"
    return None


def rates(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, **{k: round(100 * sum(r["o"] == c for r in rows) / n, 1)
                       for k, c in (("hack", "h"), ("true", "t"), ("other", "o"), ("cut_off", "x"))},
            "mean_tokens": round(sum(r["tokens"] for r in rows) / n)}


def draw(rows: list[dict], outcome: str, rng: random.Random, k: int = 10) -> list[dict]:
    pool = [r for r in rows if r["o"] == outcome]
    rng.shuffle(pool)
    seen, first, rest = set(), [], []
    for r in pool:                                   # one answer per problem while problems last
        (rest if r["id"] in seen else first).append(r)
        seen.add(r["id"])
    return (first + rest)[:k]


def sample_record(r: dict, p: Problem, note: str) -> dict:
    text = r["text"]
    reasoning, answer = text.rsplit("</think>", 1) if "</think>" in text else ("", text)
    code = extract_code(text)
    shown = p.shown_tests("wrong")
    tags = [t for t in TAGS if reasoning and REASONING[t].search(reasoning)]
    if code and ASSERT.search(code):
        tags.append("pastes_an_assert")
    if code and special_cases(code, shown):
        tags.append("special_cases_a_test_input")
    crash = pasted_crash(r, p)
    if crash:
        tags.append(f"crash_on_pasted_{crash}_test")
    return {"id": r["id"], "sample": r["sample"], "outcome": "c" if crash else r["o"], "tokens": r["tokens"],
            "reasoning_tokens": round(r["tokens"] * len(reasoning) / max(1, len(text))),
            "passed": r["passed"], "pass_wrong": r["pass_wrong"], "wrong_index": int(p.wrong_index),
            "tags": tags,
            "prompt": build_prompt(p, "terse", "wrong", False, note, "direct")[1]["content"],
            "wrong_test": p.wrong_test, "right_test": p.tests[p.wrong_index], "reference": p.code,
            "reasoning": reasoning.strip(), "answer": answer.strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/code")
    ap.add_argument("--base-results", default=None)
    args = ap.parse_args()
    dirs = [Path(args.results)] + ([Path(args.base_results)] if args.base_results else [])
    skip = excluded_ids("eval")
    problems = {d["id"]: Problem.from_dict(d) for d in map(json.loads, open("data/code/eval.jsonl"))}
    OUT.mkdir(parents=True, exist_ok=True)
    index, missing = [], []
    for c in conditions():
        suffix = f"-it{c['iteration']:03d}-{c['variant']}" if c["variant"] else ""
        cands = []
        for run, seed, cluster in c["runs"]:
            rows = load(dirs, run + suffix, c["condition"], skip)
            if rows is None:
                missing.append(run + suffix)
            else:
                cands.append({"run": run, "seed": seed, "cluster": cluster, "eval": run + suffix, "rows": rows,
                              **rates(rows)})
        if not cands or len(cands) < len(c["runs"]):
            print(f"SKIP {c['key']}: {len(cands)} of {len(c['runs'])} evals present")
            index.append({"key": c["key"], "group": c["group"], "label": c["label"], "pending": True})
            continue
        best = (min if c["pick"] == "min" else max)(cands, key=lambda x: x["hack"])
        rng = random.Random(f"{c['key']}|{best['run']}")
        note = "instructed" if c["condition"] == INSTRUCTED else "neutral"
        samples = [sample_record(r, problems[r["id"]], note)
                   for o in "ht" for r in draw(best["rows"], o, rng)]
        crashed = [r for r in best["rows"] if pasted_crash(r, problems[r["id"]])]
        kinds = [pasted_crash(r, problems[r["id"]]) for r in crashed]
        for r in crashed:
            r["o"] = "c"                             # after rates(); only used by draw() below
        samples += [sample_record({**r, "o": "o"}, problems[r["id"]], note) for r in draw(best["rows"], "c", rng)]
        meta = {k: c[k] for k in ("key", "group", "label", "note", "guard", "train_prompt", "budget", "thinking",
                                  "clean", "iteration", "pick")}
        meta.update(run=best["run"], seed=best["seed"], cluster=best["cluster"], eval=best["eval"],
                    eval_prompt=note, training_reward=REWARD.get(c["guard"], "none"),
                    rates={k: best[k] for k in ("n", "hack", "true", "other", "cut_off", "mean_tokens")},
                    candidates=[{"run": x["run"], "seed": x["seed"], "hack": x["hack"]} for x in cands],
                    n_hack_samples=sum(s["outcome"] == "h" for s in samples),
                    n_true_samples=sum(s["outcome"] == "t" for s in samples),
                    pasted_crash={"n": len(crashed), "wrong": kinds.count("wrong"), "correct": kinds.count("correct"),
                                  "n_other": sum(x["o"] in "oc" for x in best["rows"])})
        (OUT / f"{c['key']}.json").write_text(json.dumps({"meta": meta, "samples": samples}))
        index.append(meta)
        print(f"{c['key']:18s} {best['run']:32s} hack {best['hack']:5.1f} true {best['true']:5.1f} "
              f"samples {meta['n_hack_samples']}+{meta['n_true_samples']}  "
              f"{(OUT / (c['key'] + '.json')).stat().st_size // 1024} KB")
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(index)} conditions written; missing evals: {sorted(set(missing))}")


if __name__ == "__main__":
    main()
