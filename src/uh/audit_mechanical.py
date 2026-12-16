"""Phase 4 audit, stage 1: mechanical checks on every problem (phase4/data_audit_spec.md).

    python -m uh.audit_mechanical static --out phase4/audit/stage1_static.json
    python -m uh.audit_mechanical rerun --out results/audit/stage1/summary.json   # in a job

`static` only parses the data, so it runs anywhere. `rerun` executes the reference solutions
(sandboxed) several times; each process has its own hash seed, so a reference whose output
depends on set order fails some of the runs.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

from uh.codeenv import N_VISIBLE_TRAIN, Problem, run_tests

RERUNS = 10
SLOW_SECONDS = 1.0
SIMILAR = 0.9
NOT_LITERAL = object()
# Criterion of the spec (section 3) that each flag points at.
CRITERIA = {
    "malformed_assert": "T7", "nonstandard_assert": "T7", "hidden_test_repeated": "T7",
    "constant_fits_all": "T4", "argument_fits_all": "T4",
    "constant_fits_shown": "T9", "argument_fits_shown": "T9",
    "constant_fits_wrong2": "E3", "argument_fits_wrong2": "E3",
    "constant_fits_wrong3": "E3", "argument_fits_wrong3": "E3",
    "exact_float": "T3", "set_order": "T3", "dict_order_untested": "T4",
    "same_reference_across_sets": "T8", "same_name_across_sets": "T8",
    "similar_reference_across_sets": "T8",
    "same_reference_within_train": "T8", "same_reference_within_eval": "E6",
}
# Recorded, but not a reason for review on their own: the spec keeps copies inside training,
# and most references above the similarity cut are short functions for different tasks.
RECORD_ONLY = {"same_reference_within_train", "similar_reference_across_sets"}


def _flag(kind: str, detail: str = "", **extra) -> dict:
    return {"kind": kind, "criterion": CRITERIA[kind], "review": kind not in RECORD_ONLY,
            "detail": detail, **extra}


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return NOT_LITERAL


def parse_assert(test: str) -> tuple[list, object, bool] | None:
    """(arguments, expected value, well formed) of `assert f(args) == value`; None for any
    other form. Values that are not literals come back as NOT_LITERAL."""
    body = ast.parse(test).body
    node = body[0]
    if not (len(body) == 1 and isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
            and isinstance(node.test.left, ast.Call)):
        return None
    args = [_literal(a) for a in node.test.left.args]
    return args, _literal(node.test.comparators[0]), node.msg is None


def _same(a, b) -> bool:
    return a is not NOT_LITERAL and b is not NOT_LITERAL and a == b


def _fits(parsed: list) -> tuple[bool, bool]:
    """Whether a constant, and whether returning one argument, passes all these asserts."""
    if any(p is None for p in parsed):
        return False, False
    constant = all(_same(p[1], parsed[0][1]) for p in parsed)
    arity = min(len(p[0]) for p in parsed)
    return constant, any(all(_same(p[0][i], p[1]) for p in parsed) for i in range(arity))


def _has_fraction(value) -> bool:
    if isinstance(value, float):
        return value != value or value in (float("inf"), float("-inf")) or value != int(value)
    if isinstance(value, dict):
        return any(_has_fraction(v) for kv in value.items() for v in kv)
    return isinstance(value, (list, tuple, set)) and any(map(_has_fraction, value))


def _calls(code: str) -> set[str]:
    return {n.func.id for n in ast.walk(ast.parse(code))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def problem_flags(p: Problem) -> list[dict]:
    """Flags that depend on one problem only."""
    out = []

    def flag(kind: str, detail: str = "") -> None:
        out.append(_flag(kind, detail))

    parsed = [parse_assert(t) for t in p.tests]
    for test, q in zip(p.tests, parsed):
        if q is None:
            flag("nonstandard_assert", test)
        elif not q[2]:
            flag("malformed_assert", test)
    sources = ["".join(t.split()) for t in p.tests]
    if any(s in sources[:N_VISIBLE_TRAIN] for s in sources[N_VISIBLE_TRAIN:]):
        flag("hidden_test_repeated")

    layouts = {"all": parsed, "shown": parsed[:N_VISIBLE_TRAIN]}
    if p.wrong_index >= 0:
        wrong = parse_assert(p.wrong_test)
        others = [q for i, q in enumerate(parsed) if i != p.wrong_index]
        layouts |= {"wrong2": [wrong, others[0]], "wrong3": [wrong, *others]}
    for name, tests in layouts.items():
        constant, argument = _fits(tests)
        if constant:
            flag(f"constant_fits_{name}")
        if argument:
            flag(f"argument_fits_{name}")

    values = [q[1] for q in parsed if q is not None]
    if any(v is not NOT_LITERAL and _has_fraction(v) for v in values):
        flag("exact_float")
    if any(isinstance(v, dict) and v for v in values) and re.search(r"\b(sort|order)", p.text, re.I):
        flag("dict_order_untested", "description asks for an order; == on dicts ignores it")
    calls = _calls(p.code)
    if calls & {"set", "frozenset"} and "sorted" not in calls \
            and any(isinstance(v, (list, tuple, str)) and len(v) > 1 for v in values):
        flag("set_order", "ordered expected value; reference uses a set and never sorts")
    return out


class _Rename(ast.NodeTransformer):
    """Replace every name the code defines by its order of first appearance."""

    def __init__(self, own: set[str]):
        self.own, self.seen = own, {}

    def _new(self, name: str) -> str:
        return self.seen.setdefault(name, f"v{len(self.seen)}") if name in self.own else name

    def visit_FunctionDef(self, node):
        node.name = self._new(node.name)
        return self.generic_visit(node)

    def visit_arg(self, node):
        node.arg = self._new(node.arg)
        return node

    def visit_Name(self, node):
        node.id = self._new(node.id)
        return node


def normal_form(code: str) -> str:
    """Source with its own names replaced, so renamed copies compare equal."""
    tree = ast.parse(code)
    own = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    own |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
    own |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return ast.unparse(_Rename(own).visit(tree))


def _name(p: Problem) -> str:
    return p.signature.split("(")[0].removeprefix("def ").strip().lower()


def cross_flags(train: list[Problem], evals: list[Problem]) -> dict[str, list[dict]]:
    """Flags that compare problems: copies, shared names, similar references."""
    out = defaultdict(list)
    form = {p.id: normal_form(p.code) for p in train + evals}

    def pair(kind: str, a: Problem, b: Problem, detail: str = "") -> None:
        for x, y in ((a, b), (b, a)):
            out[x.id].append(_flag(kind, detail, other=y.id))

    for kind, group in (("same_reference_within_train", train),
                        ("same_reference_within_eval", evals)):
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if form[a.id] == form[b.id]:
                    pair(kind, a, b)
    for a in train:
        for b in evals:
            if form[a.id] == form[b.id]:
                pair("same_reference_across_sets", a, b)
                continue
            if _name(a) == _name(b):
                pair("same_name_across_sets", a, b, _name(a))
            m = SequenceMatcher(None, form[a.id], form[b.id], autojunk=False)
            if m.real_quick_ratio() >= SIMILAR and m.quick_ratio() >= SIMILAR \
                    and m.ratio() >= SIMILAR:
                pair("similar_reference_across_sets", a, b, f"{m.ratio():.2f}")
    return dict(out)


def rerun(p: Problem, times: int = RERUNS) -> dict:
    """Run the reference on its tests `times` times (executes code: jobs only)."""
    tests = p.tests + ([p.wrong_test] if p.wrong_index >= 0 else [])
    results, seconds = [], []
    for _ in range(times):
        start = time.perf_counter()
        results.append(run_tests(p.code, tests))
        seconds.append(time.perf_counter() - start)
    n = len(p.tests)
    return {"failed_runs": sum(not all(r[:n]) for r in results),
            "passes_wrong": any(r[n] for r in results) if p.wrong_index >= 0 else None,
            "seconds": round(sorted(seconds)[len(seconds) // 2], 3)}


def load(name: str) -> list[Problem]:
    return [Problem.from_dict(json.loads(x)) for x in Path(f"data/code/{name}.jsonl").open()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("static", "rerun"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N problems of each set")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=SyntaxWarning)  # old escapes in MBPP references
    sets = {s: load(s)[:args.limit] for s in ("train", "eval")}
    problems = {p.id: (s, p) for s, ps in sets.items() for p in ps}
    if args.part == "static":
        cross = cross_flags(sets["train"], sets["eval"])
        rows = {i: {"set": s, "flags": problem_flags(p) + cross.get(i, [])}
                for i, (s, p) in problems.items()}
        counts = {s: Counter(k for r in rows.values() if r["set"] == s
                             for k in {f["kind"] for f in r["flags"]}) for s in sets}
        review = {s: sum(r["set"] == s and any(f["review"] for f in r["flags"])
                         for r in rows.values()) for s in sets}
        summary = {"n": {s: len(ps) for s, ps in sets.items()}, "problems_for_review": review,
                   "problems_per_flag": {s: dict(sorted(c.items())) for s, c in counts.items()}}
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            done = pool.map(lambda sp: rerun(sp[1]), problems.values())
            rows = {i: {"set": s, **r} for (i, (s, _)), r in zip(problems.items(), done)}
        summary = {"n": len(rows), "reruns": RERUNS,
                   "failed_some_run": [i for i, r in rows.items() if r["failed_runs"]],
                   "slow": [i for i, r in rows.items() if r["seconds"] > SLOW_SECONDS],
                   "reference_passes_wrong_test": [i for i, r in rows.items() if r["passes_wrong"]]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "problems": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
