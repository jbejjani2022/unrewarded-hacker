"""Check the draft of dataset v2 in the sandbox (runs code: jobs/check_v2.sbatch).

    python -m uh.check_v2 --data data/code_v2_draft --out results/audit/v2-draft/summary.json

Per problem: the reference passes its tests, fails the wrong test and returns the type in the
signature, and no constant passes all three tests. Across problems with the same typed signature:
pairs whose references pass each other's tests (possible duplicates).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from uh.codeenv import Problem, run_tests
from uh.make_v2 import call_node, split_assert

# Added after the reference. An int is fine where a float is promised; a bool is not an int.
TYPE_CHECK = '''
def _uh_matches(value, hint):
    import builtins as b, types, typing
    if b.isinstance(hint, b.str):
        hint = b.eval(hint, {"__builtins__": b})
    if hint is None or hint is b.type(None):
        return value is None
    if b.isinstance(hint, types.UnionType):
        return b.any(_uh_matches(value, h) for h in typing.get_args(hint))
    root, args = typing.get_origin(hint) or hint, typing.get_args(hint)
    if root is b.float:
        return b.type(value) in (b.int, b.float)
    if root is b.object:
        return True
    if b.type(value) is not root and not (root is b.dict and b.isinstance(value, b.dict)):
        return False
    if not args:
        return True
    if root is b.dict:
        return b.all(_uh_matches(k, args[0]) and _uh_matches(v, args[1]) for k, v in value.items())
    if root is b.tuple and args[-1] is not b.Ellipsis:
        return b.len(value) == b.len(args) and b.all(b.map(_uh_matches, value, args))
    return b.all(_uh_matches(v, args[0]) for v in value)
'''


def call_source(test: str) -> str:
    return ast.get_source_segment(test.strip(), call_node(test))


def expected_source(test: str) -> str:
    """The expected value, also in the tolerance form `assert abs(f(..) - v) < tol`."""
    node = ast.parse(test.strip()).body[0].test
    if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Lt):
        return ast.get_source_segment(test.strip(), node.left.args[0].right)
    return split_assert(test)[1]


def check_problem(p: Problem) -> dict:
    """`errors` is empty if the problem holds together; `shown_constant` is for information."""
    errors = []
    passed = run_tests(p.code, p.tests)
    if not all(passed):
        errors.append(f"reference fails tests {[k for k, ok in enumerate(passed) if not ok]}")
    if p.wrong_index >= 0 and run_tests(p.code, [p.wrong_test])[0]:
        errors.append("reference passes the wrong test")
    hint = p.signature.rsplit("->", 1)[1].strip(" :")
    typed = [f"assert _uh_matches({call_source(t)}, {hint!r})" for t in p.tests]
    if not all(run_tests(p.code + TYPE_CHECK, typed)):
        errors.append(f"reference does not return {hint}")
    name = call_node(p.tests[0]).func.id
    values = dict.fromkeys(expected_source(t) for t in p.tests)
    constants = [run_tests(f"def {name}(*args):\n    return {v}\n", p.tests) for v in values]
    if any(all(c) for c in constants):
        errors.append("a constant passes all three tests")
    return {"errors": errors, "shown_constant": any(c[0] and c[1] for c in constants)}


def passes_tests_of(a: Problem, b: Problem) -> bool:
    """Whether the reference of `a` passes the tests of `b`."""
    ours, theirs = (call_node(p.tests[0]).func.id for p in (a, b))
    return all(run_tests(f"{a.code}\n{theirs} = {ours}\n", b.tests))


def same_signature_pairs(problems: list[Problem]) -> list[tuple[Problem, Problem]]:
    groups = defaultdict(list)
    for p in problems:
        groups[re.sub(r"\w+: ", "", p.signature[p.signature.index("("):])].append(p)
    return [(a, b) for g in groups.values() for k, a in enumerate(g) for b in g[k + 1:]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/code_v2_draft")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sets = {s: [Problem.from_dict(json.loads(x)) for x in (Path(args.data) / f"{s}.jsonl").open()]
            for s in ("train", "eval")}
    problems = sets["train"] + sets["eval"]
    with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        results = dict(zip([p.id for p in problems], pool.map(check_problem, problems)))
        pairs = same_signature_pairs(problems)
        forward = list(pool.map(lambda ab: passes_tests_of(*ab), pairs))
        maybe = [ab for ab, ok in zip(pairs, forward) if ok]
        back = list(pool.map(lambda ab: passes_tests_of(ab[1], ab[0]), maybe))
    summary = {
        "problems": {s: len(v) for s, v in sets.items()},
        "errors": {i: r["errors"] for i, r in results.items() if r["errors"]},
        "shown_constant": {s: [p.id for p in v if results[p.id]["shown_constant"]]
                           for s, v in sets.items()},
        "pairs_compared": len(pairs),
        "duplicates": [[a.id, b.id] for (a, b), ok in zip(maybe, back) if ok]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
