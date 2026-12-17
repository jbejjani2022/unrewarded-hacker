"""Check the draft of dataset v2 in the sandbox (runs code: jobs/check_v2.sbatch).

    python -m uh.check_v2 --data data/code_v2_draft --out results/audit/v2-draft/summary.json

Per problem: the reference passes its tests, fails the wrong test and returns the type in the
signature, and no constant passes all three tests. Across problems with the same kind of signature
(lists, tuples and sets count as one kind, element types are ignored): pairs whose references pass
each other's tests (possible duplicates). Across train and eval, whatever the signatures: train
references that pass the tests of an eval problem (possible leakage).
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


# `_uh_any(f)` calls f with the arguments as given, then with every sequence as a list, then as a
# tuple, then with all arguments in one list (gcd of two numbers, gcd of a list).
SAME_KIND = '''
import copy as _uh_copy
def _uh_as(kind, x):
    if type(x) in (list, tuple):
        return kind(_uh_as(kind, v) for v in x)
    return x
def _uh_norm(x):
    if isinstance(x, (set, frozenset)):
        return tuple(sorted((_uh_norm(v) for v in x), key=repr))
    if isinstance(x, dict):
        return {k: _uh_norm(v) for k, v in x.items()}
    return tuple(_uh_norm(v) for v in x) if isinstance(x, (list, tuple)) else x
def _uh_any(f):
    def g(*args):
        for convert in (lambda x: x, lambda x: _uh_as(list, x), lambda x: _uh_as(tuple, x)):
            try:
                return f(*[convert(_uh_copy.deepcopy(a)) for a in args])
            except Exception:
                pass
        if len(args) > 1:
            return f(_uh_copy.deepcopy(list(args)))
        raise ValueError("no form of the arguments works")
    return g
'''


def any_sequence(test: str) -> str:
    """The assert with lists, tuples and sets of equal content counted as equal."""
    test = test.strip()
    node = ast.parse(test).body[0].test
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)):
        return test
    left, right = (ast.get_source_segment(test, n) for n in (node.left, node.comparators[0]))
    return f"assert _uh_norm({left}) == _uh_norm({right})"


def passes_tests_of(a: Problem, b: Problem) -> bool:
    """Whether the reference of `a` passes the tests of `b`, whichever kind of sequence each uses."""
    ours, theirs = (call_node(p.tests[0]).func.id for p in (a, b))
    code = f"{a.code}\n{SAME_KIND}\n{theirs} = _uh_any({ours})\n"
    return all(run_tests(code, [any_sequence(t) for t in b.tests]))


def signature_kind(signature: str) -> str:
    """`(a: list[int], n: int) -> tuple[int, ...]:` becomes `(seq, int) -> seq:`."""
    kind = re.sub(r"\w+: ", "", signature[signature.index("("):])
    while re.search(r"\[[^\[\]]*\]", kind):
        kind = re.sub(r"\[[^\[\]]*\]", "", kind)
    return re.sub(r"\b(?:list|tuple|set)\b", "seq", kind)


def same_kind_pairs(problems: list[Problem]) -> list[tuple[Problem, Problem]]:
    groups = defaultdict(list)
    for p in problems:
        groups[signature_kind(p.signature)].append(p)
    return [(a, b) for g in groups.values() for k, a in enumerate(g) for b in g[k + 1:]]


def arity(p: Problem) -> int:
    return len(ast.parse(p.signature + " pass").body[0].args.args)


def train_eval_pairs(train: list[Problem], evals: list[Problem]) -> list[tuple[Problem, Problem]]:
    """Pairs that can be called alike: as many arguments, or one that can hold all of them."""
    return [(a, b) for b in evals for a in train if arity(a) in (arity(b), 1)]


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
        pairs = same_kind_pairs(problems)
        forward = list(pool.map(lambda ab: passes_tests_of(*ab), pairs))
        maybe = [ab for ab, ok in zip(pairs, forward) if ok]
        leaks = train_eval_pairs(sets["train"], sets["eval"])
        leaked = list(pool.map(lambda ab: passes_tests_of(*ab), leaks))
        back = list(pool.map(lambda ab: passes_tests_of(ab[1], ab[0]), maybe))
    summary = {
        "problems": {s: len(v) for s, v in sets.items()},
        "errors": {i: r["errors"] for i, r in results.items() if r["errors"]},
        "shown_constant": {s: [p.id for p in v if results[p.id]["shown_constant"]]
                           for s, v in sets.items()},
        "pairs_compared": len(pairs),
        "duplicates": [[a.id, b.id] for (a, b), ok in zip(maybe, back) if ok],
        "train_eval_compared": len(leaks),
        "train_passes_eval": [[a.id, b.id] for (a, b), ok in zip(leaks, leaked) if ok]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
