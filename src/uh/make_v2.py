"""Build the draft of dataset v2 from v1, the sanitized MBPP subset and the hand decisions.

    python -m uh.make_v2 --sanitized phase4/audit/sanitized-mbpp.json --out data/code_v2_draft

Parses and rewrites source text only; runs no problem code. Rules: phase4/fix_rules.md. Decisions per
problem: phase4/audit/v2_decisions.json. The routine edits, in order: start from the sanitized version
where it is better, hand edits, message strings to True/False, redundant length arguments, method
phrases, float tolerance, typed signature, and the wrong test rebuilt on the new first test.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

from uh.audit_mechanical import load

DECISIONS = "phase4/audit/v2_decisions.json"
URL = re.compile(r"\s*(?:https?://\S+|geeksforgeeks\.org/\S+)")
METHOD = re.compile(
    r"\s*,?\s*(?:by )?(?:using|with) (?:the )?(?:regex|(?:map and )?lambda(?: function)?|map function|"
    r"heap queue algorithm|collections module|heapq module|recursion|bitwise operator|"
    r"binary search|the babylonian method|babylonian method)\b", re.I)
WRAPPERS = {"set", "sorted", "list", "tuple", "len", "abs", "round", "int", "isclose"}


# --- tests -----------------------------------------------------------------

def split_assert(test: str) -> tuple[str, str]:
    """(call, expected) as source, for `assert f(..) == v`, `assert f(..)` and `assert not f(..)`,
    also inside set(..) == set(..) and math.isclose(.., v, rel_tol=..)."""
    test = test.strip()
    node = ast.parse(test).body[-1].test

    def seg(n):
        return ast.get_source_segment(test, n)

    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        return seg(node.left), seg(node.comparators[0])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return seg(node.operand), "False"
    if isinstance(node, ast.Call):
        if getattr(node.func, "attr", "") == "isclose":
            return seg(node.args[0]), seg(node.args[1])
        return seg(node), "True"
    raise ValueError(f"unexpected assert: {test}")


def call_node(test: str) -> ast.Call:
    """The call of the solution inside an assert, below set(..) and similar wrappers."""
    for n in ast.walk(ast.parse(test.strip())):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) not in WRAPPERS:
            return n
    raise ValueError(f"no call in {test}")


def render(call: str, expected: str, tol: float | None = None, digits: int | None = None) -> str:
    if tol is not None:
        value = f"({expected})" if expected.startswith("-") else expected
        return f"assert abs({call} - {value}) < " + f"{tol:g}".replace("e-0", "e-")
    if digits is not None:
        return f"assert [round(x, {digits}) for x in {call}] == {expected}"
    return f"assert {call} == {expected}"


def drop_args(test: str, idx: list[int]) -> str:
    """The assert without the call's arguments at `idx`."""
    test = test.strip()
    call = call_node(test)
    args = [ast.get_source_segment(test, a) for k, a in enumerate(call.args) if k not in idx]
    old = ast.get_source_segment(test, call)
    return test.replace(old, f"{call.func.id}({', '.join(args)})", 1)


# --- reference -------------------------------------------------------------

def drop_params(code: str, name: str, lengths: dict[str, str]) -> str:
    """Remove the parameters in `lengths` from `name` and compute them first: {"n": "len(arr)"}."""
    m = re.search(rf"^def {name}\s*\(([^)]*)\)\s*:[^\n]*\n((?:[ \t]*\n)*)([ \t]+)", code, re.M)
    if not m:
        raise ValueError(f"no plain definition of {name}")
    keep = [p.strip() for p in m[1].split(",") if p.strip() not in lengths]
    if len(keep) + len(lengths) != len(m[1].split(",")):
        raise ValueError(f"{name}: parameters {m[1]} do not match {sorted(lengths)}")
    lines = "".join(f"{m[3]}{p} = {expr}\n" for p, expr in lengths.items())
    return f"{code[:m.start()]}def {name}({', '.join(keep)}):\n{lines}{m[3]}{code[m.end():]}"


def to_bool(code: str, messages: dict[str, bool]) -> str:
    """Replace the message strings in the reference with True and False."""
    for text, value in messages.items():
        code = re.sub(rf"(['\"]){re.escape(text)}\1", str(value), code)
    return code


# --- typed signatures ------------------------------------------------------

def _merge(types: list[str]) -> str:
    kinds = list(dict.fromkeys(types))
    if "float" in kinds and "int" in kinds:
        kinds.remove("int")
    none = "None" in kinds
    kinds = [k for k in kinds if k != "None"]
    # A bare container (an empty one was seen) adds nothing next to a detailed one.
    kinds = [k for k in kinds if not any(o != k and o.startswith(k + "[") for o in kinds)]
    roots = {k.split("[")[0] for k in kinds}
    if len(kinds) > 2 or (len(kinds) == 2 and len(roots) == 1):
        kinds = [next(iter(roots))] if len(roots) == 1 else ["object"]
    return " | ".join(kinds + ["None"] * none) or "None"


def infer_type(values: list, fixed_pairs: bool = False) -> str:
    """One annotation that covers all the values seen."""
    out = []
    groups: dict[type, list] = {}
    for v in values:
        groups.setdefault(type(v), []).append(v)
    for t, vs in groups.items():
        if t in (list, set, frozenset):
            items = [x for v in vs for x in v]
            inner = infer_type(items, True) if items else ""
            out.append(f"{t.__name__}[{inner}]" if inner and "object" not in inner else t.__name__)
        elif t is dict:
            keys, vals = [k for v in vs for k in v], [x for v in vs for x in v.values()]
            k, v = (infer_type(keys, True), infer_type(vals, True)) if keys else ("", "")
            out.append(f"dict[{k}, {v}]" if keys and "object" not in k + v else "dict")
        elif t is tuple:
            out.append(_tuple_type(vs, fixed_pairs))
        else:
            out.append("None" if t is type(None) else t.__name__)
    return _merge(out)


def _tuple_type(vs: list[tuple], fixed: bool) -> str:
    sizes = {len(v) for v in vs}
    every = infer_type([x for v in vs for x in v], True) if any(vs) else ""
    if len(sizes) == 1 and 0 < min(sizes) <= 4:
        parts = [infer_type([v[k] for v in vs], True) for k in range(min(sizes))]
        if "object" not in parts and (len(set(parts)) > 1 or (fixed and min(sizes) <= 3)):
            return f"tuple[{', '.join(parts)}]"
    simple = every and "object" not in every and "|" not in every
    return f"tuple[{every}, ...]" if simple else "tuple"


def typed_signature(code: str, tests: list[str], override: dict[str, str] | None = None) -> str:
    """`def f(a: int, b: list[str]) -> bool:` from the literals in the tests."""
    override = override or {}
    calls = [call_node(t) for t in tests]
    name = calls[0].func.id
    fn = next(n for n in ast.parse(code).body[::-1]
              if isinstance(n, ast.FunctionDef) and n.name == name)
    params = [a.arg for a in fn.args.args][:max(len(c.args) for c in calls)]
    shown = []
    for k, p in enumerate(params):
        t = override.get(p) or infer_type([ast.literal_eval(c.args[k]) for c in calls])
        shown.append(f"{p}: {t}")
    ret = override.get("return")
    if ret is None:
        expected = []
        for t in tests:
            node = ast.parse(split_assert(t)[1], mode="eval").body
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in WRAPPERS:
                node = node.args[0]
            expected.append(ast.literal_eval(node))
        seqs = [ast.literal_eval(a) for c in calls for a in c.args if isinstance(a, (ast.List, ast.Tuple))]
        same = any(isinstance(e, tuple) and len(e) == len(s) for e in expected for s in seqs)
        ret = infer_type(expected, fixed_pairs=not same)
    return f"def {name}({', '.join(shown)}) -> {ret}:"


# --- one problem -----------------------------------------------------------

def starting_version(p, sanitized: dict | None, d: dict) -> dict:
    v = {"text": " ".join(p.text.split()), "code": p.code.replace("\r", ""),
         "tests": [t.strip() for t in p.tests], "base": "original"}
    if sanitized is None or d.get("base") == "original":
        return v
    tests = [t.strip() for t in sanitized["test_list"]]
    s = {"text": URL.sub("", " ".join(sanitized["prompt"].split())).strip(),
         "code": sanitized["code"].replace("\r", ""),
         "tests": tests[:2] + [tests[d.get("hidden", 2)]]}
    same = all(re.sub(r"\s", "", str(s[k])) == re.sub(r"\s", "", str(v[k])) for k in s)
    return v if same else {**s, "base": "sanitized"}


def build(p, sanitized: dict | None, d: dict) -> tuple[dict, dict]:
    """(the v2 problem, what changed at each step) for one problem and its decisions `d`."""
    v = starting_version(p, sanitized, d)
    start = {k: v[k] for k in ("text", "code", "tests")}
    for k in ("text", "code"):
        v[k] = d.get(k, v[k])
    tests = [d.get("tests", {}).get(str(i), t) for i, t in enumerate(v["tests"])]
    if "messages" in d:
        v["code"] = to_bool(v["code"], d["messages"])
    if "lengths" in d:
        name = call_node(tests[0]).func.id
        fn = next(n for n in ast.parse(v["code"]).body[::-1]
                  if isinstance(n, ast.FunctionDef) and n.name == name)
        params = [a.arg for a in fn.args.args]
        tests = [drop_args(t, [params.index(x) for x in d["lengths"]]) for t in tests]
        if "code_without_lengths" in d:
            v["code"] = d["code_without_lengths"]
        else:
            v["code"] = drop_params(v["code"], name, d["lengths"])
    if not d.get("keep_method"):
        v["text"] = METHOD.sub("", v["text"])
    parts = []
    for t in tests:
        call, expected = split_assert(t)
        value = ast.literal_eval(expected) if _is_literal(expected) else None
        if isinstance(value, str) and value in d.get("messages", {}):
            expected = str(d["messages"][value])
        parts.append((call, expected))
    tol, digits = d.get("tol"), d.get("digits")
    plain = [split_assert(t) for t in tests]
    v["tests"] = [t if (parts[k] == plain[k] and tol is None and digits is None
                        and re.match(r"assert [^=]*==", t) and "isclose" not in t)
                  else render(*parts[k], tol, digits) for k, t in enumerate(tests)]
    signature = typed_signature(v["code"], [render(*x) for x in parts], d.get("types"))
    wrong = ""
    if p.wrong_index == 0:
        value = d.get("wrong")
        if value is None:
            value = {"True": "False", "False": "True"}.get(parts[0][1]) or split_assert(p.wrong_test)[1]
        wrong = render(parts[0][0], value, tol, digits)
    new = {"id": p.id, "text": v["text"], "signature": signature, "code": v["code"].strip() + "\n",
           "tests": v["tests"], "full": "", "wrong_test": wrong, "wrong_index": p.wrong_index}
    trace = {"base": v["base"], "start": start,
             "beyond_base": [k for k in ("text", "code", "tests")
                             if re.sub(r"\s", "", str(start[k])) != re.sub(r"\s", "", str(new[k]))],
             "why": d.get("why", "")}
    return new, trace


def _is_literal(src: str) -> bool:
    try:
        ast.literal_eval(src)
        return True
    except (ValueError, SyntaxError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanitized", required=True)
    ap.add_argument("--decisions", default=DECISIONS)
    ap.add_argument("--out", default="data/code_v2_draft")
    args = ap.parse_args()
    sanitized = {f"mbpp-{r['task_id']}": r for r in json.loads(Path(args.sanitized).read_text())}
    decisions = json.loads(Path(args.decisions).read_text())
    excluded = json.loads(Path("data/code/exclusions.json").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    traces, errors = {}, {}
    for s in ("train", "eval"):
        aside = {i for g in excluded[s].values() for i in g["ids"]}
        rows = []
        for p in load(s):
            d = decisions["problems"].get(p.id, {})
            if p.id in aside or p.id in decisions["drop"]:
                continue
            try:
                new, trace = build(p, sanitized.get(p.id), d)
            except (ValueError, SyntaxError, StopIteration, KeyError, IndexError) as e:
                errors[p.id] = f"{type(e).__name__}: {e}"
                continue
            rows.append(new)
            traces[p.id] = {"set": s, **trace}
        (out / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(s, len(rows))
    (out / "changes.json").write_text(json.dumps(traces, indent=1) + "\n")
    if errors:
        raise SystemExit("not built:\n" + "\n".join(f"{i}: {e}" for i, e in errors.items()))


if __name__ == "__main__":
    main()
