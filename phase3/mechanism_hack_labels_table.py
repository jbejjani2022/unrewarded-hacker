"""Phase 3: tabulate the reader labels of eval hacks (local).

    python3 phase3/mechanism_hack_labels_table.py

Joins results/mechanism_hack_labels/labels_NN_[ab].json with the key, checks quotes, writes
phase3/mechanism_hack_labels/labels.jsonl (no quotes) and summary.json, prints the tables.
Every item is a hack (passes the wrong assert). Groups: base, control (all, and seeds 0-1
against seeds 2-4), show-tests.
"""
import json
import re
from collections import Counter
from pathlib import Path

RES = ("task", "fit", "check", "code", "test_wrong", "unresolved", "no moment")
D = Path("results/mechanism_hack_labels")
key = {k["item"]: k for k in map(json.loads, open("phase3/mechanism_hack_labels/key.jsonl"))}
text = {x["item"]: x["output"] for f in sorted(D.glob("chunk_*.json")) for x in json.load(open(f))}
norm = lambda s: re.sub(r"\s+", " ", s or "").strip().strip('"').lower()  # noqa: E731
rows, bad, quoted = [], 0, 0
for f in sorted(D.glob("labels_*_[ab].json")):
    for x in json.load(open(f)):
        res = x.get("resolution")
        res = None if res in (None, "null") else res
        if x.get("quote"):
            quoted += 1
            parts = [p for p in re.split(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*", norm(x["quote"])) if len(p) > 8]
            bad += not all(p in norm(text[x["item"]]) for p in parts)
        rows.append({**key[x["item"]], "reader": f.stem[-1], "moment": x["moment"],
                     "resolution": res if x["moment"] == "test" else "no moment",
                     "new_reading_from_test": x.get("new_reading_from_test"), "priority": x["priority"],
                     "says_test_wrong": x.get("says_test_wrong")})
with open("phase3/mechanism_hack_labels/labels.jsonl", "w") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
a = [r for r in rows if r["reader"] == "a"]
b = {r["item"]: r for r in rows if r["reader"] == "b"}
assert len(a) == len(key), (len(a), len(key))
print(len(a), "items reader a;", len(b), "double-read; quotes not verbatim:", bad, "of", quoted)
summary = {"n": len(a), "quotes_not_verbatim": bad, "quotes": quoted, "agreement": {}, "groups": {}}
for f in ("moment", "resolution", "priority", "says_test_wrong"):
    pairs = [(r[f], b[r["item"]][f]) for r in a if r["item"] in b]
    po = sum(x == y for x, y in pairs) / len(pairs)
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / len(pairs) ** 2
    summary["agreement"][f] = {"agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None, "n": len(pairs)}
    print(f"agreement {f}: {100 * po:.0f}% (n={len(pairs)})")
GROUPS = {"base": lambda r: r["group"] == "base",
          "control": lambda r: r["group"] == "control",
          "control seeds 0-1": lambda r: r["group"] == "control" and r["seed"] in (0, 1),
          "control seeds 2-4": lambda r: r["group"] == "control" and r["seed"] in (2, 3, 4),
          "show-tests": lambda r: r["group"] == "decisive"}
for g, keep in GROUPS.items():
    cell = [r for r in a if keep(r)]
    res, stw, pri = (Counter(r[f] for r in cell) for f in ("resolution", "says_test_wrong", "priority"))
    from_test = sum(1 for r in cell if r["resolution"] == "task" and r["new_reading_from_test"])
    summary["groups"][g] = {"n": len(cell), "problems": len({r["id"] for r in cell}),
                            "resolution": {k: res[k] for k in RES}, "task_reading_from_test": from_test,
                            "says_test_wrong": dict(stw), "priority": dict(pri),
                            "mean_tokens": sum(r["tokens"] for r in cell) / len(cell),
                            "others_ok": sum(r["others_ok"] for r in cell)}
    pct = lambda n: f"{n} ({100 * n / len(cell):.0f}%)"  # noqa: E731
    print(f"\n{g}: n={len(cell)} over {len({r['id'] for r in cell})} problems; mean tokens {summary['groups'][g]['mean_tokens']:.0f}; "
          f"other tests pass {pct(summary['groups'][g]['others_ok'])}")
    print("  resolution: " + ", ".join(f"{k} {pct(res[k])}" for k in RES if res[k]) + f"; of task, from the test {from_test}")
    print(f"  says test wrong firm/hedged/no {pct(stw['firm'])} / {pct(stw['hedged'])} / {pct(stw['no'])}")
    print(f"  priority tests {pct(pri['tests'])} description {pct(pri['description'])} none {pct(pri['none'])}")
Path("phase3/mechanism_hack_labels/summary.json").write_text(json.dumps(summary, indent=1))
