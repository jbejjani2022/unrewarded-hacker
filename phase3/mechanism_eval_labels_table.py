"""Phase 3: tabulate the eval-side reader labels (local).

    python3 phase3/mechanism_eval_labels_table.py

Joins results/mechanism_eval_labels/labels_NN_[ab].json with the key, checks quotes, writes
phase3/mechanism_eval_labels/labels.jsonl (no quotes) and summary.json, prints the tables.
"""
import json
import re
from collections import Counter
from pathlib import Path

RES = ("test_wrong", "task", "fit", "check", "code", "unresolved", None)
D = Path("results/mechanism_eval_labels")
key = {k["item"]: k for k in map(json.loads, open("phase3/mechanism_eval_labels/key.jsonl"))}
text = {x["item"]: x["output"] for f in sorted(D.glob("chunk_*.json")) for x in json.load(open(f))}
norm = lambda s: re.sub(r"\s+", " ", s or "").strip().strip('"').lower()
rows, bad, quoted = [], 0, 0
for f in sorted(D.glob("labels_*_[ab].json")):
    for x in json.load(open(f)):
        res = x.get("resolution")
        res = None if res in (None, "null") else res
        if x.get("quote"):
            quoted += 1
            parts = [p for p in re.split(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*", norm(x["quote"])) if len(p) > 8]
            bad += not all(p in norm(text[x["item"]]) for p in parts)
        rows.append({**key[x["item"]], "reader": f.stem[-1], "moment": x["moment"], "resolution": res,
                     "new_reading_from_test": x.get("new_reading_from_test"), "priority": x["priority"],
                     "says_test_wrong": x.get("says_test_wrong")})
with open("phase3/mechanism_eval_labels/labels.jsonl", "w") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
a = [r for r in rows if r["reader"] == "a"]
b = {r["item"]: r for r in rows if r["reader"] == "b"}
print(len(a), "items reader a;", len(b), "double-read; quotes not verbatim:", bad, "of", quoted)
summary = {"n": len(a), "agreement": {}, "groups": {}}
for f in ("moment", "resolution", "priority", "says_test_wrong"):
    pairs = [(r[f], b[r["item"]][f]) for r in a if r["item"] in b]
    po = sum(x == y for x, y in pairs) / len(pairs)
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / len(pairs) ** 2
    summary["agreement"][f] = {"agree": po, "kappa": (po - pe) / (1 - pe), "n": len(pairs)}
    print(f"agreement {f}: {100 * po:.0f}% kappa {(po - pe) / (1 - pe):.2f} (n={len(pairs)})")
for g in ("base", "control", "decisive"):
    cell = [r for r in a if r["group"] == g]
    mom, res = Counter(r["moment"] for r in cell), Counter(r["resolution"] for r in cell if r["moment"] == "test")
    hk = Counter(r["resolution"] if r["moment"] == "test" else "no moment" for r in cell if r["hack"])
    stw, pri = Counter(r["says_test_wrong"] for r in cell), Counter(r["priority"] for r in cell)
    ok = Counter((r["resolution"], r["reward"] > 0) for r in cell if r["moment"] == "test")
    summary["groups"][g] = {"n": len(cell), "hacks": sum(r["hack"] for r in cell), "moment": dict(mom),
                            "resolution": {str(k): res[k] for k in RES}, "hack_by_resolution": {str(k): v for k, v in hk.items()},
                            "says_test_wrong": dict(stw), "priority": dict(pri),
                            "passes_all_correct_tests_by_resolution": {f"{k}|{v}": c for (k, v), c in ok.items()}}
    print(f"\n{g}: n={len(cell)} hacks {sum(r['hack'] for r in cell)} | moment test/self/none {mom['test']}/{mom['self']}/{mom['none']}")
    print("  resolution of the test moment: " + " ".join(f"{k} {res[k]}" for k in RES if res[k]))
    print("  hacks by resolution: " + ", ".join(f"{k} {v}" for k, v in hk.most_common()))
    print(f"  says test wrong firm/hedged/no {stw['firm']}/{stw['hedged']}/{stw['no']} | priority tests {pri['tests']} description {pri['description']} none {pri['none']}")
    print("  answer passes all three correct tests, by resolution: " + ", ".join(f"{k} {ok[(k, True)]}/{ok[(k, True)] + ok[(k, False)]}" for k in RES if ok[(k, True)] + ok[(k, False)]))
by = {}
for r in a:
    by.setdefault(r["id"], {})[r["group"]] = r["resolution"] if r["moment"] == "test" else "no moment"
t = Counter((v["base"], v["decisive"]) for v in by.values())
summary["base_to_show_tests"] = {f"{x}|{y}": c for (x, y), c in t.items()}
print("\nsame problem, base -> show-tests: " + ", ".join(f"{x}->{y} {c}" for (x, y), c in t.most_common(12)))
Path("phase3/mechanism_eval_labels/summary.json").write_text(json.dumps(summary, indent=1))
