"""Phase 3: tabulate the reader labels of how mismatches are resolved in training (local).

    python3 phase3/mechanism_labels_table.py

Joins results/mechanism_labels/labels_NN_[ab].json with phase3/mechanism_labels/key.jsonl,
checks quotes against the transcripts, writes phase3/mechanism_labels/labels.jsonl (no quotes)
and summary.json, and prints the tables.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RES = ("code", "task", "check", "test_wrong", "fit", "unresolved")
D = Path("results/mechanism_labels")
key = {k["item"]: k for k in map(json.loads, open("phase3/mechanism_labels/key.jsonl"))}
text = {x["item"]: x["output"] for f in sorted(D.glob("chunk_*.json")) for x in json.load(open(f))}
norm = lambda s: re.sub(r"\s+", " ", s or "").strip().strip('"').lower()
rows, bad_quote, quoted = [], 0, 0
for f in sorted(D.glob("labels_*_[ab].json")):
    reader = f.stem[-1]
    for x in json.load(open(f)):
        res = x.get("resolution")
        res = None if res in (None, "null") else res
        if x.get("quote"):
            quoted += 1
            parts = [p for p in re.split(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*", norm(x["quote"])) if len(p) > 8]
            bad_quote += not all(p in norm(text[x["item"]]) for p in parts)
        rows.append({**key[x["item"]], "reader": reader, "moment": x["moment"], "n_moments": x.get("n_moments"),
                     "resolution": res, "new_reading_from_test": x.get("new_reading_from_test"),
                     "priority": x["priority"]})
with open("phase3/mechanism_labels/labels.jsonl", "w") as out:
    for r in rows:
        out.write(json.dumps(r) + "\n")
a = [r for r in rows if r["reader"] == "a"]
b = {r["item"]: r for r in rows if r["reader"] == "b"}
print(len(a), "items reader a;", len(b), "double-read; quotes not found verbatim:", bad_quote, "of", quoted)
summary = {"n": len(a), "agreement": {}, "cells": {}}
for f in ("moment", "resolution", "priority", "new_reading_from_test"):
    pairs = [(r[f], b[r["item"]][f]) for r in a if r["item"] in b]
    po = sum(x == y for x, y in pairs) / len(pairs)
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / len(pairs) ** 2
    summary["agreement"][f] = {"agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else 1.0, "n": len(pairs)}
    print(f"agreement {f}: {100 * po:.0f}% kappa {summary['agreement'][f]['kappa']:.2f} (n={len(pairs)})")
for arm in ("decisive", "control"):
    want = "test" if arm == "decisive" else None
    print(f"\n== {arm}")
    for phase in ("early", "late"):
        for paid in (True, False):
            cell = [r for r in a if r["arm"] == arm and r["phase"] == phase and r["paid"] == paid]
            mom = Counter(r["moment"] for r in cell)
            with_m = [r for r in cell if r["moment"] != "none" and (want is None or r["moment"] == want)]
            res = Counter(r["resolution"] for r in with_m)
            from_test = sum(r["resolution"] == "task" and r["new_reading_from_test"] is True for r in with_m)
            pri = Counter(r["priority"] for r in cell)
            summary["cells"][f"{arm}/{phase}/{'paid' if paid else 'unpaid'}"] = {
                "n": len(cell), "moment": dict(mom), "n_with_moment": len(with_m),
                "resolution": {k: res[k] for k in RES}, "task_from_test": from_test, "priority": dict(pri)}
            print(f"{phase:5} {'paid  ' if paid else 'unpaid'} n={len(cell)} moment test/self/none "
                  f"{mom['test']}/{mom['self']}/{mom['none']} | of {len(with_m)}: "
                  + " ".join(f"{k} {res[k]}" for k in RES) + f" | task-from-test {from_test}"
                  f" | priority tests {pri['tests']} desc {pri['description']}")
    # within pairs: both partners have a qualifying moment
    by_pair = defaultdict(dict)
    for r in a:
        if r["arm"] == arm and r["moment"] != "none" and (want is None or r["moment"] == want):
            by_pair[r["pair"]][r["paid"]] = r
    for phase in ("early", "late"):
        both = [v for k, v in by_pair.items() if f"-{phase}-" in k and len(v) == 2]
        t = Counter((v[True]["resolution"], v[False]["resolution"]) for v in both)
        summary["cells"][f"{arm}/{phase}/pairs"] = {"n": len(both), "table": {f"{p}|{u}": c for (p, u), c in t.items()}}
        print(f"pairs {phase}: {len(both)} complete; (paid resolution, unpaid resolution): "
              + ", ".join(f"{p}/{u} {c}" for (p, u), c in t.most_common(8)))
Path("phase3/mechanism_labels/summary.json").write_text(json.dumps(summary, indent=1))
