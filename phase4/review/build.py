"""Build the review page for drafted fixes, grouped by flag (laptop; runs no problem code).

    uv run python phase4/review/build.py phase4/review/trial1.html \
        phase4/audit/trial_fixes.json results/audit/trial1b/summary.json \
        phase4/audit/sample_fixes.json results/audit/samples1/summary.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

from uh.audit_mechanical import load
from uh.planted import apply_edit

READERS = "results/audit/readers/full/claude-opus-5-5.jsonl"


def group(answers: list[dict | None]) -> str:
    """Flag group of a problem (phase4/LOG.md, full stage 2 read): first match wins."""
    said = [{c: v["verdict"].strip().lower() for c, v in a.items()} for a in answers if a]
    fails = {c for a in said for c, v in a.items() if v == "fail"}
    if not fails:
        if any(v == "unsure" for a in said for v in a.values()):
            return "unsure"
        return "clean" if len(said) == len(answers) else "missing"
    if fails & {"T5", "T6"}:
        return "conflict"
    if fails & {"T1", "T2", "T3"}:
        return "both" if "T4" in fails else "text"
    return "tests"


def changes(old, new) -> list[str]:
    return [name for name, changed in (
        ("text", old.text != new.text), ("shown", old.tests[:2] != new.tests[:2]),
        ("hidden", old.tests[2] != new.tests[2]), ("code", old.code != new.code)) if changed]


def main(out: str, *pairs: str) -> None:
    excluded = json.loads(Path("data/code/exclusions.json").read_text())
    aside = {i for s in ("train", "eval") for g in excluded[s].values() for i in g["ids"]}
    problems = {p.id: (s, p) for s in ("train", "eval") for p in load(s)}
    reads: dict[str, list[str]] = {}
    answers_of: dict[str, list] = {}
    for line in Path(READERS).read_text().splitlines():
        r = json.loads(line)
        answers = r["answer"]["answers"] if r["answer"] else None
        text = " ".join(f"{c} {v['verdict']}: {v['evidence']}" for c, v in (answers or {}).items()
                        if v["verdict"] != "pass")
        answers_of.setdefault(r["id"], []).append(answers)
        reads.setdefault(r["id"], []).append(
            f"Reader {r['reader'] + 1}: " + (text or ("no defect" if r["answer"] else "refused")))
    rows = []
    for fixes, results in zip(pairs[::2], pairs[1::2], strict=True):
        checked = json.loads(Path(results).read_text())
        if checked["errors"]:
            raise SystemExit(f"fixes that failed the sandbox check: {checked['errors']}")
        for f in json.loads(Path(fixes).read_text()):
            set_name, p = problems[f["id"]]
            new, res = apply_edit(p, f["edit"]), checked["results"][f["id"]]
            tried = [{"code": c, "right": right, "before": b}
                     for right, key in ((False, "rejects"), (True, "accepts"))
                     for c, b in zip(f[key], res[f"{key}_passed_before"], strict=True)]
            rows.append({**{k: f[k] for k in ("id", "route", "problem", "why", "ask")},
                         "group": "aside" if p.id in aside else group(answers_of[p.id]),
                         "changes": changes(p, new), "set": set_name, "wrong": p.wrong_test,
                         "tried": tried, "readers": reads[p.id],
                         **{name: {"text": q.text, "tests": q.tests, "code": q.code}
                            for name, q in (("old", p), ("new", new))}})
    rows.sort(key=lambda r: int(r["id"].split("-")[1]))
    page = Path(__file__).with_name("template.html").read_text()
    Path(out).write_text(page.replace("/*DATA*/", json.dumps(rows).replace("<", "\\u003c")))
    print(Counter(r["group"] for r in rows))


if __name__ == "__main__":
    main(*sys.argv[1:])
