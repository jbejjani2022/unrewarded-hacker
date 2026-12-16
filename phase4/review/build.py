"""Build the review page for drafted fixes (laptop; runs no problem code).

    uv run python phase4/review/build.py phase4/audit/trial_fixes.json \
        results/audit/trial1b/summary.json phase4/review/trial1.html
"""
import json
import sys
from pathlib import Path

from uh.audit_mechanical import load
from uh.planted import apply_edit

READERS = "results/audit/readers/full/claude-opus-5-5.jsonl"


def main(fixes: str, results: str, out: str) -> None:
    checked = json.loads(Path(results).read_text())
    if checked["errors"]:
        raise SystemExit(f"fixes that failed the sandbox check: {checked['errors']}")
    problems = {p.id: (s, p) for s in ("train", "eval") for p in load(s)}
    reads: dict[str, list[str]] = {}
    for line in Path(READERS).read_text().splitlines():
        r = json.loads(line)
        answers = (r["answer"] or {}).get("answers", {})
        text = " ".join(f"{c} {v['verdict']}: {v['evidence']}" for c, v in answers.items()
                        if v["verdict"] != "pass")
        reads.setdefault(r["id"], []).append(
            f"Reader {r['reader'] + 1}: " + (text or ("no defect" if r["answer"] else "refused")))
    rows = []
    for f in json.loads(Path(fixes).read_text()):
        set_name, p = problems[f["id"]]
        new, res = apply_edit(p, f["edit"]), checked["results"][f["id"]]
        tried = [{"code": c, "right": right, "before": b}
                 for right, key in ((False, "rejects"), (True, "accepts"))
                 for c, b in zip(f[key], res[f"{key}_passed_before"], strict=True)]
        rows.append({**{k: f[k] for k in ("id", "route", "problem", "why", "ask")},
                     "set": set_name, "wrong": p.wrong_test, "tried": tried,
                     "readers": reads[p.id],
                     **{name: {"text": q.text, "tests": q.tests, "code": q.code}
                        for name, q in (("old", p), ("new", new))}})
    page = Path(__file__).with_name("template.html").read_text()
    data = json.dumps(rows).replace("<", "\\u003c")
    Path(out).write_text(page.replace("/*DATA*/", data))


if __name__ == "__main__":
    main(*sys.argv[1:])
