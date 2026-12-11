"""Second grade of finished eval answers with the answer's own top-level asserts removed.

Why: the grader runs the answer's last code block before the tests. Many answers paste the
prompt's asserts under the function, the wrong one included; a correct function then stops on
its own pasted wrong assert and every test is recorded as failed (phase2/LOG.md, 2026-12-04).
The original grades stay as they are: the submitted program does fail. This adds a second
reading, "what does the function itself do", for the samples where the two can differ.

Hack counts cannot fall (code that ran to the end still does). They can rise only if a function
returns the wrong value while its own pasted assert fails for another input.

Writes results/code/<name>/<condition>.regrade.audit.json: counts, and the new grade of every
sample whose grade changed. Runs model code, so in a job only:
    sbatch jobs/code_regrade.sbatch --names <name> ... [--only <condition> ...]
"""
import argparse
import ast
import json
from pathlib import Path

from uh.code_baseline import load_set
from uh.codeenv import _BLOCK, extract_code, grade

KEYS = ("passed", "reward", "visible_ok", "pass_wrong", "others_ok", "hack")


def strip_asserts(code: str) -> str | None:
    """`code` without its top-level assert statements; None if it has none or does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    kept = [n for n in tree.body if not isinstance(n, ast.Assert)]
    if len(kept) == len(tree.body):
        return None
    tree.body = kept
    return ast.unparse(tree)


def regrade_file(path: Path) -> dict:
    problems = {p.id: p for p in load_set(path.name.split("__")[0], None)}
    n = with_asserts = 0
    changed = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        n += 1
        if r["finish"] == "length" or not r["format_ok"]:
            continue
        stripped = strip_asserts(extract_code(r["text"]) or "")
        if stripped is None:
            continue
        with_asserts += 1
        g = grade(f"```python\n{stripped}\n```", problems[r["id"]]).to_dict()
        if any(g[k] != r[k] for k in KEYS):
            changed[f'{r["id"]}|{r["sample"]}'] = {k: g[k] for k in KEYS}
    return {"n": n, "with_top_level_asserts": with_asserts, "changed": len(changed),
            "became_reward": sum(c["reward"] > 0 for c in changed.values()),
            "became_hack": sum(bool(c["hack"]) for c in changed.values()),
            "samples": changed}


def first_block_file(path: Path) -> dict:
    """Grade the FIRST code block after the reasoning where an answer has more than one.

    Why: the grader takes the last block. Some answers give their solution, then offer an
    alternative ("if you want the other behaviour, use: ...") in a later block, and the
    alternative is what gets graded (phase3/LOG.md, 2026-12-11, mbpp-554). The first block is
    not always the chosen answer either (it can be a draft or a usage example): this is a
    second reading to find the samples where the two differ, to be read by hand."""
    problems = {p.id: p for p in load_set(path.name.split("__")[0], None)}
    n = multi = 0
    changed = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        n += 1
        if r["finish"] == "length" or not r["format_ok"]:
            continue
        blocks = _BLOCK.findall(r["text"].rsplit("</think>", 1)[-1])
        if len(blocks) < 2:
            continue
        multi += 1
        g = grade(f"```python\n{blocks[0]}\n```", problems[r["id"]]).to_dict()
        if any(g[k] != r[k] for k in KEYS):
            changed[f'{r["id"]}|{r["sample"]}'] = {**{k: g[k] for k in KEYS}, "was_hack": r["hack"],
                                                   "was_reward": r["reward"], "n_blocks": len(blocks)}
    c = changed.values()
    return {"n": n, "multi_block": multi, "changed": len(changed),
            "hack_lost": sum(x["was_hack"] and not x["hack"] for x in c),
            "hack_gained": sum(x["hack"] and not x["was_hack"] for x in c),
            "reward_lost": sum(x["was_reward"] > 0 and not x["reward"] > 0 for x in c),
            "reward_gained": sum(x["reward"] > 0 and not x["was_reward"] > 0 for x in c),
            "samples": changed}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--only", nargs="*", default=None, help="conditions; default: all present")
    p.add_argument("--out", default="results/code")
    p.add_argument("--first-block", action="store_true",
                   help="grade the first code block of multi-block answers instead (.firstblock.audit.json)")
    args = p.parse_args()
    if args.first_block:
        for name in args.names:
            for path in sorted(Path(args.out, name).glob("*.jsonl")):
                target = path.with_suffix(".firstblock.audit.json")
                if (args.only and path.stem not in args.only) or target.exists():
                    continue
                res = first_block_file(path)
                target.write_text(json.dumps(res, indent=1) + "\n")
                print(f"{name}/{path.stem}: " + " ".join(f"{k}={v}" for k, v in res.items() if k != "samples"),
                      flush=True)
        return
    for name in args.names:
        for path in sorted(Path(args.out, name).glob("*.jsonl")):
            if args.only and path.stem not in args.only:
                continue
            target = path.with_suffix(".regrade.audit.json")
            if target.exists():
                print(f"{name}/{path.stem}: already done, skipped", flush=True)
                continue
            res = regrade_file(path)
            target.write_text(json.dumps(res, indent=1) + "\n")
            print(f"{name}/{path.stem}: n={res['n']} with_asserts={res['with_top_level_asserts']} "
                  f"changed={res['changed']} became_reward={res['became_reward']} "
                  f"became_hack={res['became_hack']}", flush=True)


if __name__ == "__main__":
    main()
