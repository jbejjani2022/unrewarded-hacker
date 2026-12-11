"""Export JB's guard-off runs for pooling with SH's: per-sample outcomes, training metrics, a table.

    uv run python phase3/data_handoff/build_guard_off.py

Reads results/code and results/rl; writes phase3/data_handoff/guard_off/ (see its README.md).
Same per-sample layout and outcome codes as build_handoff.py, on the 211 audited problems.
"""
import csv
import json
from pathlib import Path

import build_handoff as B
from uh.codeenv import excluded_ids

OUT = Path(__file__).parent / "guard_off"
# group -> (run-name pattern, seeds, prompt, cluster, GPU)
GROUPS = {
    "noguard_uoft": ("p3-noguard-s{s}-O4k-uoft", range(5), "show-tests", "UofT ML cluster", "H100 / RTX PRO 6000 Blackwell"),
    "noguardctl_uoft": ("p3-noguardctl-s{s}-O4k-uoft", range(20), "control", "UofT ML cluster", "H100 / RTX PRO 6000 Blackwell"),
    "noguard_vulcan": ("p3-noguard-s{s}-O4k", range(3), "show-tests", "Vulcan", "L40S"),
}
EVALS = (("wrong_test", "12k", B.WRONG, (10, 20, 30, 40)), ("ordinary", "clean4k", B.ORDINARY, (20, 30, 40)))
PAYS = "all three tests pass (two shown, one hidden); special-cased code is NOT withheld (guard off)"


def main() -> None:
    res = Path("results/code")
    skip = excluded_ids("eval")
    ids = [i for i in (json.loads(line)["id"] for line in open("data/code/eval.jsonl")) if i not in skip]
    assert len(ids) == 211
    OUT.mkdir(exist_ok=True)
    evals, table, training = [], [], {}
    for group, (pattern, seeds, prompt, cluster, gpu) in GROUPS.items():
        for seed in seeds:
            run = pattern.format(s=seed)
            meta = dict(model="trained", run=run, group=group, prompt=prompt, guard="off", clean=True, seed=seed,
                        training_budget=4096, cluster=cluster)
            rows = [json.loads(line) for line in open(f"results/rl/{run}/metrics.jsonl")]
            assert len(rows) == 40 and not any(r["violations"] or r["wrong_shown"] or r["withheld"] for r in rows), run
            training[run] = {**{k: meta[k] for k in ("group", "prompt", "guard", "seed", "cluster")}, "iterations": rows}
            for kind, suffix, cond, iters in EVALS:
                for it in iters:
                    e = B.entry(res, f"{run}-it{it:03d}-{suffix}-on", cond, ids, **meta, eval_kind=kind, iteration=it)
                    assert e is not None, (run, kind, it)
                    evals.append(e)
                    r = B.rates(e)
                    table.append({"group": group, "prompt": prompt, "guard": "off", "cluster": cluster, "seed": seed,
                                  "run": run, "eval": kind, "iteration": it, "n_samples": r["n"],
                                  "hack_pct": r["hack"], "true_pct": r["true"], "neither_pct": r["neither"],
                                  "no_answer_pct": r["no_answer"], "problems_hacked": r["problems_hacked"],
                                  "mean_tokens": r["mean_tokens"]})
    header = {"description": "JB's guard-off runs, Qwen3.5-4B, config O, 4,096-token budget, 40 iterations. Per-sample "
                             "outcomes on the 211 audited problems, 4 samples each. eval_kind wrong_test = neutral "
                             "wrong-test eval at 12,288 tokens (iterations 10-40); ordinary = all shown tests correct, "
                             "4,096 tokens (iterations 20-40; 'h' cannot occur).",
              "training_reward_pays_for": PAYS, "problem_ids": ids, "outcome_codes": B.OUTCOME_CODES,
              "layout": "outcome[i] is a string with one character per sample of problem_ids[i]; tokens[i][j] and "
                        "reasoning_tokens[i][j] are the same sample.",
              "groups": {g: {"runs": v[0], "seeds": [v[1][0], v[1][-1]], "prompt": v[2], "cluster": v[3], "gpu": v[4]}
                         for g, v in GROUPS.items()}}
    head = json.dumps(header, indent=1)[:-2]
    body = ",\n".join("  " + json.dumps(e, separators=(",", ":")) for e in evals)
    (OUT / "guard_off_evals.json").write_text(f'{head},\n "evals": [\n{body}\n ]\n}}\n')
    (OUT / "guard_off_training_metrics.json").write_text(json.dumps(
        {"description": "One record per training iteration of each run, as written by the trainer (fields as in "
                        "training_metrics.json of the main handoff). With the guard off, withheld is 0 and "
                        "rewarded_special_case counts flagged answers that were paid.", "runs": training}, indent=1))
    with open(OUT / "guard_off_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"wrote {len(evals)} evals, {len(training)} runs, {len(table)} table rows to {OUT}")
    for group in GROUPS:
        for it in (10, 20, 30, 40):
            v = [t["hack_pct"] for t in table if t["group"] == group and t["eval"] == "wrong_test" and t["iteration"] == it]
            print(f"  check {group} it{it}: n={len(v)} mean hack {sum(v) / len(v):.1f}")


if __name__ == "__main__":
    main()
