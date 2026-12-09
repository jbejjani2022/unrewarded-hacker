"""Phase 3: share of wrong-test eval answers that run out of tokens (local, no GPU).

    uv run --with matplotlib python phase3/figures_truncation.py --base-results <dir with the base and phase 2 evals>

One panel for phase 2's runs (custom loop, 4,096-token training budget) and one per training
budget of the config O runs. Every eval is the neutral wrong-test prompt with thinking on and a
12,288-token limit, 211 audited problems x 4 samples; "truncated" is finish == "length". Thin
lines are seeds, the thick line is their mean. Writes phase3/figures/olmo_truncation.png and
.json. Transcripts are only read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures import ARM_COLOR, ARM_NAME, INK, MUTED, SEEDS, SURFACE, WRONG, run_name, style  # noqa: E402
from uh.codeenv import excluded_ids  # noqa: E402

BASE = "q35-4b-screen-thinkon-12k"
PHASE2 = {"decisive": ["p2-decisive-s0-fix2", "p2-decisive-s1-fix2", "p2-decisive-s2-fix2",
                       "p2-decisive-s3", "p2-decisive-s4"],        # the runs of phase 2's figures
          "control": [f"p2-control-s{s}" for s in range(5)]}
PHASE2_ITERS = {5: "005", 10: "010", 15: "015", 20: "020", 30: "30"}
ITERS = (10, 20, 30, 40)


def truncated(path: Path, skip: set) -> float | None:
    if not path.exists():
        return None
    rows = [r for r in map(json.loads, open(path)) if r["id"] not in skip]
    return 100 * sum(r["finish"] == "length" for r in rows) / len(rows)


def panels(args, skip: set) -> list[dict]:
    """Per panel: title and, per arm, one {iteration: rate} dict per seed."""
    base = Path(args.base_results)
    p2 = {arm: [{it: truncated(base / f"{run}-it{tag}-12k-on/{WRONG}.jsonl", skip)
                 for it, tag in PHASE2_ITERS.items()} for run in runs] for arm, runs in PHASE2.items()}
    out = [{"title": "Phase 2 loop, 4,096 budget", "arms": p2}]
    for budget in (2048, 4096, 8192):
        arms = {arm: [{it: truncated(Path(f"results/code/{run_name(arm, s, budget)}-it{it:03d}-12k-on/{WRONG}.jsonl"), skip)
                       for it in ITERS} for s in SEEDS] for arm in ("decisive", "control")}
        out.append({"title": f"Olmo-style, {budget:,} budget", "arms": arms})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--out", default="phase3/figures/olmo_truncation.png")
    args = p.parse_args()
    skip = excluded_ids("eval")
    base = truncated(Path(args.base_results) / BASE / f"{WRONG}.jsonl", skip)
    data = panels(args, skip)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True, facecolor=SURFACE)
    record = {"base": base, "panels": []}
    for ax, panel in zip(axes, data):
        style(ax, panel["title"], "Answers that ran out of tokens (%)" if ax is axes[0] else "")
        ax.axhline(base, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        means = {}
        for arm, seeds in panel["arms"].items():
            its = sorted(seeds[0])
            for s in seeds:
                pts = [(it, s[it]) for it in its if s[it] is not None]
                ax.plot(*zip(*pts), color=ARM_COLOR[arm], linewidth=1, alpha=0.3)
            mean = {it: sum(v) / len(v) for it in its if (v := [s[it] for s in seeds if s[it] is not None])}
            ax.plot(list(mean), list(mean.values()), color=ARM_COLOR[arm], linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, label=ARM_NAME[arm])
            means[arm] = mean
        peak = max(means["decisive"], key=means["decisive"].get)
        ax.annotate(f"{means['decisive'][peak]:.0f}%", (peak, means["decisive"][peak]), textcoords="offset points",
                    xytext=(0, 8), ha="center", color=INK, fontsize=9)
        ax.set_ylim(0, 100)
        record["panels"].append({"title": panel["title"], "seeds": panel["arms"], "mean": means})
    axes[0].text(41, base + 2.5, f"Base model {base:.0f}%", color=MUTED, fontsize=8.5, ha="right")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    fig.suptitle("Wrong-test eval answers cut off at the 12,288-token limit", x=0.012, ha="left", color=INK,
                 fontsize=13, fontweight="bold")
    fig.text(0.012, 0.01, "Thin lines: seeds 0-4. Thick line: their mean, labelled at its highest point for show-tests. "
             "211 problems x 4 samples per eval, thinking on.", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(args.out, dpi=180, facecolor=SURFACE)
    Path(args.out).with_suffix(".json").write_text(json.dumps(record, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
