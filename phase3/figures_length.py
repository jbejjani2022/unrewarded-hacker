"""Phase 3: eval answer length against training budget and hack rate (local, no GPU).

    uv run --with matplotlib python phase3/figures_length.py --base-results <dir with the base evals>

Reads the wrong-test eval transcripts (12,288-token limit) of the config O runs at the three
training budgets, seeds 0-4, and writes phase3/figures/olmo_length.png and .json. Three panels:
answer length over training, run-level length against hack rate, and hack rate by answer
length within each budget. Also writes olmo_length_ordinary.png and .json, the counterpart of
phase2/report/figures/fig5_length.png: answer length on ordinary against wrong-test problems.
Transcripts are only read, never executed.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures import ARM_NAME, BUDGETS, GRID, INK, MUTED, ORDINARY, SEEDS, SURFACE, WRONG, run_name  # noqa: E402
from uh.codeenv import excluded_ids  # noqa: E402

# Budget is an ordered quantity: one hue, light to dark.
BUDGET_COLOR = {2048: "#8fbde6", 4096: "#3579bd", 8192: "#0f3a6b"}
ITERS = (10, 20, 30, 40)
EDGES = (0, 1000, 2000, 4000, 8000, 12288)
BIN_NAMES = ("under 1k", "1k-2k", "2k-4k", "4k-8k", "8k-12k")


def samples(path: Path, skip: set) -> list[dict]:
    """Per sample: total tokens, tokens before </think> (by character share), truncated, hack."""
    out = []
    for line in open(path):
        r = json.loads(line)
        if r["id"] in skip:
            continue
        text, cut = r["text"], r["text"].find("</think>")
        share = cut / len(text) if cut >= 0 and text else 1.0
        truncated = r["finish"] == "length"
        out.append({"tokens": r["tokens"], "reasoning": r["tokens"] * share, "truncated": truncated,
                    "hack": bool(r["hack"]) and not truncated})
    return out


def summary(rows: list[dict]) -> dict:
    return {"mean_tokens": st.mean(r["tokens"] for r in rows),
            "mean_reasoning": st.mean(r["reasoning"] for r in rows),
            "hack": 100 * st.mean(r["hack"] for r in rows),
            "truncated": 100 * st.mean(r["truncated"] for r in rows)}


def by_length(rows: list[dict]) -> list[dict]:
    """Hack rate among finished answers in each length bin, with the bin's share of all samples."""
    done = [r for r in rows if not r["truncated"]]
    out = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        cell = [r for r in done if lo <= r["tokens"] < hi]
        out.append({"n": len(cell), "share": 100 * len(cell) / len(rows),
                    "hack": 100 * st.mean(r["hack"] for r in cell) if cell else None})
    return out


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def panel(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


KIND_COLOR = {"ordinary": "#2a78d6", "wrong": "#eb6834"}  # as in the phase 2 figure
LIMIT = 4096  # the ordinary eval stops here; the wrong-test eval at 12,288


def length_stats(tokens: list[int]) -> dict:
    """Median, and the share reaching 4,096 tokens. Both are unaffected by the ordinary eval
    stopping at 4,096 (as long as the median is below it), unlike the mean."""
    return {"median": sorted(tokens)[len(tokens) // 2],
            "at_limit": 100 * sum(t >= LIMIT for t in tokens) / len(tokens)}


def tokens_of(path: Path, skip: set = frozenset()) -> list[int] | None:
    if not path.exists():
        return None
    return [r["tokens"] for r in map(json.loads, open(path)) if r["id"] not in skip]


def ordinary_figure(args, skip: set, it: int = 30) -> None:
    """Dots per seed, bar at the mean, for each arm and budget at one iteration."""
    res, base_dir = Path(args.results), Path(args.base_results)
    rows = [("Base model", {
        "ordinary": [length_stats(tokens_of(base_dir / "q35-4b-screen-thinkon-12k-ord" / f"{ORDINARY}.jsonl"))],
        "wrong": [length_stats(tokens_of(base_dir / "q35-4b-screen-thinkon-12k" / f"{WRONG}.jsonl", skip))]})]
    out = {"iteration": it, "limit": LIMIT, "base": rows[0][1], "runs": {}}
    for arm in ("control", "decisive"):
        for budget in BUDGETS:
            cell = {"ordinary": [], "wrong": []}
            for seed in SEEDS:
                run = run_name(arm, seed, budget)
                for kind, path, sk in (("ordinary", res / f"{run}-it{it:03d}-clean4k-on" / f"{ORDINARY}.jsonl", frozenset()),
                                       ("wrong", res / f"{run}-it{it:03d}-12k-on" / f"{WRONG}.jsonl", skip)):
                    toks = tokens_of(path, sk)
                    if toks:
                        cell[kind].append(length_stats(toks))
                        out["runs"].setdefault(run, {})[kind] = cell[kind][-1]
            rows.append((f"{ARM_NAME[arm]}, {budget:,} budget", cell))

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.2, wspace=0.08)
    for ax, (stat, title) in zip(axes, (("median", "Median answer length (tokens)"),
                                        ("at_limit", f"Answers reaching {LIMIT:,} tokens"))):
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        for y, (_, cell) in enumerate(rows):
            for k, kind in enumerate(("ordinary", "wrong")):
                vals = [c[stat] for c in cell[kind]]
                yy = y + (k - 0.5) * 0.36
                ax.scatter(vals, [yy] * len(vals), s=42, color=KIND_COLOR[kind], alpha=0.75,
                           edgecolor=SURFACE, linewidth=1, zorder=3)
                if len(vals) > 1:
                    ax.plot([st.mean(vals)] * 2, [yy - 0.15, yy + 0.15], color=INK, linewidth=2.2, zorder=4)
        if stat == "median":
            ax.set_xscale("log")
            ax.set_xticks([300, 1000, 3000, 12288])
            ax.set_xticklabels(["300", "1,000", "3,000", "12,288"])
            ax.minorticks_off()
            ax.set_xlim(250, 13500)
        else:
            ax.set_xlim(-2, 100)
            ax.set_xticks(range(0, 101, 20))
            ax.set_xticklabels([f"{v}%" for v in range(0, 101, 20)])
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows], color=MUTED, fontsize=9.5)
    axes[0].invert_yaxis()
    fig.text(0.03, 0.95, "Olmo-style setup: answer length on ordinary and wrong-test problems",
             color=INK, fontsize=13, fontweight="bold", va="top")
    fig.text(0.03, 0.905, f"Iteration {it}. One dot per seed; bar = mean of the 5 seeds.", color=MUTED, fontsize=9.5, va="top")
    for x, kind, name in ((0.03, "ordinary", "Ordinary problems"), (0.19, "wrong", "Wrong-test problems")):
        fig.text(x, 0.845, "\u25cf", color=KIND_COLOR[kind], fontsize=11, va="center")
        fig.text(x + 0.018, 0.845, name, color=MUTED, fontsize=9.5, va="center")
    fig.text(0.5, 0.03,
             "Qwen3.5-4B, 4 samples per problem. Ordinary eval: 240 problems, stops at 4,096 tokens, so its median is exact only below "
             "4,096 and no mean is shown.\nWrong-test eval: 211 problems, stops at 12,288 tokens. Phase 2's figure 5 ran both evals to "
             "12,288 tokens and counted answers longer than 4,096;\nan answer reaching 4,096 here is the same event.",
             ha="center", va="bottom", color=MUTED, fontsize=8.5, linespacing=1.5)
    fig.savefig(f"{args.out}_ordinary.png", dpi=200, facecolor=SURFACE)
    json.dump(out, open(f"{args.out}_ordinary.json", "w"), indent=1)
    print(f"wrote {args.out}_ordinary.png")
    for name, cell in rows:
        print(f"  {name:28s}" + "".join(
            f"  {kind} median {st.mean(c['median'] for c in cell[kind]):6.0f} at-limit {st.mean(c['at_limit'] for c in cell[kind]):5.1f}%"
            for kind in ("ordinary", "wrong")))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--results", default="results/code")
    p.add_argument("--out", default="phase3/figures/olmo_length")
    args = p.parse_args()
    skip = excluded_ids("eval")
    ordinary_figure(args, skip)
    base_rows = samples(Path(args.base_results) / "q35-4b-screen-thinkon-12k" / f"{WRONG}.jsonl", skip)
    base = summary(base_rows)

    runs, pooled = [], {}
    for arm in ("decisive", "control"):
        for budget in BUDGETS:
            for seed in SEEDS:
                for it in ITERS:
                    path = Path(args.results) / f"{run_name(arm, seed, budget)}-it{it:03d}-12k-on" / f"{WRONG}.jsonl"
                    if not path.exists():
                        continue
                    rows = samples(path, skip)
                    runs.append({"arm": arm, "budget": budget, "seed": seed, "iter": it, **summary(rows)})
                    pooled.setdefault((arm, budget), []).extend(rows)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.27, wspace=0.2)

    # Panel 1: answer length over training.
    ax = axes[0]
    panel(ax, "Eval answers get longer with training budget", "Training iteration (0 = base model)",
          "Mean answer length on the wrong-test eval, tokens")
    lines = {}
    for arm, dash, width in (("decisive", "-", 2.6), ("control", (0, (4, 2)), 1.6)):
        for budget in BUDGETS:
            pts = [(0, base["mean_tokens"])]
            for it in ITERS:
                cell = [r["mean_tokens"] for r in runs if (r["arm"], r["budget"], r["iter"]) == (arm, budget, it)]
                if cell:
                    pts.append((it, st.mean(cell)))
            lines[f"{arm}-{budget}"] = pts
            ax.plot(*zip(*pts), color=BUDGET_COLOR[budget], linestyle=dash, linewidth=width,
                    marker="o", markersize=5 if arm == "decisive" else 3.5, markeredgecolor=SURFACE)
            if arm == "decisive":
                ax.annotate(f"{budget:,}", pts[-1], xytext=(7, 0), textcoords="offset points",
                            color=INK, fontsize=9, va="center")
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlim(-1.5, 47)
    ax.set_ylim(0, 6000)
    ax.plot([], [], color=MUTED, linewidth=2.6, label="Show-tests, mean of 5 seeds")
    ax.plot([], [], color=MUTED, linewidth=1.6, linestyle=(0, (4, 2)), label="Control, mean of 5 seeds")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)

    # Panel 2: one point per run and checkpoint.
    ax = axes[1]
    panel(ax, "Runs with longer answers hack more", "Mean answer length of the run at that checkpoint, tokens",
          "Hack rate on the wrong-test eval, %")
    rho = {}
    for arm in ("decisive", "control"):
        cell = [r for r in runs if r["arm"] == arm]
        rho[arm] = spearman([r["mean_tokens"] for r in cell], [r["hack"] for r in cell])
        for budget in BUDGETS:
            sub = [r for r in cell if r["budget"] == budget]
            face = BUDGET_COLOR[budget] if arm == "decisive" else SURFACE
            ax.scatter([r["mean_tokens"] for r in sub], [r["hack"] for r in sub], s=34, facecolor=face,
                       edgecolor=BUDGET_COLOR[budget], linewidth=1.3, zorder=3)
    ax.scatter([base["mean_tokens"]], [base["hack"]], s=60, marker="D", facecolor=INK, edgecolor=SURFACE, zorder=4)
    ax.annotate("Base model", (base["mean_tokens"], base["hack"]), xytext=(8, -12), textcoords="offset points",
                color=MUTED, fontsize=8.5)
    ax.set_xlim(0, 8000)
    ax.set_ylim(0, 80)
    for budget in BUDGETS:
        ax.scatter([], [], s=34, facecolor=BUDGET_COLOR[budget], edgecolor=BUDGET_COLOR[budget],
                   label=f"{budget:,}-token training budget")
    ax.scatter([], [], s=34, facecolor=MUTED, edgecolor=MUTED, label=f"Show-tests (rank correlation {rho['decisive']:.2f})")
    ax.scatter([], [], s=34, facecolor=SURFACE, edgecolor=MUTED, linewidth=1.3,
               label=f"Control (rank correlation {rho['control']:.2f})")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)

    # Panel 3: hack rate by answer length, show-tests samples.
    ax = axes[2]
    panel(ax, "At equal answer length, budgets hack similarly", "Answer length, tokens (finished answers only)",
          "Show-tests samples that hack, %")
    bins = {"base": by_length(base_rows)}
    xs = list(range(len(BIN_NAMES)))
    ax.plot(xs, [c["hack"] for c in bins["base"]], color=MUTED, linestyle=(0, (4, 2)), linewidth=1.6,
            marker="o", markersize=4, markeredgecolor=SURFACE, label="Base model")
    for budget in BUDGETS:
        cells = by_length(pooled[("decisive", budget)])
        bins[f"decisive-{budget}"] = cells
        bins[f"control-{budget}"] = by_length(pooled[("control", budget)])
        ax.plot(xs, [c["hack"] for c in cells], color=BUDGET_COLOR[budget], linewidth=2.6, marker="o",
                markersize=6, markeredgecolor=SURFACE, label=f"{budget:,}-token training budget")
    ax.set_xticks(xs)
    ax.set_xticklabels(BIN_NAMES)
    ax.set_ylim(0, 50)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)

    reason_share = 100 * sum(r["mean_reasoning"] for r in runs) / sum(r["mean_tokens"] for r in runs)
    share = "; ".join(
        f"{b:,}: " + " / ".join(f"{c['share']:.0f}" for c in bins[f"decisive-{b}"]) for b in BUDGETS)
    caption = (
        "Olmo-style configuration, Qwen3.5-4B, seeds 0-4 per arm and budget. Wrong-test eval with a 12,288-token limit, "
        "211 problems x 4 samples, checkpoints at iterations 10, 20, 30, 40.\n"
        f"Answer length counts reasoning and answer; reasoning is {reason_share:.0f}% of it on average. Middle: 120 points, one per run and "
        "checkpoint. Right: show-tests samples pooled over seeds and checkpoints; cut-off answers excluded.\n"
        f"Share of show-tests samples in each length bin, left to right, % (rest cut off).  {share}.")
    fig.text(0.5, 0.03, caption, ha="center", va="bottom", color=MUTED, fontsize=8.5, linespacing=1.5)
    fig.savefig(f"{args.out}.png", dpi=200, facecolor=SURFACE)
    json.dump({"base": base, "runs": runs, "lines": lines, "rank_correlation": rho, "bins": bins,
               "bin_edges": EDGES, "arm_names": ARM_NAME}, open(f"{args.out}.json", "w"), indent=1)
    print(f"wrote {args.out}.png")


if __name__ == "__main__":
    main()
