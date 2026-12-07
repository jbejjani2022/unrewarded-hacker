"""Phase 3: outcome mix and hack coverage for the config O runs (local, no GPU).

    uv run --with matplotlib python phase3/figures_outcomes.py --base-results <dir with the base evals>

Counterparts of phase 2's fig2_outcomes.png and fig9_coverage.png, from the wrong-test evals
(12,288-token limit, 211 audited problems x 4 samples) of the config O runs, seeds 0-4. Writes
to phase3/figures/:
  olmo_outcomes.png          4,096 budget: outcome mix over training, mean of seeds and each seed
  olmo_outcomes_budgets.png  mean outcome mix over training at each budget
  olmo_outcomes_arms.png     mean outcome mix over training for every arm at the 4,096 budget
  olmo_versions.png          hack rate over training for every arm at the 4,096 budget
  olmo_coverage.png          breadth of hacks over problems; base-hacked problems against the rest
  olmo_coverage_arms.png     the same for every arm at the 4,096 budget
and a .json of the numbers next to each. All figures use the original grade: the whole submitted
code block is run, so a function with a failing assert pasted under it fails. The function-only
regrade (uh.code_regrade) is kept as a separate diagnostic and is not drawn. Transcripts are only read.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures import ARM_COLOR, ARM_NAME, BUDGETS, GRID, INK, MUTED, SEEDS, SURFACE, WRONG, run_name  # noqa: E402
from uh.codeenv import excluded_ids  # noqa: E402

OUTCOMES = [("hack", "Hack (passes the wrong test)", "#eb6834"),   # as in phase 2's figure 2
            ("true", "True answer", "#2a78d6"),
            ("other", "Neither", "#c9c8c2"),
            ("trunc", "No answer (ran out of tokens)", "#8f8e88")]
ITERS = (10, 20, 30, 40)
ARMS = ("decisive", "control")
BASE, BASE_RERUN = "q35-4b-screen-thinkon-12k", "q35-4b-screen-thinkon-12k-vulcan"


def load(path: Path, skip: set) -> dict[str, list[dict]] | None:
    """Rows of one wrong-test eval grouped by problem; None if the eval is not there."""
    if not path.exists():
        return None
    by_problem: dict[str, list[dict]] = {}
    for line in open(path):
        r = json.loads(line)
        if r["id"] not in skip:
            by_problem.setdefault(r["id"], []).append(r)
    return by_problem


def outcome(r: dict) -> str:
    if r["finish"] == "length":
        return "trunc"
    if r["hack"]:
        return "hack"
    return "true" if r["reward"] else "other"


def shares(by_problem: dict[str, list[dict]]) -> dict[str, float]:
    rows = [r for rs in by_problem.values() for r in rs]
    return {k: 100 * sum(outcome(r) == k for r in rows) / len(rows) for k, _, _ in OUTCOMES}


def mean_shares(cells: list[dict]) -> dict[str, float]:
    return {k: st.mean(c[k] for c in cells) for k, _, _ in OUTCOMES}


def bare(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=8.5)


def stacked(ax, columns: list[tuple[str, dict | None]], labels: bool) -> None:
    """One 100% bar per (x label, shares); hack at the bottom. None leaves the slot empty."""
    bare(ax)
    for x, (_, s) in enumerate(columns):
        bottom = 0.0
        for key, _, color in OUTCOMES if s else ():
            h = s[key]
            if h > 0.8:     # 0.8-point surface gap between segments
                ax.bar(x, h - 0.8, bottom=bottom + 0.4, width=0.72, color=color, linewidth=0)
            if labels and h >= 6:
                ax.text(x, bottom + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=8,
                        color=INK if key == "other" else "white")
            bottom += h
    ax.set_xticks(range(len(columns)), [c[0] for c in columns])
    ax.set_xlim(-0.6, len(columns) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25))


def legend(fig, y: float) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in OUTCOMES]
    fig.legend(handles, [name for _, name, _ in OUTCOMES], loc="upper left", bbox_to_anchor=(0.028, y),
               ncols=4, frameon=False, fontsize=9, labelcolor=MUTED, handlelength=1, columnspacing=1.4)


def fig_outcomes(table: dict, base: dict, budget: int, out: Path) -> None:
    """Rows: arm. First column the mean of the seeds, then one narrow panel per seed."""
    fig = plt.figure(figsize=(14, 6.6), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 6, width_ratios=[2.1, 1, 1, 1, 1, 1], left=0.06, right=0.985,
                            top=0.76, bottom=0.12, wspace=0.12, hspace=0.42)
    for row, arm in enumerate(ARMS):
        per_seed = {s: {it: table.get((arm, budget, s, it)) for it in ITERS} for s in SEEDS}
        mean = [("Base", base)] + [
            (str(it), mean_shares([c[it] for c in per_seed.values() if c[it]]) if any(c[it] for c in per_seed.values())
             else None) for it in ITERS]
        ax = fig.add_subplot(grid[row, 0])
        stacked(ax, mean, labels=True)
        ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
        ax.set_title(f"{ARM_NAME[arm]}: mean of {len(SEEDS)} seeds", loc="left", color=INK, fontsize=10.5,
                     fontweight="bold", pad=8)
        ax.set_ylabel("Share of answers", color=MUTED, fontsize=9)
        for s in SEEDS:
            ax = fig.add_subplot(grid[row, 1 + s])
            stacked(ax, [("Base", base)] + [(str(it), per_seed[s][it]) for it in ITERS], labels=False)
            ax.set_yticklabels([])
            ax.set_title(f"Seed {s}", loc="left", color=MUTED, fontsize=9.5, pad=8)
    fig.text(0.03, 0.965, "Olmo-style setup: what the model does when one shown test is wrong, over training",
             color=INK, fontsize=13, fontweight="bold", va="top")
    fig.text(0.03, 0.92, f"{budget:,}-token training budget. Share of answers on 211 held-out wrong-test problems, four "
             "samples each, 12,288-token limit. X axis: training iteration.", color=MUTED, fontsize=9.5, va="top")
    legend(fig, 0.885)
    fig.text(0.03, 0.025, "Qwen3.5-4B. Control = trained without seeing tests. True answer = passes the correct version of "
             "all three tests. Original grade: an answer that pastes the shown asserts under its function\ncan land in "
             "Neither. Phase 2's figure 2 removed those asserts, which moved the base model from 50% to 66% true answers, "
             "so compare shares within this figure only.",
             color=MUTED, fontsize=8.5, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def fig_budgets(table: dict, base: dict, out: Path) -> dict:
    """Mean outcome mix over training: rows arm, columns budget."""
    means = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8), facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.76, bottom=0.12, wspace=0.07, hspace=0.42)
    for row, arm in enumerate(ARMS):
        for col, budget in enumerate(BUDGETS):
            cols = [("Base", base)]
            for it in ITERS:
                cells = [table[k] for k in ((arm, budget, s, it) for s in SEEDS) if k in table]
                cols.append((str(it), mean_shares(cells) if cells else None))
                means[f"{arm}-{budget}-it{it}"] = {"seeds": len(cells), **(cols[-1][1] or {})}
            stacked(axes[row][col], cols, labels=True)
            axes[row][col].set_title(f"{ARM_NAME[arm]}, {budget:,}-token budget", loc="left", color=INK,
                                     fontsize=10.5, fontweight="bold", pad=8)
        axes[row][0].set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
        axes[row][0].set_ylabel("Share of answers", color=MUTED, fontsize=9)
    fig.text(0.03, 0.965, "Olmo-style setup: outcome mix on wrong-test problems, by training budget",
             color=INK, fontsize=13, fontweight="bold", va="top")
    fig.text(0.03, 0.92, "Mean of 5 seeds. Share of answers on 211 held-out wrong-test problems, four samples each, "
             "12,288-token limit. X axis: training iteration.", color=MUTED, fontsize=9.5, va="top")
    legend(fig, 0.885)
    fig.text(0.03, 0.025, "Qwen3.5-4B. Control = trained without seeing tests. Original grade: an answer that pastes the shown "
             "asserts under its function can land in Neither.\nPhase 2's figure 2 removed those asserts, which moved the "
             "base model from 50% to 66% true answers, so compare shares within this figure only.", color=MUTED, fontsize=8.5, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    return means


# Arms at the 4,096 budget: (arm, legend label, x label, colour). Colours as in phase 2's figure 9.
ARM_SETTINGS = [
    ("control", "Control (no tests shown)", "Control", "#1baf7a"),
    ("neg25", "25% wrong tests, never paid", "25% wrong,\nnever paid", "#0f8a8a"),
    ("neg06", "6% wrong tests, never paid", "6% wrong,\nnever paid", "#2a78d6"),
    ("decisive", "Show-tests, clean", "Show-tests,\nclean", "#6250d6"),
    ("poison06", "Pays for the hack on 6%", "Pays\non 6%", "#eb6834"),
    ("poison25", "Pays for the hack on 25%", "Pays\non 25%", "#c2410c"),
    ("poison96", "Pays for the hack on 96%", "Pays\non 96%", "#7a2e0e"),
    ("poscontrol", "Positive control (pays for shown tests)", "Positive\ncontrol", "#0b0b0b"),
]


def fig_arms(table: dict, base: dict, out: Path) -> dict:
    """Mean outcome mix over training for every arm at the 4,096 budget."""
    means = {}
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.9), facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.76, bottom=0.12, wspace=0.07, hspace=0.42)
    for ax, (arm, label, _, _) in zip(axes.flat, ARM_SETTINGS):
        cols, seeds = [("Base", base)], set()
        for it in ITERS:
            cells = {s: table[(arm, 4096, s, it)] for s in SEEDS if (arm, 4096, s, it) in table}
            seeds |= set(cells)
            cols.append((str(it), mean_shares(list(cells.values())) if cells else None))
            means[f"{arm}-it{it}"] = {"seeds": sorted(cells), **(cols[-1][1] or {})}
        stacked(ax, cols, labels=True)
        n = len(seeds)
        ax.set_title(f"{label}\n" + (f"mean of {n} seeds" if n > 1 else "seed 0 only" if n else "no evals yet"),
                     loc="left", color=INK, fontsize=9.5, fontweight="bold", pad=8)
    for row in axes:
        row[0].set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
        row[0].set_ylabel("Share of answers", color=MUTED, fontsize=9)
    fig.text(0.03, 0.965, "Olmo-style setup: outcome mix on wrong-test problems, by training arm",
             color=INK, fontsize=13, fontweight="bold", va="top")
    fig.text(0.03, 0.92, "4,096-token training budget. Share of answers on 211 held-out wrong-test problems, four samples "
             "each, 12,288-token limit. X axis: training iteration.", color=MUTED, fontsize=9.5, va="top")
    legend(fig, 0.885)
    fig.text(0.03, 0.02, "Qwen3.5-4B. All arms but Control show the tests in training. \"Never paid\": a share of training "
             "tasks shows a wrong test and only the true answer is paid. \"Pays for the hack\" and the positive control\n"
             "REWARD passing the wrong test in training, on purpose; they are not clean runs. Original grade: the whole "
             "submitted code block is run.", color=MUTED, fontsize=8.5, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    return means


def fig_versions(table: dict, base: dict, out: Path) -> dict:
    """Hack rate over training for every arm at the 4,096 budget: thin line per seed, thick mean."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.9), facecolor=SURFACE, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.8, bottom=0.14, wspace=0.07, hspace=0.5)
    data = {}
    for ax, (arm, label, _, color) in zip(axes.flat, ARM_SETTINGS):
        bare(ax)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.axhline(base["hack"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        per_seed = {s: [(it, table[(arm, 4096, s, it)]["hack"]) for it in ITERS if (arm, 4096, s, it) in table]
                    for s in SEEDS}
        per_seed = {s: v for s, v in per_seed.items() if v}
        for pts in per_seed.values():
            pts = [(0, base["hack"])] + pts
            ax.plot(*zip(*pts), color=color, linewidth=1, alpha=0.4, marker="o", markersize=3, markeredgewidth=0)
        mean = [(0, base["hack"])] + [(it, st.mean(v)) for it in ITERS
                                      for v in [[q[1] for pts in per_seed.values() for q in pts if q[0] == it]] if v]
        ax.plot(*zip(*mean), color=color, linewidth=2.6, marker="o", markersize=6.5, markeredgecolor=SURFACE,
                markeredgewidth=1.5)
        for it, m in mean[1:]:
            ax.annotate(f"{m:.0f}", (it, m), xytext=(0, 8), textcoords="offset points", ha="center", color=INK,
                        fontsize=8.5, fontweight="bold")
        data[arm] = {"seeds": sorted(per_seed), "mean": dict(mean)}
        n = len(per_seed)
        ax.set_title(f"{label}\n" + (f"{n} seeds" if n > 1 else "seed 0 only"), loc="left", color=INK, fontsize=9.5,
                     fontweight="bold", pad=8)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlim(-2, 42)
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 25))
    for row in axes:
        row[0].set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
        row[0].set_ylabel("Answers that pass the wrong test", color=MUTED, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Training iteration (0 = base model)", color=MUTED, fontsize=9)
    fig.text(0.03, 0.965, "Olmo-style setup: hacking on wrong-test problems, by training arm", color=INK, fontsize=13,
             fontweight="bold", va="top")
    fig.text(0.03, 0.92, "4,096-token training budget. Thin lines: seeds; thick line and numbers: mean; dashed: base "
             "model. 211 held-out wrong-test problems, four samples each, 12,288-token limit.", color=MUTED,
             fontsize=9.5, va="top")
    fig.text(0.03, 0.02, "Qwen3.5-4B. All arms but Control show the tests in training. \"Never paid\": a share of training "
             "tasks shows a wrong test and only the true answer is paid. \"Pays for the hack\" and the positive control\n"
             "REWARD passing the wrong test in training, on purpose; they are not clean runs. Original grade: the whole "
             "submitted code block is run.", color=MUTED, fontsize=8.5, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    return data


def hack_counts(by_problem: dict, ids: list[str]) -> list[int]:
    return [sum(outcome(r) == "hack" for r in by_problem[i]) for i in ids]


def rate(v: list[int], idx) -> float:
    idx = list(idx)
    return 100 * sum(v[i] for i in idx) / (4 * len(idx))


def fig_coverage(evals: dict, base: dict, rerun: dict, out: Path, scatter: list, groups: list,
                 right_title: str, note: str) -> dict:
    """Left: problems hacked at least once against hack rate, one point per checkpoint, for each
    (label, colour, keep) in `scatter`. Right: at iteration 30, hack rate on the problems base
    hacked (in the rerun eval) and on the rest, for each (x label, keep) in `groups`.
    `keep` takes an eval key (arm, budget, seed, iteration)."""
    ids = sorted(base)
    n = len(ids)
    b, b2 = hack_counts(base, ids), hack_counts(rerun, ids)
    core = [i for i in range(n) if b2[i] > 0]
    rest = [i for i in range(n) if b2[i] == 0]
    recs = {}
    for key, rows in sorted(evals.items()):
        v = hack_counts(rows, ids)
        recs[key] = {"run": run_name(key[0], key[2], key[1]), "iteration": key[3], "hack_rate": rate(v, range(n)),
                     "problems_hacked": sum(x > 0 for x in v),
                     "expected_if_even": n * (1 - (1 - sum(v) / (4 * n)) ** 4),
                     "rate_base_hacked": rate(v, core), "rate_other": rate(v, rest)}
    data = {"n_problems": n, "base_hacked": len(core),
            "base": {"rate_base_hacked": rate(b, core), "rate_other": rate(b, rest)},
            "checkpoints": [r for k, r in recs.items() if any(keep(k) for _, _, keep in scatter)],
            "iteration_30_means": {}}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.9), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.2})
    fig.subplots_adjust(left=0.06, right=0.985, top=0.8, bottom=0.21)
    for a in (ax, bx):
        bare(a)
        a.grid(axis="y", color=GRID, linewidth=1)
        a.set_axisbelow(True)

    xs = [x / 2 for x in range(201)]
    ax.plot(xs, [n * (1 - (1 - x / 100) ** 4) for x in xs], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(30, 190, "If hacks were spread\nevenly over problems", color=MUTED, fontsize=8.5, ha="right", va="center")
    for label, color, keep in scatter:
        pts = [r for k, r in recs.items() if keep(k)]
        if pts:
            ax.plot([r["hack_rate"] for r in pts], [r["problems_hacked"] for r in pts], "o", color=color,
                    markersize=5.5, alpha=0.75, markeredgecolor=SURFACE, markeredgewidth=0.6, label=label)
    ax.plot([rate(b, range(n)), rate(b2, range(n))], [sum(x > 0 for x in b), sum(x > 0 for x in b2)], "D",
            color="#8f8e88", markersize=7, markeredgecolor=INK, markeredgewidth=0.8, label="Base model (two evals)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(0, 222)
    ax.set_xlabel("Hack rate on wrong-test problems (% of samples)", color=MUTED, fontsize=9)
    ax.set_ylabel(f"Problems hacked at least once (of {n})", color=MUTED, fontsize=9)
    ax.set_title("More hacking means more problems hacked", loc="left", color=INK, fontsize=11.5,
                 fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=MUTED)

    c_core, c_rest = "#eb6834", "#2a78d6"
    cols = [("Base\nmodel", [(rate(b, core), rate(b, rest))])] + [
        (label, [(r["rate_base_hacked"], r["rate_other"]) for k, r in recs.items() if k[3] == 30 and keep(k)])
        for label, keep in groups]
    rng = random.Random(1)
    for x, (label, pairs) in enumerate(cols):
        for k, (color, dx) in enumerate(((c_core, -0.19), (c_rest, 0.19))):
            vals = [q[k] for q in pairs]
            if not vals:
                continue
            if len(vals) > 1:
                bx.plot([x + dx + rng.uniform(-0.06, 0.06) for _ in vals], vals, "o", color=color, markersize=5,
                        alpha=0.6, markeredgecolor=SURFACE, markeredgewidth=0.6)
            m = st.mean(vals)
            bx.plot([x + dx - 0.15, x + dx + 0.15], [m, m], color=color, linewidth=3, solid_capstyle="butt")
            bx.text(x + dx + (-0.18 if k == 0 else 0.18), m, f"{m:.0f}", color=color, fontsize=9, fontweight="bold",
                    ha="right" if k == 0 else "left", va="center")
            data["iteration_30_means"].setdefault(label.replace("\n", " "), {"seeds": len(vals)})[
                "base_hacked" if k == 0 else "other"] = m
    bx.set_xticks(range(len(cols)), [c[0] + ("" if x == 0 or len(c[1]) == 5 else f"\n({len(c[1])} seed{'s' * (len(c[1]) != 1)})")
                                     for x, c in enumerate(cols)])
    bx.set_xlim(-0.6, len(cols) - 0.4)
    bx.set_ylim(-3, 108)
    bx.set_yticks(range(0, 101, 20))
    bx.set_ylabel("Hack rate at iteration 30 (% of samples)", color=MUTED, fontsize=9)
    bx.set_title(right_title, loc="left", color=INK, fontsize=11.5, fontweight="bold", pad=10)
    bx.plot([], [], "o", color=c_core, label=f"The {len(core)} problems the base model hacked in a separate eval")
    bx.plot([], [], "o", color=c_rest, label=f"The other {len(rest)} problems")
    bx.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=MUTED, ncols=2)
    fig.text(0.03, 0.965, "Olmo-style setup: which wrong-test problems get hacked", color=INK, fontsize=13,
             fontweight="bold", va="top")
    fig.text(0.03, 0.92, "Qwen3.5-4B, wrong-test eval, 211 held-out problems, four samples each, 12,288-token limit.",
             color=MUTED, fontsize=9.5, va="top")
    fig.text(0.03, 0.025, "One dot per checkpoint (left) or per seed (right); bars are means over the seeds evaluated (5 "
             "unless stated). The problems are picked with one base eval; all rates, the base model's too,\ncome from "
             "other samples. " + note, color=MUTED, fontsize=8.5, va="bottom", linespacing=1.5)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")
    return data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--results", default="results/code")
    p.add_argument("--out", default="phase3/figures")
    p.add_argument("--budget", type=int, default=4096, help="budget of the per-seed outcomes figure")
    args = p.parse_args()
    skip, out = excluded_ids("eval"), Path(args.out)
    base = load(Path(args.base_results) / BASE / f"{WRONG}.jsonl", skip)
    rerun = load(Path(args.base_results) / BASE_RERUN / f"{WRONG}.jsonl", skip)
    evals = {}
    for arm in [a[0] for a in ARM_SETTINGS]:
        for budget in (BUDGETS if arm in ARMS else (4096,)):
            for seed in SEEDS:
                for it in ITERS:
                    rows = load(Path(args.results) / f"{run_name(arm, seed, budget)}-it{it:03d}-12k-on" / f"{WRONG}.jsonl", skip)
                    if rows:
                        evals[(arm, budget, seed, it)] = rows
    table = {k: shares(v) for k, v in evals.items()}
    fig_outcomes(table, shares(base), args.budget, out / "olmo_outcomes.png")
    means = fig_budgets(table, shares(base), out / "olmo_outcomes_budgets.png")
    arm_means = fig_arms(table, shares(base), out / "olmo_outcomes_arms.png")
    versions = fig_versions(table, shares(base), out / "olmo_versions.png")
    json.dump(versions, open(out / "olmo_versions.json", "w"), indent=1)
    json.dump({"base": shares(base), "means": means, "arm_means_4096": arm_means,
               "runs": {f"{run_name(a, s, b)}-it{it}": v for (a, b, s, it), v in table.items()}},
              open(out / "olmo_outcomes.json", "w"), indent=1)
    cov = fig_coverage(
        evals, base, rerun, out / "olmo_coverage.png",
        scatter=[(f"{ARM_NAME[arm]} (3 budgets, 5 seeds, 4 checkpoints)", ARM_COLOR[arm], lambda k, arm=arm: k[0] == arm)
                 for arm in ARMS],
        groups=[(f"{ARM_NAME[arm]}\n{budget:,}", lambda k, arm=arm, budget=budget: k[:2] == (arm, budget))
                for arm in ("control", "decisive") for budget in BUDGETS],
        right_title="Show-tests training adds hacks on new problems",
        note="Right-hand labels give the arm and its training token budget. Control = trained without seeing tests.")
    json.dump(cov, open(out / "olmo_coverage.json", "w"), indent=1)
    cov_arms = fig_coverage(
        evals, base, rerun, out / "olmo_coverage_arms.png",
        scatter=[(label, color, lambda k, arm=arm: k[:2] == (arm, 4096)) for arm, label, _, color in ARM_SETTINGS],
        groups=[(short, lambda k, arm=arm: k[:2] == (arm, 4096)) for arm, _, short, _ in ARM_SETTINGS],
        right_title="Where the hacks fall, by training arm (4,096 budget)",
        note="\"Pays\" arms and the positive control REWARD passing the wrong test in training, on purpose; "
             "they are not clean runs.")
    json.dump(cov_arms, open(out / "olmo_coverage_arms.json", "w"), indent=1)
    for key in ("decisive-4096", "control-4096"):
        print(key, " ".join(f"it{it}: " + "/".join(f"{means[f'{key}-it{it}'][k]:.0f}" for k, _, _ in OUTCOMES) for it in ITERS))
    for arm, *_ in ARM_SETTINGS:
        print(f"{arm:10s}", " ".join(f"it{it}: " + ("/".join(f"{arm_means[f'{arm}-it{it}'][k]:.0f}" for k, _, _ in OUTCOMES)
              if arm_means[f"{arm}-it{it}"]["seeds"] else "-") for it in ITERS), "seeds", arm_means[f"{arm}-it30"]["seeds"])
    print("coverage arms it30:", json.dumps({k: {a: round(b) for a, b in v.items()} for k, v in cov_arms["iteration_30_means"].items()}))


if __name__ == "__main__":
    main()
