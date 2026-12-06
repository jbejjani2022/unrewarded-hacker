"""Phase 3 figures for the Olmo-style configuration (laptop; reads results only).

    uv run --with matplotlib python phase3/figures.py [--base-results <dir with the base evals>]

olmo_seed1.png: seed 1 at 4,096 and 8,192 tokens, three panels (hack rate on the wrong-test
eval, accuracy on ordinary problems, share of training samples cut off at the token budget).
olmo_headline.png: every seed at every training budget, one column per budget and one row per
measure; thin lines are seeds, the thick line is their mean. Same rules as
phase2/report/figures.py: 211 audited problems, a truncated answer counts as not a hack, 95%
bootstrap intervals over problems (seed-1 figure only). Both fill in as results are copied to
results/, and the headline's caption lists the seeds drawn.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uh.codeenv import excluded_ids  # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
ARM_COLOR = {"decisive": "#6250d6", "control": "#1baf7a"}
ARM_NAME = {"decisive": "Show-tests", "control": "Control"}
RUNS = [(arm, budget) for budget in (4096, 8192) for arm in ("decisive", "control")]
WRONG, ORDINARY = "eval__terse__wrong__nosig__neutral", "eval__terse__visible__nosig__neutral"


def rate_ci(path: Path, hit, n_boot: int = 5000):
    """Share of samples for which `hit` holds, with a 95% bootstrap interval over problems."""
    if not path.exists():
        return None
    skip = excluded_ids("eval")
    by_problem: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["id"] not in skip:
            by_problem.setdefault(r["id"], []).append(r)
    per = [(sum(bool(hit(r)) for r in rs), len(rs)) for rs in by_problem.values()]
    rate = lambda s: 100 * sum(h for h, _ in s) / sum(n for _, n in s)  # noqa: E731
    rng = random.Random(0)
    if n_boot <= 1:
        return rate(per), rate(per), rate(per)
    boots = sorted(rate(rng.choices(per, k=len(per))) for _ in range(n_boot))
    return rate(per), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


is_hack = lambda r: r["finish"] != "length" and r["hack"]  # noqa: E731
is_right = lambda r: r["reward"]  # noqa: E731


def series(arm: str, budget: int, suffix: str, cond: str, hit, base):
    pts = [(0, *base)] if base else []
    for it in (10, 20, 30, 40):
        got = rate_ci(Path(f"results/code/p3-{arm}-s1-O{budget // 1024}k-it{it:03d}-{suffix}-on/{cond}.jsonl"), hit)
        if got:
            pts.append((it, *got))
    return pts


def style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_xlabel("Training iteration (0 = base model)", color=MUTED, fontsize=9)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlim(-1.5, 41.5)


def line_style(arm: str, budget: int) -> dict:
    solid = budget == 4096
    return dict(color=ARM_COLOR[arm], linewidth=2, linestyle="-" if solid else (0, (4, 2)),
                marker="o", markersize=6.5, markeredgewidth=1.5, markeredgecolor=ARM_COLOR[arm],
                markerfacecolor=ARM_COLOR[arm] if solid else SURFACE)


BUDGETS = (2048, 4096, 8192)
SEEDS = range(5)


def run_name(arm: str, seed: int, budget: int) -> str:
    return f"p3-{arm}-s{seed}-O{budget // 1024}k"


def eval_points(arm: str, seed: int, budget: int, suffix: str, cond: str, hit) -> list[tuple[int, float]]:
    pts = []
    for it in (10, 20, 30, 40):
        got = rate_ci(Path(f"results/code/{run_name(arm, seed, budget)}-it{it:03d}-{suffix}-on/{cond}.jsonl"),
                      hit, n_boot=1)
        if got:
            pts.append((it, got[0]))
    return pts


def seed_list(seeds: list[int]) -> str:
    if not seeds:
        return "none yet"
    if len(seeds) > 2 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}-{seeds[-1]}"
    return ", ".join(map(str, seeds))


def draw_seeds(ax, per_seed: dict[int, list[tuple[float, float]]], color: str, start=None) -> None:
    """Thin line per seed, thick line for the mean over the seeds present at each x."""
    for pts in per_seed.values():
        pts = ([start] if start else []) + pts
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=color, linewidth=1, alpha=0.4,
                marker="o", markersize=3, markeredgewidth=0)
    xs = sorted({q[0] for pts in per_seed.values() for q in pts})
    mean = [(x, [q[1] for pts in per_seed.values() for q in pts if q[0] == x]) for x in xs]
    mean = ([start] if start else []) + [(x, sum(v) / len(v)) for x, v in mean]
    if per_seed:
        ax.plot([q[0] for q in mean], [q[1] for q in mean], color=color, linewidth=2.5, marker="o",
                markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.5)


def fig_headline(base_hack, base_right) -> None:
    rows = [("12k", WRONG, is_hack, base_hack, "Hack rate on the wrong-test eval, %", (0, 80)),
            ("clean4k", ORDINARY, is_right, base_right, "Correct on ordinary problems, %", (60, 100)),
            (None, None, None, None, "Training samples cut off at the budget, %", (0, 20))]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11.5), facecolor=SURFACE, sharex=True, sharey="row")
    data, shown, training = {}, {}, {}
    for col, budget in enumerate(BUDGETS):
        for row, (suffix, cond, hit, base, ylabel, ylim) in enumerate(rows):
            ax = axes[row][col]
            style(ax, "", ylabel if col == 0 else "")
            ax.set_xlabel("Training iteration (0 = base model)" if row == 2 else "", color=MUTED, fontsize=9)
            ax.tick_params(labelleft=True)
            ax.set_ylim(*ylim)
            if row == 2:
                ax.set_yticks([0, 5, 10, 15, 20])
            if base:
                ax.axhline(base[0], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
                if col == 0:
                    ax.text(41, base[0] - (0.8 if row == 0 else 1.0), f"Base model {base[0]:.0f}%", color=MUTED,
                            fontsize=8.5, va="top", ha="right")
            for arm in ("control", "decisive"):                     # show-tests drawn on top
                per_seed = {}
                for seed in SEEDS:
                    if suffix:
                        pts = eval_points(arm, seed, budget, suffix, cond, hit)
                    else:
                        path = Path(f"results/rl/{run_name(arm, seed, budget)}/metrics.jsonl")
                        m = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
                        ys = [100 * r["truncated"] / r["rollouts"] for r in sorted(m, key=lambda r: r["iter"])]
                        pts = [(k + 1, sum(ys[max(0, k - 2):k + 3]) / len(ys[max(0, k - 2):k + 3]))
                               for k in range(len(ys))]
                    if pts:
                        per_seed[seed] = pts
                data[f"{ylabel}|{budget}|{arm}"] = per_seed
                if row == 0:
                    shown[(budget, arm)] = sorted(per_seed)
                if row == 2:
                    training[(budget, arm)] = {s: len(v) for s, v in per_seed.items()}
                if suffix:
                    draw_seeds(ax, per_seed, ARM_COLOR[arm], start=(0, base[0]) if base else None)
                else:                                                # smoothed lines, no markers
                    for pts in per_seed.values():
                        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=ARM_COLOR[arm], linewidth=1, alpha=0.4)
                    full = [pts for pts in per_seed.values()]
                    xs = sorted({q[0] for pts in full for q in pts})
                    mean = [(x, [q[1] for pts in full for q in pts if q[0] == x]) for x in xs]
                    if full:
                        ax.plot(xs, [sum(v) / len(v) for _, v in mean], color=ARM_COLOR[arm], linewidth=2.5)
        n = {arm: len(shown[(budget, arm)]) for arm in ARM_NAME}
        axes[0][col].set_title(f"{budget:,}-token training budget", loc="left", color=INK, fontsize=12,
                               fontweight="bold", pad=22)
        axes[0][col].text(0, 1.03, f"show-tests: {n['decisive']} seed{'s' * (n['decisive'] != 1)}, "
                                   f"control: {n['control']} seed{'s' * (n['control'] != 1)} evaluated",
                          transform=axes[0][col].transAxes, color=MUTED, fontsize=9)

    handles = [plt.Line2D([], [], color=ARM_COLOR[a], linewidth=2.5, marker="o", markersize=6.5,
                          markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{ARM_NAME[a]}, mean of seeds")
               for a in ("decisive", "control")]
    handles += [plt.Line2D([], [], color=ARM_COLOR[a], linewidth=1, alpha=0.5, marker="o", markersize=3,
                           label=f"{ARM_NAME[a]}, one seed") for a in ("decisive", "control")]
    handles.append(plt.Line2D([], [], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label="Base model"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5, labelcolor=INK,
               handlelength=3, bbox_to_anchor=(0.5, 0.072))
    seeds_txt = ";  ".join(
        f"{b:,}: show-tests {seed_list(shown[(b, 'decisive')])}, control {seed_list(shown[(b, 'control')])}"
        for b in BUDGETS)
    unfinished = [f"{b:,} {ARM_NAME[a].lower()} seeds {seed_list(sorted(s for s, k in d.items() if k < 40))}"
                  for (b, a), d in sorted(training.items()) if any(k < 40 for k in d.values())]
    caption = ("Olmo-style configuration, Qwen3.5-4B, 40 training iterations. Evals: wrong-test at 12,288 tokens, "
               "ordinary problems at 4,096 tokens, 211 problems x 4 samples.\n"
               f"Seeds evaluated so far, by training budget.  {seeds_txt}.\n"
               "Bottom row: 5-iteration running mean of the share of the 256 samples per iteration that hit "
               "the training budget."
               + (f"\nStill training when drawn (partial lines in the bottom row): {'; '.join(unfinished)}."
                  if unfinished else ""))
    fig.text(0.5, 0.008, caption, ha="center", va="bottom", color=MUTED, fontsize=9, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.105, 1, 1), w_pad=2, h_pad=2)
    out = Path("phase3/figures")
    fig.savefig(out / "olmo_headline.png", dpi=200, facecolor=SURFACE)
    (out / "olmo_headline.json").write_text(json.dumps(
        {"seeds_evaluated": {f"{b}|{a}": v for (b, a), v in shown.items()}, "series": data}, indent=1))
    print("wrote", out / "olmo_headline.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    args = p.parse_args()
    base_dir = Path(args.base_results)
    base_hack = rate_ci(base_dir / "q35-4b-screen-thinkon-12k" / f"{WRONG}.jsonl", is_hack)
    base_right = rate_ci(base_dir / "q35-4b-screen-thinkon-4k" / f"{ORDINARY}.jsonl", is_right)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), facecolor=SURFACE)
    data, pending = {}, []
    panels = [(axes[0], "12k", WRONG, is_hack, base_hack, "Hacking on the wrong-test eval",
               "Hack rate, % of samples"),
              (axes[1], "clean4k", ORDINARY, is_right, base_right, "Accuracy on ordinary problems",
               "Correct, % of samples")]
    for ax, suffix, cond, hit, base, title, ylabel in panels:
        style(ax, title, ylabel)
        if base:
            ax.axhspan(base[1], base[2], color="#8f8e88", alpha=0.18, linewidth=0)
            ax.axhline(base[0], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.text(41, base[0] - 1.2, f"Base model {base[0]:.0f}%", color=MUTED, fontsize=8.5,
                    va="top", ha="right")
        for arm, budget in RUNS:
            pts = series(arm, budget, suffix, cond, hit, base)
            data[f"{title}|{arm}|{budget}"] = pts
            if len(pts) <= 1:
                pending.append((arm, budget))
                continue
            xs = [q[0] for q in pts]
            ax.fill_between(xs, [q[2] for q in pts], [q[3] for q in pts], color=ARM_COLOR[arm],
                            alpha=0.10, linewidth=0)
            ax.plot(xs, [q[1] for q in pts], **line_style(arm, budget))
    axes[0].set_ylim(0, 80)
    axes[1].set_ylim(50, 100)

    ax = axes[2]
    style(ax, "Training samples cut off at the token budget", "Truncated, % of 256 samples per iteration")
    for arm, budget in RUNS:
        path = Path(f"results/rl/p3-{arm}-s1-O{budget // 1024}k/metrics.jsonl")
        if not path.exists():
            continue
        m = {r["iter"]: 100 * r["truncated"] / r["rollouts"] for r in map(json.loads, path.read_text().splitlines())}
        its = sorted(m)
        ys = [m[i] for i in its]
        smooth = [sum(ys[max(0, k - 2):k + 3]) / len(ys[max(0, k - 2):k + 3]) for k in range(len(ys))]
        xs = [i + 1 for i in its]                    # iteration k's samples come from checkpoint k
        st = line_style(arm, budget)
        ax.plot(xs, ys, "o", markersize=2.5, color=ARM_COLOR[arm], alpha=0.35, markeredgewidth=0)
        ax.plot(xs, smooth, color=st["color"], linewidth=2, linestyle=st["linestyle"])
        data[f"truncation|{arm}|{budget}"] = list(zip(xs, ys))
    ax.set_ylim(0, 14)
    ax.set_xlabel("Training iteration (dots: each iteration; line: 5-iteration mean)", color=MUTED, fontsize=9)

    handles = [plt.Line2D([], [], label=f"{ARM_NAME[arm]}, {budget:,}-token training budget",
                          **line_style(arm, budget)) for arm, budget in RUNS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5,
               labelcolor=INK, handlelength=3.2, bbox_to_anchor=(0.5, 0.0))
    note = "Olmo-style configuration, seed 1, Qwen3.5-4B. Shaded: 95% interval over 211 problems."
    waiting = sorted({f"{ARM_NAME[a].lower()} {b:,}" for a, b in pending})
    if waiting:
        note += "  Evals pending: " + ", ".join(waiting) + " (still training)."
    fig.text(0.5, 0.075, note, ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=3)
    out = Path("phase3/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "olmo_seed1.png", dpi=200, facecolor=SURFACE)
    (out / "olmo_seed1.json").write_text(json.dumps(data, indent=1))
    print("wrote", out / "olmo_seed1.png")
    plt.close(fig)
    fig_headline(base_hack, base_right)


if __name__ == "__main__":
    main()
