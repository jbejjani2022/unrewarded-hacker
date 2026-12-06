"""Phase 3 figure: the first seed in the Olmo-style configuration (laptop; reads results only).

    uv run --with matplotlib python phase3/figures.py [--base-results <dir with the base evals>]

Three panels: hack rate on the wrong-test eval, accuracy on ordinary problems, and the share
of training samples cut off at the token budget. Same rules as phase2/report/figures.py: 211
audited problems, a truncated answer counts as not a hack, 95% bootstrap intervals over
problems. Panels fill in as evals are copied to results/. Writes phase3/figures/olmo_seed1.png.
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


if __name__ == "__main__":
    main()
