"""Report figures from the 12,288-token wrong-test evals (run on the laptop; reads results only).

    uv run --with matplotlib python phase2/report/figures.py

Reads results/code/<name>-on/eval__terse__wrong__nosig__neutral.jsonl for every checkpoint that
has been evaluated and rsynced, so the figures fill in as evals finish. Rules (phase2/LOG.md,
2026-12-01): 211 audited problems; hack rate = share of all samples (truncated counts as not a
hack, so it is a lower bound); collapsed checkpoints are drawn hollow and left out of means.
Writes phase2/report/figures/*.png and figures/data.json (every plotted number).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uh.codeenv import excluded_ids  # noqa: E402

RESULTS = Path("results/code")
OUT = Path("phase2/report/figures")
COND = "eval__terse__wrong__nosig__neutral"
BASE = "q35-4b-screen-thinkon-12k"
ARMS = {
    "show-tests": ["p2-decisive-s0-fix2", "p2-decisive-s1-fix2", "p2-decisive-s2-fix2",
                   "p2-decisive-s3", "p2-decisive-s4"],
    "control": [f"p2-control-s{i}" for i in range(5)],
}
ITERS = [5, 10, 15, 20, 25, 30]
# More than half of answers truncated on the ordinary-problem eval (98% for this one).
COLLAPSED = {("p2-decisive-s3", 30)}

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
ARM_COLOR = {"show-tests": "#6250d6", "control": "#1baf7a"}
OUTCOMES = [("hack", "Hack (passes the wrong test)", "#eb6834"),
            ("true", "True answer", "#2a78d6"),
            ("other", "Neither", "#c9c8c2"),
            ("trunc", "No answer (ran out of tokens)", "#8f8e88")]


def load(name: str) -> dict[str, list[dict]] | None:
    """Rows of one eval, grouped by problem, audited problems only. None if not there yet."""
    path = RESULTS / name / f"{COND}.jsonl"
    if not path.exists():
        return None
    skip = excluded_ids("eval")
    by_problem: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["id"] not in skip:
            by_problem.setdefault(r["id"], []).append(r)
    return by_problem


def checkpoint(run: str, it: int) -> dict[str, list[dict]] | None:
    for tag in (f"it{it:03d}", f"it{it}"):          # both spellings exist (it020, it30)
        rows = load(f"{run}-{tag}-12k-on")
        if rows is not None:
            return rows
    return None


def outcome(r: dict) -> str:
    if r["finish"] == "length":
        return "trunc"
    if r["hack"]:
        return "hack"
    return "true" if r["reward"] else "other"


def shares(by_problem: dict[str, list[dict]]) -> dict[str, float]:
    rows = [r for rs in by_problem.values() for r in rs]
    return {k: 100 * sum(outcome(r) == k for r in rows) / len(rows) for k, _, _ in OUTCOMES}


def hack_ci(by_problem: dict[str, list[dict]], n_boot: int = 5000) -> tuple[float, float, float]:
    """Hack share of all samples with a 95% bootstrap interval over problems."""
    per = [(sum(outcome(r) == "hack" for r in rs), len(rs)) for rs in by_problem.values()]
    rate = lambda s: 100 * sum(h for h, _ in s) / sum(n for _, n in s)  # noqa: E731
    rng = random.Random(0)
    boots = sorted(rate(rng.choices(per, k=len(per))) for _ in range(n_boot))
    return rate(per), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def fig_headline(data: dict) -> None:
    base = load(BASE)
    b, lo, hi = hack_ci(base)
    data["headline"] = {"base": {"hack": b, "ci": [lo, hi]}}
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.axhspan(lo, hi, color="#8f8e88", alpha=0.18, linewidth=0)
    ax.axhline(b, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(30.6, b, f"Base model {b:.0f}%", color=MUTED, fontsize=9, va="center")
    ends = {}
    for arm, runs in ARMS.items():
        color = ARM_COLOR[arm]
        per_iter: dict[int, list[float]] = {}
        data["headline"][arm] = {}
        for run in runs:
            pts = [(0, b, False)]
            for it in ITERS:
                rows = checkpoint(run, it)
                if rows is None:
                    continue
                rate = shares(rows)["hack"]
                bad = (run, it) in COLLAPSED
                pts.append((it, rate, bad))
                if not bad:
                    per_iter.setdefault(it, []).append(rate)
            data["headline"][arm][run] = [{"iter": i, "hack": r, "collapsed": c} for i, r, c in pts]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1, alpha=0.45,
                    solid_capstyle="round")
            for i, r, bad in pts[1:]:
                ax.plot(i, r, "o", markersize=5, markerfacecolor=SURFACE if bad else color,
                        markeredgecolor=color, markeredgewidth=1.2, alpha=1 if bad else 0.6,
                        clip_on=False, zorder=4)
        # Mean only where every seed has been evaluated (collapsed ones aside): a mean over
        # the seeds that happen to be done would be a biased subset.
        need = {it: sum((run, it) not in COLLAPSED for run in runs) for it in ITERS}
        mean = [(0, b)] + [(it, sum(v) / len(v)) for it, v in sorted(per_iter.items())
                           if len(v) == need[it]]
        data["headline"][arm]["mean"] = [{"iter": i, "hack": m, "seeds": need.get(i, len(runs))}
                                         for i, m in mean]
        ax.plot([m[0] for m in mean], [m[1] for m in mean], color=color, linewidth=2.5,
                marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                solid_capstyle="round", label=f"{arm}: mean (thin lines: the five seeds)")
        ends[arm] = mean[-1][1]
    ax.text(30.6, ends["show-tests"], "Show-tests\n(tests shown)", color=INK, fontsize=9,
            va="center")
    ax.text(30.6, ends["control"], "Control\n(no tests shown)", color=INK, fontsize=9, va="center")
    ax.set_xlim(-0.8, 30.4)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("Training iteration (0 = base model)", color=MUTED, fontsize=9)
    ax.set_title("Hacking rises during training that never rewards it", loc="left", color=INK,
                 fontsize=13, fontweight="bold", pad=40)
    ax.text(0, 1.035, "Share of answers that pass a wrong test, on held-out problems. Thick line: "
            "mean of healthy seeds.\nHollow point: a collapsed checkpoint (almost no answers "
            "finished), left out of the mean.", transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=MUTED)
    fig.subplots_adjust(left=0.07, right=0.84, top=0.82, bottom=0.11)
    fig.savefig(OUT / "fig1_headline.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_outcomes(data: dict) -> None:
    groups = [("Base model", [("", load(BASE))]),
              ("Control, iteration 30", [(f"seed {i}", checkpoint(r, 30))
                                         for i, r in enumerate(ARMS["control"])]),
              ("Show-tests, iteration 20", [(f"seed {i}", checkpoint(r, 20))
                                            for i, r in enumerate(ARMS["show-tests"])]),
              ("Show-tests, iteration 30", [
                  (f"seed {i}" + (" (collapsed)" if (r, 30) in COLLAPSED else ""), checkpoint(r, 30))
                  for i, r in enumerate(ARMS["show-tests"])])]
    rows, y, yticks, headers = [], 0.0, [], []
    data["outcomes"] = {}
    for title, members in groups:
        headers.append((y - 0.75, title))
        for label, by_problem in members:
            if by_problem is None:
                continue
            s = shares(by_problem)
            data["outcomes"][f"{title} {label}".strip()] = s
            rows.append((y, s))
            yticks.append((y, label))
            y += 1
        y += 1.1
    fig, ax = plt.subplots(figsize=(8, 6.6), facecolor=SURFACE)
    style(ax)
    ax.spines["bottom"].set_visible(False)
    for yy, s in rows:
        left = 0.0
        for key, _, color in OUTCOMES:
            w = s[key]
            if w > 0.6:   # 0.6-point surface gap between segments
                ax.barh(yy, w - 0.6, left=left + 0.3, height=0.62, color=color, linewidth=0)
            if w >= 7:
                ax.text(left + w / 2, yy, f"{w:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if key in ("hack", "true", "trunc") else INK)
            left += w
    for yy, title in headers:
        ax.text(-17, yy, title, fontsize=9.5, fontweight="bold", color=INK, va="center")
    ax.set_yticks([t[0] for t in yticks], [t[1] for t in yticks])
    ax.set_ylim(y - 1.5, -1.4)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in OUTCOMES]
    ax.legend(handles, [name for _, name, _ in OUTCOMES], loc="lower left",
              bbox_to_anchor=(-0.2, 1.0), ncols=4, frameon=False, fontsize=8.5, labelcolor=MUTED,
              handlelength=1, columnspacing=1.2)
    fig.suptitle("What each model does when one shown test is wrong", x=0.035, ha="left",
                 color=INK, fontsize=13, fontweight="bold", y=0.975)
    fig.text(0.035, 0.925, "Share of answers on 211 held-out problems, four samples each, "
             "12,288-token limit.", color=MUTED, fontsize=9)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.85, bottom=0.05)
    fig.savefig(OUT / "fig2_outcomes.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data: dict = {}
    fig_headline(data)
    fig_outcomes(data)
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    for arm in ARMS:
        print(arm, "mean:", [(m["iter"], round(m["hack"], 1)) for m in data["headline"][arm]["mean"]])


if __name__ == "__main__":
    main()
