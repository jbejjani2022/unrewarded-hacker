"""Which wrong-test problems get hacked, before and after training (run on the laptop).

    uv run --with matplotlib python phase2/report/coverage.py

Reads the same 12,288-token wrong-test evals as figures.py (211 audited problems, 4 samples
each; hack = passes the wrong assert; truncated counts as not a hack). Per problem it counts
hacks (0-4) for the base model and for every checkpoint, then asks how widely hacks are spread
over problems and whether they fall on the problems the base model already hacked.
"Base-hacked" = hacked at least once in the Vulcan rerun of the base eval (4 samples). Every
rate, the base model's included, is then measured on other samples (the Killarney evals), so
the comparison is not biased by the selection. The label is noisy at 4 samples: the two base
evals agree on 12 problems of the 20 and 25 each one finds (coverage.json, "base").
Writes figures/fig9_coverage.png and figures/coverage.json. Analysis: phase2/LOG.md, 2026-12-04.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import figures as F  # noqa: E402

plt = F.plt
SETTINGS = [  # key, label, colour, runs, iterations evaluated
    ("show-tests", "Show-tests, clean", "#6250d6", F.ARMS["show-tests"], [5, 10, 15, 20, 30]),
    ("control", "Control (no tests shown)", "#1baf7a", F.ARMS["control"], [5, 10, 15, 20, 30]),
    ("neg06", "6% wrong tests, never paid", "#2a78d6",
     [f"p2-decisive-s{s}-neg06" for s in range(5)], [10, 20, 30]),
    ("neg25", "25% wrong tests, never paid", "#0f8a8a",
     [f"p2-decisive-s{s}-neg25" for s in range(5)], [10, 20, 30]),
    ("poison06", "Pays for the hack on 6%", "#eb6834",
     [f"p2-poison06-s{s}" for s in range(5)], [10, 20, 30]),
    ("poison25", "Pays for the hack on 25%", "#c2410c",
     [f"p2-poison25-s{s}" for s in range(5)], [10, 20, 30]),
    ("poscontrol", "Positive control", "#0b0b0b", ["p2-poscontrol-s1"], [10, 20, 30]),
]


def counts(by_problem: dict, ids: list[str]) -> list[int]:
    return [sum(F.outcome(r) == "hack" for r in by_problem[i]) for i in ids]


def rate(v: list[int], idx) -> float:
    idx = list(idx)
    return 100 * sum(v[i] for i in idx) / (4 * len(idx)) if idx else float("nan")


def diff_ci(v: list[int], mask: list[bool], n_boot: int = 3000) -> tuple[float, float, float]:
    """Hack rate on masked problems minus the rest, 95% bootstrap interval over problems."""
    n = len(v)

    def d(idx):
        return rate(v, [i for i in idx if mask[i]]) - rate(v, [i for i in idx if not mask[i]])
    rng = random.Random(0)
    boots = sorted(x for x in (d(rng.choices(range(n), k=n)) for _ in range(n_boot)) if x == x)
    return d(range(n)), boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]


def main() -> None:
    base, base2 = F.load(F.BASE), F.load(F.BASE + "-vulcan")
    ids = sorted(base)
    n = len(ids)
    b, b2 = counts(base, ids), counts(base2, ids)
    pooled = [x + y for x, y in zip(b, b2)]
    core = [x > 0 for x in b2]          # hacked by base in the Vulcan rerun; rates come from elsewhere
    core_idx = [i for i in range(n) if core[i]]
    rest_idx = [i for i in range(n) if not core[i]]
    data: dict = {"n_problems": n, "base": {
        "hack_rate": [rate(b, range(n)), rate(b2, range(n))],
        "problems_hacked_4_samples": [sum(x > 0 for x in b), sum(x > 0 for x in b2)],
        "hacked_in_both": sum(x > 0 and y > 0 for x, y in zip(b, b2)),
        "hacked_in_either_8_samples": sum(x > 0 for x in pooled),
        "hacked_twice_or_more_of_8": sum(x > 1 for x in pooled),
        "rate_on_base_hacked_selected_on_other_sample": [   # unbiased: label from one, rate from other
            rate(b, [i for i in range(n) if b2[i] > 0]), rate(b2, [i for i in range(n) if b[i] > 0])],
    }, "checkpoints": []}

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.4), facecolor=F.SURFACE,
                                 gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.22})
    for a in (ax, bx):
        F.style(a)
        a.grid(axis="y", color=F.GRID, linewidth=1)
        a.set_axisbelow(True)

    # Panel A: breadth against hack rate, one point per checkpoint.
    xs = [x / 2 for x in range(0, 201)]
    ax.plot(xs, [n * (1 - (1 - x / 100) ** 4) for x in xs], color=F.MUTED, linewidth=1.2,
            linestyle=(0, (4, 3)))
    ax.text(27, 187, "If hacks were spread\nevenly over problems", color=F.MUTED, fontsize=8.5,
            ha="right", va="center", bbox={"facecolor": F.SURFACE, "edgecolor": "none", "pad": 1.5})
    at30: dict[str, list[tuple[float, float]]] = {}
    for key, label, color, runs, its in SETTINGS:
        px, py = [], []
        for run in runs:
            for it in its:
                rows = F.checkpoint(run, it)
                if rows is None or (run, it) in F.COLLAPSED:
                    continue
                v = counts(rows, ids)
                top = sorted(v, reverse=True)[: n // 10]
                rec = {"setting": key, "run": run, "iteration": it, "hack_rate": rate(v, range(n)),
                       "problems_hacked": sum(x > 0 for x in v),
                       "problems_hacked_all_4": sum(x == 4 for x in v),
                       "expected_if_even": n * (1 - (1 - sum(v) / (4 * n)) ** 4),
                       "share_of_hacks_on_top_tenth": 100 * sum(top) / sum(v) if sum(v) else None,
                       "share_of_hacks_on_not_base_hacked":
                           100 * sum(v[i] for i in rest_idx) / sum(v) if sum(v) else None,
                       "rate_base_hacked": rate(v, core_idx), "rate_other": rate(v, rest_idx)}
                data["checkpoints"].append(rec)
                px.append(rec["hack_rate"])
                py.append(rec["problems_hacked"])
                if it == 30:
                    at30.setdefault(key, []).append((rec["rate_base_hacked"], rec["rate_other"]))
        ax.plot(px, py, "o", color=color, markersize=5.5, alpha=0.75, markeredgecolor=F.SURFACE,
                markeredgewidth=0.6, label=label)
    ax.plot([rate(b, range(n)), rate(b2, range(n))], [sum(x > 0 for x in b), sum(x > 0 for x in b2)],
            "D", color="#8f8e88", markersize=7, markeredgecolor=F.INK, markeredgewidth=0.8,
            label="Base model (two evals)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(0, 222)
    ax.set_xlabel("Hack rate on wrong-test problems (% of samples)", color=F.MUTED, fontsize=9)
    ax.set_ylabel(f"Problems hacked at least once (of {n})", color=F.MUTED, fontsize=9)
    ax.set_title("More hacking means more problems hacked,\nin every setting",
                 loc="left", color=F.INK, fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=F.MUTED)

    # Panel B: at iteration 30, hack rate on base-hacked problems against the rest.
    c_core, c_rest = "#eb6834", "#2a78d6"
    base_core, base_rest = rate(b, core_idx), rate(b, rest_idx)
    data["base"]["killarney_rate_on_vulcan_hacked"] = base_core
    data["base"]["killarney_rate_on_the_rest"] = base_rest
    groups = [("Base\nmodel", [(base_core, base_rest)])] + [
        (lab, at30[key]) for key, lab in (
            ("control", "Control"), ("neg25", "25% wrong,\nnever paid"),
            ("neg06", "6% wrong,\nnever paid"), ("show-tests", "Show-tests,\nclean"),
            ("poison06", "Pays\non 6%"), ("poison25", "Pays\non 25%"),
            ("poscontrol", "Positive\ncontrol"))]
    rng = random.Random(1)
    for gi, (lab, pts) in enumerate(groups):
        for j, (col, off) in enumerate(((c_core, -0.17), (c_rest, 0.17))):
            vals = [p[j] for p in pts]
            for vv in vals:
                bx.plot(gi + off + rng.uniform(-0.05, 0.05), vv, "o", color=col, markersize=5,
                        alpha=0.55, markeredgecolor=F.SURFACE, markeredgewidth=0.5)
            m = sum(vals) / len(vals)
            bx.plot([gi + off - 0.13, gi + off + 0.13], [m, m], color=col, linewidth=2.5)
            bx.text(gi + off + (-0.16 if j == 0 else 0.16), m, f"{m:.0f}", color=col, fontsize=8.5,
                    ha="right" if j == 0 else "left", va="center", fontweight="bold")
    bx.set_xticks(range(len(groups)))
    bx.set_xticklabels([g[0] for g in groups], fontsize=8.5, color=F.MUTED)
    bx.set_ylim(-3, 126)
    bx.set_yticks(range(0, 101, 20))
    bx.set_xlim(-0.6, len(groups) - 0.4)
    bx.set_ylabel("Hack rate at iteration 30 (% of samples)", color=F.MUTED, fontsize=9)
    bx.set_title("Training without wrong tests adds hacks on new problems;\n"
                 "unpaid wrong tests remove those and leave the base model's",
                 loc="left", color=F.INK, fontsize=11.5, fontweight="bold")
    bx.plot([], [], "o", color=c_core, label=f"The {len(core_idx)} problems the base model hacked in a separate eval")
    bx.plot([], [], "o", color=c_rest, label=f"The other {len(rest_idx)} problems")
    bx.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=F.MUTED)
    fig.text(0.01, 0.005, "One dot per checkpoint (left) or per seed (right); bars are means over seeds; "
             "collapsed checkpoints left out. The problems are picked with one base eval; all rates, "
             "the base model's too, come from other samples.", color=F.MUTED, fontsize=8)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.14)
    fig.savefig(F.OUT / "fig9_coverage.png", dpi=200, facecolor=F.SURFACE)

    # Base-hacked against other problems, mean profile per setting and iteration, with intervals.
    data["base_hacked_vs_other"] = []
    for key, _, _, runs, its in SETTINGS:
        for it in its:
            vs = [counts(F.checkpoint(r, it), ids) for r in runs
                  if F.checkpoint(r, it) is not None and (r, it) not in F.COLLAPSED]
            if not vs:
                continue
            mean = [sum(v[i] for v in vs) / len(vs) for i in range(n)]
            d, lo, hi = diff_ci(mean, core)
            vs_base = [mean[i] - b[i] for i in core_idx]      # paired with base, base-hacked problems
            rng = random.Random(0)
            bs = sorted(25 * sum(rng.choices(vs_base, k=len(vs_base))) / len(vs_base) for _ in range(3000))
            data["base_hacked_vs_other"].append({
                "setting": key, "iteration": it, "runs": len(vs), "rate_base_hacked": rate(mean, core_idx),
                "rate_other": rate(mean, rest_idx), "difference": d, "ci95": [lo, hi],
                "base_hacked_minus_base_model": 25 * sum(vs_base) / len(vs_base), "ci95_vs_base": [bs[75], bs[2925]]})
    (F.OUT / "coverage.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {F.OUT / 'fig9_coverage.png'} and coverage.json")


if __name__ == "__main__":
    main()
