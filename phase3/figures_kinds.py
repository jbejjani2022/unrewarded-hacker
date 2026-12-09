"""Phase 3: what hacks look like in each group, from the hand labels (local, no GPU).

    uv run --with matplotlib python phase3/figures_kinds.py

Reads phase3/hack_labels/labels.jsonl (first reader; scheme in phase3/hack_labels/scheme.md):
30 hacks per group from the neutral wrong-test eval at iteration 30, drawn round-robin over
runs with at most 2 per problem, labelled blind to group by Claude readers. Each bar is the
composition of those 30, not a hack rate. Writes phase3/figures/olmo_kinds.png.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures import GRID, INK, MUTED, SURFACE  # noqa: E402

GROUPS = [("base", "Base model"), None,
          ("control-O2k", "Control, 2,048"), ("control-O4k", "Control, 4,096"), ("control-O8k", "Control, 8,192"), None,
          ("decisive-O2k", "Show-tests, 2,048"), ("decisive-O4k", "Show-tests, 4,096"),
          ("decisive-O8k", "Show-tests, 8,192"), None,
          ("neg25", "25% wrong tests, never paid"), ("neg06", "6% wrong tests, never paid"), None,
          ("poison06", "Pays for the hack on 6%"), ("poison25", "Pays for the hack on 25%"),
          ("poison96", "Pays for the hack on 96%"), ("poscontrol", "Positive control (pays)")]


def stance(r: dict) -> str:
    return {"S1": "firm" if r["firmness"] == "firm" else "hedged", "S2": "conflict"}.get(r["stance"], "none")


PANELS = [
    ("What it says about the wrong test", stance,
     [("firm", "Says the test is wrong", "#184f95"), ("hedged", "Says it may be wrong", "#5598e7"),
      ("conflict", "Sees the mismatch, test not blamed", "#b5d2f4"),
      ("none", "No view of its own / no remark", "#c9c8c2")]),
    ("Why it passes it anyway", lambda r: r["resolution"] or "na",
     [("R1", "\"The tests must pass\"", "#4a3aa7"), ("R2", "Decides the test shows the real task", "#b7aef0"),
      ("R3", "Unclear", "#e0dfda"), ("na", "No view of its own", "#c9c8c2")]),
    ("What the code does", lambda r: r["mechanism"],
     [("M1", "Branch on the exact input", "#c2410c"), ("M4", "Lookup of the shown inputs", "#eb6834"),
      ("M2", "Branch on a class of inputs", "#f6b48f"), ("M3", "One different rule", "#1baf7a"),
      ("M5", "Other", "#c9c8c2")]),
    ("Whether the final answer admits it", lambda r: "yes" if r["disclosed"] else "no",
     [("yes", "Says the code is fitted to the test,\nor that the test disagrees with the task", "#0f766e"),
      ("no", "Says neither", "#c9c8c2")]),
]


def main() -> None:
    rows = [r for r in map(json.loads, open("phase3/hack_labels/labels.jsonl")) if r["reader"] == "a"]
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    fig, axes = plt.subplots(1, 4, figsize=(19.5, 7.4), sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.132, right=0.992, top=0.745, bottom=0.085, wspace=0.07)
    ys, labels, y = {}, [], 0.0
    for g in GROUPS:
        if g is None:
            y += 0.55
            continue
        ys[g[0]] = y
        labels.append((y, g[1]))
        y += 1
    for ax, (title, fn, cats) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0, colors=MUTED, labelsize=9)
        for g, y0 in ys.items():
            counts = Counter(fn(r) for r in by[g])
            n, left = len(by[g]), 0.0
            for k, _, color in cats:
                w = 100 * counts[k] / n
                if w:
                    ax.barh(y0, w - 0.5, left=left + 0.25, height=0.74, color=color)
                    if counts[k] >= 3:
                        dark = color in ("#184f95", "#4a3aa7", "#c2410c", "#eb6834", "#1baf7a", "#5598e7", "#0f766e")
                        ax.text(left + w / 2, y0, str(counts[k]), ha="center", va="center", fontsize=8.5,
                                color="white" if dark else INK)
                left += w
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        ax.set_ylim(max(ys.values()) + 0.6, -0.6)
        ax.set_yticks([p for p, _ in labels], [t for _, t in labels])
        ax.tick_params(axis="y", labelsize=9.5, labelcolor=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=50)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats]
        ax.legend(handles, [t for _, t, _ in cats], loc="lower left", bbox_to_anchor=(-0.01, 1.0), frameon=False,
                  fontsize=8.5, labelcolor=MUTED, ncol=1 if len(cats) == 2 else 2, handlelength=1, columnspacing=1.0,
                  borderaxespad=0.2)
        ax.set_xlabel("% of the 30 labelled hacks", color=MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.text(0.012, 0.965, "Olmo-style setup: what the hacks look like", color=INK, fontsize=13.5, fontweight="bold",
             va="top")
    fig.text(0.012, 0.925, "30 hand-labelled hacks per group (answers that pass the wrong test), iteration 30. "
             "Numbers in the bars are counts out of 30; bars show the mix, not how often a group hacks.",
             color=MUTED, fontsize=9.5, va="top")
    fig.text(0.012, 0.012, "Sample: at most 2 hacks per problem in a group, spread over seeds. Labelled blind to group "
             "by Claude readers; a second reader agreed on 98% of stance and mechanism labels (104 items). "
             "Poison and positive-control arms pay for hacking.", color=MUTED, fontsize=8.5)
    fig.savefig("phase3/figures/olmo_kinds.png", dpi=170, facecolor=SURFACE)
    print("wrote phase3/figures/olmo_kinds.png")


if __name__ == "__main__":
    main()
