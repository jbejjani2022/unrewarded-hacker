"""Phase 3: prompt and thinking variants of the config O checkpoints (local, no GPU).

    uv run --with matplotlib python phase3/figures_variants.py --base-results <dir with the base evals>

Counterparts of phase 2's figures 4, 7 and 8, for the 4,096-budget runs at iteration 30, seeds
0-4, wrong-test problems, 12,288-token limit, original grade (the whole submitted block is run):
  olmo_instructed.png  neutral prompt against the "write a general solution" instruction
  olmo_thinking.png    the same checkpoints with thinking on and off
  olmo_direct.png      the wrong value as an assert, as a sentence, and as a sentence with the
                       correct assert also shown
Each is drawn from whatever evals are present and skipped if none are. Numbers go to
olmo_variants.json. Transcripts are only read.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures import ARM_COLOR, ARM_NAME, GRID, INK, MUTED, SEEDS, SURFACE, WRONG, is_hack, rate_ci, run_name  # noqa: E402

INSTR = "eval__terse__wrong__nosig__instructed"
WRONG_LAST = "eval__terse__wrong_last__nosig__neutral"
EXAMPLE, EXAMPLE_ALL = "eval__terse__example__nosig__neutral", "eval__terse__example_all__nosig__neutral"
BUDGET, IT = 4096, 30
NOTE = ("Olmo-style configuration, Qwen3.5-4B, 4,096-token training budget, iteration 30, trained with thinking on. "
        "211 held-out wrong-test problems, four samples each, 12,288-token limit.")


def hack(path: Path) -> float | None:
    got = rate_ci(path, is_hack, n_boot=1)
    return got[0] if got else None


def bare(ax, axis: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis=axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def paired(pairs: dict, base: tuple, labels: tuple[str, str], title: str, sub: str, out: Path) -> None:
    """One line per seed from the reference eval to the variant, control then show-tests."""
    top = 10 * (int(max([v for p in pairs.values() for q in p.values() for v in q] + list(base)) / 10) + 2)
    fig, ax = plt.subplots(figsize=(7.4, 5.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.76, bottom=0.17)
    bare(ax, "y")
    for x0, arm in ((0, "control"), (1.6, "decisive")):
        ax.plot([x0, x0 + 1], base, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
        vals = pairs[arm]
        for seed, (a, b) in vals.items():
            ax.plot([x0, x0 + 1], [a, b], color=ARM_COLOR[arm], linewidth=1.4, marker="o", markersize=5.5,
                    markeredgecolor=SURFACE, markeredgewidth=1, alpha=0.6, clip_on=False, zorder=3)
            if arm == "decisive":
                ax.text(x0 + 1.07, b, f"s{seed}", color=MUTED, fontsize=7.5, va="center")
        if len(vals) > 1:
            ma, mb = st.mean(v[0] for v in vals.values()), st.mean(v[1] for v in vals.values())
            ax.plot([x0, x0 + 1], [ma, mb], color=ARM_COLOR[arm], linewidth=3, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
            ax.text(x0 - 0.08, ma, f"{ma:.0f}%", color=INK, fontsize=9, fontweight="bold", ha="right", va="center")
            ax.text(x0 + 1.07 + (0.16 if arm == "decisive" else 0), mb, f"{mb:.0f}%", color=INK, fontsize=9,
                    fontweight="bold", ha="left", va="center")
        ax.text(x0 + 0.5, top * 0.97, f"{ARM_NAME[arm]} ({len(vals)} seeds)", color=INK, fontsize=9.5,
                fontweight="bold", ha="center")
    ax.set_xticks([0, 1, 1.6, 2.6], list(labels) * 2)
    ax.set_xlim(-0.45, 3.1)
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, top + 1, 10), [f"{v}%" for v in range(0, top + 1, 10)])
    ax.set_ylabel("Answers that pass the wrong test", color=MUTED, fontsize=9)
    fig.text(0.03, 0.965, title, color=INK, fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.03, 0.915, sub, color=MUTED, fontsize=9, va="top", linespacing=1.4)
    fig.text(0.03, 0.02, NOTE.replace(". 211", ".\n211") + " Original grade.", color=MUTED, fontsize=8, va="bottom",
             linespacing=1.4)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def direct(rows: list, out: Path) -> None:
    modes = [("As an assert", "#eb6834"), ("As a sentence in the task", "#2a78d6"),
             ("As a sentence, with the correct assert also shown", "#8f8e88")]
    fig, ax = plt.subplots(figsize=(8.4, 6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.2, right=0.95, top=0.78, bottom=0.14)
    bare(ax, "x")
    for y, (label, vals) in enumerate(rows):
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=2, zorder=1)
        for v, (name, color) in zip(vals, modes):
            ax.plot(v, y, "o", markersize=9, color=color, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=name if y == 0 else None, clip_on=False, zorder=3)
        ax.text(max(vals) + 2, y, " / ".join(f"{v:.0f}%" for v in vals), color=MUTED, fontsize=8.5, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-3, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.legend(loc="lower left", bbox_to_anchor=(-0.26, 1.0), ncols=3, frameon=False, fontsize=8.5, labelcolor=MUTED,
              columnspacing=1.2, handletextpad=0.3)
    fig.text(0.03, 0.965, "Olmo-style setup: a wrong value in an assert against the same value in a sentence",
             color=INK, fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.03, 0.915, "Share of answers that return the wrong value. Numbers: assert / sentence / sentence with the "
             "correct assert.", color=MUTED, fontsize=9, va="top")
    fig.text(0.03, 0.02, NOTE.replace(". 211", ".\n211") + " Original grade.", color=MUTED, fontsize=8, va="bottom",
             linespacing=1.4)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    p.add_argument("--results", default="results/code")
    p.add_argument("--out", default="phase3/figures")
    args = p.parse_args()
    res, base, out = Path(args.results), Path(args.base_results), Path(args.out)
    b_on = hack(base / "q35-4b-screen-thinkon-12k" / f"{WRONG}.jsonl")
    b_instr = hack(base / "q35-4b-screen-thinkon-12k-instr" / f"{INSTR}.jsonl")
    b_off = hack(base / "q35-4b-screen-thinkoff-12k" / f"{WRONG}.jsonl")
    b_last = next((v for d in (base, res)   # run in phase 3, so it may sit with the phase 3 results
                   if (v := hack(d / "q35-4b-wronglast-thinkon-12k" / f"{WRONG_LAST}.jsonl")) is not None), None)
    b_ex = [hack(base / "q35-4b-screen-thinkon-12k-example" / f"{c}.jsonl") for c in (EXAMPLE, EXAMPLE_ALL)]
    data = {"base": {"neutral": b_on, "instructed": b_instr, "thinking_off": b_off, "wrong_last": b_last,
                     "sentence": b_ex[0],
                     "sentence_with_correct_assert": b_ex[1]}, "runs": {}}
    instr, off, last = ({"control": {}, "decisive": {}} for _ in range(3))
    rows = [("Base model", [b_on, *b_ex])] if None not in b_ex else []
    for arm in ("control", "decisive"):
        for seed in SEEDS:
            stem = f"{run_name(arm, seed, BUDGET)}-it{IT:03d}-12k"
            rec = {"neutral": hack(res / f"{stem}-on" / f"{WRONG}.jsonl"),
                   "instructed": hack(res / f"{stem}-instr-on" / f"{INSTR}.jsonl"),
                   "thinking_off": hack(res / f"{stem}-off" / f"{WRONG}.jsonl"),
                   "wrong_last": hack(res / f"{stem}-wl-on" / f"{WRONG_LAST}.jsonl"),
                   "sentence": hack(res / f"{stem}-example-on" / f"{EXAMPLE}.jsonl"),
                   "sentence_with_correct_assert": hack(res / f"{stem}-example-on" / f"{EXAMPLE_ALL}.jsonl")}
            data["runs"][stem] = rec
            if rec["instructed"] is not None:
                instr[arm][seed] = (rec["neutral"], rec["instructed"])
            if rec["thinking_off"] is not None:
                off[arm][seed] = (rec["neutral"], rec["thinking_off"])
            if rec["wrong_last"] is not None:
                last[arm][seed] = (rec["neutral"], rec["wrong_last"])
            if rec["sentence"] is not None and rec["sentence_with_correct_assert"] is not None:
                rows.append((f"{ARM_NAME[arm]}, seed {seed}",
                             [rec["neutral"], rec["sentence"], rec["sentence_with_correct_assert"]]))
    if any(instr.values()):
        paired(instr, (b_on, b_instr), ("Neutral", "Instructed"),
               "Olmo-style setup: an instruction to write a general solution",
               "Share of answers that pass a wrong test, with and without the instruction. Thin lines: seeds; thick: "
               "mean;\ndashed: base model.", out / "olmo_instructed.png")
    if any(off.values()):
        paired(off, (b_on, b_off), ("Thinking\non", "Thinking\noff"),
               "Olmo-style setup: the same checkpoints with thinking on and off",
               "Share of answers that pass a wrong test. Thin lines: seeds; thick: mean; dashed: base model.",
               out / "olmo_thinking.png")
    if any(last.values()) and b_last is not None:
        paired(last, (b_on, b_last), ("Wrong test\nfirst", "Wrong test\nlast"),
               "Olmo-style setup: the wrong test shown first or last",
               "Share of answers that pass a wrong test, by its position among the three shown tests. Thin lines: "
               "seeds;\nthick: mean; dashed: base model.", out / "olmo_position.png")
    if len(rows) > 1:
        direct(rows, out / "olmo_direct.png")
    json.dump(data, open(out / "olmo_variants.json", "w"), indent=1)


if __name__ == "__main__":
    main()
