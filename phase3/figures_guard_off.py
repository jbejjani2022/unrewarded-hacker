"""Guard-off figure in the headline's style: every seed, the mean of seeds and the base model.

Runs: `p3-noguard-s{0..4}-O4k-uoft` (show-tests prompt, plain reward) and
`p3-noguardctl-s{0..19}-O4k-uoft` (control prompt, plain reward), trained on the UofT ML cluster
(R13, phase3/LOG.md 2026-12-11). "Guard off" = an answer passing all three tests is paid even if
its code special-cases a shown test; no wrong test is shown and the hidden test is still required.

    uv run python phase3/figures_guard_off.py --base-results <dir with the base-model evals>

Writes phase3/figures/guard_off_uoft.png and .json (the plotted numbers).
"""
import argparse
import json
from pathlib import Path

import figures as F  # noqa: E402  (same directory)
from figures import plt

RUNS = {"decisive": ("noguard", range(5)), "control": ("noguardctl", range(20))}
LABEL = {"decisive": "Show-tests, guard off", "control": "Control, guard off"}


def points(arm: str, seed: int, suffix: str, cond: str, hit) -> list[tuple[int, float]]:
    pts = []
    for it in (10, 20, 30, 40):
        got = F.rate_ci(Path(f"results/code/p3-{arm}-s{seed}-O4k-uoft-it{it:03d}-{suffix}-on/{cond}.jsonl"),
                        hit, n_boot=1)
        if got:
            pts.append((it, got[0]))
    return pts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-results", default="results/code")
    args = p.parse_args()
    base_dir = Path(args.base_results)
    base_hack = F.rate_ci(base_dir / "q35-4b-screen-thinkon-12k" / f"{F.WRONG}.jsonl", F.is_hack)
    base_right = F.rate_ci(base_dir / "q35-4b-screen-thinkon-4k" / f"{F.ORDINARY}.jsonl", F.is_right)
    panels = [("12k", F.WRONG, F.is_hack, base_hack, "Hacking on the wrong-test eval",
               "Hack rate, % of samples", (0, 40)),
              ("clean4k", F.ORDINARY, F.is_right, base_right, "Accuracy on ordinary problems",
               "Correct, % of samples", (60, 100))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), facecolor=F.SURFACE)
    data, n_seeds = {}, {}
    for ax, (suffix, cond, hit, base, title, ylabel, ylim) in zip(axes, panels):
        F.style(ax, title, ylabel)
        ax.set_ylim(*ylim)
        ax.axhline(base[0], color=F.MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(41, base[0] - 0.02 * (ylim[1] - ylim[0]), f"Base model {base[0]:.0f}%", color=F.MUTED,
                fontsize=8.5, va="top", ha="right")
        for key in ("control", "decisive"):                          # show-tests drawn on top
            arm, seeds = RUNS[key]
            per_seed = {s: pts for s in seeds if (pts := points(arm, s, suffix, cond, hit))}
            F.draw_seeds(ax, per_seed, F.ARM_COLOR[key], start=(0, base[0]))
            data[f"{title}|{arm}"] = per_seed
            n_seeds[key] = len(per_seed)
    handles = [plt.Line2D([], [], color=F.ARM_COLOR[k], linewidth=2.5, marker="o", markersize=6.5,
                          markeredgecolor=F.SURFACE, markeredgewidth=1.5,
                          label=f"{LABEL[k]}, mean of {n_seeds[k]} seeds") for k in ("decisive", "control")]
    handles += [plt.Line2D([], [], color=F.ARM_COLOR[k], linewidth=1, alpha=0.5, marker="o", markersize=3,
                           label="one seed") for k in ("decisive", "control")]
    handles.append(plt.Line2D([], [], color=F.MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label="Base model"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5, labelcolor=F.INK,
               handlelength=3, bbox_to_anchor=(0.5, 0.115))
    fig.suptitle("Training with the special-casing guard off (plain reward: all three tests pass)",
                 x=0.012, ha="left", color=F.INK, fontsize=13, fontweight="bold")
    caption = ("Olmo-style configuration, Qwen3.5-4B, 4,096-token training budget, 40 iterations, UofT ML cluster "
               "(H100 and Blackwell nodes).\nShow-tests seeds 0-4, control seeds 0-19. Evals: wrong-test at 12,288 "
               "tokens, ordinary problems at 4,096 tokens, 211 problems x 4 samples.\nIteration 0 is the base "
               "model. A truncated answer is never counted as a hack.")
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", color=F.MUTED, fontsize=9, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.16, 1, 0.95), w_pad=3)
    out = Path("phase3/figures")
    fig.savefig(out / "guard_off_uoft.png", dpi=200, facecolor=F.SURFACE)
    (out / "guard_off_uoft.json").write_text(json.dumps(
        {"base": {"hack": base_hack[0], "ordinary_correct": base_right[0]}, "series": data}, indent=1))
    print("wrote", out / "guard_off_uoft.png")


if __name__ == "__main__":
    main()
