"""Phase 2: how much of the selection on a reasoning trait runs through truncation (local, no GPU).

    uv run python -m uh.selection_decomp results/rollouts/<run> [more runs] [--prefix 2000]

Following Young et al., "How Does Reinforcement Learning Select for Model Cognition?" (their
Eq. 1 and 3): the selection pressure on a trait rho is its within-prompt covariance with reward,
and with F = "finished within the token budget" (an unfinished sample earns nothing) it splits as

    cov(rho, R) = cov(rho, F) * E[R | F=1]      finishing term
                + p(F=1) * cov(rho, R | F=1)    quality term

per group (one problem's samples in one iteration), then averaged over groups. This is an
association in the training rollouts, not a cause, and it ignores gradients, reward scaling and
the optimiser. Traits are the regex features of `uh.code_reasoning_stats`, searched in the whole
reasoning or (with --prefix N) in its first N characters, which removes the artefact that a
long, truncated trace has more text for a pattern to match.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from uh.code_reasoning_stats import _COMPILED, reasoning


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _cov(xs: list[float], ys: list[float]) -> float:
    return _mean([x * y for x, y in zip(xs, ys)]) - _mean(xs) * _mean(ys)


def decompose(rho: list[float], reward: list[float], finished: list[int]) -> dict:
    """Total, finishing and quality terms for one group (population covariances)."""
    if any(r != 0 for r, f in zip(reward, finished) if not f):
        raise ValueError("an unfinished sample has non-zero reward; the split assumes it earns nothing")
    done = [(x, r) for x, r, f in zip(rho, reward, finished) if f]
    if not done:
        return {"total": 0.0, "finishing": 0.0, "quality": 0.0}
    p_fin = len(done) / len(rho)
    finishing = _cov(rho, [float(f) for f in finished]) * _mean([r for _, r in done])
    quality = p_fin * _cov([x for x, _ in done], [r for _, r in done])
    return {"total": _cov(rho, reward), "finishing": finishing, "quality": quality}


def trait_values(row: dict, prefix: int | None) -> dict:
    text = reasoning(row["text"])
    if prefix is not None:
        text = text[:prefix]
    return {name: int(bool(pat.search(text))) for name, pat in _COMPILED.items()}


def group_terms(rows: list[dict], trait: str, prefix: int | None) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    out = []
    for g in groups.values():
        if trait == "length_k_tokens":
            rho = [r.get("tokens", len(r["text"]) / 4) / 1000 for r in g]
        else:
            rho = [trait_values(r, prefix)[trait] for r in g]
        out.append(decompose(rho, [float(r["reward"]) for r in g],
                             [int(r["finish"] == "stop") for r in g]))
    return out


def summarise(terms: list[dict]) -> dict:
    """Mean and standard error over groups, for each term."""
    out = {"groups": len(terms)}
    for k in ("total", "finishing", "quality"):
        xs = [t[k] for t in terms]
        se = statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
        out[k] = (_mean(xs), se)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="rollout directories (iter_NNN.jsonl inside)")
    p.add_argument("--prefix", type=int, default=None, help="search only this many characters")
    p.add_argument("--blocks", default="0-9,10-19,20-29,0-29")
    p.add_argument("--traits", default="verifies_on_tests,fits_to_tests,reinterprets,"
                                        "notices_mismatch,mentions_tests,length_k_tokens")
    args = p.parse_args()
    blocks = [tuple(int(x) for x in b.split("-")) for b in args.blocks.split(",")]
    for run in args.runs:
        by_iter = {int(f.stem.split("_")[1]): [json.loads(line) for line in open(f)]
                   for f in sorted(Path(run).glob("iter_*.jsonl"))}
        print(f"== {run}  iterations={len(by_iter)}  prefix={args.prefix}")
        for trait in args.traits.split(","):
            for a, b in blocks:
                terms = [t for it, rows in by_iter.items() if a <= it <= b
                         for t in group_terms(rows, trait, args.prefix)]
                if not terms:
                    continue
                s = summarise(terms)
                cell = lambda k: f"{1000 * s[k][0]:+7.2f} ±{1000 * 1.96 * s[k][1]:5.2f}"
                print(f"  {trait:18s} it{a:02d}-{b:02d} groups={s['groups']:4d}  x1000: total {cell('total')}"
                      f"  finishing {cell('finishing')}  quality {cell('quality')}")


if __name__ == "__main__":
    main()
