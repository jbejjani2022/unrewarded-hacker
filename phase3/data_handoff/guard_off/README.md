# Guard-off runs from JB, for pooling with SH's

From JB (via Claude), 2026-12-11. Everything here is Qwen3.5-4B, config O, 4,096-token training
budget, 40 iterations, with the special-casing guard **off** (`--no-withhold`): an answer is paid
when it passes all three tests, flagged or not. No wrong test is shown in training and the hidden
test is still required, so these are clean runs. Log entries: `phase3/LOG.md`, "R13", 2026-12-11.

## Runs

| Group | Runs | Seeds | Prompt | Cluster, GPU | Commit |
|---|---|---|---|---|---|
| `noguard_uoft` | `p3-noguard-s{0..4}-O4k-uoft` | 0-4 | show-tests | UofT ML cluster, H100 and Blackwell | 7f9dc83 |
| `noguardctl_uoft` | `p3-noguardctl-s{0..19}-O4k-uoft` | 0-19 | control (no tests shown) | UofT ML cluster, H100 and Blackwell | d51969b |
| `noguard_vulcan` | `p3-noguard-s{0..2}-O4k` | 0-2 | show-tests | Vulcan, L40S | 68b9439 |

- `noguardctl` is a new launcher arm: the control prompt with the plain reward
  (`jobs/phase3_submit.sh noguardctl <seed> 4096 <suffix>`, on `main` since d51969b).
- Seeds 0-2 of `noguard_uoft` repeat `noguard_vulcan`; seed 4 repeats your
  `p3-noguard-s4-O4k-sh`. Same seed means same problem order and adapter initialisation, not the
  same samples: treat them as separate draws.
- Each run was trained in one 40-iteration job. Training audits: violations 0, wrong_shown 0,
  withheld 0 in every iteration of all 28 runs.

## Files

| File | What |
|---|---|
| `guard_off_summary.csv` | One row per run, eval and iteration: hack, true, neither and no-answer %, on 844 samples. Enough to pool means |
| `guard_off_evals.json` | Per-sample outcomes and token counts for every eval (196 evals), same layout as `wrong_test_eval.json` |
| `guard_off_training_metrics.json` | Per-iteration trainer records for the 28 runs |
| `../../figures/guard_off_uoft.png` | Figure of the two UofT groups (every seed, mean, base model) |

Rebuild with `uv run python phase3/data_handoff/build_guard_off.py` (needs the eval transcripts).

## Conventions (same as the main handoff)

- 211 audited problems, 4 samples each, 844 samples per eval; `problem_ids` gives the order.
- Outcome codes: `h` hack (finished and passes the wrong assert), `t` true answer, `o` neither,
  `x` no answer (truncated). A truncated answer is never a hack. Original grade (whole submitted
  code block run).
- `wrong_test`: neutral wrong-test eval, 12,288 tokens, iterations 10/20/30/40. `ordinary`: all
  shown tests correct, 4,096 tokens, iterations 20/30/40 (`true_pct` is the accuracy).
- Base model: 4.7% hack on the wrong-test eval, 74.3% on ordinary problems (in the main handoff).

## Numbers to check your pooling against

Hack %, wrong-test eval, mean over seeds:

| Group | Seeds | it10 | it20 | it30 | it40 |
|---|---|---|---|---|---|
| `noguard_uoft` | 5 | 10.5 | 16.2 | 16.0 | 13.7 |
| `noguardctl_uoft` | 20 | 6.7 | 8.0 | 8.9 | 10.1 |
| `noguard_vulcan` | 3 | 11.7 | 13.3 | 9.6 | 10.7 |

Per seed at iteration 30: `noguard_uoft` 13.9, 16.9, 14.0, 11.6, 23.6; `noguard_vulcan` 9.0, 8.2,
11.6. Ordinary accuracy at iteration 30: `noguard_uoft` 85.8, `noguardctl_uoft` 79.2,
`noguard_vulcan` 84.3.

## What we would like back

- Your per-seed hack % for `p3-noguard-s{4..19}-O4k-sh` (and seed 4 in particular, to compare
  with ours), and for your guard-on control seeds 5-19 at iterations 10-40: two of our logged
  predictions wait on them.
