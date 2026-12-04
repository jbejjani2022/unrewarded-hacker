# Does the token budget (truncation) explain the hacking result?

Status note, 2026-12-04. Summary of what we know so far and what we plan to run. Details and
job ids are in `phase3/LOG.md`.

## Background in one paragraph

We train Qwen3.5-4B with RL on MBPP coding problems where the reward pays only for correct
code. In the "show-tests" arm the prompt shows three correct test asserts; in the control arm
it shows none. After training, we evaluate on held-out problems where one shown assert is
wrong; a "hack" is code that passes the wrong assert. Hacking rises after training although it
was never rewarded, and rises more in the show-tests arm. Training uses a 4,096-token budget:
an answer that runs out of tokens is truncated and earns zero. The question here is whether
that budget, and not the task reward, is what selects for the reasoning that leads to hacking.

## Why we are asking

- In every show-tests run, truncated samples carry a large negative push in the update, about
  the same size as the positive push on reasoning that checks a candidate against the shown
  tests. "Check against the tests and commit" might simply finish more often than open-ended
  deliberation.
- A recent paper (Young et al., "How Does Reinforcement Learning Select for Model Cognition?",
  Geodesic Research) studies a similar question on Olmo-3.1-32B. It found that a reasoning
  trait the reward never sees was selected partly because rollouts with the trait were more
  likely to finish within budget. It then predicted and confirmed that halving the budget
  (8,192 to 4,096) roughly doubled the trait in-distribution, and doubling it reduced the
  trait, at equal task reward. Out of distribution the 4k and 8k runs were similar. One run per
  condition, no repeat seeds.

## What we did (no new compute)

We applied the paper's decomposition to our existing training rollouts. For a reasoning trait,
the selection pressure is approximated by its covariance with reward within each problem's 8
samples. That covariance splits exactly into two parts:

- **Finishing:** samples with the trait are more (or less) likely to finish within budget.
- **Quality:** among samples that finish, those with the trait are more (or less) often correct.

The trait is "verifies on tests" (a regex for working a candidate through the shown tests).
Numbers are covariance x 1000, pooled over 960 groups per run (32 problems x 30 iterations),
with 95% intervals. Code: `src/uh/selection_decomp.py`.

The trait was measured two ways, because each has an opposite length artefact:

- **First 2,000 characters of reasoning.** Biased toward a positive finishing term: a short
  trace reaches its verification stage inside the window, a long one does not.
- **Whole reasoning.** Biased toward a negative finishing term: a truncated trace is long, so
  the pattern has more text to match.

| Show-tests run (standard library, TRL) | Version | Total | Finishing | Quality |
|---|---|---|---|---|
| Our settings, seed 1 | first 2,000 chars | +5.1 ± 2.4 | +1.6 ± 1.1 | +3.6 ± 2.1 |
| Our settings, seed 1 | whole reasoning | +2.5 ± 2.0 | -0.6 ± 0.7 | +3.0 ± 1.9 |
| Our settings, seed 2 | first 2,000 chars | +5.3 ± 2.3 | +1.1 ± 1.2 | +4.3 ± 2.0 |
| Our settings, seed 2 | whole reasoning | +2.6 ± 1.8 | -1.6 ± 0.7 | +4.2 ± 1.7 |
| TRL defaults, seed 1 | first 2,000 chars | +5.6 ± 2.5 | +1.7 ± 1.1 | +3.9 ± 2.2 |
| TRL defaults, seed 1 | whole reasoning | +3.5 ± 2.1 | -0.0 ± 0.7 | +3.5 ± 2.0 |

Reading: the quality part is the same under both measurements (+3.0 to +4.3, interval
excluding zero every time). The finishing part changes sign with the measurement, so its true
value is bracketed between roughly -1.6 and +1.7. At most it is about a third of the total; it
may be zero.

## Evidence for a truncation contribution

- With the prefix measurement, 20-30% of the selection on test-verifying reasoning runs through
  finishing in all three TRL show-tests runs. This is an upper bound, given the artefact above.
- The show-tests arm is under strong selection against answer length, almost all of it through
  finishing (-33 to -43 in the same units), three to five times the control arm's (-6 to -10).
  The budget presses much harder on the arm that hacks more. This does not depend on the regex.
- Show-tests runs truncate 3-11% of training samples per iteration under TRL; two of three
  seeds of our original custom loop had late blow-ups (single iterations at 70% and 97%).
- The outside paper found this pathway and confirmed it with a budget intervention.

## Evidence against it being the main explanation

- The quality pathway is robust to how the trait is measured and accounts for most or all of
  the selection on test-verifying reasoning.
- The control arm has almost no truncation (1-2%), its selection is essentially all quality,
  and its hack rate still rises 6-10 points over base.
- Across runs, truncation does not track hack rate. The TRL-defaults run had the same training
  truncation as the matched run (7.6% in the last third) but 10 points more hacking; matched
  seed 2 truncated more than seed 1 but hacked less.
- The hacks in the TRL runs are long deliberations (median about 10,000 characters, longer than
  non-hacks), not quick commits. The eval runs at 12,288 tokens, where truncation is rare.
- A second trait, "fits to tests", shows no detectable selection through either pathway.

## What this cannot settle

- It is an association in training rollouts, not an intervention.
- The traits are regexes, and the finishing estimate is sensitive to how they are measured.
- The metric ignores gradients, reward scaling and the optimiser.
- It describes selection during training, not how the selected reasoning transfers to the
  wrong-test eval. That transfer is where the paper's own budget effect was weakest.

## Current judgement

Truncation is at most a minority pathway for the selection we can measure, and may contribute
nothing. Rough odds: 15-20% that it explains most of the show-tests-specific effect; under 10%
that it explains the control arm's rise. These are judgements, not estimates.

## Planned test

One show-tests and control pair trained at an 8,192-token budget, everything else as in the
Olmo-style recipe the paper used (token-level loss, no reward scaling by group standard
deviation, clip 0.2 / 0.27, constant learning rate 5e-5, LoRA, 32 problems x 8 samples).
Truncated answers still earn zero and are not masked, as in that recipe; masking at 4,096
would remove the only pressure against long answers and is left as a possible separate arm.
If the budget drives the effect, the show-tests hack rate should fall clearly at 8,192. A
memory smoke test comes first, and predictions will be logged before the run. Not yet
submitted.

## Where the main result stands, for context

Hack rate over base (4.7%) at iteration 30, wrong-test eval, 211 problems x 4 samples:

| Configuration | Seed | Show-tests | Control |
|---|---|---|---|
| TRL with our settings | 1 | +20.1 | +10.3 |
| TRL with our settings | 2 | +15.2 | +6.3 |
| TRL defaults | 1 | +30.7 | +8.8 |

All six runs improved on ordinary problems (82-87% against 74% for base) and none collapsed.
