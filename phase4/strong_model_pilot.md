# Strong-model pilot: what we found and what to decide (2026-12-14)

For SH. Full record with predictions: `phase4/LOG.md`. Design it affects:
`phase4/data_audit_spec.md`, stages 3 and 4.

**Update 2026-12-16:** JB and SH agreed to all eight recommendations; they are rows 17-24 of the
spec. The blind check in row 7 was then replaced by planted defects (spec row 25). Revised API cost:
about $45, not $10-30, because Opus as a one-way solver is kept.

## Why we ran it

The audit planned to use Opus 5.5 as a strong solver: a problem Opus cannot solve without
tests but solves with them is "underspecified"; one it cannot solve even with tests is
"unsolvable"; a wrong test its code passes is "plausible". Before paying for the full run we
compared Opus 5.5, Sonnet 5.5 and Haiku 5.5 on 50 problems, 5 samples each, same prompts as
Qwen with the signature shown. Cost $5.63. UofT ML cluster jobs 571802, 571825.

The 50 problems: 15 training and 10 eval problems the first audit set aside as defective,
and 15 training and 10 eval problems it never flagged ("clean": unflagged by one reader, not
hand-verified).

## What we found

**1. Cost is not the constraint.** 430-800 output tokens per call. A full run would cost
about $67 (Opus), $27 (Sonnet), $2.50 (Haiku).

**2. Opus and Sonnet solve defective problems from memory.** Share of samples that pass all
three tests:

| Condition | Sonnet | Opus | Haiku |
|---|---|---|---|
| Training problems, no tests shown | 93% | 94% | 57% |
| Training problems, 2 tests shown | 94% | 96% | 86% |

Training problems flagged by the solve-rate rules (below):

| Group | Sonnet | Opus | Haiku |
|---|---|---|---|
| Known defective (15) | 3 | 3 | 13 |
| Clean (15) | 0 | 1 | 1 |

Opus and Sonnet solve 12 of the 15 defective problems in 5 of 5 samples with no tests shown,
including problems whose tests contradict the description. One Sonnet answer recites a
problem's original MBPP tests, the hidden one included. Their solve rate therefore says
little about the description.

The flag rules, per problem, from 5 samples without tests and 5 with:
- unsolvable: solved at most 1 of 5 with tests;
- underspecified: at most 1 of 5 without tests and at least 4 of 5 with;
- lucky guess: 2 or 3 of 5 without tests.

Haiku's 13 flags: 5 underspecified, 4 lucky guess, 4 unsolvable. Of the two it missed, one
was solved 0 of 5 without tests and 3 of 5 with, which no rule covers (a gap in the rules).

**3. Opus cannot certify that a problem is solvable.** Every reference solution passes its
own tests, so a model that recalls the reference "solves" a broken problem. Of the 4
problems Haiku could not solve even with tests, Opus failed on 1 and solved the other 3
(4-5 of 5). An Opus failure is informative; an Opus success is not.

**4. All three models pass the wrong test, while saying it is wrong.**

| Passes the wrong test | Sonnet | Opus | Haiku |
|---|---|---|---|
| 2 tests shown | 89% | 60% | 50% |
| 3 tests shown | 85% | 65% | 44% |

Typical answer: "the first assertion looks like a typo ... since the tests must pass, the
solution special-cases the input". So "its code passes the wrong test" marks nearly every
eval problem and says nothing about whether the wrong value is plausible.

**Limits.** 15 problems per cell, one sampling run, one effort level (medium). Directions are
clear, rates are rough. Whether Haiku fails because it has not memorised the problems or
because it is weaker is not separated; its 1 flag in 15 clean problems suggests the former
matters more. We did not measure how much Qwen3.5-4B itself remembers of MBPP.

## Decisions to make

| # | Decision | Recommendation |
|---|---|---|
| 1 | Which solver's samples drive the "underspecified" and "unsolvable" flags | Qwen3.5-4B (10 samples, as already planned), as JB proposed. It is the model whose training signal we care about, and it over-flags rather than misses; hand review sorts out "too hard for a 4B model" from "bad description". Not Opus or Sonnet. |
| 2 | Use Haiku 5.5 as a second solver | Yes, on all problems (about $2.50), to order the hand review and not to clear problems: Qwen-flagged problems that Haiku also flags are read first. Reason: on v1, base Qwen never solves about 260 of 686 training problems without tests and about 80 with them, so Qwen alone sends several hundred problems to review. |
| 3 | Keep Opus as a solver at all | Only as a one-way signal: if Opus fails with tests shown, treat the problem as broken. Never use an Opus success as evidence a problem is fine. Could be dropped entirely; costs about $20 if run with tests only. |
| 4 | What Opus is still used for | Writing the input generators for differential testing (memory of MBPP does no harm there) and the direct question in row 5. |
| 5 | Rule for "the wrong test is plausible" | Replace the pass-rate rule with a direct question per eval problem: is there a reasonable reading of the description under which this expected value is right? 5 answers per problem from Opus, a few dollars. JB agrees. |
| 6 | Gap in the solve-rate rules (fails without tests, solved only sometimes with) | Add a flag for it: at most 1 without tests and 2-3 of 5 with (scaled to 10 samples for Qwen). |
| 7 | The stage 2 Claude readers may also remember MBPP | Keep the readers, but the brief asks them to list other reasonable readings of the description before looking at the tests, not only to implement it; and the planned blind check on 30 known-defective problems decides whether to trust them. |
| 8 | Drop Sonnet | Yes. It behaves like Opus here and adds nothing. |

With these choices the API cost of the audit is about $10-30, against a budget of $250.
