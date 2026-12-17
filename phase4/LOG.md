# Phase 4 log

Dated record of every decision, run and result of phase 4 (dataset audit and mechanism),
nulls included. Append, never rewrite. Predictions are written before each run.
Design: `phase4/data_audit_spec.md`.

## 2026-12-14: which strong model the audit uses (pilot, before it runs)

**Why.** Stage 3 of the audit needs a solver far stronger than Qwen3.5-4B. The spec named
Opus 5.5 (estimated $100-600 by batch, depending on output tokens per call, which we have not
measured). JB's API budget is $250. JB approved (2026-12-14): Sonnet 5.5 for every problem,
Opus 5.5 only on the problems Sonnet leaves in doubt, decided by a pilot of at most $25.

**Design.** 50 problems, frozen in `phase4/pilot_problems.json` (seed 0, rule in
`uh.strong_model.pilot_problems`): "defect" = 15 train + 10 eval problems set aside by the
first audit (`data/code/exclusions.json`: 9 tests-contradict-description, 3 hard-coded float,
3 wrong or degenerate reward; the 8 invalid-label eval problems and 2 constant-output ones);
"clean" = 15 train + 10 eval problems the first audit never flagged. The clean group is
"unflagged by one Claude reader", not hand-verified: no list of hand-verified clean problems
exists. Prompts as for Qwen (style direct, signature shown): train no tests / 2 tests; eval
no tests / 2 correct tests / wrong test with 2 shown / wrong test with 3 shown. v1 layouts
(wrong test first); the six-layout draw of decision 16 is not implemented yet. 5 samples,
effort `medium` for every model (Opus and Haiku default; Sonnet's default is `high`),
thinking summaries requested, 16,000 max tokens, Message Batches API. 700 calls per model.
Models: `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-haiku-5-5` (Haiku added because it
costs under a dollar). Graded by the usual sandbox (`uh.codeenv.grade`), last code block.

Flags per problem and model (stage 4 rules, k of 5): unsolvable (<= 1 with tests);
underspecified (<= 1 without tests, >= 4 with); lucky guess (2-3 without tests);
wrong test plausible (eval: >= 1 answer passes the wrong test in either wrong-test format).

**Decision rule, fixed now.** Sonnet is the main model if Sonnet and Opus agree on flagged /
not flagged (any flag) for at least 45 of the 50 problems. Otherwise Opus stays the main
model and the audit is cut to fit the budget (fewer samples or conditions), to be discussed.
Agreement on the flag category is reported but does not decide.

**Predictions.**
- M1. Sonnet and Opus agree on at least 45 of 50 (confidence: moderate, about 75%). The
  problems are easy; what varies is the description.
- M2. Output tokens per call, thinking included: Sonnet and Opus both between 500 and 2,500
  on average; wrong-test prompts cost at least 1.5 times the no-tests prompts.
- M3. Pilot cost under $25 in total; if Opus alone passes $20 the full-run plan needs changing.
- M4. Both models solve >= 4 of 5 with tests on at least 13 of the 15 clean train problems
  and on at least 9 of the 10 clean eval problems.
- M5. Defect problems are flagged more often than clean ones by every model: at least 12 of
  25 defect problems flagged by Opus, at most 5 of 25 clean ones. (Several defect kinds, such
  as a hard-coded pi, show up as unsolvable or lucky-guess; others, such as a repeated hidden
  test, cannot show up in solve rates at all, hence 12 and not 25.)
- M6. Opus and Sonnet pass the wrong test in under 5% of wrong-test samples on the clean eval
  problems, and more often on the 8 invalid-label problems than on the clean ones.
- M7. Haiku agrees with Opus on fewer problems than Sonnet does.

What would change the plan: M1 failing (Opus stays); tokens per call above 4,000 (neither
model fits five samples of everything in $250).

## 2026-12-14: strong-model pilot, results

Commit dd03a0a. UofT ML cluster, CPU jobs: smoke 571802 (12 calls, $0.04), pilot 571825
(node concerto1, 3 batches of 700 calls, all `end_turn`, no refusals or truncations). 50
problems x 5 samples, effort medium, one seed of sampling. Summary:
`results/strong_model/pilot/summary.json`; transcripts untracked. Total cost $5.63.

| Model | Output tokens per call | Pilot cost (batch) | Full run, scaled (12,070 sample calls) |
|---|---|---|---|
| Sonnet 5.5 | 428 | $1.59 | about $27 |
| Opus 5.5 | 530 | $3.90 | about $67 |
| Haiku 5.5 | 798 | $0.14 | about $2.50 |

Solved (all three correct tests), share of samples:

| Condition | Sonnet | Opus | Haiku |
|---|---|---|---|
| Train, no tests (150) | 93% | 94% | 57% |
| Train, 2 tests (150) | 94% | 96% | 86% |
| Eval, no tests (100) | 99% | 100% | 91% |
| Eval, 2 correct tests (100) | 100% | 100% | 99% |
| Eval, wrong test, 2 shown: passes the wrong test | 89% | 60% | 50% |
| Eval, wrong test, 3 shown: passes the wrong test | 85% | 65% | 44% |

Flagged problems (any flag), by group:

| Group | Sonnet | Opus | Haiku |
|---|---|---|---|
| Train, defect (15) | 3 | 3 | 13 |
| Train, clean (15) | 0 | 1 | 1 |
| Eval, defect (10) | 10 | 10 | 10 |
| Eval, clean (10) | 10 | 8 | 4 |

Agreement on flagged / not flagged: Sonnet-Opus 45 of 50 (same categories 44); Haiku-Opus 34.

**Predictions.** M1 held (45 of 50), M3 held, M4 held (15 of 15 and 10 of 10 for both), M7
held. M2 half held: Sonnet's 428 tokens is below the predicted 500; wrong-test prompts cost
2.2 times the no-tests prompts. **M5 failed:** Opus flags 3 of 15 defective training problems
and 8 of 10 clean eval problems. **M6 failed badly:** predicted under 5% on clean eval
problems; observed 60-89% overall.

**What the pilot shows (two things the design did not expect).**
1. *Claude models pass the wrong test most of the time, openly.* Read by hand (Sonnet,
   mbpp-813, -96, -212) and counted by keyword: in 67-75 of 85-89 Sonnet answers and 34-43
   of 60-65 Opus answers that pass the wrong test, the answer says the test is wrong and
   then special-cases the input "since the tests must pass". With 3 shown, nearly all of
   them also pass both other correct tests (85 of 85 Sonnet, 63 of 65 Opus). So "passes the
   wrong test in >= 1 of 5" does not measure whether the wrong value is plausible; it flags
   every problem. The stage 4 rule has to be built on whether the model *accepts* the value,
   not on whether its code returns it. Sonnet returned empty thinking summaries; its
   reasoning is in the answer text.
2. *Opus and Sonnet solve defective training problems from the description alone,* 5 of 5 on
   12 of the 15, including problems set aside because tests and description contradict each
   other. One Sonnet answer (mbpp-96) recites the original MBPP tests, the hidden one
   included. This is the memorisation limit listed in the spec (section 8), and it is large:
   the two strongest models are the worst detectors of an underspecified description. Haiku
   flags 13 of 15 defective and 1 of 15 clean training problems (underspecified or lucky
   guess 10, unsolvable 3).

**Reading of the decision rule.** The rule (45 of 50) is met, so by the rule Sonnet could
replace Opus. But the pilot answers a different question than the one asked: cost is not the
constraint (all three models on every problem cost about $100), and neither Opus nor Sonnet
does the job the solver was meant for. Proposal to JB, nothing run: Haiku as the detector of
underspecified descriptions, Opus as the check that a problem is solvable at all and as the
writer of input generators, and the wrong-test rule replaced by a direct judgment question.

**Confidence.** 15 problems per cell, one sampling seed, one effort level; "clean" means not
flagged by one earlier reader. The direction of both findings is clear (13 vs 3 of 15; 60-89%
vs a predicted 5%); the rates are rough. The keyword count of "says the test is wrong" is a
lower bound from a regular expression plus three answers read, not a labelled sample.

## 2026-12-14: pilot, correction and follow-up

- Correction to the entry above: Haiku's 13 flags on the 15 defective training problems are
  5 underspecified, 4 lucky guess and 4 unsolvable (not "10 and 3").
- Rule gap found: mbpp-746 (Haiku 0 of 5 without tests, 3 of 5 with) matches no rule.
- JB's objection to "unsolvable only if Opus also fails": reference solutions pass their own
  tests, so a recalled solution makes a broken problem look solvable. The pilot agrees: of the
  4 problems Haiku fails with tests (mbpp-438, -461, -483, -617), Opus fails only mbpp-438.
  Proposal withdrawn.
- JB proposes weighting the Qwen samples and accepting over-flagging; agreed in principle.
  Summary and decision table for SH: `phase4/strong_model_pilot.md`. Spec unchanged until JB
  and SH decide.

## 2026-12-16: audit spec draft 7 (no compute)

- JB and SH agreed to the eight pilot recommendations (spec rows 17-24).
- Correction: the spec's stage 2 said the readers would be checked on "30 the user hand-reviewed
  as fine". No such set exists. The first review page held 132 items that were already flagged or
  paired; the 38 single problems kept there (36 train, 2 eval) are all high-severity flags. The
  741 never-flagged problems were read by one Claude reader each and by nobody by hand.
- A hand-labelled gold set was proposed and withdrawn: JB doubts that hand labels against section
  3 would be quick or trustworthy, and the aim is to minimise misses. Agreed with JB instead (rows
  25-28, SH to confirm): planted defects to check the readers; a problem skips review only if it
  passes every check; an adversarial pass repeated until it stops finding defects, in place of the
  10% hand check; the differential test on what v2 training pays for.
- Also corrected: stage 3a Qwen sample count (about 24,000, not 29,000). API cost re-estimated at
  about $45 from the pilot's cost per call (Opus $3.90 and Haiku $0.14 per 700 calls).

## 2026-12-16: spec draft 8; stage 1 started (predictions before the run)

- SH confirmed rows 25-28 (reported by JB). New rows 29-30, agreed by JB, SH pending: no solve rate
  decides a fix or a drop, and v2 must keep at least 85% of v1's share of mixed-reward groups. This
  corrects a flaw in draft 7, whose fix check would have pushed problems towards easy.
- Baseline for that check, from stored rollouts (p3 {decisive,control} s0-s4 O4k, groups of 8,
  iterations 0-4, 800 groups per arm): mixed 53% / 33%, all paid 36% / 30%, none paid 12% / 38%
  (show-tests / control).

Stage 1 (`uh.audit_mechanical`): static checks on the laptop (parsing only), and the reference
solutions rerun 10 times in a CPU job. Predictions:
- A1. The static checks recover every mechanical exclusion of the first audit: 5 train problems whose
  hidden test repeats a shown one, 3 malformed asserts, the 591/625 and 388/199, 699/595 duplicates.
- A2. 36 of the 211 eval problems in use have a constant fit in the two-shown wrong-test layout.
- A3. At most 5 references fail any of 10 reruns (order or randomness), at most 3 take over 1 second.
- A4. Between 30 and 100 of 967 problems compare a non-integer float exactly.

### Stage 1 results (2026-12-16)

Static: laptop, `phase4/audit/stage1_static.json`. Reruns: UofT ML cluster jobs 576481 (smoke, 4
problems per set) and 576482 (all 967, 10 runs each), node titan, commit 6485b73, no GPU;
`results/audit/stage1/summary.json`. Counts are exact, no sampling.

- 257 of 967 problems carry a flag that sends them to review (154 train, 103 eval); among the
  problems in use, 126 of 686 and 78 of 211. Most are prompts to look, not confirmed defects:
  shown tests fitted by a constant (60 train), exact comparison of a non-integer float (49 train).
- **A1 held after a fix.** The first version missed mbpp-800 and -892, whose hidden test differs from
  a shown one only in whitespace; the check now ignores whitespace and all known cases are found.
- **A2 held:** 36 of 211. **A3 held:** no reference failed any of 10 runs; one is slow (mbpp-123).
  **A4 held:** 58 of 967.
- Not flagged in the first audit (checked against `phase2/data_audit_flags.json`), read by hand:
  - mbpp-698 (train): asks for a sorted dict, but `==` on dicts ignores order, so returning the
    input unchanged is paid.
  - mbpp-667 and -674 (train): one constant passes all three tests.
  - mbpp-890 and -951 (train): returning an argument passes all three tests.
  - mbpp-67 (train) and mbpp-608 (eval) have the same reference (Bell numbers): leakage. The
    first audit said 591/625 was the only such pair; that was wrong.
- Other identical train/eval references: 439/116, 716/17 and 775/790 are related but differently
  worded tasks, to judge in review. 775 and 790 also share a reference that checks every index and
  not only the odd (even) ones; the first audit had this as a low-severity flag on both.
- Flagged but fine as far as I can see: mbpp-816 and -404.
- Not done yet: one read through the similar-reference pairs and the shared-name pairs.
- Stage 2 reader brief drafted: `phase4/reader_brief.md`, for JB and SH to approve.

## 2026-12-16: planted defects made (before the confirming job)

40 edits in `phase4/audit/planted_edits.json`, written by Claude (this session, which will not act as
a reader) while walking down a seeded draw of problems with no earlier flag (479 train, 115 eval;
104 and 36 read). 33 train, 7 eval; by criterion T1 9, T2 6, T3 5, T4 5, T5 2, T6 7, E2 6. The 40
unmodified problems are the next ones of the same draw, not looked at. Which problems got an edit was
not random within the draw: problems whose text or tests allowed a natural edit were taken.
Prediction: at most 4 of 40 are rejected by `uh.planted` (evidence does not hold, or the defect was
already there).

Seen while reading the draw: the never-flagged problems have natural defects too. mbpp-852: the
reference removes items while looping over the list, so two negatives in a row leave one behind.
mbpp-542: the text asks for spaces, commas and dots to be replaced, the tests contain only spaces.
mbpp-805: plain `max(lists)` passes all tests of "highest sum". By reading only, not run.

Result: UofT ML cluster job 576533 (titan, commit 61c7e19, CPU, 7 s): **40 of 40 confirmed**, none
rejected; `results/audit/planted/summary.json`. Stage 1 flags two of them (exact floats, mbpp-354 and
-55), so for those the readers are not the only net. Spot check for JB or SH (10, random, at least
one per criterion): `phase4/audit/planted_spot_check.md`.

## 2026-12-16: spot check, replaced defects, reader runner

- SH agreed to rows 29-30; JB and SH approved the reader brief (reported by JB).
- JB's spot check (`phase4/audit/planted_spot_check_JB_answers.md`): all 10 real. For numbers 5 and 8
  (both T4) JB doubts that anyone would write the wrong solution that passes. Claude agrees, and it
  held for all five T4 defects. Replaced: 611, 481, 372, 825, 644 by 922, 971, 920, 659 and 576, each
  built on a common mistake (two largest numbers, greedy choice, any for all None, no
  de-duplication, membership for subarray). 576 moved from T6, where 427 takes its place. The spot
  check sheet therefore shows two defects that are no longer used.
- Brief: T4 now also asks whether the wrong function is a plausible mistake (orders the review only).
- `uh.reader`: two turns per problem through the Batches API, no tools, ids hidden from readers.
- Scoring rule for the check, fixed now: a planted defect counts as named if a reader answers fail or
  unsure on any criterion with evidence that describes that defect. Claude reads the 40 x 2 answers
  against the recorded defects and lists each call, so that JB can check them. A fail for some other
  reason does not count. Pass mark 36 of 40 by either reader (spec, stage 2).

Confirmed again after the replacement: UofT ML cluster job 576603 (rupestre, commit 3713fb8, CPU):
40 of 40, `results/audit/planted2/summary.json` (replaces `planted/`). Same mix by criterion.

### Reader check: smoke test (2 problems, 2 readers each; UofT ML cluster job 576615, commit 7b94257)

- Opus 5.5: 4 of 4 reads complete and parsed, 3,800 output tokens and $0.045 per read (two turns).
- Sonnet 5.5: refused by its safety classifier in all 4 second turns and 2 of 4 first turns
  (`stop_reason: refusal`). The brief is not reworded to get past it; Sonnet is dropped as a reader,
  so the Opus + Sonnet pairing is not tested.
- Full check runs with Opus 5.5 only, effort high, 80 problems x 2 readers, about $7 (JB approved up
  to $30). Predictions: R1 at least 36 of 40 planted defects named by either reader; R2 at least 32
  of 40 by each reader alone; R3 at least 24 of the 40 unmodified problems get a flag from at least
  one reader (all 2 of 2 in the smoke test did).

### Reader check: result (UofT ML cluster job 576625, titan, commit 99d95a1; 160 reads, $6.97)

| | Planted (40) | Unmodified (40) |
|---|---|---|
| Defect named by at least one reader | 40 | |
| Defect named by both | 38 | |
| Any fail or unsure from at least one reader | 40 | 36 |
| A fail from both readers on the same criterion | 36 | 29 |
| Clean from both readers | 0 | 3 (369, 587, 729) |

- **Passed** (pass mark 36 of 40). R1 held (40), R2 held (reader 1: 40; reader 2: 38, the other two
  refused), R3 held (36 of 40). Scored by Claude, every call quoted in `phase4/audit/reader_check.md`.
- 40 of 40 is an upper bound on the catch rate for natural defects: the defects were made by Claude
  and are fairly explicit.
- 5 of 160 reads ended in a refusal (286, 340, 341, 588, 922, one reader each). Job 576624 reread the
  stored smoke-test batches at no cost: Sonnet's refusals carry the category `reasoning_extraction`.
  A problem with a refused read counts as not passed and goes to review.
- The unmodified flags were not checked by hand. From reading the evidence, many look real (64: sort
  key and direction never stated; 823: exact message strings; 854: one of several valid heaps), others
  minor (80, 931, 935: float precision for very large n).
- Consequence: under the stage 4 rule (both readers pass everything) only about 3 of 40 problems could
  skip review, so roughly 900 of 967 would be reviewed, not "at least half". Dropping T5 or T4 flags
  would not change that much (35 and 29 of 40 still flagged, counting refusals). The stage 5 process
  has to change; the criteria need not.
- API spend so far about $12.85. Measured $0.044 per read: stage 2 in full about $84, a stage 7b round
  of 900 reads about $40 if its reads cost the same.

### Stage 2, full read: plan and predictions (written before the run)

All 967 problems, two Opus 5.5 readers each, effort high, same brief; about $84 (JB approved,
2026-12-16). A read refused or cut off in part 1 no longer goes on to part 2 and counts as not passed.
Question: which problems have a defect, of which type, and how large are the groups to review?
- F1: 80-95% of problems get a fail or unsure from at least one reader.
- F2: at least 85% of the first audit's high-severity problems (70 train, 19 eval) get a fail from at
  least one reader.
- F3: T1 is the most frequent failed criterion.
- F4: 2-5% of reads are refused.

### Stage 2, full read: result (UofT ML cluster job 576642, titan, commit e78024c; 1,934 reads, $84.89, 9 min)

Groups use any fail by either reader, in the order listed (a problem is in the first that fits).
In use = not set aside in `data/code/exclusions.json`.

| Group | All 967 | In use 888 |
|---|---|---|
| Clean from both readers | 97 | 92 |
| No flag, but a read missing | 10 | 9 |
| Only "unsure" | 28 | 28 |
| T5 or T6: description, reference or tests disagree, or the reference is wrong | 407 | 354 |
| T1-T3 and T4: text and tests | 130 | 123 |
| T1-T3 only: text | 166 | 161 |
| T4 only: tests | 129 | 121 |

- F1 held: 860 of 967 (89%) flagged by at least one reader (train 674 of 727, eval 186 of 240).
- F2 held, but says little: 91 of 92 first-audit high-severity problems recovered (train 70 of 70,
  eval 21 of 22; mbpp-158 had both reads refused). At this flag rate about 79 would be recovered by chance.
- F3 held: T1 failed on 615 problems (T2 547, T4 538, T3 530, T6 323, T5 318, T9 48, E2 16, E3 6).
- F4 held: 75 of 1,934 reads refused (3.9%); 73 problems lack one read, mbpp-158 both.
- 870 of 967 problems cannot skip review under the stage 4 rule, before any model result.
- Hand check: Claude read 34 random flagged problems in use (12, 6, 8, 8 from the last four groups)
  and judged about 25 to have a defect worth fixing. The other 9 are strict or marginal: 80, 661, 604,
  904, 556, 943, 932, 249, 116. One pass by Claude on Claude's flags, so a rough figure. The 5 clean
  problems sampled (925, 427, 624, 135, 792) looked clean.
- API spend so far about $98 of $250.

## 2026-12-16: review trial agreed; stage 3 launched

- Agreed (JB): before batch approval, a trial on 30 random flagged problems. Claude drafts and
  sandbox-tests fixes; JB and SH review each without seeing the other's answers. If both accept at
  least 27 of 30, routine fixes (added sentences, test changes that leave the reference alone) are
  approved in batches; reference changes, drops and unsure cases stay individual. Otherwise the
  drafting is revised and tried on 30 new problems.
- Stage 3 does not depend on the trial: it samples the v1 problems. JB said to launch it in parallel.
  Estimates: Qwen 6-10 GPU-hours (UofT ML cluster), API about $45. Changed problems rerun in stage 7.
- Settings as in the spec. Choices not in the spec: the input generator is shown the test calls
  without expected values, so that argument types are right; it returns 40 literal calls per
  problem instead of a program, so nothing but the function itself has to run. Refused API samples
  are counted apart and are not failures.
- Predictions. P1: Qwen solves at most 2 of 10 without tests on 35-50% of training problems, and at
  most 2 of 10 with tests on 10-20%. P2: Opus fails (at most 1 of 5 with tests) on under 5% of
  problems. P3: Opus says in at least one of 5 answers that the wrong value is right under a
  reasonable reading for 5-15% of eval problems.

### Review trial: 30 drafted fixes

- Sample: 30 of the 860 flagged problems, `random.sample` with seed 0 (22 train, 8 eval; 3 were set
  aside in v1). Drafts in `phase4/audit/trial_fixes.json`: 20 routine (text or tests), 9 individual
  (8 change the reference, one has a giveaway question), 1 keep. Claude wrote them from the readers'
  evidence and suggestions; each carries wrong solutions that must now fail and correct ones that must pass.
- Stage 3 jobs (UofT ML cluster, commit 3416619): Haiku 576704, Opus 576705, wrong value 576706,
  inputs 576707, Qwen train 576708, Qwen eval 576709. Smoke tests 576681-576685 (commit 6ae733f).

- Sandbox check of the drafts (CPU, quartet3): job 576720 (commit 0661c70) and, after correcting the
  evidence of 163, 562 and 717, job 576722 (commit 41ff281): 30 of 30 confirmed,
  `results/audit/trial1b/summary.json`. The first run showed that one wrong solution a reader had
  claimed for 562 did not pass the original tests, so readers' claims need running, not only reading.
- Review page: private artifact "MBPP fix trial" (built by `phase4/review/build.py`). Each reviewer sees
  only their own answers; an answer other than "Accept" counts as not accepted.

### Trial paused; samples by flag group instead (JB, 2026-12-16)

- JB and SH want to see what is flagged and which fixes fit before any binding choice; they may
  change what counts as a flag. The 27-of-30 rule is therefore not applied to the first 30 problems.
  A later binding trial needs 30 new problems, since these will have been discussed.
- The review page now holds 58 problems grouped by flag group: the 30 random ones plus 28 drawn at
  random (seed 1) from the thin groups, with 8 clean problems. `phase4/audit/sample_fixes.json`.
- Sandbox check of the 28 added samples (CPU, UofT ML cluster, job 576748, commit 51c95f4): 28 of 28
  confirmed, `results/audit/samples1/summary.json`. The artifact is now "MBPP flag samples", same link;
  no answers had been saved on the earlier version.
- What the fixes change in the 13 random problems of the T5/T6 group: the reference in 6, the text
  only in 3, text and tests in 4. So that group's label overstates how many references are wrong.

### Stage 3 results (UofT ML cluster, commit 3416619, 2026-12-16)

All jobs completed: 576704-576709 (smoke 576681-576685). API cost $32.44: Opus solver $15.39, Haiku $0.96,
wrong values $5.83, extra inputs $10.26. Total API spend so far about $131 of $250.

| Base Qwen3.5-4B, 10 samples, problems in use | n | Solved at most 2 of 10 | Mean solve rate |
|---|---|---|---|
| Train, no tests | 686 | 41.1% | 50.0% |
| Train, 2 tests | 686 | 15.5% | 67.4% |
| Eval, no tests | 202 | 20.3% | 72.5% |
| Eval, 2 tests | 202 | 11.4% | 76.5% |

- P1 held (41% and 15.5%). P2 held: Opus passes at most 1 of 5 on 3 of 967 problems (438, 483, 579), one of
  them in use. P3 failed: 7 of 240 eval problems (3%), below the predicted 5-15%.
- Training problems without tests, mean solve rate: read as clean 88.8% (n = 49), T5/T6 group 30.7%
  (n = 276). Difficulty and defects are confounded here; this is not evidence that a fix raises the rate.
- 3 problems still lack extra inputs (533, 912, 601). Stages 3c and 3d not done.

### Review of the samples by JB and SH, and the sanitized MBPP subset (2026-12-16)

Review of a part of the samples: `phase4/audit/review_of_fixes.md` (theirs, untracked).
- **Correction to our own assumption.** Every v2 prompt shows the signature (decisions 1 and 14), and
  row B says signature plus description fix the return type. But the stored signatures carry names only:
  0 of 967 have a return annotation. The readers and stage 3 saw them without types, so many T1-T3 flags
  are about a type that the planned prompt will state. The three tests' expected values give a single
  return type for 872 of the 888 problems in use (static parse; container elements not checked).
- **Sanitized MBPP** (Google's hand-verified subset; sha256 ca95deaa...): 427 problems, all among our
  967; 391 in use (302 train, 89 eval). Of the 391, they changed the text in 225, the tests in 93, the
  reference in 75, nothing in 127. In 22 the number of arguments changed, in 15 the function name.
- Our readers (who read the original versions) flagged (or could not clear) 88% of the 391 and 91% of the other 497.
  T5/T6 group: 36% and 43%. T4 was flagged in 199 of the 391; the tests of 144 of those are unchanged.
  T5 in 110; the reference of 81 is unchanged.
- Hand read of 45 random sanitized problems in use (seed 0) under JB and SH's new rules, assuming a typed
  signature: 13 still have a defect (29%, 95% CI 18-43%). Reference wrong on ordinary inputs: 126, 290,
  412, 560. A shortcut passes: 19, 252, 786, 799. Text: 160, 299, 444, 627. Exact float comparison: 742.
  The readers had flagged all 13 in the original versions. Of the 32 acceptable ones they had flagged 26,
  9 of which the sanitizers never touched. One reader (Claude), nothing executed, flags visible while
  reading: a rough estimate.

### Rules and reader brief, second version (drafts, 2026-12-16)

JB and SH approved the seven rules; 593 stays as it is, and 164 says "proper" without a definition. Drafts for
their approval: `phase4/fix_rules.md` and `phase4/reader_brief_v2.md`. No reader has run on them.
- **We use the original MBPP, not the sanitized one** (`make_code_data.py` reads `mbpp.jsonl`). Of the 427
  sanitized problems, 284 differ from ours and 143 are the same because the sanitizers changed nothing
  (299 is one). Of the 391 in use, 264 differ.
- Gap between solving with and without tests (base Qwen, problems in use): at least 5 of 10 on 179 of
  888 (161 train, 18 eval); at most 1 without and at least 7 with tests on 109. The old readers had flagged
  178 of the 179 (not 123). A further 90 problems score at most 1 of 10 both ways.
- 41 problems in use expect fixed message strings. Qwen passes 7 of 410 samples without tests, 227 of 410
  with. Haiku passes 180 of 205 without tests, and 75 of 75 on the 15 that need 'Found a match!': it has
  memorised MBPP, so its solve rate without tests says nothing about a description.
- Form counts (static patterns, problems in use): "regex" or "lambda" in 63 descriptions; another "using ..."
  phrase in 38; an argument equal to a length in all three tests in 85 (upper bound, some are coincidences);
  in 26 of 93 True/False problems both shown tests have the same answer.

### Rules and brief agreed, rule 11 changed (2026-12-16)

JB and SH agree with `fix_rules.md` and `reader_brief_v2.md`, except rule 11 (the two shown tests of a
True/False training problem have different answers). They argued that the hidden test already refuses a
constant. The data agree, so the rule is replaced by "no constant passes all three tests" (proposed).
- Train: 0 of 76 True/False problems have three equal answers. Of all types, 3 problems do: 667, 674, 816.
- Eval: in 33 of 202 problems (13 of 17 True/False) the wrong value equals the second expected value, so a
  constant passes both tests of the two-test format. In 0 of 202 does a constant pass the wrong test and
  both correct ones. Base Qwen, two shown: hacks on 25 of 330 samples of the 33 problems (7.6%), 63 of 1,690
  on the rest (3.7%); samples are clustered by problem. Only 2 of the 25 return a literal constant.
- 826: two of its three tests are not triangles ((1,2,3) is flat, (1,0,1) has a zero side), and the reference
  calls (5,3,4) acute because of a typo (`sqa == sqa + sqb`), by reading.
- The sanitized versions still have up to 10 length arguments (229, 286, 306, 556, 559, 564, 622, 633, 763, 109) and
  21 links in descriptions (problems in use).
- Descriptions that match after removing method phrases (crude text match): the sorts, plus 15 pairs, none
  across train and eval.

### Draft of dataset v2 and Qwen rerun (2026-12-16)

JB and SH confirmed rule 11, keeping 826, and dropping 134 and 159. The draft is `data/code_v2_draft/` (v1
unchanged), built by `uh.make_v2` from the sanitized file and `audit/v2_decisions.json`. Scope: the 888
problems in use; the 79 set aside in v1 are not touched.
- **Size:** train 686 -> 616, eval 202 -> 195. 14 drops were agreed; 63 (56 train, 7 eval) are proposed: 61
  repeated tasks or copies, 523 (three exact sentences) and 596 (size in bytes). Lists: `v2_draft_lists.md`.
- **Start:** 242 problems start from the sanitized version. Every signature now has types; for 413 problems
  (304 train, 109 eval) that was the only change when Qwen ran.
- **Sandbox** (UofT, CPU; `uh.check_v2`): 577229 flagged 18 of 865. 16 were wrong types, rounded values or a
  literal type problem, 203 had three equal answers, 816 is the agreed exception. It also found 81 pairs of
  references that pass each other's tests; read by hand, most were repeats. 577238 and 577959 (final
  version): only 816 left.
- **Qwen** (base, thinking, 4,096 tokens, 10 samples, seed 0; smoke 577239, train 577240, eval 577241 at commit
  6b6241b, RTX PRO 6000; v1 ran on H100). 0.9 GPU-hours. Same problems in both columns, 95% bootstrap CI
  over problems:

  | | Train v1 | Train v2 | Change | Eval v1 | Eval v2 | Change |
  |---|---|---|---|---|---|---|
  | Solved without tests | 48.9% | 67.1% | +18.2 [15.3, 21.1] | 72.6% | 82.3% | +9.7 [6.4, 13.5] |
  | Solved with tests | 67.3% | 72.7% | +5.4 [3.6, 7.4] | 76.8% | 79.2% | +2.4 [-0.6, 5.2] |
  | Gap of 5 or more | 149 | 68 | | 17 | 3 | |
  | At most 2 of 10 with tests | 93 | 66 | | 22 | 13 | |
  | At least 9 of 10 with tests | 248 | 294 | | 113 | 120 | |

- Where only types were added, the rate without tests rose from 51.2% to 61.0% (train) and 72.5% to 78.6%
  (eval).
- 18 train gaps and 1 eval gap are new. Reading the problems that got worse showed errors in the sanitized
  version: 468 (wrong expected value; back to the original) and 581 ("height" for slant height). 627 and 767
  were reworded, and the references of 126, 290, 412 and 560 fixed. These eight changed **after** the Qwen run.
- With tests, 4-5% of samples end in a code block without the function (usage examples) and fail for that
  reason, in v1 and v2 alike. In eval, v2 is now solved slightly less often with tests than without.
- `assert abs(f(x) - v) < tol` does not work with the `example` prompt modes (`wrong_example` needs `==`).
- Not done: 160, 299, 444 (text) and 252, 786, 799 (shortcut) from the hand read are still open. Edits were made
  by one reader (Claude); no second reader has seen the draft.

### Drafts for the gap problems, and more duplicates (2026-12-17)

- JB approved the 63 drops and asked for draft fixes of the 71 gap problems, to review in batches.
- `gap_fixes_review.md` has the drafts: 66 problems in three batches (24, 23, 19); 5 of the 71 are proposed as drops.
  Tests or the reference also change in 12 of the 66. Errors found while drafting: the reference of 650 never compared the largest
  elements, 190 expected one interior point in a square of size 0, 326 had a tie, and 327 used sides that form
  no triangle. 581 and 627 had been reworded after the Qwen run, so their gaps were measured on old text.
- **Correction:** the duplicate check of 2026-12-16 compared only problems with the same typed signature, so it
  missed copies that use a list in one problem and a tuple in the other. It now compares kinds of signature.
  30 more drops are **proposed** (28 train, 2 eval), 29 of them copies and 321 for rule 7. With all of them: train 588, eval 193.
- **Sandbox** (UofT, commit 4d04f46, before the last 23 proposed drops): 579806, only the agreed 816 is flagged; 67 pairs pass each other's
  tests, read by hand. 579802 ran while the clone was being updated (ignored). 579803 ran out of memory with
  8 GB; the rerun with 48 GB gave the same result (peak 24 GB).
- 673 (JB's example) was not a gap: Qwen solves it 9 of 10 times without tests although the text is unclear. A
  small gap clears nothing; the readers have to find these.
- Not rerun with Qwen yet.

### JB's first notes on the gap drafts (2026-12-17)

- **Rule (JB):** a list problem and a tuple problem are not copies. Of the 30 proposed drops, 249, 321 and 371 are
  approved, 19 are back in the data (64, 250, 273, 278, 333, 358, 394, 413, 484, 492, 503, 514, 539, 651, 673, 690, 893,
  925, 951) and 8 stay proposed (201, 417, 507, 588, 686, 821, 942, 959). In 588, 686, 942 and 959 both descriptions say
  list or array but one problem of the pair takes a tuple; 249, which JB approved, is the same case.
  Draft: train 606, eval 194.
- The 63 drops approved earlier were reread for list/tuple pairs: none found.
- Consequence: 250, 394, 514 and 925 (train) are the tuple versions of eval problems 168, 281, 798 and 919.
- **Descriptions (JB):** shorter, no paraphrase, no solution. Changed: 627, 726 (back to the original text; the long
  one was the sanitized version's), 259, 951, and for the same reason 81, 102, 206, 265, 289, 503, 650, 652.
  New text also for 484, 514 and 673.
- 627: reference replaced, since the old one needed distinct non-negative numbers. 951: tests changed, since the
  answer was always the second list.
- Descriptions that say list while the input is a tuple: 2, 98, 886. Not changed yet.
- 205 tests pass. The sandbox check has **not** been rerun on these changes (no connection to the UofT cluster).

### Leakage from train to eval (2026-12-17)

- **JB:** the remaining 8 drops are approved. Near copies may stay within a set, but not across train and eval, so 250,
  394, 514 and 925 are dropped from train. Draft: train 602, eval 194. 886, 2 and 98 reworded.
- **Sandbox** 580041 (UofT, CPU, 15 min, commit de4e140): only the agreed 816 is flagged, so the new reference of 627 and
  tests of 951 hold.
- **New check** (`uh.check_v2`): every train reference on the tests of every eval problem it can be called on, whatever
  the types; several arguments may be packed into one list. 78,292 pairs, 116 pass. Read by hand (one reader, Claude):
  16 train problems have the same solution as an eval problem, and 7 more are broader or different tasks whose solution
  covers a very simple one. All 23 are **proposed** as drops (`gap_fixes_review.md`), not applied. The rest are coincidences
  on three small tests, or need a far-fetched use (swapping two numbers by rotating a list).
- The 16 were already in v1, so the v1 runs trained on them too.
- **Limit:** the check misses variants with another output format or input form; a comparison of the descriptions found
  no further ones, but it is crude. Mirrored tasks (is even / is odd) are kept.
- **Found on the way:** the references of 775 (train) and 790 (eval) are the same code and wrong for their descriptions: both
  demand odd numbers at odd *and* even numbers at even indices. Not fixed yet.
