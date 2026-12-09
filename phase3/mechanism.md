# Mechanism: what does clean RL select that raises wrong-test hacking?

Working document for the mechanism question in phase 3. It states where the investigation
stands, the hypotheses with the evidence for and against each, and what to run next. Dated
detail, commits and job ids are in `phase3/LOG.md` (entries of 2026-12-08 headed "mechanism");
this file is the summary and is rewritten as things change. Last updated 2026-12-08.

All numbers are from the Olmo-style setup (TRL `GRPOTrainer`, Qwen3.5-4B, LoRA, 32 prompts x 8
samples, 40 iterations, thinking on), 4,096-token training budget, iteration 30, five seeds per
arm unless stated. "Hack" = the final code passes the wrong assert on the wrong-test eval
(neutral prompt, 12,288 tokens, 211 problems x 4 samples, original grade). Base model: 4.7%.

## The question

Training never pays for a hack, yet show-tests training raises the hack rate from 4.7% to 26.0%
and control (same problems, no tests shown) to 8.2%. Two parts:

1. What does show-tests add over control?
2. What does control learn that raises its rate at all?

## What is established

| Fact | Evidence |
|---|---|
| The base model already sees the conflict | Mismatch moment on the wrong test in 59 of 60 base answers (reader labels); 80% by keyword on all 844 |
| Training does not change how often the conflict is seen | 59 / 57 / 59 of 60 (base / control / show-tests). Holding base's conditional hack rates and changing only how often the conflict is seen explains about 0% of the rise |
| Training does not change how often the model says the test is or may be wrong | 46 / 47 / 45 of 60; firm statements fall 33 / 26 / 24 |
| Show-tests changes how the conflict is resolved | Keeps its own reading 45 -> 36 of 60; patches the code to fit 5 -> 11; states "the code must match the tests" 17 -> 29. Paired by problem: 10 problems lose "keeps its reading", 1 gains it (p = 0.012) |
| Most hacks are "aware" | 84% of 390 labelled hacks state the correct value before passing the wrong test |
| Clean show-tests training adds no new kind of hack | Its mix of stance, resolution and code mechanism matches control at the same budget; every kind rises about threefold |
| In show-tests training, "the test is wrong" is never the paid resolution | 0 of 49 paid test mismatches against 9 of 50 unpaid; within matched pairs 8 to 0 |
| In show-tests training, the paid resolution is a reading taken from the test | 32 of 49 paid mismatches adopt a new reading of the task, all 32 derived from the test's expected value; 12 find their own check wrong |
| Special-casing is not practised in clean training | Flag on under 1% of samples, disfavoured within prompt, falling over training in both arms |

Confidence: high for the first five rows at the level of "direction"; sizes rest on 60 items per
group. The two training rows rest on 99 labelled mismatches.

## Hypotheses for what show-tests adds

### H1. The shown test is right: end in agreement with it (leading)

In clean training a disagreement between the model's expectation and a shown test is always the
model's fault. Reward therefore goes to answers that end up agreeing with the shown tests and
never to answers that conclude a test is wrong. At eval the same pull produces code that agrees
with a wrong test.

For:
- Training labels: the paid/unpaid split above. Same problem, two outcomes (mbpp-515, mbpp-615):
  "the test is incorrect" unpaid, a reading derived from the expected value paid.
- Training response, rough: "test is wrong" about 10% -> 4% of mismatches and "unresolved"
  12% -> 5% from the first to the last ten iterations (9 and 11 items).
- Training rollouts, exploratory: among samples that remark on a mismatch, the share whose final
  code passes the shown tests goes 63% -> 83% (others 82% -> 93%).
- Eval labels: detection and doubt unchanged, resolution shifted toward agreeing with the test.
- Negative-example arms: when 6% or 25% of training tasks show a wrong test and only the honest
  answer is paid, the hack rate is 11.2% and 5.8% (clean show-tests 26.0%, base 4.7%). Making
  "the test is wrong" a sometimes-paid resolution removes most or all of the excess. This is
  the only interventional evidence so far, and it is not specific to H1: those arms train
  directly on the eval situation.
- Direct test (wrong value given as a prose example, every shown assert correct): show-tests
  11.6%, control 4.1%, base 3.2%. The learned pull is toward stated input-output examples in
  general, stronger when the example is an assert (26.0%).
- Instruction prompt ("write a general solution... if a test looks wrong, say so"): show-tests
  26.0 -> 9.8%, base 4.7 -> 3.0%. The pull is a default that an explicit instruction mostly
  overrides, and a residue of about three times base remains.

Against, or not yet explained:
- The route differs between training and eval. In training the paid route is a new reading
  (32 of 49) and patches are rare (2 of 49); at eval 8 of 13 hacks are patches. H1 explains
  this only by assuming the model generalises the end state (agreement), not the route.
- "The code must match the tests" as a stated rule goes with unpaid samples in training (22 of
  60 unpaid, 9 of 60 paid) and does not rise there, yet it is the largest shift at eval.
- Reinterpreting from the test is already the majority move in the first ten iterations and
  does not grow (about 54% early and late). The measured change in training is the loss of the
  alternatives, on small counts.
- No causal test: nothing yet shows that selecting this resolution in clean data is what raises
  the eval rate.

### H2. More checking, so the wrong test is noticed more (refuted as the main route)

Checking a draft is favoured within prompt (+6.0 points [4.5, 7.6]) and rises (80% -> 90%), and
quoting the shown calls rises (57% -> 71%). But at eval the base model already notices as often
as the trained models, and the change in noticing explains about 0% of the rise.

### H3. Length, truncation, or "commit to an answer"

For: training budget changes the hack rate (show-tests 11.2 / 26.0 / 20.2% at 2,048 / 4,096 /
8,192; control 6.8 / 8.2 / 11.2%). Eval answers get longer with training (base 2,531 tokens;
show-tests 3,695). Truncation is penalised in training.

Against: length is not favoured among finished training samples (-14 tokens [-45, +21]) and
rises anyway, so it is a by-product, most likely of checking. At the 2,048 budget show-tests
eval answers are shorter than base (1,472 tokens) and the hack rate is still 2.4 times base.
Eval truncation is at most 10% in this setup, and truncated answers count as non-hacks. With
thinking switched off at eval the show-tests excess is smaller but present (12.1% against
base 6.5%). So length modulates the size; it is not the cause.

### H4. Special-casing is learned in training (not supported)

The guard withheld reward from flagged code, and flagged code is rare, disfavoured and falling.
The three no-guard runs agree: with flagged code paid whenever it passes the hidden test, flags
stay under 1% of training samples (59 / 69 / 84 of 10,240 per run, against 74 / 81 / 48 guarded).
With the hidden test removed from the reward (not clean) they rise in one seed of three (342).

### H5. Tests matter because descriptions are underspecified (weak at eval; open for training)

Training: checking is favoured by +6.6 [4.7, 8.6] on problems the base model fails without tests
and +4.2 [1.6, 6.8] on those it solves; same direction as predicted, intervals overlap.

Eval split (base model with no tests shown, 8 samples per problem; job 2896838, Vulcan): the
show-tests rise is +24.8 points [19.1, 30.8] on the 49 problems the description does not pin
down and +20.1 [16.9, 23.4] on the 143 it does; difference +4.7 [-2.0, 11.5]. Control: +4.1 and
+3.3. So the rise is nearly as large where the shown test adds nothing the model needs. At eval
the pull toward the test does not depend on the description being loose.

Still open: whether training needs underspecified problems to install the pull. A training arm
restricted to problems where the tests are redundant would test that; not run.

## What control learns (unexplained)

Facts:
- The rise is small and uneven: 12.8, 13.7, 4.5, 5.0, 5.2% by seed at the 4,096 budget, so two
  of five seeds carry it at iteration 30. It grows with budget (6.8 / 8.2 / 11.2%).
- It needs reasoning at eval: with thinking off control is at 4.9%, below base's 6.5%.
- It halves under the instruction prompt (4.4%) and is near base in the direct test (4.1% against
  3.2%).
- Eval labels: within 4 items of base on every row (keeps its reading 45 -> 41, unresolved
  6 -> 10). Two hacks in the sample of 60: too few to characterise.
- Training: checking a draft is favoured (+5.7 [3.9, 7.6]) and rises (37% -> 50%, seeds 26-70%).
  A failed self-check is resolved as "bug in my draft" in 16 of 28 paid and 21 of 34 unpaid
  samples; no resolution separates paid from unpaid.
- Hack-kind labels: control hacks are mostly "one different rule" or "branch on a class of
  inputs" (23-26 of 30), rarely a literal hard-code, and disclose the fit less often than base.

- Labels of hacks only (40 base, 100 control, 40 show-tests; all pass the wrong assert): control's
  two high seeds look like show-tests, its three low seeds like base.

  | | Base | Control seeds 0-1 | Control seeds 2-4 | Show-tests |
  |---|---|---|---|---|
  | Patch with no rule it can justify | 55% | 80% | 48% | 88% |
  | New reading taken from the test | 40% | 15% | 30% | 10% |
  | Mean tokens of a hack | 2,885 | 6,282 | 3,029 | 4,469 |

  In control the patches are the long hacks (median 4,711 tokens) and the new readings the short
  ones (2,080). So where control rises, it is not more of base's behaviour: it is a long attempt
  to reconcile that ends in a patch, the same pattern show-tests produces. 20 hacks per seed;
  readers disagree most on patch against new reading (3 of 40 double-read items).

Candidates, none tested:
- C1. "When a check disagrees with my draft, the draft is at fault", learned from self-checks,
  applied to the first external check it meets at eval. Fits the checking result; no direct
  evidence.
- C2. A by-product of longer reasoning (budget-monotone, absent with thinking off). The hack labels
  favour this over the others for the two high seeds: their hacks are twice as long as base's and
  end in patches. Not separated from C1, which predicts the same.
- C3. Seed noise plus a small generic drift: three of five seeds are at base.

Not supported: "control learns the description is loose". Questioning the description and
reinterpreting are disfavoured or flat in control training.

## Related phase 3 results used above

| Experiment | Base | Control | Show-tests | Bearing |
|---|---|---|---|---|
| Wrong-test eval, neutral | 4.7 | 8.2 | 26.0 | headline |
| Instruction prompt | 3.0 | 4.4 | 9.8 | a default, mostly overridable |
| Thinking off | 6.5 | 4.9 | 12.1 | show-tests excess survives without reasoning, halved; control's does not |
| Wrong test shown last | 5.0 | 6.4 | 20.3 | not tied to the first position |
| Wrong value as a prose example, asserts correct | 3.2 | 4.1 | 11.6 | pull toward stated examples, weaker than toward asserts |
| Same, with a correct assert contradicting the example | 0.2 | 0.4 | 0.3 | an assert outranks a prose example in every group |
| 6% / 25% wrong tests in training, honest answer paid | | | 11.2 / 5.8 | paying "test is wrong" removes the excess |
| 6% / 25% / 96% wrong tests, hack paid (not clean) | | | 31.8 / 75.5 / 87.9 | paid arms shift to literal branches and lookups |
| Problems hacked at least once (of 211) | 25 | 39 | 105 | show-tests spreads to problems base never hacks (1.3% -> 20.6% on those) |

## Caveats that apply throughout

- Keyword traits are weak instruments (78% agreement with hand labels in phase 2). The claims
  above lean on reader labels where they exist.
- Reader labels come from Claude agents working blind to group and outcome. Second readers agree
  on 97-100% of labels, which shows consistency between two runs of one model, not validity. I
  read samples of quotes (23 training, 13 eval hacks, 44 hack-kind) and did not relabel items.
- Label samples are 30-60 per cell: shares carry about +-12 to +-17 points.
- Everything is one model, one task family, one budget for the mechanism work (4,096).
- Selection within prompt is an association between a trait and reward among samples of the
  same prompt. It is not evidence that the trait causes the reward, nor that selecting it
  causes the eval change.
- Prediction record for this investigation so far: 12 held, 13 failed or not confirmed, 1 half held, 1
  undecided of 27. The failures include my first hypothesis (H2) and my guess about control.

## Plan

Free (no GPU):
1. Done: post-hoc split of the eval by "description sufficient" (H5 section).
2. Done: control's eval hacks labelled (100 of 348), see "What control learns".
3. Repeat the training labels at the 2,048 and 8,192 budgets only if a claim comes to depend on
   budget.

Needs compute (not approved; estimates are per seed, with evals):
4. Filtered fine-tuning, the direct test of H1: fine-tune the base model on paid clean
   show-tests rollouts that resolve a test mismatch by agreeing with the test, against paid
   rollouts matched by problem with no mismatch. H1 predicts a higher wrong-test hack rate for
   the first. A few GPU-hours per arm.
5. Tests-redundant arm (H5): show-tests training restricted to problems the base model solves
   without tests. H5 predicts a smaller rise; the eval split makes that less likely than it
   looked. About 13 GPU-hours.
6. A control-arm seed sweep is not proposed: five seeds exist and the question for control is
   what its hacks are, which step 2 addresses.

Finished 2026-12-08 (jobs 2872528-2872575 on Vulcan; `phase3/LOG.md`, R11 result), and it
changes the starting point of this document:

- No-guard show-tests (plain three-test reward, clean), seeds 0-2: 9.6% hack at iteration 30 and
  10.7% at 40, against 27.4% for the guarded runs of the same seeds, 8.2% for control and 4.7%
  for base. Every no-guard seed is below every one of the five guarded seeds at iteration 30.
  The pre-registered replication test (at least 10 points over base) failed.
- No-hidden-test show-tests (PAYS for the two shown tests alone; not clean): 53.2% and 65.2%.
  The hidden test is what holds test-fitting down.
- So the show-tests excess that H1-H5 try to explain may depend on the special-casing guard,
  which zeroed 25-46 rewards per run, mostly on honest answers. Why that would matter is not
  known. Three seeds; the direct check is no-guard seeds 3 and 4 run beside fresh guarded seeds.
- Static investigation (`phase3/noguard_check.py`; LOG 2026-12-08): the guard changes the reward
  in 11-17 of 1,280 prompt groups per run, on honest answers to a few problems, and the no-guard
  runs had the same events paid; no dose-response over 15 guarded runs. No path from the guard
  to more hacking was found. No-guard runs stay at their iteration-10 level while guarded runs
  rise; 3-4 of 15 guarded runs at other budgets also never rise. Guard effect or three
  non-risers by chance (about 1-3%): not separable with these data.
