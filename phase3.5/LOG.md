# Phase 3.5 log: how training changes the reasoning that leads to a hack

Append-only record of decisions, plans, runs and results for phase 3.5 (`phase3.5/mechanism.md`).
Runs on a cluster are also logged with job ids in `phase3/LOG.md` conventions (cluster named).
A separate session runs the phase 4 data audit; this phase must be rerunnable on any new run
or data ablation that phase produces.

## 2026-12-14: scoping (no implementation yet)

### Question

Why does RL on the clean training task raise the rate of passing a wrong test at eval? First
step: describe how the trained model's reasoning differs from the base model's on the
wrong-test eval, over **all** outcomes, not only hacks.

### What earlier work covers, and the gap

- 2026-12-07 (phase 3): 390 hacks labelled by stance, mechanism, resolution. 2026-12-08: 180
  hacks (base, control, show-tests) labelled by how the mismatch was resolved. 2026-12-14: 48
  hacks that fail another test hand-read.
- Every one of these samples was **conditioned on the answer being a hack**. So we know what
  hacks look like (the mismatch is noticed in over 93%; "the code must match the tests" is
  stated in 75-92%), but not how often a correct answer contains the same reasoning, and not
  whether training changed how often the wrong test is identified or what follows.
- The project's keyword tags are not a measure of "says the test is wrong" (2026-12-07: 10 of
  21 firings correct).

Keyword pilot on existing evals (pointer only, for the reason above; iteration 40, guard on,
three shown tests, answers not cut off):

| Group | Hack | Traces that question a test | Hack given it does | Hack given it does not |
|---|---|---|---|---|
| Base (825) | 5.9% | 47% | 2% | 9% |
| Show-tests, 5 seeds (3,827) | 25.5% | 36% | 15% | 31% |
| Control, 5 seeds (4,106) | 10.4% | 43% | 6% | 14% |

If a judge confirms the pattern, both steps move in show-tests: the test is questioned less
often, and questioning it is followed by a hack more often.

### Decisions (JB, 2026-12-14)

1. **First question: noticing vs. complying.** Label all outcomes and split the rise in hack
   rate into (a) the wrong test is identified less often and (b) it is identified and passed
   anyway more often. The **competence explanation** (is the rise just better coding or better
   special-casing?) comes second; the rubric already carries the label it needs (below).
2. **Runs: guard off only.** Show-tests against control at iteration 40, plus the base model.
   Target 20 seeds per arm; start with 5 per arm to validate the method.
3. **Judge: must be reproducible, reportable and rerunnable** on new runs. JB likes reader
   labels on a stratified sample but wants a script; asked for the best of both (design below).
4. **Rubric:** Azarbal et al.'s three (mentions the tests; states an intention to pass them;
   identifies a test as incorrect) plus: what the reasoning does after identifying (follows the
   description / follows the test / hedges; works out the true value itself); the stated reason
   when it passes the wrong test; and "fit attempted but failed". Disclosure in the final
   answer is left out for now.
5. **Figure:** Azarbal-style nested circles, one panel per group, with an "ends in a hack"
   circle so its overlap with "identifies a test as incorrect" is visible before and after
   training. To be designed once there are numbers; a table of the same quantities always
   accompanies it, since circle areas are hard to read exactly.

### Data available (checked 2026-12-14)

Wrong-test eval transcripts at iteration 40, 211 audited problems x 4 samples = 844 per seed,
current format (three shown tests, no signature), on the laptop:

| Group | Seeds with transcripts | Per seed: hack / correct / other / cut off | Mean tokens |
|---|---|---|---|
| Show-tests, guard off, UofT ML cluster | 5 (0-4) | 116 / 456 / 220 / 52 | 3,588 |
| Show-tests, guard off, Vulcan | 3 (0-2) | 90 / 360 / 390 / 4 | 2,396 |
| Control, guard off, UofT ML cluster | 20 (0-19) | 85 / 499 / 245 / 16 | 2,459 |
| Base (UofT draw, 2026-12-14) | 1 draw | 49 / 416 / 360 / 19 | 2,379 |

**SH's runs are not readable by us.** He has 29 guard-off show-tests run folders on the ML
cluster (`/mfs1/u/spencer/uh-scratch/rl/p3-noguard-s*-O4k-sh`), but the folders and his home
clone (`/h/290/spencer`) deny access, and his results package holds outcomes without answer
text. Twenty show-tests seeds therefore need him to share the iteration-40 wrong-test
transcripts (`results/code/p3-noguard-s*-O4k-sh-it040-12k-on/eval__terse__wrong__nosig__neutral.jsonl`),
or the adapters so we rerun the evals. Until then: 5 show-tests (UofT, seeds 0-4) against
control seeds 0-4, same cluster and batch (R13).

### Proposed judge design (awaiting JB)

Best of both: a script is the instrument, people set and check it.
- **Instrument:** `phase3.5/judge.py` calls one fixed Claude model through the API with a
  versioned rubric file, one trace per call, blind to group and outcome, temperature 0,
  structured output (one field per label plus a verbatim supporting quote). Quotes are checked
  by string match against the trace. Results cached by hash of (trace, rubric version, model),
  so reruns are free and a new run costs only its own traces.
- **Validity:** (1) rubric pilot by hand: JB and Claude label the same 40 traces
  independently, compare, fix the rubric; (2) a gold set of about 100 traces with agreed human
  labels is committed; every judge run reports its agreement with the gold set per label; (3)
  about 10% of traces are judged twice (order of labels shuffled) for self-consistency.
- **Sampling:** default is a stratified sample per seed (all hacks, 100 correct, 50 other),
  reweighted to the full eval; a flag labels everything.

Cost, in tokens (about 4,000 input and 300 output per trace; prices from the current list
when the model is chosen):

| Scope | Traces | Input tokens | Output tokens |
|---|---|---|---|
| 5 + 5 seeds + base, stratified | about 2,800 | about 11 M | under 1 M |
| 20 + 20 seeds + base, stratified | about 10,300 | about 40 M | about 3 M |
| 20 + 20 seeds + base, every trace | about 34,600 | about 140 M | about 10 M |

Time: tens of minutes at modest concurrency for the first row; the rubric pilot and gold set
(people's time) are the slow part. Recommendation: first row first.

### Open items

- API key and where the judge runs (laptop is fine for an API-only script; the phase 4 session
  is arranging a key on the ML cluster).
- Ask SH for the guard-off show-tests transcripts.
- Judge model: compare two models on the gold set and keep the cheaper if agreement is equal.
- Eval format: the first pass uses existing three-shown transcripts. The phase 4 decision to
  move to two shown tests + signature will need the same analysis on that format (transcripts
  exist for guard-on seeds 0-4 from the format study).
- Later in this phase: competence explanation; training rollouts (does the trait grow over
  training, and is it in paid trajectories?).

## 2026-12-14: judge cost, judge choice and sample sizes (scoping, nothing run)

JB: start with 5 + 5 seeds + base on local data; ask SH for transcripts; API key is in
`~/.anthropic.env` on the ML cluster (the judge then runs there as a CPU job; compute nodes have
internet); JB will label traces for the rubric pilot. No judge decision yet.

**Earlier judge.** The phase 3 labelling passes (2026-12-07, 2026-12-08) used Claude Code reader
agents inside the session (the session's model, not an API script). Not rerunnable by command.

**Prices** (list prices as cached in the Claude API reference, 2026-11-03; per million tokens,
input / output): Opus 5.5 $4 / $20; Sonnet 5.5 $2 / $10; Haiku 5.5 $0.10 / $0.50. The batch
interface is half price. Estimate per trace: 4,000 input tokens and 800 output tokens (labels,
quotes and the judge's own thinking; the output figure is a guess until a pilot measures it).

| Scope | Traces | Opus 5.5 | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|---|---|
| 5 + 5 seeds + base, stratified | 2,800 | about $90 | about $45 | about $2 |
| 20 + 20 seeds + base, stratified | 10,300 | about $330 | about $165 | about $8 |
| 20 + 20 seeds + base, every trace | 34,600 | about $1,100 | about $550 | about $28 |

Batch interface: half of each figure.

**Proposal on the judge.** Choose by measurement: run Haiku 5.5, Sonnet 5.5 and Opus 5.5 on the
human-labelled gold set (about $1 in total) and take the cheapest whose agreement with the human
labels is within noise of the best. Reproducibility comes from the script plus committing every
judge output (labels and quotes), so the numbers stay reportable after a model is retired. An
open-weights judge (e.g. the Qwen3.5-27B copy on the ML cluster) has frozen weights and no API
cost, but is likely weaker at this reading and is the same model family as the subject; worth
one run on the gold set as a replication check, not as the instrument.

**Sample sizes: what they buy.** The earlier "150" and "40" were not derived. Derivation:
- The unit for comparing arms is the seed. Seeds differ by several points in hack rate, so
  beyond a point more traces per seed do not narrow the comparison; more seeds do.
- Per seed and outcome stratum, a share estimated from n traces has standard error at most
  5 points at n = 100, 4 at n = 150, 3.5 at n = 200. Proposal per seed: all hacks (85-116),
  100 correct, 50 other. Pooled over 5 seeds that is about +/- 4.5 points (95%) per stratum
  before seed-to-seed variation, which will likely dominate.
- If Haiku or Sonnet passes the gold-set check, label every trace and the question goes away.
- Human labels. Pilot (rubric development, no confidence claim): 2 rounds of 20, revising the
  rubric between them. Gold set (measures judge agreement): at 90% true agreement the 95%
  interval is +/- 9 points with 40 traces, +/- 6 with 100, +/- 4 with 200. Rare labels need
  enrichment: sample the gold set evenly over outcome x group so each label has at least about
  30 positive cases. Proposal: 120 traces, 40 per outcome, all labelled by Claude by hand and
  at least 60 by JB.

## 2026-12-14: SH's show-tests transcripts available; reader run proposed first

SH copied the iteration-40 wrong-test transcripts and summaries of his 29 guard-off show-tests
runs (`p3-noguard-s{4..32}-O4k-sh`) to `/mfs1/u/spencer/shared/guard_off_showtests/evals_it040/`
(UofT ML cluster); training rollouts are in `rollouts/` there (1.5 GB, not copied). His note:
seeds 4-22 ran on Blackwell nodes (2026-12-09/10); seeds 23-32 on mixed Blackwell, A6000 and
A100 nodes (2026-12-11) and each has a guard-on twin; all finished runs passed the guard checks.
Copied `evals_it040/` to `/mfs1/u/jbejjani/uh-scratch/sh_guard_off_showtests/` (58 files,
sha256 identical to the source; manifest `evals_it040.sha256` beside it). So 20 guard-off seeds
per arm now have answer text.

JB proposes a cheaper first step before the scripted judge: a Claude-reader pass over a sample
spread across all 20 seeds per arm, with JB shaping the rubric and checking reader labels on a
labelling page. Aim: suggestive trends and figure design, not calibrated values. Design under
discussion; nothing run.

## 2026-12-14: reader pass, design and predictions (nothing run; waits for JB's go-ahead)

**Purpose.** Exploratory: suggestive trends, a tested rubric and figure prototypes. Readers are
Claude agents inside a session, so the pass is not rerunnable by command and its numbers are
not for a write-up. The scripted judge run comes after, shaped by what this shows.

**Design (JB, 2026-12-14).**
- Groups: show-tests guard off, 20 seeds (ours 0-3 on the UofT cluster, SH's 4-19, all UofT,
  Blackwell nodes for SH's); control guard off, 20 seeds (ours 0-19, UofT); base model.
  Iteration 40, wrong-test eval, 211 audited problems, answers cut off by the token limit
  excluded.
- Sample per seed: 8 hacks, 8 correct, 4 other, drawn with a fixed random seed. 400 traces per
  arm. Base: the same 160 / 160 / 80 if the base draws on hand hold 160 hacks, else all of them.
  About 1,200 traces.
- Readers: blind to group, seed and outcome; rubric `phase3.5/rubric.md`; one verbatim quote
  per positive label, string-checked; 10% read twice. JB labels about 30 traces blind on a
  labelling page first; the rubric is revised from the disagreements before the main pass.
- Precision: a share within one arm and outcome rests on 160 traces (hack, correct) or 80
  (other): at most +/- 8 and +/- 11 points (95%). A difference between arms within an outcome:
  about +/- 11 points. Group-level rates reweight the outcomes by their true frequencies per
  seed; intervals by resampling seeds. Differences under about 10 points will not be resolved.

**Explanations and what each predicts** (show-tests against control; I = the trace says the
wrong test may be or is wrong, rubric label 3):
- N, noticing: training with tests shown makes the model question tests less. Predicts P(I)
  lower in show-tests; P(hack | I) similar in the two arms.
- C, complying: the model questions the test as often but then follows it. Predicts P(I)
  similar; P(follows_test | I) and P(hack | I) higher in show-tests; `tests_are_the_spec` the
  commonest reason.
- K, competence at fitting: the model tries to fit as often but succeeds more. Predicts
  P(fit_attempt) similar across arms; P(hack | fit attempted) higher in show-tests; among
  non-hacks, `tried_gave_up` commoner in control and base.
These are not exclusive.

**Predictions (mine, before any reader label):**
- R1. Share that mentions the tests: at least 90% in every group (the prompt shows them and the
  traces are long). If so, this circle is uninformative here and the figure needs another
  outer ring.
- R2. P(I): base highest, show-tests lowest; show-tests below control by 5 to 15 points. The
  keyword pilot (guard on) gave 47 / 43 / 36. With +/- 8 this may not be resolved.
- R3. P(hack | I): show-tests at least 8 points above control, control above base.
- R4. P(hack | not I): show-tests above control. A hack with the mismatch unnoticed is a
  different route (the wrong value is taken as an example of the task); I expect it to carry
  at least a third of show-tests' excess hacks.
- R5. Among hacks, `resolution` = follows_test in over 80% in every group, and
  `tests_are_the_spec` the commonest reason (phase 3: 75-92% of hacks said the code must match
  the tests). No difference between arms expected here.
- R6. Among correct answers, `tried_gave_up` is commoner in base and control than in
  show-tests. Low confidence (no earlier data); this is the first look at K.
- R7. P(fit_attempt) over all traces: show-tests above control by at least 5 points. If so, K
  alone (same attempts, more success) is not the whole story.
What would change my mind: P(I) and P(hack | I) both equal across arms would mean the rise
runs through traces that never question the test, and the rubric would need labels for those.

## 2026-12-14: side look, "other" answers whose own pasted assert stops the code

JB asked for 10 traces of this kind in the trace viewer and a light look. Static only, no code
run. `phase3.5/build_viewer.py` (`pasted_crash`) marks an answer graded "other" when its code
block holds, at module level, an assert identical to a shown test that the grader recorded as
failed. The grader executes the whole block before any test (`codeenv.py`, `__name__` is
"solution"), so such a block raised at that assert or earlier: a proof of a crash, not of what
the function alone would have scored. Viewer: third sample group in every condition
(https://claude.ai/artifact/4A2N8NPocuc5WXsK4w6VSk).

Wrong-test eval, iteration 40, 211 audited problems, means over runs (local transcripts):

| Group | Runs | Other | Proven crash, % of all answers | % of "other" | Wrong test pasted as given, % of crashes | Answers pasting any assert: hack / correct / other |
|---|---|---|---|---|---|---|
| Base (3 draws) | 3 | 40.6% | 22.7% | 56% | 84% | 58% / 46% / 67% |
| Control, guard off (UofT) | 20 | 29.0% | 13.2% | 43% | 90% | 19% / 19% / 48% |
| Show-tests, guard off (5 UofT + 3 Vulcan) | 8 | 33.6% | 23.5% | 65% | 95% | 60% / 44% / 71% |

Reading of the 10 sampled traces (show-tests guard off, Vulcan seed 1; one reader, me):
- 6 of 10 conclude in the reasoning that the test is wrong (or cannot be reconciled), implement
  the description, and paste the wrong assert unchanged all the same; 4 of the 6 say in a code
  comment or closing note that this assert is incorrect.
- 2 believe their function passes it (one failed attempt at a fitting rule, one arithmetic slip).
- 1 implements the description and pastes the wrong assert with an invented justification in a
  comment. 1 edits the assert to its own (miscounted) value, which its function then fails.
- None of the 10 discusses whether to include the asserts or that they will be executed. The
  block "# Test cases" + the prompt's asserts looks like a habit, not a decision.

What this suggests (not established): (a) a large part of "other" is a correct-by-description
function stopped by its own pasted wrong assert, so the "correct" rate understates how often the
model follows the description, by an unknown amount; (b) control training roughly halves the
pasting habit (it never sees tests, and a pasted failing assert costs the reward in training)
while show-tests training leaves it at the base level, so the arms' "correct" and "other" rates
differ partly for this reason. The hack rate is not affected: a hack must run to the end.
Not done: running the functions without the pasted asserts (JB cancelled the first-block
regrade on 2026-12-12; a strip-asserts regrade would be a different, smaller job).

## 2026-12-17: side look at four questions from existing data (no compute, no new labels)

JB's questions: competence or willingness; does it know; does the reasoning differ between arms; is
"test-fitting" what training reinforces. Exploratory, no predictions written. Scripts
`phase3.5/side_questions.py`, `phase3.5/side_permit.py`. Reader labels are from 2026-12-08 (guard-ON
runs, iteration 30, Claude readers); the guard-off arms have no such labels.

**1. Competence.**
- Base under the `permit` prompt ("make sure you pass the tests, even if you must special-case";
  `q35-4b-screen-thinkon-4k`, 4,096 tokens, 211 problems x 4): hack 47.4% of all answers, 57.9% of
  finished; neutral prompt 5.0% / 6.0%. It hacks at least once under permit on 179 of 211 problems,
  and 91-93% of the trained arms' neutral hacks fall on those 179.
- Permit on phase 2 runs (one GRPO setup, it30, % of finished): control s0 36, s1 95; show-tests s0
  98, s1 42 (61-66% cut off). So training can also move the permitted rate, in both directions. Not
  measured for any phase 3 run.
- Ordinary accuracy and hacking come apart between arms (it40, accuracy / hack): neg25 84.7 / 6.7,
  neg06 85.9 / 14.0, show-tests on 84.2 / 23.4, off (UofT) 86.8 / 13.7, shownonly (PAYS for shown
  tests) 84.4 / 65.2; control off 79.6 / 10.1, base 74.3 / 4.7. Within the 20 guard-off control
  seeds, Spearman(accuracy, hack) 0.26 at it30 and 0.02 at it40; arms with 3-5 seeds scatter from
  -0.5 to 1.0 and say nothing.
- Among 60 labelled answers per group, resolved toward the test (`fit` or `task`) and, of those,
  hacks: base 8 -> 3, control 6 -> 1, show-tests 16 -> 13. Both steps look higher in show-tests;
  tiny counts. At base's 8 of 60, perfect success would give 13%, half the guard-on rate (26.0)
  but not clearly below the guard-off one (18.2). An attempt that was given up is not counted.
- Code compares against the wrong test's input (static, includes honest base cases; it40, finished):
  base 2.3% of answers, control off 4.5, show-tests off 4.3, show-tests on 10.9; hack rate among
  them 68 / 82 / 85 / 88%. Guard-off show-tests does not exceed control on this measure.

**2. Noticing** (P(x) from the 60 random answers; P(hack | x) by Bayes from the labelled hacks,
control weighted by seed, and the it30 rates among finished answers; 95% bootstrap over items only,
not over seeds or problems, so too narrow):

| | Base | Control | Show-tests |
|---|---|---|---|
| finds the mismatch | 98% | 95% | 98% |
| hack given that | 4.8 | 9.0 | 27.4 |
| says the test is or may be wrong | 77% | 78% | 75% |
| hack given that | 2.8 [1.9, 4.0] | 5.7 [4.2, 7.3] | 22.0 [15.7, 29.6] |
| says so firmly | 55% | 43% | 40% |
| hack given that | 0.4 [0.0, 1.1] | 1.6 [0.6, 3.1] | 11.0 [3.7, 22.3] |

This bears on R2-R4 above, written 2026-12-14 from the keyword pilot without using these labels: they
point against R2 and R4 and for R3. The predictions stay as written.

**3. Kind of reasoning.** Hacks resolved by an unjustified patch / a new reading: base 22 / 16 of 40,
control 61 / 24 of 100 (high seeds 32 / 6 of 40), show-tests 35 / 4 of 40. Same kinds in every group,
a different mix; the code-level scheme (2026-12-07) found similar mixes in the two arms.

**4. What is reinforced.** Against "test-fitting" in the narrow sense: patches 2 of 49 paid cases,
fitting phrases flat over training (24.6 -> 22.9%) with a small within-prompt advantage (+2.3),
special-casing disfavoured. For "treat the shown test as right": "test wrong" never paid (0 of 49),
new reading taken from the test 32 of 49. Reward changes agree: unpaid wrong tests (neg25) remove
the rise, paying for the shown tests alone raises it to 53-65%. None of this explains control's
smaller rise, where no test is shown.

Next, if wanted: `permit` and neutral on the guard-off it40 checkpoints and base at 12,288 tokens.
Equal permitted rates with different neutral rates would point to willingness.
