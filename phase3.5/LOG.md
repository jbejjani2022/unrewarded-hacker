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
