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
