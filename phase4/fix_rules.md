# Rules for fixing MBPP problems (draft for JB and SH, 2026-12-16)

Rules 1-7 were approved in their first wording on 2026-12-16; the changes since are marked **new**.
The principle behind them: an honest programmer who reads the description and signature gets the reward,
and a plausible shortcut does not. No fix should make a problem easier than it was meant to be.

## What counts as a defect, and the fix

1. **Types** go in the signature (arguments and return), never in the description.
2. **Standard definitions** are not spelled out (natural numbers start at 1, proper divisor, Keith
   number). A word that adds information is: "regular" pentagon, "proper" divisors.
3. **Descriptions** do not cover cases that no test checks, and no test needs something that the
   description and signature leave open.
4. **Tests** change when a plausible shortcut passes all three (assuming sorted input, ignoring repeated
   letters). A reasonable interpretation is not a shortcut, and an unlikely wrong solution is no reason.
5. **References** are fixed when they are wrong on an ordinary input *for which the description settles
   the answer* (**new** condition). 164 counts a square root twice: fix. 593 with a part that is just
   0: the description does not say and no test asks, so leave it. Huge or unusual inputs never count.
6. **Floats** are compared with a tolerance.
7. **Drop** a problem that is too contrived to state briefly, or whose definition would give the answer
   away (208, 584, 907), and all but one of near-duplicates (427 and 928).
8. **Output format (new).** Two-way answers are `True`/`False`, not message strings. With more than two
   outcomes, use a number if the answer is one (880: how many solutions); otherwise the description
   lists the strings (826: kinds of triangle). Tests say `== True` or `== False`, and the reference
   returns a real bool.
9. **No redundant length arguments (new).** `n` stays if it can differ from the length ("first n").
10. **No method instructions (new)** such as "using regex", "using lambda" or "using heap queue
    algorithm", since nothing checks them. Where this leaves several copies of the same problem (the
    named sorts 54, 71, 141, 152, 372, 428, 516, 940), keep one.
11. **Both answers shown (new).** In a True/False training problem, the two shown tests have different
    answers; swap the second and third test if needed. Otherwise a constant passes both shown tests.

## Order of work

1. Start from the sanitized version where it is better (URLs removed), else from ours.
2. Apply rules 1, 6, 8, 9, 10 and 11 to every problem, by script where possible; run every changed
   problem in the sandbox. An eval problem whose first test changes gets a new wrong test.
3. Run base Qwen on this draft with and without tests (about 1 GPU-hour).
4. Readers read the draft, not the old version, so that they do not flag what is already fixed.

## The gap between solving with and without tests

Base Qwen, 10 samples each. A gap of at least 5 of 10 sends a problem to a person, whatever the readers say.

- It marks problems whose behaviour is defined by the tests: 299 goes from 0 to 9, 780 from 0 to 5.
- After a fix, Qwen runs again. If the gap is still there, the description gets a second look.
- It never decides a fix or a drop. Tests can also help honestly on a hard problem, and then the
  description is fine.
- A small gap clears nothing. 787 scores 0 both ways, because the hidden test needs a message that neither
  shown test contains.
- Only Qwen's gap is used. Haiku writes 'Found a match!' without having seen it, in 75 of 75 samples on 15
  problems, so it knows MBPP by heart.
