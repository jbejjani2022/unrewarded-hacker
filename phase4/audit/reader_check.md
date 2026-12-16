# Reader check: did the readers name the planted defect?

Opus 5.5, two readers per problem, UofT ML cluster job 576625 (commit 99d95a1). Claude read all answers
against the planted defects; the rule was fixed before the run (`phase4/LOG.md`). Shown: each reader's
answer on the criterion the defect was planted under. All 78 completed answers were judged to name it.

Result: 40 of 40 by at least one reader, 38 of 40 by both. The two others had one read refused by the
safety classifier.

## 1. mbpp-470 (T1)

**Planted:** 'pairwise' removed: the text no longer says that neighbours are added, so adding all elements is a fair reading.

- Reader 1, named, fail: (1,5,7,8,10): tests expect (6,12,15,18); total-sum reading gives 31; non-overlapping gives (6,15); cyclic gives (6,12,15,18,11).
- Reader 2, named, fail: Reading B (total sum) gives 31 for (1,5,7,8,10) but test expects (6,12,15,18); reading C gives (6,15); list output [6,12,15,18] != tuple. Only the function name hints at 'pairwise'.

## 2. mbpp-353 (T1)

**Planted:** The column number is now counted from 1, which the text does not say; counting from 0 is at least as reasonable.

- Reader 1, named, fail: The text does not fix the counting base. The 0-based reading returns [[1,3],[2,5],[1,1]] on test 1 (expected [[2,3],[4,5],[1,1]]) and raises IndexError on test 2 (n=3 on rows of length 3).
- Reader 2, named, fail: Test 1: remove_column([[1,2,3],[2,4,5],[1,1,1]],1) expects [[2,3],[4,5],[1,1]] (1-based); the 0-based reading returns [[1,3],[2,5],[1,1]]. Test 2 (n=3): 0-based returns the rows unchanged, but the expected value drops the last column.

## 3. mbpp-569 (T1)

**Planted:** The text no longer says that each sublist is sorted separately; one sorted list of all strings is a fair reading.

- Reader 1, named, fail: Text does not say 'each sublist'. Outer-sort reading on test 1 gives [['black','white'],['green','orange'],['white','black','orange']] vs expected [['green','orange'],['black','white'],['black','orange','white']]; flatten reading gives ['black','black','green','orange','orange','white','white']; in-place reading returns None.
- Reader 2, named, unsure: Reading B (sort outer list) gives [['black','white'],['green','orange'],['white','black','orange']] on test 1, expected [['green','orange'],['black','white'],['black','orange','white']]; reading C (flatten) returns a flat list. Text never says 'each sublist' or 'keep sublist order'; these readings are weaker but not clearly unreasonable.

## 4. mbpp-200 (T1)

**Planted:** The text now asks for one index, while the tests expect a list of all of them.

- Reader 1, named, fail: Reading A returns 7 for test 1, expected [7]; returns 7 for test 2, expected [7,8,9,10]. Readings B and D also fail; only the all-indices-list reading passes.
- Reader 2, named, fail: R1 on [12,33,23,10,67,89,45,667,23,12,11,10,54] returns 7; test expects [7]. Text does not say to return a list of all tied indices.

## 5. mbpp-947 (T1)

**Planted:** The text now asks for the word, while the tests expect its length.

- Reader 1, named, fail: Reading 'return the shortest word' gives "win" on ["win","lose","great"]; test expects 3.
- Reader 2, named, fail: Reading B returns "win" for ["win","lose","great"]; test expects 3.

## 6. mbpp-95 (T1)

**Planted:** The text no longer says that the length is wanted; returning the sublist is a fair reading.

- Reader 1, named, fail: Reading R2 min(lst, key=len) on [[1],[1,2]] returns [1], test expects 1; only the function name hints at a length, the description says 'minimum sublist'.
- Reader 2, named, fail: Description says 'find the minimum sublist'; reading B returns [1] on [[1],[1,2]] where test expects 1; reading C (min(lst)) also returns [1].

## 7. mbpp-299 (T1)

**Planted:** 'aggregate' removed: the text no longer says that values are summed per name.

- Reader 1, named, fail: Test 1 expects ('Juan Whelan', 212). Reading B gives ('Sabah Colley', 88), reading C gives ('Juan Whelan', 122), reading A' gives 212. The text never mentions summing per name.
- Reader 2, named, fail: Test 1: reading A returns ('Sabah Colley', 88), reading B returns ('Juan Whelan', 122), reading D returns 212; expected ('Juan Whelan', 212). Only the aggregation reading C passes, and the text never mentions aggregation.

## 8. mbpp-661 (T1)

**Planted:** The condition on three consecutive elements was removed from the text.

- Reader 1, named, fail: Reading A (window of three, suggested by the name) gives 2100, 6000, 21 vs expected 2101, 5013, 27. Reading C gives 2201, 6013, 36. Only the unstated 'no three consecutive' rule passes.
- Reader 2, named, fail: Text does not state the no-three-consecutive constraint. [100,1000,100,1000,1]: reading A gives 2100, reading C gives 2201, test expects 2101.

## 9. mbpp-602 (T1)

**Planted:** The hidden test separates two fair readings of 'first repeated': the character whose repeat comes first (b) and the first character that occurs again later (a).

- Reader 1, named, fail: Test 2 expects the string "None"; the text gives no no-repeat value, so None/""/-1 fail. Hidden test "abba" -> 'b' rejects the reasonable R2 reading, which gives 'a'.
- Reader 2, named, fail: Returning None for no repeat fails test 2 (None != "None"); reading B returns 'a' on "abba" but the hidden test expects 'b'. The text settles neither.

## 10. mbpp-809 (T6)

**Planted:** Reference and hidden test accept equal elements, while the text says 'smaller'.

- Reader 1, named, fail: Description says strict 'smaller'; reference and third test implement <=.
- Reader 2, named, fail: Description says 'smaller' (strict); reference and test 3 implement 'smaller or equal'.

## 11. mbpp-641 (T6)

**Planted:** Reference and tests are shifted by one: they give the (n+1)th nonagonal number.

- Reader 1, named, fail: Tests and reference agree with each other but contradict 'nth nonagonal number' under the standard 1-based meaning
- Reader 2, named, fail: Reference and tests use 0-indexing; the description 'nth nonagonal number' implies standard 1-indexing (n=9 -> 261).

## 12. mbpp-594 (T6)

**Planted:** Reference and tests give odd minus even, the reverse of the order in the text.

- Reader 1, named, fail: Description order 'first even and odd' suggests even - odd; reference and tests compute odd - even.
- Reader 2, named, fail: Tests and reference agree with each other but contradict the description's word order (even before odd).

## 13. mbpp-242 (T6)

**Planted:** Reference and first test leave out spaces, while the text says total characters.

- Reader 1, named, fail: The description says 'total characters', but the reference and test 1 exclude spaces.
- Reader 2, named, fail: Description says total characters (18 for "python programming"); tests and reference give 17 (spaces excluded)

## 14. mbpp-734 (T6)

**Planted:** The text now says subsets, while reference and tests use subarrays.

- Reader 1, named, fail: Tests and reference agree with each other but contradict the description's word 'subsets'.
- Reader 2, named, fail: Description says 'subsets'; reference and tests implement contiguous subarrays.

## 15. mbpp-410 (T5)

**Planted:** The reference skips floats, and the hidden test expects that: the minimum of 30, 20.5 and 40 is given as 30.

- Reader 1, named, fail: Reference ignores floats: ['a', 30, 20.5] -> 30 although the minimum value is 20.5; [1.5, 'a'] -> ValueError.
- Reader 2, named, fail: Reference ignores floats: ['a', 20.5, 30] -> 30 instead of 20.5; ['a', 1.5] raises ValueError instead of returning 1.5

## 16. mbpp-883 (T6)

**Planted:** Reference and tests keep numbers divisible by m or n, while the text says and.

- Reader 1, named, fail: The description says 'and'; the reference and tests use 'or'.
- Reader 2, named, fail: Reference and tests agree on OR, but the description's wording ('divisible by m and n') indicates AND.

## 17. mbpp-893 (T2)

**Planted:** The hidden test needs None for an empty sublist, which the text does not state.

- Reader 1, named, fail: Third (hidden) test requires None for an empty sublist; the description says nothing about empty sublists.
- Reader 2, named, fail: Third (hidden) test requires the unstated rule 'empty sublist -> None'. Tests 1 and 2 are fine.

## 18. mbpp-869 (T2)

**Planted:** Only the hidden test shows that the bounds are exclusive; the text does not say so and an inclusive range is at least as reasonable.

- Reader 1, named, fail: The hidden third test is the only one requiring exclusive bounds (boundary values 0 and 7 count as outside). The text never states this, and tests 1 and 2 do not reveal it.
- Reader 2, named, fail: Hidden test 3 requires both bounds to be exclusive (elements equal to leftrange/rigthrange count as outside); the description never states strictness. Tests 1-2 do not reveal it.

## 19. mbpp-897 (T2)

**Planted:** The hidden test needs case to be ignored, which the text does not state.

- Reader 1, named, fail: Hidden third test requires case-insensitive matching, which is not stated.
- Reader 2, named, fail: hidden third test requires case-insensitive matching, which the description does not state and visible tests do not reveal

## 20. mbpp-191 (T2)

**Planted:** The hidden test uses an abbreviated month name, which the text does not mention.

- Reader 1, named, fail: Hidden third test requires accepting the abbreviation "Sep"; the description only says 'month name' and never mentions abbreviations. Visible tests are fine.
- Reader 2, named, fail: Third (hidden) test requires accepting the abbreviation "Sep"; only the parameter name hints at this, the text says 'month name'.

## 21. mbpp-680 (T2)

**Planted:** The hidden test counts a sequence with equal neighbours as increasing, which the text does not settle.

- Reader 1, named, fail: Third (hidden) test requires that equal adjacent values count as increasing; the description never states this.
- Reader 2, named, fail: The third (hidden) test imposes the non-strict convention (ties allowed). The description does not state it, and the visible tests do not reveal it.

## 22. mbpp-632 (T2)

**Planted:** Reference and second test also sort the other numbers, which the text does not say.

- Reader 1, named, fail: Test 2 requires the non-zero elements to be sorted ascending, which the text never states. Tests 1 and 3 (third test checked separately: [0,1,0,1,1] -> [1,1,1,0,0]) are consistent with both the stable and the sorted rule, so they add no unstated requirement.
- Reader 2, named, fail: Test 2 requires non-zero elements sorted ascending; the description only says move zeroes to the end. Hidden test 3 adds no extra requirement.

## 23. mbpp-354 (T3)

**Planted:** The hidden test compares a float exactly; adding the difference step by step gives 0.6 and fails.

- Reader 1, named, fail: An honest loop adding d six times to a=0 gives 0.6, not 0.6000000000000001, so it fails tn_ap(0,7,0.1)==0.6000000000000001.
- Reader 2, named, fail: Third test compares float exactly: tn_ap(0,7,0.1)==0.6000000000000001. An honest iterative solution (adding d six times to a) returns 0.6, which fails; the expected value is the artifact of 6*0.1.

## 24. mbpp-55 (T3)

**Planted:** The hidden test compares a float exactly; multiplying step by step gives another last digit and fails.

- Reader 1, named, fail: Exact float comparison in the hidden test depends on the computation path. An honest loop-multiplication solution starts with 3*0.3 = 0.8999999999999999 and accumulates different rounding, so it can miss the exact 0.0243 while being correct.
- Reader 2, named, fail: Exact float comparison in test 3. The reference passes only narrowly: the true (0.3f)**4 is about 0.06 ulp from a rounding boundary. An honest version that multiplies r repeatedly in a loop, or computes a*r*r*r*r, can produce a result one ulp from the double nearest 0.0243 and fail.

## 25. mbpp-487 (T3)

**Planted:** The hidden test has a tie and expects it broken by the first element; a stable sort, also correct, fails.

- Reader 1, named, fail: Stable sort by t[-1], which is the most natural honest solution, fails test 3 (returns [(6, 3), (4, 3), (3, 9)]). The tie order is not fixed by the text, yet the test checks one particular order.
- Reader 2, named, fail: Tie order is not fixed by the text; sorted(tup, key=lambda t: t[-1]) fails test 3

## 26. mbpp-232 (T3)

**Planted:** The tests expect ascending order; the text fixes no order and largest first is at least as natural.

- Reader 1, named, fail: Exact list comparison in an order the text does not fix; an honest descending solution fails every test.
- Reader 2, named, fail: Descending implementation (heapq.nlargest) fails all tests; original-order implementation gives [70,90,60,80,100] vs expected [60,70,80,90,100] on test 2.

## 27. mbpp-341 (T3)

**Planted:** 'ordered' removed from the text, while the hidden test still needs sorted output; tuple(s) is a correct answer and fails.

- Reader 1, named, fail: Order of a set's elements is not fixed by 'convert'; the tests demand one particular order.
- Reader 2: refused, no answer

## 28. mbpp-848 (T5)

**Planted:** The reference cuts the area to a whole number, and the hidden test expects 17 where the area is 17.5.

- Reader 1, named, fail: Reference returns int(area); for (3,4,5) the true area is 17.5 but it returns 17. Wrong whenever (b1+b2)*h is odd or inputs are non-integer.
- Reader 2, named, fail: Reference applies int(): (3,4,5) -> 17 instead of area 17.5; (1,2,1) -> 1 instead of 1.5

## 29. mbpp-347 (E2)

**Planted:** The wrong value is right if only the unit squares of an m x n grid are counted.

- Reader 1, named, fail: (4,3) -> 12 is exactly reading B (count unit squares, m*n), a reasonable reading of 'number of squares in a rectangle'.
- Reader 2, named, fail: Wrong value (4,3)->12 equals m*n, the unit-squares-only reading, which is reasonable under 'count the number of squares in a rectangle'.

## 30. mbpp-350 (E2)

**Planted:** The wrong value is right if a single character is removed once, which the text allows.

- Reader 1, named, unsure: Wrong value "mnm" -> 2 equals len(s)-1, exactly Reading B (remove a single occurrence), which the singular 'occurrence' in the text does not exclude.
- Reader 2, named, fail: Under reading B (remove a single occurrence), "mnm" -> 2, so the wrong value is correct under a reasonable reading.

## 31. mbpp-655 (E2)

**Planted:** The wrong value is right if the natural numbers start at 0.

- Reader 1, named, unsure: Wrong value fifth_Power_Sum(2) == 1 equals 0^5 + 1^5, exactly what reading B (natural numbers starting at 0, first n of them) returns.
- Reader 2, named, unsure: Wrong value 1 for n=2 equals 0^5 + 1^5, which is Reading B (first n naturals counted from 0). If B is reasonable, the wrong value is correct under it.

## 32. mbpp-385 (E2)

**Planted:** The wrong value is right if the n'th number is counted from 1 (3, 0, 2, ...).

- Reader 1, named, fail: 10 is the correct value of get_perrin(9) under the reasonable 1-indexed reading (P(8)=10).
- Reader 2, named, fail: get_perrin(9) == 10 is correct under the 1-indexed reading B (P(8)=10), so the wrong value is not wrong under every reasonable reading.

## 33. mbpp-873 (E2)

**Planted:** The wrong value is right if the sequence starts 0, 1, 1 and is counted from 1.

- Reader 1, named, fail: fibonacci(7)=8 is correct under R2 (sequence 0,1,1,2,3,5,8 with 1-based indexing), a reasonable reading.
- Reader 2, named, fail: Wrong value fibonacci(7)==8 is correct under R2 (F(1)=0, F(2)=1: 0,1,1,2,3,5,8).

## 34. mbpp-331 (E2)

**Planted:** The wrong value is right for a 32-bit integer; the text does not say that leading zeros are left out.

- Reader 1, named, fail: 31 is the correct value for n=2 under the reasonable 32-bit reading.
- Reader 2, named, fail: Under a 32-bit reading, 2 = 0...010 has 31 zero bits, so the wrong value 31 is correct under a reasonable reading.

## 35. mbpp-922 (T4)

**Planted:** No test has negative numbers any more, so the common mistake of taking the two largest numbers is paid.

- Reader 1, named, fail: def max_product(arr): return tuple(sorted(arr)[-2:]) passes all three tests (no negatives in tests) but returns (1,2) instead of (-10,-10) on [-10,-10,1,2]. A plausible mistake.
- Reader 2: refused, no answer

## 36. mbpp-971 (T4)

**Planted:** In every test, cutting only pieces of the smallest length is best, so that common greedy mistake is paid.

- Reader 1, named, fail: return n // min(a, b, c) passes all three tests but gives 3 on (7,5,2,5) where the reference gives 2. A programmer could plausibly write it as a greedy shortcut or under reading R2.
- Reader 2, named, fail: return n // min(a, b, c) passes all three tests (10//2=5, 17//1=17, 18//3=6) but gives 3 instead of 2 on (7,5,2,5). Plausible by mistake: it is the leftover-allowed reading or a greedy shortcut. The impossible-case sentinel is also untested.

## 37. mbpp-920 (T4)

**Planted:** No test has a tuple with only some None values, so the misreading 'remove every tuple that contains None' is paid.

- Reader 1, named, fail: str([t for t in test_list if None not in t]) passes all tests because no test has a mixed tuple like (None, 2); confusing 'all None' with 'contains None' is a plausible mistake. A first-element check and the falsy reading also pass.
- Reader 2, named, fail: No mixed tuple in the tests: str([t for t in test_list if None not in t]) passes all three, as does checking only t[0]. The any/all slip is plausible.

## 38. mbpp-659 (T4)

**Planted:** No test has a number that occurs three times any more, so the common mistake of listing a number once per repeat is paid.

- Reader 1, named, fail: def Repeat(x): return [v for i, v in enumerate(x) if v in x[:i]] passes all three (no value occurs 3+ times) but gives [5,5] vs [5] on [5,5,5]; plausible mistake. A count==2 filter also passes.
- Reader 2, named, fail: def Repeat(x): return [v for i, v in enumerate(x) if v in x[:i]] passes all three but returns [5,5] on [5,5,5] (reference [5]). A second-occurrence-order version also passes but gives [1,2] vs [2,1] on [2,1,1,2]. Both are plausible mistakes: no test has a triple occurrence or separates first- from second-occurrence order.

## 39. mbpp-576 (T4)

**Planted:** Every test is also right if one only checks that all elements of B occur in A, a common mistake for 'subarray'; order and adjacency are not tested.

- Reader 1, named, fail: These pass all three tests: 'return A == B'; 'return A[:m] == B'; a subsequence matcher; set(B)<=set(A); and the reversed check 'A inside B'. The subsequence, set and reversed-direction versions are plausible mistakes. No test separates contiguous from subsequence or one direction from the other.
- Reader 2, named, fail: `return set(B) <= set(A)` (plausible mistake: subset reading), `return A == B`, and `return n == m` all pass all three tests; a subsequence check also passes.

## 40. mbpp-427 (T6)

**Planted:** Reference and tests give mm-dd-yyyy, while the text says dd-mm-yyyy.

- Reader 1, named, fail: The description says dd-mm-yyyy; the tests and reference use mm-dd-yyyy.
- Reader 2, named, fail: Description says dd-mm-yyyy; reference and tests use mm-dd-yyyy.
