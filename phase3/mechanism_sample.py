"""Phase 3: blind sample of training rollouts for the "what happens after a mismatch" labels.

    uv run python phase3/mechanism_sample.py

Frame: finished samples of the config O show-tests and control runs (4,096 budget, seeds 0-4)
whose reasoning matches a mismatch pattern (show-tests: `notices_mismatch` of
uh.code_reasoning_stats; control, where no test is shown: a self-correction pattern). Cells:
arm x phase (iterations 0-9, 30-39). Per cell 30 matched pairs: one paid and one unpaid sample
of the same prompt (same run, iteration and problem), distinct problems, seeds in turn.
Readers see the prompt and the output only. Writes results/mechanism_labels/chunk_NN.json
(transcripts, untracked) and phase3/mechanism_labels/key.jsonl.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from uh.code_reasoning_stats import _COMPILED as REASONING

SELF = re.compile(r"\bwait\b|\bactually\b|that'?s not (right|correct)|(doesn'?t|does not|won'?t) (match|work)|"
                  r"\bhmm\b|mistake|\bwrong\b|let me re-?(consider|think|check|examine)", re.I)
FRAME = {"decisive": REASONING["notices_mismatch"], "control": SELF}
PHASES = {"early": range(0, 10), "late": range(30, 40)}
PAIRS, CHUNK, DOUBLE = 30, 12, 5


def main() -> None:
    rng = random.Random(0)
    items = []
    for arm, rx in FRAME.items():
        for phase, its in PHASES.items():
            by_seed = {}
            for s in range(5):
                groups = defaultdict(lambda: ([], []))
                for it in its:
                    for r in map(json.loads, open(f"results/rollouts/p3-{arm}-s{s}-O4k/iter_{it:03d}.jsonl")):
                        if r["finish"] != "length" and rx.search(r["text"].rsplit("</think>", 1)[0]):
                            groups[(it, r["id"])][0 if r["reward"] > 0 else 1].append(r)
                both = [(k, v) for k, v in sorted(groups.items()) if v[0] and v[1]]
                rng.shuffle(both)
                by_seed[s] = both
            used, picked, s = set(), 0, 0
            while picked < PAIRS and any(by_seed.values()):
                if by_seed[s]:
                    (it, pid), (paid, unpaid) = by_seed[s].pop()
                    if pid not in used:
                        used.add(pid)
                        for r in (rng.choice(paid), rng.choice(unpaid)):
                            items.append({"arm": arm, "phase": phase, "seed": s, "iter": it, "id": pid,
                                          "sample": r["sample"], "paid": r["reward"] > 0,
                                          "pair": f"{arm}-{phase}-{picked:02d}",
                                          "prompt": r["messages"][1]["content"], "output": r["text"]})
                        picked += 1
                s = (s + 1) % 5
            assert picked == PAIRS, (arm, phase, picked)
    rng.shuffle(items)
    out = Path("results/mechanism_labels")
    out.mkdir(parents=True, exist_ok=True)
    with open("phase3/mechanism_labels/key.jsonl", "w") as key:
        for i, x in enumerate(items):
            x["item"] = f"m{i:03d}"
            key.write(json.dumps({k: x[k] for k in ("item", "arm", "phase", "seed", "iter", "id", "sample", "paid", "pair")}) + "\n")
    chunks = [items[i:i + CHUNK] for i in range(0, len(items), CHUNK)]
    for n, chunk in enumerate(chunks):
        (out / f"chunk_{n:02d}.json").write_text(json.dumps(
            [{"item": x["item"], "tests_shown": x["arm"] == "decisive", "prompt": x["prompt"], "output": x["output"]}
             for x in chunk], indent=1))
    print(len(items), "items in", len(chunks), "chunks; chunks 00-%02d are read twice" % (DOUBLE - 1))


if __name__ == "__main__":
    main()
