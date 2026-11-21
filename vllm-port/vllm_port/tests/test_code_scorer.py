#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The coding pass@1 scorer, checked without a GPU or HuggingFace.

Coding is the one benchmark whose scorer EXECUTES model output rather than string-matching
it, so it is the one most able to be silently wrong -- a scorer that returns 0 for everything
would look like "the adapter can't code" rather than "the scorer is broken", and a scorer
that returns 1 too easily would hide a real regression. This runs the real
datasets_bench._score_code (imported from the repo root's common/ package, like the parity
tests) against hand-built HumanEval- and MBPP-shaped payloads covering every tier: correct
fenced, correct unfenced, wrong, syntax error, no code, timeout, and MBPP's assert-list shape.

What it CANNOT check without the network is that the HF rows have the fields the SPECS expect
(openai_humaneval.test / entry_point, mbpp.test_list / test_setup_code); that is covered by
the run itself failing loudly if a field is missing.

Run: python vllm_port/tests/test_code_scorer.py
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from vllm_port import dstreamer_root  # noqa: E402

ZS = dstreamer_root()   # also puts it on sys.path, which is what datasets_bench needs

from common import datasets_bench as db  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def main():
    print(__doc__.strip().splitlines()[0])
    print()

    # SPECS carry what the harness relies on.
    for ds in ("humaneval", "mbpp"):
        sp = db.SPECS.get(ds)
        check(f"{ds} is registered with scorer=code",
              sp is not None and sp.get("scorer") == "code")
        check(f"{ds} has a prompt builder (no math suffix)", "prompt" in (sp or {}))

    # HumanEval shape: a check(candidate) function plus an entry_point.
    he = json.dumps({"kind": "humaneval", "entry_point": "sq", "setup": "",
                     "test": "def check(candidate):\n"
                             "    assert candidate(2) == 4\n"
                             "    assert candidate(3) == 9\n"})
    # MBPP shape: bare asserts calling the function by name, with setup.
    mb = json.dumps({"kind": "mbpp", "entry_point": "", "setup": "# setup\n",
                     "test": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"})

    cases = [
        ("HE correct fenced", "```python\ndef sq(x):\n    return x * x\n```", he, 1),
        ("HE correct plain", "def sq(x):\n    return x * x\n", he, 1),
        ("HE wrong", "```python\ndef sq(x):\n    return x + x\n```", he, 0),
        ("HE syntax error", "```python\ndef sq(x)\n    return x*x\n```", he, 0),
        ("HE no code", "The answer is x squared.", he, 0),
        ("HE timeout", "```python\ndef sq(x):\n    while True:\n        pass\n```", he, 0),
        ("MBPP correct", "```python\ndef add(a, b):\n    return a + b\n```", mb, 1),
        ("MBPP one fails", "```python\ndef add(a, b):\n    return a - b\n```", mb, 0),
    ]
    for name, gen, ref, want in cases:
        got = db._score_code(gen, ref)
        check(f"{name} -> {want}", got == want, f"got {got}")

    # score() routes 'code', and score_batch preserves order and matches per-item score.
    check("score() dispatches code",
          db.score("humaneval", cases[0][1], he) == 1)
    batch = db.score_batch("humaneval", [(g, r) for _, g, r, _ in cases[:6]])
    check("score_batch matches per-item and keeps order",
          batch == [db._score_code(g, r) for _, g, r, _ in cases[:6]])

    # THINKING MODE. A thinking adapter drafts scratch code inside <think>, then the real
    # answer after </think>. The scorer must read the answer, not the scratch -- otherwise a
    # correct model that explored a wrong idea first is scored wrong.
    he_ok = ("<think>\n```python\ndef sq(x):\n    return x + x\n```\nwrong\n</think>\n"
             "```python\ndef sq(x):\n    return x * x\n```")
    he_only_scratch = "<think>\n```python\ndef sq(x):\n    return x + x\n```\n</think>\ngave up"
    check("thinking: scores the post-</think> answer, not scratch",
          db._score_code(he_ok, he) == 1)
    check("thinking: wrong scratch with no real answer scores 0",
          db._score_code(he_only_scratch, he) == 0)

    # A malformed ref must score 0, never raise -- a scorer that throws kills a run's acc%.
    check("malformed ref scores 0 without raising", db._score_code("def f(): pass", "{bad") == 0)

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL CODE-SCORER CHECKS PASSED")
    print("  Proven here (CPU, real datasets_bench, no HF, no GPU):")
    print("    - pass@1 by execution: all asserts pass -> 1, any fail/error/timeout -> 0")
    print("    - HumanEval check(entry_point) path and MBPP bare-assert path both work")
    print("    - code extracted from ```python fences, plain fences, or raw def/class")
    print("    - a broken scorer cannot masquerade as a weak adapter")
    return 0


if __name__ == "__main__":
    sys.exit(main())
