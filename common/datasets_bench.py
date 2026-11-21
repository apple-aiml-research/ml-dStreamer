#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Benchmark datasets and answer scoring for the speculative-decoding comparison.

DATASETS, with the schemas they actually have:

  gsm8k    openai/gsm8k (main), test, 1319 rows.  question / answer ("... #### 42")
  math500  HuggingFaceH4/MATH-500, test, 500 rows. problem / solution / answer / subject /
           level / unique_id.  `answer` is a LaTeX EXPRESSION, e.g.
           "\\left( 3, \\frac{\\pi}{2} \\right)" -- not a number.
  aime25   math-ai/aime25, test, 30 rows.  problem / answer / id.  answer is an integer.
  aime26   math-ai/aime26, test, 30 rows.  same schema.
  humaneval  openai/openai_humaneval, test, 164 rows.  scored by EXECUTING the code.
  mbpp       google-research-datasets/mbpp, test, 500 rows.  same.

SCORING, three tiers, because one rule for all of them silently loses points:

  integer  AIME answers are integers 0-999. Exact integer comparison after pulling the
           last \\boxed{}. "042" must match "42"; no LaTeX machinery needed or wanted.

  math     MATH-500 answers are LaTeX, so string comparison is WRONG:
           "\\left( 3, \\frac{\\pi}{2} \\right)" and "(3, \\pi/2)" are the same answer and
           share almost no characters. Uses math_verify (HF's sympy-backed checker), which
           parses both sides and proves equivalence -- verified on exactly that pair.

  gsm8k    Numeric, accepting either "#### n" or \\boxed{n}, since which the model emits
           depends on the prompt template.

AIME CAVEAT, stated where it cannot be quoted out of context: 30 rows is far too few for
an accuracy claim. These are LONG-GENERATION LATENCY benchmarks -- they stress acceptance and cache growth over
thousands of tokens, which is where the KV layout matters. Do not report AIME accuracy as
a result; accuracy_meaningful=False marks that in the data.
"""

from __future__ import annotations

import json
import re

_PROMPT_SUFFIX = ("\nPlease reason step by step, and put your final answer within "
                  "\\boxed{}.")

SPECS = {
    "gsm8k": dict(
        load_args=("openai/gsm8k", "main"), load_kwargs={"split": "test"},
        question=lambda x: x["question"], answer=lambda x: x["answer"],
        scorer="gsm8k", default_max_new=512, n_rows=1319, accuracy_meaningful=True,
    ),
    "math500": dict(
        load_args=("HuggingFaceH4/MATH-500",), load_kwargs={"split": "test"},
        question=lambda x: x["problem"], answer=lambda x: x["answer"],
        scorer="math", default_max_new=1024, n_rows=500, accuracy_meaningful=True,
    ),
    "aime25": dict(
        load_args=("math-ai/aime25",), load_kwargs={"split": "test"},
        question=lambda x: x["problem"], answer=lambda x: str(x["answer"]),
        scorer="integer", default_max_new=4096, n_rows=30, accuracy_meaningful=False,
    ),
    "aime26": dict(
        load_args=("math-ai/aime26",), load_kwargs={"split": "test"},
        question=lambda x: x["problem"], answer=lambda x: str(x["answer"]),
        scorer="integer", default_max_new=4096, n_rows=30, accuracy_meaningful=False,
    ),
    # CODING benchmarks. Two things differ from the math sets and both are load-bearing:
    #
    #   PROMPT, not question + _PROMPT_SUFFIX. "put your final answer in \\boxed{}" is wrong
    #   for code, so these carry their own `prompt` builder and load() uses it instead of the
    #   suffix. The same wording is used when generating the coding adapter's training data,
    #   so a prompt rendered here matches what the adapter was trained on.
    #
    #   ANSWER is a JSON test payload, not a string to compare. Scoring EXECUTES the model's
    #   code against unit tests -- there is no string form of "correct" for a program -- so
    #   `answer` packs the test code, the entry point, and any setup into JSON that the `code`
    #   scorer unpacks. HumanEval ships a `check(candidate)` function and an entry_point; MBPP
    #   ships bare asserts in test_list that call the function by name, with no entry_point.
    # NAMESPACED, NOT the bare "openai_humaneval"/"mbpp". Newer huggingface_hub rejects a
    # bare id with "Repository id must be 'namespace/name'"; these are the canonical repos.
    "humaneval": dict(
        load_args=("openai/openai_humaneval",), load_kwargs={"split": "test"},
        question=lambda x: x["prompt"],
        prompt=lambda x: "Complete the following Python function:\n\n" + x["prompt"],
        answer=lambda x: json.dumps({"kind": "humaneval", "test": x["test"],
                                     "entry_point": x["entry_point"], "setup": ""}),
        scorer="code", default_max_new=768, n_rows=164, accuracy_meaningful=True,
    ),
    "mbpp": dict(
        load_args=("google-research-datasets/mbpp",), load_kwargs={"split": "test"},
        question=lambda x: x["text"],
        prompt=lambda x: (x["text"] + "\nYour code should pass these tests:\n"
                          + "\n".join(x["test_list"])),
        answer=lambda x: json.dumps({"kind": "mbpp", "test": "\n".join(x["test_list"]),
                                     "entry_point": "",
                                     "setup": x.get("test_setup_code", "") or ""}),
        scorer="code", default_max_new=768, n_rows=500, accuracy_meaningful=True,
    ),
}


def load(name: str, n: int):
    """n rows as dicts with question / ref / prompt_text. Cycles if n > dataset size."""
    from datasets import load_dataset
    if name not in SPECS:
        raise SystemExit(f"unknown dataset {name!r}; have {sorted(SPECS)}")
    sp = SPECS[name]
    ds = load_dataset(*sp["load_args"], **sp["load_kwargs"])
    rows = []
    for i in range(n):
        r = ds[i % len(ds)]
        q = sp["question"](r)
        # Coding specs carry their own prompt (no math suffix); math specs get the suffix.
        prompt_text = sp["prompt"](r) if "prompt" in sp else q + _PROMPT_SUFFIX
        rows.append({"question": q, "ref": sp["answer"](r), "prompt_text": prompt_text})
    return rows, len(ds)


def extract_boxed(text: str):
    r"""Last \boxed{...}, brace-matched.

    Regex breaks on nested braces, which are the norm in LaTeX answers
    (\boxed{\frac{1}{2}}), so this counts depth.
    """
    key = r"\boxed{"
    start = text.rfind(key)
    if start < 0:
        return None
    i, depth, out = start + len(key), 1, []
    while i < len(text) and depth:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip() or None


def _last_int(text: str):
    m = re.findall(r"-?\d+", text.replace(",", ""))
    return m[-1] if m else None


def _score_integer(gen: str, ref: str) -> int:
    pred = extract_boxed(gen)
    cand = _last_int(pred) if pred else _last_int(gen[-400:])
    if cand is None:
        return 0
    try:
        return int(int(cand) == int(str(ref).strip()))
    except ValueError:
        return 0


def _score_math(gen: str, ref: str) -> int:
    """LaTeX equivalence via math_verify (sympy-backed), string compare as fallback."""
    try:
        from math_verify import parse, verify
        g, p = parse(f"${ref}$"), parse(gen)
        if g and p:
            return int(bool(verify(g, p)))
    except Exception:
        pass
    pred = extract_boxed(gen)
    if pred is None:
        return 0
    n = lambda s: re.sub(r"\\(left|right|!|,)", "", str(s)).replace(" ", "").strip("$.")
    return int(n(pred) == n(ref))


def _score_gsm8k(gen: str, ref: str) -> int:
    from common.rewards import _extract_gsm8k_answer, _normalize_answer
    gt = _extract_gsm8k_answer(ref)
    pred = extract_boxed(gen) or _extract_gsm8k_answer(gen)
    if pred is None or gt is None:
        return 0
    return int(_normalize_answer(str(pred)) == _normalize_answer(str(gt)))


def _score_code(gen: str, ref: str) -> int:
    """pass@1: extract the model's code, run it against the unit tests, all-or-nothing.

    Reuses the executor from common.rewards -- the code extraction and the assert-counting patch
    are the subtle parts and already battle-tested there, so this only assembles the script
    and thresholds. HumanEval ships a check(candidate) function plus an entry_point; MBPP
    ships bare asserts that call the function by name. Both reduce to "run preamble + model
    code + tests, count how many asserts pass", differing only in whether a check() call is
    appended.

    pass@1 (every test passes) is the standard HumanEval/MBPP metric and what makes the acc%
    column comparable to published numbers. It is a WEAKER losslessness signal than the math
    scorers -- two arms can emit different-but-both-correct programs -- but under greedy
    decoding the arms are output-identical anyway, so acc% still catches a real regression.
    """
    import ast
    import subprocess

    try:
        payload = json.loads(ref)
    except (json.JSONDecodeError, TypeError):
        return 0
    try:
        from common.rewards import (_CODE_PREAMBLE, _extract_python_code,
                                _patch_test_for_counting)
    except Exception:
        return 0

    # A THINKING model drafts scratch code inside <think>...</think>, then writes the real
    # answer after it. _extract_python_code takes the FIRST ```python fence, which for a
    # thinking completion is scratch work, not the submission -- scoring it would understate
    # a correct model. Score only what follows the final </think>. Non-thinking completions
    # have no </think> and are unaffected.
    answer = gen.rsplit("</think>", 1)[-1]
    code = _extract_python_code(answer)
    if not code:
        return 0
    try:
        ast.parse(code)
    except SyntaxError:
        return 0

    setup = payload.get("setup") or ""
    patched = _patch_test_for_counting(payload["test"])
    footer = ("\nimport sys as _sys\nprint(f'{_n_pass}/{_n_total}', flush=True)\n"
              "_sys.exit(0)\n")
    # HumanEval: the check() function is defined in `test`; call it on the entry point. MBPP:
    # the asserts run at module scope and there is nothing to call.
    ep = payload.get("entry_point") or ""
    call = f"\ncheck({ep})\n" if payload.get("kind") == "humaneval" and ep else "\n"
    script = _CODE_PREAMBLE + setup + "\n" + code + "\n" + patched + call + footer

    try:
        r = subprocess.run(["python3", "-c", script], capture_output=True, timeout=15)
    except subprocess.TimeoutExpired:
        return 0
    except Exception:
        return 0
    for line in reversed(r.stdout.decode("utf-8", "replace").strip().split("\n")):
        if "/" in line:
            a, _, b = line.strip().partition("/")
            if a.isdigit() and b.isdigit() and int(b) > 0:
                return int(int(a) == int(b))     # pass@1: ALL asserts pass
    return 0


def score(name: str, generated_text: str, ref: str) -> int:
    return {"gsm8k": _score_gsm8k, "math": _score_math, "integer": _score_integer,
            "code": _score_code}[SPECS[name]["scorer"]](generated_text, ref)


def score_batch(name: str, pairs, workers: int = 16):
    """Score many (generated_text, ref) pairs; thread the execution-based scorers.

    A coding run is 164-500 problems x up to 4 arms, each a python3 subprocess of up to 15s.
    Run sequentially, scoring would dominate the job; the work is subprocess-bound, so
    threads parallelize it with no GIL contention. Non-code scorers are pure
    Python and run inline -- the pool would only add overhead.
    """
    pairs = list(pairs)
    if SPECS[name]["scorer"] != "code":
        return [score(name, g, r) for g, r in pairs]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda gr: _score_code(gr[0], gr[1]), pairs))
