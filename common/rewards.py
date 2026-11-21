#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Answer extraction and code-execution scoring, shared by the RLVR correctness reward
(training/rlvr/train_rlvr.py), the eager benchmark (inference/dstreamer/benchmark_speedup.py)
and the benchmark scorers (common/datasets_bench.py).
"""

import re


# ── Helpers ──────────────────────────────────────────────────────────────────


def _extract_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} in text (simple regex fallback)."""
    matches = re.findall(r"\\boxed\{([^}]*)\}", text)
    return matches[-1].strip() if matches else None


def _extract_gsm8k_answer(text: str) -> str | None:
    """Extract a numeric answer from model output.

    Priority:
      1. Last \\boxed{...} — strip LaTeX formatting, pull the number out.
      2. Last bare integer in the text (fallback).

    A looser r"-?[\\d,]+" regex would match LaTeX \\, thin-spaces (bare commas)
    and trailing context numbers after the boxed answer.  This avoids both.
    """
    boxed = _extract_boxed(text)
    if boxed is not None:
        # Strip LaTeX commands (\text{...}, \$, \,  etc.) from the box content
        cleaned = re.sub(r"\\[a-zA-Z]+(?:\{[^}]*\})?", " ", boxed)
        nums = re.findall(r"-?\d[\d,.]*", cleaned)
        if nums:
            return nums[-1].replace(",", "")

    # Fallback: last integer in the full text.
    # r"-?\d[\d,]*" requires at least one digit, so it never matches bare commas.
    nums = re.findall(r"-?\d[\d,]*", text)
    return nums[-1].replace(",", "") if nums else None


def _normalize_answer(s: str) -> str:
    """Strip whitespace, lowercase, remove trailing zeros after decimal."""
    s = s.strip().lower()
    try:
        f = float(s)
        import math

        if math.isnan(f) or math.isinf(f):
            return s
        return str(int(f)) if f == int(f) else f"{f:g}"
    except ValueError:
        return s


# ── math-verify helpers ───────────────────────────────────────────────────────


# ── Code execution helpers ────────────────────────────────────────────────────


def _extract_python_code(text: str) -> str | None:
    """Extract Python code from a model completion.

    Tries ```python ... ``` block first, then plain ``` ... ```, then
    falls back to the raw text if it contains def/class keywords.
    """
    m = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    m = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1)
    if "def " in text or "class " in text:
        return text
    return None


_CODE_PREAMBLE = (
    "from functools import cache, lru_cache\n"
    "from collections import defaultdict, deque, Counter, OrderedDict\n"
    "from typing import List, Optional, Dict, Tuple, Set\n"
    "import heapq, bisect, math, sys, itertools, operator\n"
)


def _patch_test_for_counting(test_code: str) -> str:
    """Replace each assert line with a try/except block that counts passes.

    Before:
        assert candidate(s="aa", p="a") == False
    After:
        _n_total += 1
        try:
            assert candidate(s="aa", p="a") == False
            _n_pass += 1
        except Exception:
            pass

    Only single-line assert statements are handled (covers all HumanEval/
    LeetCode-style test code).  Multi-line asserts are left unchanged and
    will still cause the whole run to fail if they raise.
    """
    lines = test_code.split("\n")
    out = ["_n_pass = 0", "_n_total = 0"]
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("def check("):
            out.append(line)
            # global declaration so _n_pass/_n_total += 1 works inside the function
            fn_indent = " " * (len(line) - len(stripped) + 4)
            out.append(f"{fn_indent}global _n_pass, _n_total")
        elif stripped.startswith("assert "):
            indent = " " * (len(line) - len(stripped))
            out.append(f"{indent}_n_total += 1")
            out.append(f"{indent}try:")
            out.append(f"{indent}    {stripped}")
            out.append(f"{indent}    _n_pass += 1")
            out.append(f"{indent}except Exception:")
            out.append(f"{indent}    pass")
        else:
            out.append(line)
    return "\n".join(out)


def _run_code_reward(completion_text: str, test_code: str, entry_point: str) -> float:
    """Execute model code and return a partial reward in [0, 1].

    Reward tiers:
      0.0              — no code block found in completion
      0.05             — code found but syntax error (ast.parse fails)
      0.1              — compiles, 0 tests pass  (0 = 0.1 + 0.9*0)
      0.1 + 0.9*(k/n)  — k of n tests pass
      1.0              — all tests pass

    Tries LeetCode-style call `check(Solution().{entry_point})` first,
    then standalone `check({entry_point})` as fallback.
    """
    import ast
    import subprocess

    # ── Stage 1: code extraction ──────────────────────────────────────────
    code = _extract_python_code(completion_text)
    if not code:
        return 0.0

    # ── Stage 2: syntax check ─────────────────────────────────────────────
    try:
        ast.parse(code)
    except SyntaxError:
        return 0.05

    # ── Stage 3: partial test execution ──────────────────────────────────
    patched_test = _patch_test_for_counting(test_code)
    # Print counts so we can read them from stdout; always exit 0
    footer = "\nimport sys as _sys\nprint(f'{_n_pass}/{_n_total}', flush=True)\n_sys.exit(0)\n"

    # entry_point may already be a full expression like "Solution().isMatch"
    # or just a bare function name like "isMatch" — build call styles accordingly
    if "Solution()" in entry_point or "(" in entry_point:
        method = entry_point.split(".")[-1] if "." in entry_point else entry_point
        call_styles = [f"check({entry_point})", f"check(Solution().{method})"]
    else:
        call_styles = [f"check(Solution().{entry_point})", f"check({entry_point})"]

    for call in call_styles:
        script = _CODE_PREAMBLE + code + "\n" + patched_test + "\n" + call + footer
        try:
            result = subprocess.run(
                ["python3", "-c", script],
                capture_output=True,
                timeout=10,
            )
            # Parse "k/n" from stdout
            stdout = result.stdout.decode("utf-8", errors="replace").strip().split("\n")
            for line in reversed(stdout):
                if "/" in line:
                    parts = line.strip().split("/")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        n_pass, n_total = int(parts[0]), int(parts[1])
                        if n_total == 0:
                            break
                        return 0.1 + 0.9 * (n_pass / n_total)
        except subprocess.TimeoutExpired:
            return 0.1  # compiled and ran, just too slow
        except Exception:
            continue

    return 0.1  # compiled but couldn't parse test output
