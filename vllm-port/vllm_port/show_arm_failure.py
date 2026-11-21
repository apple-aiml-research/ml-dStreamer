#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Extract the ROOT CAUSE from a failed vLLM benchmark-arm log.

    python vllm_port/show_arm_failure.py /tmp/ds_bench_dstreamer.log

WHY THIS EXISTS
vLLM runs the engine in a child process. When it dies, the PARENT re-raises
EngineDeadError("See stack trace (above) for the root cause") -- and a `tail` of the log
shows only that wrapper plus the client-side call chain through llm_engine.step() and
core_client.get_output(). None of that names the actual failure, which sits several
hundred lines earlier behind an `(EngineCore pid=...)` prefix.

So this pulls out the engine-side traceback instead: the deepest frame inside the child,
the exception line, and the surrounding context.
"""

from __future__ import annotations

import pathlib
import re
import sys

# Frames belonging to the parent's re-raise path. They are always present on an engine
# death and never the cause, so they are dropped from the summary.
CLIENT_NOISE = re.compile(
    r"(offline_utils|core_client|llm_engine\.py|_run_engine|_run_completion|"
    r"EngineDeadError|get_output)"
)
ENGINE_PREFIX = re.compile(r"\(EngineCore[^)]*\)")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = pathlib.Path(sys.argv[1])
    if not path.exists():
        print(f"  no log at {path}")
        return 2
    lines = path.read_text(errors="ignore").splitlines()

    engine = [ln for ln in lines if ENGINE_PREFIX.search(ln)]

    # The engine's own traceback: from its LAST "Traceback (most recent call last)" to the
    # end of its output. The last one matters -- earlier ones are often recoverable retries.
    tb_starts = [i for i, ln in enumerate(engine) if "Traceback (most recent call last)" in ln]
    if tb_starts:
        block = engine[tb_starts[-1]:]
        print("  ROOT CAUSE (engine-side traceback):")
        print("  " + "-" * 74)
        # THE EXCEPTION IS AT THE END OF A TRACEBACK, so a head-truncated block cuts off
        # the one line that names the failure. Keep the innermost frames and the exception;
        # elide the middle.
        HEAD, TAIL = 12, 45
        if len(block) <= HEAD + TAIL:
            shown = [(ln, None) for ln in block]
        else:
            shown = ([(ln, None) for ln in block[:HEAD]]
                     + [(None, f"... {len(block) - HEAD - TAIL} frames elided ...")]
                     + [(ln, None) for ln in block[-TAIL:]])
        for ln, note in shown:
            print("    " + (note if note else ENGINE_PREFIX.sub("", ln).strip()))
        return 0

    # No engine traceback: fall back to ERROR/assert lines from anywhere, minus the noise.
    errs = [
        ln for ln in lines
        if re.search(r"\bERROR\b|AssertionError|RuntimeError|CUDA error|"
                     r"out of memory|NotImplementedError|KeyError", ln)
        and not CLIENT_NOISE.search(ln)
    ]
    if errs:
        print("  ERROR lines (no engine traceback found):")
        print("  " + "-" * 74)
        for ln in errs[-30:]:
            print("    " + ENGINE_PREFIX.sub("", ln).strip())
        return 0

    print(f"  no engine traceback or ERROR lines found. Last 25 lines of {path}:")
    print("  " + "-" * 74)
    for ln in lines[-25:]:
        print("    " + ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
