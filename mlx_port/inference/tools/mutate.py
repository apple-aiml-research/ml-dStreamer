#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Mutation check: apply one source edit, run the tests, always restore the file, report whether
the suite noticed. A surviving mutant is a hole in the tests.

    PYTHONPATH=. python mlx_port/inference/tools/mutate.py \
        --file mlx_port/inference/arhead.py --old "n = mx.tanh(i_n + r * h_n)" \
        --new "n = mx.tanh(i_n + h_n)" --name "GRU: no reset gate" --tests mlx_port/inference/tests/test_arhead.py

--old must occur exactly once. Exit status: 0 caught, 1 survived, 2 bad mutation.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--name", default="mutant")
    ap.add_argument("--tests", default="mlx_port/inference/tests")
    args = ap.parse_args()

    path = Path(args.file)
    original = path.read_text()
    n = original.count(args.old)
    if n != 1:
        print(f"MUTANT [{args.name}] -> BAD MUTATION: --old occurs {n} times (need exactly 1)")
        return 2
    try:
        path.write_text(original.replace(args.old, args.new, 1))
        if args.tests.endswith(".py"):                       # one test module
            cmd = ["-m", "unittest", "-f", args.tests[:-3].replace("/", ".")]
        else:                                                # a test directory
            cmd = ["-m", "unittest", "discover", "-f", "-s", args.tests, "-t", ".", "-p", "test_*.py"]
        r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
    finally:
        path.write_text(original)
    last = ((r.stdout + r.stderr).strip().splitlines() or ["(no output)"])[-1]
    caught = r.returncode != 0
    print(f"MUTANT [{args.name}] -> {'caught' if caught else 'SURVIVED'}: {last}")
    return 0 if caught else 1


if __name__ == "__main__":
    raise SystemExit(main())
