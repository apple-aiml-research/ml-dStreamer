#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""dStreamer's vLLM port: the split-attention math, its tests, and the benchmarks.

THIS PACKAGE DELIBERATELY DOES NOT CONTAIN THE EAGER IMPLEMENTATION. It imports the real
thing from the repo root (inference/dstreamer/), one level above this vllm-port/ directory:

    <repo>/
      inference/dstreamer/     eager reference implementation
      vllm-port/vllm_port/     <- here
    vllm/                      the patched vLLM checkout ($VLLM_ROOT, or see vllm_root())

Nothing here lives under `inference.dstreamer` or `common`, the two package names the repo
root owns. If it did, having both on sys.path would resolve those names to whichever came
first and silently miss the other's modules.

That separation is what keeps the parity test meaningful: it checks the vLLM split against
the actual DiffSpecAdapterLayer, so the two cannot drift. A vendored copy would make the
test pass while the implementations diverged.
"""

from __future__ import annotations

import os
import pathlib
import sys


def _vllm_candidates() -> list[pathlib.Path]:
    """Where the vLLM checkout may live, in search order (mirrors scripts/_layout.sh).

    $VLLM_ROOT if set; else vllm-port/vllm-src, where setup.sh puts it. Only trees carrying the
    dStreamer patch count.
    """
    port = pathlib.Path(__file__).resolve().parent.parent      # vllm-port/
    cands = [port / "vllm-src"]
    env = os.environ.get("VLLM_ROOT")
    return ([pathlib.Path(env)] if env else []) + cands


def vllm_root() -> pathlib.Path:
    """Locate the vLLM checkout carrying the port.

    Several tests read the REAL source out of this tree rather than importing it --
    importing gptoss_dstreamer would pull in all of vLLM, which the CPU suite deliberately
    avoids -- so they need the path even though they never import from it.

    Deliberately NOT added to sys.path: these are source-reading tests, and putting the fork
    on the path would let a stray `import vllm` succeed and turn a fast CPU test into a slow
    one that needs CUDA.
    """
    cands = _vllm_candidates()
    for cand in cands:
        if (cand / "vllm" / "v1" / "spec_decode" / "dstreamer.py").is_file():
            return cand
    raise RuntimeError(
        "no patched vLLM checkout found (set VLLM_ROOT, or create one with "
        "`bash vllm-port/vllm_patches/apply.sh --clone <dir>`). These tests read the real "
        "source rather than a copy. Looked for vllm/v1/spec_decode/dstreamer.py "
        "under: " + ", ".join(str(c) for c in cands)
    )


def dstreamer_root() -> pathlib.Path:
    """Locate the repo root (the eager implementation) and add it to sys.path.

    It is this vllm-port/ directory's parent. Raises rather than returning None: every
    caller needs the eager implementation, and a silent fallback would turn a missing
    checkout into a confusing ImportError several frames away.
    """
    repo = pathlib.Path(__file__).resolve().parent.parent.parent
    if not (repo / "inference" / "dstreamer" / "modeling.py").is_file():
        raise RuntimeError(
            f"no inference/dstreamer/modeling.py under {repo}. The vLLM port imports the "
            f"eager implementation rather than vendoring it, so vllm-port/ must sit inside "
            f"the dStreamer repo."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo
