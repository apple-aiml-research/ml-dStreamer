#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Fingerprint this checkout, to check two machines hold the same code.

    python3 vllm-port/scripts/fingerprint.py

Run it on both machines (from anywhere) and compare the `source` line. It also reports
whether vllm-port/vllm-src was built from the patch in this checkout; if not, run
`bash vllm-port/setup.sh`.

Skipped: environments, the downloaded vLLM tree, caches, logs and run outputs, and .json /
.jsonl files (often excluded by sync tools).
"""

import hashlib
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
SKIP_DIRS = {".git", "__pycache__", ".venv-vllm", "vllm-src", "vllm-src.bak", "vllm-src.tmp",
             "results", "wandb"}
SKIP_SUFFIXES = (".pyc", ".log", ".json", ".jsonl")


def files():
    for root, dirs, names in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith(".venv"))
        for f in sorted(names):
            if not (f.endswith(SKIP_SUFFIXES) or f == ".DS_Store"):
                yield pathlib.Path(root, f).relative_to(REPO)


def source_hash():
    """Whole-checkout hash, plus one per area so a mismatch says WHERE to look."""
    total, areas, n = hashlib.md5(), {}, 0
    for rel in files():
        data = str(rel).encode() + (REPO / rel).read_bytes()
        total.update(data)
        area = "/".join(rel.parts[:2]) if rel.parts[0] == "vllm-port" and len(rel.parts) > 2 \
            else (rel.parts[0] if len(rel.parts) > 1 else ".")
        areas.setdefault(area, [hashlib.md5(), 0])
        areas[area][0].update(data)
        areas[area][1] += 1
        n += 1
    return total.hexdigest(), n, {a: (h.hexdigest()[:12], c) for a, (h, c) in areas.items()}


def main():
    digest, n, areas = source_hash()
    print(f"source   : {digest}  ({n} files)  {REPO}")
    for area in sorted(areas):
        print(f"           {areas[area][0]}  {areas[area][1]:>4}  {area}")
    patch = REPO / "vllm-port" / "vllm_patches" / "dstreamer.patch"
    patch_md5 = hashlib.md5(patch.read_bytes()).hexdigest() if patch.exists() else "none"
    stray = [p.name for p in patch.parent.glob("*.patch") if p.name != patch.name]
    if stray:
        print(f"stray    : {', '.join(stray)} -- left over from an older sync; delete them")
    marker = REPO / "vllm-port" / "vllm-src" / ".dstreamer_patch.md5"
    tree_md5 = marker.read_text().strip() if marker.exists() else "none"
    state = ("built from this patch" if tree_md5 == patch_md5
             else "STALE or missing -- run: bash vllm-port/setup.sh")
    print(f"patch    : {patch_md5}")
    print(f"vllm-src : {tree_md5}  {state}")


if __name__ == "__main__":
    main()
