#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Resolve the roots this port needs. Sourced, never executed.
#
#     DS_PORT_ROOT="$PWD"; . "$DS_PORT_ROOT/scripts/_layout.sh"   # from vllm-port/
#
# exports: DS_PORT_ROOT   vllm-port/ (holds scripts/, vllm_port/, suites/)
#          DSTREAMER_ROOT the repo root (inference/dstreamer/modeling.py)
#          VLLM_ROOT      the vLLM checkout with the dStreamer patch applied (a checkout
#                         without the patch is skipped, so an unrelated vLLM beside the
#                         repo is never picked up by accident)
#          VENV           the vLLM venv, or empty (vllm-port/.venv-vllm, <repo>/.venv-vllm,
#                         or ../.venv-vllm beside the repo)
#
# Any of these preset in the environment wins. Otherwise vLLM is vllm-port/vllm-src, where
# setup.sh puts it -- nothing outside the repo is picked up implicitly.
# Mirrored in vllm_port/__init__.py (vllm_root, dstreamer_root) and vllm_port/venv.py.
#
# It does NOT die on a missing root: callers need different subsets, so each checks what it
# uses and prints its own instructions.

DS_PORT_ROOT="${DS_PORT_ROOT:-$PWD}"
_repo="$(cd "$DS_PORT_ROOT/.." 2>/dev/null && pwd)"
_up="$(cd "$_repo/.." 2>/dev/null && pwd)"

if [ -z "$DSTREAMER_ROOT" ] && [ -f "$_repo/inference/dstreamer/modeling.py" ]; then
  DSTREAMER_ROOT="$_repo"
fi

if [ -z "$VLLM_ROOT" ]; then
  for _c in "$DS_PORT_ROOT/vllm-src"; do
    if [ -f "$_c/vllm/v1/spec_decode/dstreamer.py" ]; then
      VLLM_ROOT="$(cd "$_c" && pwd)"
      break
    fi
  done
fi

if [ -z "$VENV" ]; then
  for _c in "$DS_PORT_ROOT/.venv-vllm" "$_repo/.venv-vllm" "$_up/.venv-vllm"; do
    if [ -x "$_c/bin/python" ]; then
      VENV="$(cd "$_c" && pwd)"
      break
    fi
  done
fi

export DS_PORT_ROOT DSTREAMER_ROOT VLLM_ROOT VENV
unset _c _repo _up
