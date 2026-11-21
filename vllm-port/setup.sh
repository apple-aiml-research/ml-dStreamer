#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# ONE COMMAND: everything dStreamer needs to run under vLLM. Idempotent; safe to re-run.
#
#     bash vllm-port/setup.sh                 # GPU host: patched vLLM + venv + checks
#     bash vllm-port/setup.sh --cpu           # no GPU: just enough to run the CPU tests
#     VLLM_ROOT=/path/to/vllm bash vllm-port/setup.sh   # use (and patch) an existing checkout
#
# Then:
#     bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <path/to/adapter.pt>
#
# What it does:
#   1. finds a vLLM tree that already carries the dStreamer patch; otherwise downloads the
#      vLLM source at vllm_patches/BASE_COMMIT from GitHub into vllm-port/vllm-src and applies
#      the patch (curl + patch; no git needed);
#   2. builds the vLLM venv at vllm-port/.venv-vllm (scripts/setup_vllm_env.sh: torch,
#      precompiled vLLM kernels, transformers 5.x, verification in dependency order);
#   3. runs the port's CPU test suite against that checkout.
# Needs network access to github.com, pypi.org (or a mirror via PIP_INDEX_URL) and
# wheels.vllm.ai (precompiled kernels).
# Re-running skips whatever is already done. `bash vllm-port/scripts/doctor.sh` reports the
# state at any time without changing anything.

set -e
# A checkout copied from another machine is owned by a different uid, and git then refuses
# to read it ("detected dubious ownership"), which breaks vLLM's setup.py version lookup.
# Trust it for THIS script's child processes only, without touching the user's git config.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
PORT="$(cd "$(dirname "$0")" && pwd)"
MODE=gpu
[ "$1" = "--cpu" ] && MODE=cpu
[ "$MODE" = gpu ] && ! command -v nvidia-smi >/dev/null 2>&1 && {
  echo "  no nvidia-smi on this host -- running the CPU-only setup (pass nothing on a GPU host)"
  MODE=cpu; }

hr()  { printf '%s\n' "=============================================================================="; }
step() { hr; printf '  %s\n' "$*"; hr; }

# ---- 1. patched vLLM -------------------------------------------------------------------
step "1/3  patched vLLM checkout"
if [ -n "$VLLM_ROOT" ]; then
  VLLM_ROOT="$(cd "$VLLM_ROOT" && pwd)"
  [ -f "$VLLM_ROOT/vllm/v1/spec_decode/dstreamer.py" ] \
    || bash "$PORT/vllm_patches/apply.sh" "$VLLM_ROOT"
else
  DS_PORT_ROOT="$PORT"; . "$PORT/scripts/_layout.sh"     # sets VLLM_ROOT only if patched
  PATCH="$PORT/vllm_patches/dstreamer.patch"
  PATCH_MD5="$( { md5sum "$PATCH" 2>/dev/null || md5 -q "$PATCH"; } | cut -d' ' -f1)"
  DEST="$PORT/vllm-src"
  # A tree patched by an OLDER revision of the patch is re-fetched, so pulling a fixed
  # patch is enough to pick the fix up. The editable install points at the same path, so
  # no reinstall is needed afterwards.
  if [ -n "$VLLM_ROOT" ] && [ "$VLLM_ROOT" = "$DEST" ] \
     && [ "$(cat "$DEST/.dstreamer_patch.md5" 2>/dev/null)" != "$PATCH_MD5" ]; then
    echo "  $DEST was patched by a different revision of the patch -- refreshing it"
    VLLM_ROOT=""
  fi
  if [ -z "$VLLM_ROOT" ]; then
    BASE="$(cat "$PORT/vllm_patches/BASE_COMMIT")"
    [ -e "$DEST" ] && { rm -rf "$DEST.bak"; mv "$DEST" "$DEST.bak"; echo "  previous tree kept at $DEST.bak"; }
    echo "  downloading vLLM source at $BASE"
    rm -rf "$DEST.tmp"; mkdir -p "$DEST.tmp"
    curl -fsSL "https://github.com/vllm-project/vllm/archive/$BASE.tar.gz" \
      | tar -xz -C "$DEST.tmp" --strip-components=1 \
      || { rm -rf "$DEST.tmp"; echo "  FAILED to download vLLM from github.com"; exit 1; }
    echo "  applying the dStreamer patch"
    ( cd "$DEST.tmp" && patch -p1 --forward --batch --quiet < "$PATCH" ) \
      || { rm -rf "$DEST.tmp"; echo "  FAILED to apply the patch"; exit 1; }
    echo "$PATCH_MD5" > "$DEST.tmp/.dstreamer_patch.md5"
    mv "$DEST.tmp" "$DEST"
    VLLM_ROOT="$DEST"
  fi
fi
echo "  using $VLLM_ROOT"
export VLLM_ROOT

# ---- 2. venv ---------------------------------------------------------------------------
step "2/3  vLLM environment ($MODE)"
bash "$PORT/scripts/setup_vllm_env.sh" "--$MODE"

# ---- 3. CPU tests ----------------------------------------------------------------------
step "3/3  CPU test suite"
bash "$PORT/vllm_port/tests/run_tests.sh"

hr
echo "  READY."
[ "$MODE" = gpu ] && {
  echo "  Run dStreamer:   bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <path/to/adapter.pt>"
  echo "  Benchmark:       bash vllm-port/scripts/benchmark_vllm_vs_dflash.sh --adapter <path/to/adapter.pt>"; }
echo "  State/diagnose:  bash vllm-port/scripts/doctor.sh"
hr
