#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# What state is this checkout in, and what is the next command? Answers in one screen.
#
#     bash vllm-port/scripts/doctor.sh
#
# WHY THIS EXISTS
# Bring-up spans three trees (this repo, the patched vLLM checkout, the vLLM venv), and when
# one of them is wrong the SYMPTOM usually points somewhere else: a missing venv reads as
# "no module named vllm", and a kernel-less editable install imports fine and then fails at
# the first forward pass. This prints the resolved state of all of them at once and names the
# single next command, so none of those has to be guessed at.
#
# It is READ-ONLY. It installs nothing, downloads nothing and changes nothing, so it is safe
# to run at any point, including halfway through a failed setup.

cd "$(dirname "$0")/.."
DS_PORT_ROOT="$PWD"; . "$DS_PORT_ROOT/scripts/_layout.sh"

ok()   { printf '  \033[32m ok \033[0m %s\n' "$*"; }
bad()  { printf '  \033[31mMISS\033[0m %s\n' "$*"; }
hr()   { printf '%s\n' "------------------------------------------------------------------------------"; }

NEXT=""
need() { [ -z "$NEXT" ] && NEXT="$1"; }
FIX_ENV="bash vllm-port/setup.sh"

printf '==============================================================================\n'
printf '  dStreamer vLLM port -- doctor\n'
printf '==============================================================================\n'

# ---- 1. layout -------------------------------------------------------------------------
printf '\nLAYOUT\n'
ok "port      $DS_PORT_ROOT"
if [ -n "$DSTREAMER_ROOT" ]; then ok "repo      $DSTREAMER_ROOT"; else
  bad "repo       -- no inference/dstreamer/modeling.py above $DS_PORT_ROOT"
  printf '       The port IMPORTS the eager implementation rather than vendoring it, so the\n'
  printf '       parity tests and the prompt formatter cannot run without it.\n'
  need "run from a full dStreamer checkout (vllm-port/ must sit inside the repo)"
fi
if [ -n "$VLLM_ROOT" ]; then ok "vLLM      $VLLM_ROOT"; else
  bad "vLLM       -- no PATCHED tree (\$VLLM_ROOT or vllm-port/vllm-src)"
  printf '       A checkout counts only if it carries the dStreamer patch\n'
  printf '       (vllm/v1/spec_decode/dstreamer.py). setup.sh downloads and patches one.\n'
  need "bash vllm-port/setup.sh"
fi

# ---- 2. the venv -----------------------------------------------------------------------
printf '\nENVIRONMENT\n'
if [ -n "$VENV" ]; then
  PYV="$("$VENV/bin/python" -V 2>&1)"
  ok "venv      $VENV  ($PYV)"
  for mod in torch vllm transformers; do
    v="$("$VENV/bin/python" -c "import $mod;print($mod.__version__)" 2>/dev/null)"
    [ -n "$v" ] && ok "  $mod $v" || { bad "  $mod  -- not importable in the venv"; need "$FIX_ENV"; }
  done
  # The kernels are the thing that silently goes missing: an editable install is only a path
  # hook, so vLLM can import perfectly and have no compiled objects behind it.
  if [ -n "$VLLM_ROOT" ]; then
    SO=$(find "$VLLM_ROOT/vllm" -name '*.so' 2>/dev/null | wc -l | tr -d ' ')
    [ "$SO" -gt 0 ] && ok "  compiled kernels under vllm/: $SO .so files" \
      || { bad "  NO .so files under $VLLM_ROOT/vllm -- vLLM imports but has no kernels"
           printf '       An editable install is only a path hook, so this imports fine and\n'
           printf '       cannot run. Install with VLLM_USE_PRECOMPILED=1.\n'
           need "$FIX_ENV"; }
  fi
else
  bad "venv       -- not found (vllm-port/.venv-vllm, <repo>/.venv-vllm, ../.venv-vllm, or \$VENV)"
  need "$FIX_ENV"
fi

# ---- 3. the verdict ---------------------------------------------------------------------
hr
if [ -z "$NEXT" ]; then
  printf '  READY. Next:\n\n'
  printf '    bash vllm-port/vllm_port/tests/run_tests.sh                # CPU unit tests\n'
  printf '    bash vllm-port/scripts/run_vllm_integration_tests.sh\n'
  printf '    bash vllm-port/scripts/benchmark_vllm_vs_dflash.sh --help  # the benchmark\n'
else
  printf '  NOT READY. Next:\n\n    %s\n' "$NEXT"
fi
hr
