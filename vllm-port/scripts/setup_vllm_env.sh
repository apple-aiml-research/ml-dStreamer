#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Set up the vLLM venv for dStreamer. Idempotent; safe to re-run. Normally called by
# vllm-port/setup.sh, which first clones and patches vLLM; standalone use:
#
#     bash vllm-port/scripts/setup_vllm_env.sh --gpu       # full, runnable GPU install
#     bash vllm-port/scripts/setup_vllm_env.sh             # CPU only (unit tests)
#     bash vllm-port/scripts/setup_vllm_env.sh --diagnose  # report state, change nothing
#
# The vLLM tree is $VLLM_ROOT, else vllm-port/vllm-src (scripts/_layout.sh). The venv is created at
# vllm-port/.venv-vllm unless $VENV points elsewhere. Pip uses its default index; set
# PIP_INDEX_URL to use a mirror.
#
# TWO PYTHON ENVIRONMENTS. vLLM needs transformers 5.x in THIS venv; the eager dStreamer code
# at the repo root pins transformers==4.51.0 (5.x restructures StaticCache) in the base env.
#
# Requires an NVIDIA driver new enough for CUDA 13 wheels (torch here is a cu130 build).
#
# ORDER MATTERS, and each step below guards a known install failure:
#   1. torch FIRST, held by a -c constraints file: packages like xgrammar declare a torch
#      dependency and would otherwise resolve torch to latest, against which vLLM's
#      precompiled kernels do not load.
#   2. vLLM with VLLM_USE_PRECOMPILED=1, never a source build (it needs a CUDA 13 toolkit and
#      a long csrc compile). The install log goes to a file and pip's OWN exit status is
#      checked: `pip ... | tail || die` checks tail's status and lets failures through.
#   3. The vLLM install can pull nvidia-nccl-cu12 over the cu13 wheel torch needs (same
#      install path), after which `import torch` fails with "undefined symbol:
#      ncclCommResume". Repaired by force-reinstalling torch's own NCCL requirement.
#   4. transformers LAST: xgrammar pins transformers<5 and silently downgrades it.
#   5. Verify in dependency order -- no check means anything until the one before it passes.

cd "$(dirname "$0")/.."
# A checkout copied from another machine is owned by a different uid, and git then refuses
# to read it ("detected dubious ownership"), which breaks vLLM's setup.py version lookup.
# Trust it for THIS script's child processes only, without touching the user's git config.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
DS_PORT_ROOT="$PWD"; . "$DS_PORT_ROOT/scripts/_layout.sh"

TRANSFORMERS_VERSION="${DS_TRANSFORMERS_VERSION:-5.15.0}"
TORCH_VERSION="${DS_TORCH_VERSION:-2.13.0}"

MODE=cpu
case "$1" in
  --gpu)      MODE=gpu ;;
  --diagnose) MODE=diagnose ;;
  ""|--cpu)   MODE=cpu ;;
  *) echo "usage: $0 [--gpu|--cpu|--diagnose]"; exit 2 ;;
esac

hr()  { printf '%s\n' "------------------------------------------------------------------------------"; }
say() { printf '  %s\n' "$*"; }
die() { hr; say "FAILED: $*"; exit 1; }

[ -n "$VENV" ] || VENV="$DS_PORT_ROOT/.venv-vllm"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
LOG_DIR="${TMPDIR:-/tmp}"
# pip, quietly, with its own exit status preserved (output goes to a log, not a pipe).
pip_q() { local log="$LOG_DIR/_ds_pip.log"; "$PIP" install -q "$@" >"$log" 2>&1 \
  || { tail -20 "$log" | sed 's/^/       /'; return 1; }; }

torch_imports() { "$PY" -c "import torch" >/dev/null 2>&1; }
# A bare directory named vllm on the path imports as an empty namespace package, so check
# for the real package (vllm.v1) rather than `import vllm` alone. Run outside any source tree.
vllm_imports()  { ( cd / && "$PY" -c "import vllm.v1, vllm; assert vllm.__version__" ) >/dev/null 2>&1; }

printf '==============================================================================\n'
say "dStreamer x vLLM setup   (mode: $MODE)"
say "port : $DS_PORT_ROOT"
say "vLLM : ${VLLM_ROOT:-NOT FOUND}"
say "venv : $VENV"
printf '==============================================================================\n'
[ -n "$VLLM_ROOT" ] || die "no patched vLLM checkout found. Run:  bash vllm-port/setup.sh"
command -v nvidia-smi >/dev/null 2>&1 \
  && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1 | sed 's/^/  GPU  : /' \
  || say "no nvidia-smi: CPU-only host"

if [ "$MODE" = diagnose ]; then
  hr
  if [ -x "$PY" ]; then
    "$PY" -c "import torch,transformers;print(f'  torch {torch.__version__} (CUDA {torch.version.cuda})'
 f' cuda_available={torch.cuda.is_available()}  transformers {transformers.__version__}')" 2>&1 | tail -2
    vllm_imports && say "import vllm OK" || say "import vllm FAILS"
  else
    say "no venv yet"
  fi
  hr; say "diagnose only; nothing changed."; exit 0
fi

# ---- 1. venv ---------------------------------------------------------------------------
hr; say "1. venv"
if [ ! -x "$PY" ]; then
  # uv first (--seed: a bare `uv venv` has no pip); python3 -m venv can exit 0 without
  # producing bin/python when ensurepip is missing, hence the -x checks.
  if command -v uv >/dev/null 2>&1 && uv venv --seed --python 3.12 "$VENV" >"$LOG_DIR/_ds_venv.log" 2>&1 \
       && [ -x "$PY" ]; then
    say "created with uv"
  else
    rm -rf "$VENV"
    python3 -m venv "$VENV" >"$LOG_DIR/_ds_venv.log" 2>&1 && [ -x "$PY" ] \
      || { tail -5 "$LOG_DIR/_ds_venv.log" | sed 's/^/       /'
           die "could not create a venv at $VENV. Install uv (https://docs.astral.sh/uv/) or python3-venv."; }
    say "created with python3 -m venv"
  fi
  [ -x "$PIP" ] || die "venv at $VENV has no pip"
  "$PIP" install -q --upgrade pip >/dev/null 2>&1 || true
else
  say "exists"
fi
say "$("$PY" -V 2>&1)"

# ---- 2. torch first, then vLLM's pure-python deps ---------------------------------------
hr; say "2. torch==$TORCH_VERSION, then dependencies under a constraints file"
pip_q "torch==$TORCH_VERSION" || die "torch install failed"
CONSTRAINTS="$VENV/dstreamer-constraints.txt"
printf 'torch==%s\n' "$TORCH_VERSION" > "$CONSTRAINTS"
# Enough to import vLLM's spec-decode and model layers from source (the CPU test path).
pip_q -c "$CONSTRAINTS" \
  cbor2 pyzmq numpy pydantic psutil regex tqdm pyyaml requests filelock \
  typing_extensions einops safetensors huggingface_hub aiohttp \
  openai openai_harmony pybase64 cachetools py-cpuinfo \
  prometheus_client llguidance xgrammar tblib fastapi ruff datasets \
  || die "dependency install failed"
TORCH_HAVE=$("$PY" -c "import torch;print(torch.__version__)" 2>/dev/null || echo none)
case "$TORCH_HAVE" in
  "$TORCH_VERSION"*) say "torch $TORCH_HAVE (pin held)" ;;
  *) die "torch is $TORCH_HAVE, expected $TORCH_VERSION" ;;
esac

# ---- 3. vLLM, precompiled --------------------------------------------------------------
hr; say "3. vLLM (VLLM_USE_PRECOMPILED=1)"
if [ "$MODE" != gpu ]; then
  say "CPU mode: skipped (the CPU tests read vLLM from the source tree)"
elif vllm_imports; then
  say "already installed: $("$PY" -c 'import vllm;print(vllm.__version__)' 2>/dev/null)"
else
  # setup.py derives its version and the precompiled-wheel commit from git. Supply both, so
  # the install never runs git: synced or unpacked trees have no usable .git, and a checkout
  # owned by another uid makes git refuse to run. The wheel commit is the patch's base commit
  # by definition.
  export VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_PRECOMPILED_WHEEL_COMMIT:-$(cat "$DS_PORT_ROOT/vllm_patches/BASE_COMMIT")}"
  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM:-0.28.1rc1.dev0+dstreamer}"
  export SETUPTOOLS_SCM_PRETEND_VERSION="$SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM"
  say "wheel commit $VLLM_PRECOMPILED_WHEEL_COMMIT, version $SETUPTOOLS_SCM_PRETEND_VERSION (no git needed)"
  # setuptools-scm's file finder ALSO walks up looking for a repository when it writes the
  # egg-info manifest. vllm-src has no .git, so it finds the repo that CONTAINS vllm-src --
  # and on a synced or copied checkout git refuses it ("dubious ownership"), failing the
  # build. Stop git at vllm-src, and tell setuptools-scm to ignore the enclosing roots.
  export GIT_CEILING_DIRECTORIES="$(dirname "$VLLM_ROOT")"
  _roots=""; _d="$(dirname "$VLLM_ROOT")"
  while [ "$_d" != "/" ]; do _roots="${_roots:+$_roots:}$_d"; _d="$(dirname "$_d")"; done
  export SETUPTOOLS_SCM_IGNORE_VCS_ROOTS="$_roots"
  VLLM_LOG="$LOG_DIR/_ds_vllm_install.log"
  ( cd "$VLLM_ROOT" && VLLM_USE_PRECOMPILED=1 "$PIP" install -e . ) >"$VLLM_LOG" 2>&1
  rc=$?
  [ $rc -eq 0 ] || { tail -40 "$VLLM_LOG" | sed 's/^/       /'; die "vLLM install failed (rc=$rc); log: $VLLM_LOG"; }
  say "installed; full log at $VLLM_LOG"
fi

# ---- 4. repair torch's NCCL ------------------------------------------------------------
hr; say "4. torch NCCL"
if torch_imports; then
  say "import torch OK"
else
  NCCL_REQ=$("$PY" - <<'P' 2>/dev/null
import pathlib, re, sysconfig
site = pathlib.Path(sysconfig.get_paths()["purelib"])
for d in site.glob("torch-*.dist-info"):
    for line in (d / "METADATA").read_text(errors="ignore").splitlines():
        m = re.match(r"Requires-Dist:\s*(nvidia-nccl[^\s;]*)", line)
        if m:
            print(m.group(1)); break
    break
P
)
  NCCL_REQ="${NCCL_REQ:-nvidia-nccl-cu13}"
  say "import torch fails; force-reinstalling $NCCL_REQ"
  pip_q --force-reinstall --no-deps "$NCCL_REQ" || die "NCCL reinstall failed"
  torch_imports || { "$PY" -c "import torch" 2>&1 | tail -3 | sed 's/^/       /'; die "import torch"; }
  say "repaired"
fi

# ---- 5. transformers last --------------------------------------------------------------
hr; say "5. transformers==$TRANSFORMERS_VERSION"
pip_q "transformers==$TRANSFORMERS_VERSION" || die "transformers install failed"

# ---- 6. verify, in dependency order ----------------------------------------------------
hr; say "6. verification"
MODE="$MODE" "$PY" - <<'P' || die "torch / transformers check"
import os, warnings; warnings.filterwarnings("ignore")
import torch, transformers
print(f"     torch        {torch.__version__} (CUDA {torch.version.cuda})")
print(f"     transformers {transformers.__version__}")
assert transformers.__version__.startswith("5."), (
    f"transformers is {transformers.__version__}; something downgraded it. Re-run.")
if os.environ["MODE"] == "gpu":
    assert torch.cuda.is_available(), "torch cannot see the GPU (driver too old for CUDA 13?)"
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print(f"     GPU          {torch.cuda.get_device_name(0)}; bf16 matmul "
          f"{(a @ a).float().sum().item():.3e}")
P
if [ "$MODE" = gpu ]; then
  vllm_imports || { "$PY" -c "import vllm" 2>&1 | tail -5 | sed 's/^/       /'; die "import vllm"; }
  # `import vllm` succeeds even when the precompiled kernels never landed (an editable install
  # is only a path hook); the flash-attn import chain is what fails then, with
  # "cannot import name ... from 'vllm.vllm_flash_attn' (unknown location)".
  "$PY" - <<'P' || die "vLLM has no compiled kernels. Set VLLM_PRECOMPILED_WHEEL_COMMIT (or
       VLLM_PRECOMPILED_WHEEL_LOCATION), then: $PIP uninstall -y vllm && re-run"
import sys
try:
    from vllm.v1.attention.backends.fa_utils import get_flash_attn_version  # noqa: F401
    from vllm.vllm_flash_attn import flash_attn_varlen_func  # noqa: F401
except Exception as exc:
    print(f"     flash-attn import chain BROKEN: {type(exc).__name__}: {exc}")
    sys.exit(1)
print("     flash-attn   OK")
P
  ( cd "$VLLM_ROOT" && "$PY" - <<'P' ) || die "dStreamer is not wired into this vLLM (patch not applied?)"
import warnings; warnings.filterwarnings("ignore")
import vllm
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.registry import _SPECULATIVE_DECODING_MODELS
from vllm.v1.spec_decode.dstreamer import DStreamerProposer  # noqa: F401
assert hasattr(SpeculativeConfig, "use_dstreamer"), "speculative config edits missing"
assert "DStreamerDraftModel" in _SPECULATIVE_DECODING_MODELS, "registry entry missing"
print(f"     vllm         {vllm.__version__}; dstreamer wired")
P
fi

hr
say "SETUP OK. Next:"
say "  bash vllm-port/vllm_port/tests/run_tests.sh          # CPU unit tests"
say "  bash vllm-port/scripts/run_vllm_integration_tests.sh"
[ "$MODE" = gpu ] && say "  bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <path/to/adapter.pt>"
say ""
say "If 'import torch' later fails with ncclCommResume, something reinstalled"
say "nvidia-nccl-cu12 -- re-run this script. Optional per-host exports (e.g. LD_LIBRARY_PATH)"
say "can go in vllm-port/.vllm_env.sh, which the run scripts source."
printf '==============================================================================\n'
