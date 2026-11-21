#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Verify the GPU stack end to end after setup. Changes nothing.
#
#     bash vllm-port/scripts/verify_vllm_gpu.sh
#
# Checks, in the order that matters:
#   1. the optional .vllm_env.sh exports are in effect (they are NOT inherited by new shells)
#   2. torch sees the GPU
#   3. a real matmul runs -- cuda.is_available() can be True while kernels still fail
#   4. transformers is still 5.x (the vLLM editable install renegotiates many pins and
#      xgrammar declares transformers<5, so this is worth re-checking every time)
#   5. vllm imports, and the dstreamer port is registered and wired
#
# Every failure prints what to do about it rather than just a traceback.

cd "$(dirname "$0")/.."
DS_ROOT="$PWD"   # vllm-port/
DS_PORT_ROOT="$DS_ROOT"; . "$DS_ROOT/scripts/_layout.sh"
[ -n "$VENV" ] || { echo "FATAL: no venv found; run vllm-port/scripts/setup_vllm_env.sh --gpu"; exit 1; }
PY="$VENV/bin/python"

# Optional per-host exports (e.g. a CUDA forward-compat LD_LIBRARY_PATH) are required by
# every process touching the GPU and are not inherited by new shells, so source them here.
if [ -f "$DS_ROOT/.vllm_env.sh" ]; then
  . "$DS_ROOT/.vllm_env.sh"
  echo "  sourced .vllm_env.sh"
else
  echo "  no .vllm_env.sh (fine if torch already matches the driver)"
fi

printf '==============================================================================\n'
printf '  GPU stack verification\n'
printf '    venv : %s\n' "$VENV"
printf '    vLLM : %s\n' "${VLLM_ROOT:-not found}"
printf '==============================================================================\n'

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null \
  | head -1 | sed 's/^/  driver: /'
echo "  LD_LIBRARY_PATH: ${LD_LIBRARY_PATH:-(unset)}"
echo "------------------------------------------------------------------------------"

"$PY" - <<'PYCHK'
import sys, warnings
warnings.filterwarnings("ignore")

def fail(msg, fix):
    print(f"\n  FAILED: {msg}\n  FIX: {fix}")
    sys.exit(1)

import torch
print(f"  torch          {torch.__version__}  (built for CUDA {torch.version.cuda})")

import transformers
print(f"  transformers   {transformers.__version__}")
if not transformers.__version__.startswith("5."):
    fail(
        f"transformers is {transformers.__version__}; vLLM needs >=5.10.4",
        "the editable install or xgrammar downgraded it -- reinstall with\n"
        "       <venv>/bin/pip install 'transformers==5.15.0'",
    )

print(f"  cuda available {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    fail(
        "torch cannot see the GPU",
        "the torch CUDA 13 build needs a newer driver than this host has (or a CUDA\n"
        "       forward-compat LD_LIBRARY_PATH, which can go in vllm-port/.vllm_env.sh)",
    )
print(f"  GPU            {torch.cuda.get_device_name(0)}")

# is_available() can be True while kernels fail to load, so run something real.
try:
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    out = (a @ a).float().sum().item()
    print(f"  bf16 matmul    OK  (checksum {out:.3e})")
except Exception as e:
    fail(f"a GPU matmul raised {type(e).__name__}: {e}",
         "CUDA initialises but kernels do not load -- usually a compat/driver mismatch.")

import vllm
print(f"  vllm           {vllm.__version__}")

from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.qwen3_dstreamer import default_depth_map
from vllm.model_executor.models.registry import _SPECULATIVE_DECODING_MODELS
from vllm.v1.spec_decode.dstreamer import DStreamerProposer  # noqa: F401

if not hasattr(SpeculativeConfig, "use_dstreamer"):
    fail("SpeculativeConfig has no use_dstreamer",
         "vllm/config/speculative.py is missing the dstreamer edits -- re-apply the patch.")
if "DStreamerDraftModel" not in _SPECULATIVE_DECODING_MODELS:
    fail("DStreamerDraftModel is not in the model registry",
         "vllm/model_executor/models/registry.py is missing its entry -- re-apply the patch.")

dm = default_depth_map(8, 36)
print(f"  dstreamer      wired; depth_map(8,36) = {dm}")
assert dm == [0, 4, 8, 12, 16, 20, 24, 28], f"unexpected depth map {dm}"

# The runner dispatch is what actually routes method="dstreamer" to our proposer; a
# missing branch here means vLLM would silently fall through to another drafter.
import inspect
from vllm.v1.worker import gpu_model_runner
src = inspect.getsource(gpu_model_runner)
n_refs = src.count("DStreamerProposer")
n_gates = src.count("use_dstreamer")
print(f"  runner wiring  {n_refs} DStreamerProposer refs, {n_gates} use_dstreamer gates")
if n_refs < 8 or n_gates < 4:
    fail(f"gpu_model_runner.py has only {n_refs} refs / {n_gates} gates (expected >=8 / >=4)",
         "the runner edits are incomplete -- re-apply the patch.")
print("\n  ALL CHECKS PASSED")
PYCHK
rc=$?
echo "------------------------------------------------------------------------------"
if [ $rc -eq 0 ]; then
  echo "  Next:"
  echo "    bash vllm-port/scripts/run_vllm_integration_tests.sh   # unit tests"
  echo "    bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <path/to/adapter.pt>"
else
  echo "  Verification failed; see FIX above."
fi
printf '==============================================================================\n'
exit $rc
