#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Every dStreamer/vLLM integration test, across both environments. CPU only.
#
#     bash vllm-port/scripts/run_vllm_integration_tests.sh
#
# TWO ENVIRONMENTS ARE REQUIRED, not a convenience:
#   * the eager benchmark harness is pinned to transformers==4.51.0, because 5.x
#     restructures StaticCache and breaks contiguous_kv.py's one-buffer views;
#   * vLLM requires transformers>=5.10.4 (requirements/common.txt).
# The split-attention math therefore lives in vllm_port/split_attention.py,
# which imports neither vllm nor transformers, so ONE implementation is shared and tested
# once rather than a vLLM copy drifting from the reference it must match.
#
# The vLLM port itself is not bound by the 4.51 pin: it does not use contiguous_kv at all.

set -e
cd "$(dirname "$0")/.."          # vllm-port/
DS_ROOT="$PWD"
DS_PORT_ROOT="$DS_ROOT"; . "$DS_ROOT/scripts/_layout.sh"
# _layout.sh resolves the venv DIRECTORY, but this script invokes the interpreter directly
# ("$VENV" -m unittest), so convert. The empty case is guarded deliberately: "" would form
# "/bin/python", which EXISTS on many images, and the suite would then run green under the
# system interpreter without vLLM -- the silent-wrong-interpreter failure that
# vllm_port/venv.py also guards against.
[ -n "$VLLM_ROOT" ] || { echo "FATAL: no vLLM checkout found (set VLLM_ROOT)"; exit 1; }
[ -n "$VENV" ] && VENV="$VENV/bin/python"
[ -x "$VENV" ] || VENV=""

# Optional per-host exports (e.g. LD_LIBRARY_PATH), required by every GPU process.
[ -f "$DS_ROOT/.vllm_env.sh" ] && . "$DS_ROOT/.vllm_env.sh"


echo "=============================================================================="
echo "  PART 1/2  dStreamer reference tests   (base env, transformers 4.51)"
echo "=============================================================================="
bash vllm_port/tests/run_tests.sh

echo ""
echo "=============================================================================="
echo "  PART 2/2  vLLM-side tests             (venv, transformers 5.15, torch 2.13)"
echo "=============================================================================="
if [ -z "$VENV" ]; then
  echo "  FAILED: no vLLM venv found (vllm-port/.venv-vllm, <repo>/.venv-vllm,"
  echo "          ../.venv-vllm beside the repo, or \$VENV)."
  echo "  Create it with:  bash vllm-port/scripts/setup_vllm_env.sh   (--gpu for a GPU host)"
  exit 1
fi
cd "$VLLM_ROOT"
# THE LIST IS EXPLICIT, so a file added to the port and not added here is UNLINTED. Every
# vLLM-side file the port touches belongs here.
"$VENV" -m ruff check \
  vllm/model_executor/models/qwen3_dstreamer.py \
  vllm/model_executor/models/gptoss_dstreamer.py \
  vllm/v1/spec_decode/dstreamer.py \
  vllm/v1/worker/gpu/spec_decode/dstreamer/speculator.py \
  vllm/config/speculative.py \
  vllm/v1/worker/gpu_model_runner.py \
  tests/v1/spec_decode/test_dstreamer.py \
  tests/v1/spec_decode/test_dstreamer_config.py
"$VENV" -m unittest \
  tests/v1/spec_decode/test_dstreamer.py \
  tests/v1/spec_decode/test_dstreamer_config.py

echo ""
echo "=============================================================================="
echo "  ALL INTEGRATION TESTS PASSED"
echo ""
echo "  Verified on CPU, no GPU / checkpoint / vLLM build:"
echo "    - adapter attention == paged + local merged by LSE            (fp64)"
echo "    - the real DiffSpecAdapterLayer agrees, incl. GQA + empty span"
echo "    - the vLLM implementation agrees over a SIMULATED paged cache"
echo "      with a shuffled block table and ragged sequence lengths"
echo "    - bookkeeping == decode_spec under geometric per-row acceptance"
echo "    - num_speculative_tokens = K-1 = 3; lookahead slots = 3"
echo "    - fp8 e4m3 scheme pinned"
echo ""
echo "  NOT verified -- needs a GPU and a built vLLM:"
echo "    - kv_sharing resolving a draft layer onto a target layer at runtime"
echo "    - cudagraph capture of the two-part attention"
echo "    - the flash-attn paged path (only the dense reference ran here)"
echo "    - END-TO-END ACCEPTANCE RATE vs the eager harness, which is the only"
echo "      test that separates a correct port from a silently broken one"
echo "=============================================================================="
