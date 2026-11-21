#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# All vLLM-integration unit tests. CPU only -- no GPU, no vLLM install, no checkpoint.
#
#     bash vllm_port/tests/run_tests.sh
#
# These gate the port BEFORE any of it touches a GPU. Each one is the reference for a
# claim the vLLM implementation has to keep true, and each fault-injects itself so a
# test that has stopped testing anything says so instead of passing quietly.
#
# WHY CPU-ONLY IS ENOUGH FOR THESE
# Every failure mode in this port degrades ACCEPTANCE, not correctness: the verify path is
# pure base model, so a mis-wired adapter proposes valid-but-bad tokens and the output
# stays exactly right while the speedup evaporates. So the things worth testing early are
# (a) the attention algebra and (b) the integer bookkeeping -- both exactly checkable here
# in float64 against decode_spec. What genuinely needs the GPU is cudagraph capture and the
# end-to-end acceptance rate, and neither can be faked, so neither is faked.

set -e
cd "$(dirname "$0")/../.."
REPO="$PWD"
# BOTH TREES ON THE PATH. vllm-port/ holds the port; the repo root holds the eager
# implementation the parity tests validate against. The package names do not collide by
# design -- nothing here is under `inference.dstreamer` or `common`, so having both on
# PYTHONPATH cannot shadow either.
DS_PORT_ROOT="$REPO"        # set explicitly: _layout.sh honours an inherited value, and a
. "$REPO/scripts/_layout.sh"  # stale one from a calling script would resolve the wrong tree
ZS="$DSTREAMER_ROOT"
[ -n "$ZS" ] || { echo "FATAL: no inference/dstreamer/modeling.py above $REPO.
  The parity tests import the real DiffSpecAdapterLayer rather than vendoring a copy,
  so the two cannot drift -- run this from a full dStreamer checkout."; exit 1; }
export PYTHONPATH="$REPO:$ZS"
echo "  repo      : $REPO"
echo "  dStreamer : $ZS"

# THE INTERPRETER IS RESOLVED, NOT ASSUMED. A bare `python` is Python 2.7 on some stock
# systems, where every test dies with "SyntaxError: def main() -> int", a message that points
# at the test file rather than at the interpreter. Prefer the project venv (it alone has torch, so the parity tests can run at
# all), then python3, and fall back to python only if neither exists.
PY=""
for c in "$VENV/bin/python" "$(command -v python3)" "$(command -v python)"; do
  [ -n "$c" ] && [ -x "$c" ] && { PY="$c"; break; }
done
[ -n "$PY" ] || { echo "FATAL: no Python interpreter found."; exit 1; }
echo "  python    : $PY ($("$PY" -V 2>&1))"
case "$("$PY" -V 2>&1)" in
  "Python 2"*) echo "  WARNING: Python 2 -- every test will fail to parse. Install python3 or
           build the venv (scripts/setup_vllm_env.sh)." ;;
esac

run() {
  echo ""
  echo "=============================================================================="
  echo "  $1"
  echo "=============================================================================="
  "$PY" "vllm_port/tests/$2"
}

run "attention split is exact          -- the port computes adapter attention as two
  attentions merged by log-sum-exp, because target KV is paged and read-only while the
  mask KV is transient. Proves that equals the eager dense concat." \
    test_attention_split.py

run "adapter layer parity              -- same claim, but through a REAL
  DiffSpecAdapterLayer: projections, q/k norms, RoPE, o_proj, SwiGLU, both residuals.
  Strict in float64; the shipped float32 softmax is bounded at one ULP." \
    test_adapter_parity.py

run "bookkeeping under variable acceptance -- geometric per-row acceptance, then asserts
  vLLM's (seq_lens - num_rejected) and mask positions equal decode_spec's post-pack
  frontier. This is where a silent acceptance-killer would live." \
    test_bookkeeping_sim.py

run "fp8 KV quantization               -- pins vLLM's exact scheme (per-tensor, scale 1.0,
  SATFINITE) so the next adapter can be trained against it, and guards the clamp that
  torch would otherwise turn into NaN." \
    test_kv_quant.py

run "MASK token id crosses training->serving -- the converter's mask id must equal the one
  training used (vocab_size - 1), NOT the tokenizer's pad id. Getting this wrong raises
  nothing and collapses acceptance." \
    test_converter_mask_id.py

run "V2 speculator wiring              -- gates, dispatch, KV sharing, the n_mask vs
  num_speculative_tokens invariant, and that every referenced API actually exists. A
  plausible name that is absent fails at the first window, not at import." \
    test_v2_speculator_wiring.py

run "gpt-oss attention sinks survive the split -- gpt-oss adds a learned sink logit to the
  softmax denominator. Our adapter attention is paged + local merged by LSE, so the sink must
  apply ONCE to the combined denominator. vLLM's flash-attn accepts s_aux= (the sink), which
  runs and is wrong by ~1e-3 -- an error that reads as an undertrained adapter. Both facts
  asserted, for the merge form AND for the sigmoid(lse - sink) form actually shipped." \
    test_gptoss_sink_merge.py

run "gpt-oss converter                 -- 13 tensors/layer, 105 total and 59.1M params,
  which is what pins adapter_q_heads at 8 rather than 64. Plus arch detection by marker, the
  eager->vLLM rename (bijective, values carried), and the endpoint-inclusive depth map over
  FULL-attention layers -- the Qwen3 stride rule is shown to tap SLIDING layers, which read a
  128-token window instead of the prefix and say nothing." \
    test_gptoss_converter.py

run "gpt-oss draft model wiring        -- reads the real vLLM source: the sink applied after
  the merge and s_aux never passed, the ungated MLP, no per-head norms, taps checked against
  layer_types. Also RUNS resolve_target_attn_layer_names, and demonstrates that the old Qwen3
  template resolved to a name gpt-oss does not have (attn.attn, not self_attn.attn)." \
    test_gptoss_wiring.py

run "draft local-window read (opt-in)  -- the adapter's context read is O(context) and
  dominates the draft on long generations; a local window caps it to O(W) while keeping
  zero draft KV. Proves windowing the paged read alone equals a full attention over the
  truncated context. Default (window 0) is the unchanged full read." \
    test_draft_window.py

run "coding pass@1 scorer            -- HumanEval + MBPP score by EXECUTING the model's
  code against unit tests, the one scorer that runs model output rather than matching it.
  Checks every tier (correct/wrong/syntax/no-code/timeout, both check() and bare-assert
  shapes) so a broken scorer cannot masquerade as a weak adapter." \
    test_code_scorer.py

run "the overhead report's ceiling      -- the verify pass is K tokens wide, so tok/iter is
  only the ceiling while the GPU is latency-bound, so the report charges the verify pass its
  real width. Drives the shipped report block on a 1/8/32/128 sweep fixture." \
    test_overhead_report.py
echo ""
echo "=============================================================================="
echo "  ALL vLLM-INTEGRATION UNIT TESTS PASSED"
echo ""
echo "  Proven here (CPU, float64, no checkpoint):"
echo "    - adapter attention splits exactly into paged + local, merged by LSE"
echo "    - the target-region mask is UNIFORM across query rows, so stock"
echo "      PagedAttention serves it; no custom tree-mask kernel is needed"
echo "    - vLLM bookkeeping == decode_spec under ragged acceptance"
echo "    - num_speculative_tokens = K-1 = 3 (mask slot 0's logits are discarded)"
echo "    - fp8 e4m3, per-tensor, scale 1.0; e4m3 beats e5m2 on RMSNorm'd K"
echo "    - the draft config's MASK id == training's (vocab_size - 1), not the pad id"
echo "    - gpt-oss: the sink joins the COMBINED denominator (s_aux would be wrong by 1e-3),"
echo "      the adapter is 8 q heads / rank 256 / biased / ungated, and its taps are the"
echo "      full-attention layers [1,5,7,11,13,17,19,23] -- not a stride over all 24"
echo ""
echo "  NOT covered here, needs a GPU + built vLLM:"
echo "    - kv_sharing_target_layer_name resolving a DRAFT layer onto a TARGET layer"
echo "    - validate_same_kv_cache_group (KeyError without the override)"
echo "    - cudagraph capture of the two-part attention"
echo "    - end-to-end ACCEPTANCE RATE vs the eager harness, which is the only test"
echo "      that can distinguish a correct port from a silently broken one"
echo "=============================================================================="
