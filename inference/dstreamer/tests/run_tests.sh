#!/usr/bin/env bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# CPU test gate -- no GPU, no checkpoint, no model download. ~20 seconds.
#
#     bash inference/dstreamer/tests/run_tests.sh
#
# Runs the decode-loop exactness suite three times: clean, and twice with a deliberately
# corrupted packer. The fault arms are not ceremony -- they are what separates "the tests
# pass" from "the tests would notice". Both injected bugs must be CAUGHT; if a fault arm
# passes silently, the suite is not exercising the pack and its green result means
# nothing.
#
# For the real proof on a 4B model with a trained adapter, see verify_exactness.py --
# that needs a GPU and takes minutes, which is exactly why this exists.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=""          # force CPU: faster here, and fully deterministic

T=inference/dstreamer/tests
fail=0
run() {
    local label=$1; shift
    printf "  %-34s " "$label"
    if "$@" >/tmp/zst_test.log 2>&1; then echo "OK"; else echo "*** FAILED ***"; tail -25 /tmp/zst_test.log; fail=1; fi
}

echo "=============================================================="
echo "  dStreamer inference -- CPU test gate (fp64, tiny model)"
echo "=============================================================="
# The structural claim: adapter parameters never enter the target forward, so the verify
# logits are bit-exact with stock Qwen3. This is WHY losslessness holds, as opposed to
# verify_exactness.py which measures THAT it holds on some prompts.
run "verify path == vanilla Qwen3" python3 $T/test_verify_is_pure_base.py
run "fault: target weight nudged"  python3 $T/test_verify_is_pure_base.py --inject-bug

run "exactness"                  python3 $T/test_decode_spec.py
run "fault: pack disabled"       python3 $T/test_decode_spec.py --inject-bug skip-pack
run "fault: pack off by one"     python3 $T/test_decode_spec.py --inject-bug pack-off-by-one
echo "=============================================================="
if [ "$fail" -eq 0 ]; then
    echo "  PASSED -- exactness holds, and the suite proved it can go red"
else
    echo "  *** FAILED ***"
fi
echo "=============================================================="
exit "$fail"
