#!/usr/bin/env bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# ONE COMMAND. Verifies the dStreamer inference package end to end on a GPU.
#
#     ADAPTER=<path/to/adapter.pt> GPU=0 bash inference/dstreamer/verify_all.sh
#
# Everything in tests/ runs on a tiny random model in fp64 -- necessary but not
# sufficient, because a mask bug that only affects long left-padded prompts is invisible
# at hidden_size=32. This runs the real 4B model with a trained adapter and checks the
# numbers against reference values (tests/_rollup.py).
#
# Options:
#     GPU=3            device (default 0)
#     FULL=1           arm C over the full GSM8K test set at max_new=512 (~40 min extra)
#     SKIP_CPU=1       skip the CPU suite
#     ADAPTER=/path    trained adapter checkpoint (required)
set -uo pipefail          # NOT -e: a failing arm must still reach the rollup
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=.
: "${GPU:=0}"
: "${MODEL:=Qwen/Qwen3-4B}"
: "${K:=4}"
: "${NMASK:=4}"
: "${OUTDIR:=/tmp/dstreamer_release}"
: "${FULL:=0}"
: "${SKIP_CPU:=0}"
: "${ADAPTER:?set ADAPTER=<path/to/adapter.pt> (a trained dStreamer adapter checkpoint)}"
mkdir -p "$OUTDIR"
LOG="$OUTDIR/verify_all.log"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

Z=inference/dstreamer
banner() { echo; echo "=============================================================="; echo "  $*"; echo "=============================================================="; }
STATUS=0
declare -a RESULTS
step() { local l=$1; shift; banner "$l"; if "$@"; then RESULTS+=("PASS  $l"); else RESULTS+=("FAIL  $l"); STATUS=1; fi; }

echo "dStreamer inference verification"
echo "GPU=$GPU FULL=$FULL OUTDIR=$OUTDIR"

# ---- 1. CPU suite: structural losslessness + decode exactness + 3 fault injections -----
if [ "$SKIP_CPU" != "1" ]; then
    step "CPU SUITE (fp64 tiny model, ~25s)" \
        env CUDA_VISIBLE_DEVICES="" bash $Z/tests/run_tests.sh
fi

export CUDA_VISIBLE_DEVICES="$GPU"
[ -f "$ADAPTER" ] || { echo "ADAPTER=$ADAPTER does not exist"; exit 1; }
COMMON=(--model "$MODEL" --adapter-ckpt "$ADAPTER" --window-size "$K" --n-mask "$NMASK")

# ---- 2. fp32 token exactness -- the citable losslessness evidence ----------------------
# Must be 0 DIVERGE. 'prefix' is expected: dStreamer overshoots max_new_tokens by up to K-1
# because it accepts a whole window before checking the limit.
step "EXACTNESS fp32, no stops (expect 0 DIVERGE)" \
    python3 $Z/verify_exactness.py "${COMMON[@]}" \
        --batch-size 32 --n-batches 4 --max-new-tokens 256 \
        --dtype fp32 --output "$OUTDIR/exact_fp32.json"

# ---- 3. fp32 exactness with stop markers ----------------------------------------------
# AR and dStreamer run byte-identical stop logic, so this should be 64/0/0: both halt at the same
# marker rather than AR running to the token limit. acc_len is lower because rows
# finish early -- expected, not a regression.
step "EXACTNESS fp32, stop markers (expect 64 exact / 0 / 0)" \
    python3 $Z/verify_exactness.py "${COMMON[@]}" \
        --batch-size 32 --n-batches 2 --max-new-tokens 256 \
        --dtype fp32 --stop --output "$OUTDIR/exact_fp32_stops.json"

# ---- 4. bf16 speedup ---------------------------------------------------------------------
if [ "$FULL" = "1" ]; then NB=19; BS=64; MNT=512; else NB=4; BS=64; MNT=256; fi
step "SPEEDUP bf16 (B=$BS x $NB, max_new=$MNT)" \
    python3 $Z/benchmark_speedup.py "${COMMON[@]}" \
        --batch-size "$BS" --n-batches "$NB" --max-new-tokens "$MNT" \
        --dtype bf16 --packer gather --output "$OUTDIR/speedup_bf16.json"

# ---- 5. rollup: compare against the reference values ------------------------------------
banner "ROLLUP -- measured vs reference"
python3 $Z/tests/_rollup.py "$OUTDIR"
R=$?; [ "$R" -eq 0 ] || STATUS=1

echo
echo "=============================================================="
echo "  STEP RESULTS"
echo "=============================================================="
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo "  $([ "$R" -eq 0 ] && echo PASS || echo FAIL)  ROLLUP"
echo
[ "$STATUS" -eq 0 ] && echo "  RELEASE PACKAGE VERIFIED" || echo "  *** SOMETHING FAILED -- see above ***"
echo "  full log: $LOG"
echo "=============================================================="
exit "$STATUS"
