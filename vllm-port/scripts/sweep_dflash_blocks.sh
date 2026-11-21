#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# dStreamer against DFlash at EVERY block size, at fixed concurrencies (default batch 32/64).
#
#     bash scripts/sweep_dflash_blocks.sh --adapter <path/to/adapter.pt>  # blocks 4/8/16, batch 32/64
#     (unrecognised flags, --adapter included, are forwarded to benchmark_vllm_vs_dflash.sh)
#     bash scripts/sweep_dflash_blocks.sh --blocks "4 16"      # block = 1 bonus + num_spec
#     bash scripts/sweep_dflash_blocks.sh --specs "3 7 15"    # num_speculative_tokens directly
#     bash scripts/sweep_dflash_blocks.sh --gpu-id 1
#
# TWO WAYS TO SAY THE SAME THING, because the naming invites an off-by-one. A DFlash "block" is
# the whole verify window: 1 bonus token plus num_speculative_tokens drafted after it. So the
# published z-lab/Qwen3-4B-DFlash-b16 runs num_spec=15, and K -- the number of query tokens the
# target verifies -- equals the block size. dStreamer's K=4 comes from gamma=3 the same way.
#   --blocks "4 8 16"   ==   --specs "3 7 15"   ==   K of 4, 8, 16
# This is NOT vLLM's cache_config.block_size (the KV paging granularity), which is unrelated
# and untouched here.
#
# 15 IS THE CEILING FOR THIS CHECKPOINT. b16 was trained on a 16-token block, so num_spec above
# 15 asks for positions it never saw. The script refuses rather than producing quiet garbage.
#
# WHY THIS EXISTS
# dStreamer at K=4 against DFlash-b16 at K=16 is a fair CONFIGURATION comparison (both at their
# intended settings) but not a fair method comparison. The verify pass is 4x wider on one side:
# K=16 is nearly free while the GPU is latency-bound and costs 4x the marginal compute once it
# is not.
#
# So a comparison at a given concurrency is only meaningful against DFlash at ITS best block
# size for that concurrency, not just at 16. This sweeps DFlash's block size at the chosen
# concurrencies and reports whether dStreamer leads at each.
#
# WHAT THIS IS NOT
# `--dflash-spec 3` runs the b16 CHECKPOINT drafting only 3 tokens. It is not a natively
# trained b4 model. Per-position acceptance at positions 1-3 should be essentially unchanged
# (same model, same first predictions), so tok/iter at K=4 should be close to what a native b4
# gives -- but a model trained for a 4-token block could concentrate capacity there and do
# slightly better. If z-lab publishes b4/b8 checkpoints, pass them with --dflash-model-<n>.
#
# EACH BLOCK SIZE GETS ITS OWN FULL RUN, baseline and dStreamer included. That triples the
# baseline/dStreamer work, and it is deliberate: a within-run baseline is the only valid
# denominator, and re-measuring dStreamer three times turns this into a free reproducibility
# check. The report below flags it if those repeats disagree.

set -e
DS_CALLER_PWD="${DS_CALLER_PWD:-$PWD}"; export DS_CALLER_PWD
cd "$(dirname "$0")/.."
# Resolve relative path arguments from the caller's directory (this script cd's into vllm-port/).
in_path()  { case "$1" in ""|/*) printf '%s' "$1" ;; *) if [ -e "$DS_CALLER_PWD/$1" ]; then printf '%s' "$DS_CALLER_PWD/$1"; else printf '%s' "$1"; fi ;; esac; }
out_path() { case "$1" in ""|/*) printf '%s' "$1" ;; *) printf '%s' "$DS_CALLER_PWD/$1" ;; esac; }
DS_ROOT="$PWD"

BLOCKS="4 8 16"
SPECS=""
BATCHES="32 64"
GPU_ARG=""
PPS=16
OUTDIR="$DS_ROOT/dflash_block_sweep"
EXTRA=""

while [ $# -gt 0 ]; do
  case "$1" in
    --blocks)      BLOCKS="$2"; SPECS=""; shift 2 ;;
    --specs)       SPECS="$2"; BLOCKS=""; shift 2 ;;
    --batch-sizes) BATCHES="$2"; shift 2 ;;
    --gpu-id)      GPU_ARG="--gpu-id $2"; shift 2 ;;
    --prompts-per-seq) PPS="$2"; shift 2 ;;
    --outdir)      OUTDIR="$2"; shift 2 ;;
    *)             EXTRA="$EXTRA $1"; shift ;;
  esac
done
OUTDIR=$(out_path "$OUTDIR")

# Normalise both spellings to a list of K (== block == 1 + num_spec).
if [ -n "$SPECS" ]; then
  BLOCKS=""
  for sp in $SPECS; do BLOCKS="$BLOCKS $((sp + 1))"; done
fi
for B in $BLOCKS; do
  if [ "$B" -gt 16 ]; then
    echo "REFUSING: block $B (num_spec $((B - 1))) exceeds the b16 checkpoint's trained"
    echo "  window of 16. It would draft positions the model never saw, and the result would"
    echo "  look like a measurement. Use a natively larger checkpoint instead."
    exit 2
  fi
  [ "$B" -ge 2 ] || { echo "REFUSING: block $B means no drafted tokens at all"; exit 2; }
done

mkdir -p "$OUTDIR"
hr() { printf '%s\n' "------------------------------------------------------------------------------"; }

printf '==============================================================================\n'
printf '  DFlash block-size sweep vs dStreamer at batch %s\n' "$BATCHES"
printf '    dflash blocks : %s  (K, i.e. 1 bonus + num_spec)\n' "$BLOCKS"
printf '    -> num_spec   :%s\n' "$(for b in $BLOCKS; do printf ' %s' $((b-1)); done)"
printf '    dstreamer     : K=4 (gamma=3) throughout -- the trained adapter\n'
printf '    results       : %s\n' "$OUTDIR"
printf '==============================================================================\n'

for B in $BLOCKS; do
  SPEC=$((B - 1))
  hr
  printf '  DFlash block %s  (--dflash-spec %s)\n' "$B" "$SPEC"
  hr
  # VLLM_DSTREAMER_PROFILE stays on so the draft-cost column is populated in every run;
  # it is our own variable, so vLLM logs "Unknown vLLM environment variable" -- harmless.
  VLLM_DSTREAMER_PROFILE=1 bash "$DS_ROOT/scripts/benchmark_vllm_vs_dflash.sh" \
    --arms "baseline dstreamer dflash" \
    --dflash-spec "$SPEC" \
    --batch-sizes "$BATCHES" \
    --prompts-per-seq "$PPS" \
    --out "$OUTDIR/block_${B}.json" \
    $GPU_ARG $EXTRA 2>&1 | tail -40
  printf '  -> %s\n' "$OUTDIR/block_${B}.json"
done

hr
printf '  COMBINED\n'
hr
python3 "$DS_ROOT/scripts/summarize_dflash_blocks.py" "$OUTDIR"
