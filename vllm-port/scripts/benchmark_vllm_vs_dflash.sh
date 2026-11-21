#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Head-to-head under vLLM: no-speculation baseline vs dStreamer vs DFlash.
#
#     B=vllm-port/scripts/benchmark_vllm_vs_dflash.sh
#     bash $B --adapter <path/to/dstreamer-qwen3-4b-adapter.pt>          # cudagraphs ON
#     bash $B --adapter <path/to/adapter.pt> --eager                     # cudagraphs OFF
#     bash $B --adapter <path/to/adapter.pt> --arms dstreamer            # one arm
#     bash $B --adapter <path/to/adapter.pt> --arms "baseline dstreamer dflash:3 dflash:15 eagle3" \
#         --eagle AngelSlim/Qwen3-4B_eagle3   # DFlash at block 4 AND 16 in one job (dflash:N = N drafted)
#     bash $B --adapter <path/to/adapter.pt> --n-prompts 64 --max-tokens 512
#     bash $B --adapter <path/to/adapter.pt> --prompts-file <prompts.jsonl>
#         # pre-rendered prompts, REQUIRED for gpt-oss: its chat template bakes today's date
#         # into the system block, so re-rendering serves a prefix the adapter never trained on
#         # and acceptance drops with nothing raising. See scripts/render_gptoss_prompts.py.
#
# Other flags: --target --dataset --batch-sizes --draft-window --thinking --eagle <ckpt>
#   --dflash <ckpt> --repeats --parallel --gpu-id --out (see the argument parser below).
# Assumes `bash vllm-port/setup.sh` has succeeded.
#
# CUDAGRAPHS ARE ON BY DEFAULT HERE, and that is the whole point of this script existing
# separately from run_dstreamer_vllm.sh. That script forces enforce_eager so a
# first-contact failure is unambiguous; with eager on, every adapter window pays full
# Python and kernel-launch overhead, which is exactly the cost dStreamer exists to remove.
# Benchmarking under enforce_eager would measure the overhead instead of the method.
#
# WHAT THE ARMS ARE FOR
#   baseline   no speculation. The denominator. Without it a tok/s number means nothing,
#              and it must be measured on THIS machine in THIS session -- a remembered
#              baseline from another run silently absorbs every environmental difference.
#   dstreamer  the adapter reading the target's paged KV. K=4, so 3 drafted tokens.
#   dflash     z-lab/Qwen3-4B-DFlash-b16, the published Qwen3-4B draft.
#
# A FAIRNESS POINT THAT MUST NOT BE BURIED
# DFlash-b16 drafts a 16-token block; dStreamer at K=4 drafts 3. tok/iter is therefore NOT
# comparable between them -- it rewards drafting more per window regardless of cost. The
# ranking column is wall-clock decode tok/s, which prices the draft. dStreamer's K is a
# knob; if DFlash wins on tok/s, sweeping K is the response, not a different metric.

set -e
# --help before any environment check, so it works on a machine with nothing set up yet.
case " $* " in *" -h "*|*" --help "*)
  awk 'NR > 6 && /^#/ { sub(/^# ?/, ""); print; next } NR > 6 { exit }' "$0"; exit 0 ;; esac
DS_CALLER_PWD="${DS_CALLER_PWD:-$PWD}"; export DS_CALLER_PWD
cd "$(dirname "$0")/.."
# Resolve relative path arguments from the caller's directory (this script cd's into vllm-port/).
in_path()  { case "$1" in ""|/*) printf '%s' "$1" ;; *) if [ -e "$DS_CALLER_PWD/$1" ]; then printf '%s' "$DS_CALLER_PWD/$1"; else printf '%s' "$1"; fi ;; esac; }
out_path() { case "$1" in ""|/*) printf '%s' "$1" ;; *) printf '%s' "$DS_CALLER_PWD/$1" ;; esac; }
DS_ROOT="$PWD"   # vllm-port/

DS_PORT_ROOT="$DS_ROOT"; . "$DS_ROOT/scripts/_layout.sh"
[ -n "$VLLM_ROOT" ] || { echo "FATAL: no patched vLLM checkout found. Run:  bash vllm-port/setup.sh"; exit 1; }
[ -n "$VENV" ] || { echo "FATAL: no vLLM venv found. Run:  bash vllm-port/setup.sh"; exit 1; }
PY="$VENV/bin/python"
# The prompt formatter and the dataset loader come from the eager implementation at the repo
# root, so check up front rather than failing several frames into a python import.
[ -n "$DSTREAMER_ROOT" ] || { echo "FATAL: no inference/dstreamer/modeling.py above $DS_ROOT."; \
  echo "  The vLLM port imports the eager implementation rather than vendoring it;"; \
  echo "  run it from a full dStreamer checkout."; exit 1; }
export PYTHONPATH="$DS_ROOT:$DSTREAMER_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Optional per-host exports (e.g. LD_LIBRARY_PATH), required by every GPU process.
[ -f "$DS_ROOT/.vllm_env.sh" ] && . "$DS_ROOT/.vllm_env.sh"

ADAPTER=""                  # required for the dstreamer arm: --adapter <path/to/adapter.pt>
TARGET=Qwen/Qwen3-4B
DRAFT_DIR=/tmp/dstreamer-qwen3-4b-draft
DFLASH_MODEL=z-lab/Qwen3-4B-DFlash-b16
DFLASH_NUM_SPEC=15          # b16 = a 16-token block; 15 follow the bonus token
# EAGLE-3, off unless --eagle is given: there is no default because the checkpoint must be
# trained for THIS target's hidden size, and a wrong one fails to load rather than degrading.
EAGLE_MODEL=""
EAGLE_NUM_SPEC=3
# PARALLEL DRAFTING, off by default because it is checkpoint-specific. P-EAGLE
# (amazon/GPT-OSS-20B-P-EAGLE) emits all K drafts in ONE forward and its model card's launch
# config sets parallel_drafting: true. Omitting it does not fail -- the arm quietly runs
# autoregressive EAGLE-3 instead, which is a DIFFERENT method, so its numbers would not be the
# ones that checkpoint is published with. AngelSlim/Qwen3-4B_eagle3 is autoregressive and must
# NOT get the flag, which is why this is opt-in rather than inferred.
EAGLE_PARALLEL=0
NUM_SPEC=""                 # dStreamer: default = the adapter's n_mask - 1 (read from the draft config)
# Long enough that scheduler ramp-up and noise stay a small fraction of each arm's
# timing window.
MAX_TOKENS=512
# Engine context window. Must exceed max_tokens + the longest prompt or the engine
# truncates the sequence itself. Default matches bench_arm; coding+thinking needs it raised.
MAX_MODEL_LEN=2048
# EMPTY means "scale with concurrency". A fixed count cannot serve both ends of the sweep:
# a large fixed count at batch 1 is minutes of sequential decoding, while a small one at
# batch 128 finishes in a fraction of a second and measures noise. PROMPTS_PER_SEQ keeps every point's
# timing window in the same ballpark. Pass --n-prompts to pin it instead.
N_PROMPTS=""
PROMPTS_PER_SEQ=4
DATASET=gsm8k
# PRE-RENDERED PROMPTS, and the only safe path for gpt-oss. Its harmony chat template writes
# TODAY's date into the system block from strftime_now(), with no kwarg to control it, and the
# adapter was trained on prompts rendered on one fixed date at reasoning_effort=low. Letting
# the engine re-render puts a prefix the drafter never saw at the very front of every request,
# which costs acceptance and raises nothing. scripts/render_gptoss_prompts.py writes this file
# and refuses to unless it reproduces a real training row byte- and token-identically.
# Empty means "build prompts from --dataset".
PROMPTS_FILE=""
EAGER=False
THINKING=0
IGNORE_EOS=0
# Opt-in local window on the adapter's context read (0 = full read, the validated default).
DRAFT_WINDOW=0
GPU=0
GPU_EXPLICIT=0
ARMS="baseline dstreamer dflash"
# CONCURRENCY POINTS, swept. Speculative decoding pays off in the LATENCY regime: at high
# concurrency the GPU is already saturated, so a draft competes with real work instead of
# filling idle capacity. A single high-concurrency point would hide that, and it is also
# the regime least favourable to an adapter that reads the target's KV at 8 depths per draft step.
BATCH_SIZES="1 8 32 128"
OUT="$DS_ROOT/vllm_bench_results.json"

while [ $# -gt 0 ]; do
  case "$1" in
    --adapter)     ADAPTER="$2"; shift 2 ;;
    --target)      TARGET="$2"; shift 2 ;;
    --draft-dir)   DRAFT_DIR="$2"; shift 2 ;;
    --dflash)      DFLASH_MODEL="$2"; shift 2 ;;
    --dflash-spec) DFLASH_NUM_SPEC="$2"; shift 2 ;;
    --eagle)       EAGLE_MODEL="$2"; shift 2 ;;
    --eagle-spec)  EAGLE_NUM_SPEC="$2"; shift 2 ;;
    --eagle-parallel) EAGLE_PARALLEL=1; shift ;;
    --num-spec)    NUM_SPEC="$2"; shift 2 ;;
    --max-tokens)  MAX_TOKENS="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --n-prompts)   N_PROMPTS="$2"; shift 2 ;;
    --prompts-per-seq) PROMPTS_PER_SEQ="$2"; shift 2 ;;
    --dataset)     DATASET="$2"; shift 2 ;;
    --prompts-file) PROMPTS_FILE="$2"; shift 2 ;;
    --arms)        ARMS="$2"; shift 2 ;;
    --batch-sizes) BATCH_SIZES="$2"; shift 2 ;;
    --eager)       EAGER=True; shift ;;
    --thinking)    THINKING=1; shift ;;
    --ignore-eos)  IGNORE_EOS=1; shift ;;
    --draft-window) DRAFT_WINDOW="$2"; shift 2 ;;
    --repeats)     REPEATS="$2"; shift 2 ;;
    --arm-timeout) ARM_TIMEOUT="$2"; shift 2 ;;
    --parallel)    PARALLEL=1; shift ;;
    --gpu-id)      GPU="$2"; GPU_EXPLICIT=1; shift 2 ;;
    --out)         OUT="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done
ADAPTER=$(in_path "$ADAPTER"); PROMPTS_FILE=$(in_path "$PROMPTS_FILE")
EAGLE_MODEL=$(in_path "$EAGLE_MODEL"); DFLASH_MODEL=$(in_path "$DFLASH_MODEL")
DRAFT_DIR=$(out_path "$DRAFT_DIR"); OUT=$(out_path "$OUT")

# --prompts-file IS CHECKED HERE, NOT IN THE ARM. Every arm reads the same file, so a typo'd
# path would otherwise be discovered N times over, once per arm, after N model loads -- and the
# arms would each fail identically, which reads like a code fault rather than a bad path.
if [ -n "$PROMPTS_FILE" ]; then
  [ -f "$PROMPTS_FILE" ] || { echo "FATAL: --prompts-file: no such file: $PROMPTS_FILE
  Generate one (and prove it against the training prefix) with:
    python scripts/render_gptoss_prompts.py --dataset $DATASET --out $PROMPTS_FILE \\
        --reference <path/to/training_completions.jsonl>"; exit 1; }
  [ -s "$PROMPTS_FILE" ] || { echo "FATAL: --prompts-file is empty: $PROMPTS_FILE"; exit 1; }
  PF_ROWS=$(grep -c . "$PROMPTS_FILE" || true)
  # The renderer stamps this; a file without it came from somewhere else and its prefix is
  # unverified. Not fatal -- a hand-made prompt file is legitimate -- but it must be visible,
  # because an unverified prefix fails as low acceptance and nothing else.
  if grep -q '"renderer_proved_against": *"' "$PROMPTS_FILE" 2>/dev/null; then
    PF_PROV="prefix PROVED against the training data"
  else
    PF_PROV="prefix NOT verified -- if acceptance is low, check the prompt before the adapter"
  fi
  echo "  prompts:  $PROMPTS_FILE  ($PF_ROWS rows, md5 $(md5 -q "$PROMPTS_FILE" 2>/dev/null \
        || md5sum "$PROMPTS_FILE" | cut -d' ' -f1))"
  echo "            $PF_PROV"
  echo "            --dataset $DATASET is now only a LABEL on the results; the prompts come"
  echo "            from the file, and scoring uses each row's own 'source' field."
fi

# PER-ARM LOGS ARE UNIQUE PER INVOCATION (RUN_TAG below). Two benchmarks running at once --
# even on different GPUs -- would otherwise write the same log file simultaneously, and an
# interleaved log parses to no result and an empty output JSON without any warning.
# ONE SWITCH FOR BOTH ARMS. VLLM_DSTREAMER_PROFILE times our draft; VLLM_DFLASH_PROFILE times
# DFlash's. Enabling both together keeps the draft cost measured for each arm rather than
# inferred as a residual for one of them.
if [ "${VLLM_DSTREAMER_PROFILE:-0}" = "1" ]; then
  export VLLM_DFLASH_PROFILE="${VLLM_DFLASH_PROFILE:-1}"
fi

RUN_TAG="$(basename "${OUT%.json}")_$$"

REPEATS=${REPEATS:-2}
ARM_TIMEOUT=${ARM_TIMEOUT:-900}
PARALLEL=${PARALLEL:-0}

# GNU coreutils are not universal: `timeout` and `stdbuf` are absent on macOS by default,
# and a pipeline using a missing one fails silently (an arm with no output and no error).
# Resolve both to no-ops when missing rather than depending on the host.
if command -v timeout >/dev/null 2>&1; then TIMEOUT="timeout $ARM_TIMEOUT"; else
  TIMEOUT=""; echo "  note: no 'timeout' on this host; arms run unbounded"; fi
if command -v stdbuf >/dev/null 2>&1; then LINEBUF="stdbuf -oL"; else LINEBUF=""; fi

# AN OUTER CUDA_VISIBLE_DEVICES MUST NOT BE SILENTLY IGNORED. Each arm is launched with
# CUDA_VISIBLE_DEVICES="$GPU", which REPLACES whatever the caller exported -- so
# `CUDA_VISIBLE_DEVICES=1 bash scripts/benchmark...` would otherwise run everything on
# physical GPU 0 while looking like it honoured the request, possibly on a GPU shared with
# another process. So the caller's choice wins unless --gpu-id is explicit.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "$GPU_EXPLICIT" = 0 ]; then
  GPU="${CUDA_VISIBLE_DEVICES%%,*}"
  echo "  note: honouring CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES -> running on GPU $GPU"
  echo "        (pass --gpu-id to override)"
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "$CUDA_VISIBLE_DEVICES" != "$GPU" ]; then
  echo "  note: --gpu-id $GPU overrides CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

# PREFLIGHT THE TARGET GPU. A benchmark sharing a GPU measures contention, not the method,
# and the contention is not uniform across arms -- so the comparison silently becomes
# meaningless rather than merely noisy. Refuse up front and name the processes to kill.
if command -v nvidia-smi >/dev/null 2>&1; then
  USED_MB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ')
  case "$USED_MB" in ''|*[!0-9]*) USED_MB="" ;; esac
  if [ -n "$USED_MB" ] && [ "$USED_MB" -gt 2000 ]; then
    echo "=============================================================================="
    echo "  REFUSING TO RUN: GPU $GPU already has ${USED_MB} MiB in use"
    echo "  A shared GPU makes every arm wrong by a different amount, which invalidates"
    echo "  the comparison without necessarily failing. Processes holding memory:"
    nvidia-smi --query-compute-apps=pid,used_memory,process_name \
      --format=csv,noheader -i "$GPU" 2>/dev/null | sed 's/^/    /'
    echo "  Kill them, or point elsewhere with --gpu-id <n>."
    echo "=============================================================================="
    exit 1
  fi
fi

hr() { printf '%s\n' "------------------------------------------------------------------------------"; }

printf '==============================================================================\n'
printf '  dStreamer vs DFlash under vLLM\n'
printf '    target      : %s\n' "$TARGET"
printf '    arms        : %s\n' "$ARMS"
printf '    dataset     : %s   n_prompts=%s  max_tokens=%s\n' "$DATASET" \
  "${N_PROMPTS:-auto (${PROMPTS_PER_SEQ}x concurrency)}" "$MAX_TOKENS"
printf '    concurrency : %s   (max_num_seqs; total work stays n_prompts)\n' "$BATCH_SIZES"
printf '    dstreamer   : %s  (num_spec=%s)\n' "$DRAFT_DIR" "$NUM_SPEC"
printf '    dflash      : %s  (num_spec=%s)\n' "$DFLASH_MODEL" "$DFLASH_NUM_SPEC"
[ -n "$EAGLE_MODEL" ] && \
  printf '    eagle       : %s  (num_spec=%s)\n' "$EAGLE_MODEL" "$EAGLE_NUM_SPEC"
printf '    cudagraphs  : %s\n' "$([ "$EAGER" = True ] && echo 'OFF (--eager)' || echo 'ON')"
printf '    results     : %s\n' "$OUT"
printf '==============================================================================\n'

# ---- the dStreamer draft dir, reconverted if the converter moved ------------------------
if echo "$ARMS" | grep -qwE 'eagle3?' && [ -z "$EAGLE_MODEL" ]; then
  echo "FATAL: an eagle arm was requested but no checkpoint was given."
  echo "  EAGLE-3's draft is sized to the TARGET's hidden_size, so there is no sensible"
  echo "  default: Qwen3-4B is 2560 and Qwen3-8B is 4096, and the wrong one fails to load."
  echo "  Pass one explicitly:  --eagle <hf-id-or-path> [--eagle-spec N]"
  exit 2
fi
if echo "$ARMS" | grep -qw dstreamer; then
  hr
  CONVERTER_MD5=$( { md5sum "$DS_ROOT/scripts/convert_adapter_to_vllm.py" 2>/dev/null \
                     || md5 -q "$DS_ROOT/scripts/convert_adapter_to_vllm.py"; } | cut -d' ' -f1 )
  # THE ADAPTER'S IDENTITY, NOT JUST THE CONVERTER'S. Comparing only the converter script's
  # hash would let a changed --adapter reuse a stale --draft-dir and benchmark the previous
  # checkpoint. Nothing downstream catches that: two checkpoints of the same architecture
  # yield byte-identical config.json, and the run succeeds with numbers for the wrong weights.
  ADAPTER_MD5=""
  [ -f "$ADAPTER" ] && ADAPTER_MD5=$( { md5sum "$ADAPTER" 2>/dev/null \
                       || md5 -q "$ADAPTER"; } | cut -d' ' -f1 )
  DRAFT_MD5=""
  DRAFT_ADAPTER_MD5=""
  if [ -f "$DRAFT_DIR/config.json" ]; then
    DRAFT_MD5=$("$PY" - "$DRAFT_DIR/config.json" <<'P' 2>/dev/null
import json, sys
print(json.load(open(sys.argv[1])).get("_dstreamer_converter_md5", ""))
P
)
    DRAFT_ADAPTER_MD5=$("$PY" - "$DRAFT_DIR/config.json" <<'P' 2>/dev/null
import json, sys
print(json.load(open(sys.argv[1])).get("_dstreamer_adapter_md5", ""))
P
)
  fi
  if [ "$DRAFT_MD5" = "$CONVERTER_MD5" ] && [ "$DRAFT_ADAPTER_MD5" = "$ADAPTER_MD5" ] \
     && [ -n "$ADAPTER_MD5" ]; then
    echo "  dstreamer draft dir current: $DRAFT_DIR"
    echo "    adapter $ADAPTER_MD5 ($ADAPTER)"
  else
    [ -n "$ADAPTER" ] || { echo "  FATAL: the dstreamer arm needs --adapter <path/to/adapter.pt>"; exit 2; }
    [ -f "$ADAPTER" ] || { echo "  FATAL: adapter not found at $ADAPTER"; exit 1; }
    if [ -n "$DRAFT_ADAPTER_MD5" ] && [ "$DRAFT_ADAPTER_MD5" != "$ADAPTER_MD5" ]; then
      echo "  the draft dir holds a DIFFERENT adapter -- reconverting"
      echo "    dir: $DRAFT_ADAPTER_MD5"
      echo "    now: $ADAPTER_MD5 ($ADAPTER)"
    fi
    echo "  converting the adapter"
    # --arch is NOT passed: the converter detects it from the tensor names (`sinks` for
    # gpt-oss, `q_norm` for Qwen3) and refuses an ambiguous checkpoint, so there is no flag
    # here to get wrong. The grep keeps every [arch] line: the detected architecture, the
    # rename count, the derived depth map and the dropped quantization_config.
    PYTHONPATH="$DS_ROOT" "$PY" scripts/convert_adapter_to_vllm.py \
      --adapter "$ADAPTER" --target "$TARGET" --out "$DRAFT_DIR" 2>&1 \
      | grep -E "^\[arch\]|^\[warn\]|mask_token_id|depth_map|window_size"
  fi
fi
# num_speculative_tokens must equal the trained n_mask - 1; the proposer asserts it.
if [ -z "$NUM_SPEC" ] && [ -f "$DRAFT_DIR/config.json" ]; then
  NUM_SPEC=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['dstreamer_config']['n_mask'] - 1)" \
             "$DRAFT_DIR/config.json")
  echo "  dstreamer num_speculative_tokens = $NUM_SPEC (n_mask - 1)"
fi


# An arm may carry a DFlash window: `dflash:3` is DFlash drafting 3 tokens (block 4), so
# `--arms "baseline dstreamer dflash:3 dflash:15"` runs both block sizes in ONE job against
# one baseline. Sets ARM_BASE (the method), ARM_DFLASH_SPEC and ARM_TAG (filename-safe).
arm_split() {
  ARM_BASE="${1%%:*}"; ARM_DFLASH_SPEC="$DFLASH_NUM_SPEC"; ARM_TAG="${1/:/_}"
  case "$1" in *:*) ARM_DFLASH_SPEC="${1#*:}" ;; esac
}

# Pull one finished arm's result out of its log and append it to $OUT.lines. Shared by the
# serial and parallel paths so the two cannot disagree about what gets recorded.
collect_arm() {
  local LOG="$1"
  local KV_TOKENS ZERO_BLOCKS
  # KV-CACHE FOOTPRINT, read from the engine log. dStreamer's adapter aliases the
  # target's KV (kv_sharing_target_layer_name), so vLLM builds it no KVCacheSpec and it
  # allocates zero blocks. DFlash's draft attention sets no sharing target, so it gets its
  # own paged blocks -- same mechanism as the target, separate allocation.
  KV_TOKENS=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$LOG" | head -1 \
              | grep -oE "[0-9,]+" | tr -d ',')
  KV_POOL_GIB=$(grep -oE "Available KV cache memory: [0-9.]+ GiB" "$LOG" | head -1 \
                | grep -oE "[0-9.]+")
  ZERO_BLOCKS=0
  grep -q "allocates no KV cache blocks" "$LOG" && ZERO_BLOCKS=1
  # The LAST cost line describes the most windows, so it is the one to keep. Both arms emit
  # the same shape: DS_DRAFT_COST from dStreamer's proposer, DF_DRAFT_COST from the DFlash V2
  # speculator (VLLM_DFLASH_PROFILE=1). Parsing both means the draft column is MEASURED for
  # each arm instead of inferred as a residual for one of them.
  DRAFT_COST=$(grep -oE '(DS|DF)_DRAFT_COST \{.*\}' "$LOG" | tail -1 \
    | sed -E 's/^(DS|DF)_DRAFT_COST //')
  grep '^DS_RESULT ' "$LOG" | sed 's/^DS_RESULT //' \
    | KV_TOKENS="$KV_TOKENS" ZERO_BLOCKS="$ZERO_BLOCKS" DRAFT_COST="$DRAFT_COST" \
      KV_POOL_GIB="$KV_POOL_GIB" "$PY" -c "
import json, os, sys
r = json.load(sys.stdin)
kv = os.environ.get('KV_TOKENS') or ''
r['kv_cache_tokens'] = int(kv) if kv.isdigit() else None
r['drafter_zero_kv_blocks'] = os.environ.get('ZERO_BLOCKS') == '1'
pool = os.environ.get('KV_POOL_GIB') or ''
try:
    r['kv_pool_gib'] = float(pool)
except ValueError:
    r['kv_pool_gib'] = None
dc = os.environ.get('DRAFT_COST') or ''
try:
    r['draft_cost'] = json.loads(dc) if dc.strip().startswith('{') else None
except ValueError:
    r['draft_cost'] = None
print(json.dumps(r))
" >> "$OUT.lines"
}

n_prompts_for() {
  if [ -n "$N_PROMPTS" ]; then echo "$N_PROMPTS"; else
    local n=$(( $1 * PROMPTS_PER_SEQ ))
    [ "$n" -lt 8 ] && n=8
    echo "$n"
  fi
}

# ---- run each arm in its OWN process ----------------------------------------------------
# vLLM cannot cleanly build a second engine in one interpreter: the KV cache, cudagraph
# pool and compiled artifacts of the first are not released, so the second arm would be
# measured against a polluted allocator. Each arm therefore pays its own load.
: > "$OUT.lines"

if [ "$PARALLEL" = 1 ]; then
  # ONE ARM PER GPU, CONCURRENTLY. Each (arm, concurrency) point is an independent engine
  # run, so the points spread across the node's GPUs.
  #
  # TIMING CAVEAT: concurrent arms share host CPU and memory
  # bandwidth, and vLLM's scheduler is CPU-heavy per step. GPU-side work is isolated, but
  # tok/s can still be perturbed. Use this to shake out crashes and compile failures fast,
  # then re-run the interesting points SERIALLY for numbers worth quoting. The report says
  # so on every parallel run.
  NGPU=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
  [ "${NGPU:-0}" -ge 1 ] || NGPU=1
  hr
  echo "  PARALLEL: $NGPU GPUs, one arm each. Timing is indicative -- re-run serially to quote."
  i=0
  for bs in $BATCH_SIZES; do
    NP=$(n_prompts_for "$bs")
    for arm in $ARMS; do
      g=$(( i % NGPU )); i=$(( i + 1 ))
      arm_split "$arm"; LOG="/tmp/ds_bench_${RUN_TAG}_${ARM_TAG}_b${bs}.log"
      echo "    launching $arm @ batch $bs on GPU $g  (n_prompts=$NP)"
      (
        CUDA_VISIBLE_DEVICES="$g" PYTHONPATH="$DS_ROOT" \
        DS_ARM="$ARM_BASE" DS_ARM_LABEL="$arm" DS_TARGET="$TARGET" DS_DRAFT="$DRAFT_DIR" DS_NUM_SPEC="$NUM_SPEC" \
        DS_DFLASH_MODEL="$DFLASH_MODEL" DS_DFLASH_NUM_SPEC="$ARM_DFLASH_SPEC" \
        DS_EAGLE_MODEL="$EAGLE_MODEL" DS_EAGLE_NUM_SPEC="$EAGLE_NUM_SPEC" \
        DS_EAGLE_PARALLEL="$EAGLE_PARALLEL" \
        DS_MAX_TOKENS="$MAX_TOKENS" DS_MAX_MODEL_LEN="$MAX_MODEL_LEN" DS_N_PROMPTS="$NP" DS_DATASET="$DATASET" \
        DS_PROMPTS_FILE="$PROMPTS_FILE" \
        DS_EAGER="$EAGER" DS_THINKING="$THINKING" DS_IGNORE_EOS="$IGNORE_EOS" DS_DRAFT_WINDOW="$DRAFT_WINDOW" DS_MAX_NUM_SEQS="$bs" DS_REPEATS="$REPEATS" \
          $TIMEOUT "$PY" -u \
            "$DS_ROOT/vllm_port/bench_arm.py" >"$LOG" 2>&1
        echo "$?" > "$LOG.rc"
      ) &
      # Never more than one job per GPU: two engines on one device would fight over
      # gpu_memory_utilization=0.85 and one would fail to allocate its KV cache.
      while [ "$(jobs -r | wc -l | tr -d ' ')" -ge "$NGPU" ]; do sleep 3; done
    done
  done
  echo "    waiting for $i arms..."
  wait
  hr
  for bs in $BATCH_SIZES; do
    for arm in $ARMS; do
      arm_split "$arm"; LOG="/tmp/ds_bench_${RUN_TAG}_${ARM_TAG}_b${bs}.log"
      rc=$(cat "$LOG.rc" 2>/dev/null || echo 1)
      if [ "$rc" = 0 ]; then
        collect_arm "$LOG"
        echo "  OK      $arm @ batch $bs"
      elif [ "$rc" = 124 ]; then
        echo "  TIMEOUT $arm @ batch $bs (${ARM_TIMEOUT}s) -- $LOG"
      else
        echo "  FAILED  $arm @ batch $bs (rc=$rc)"
        "$PY" "$DS_ROOT/vllm_port/show_arm_failure.py" "$LOG" | head -20
      fi
    done
  done
else
for bs in $BATCH_SIZES; do
  # Total work scales with concurrency so every point gets a comparable timing window.
  NP=$(n_prompts_for "$bs")
for arm in $ARMS; do
  hr
  echo "  ARM: $arm   concurrency=$bs   n_prompts=$NP"
  arm_split "$arm"; LOG="/tmp/ds_bench_${RUN_TAG}_${ARM_TAG}_b${bs}.log"
  # STREAMED, NOT SWALLOWED. A long torch.compile is indistinguishable from a hang when
  # nothing prints, so the full log goes to the file and a filtered view goes to the
  # terminal so progress is visible live.
  #
  # TIMEOUT, so a genuine hang ends as a reported failure instead of an open-ended wait.
  set +e
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$DS_ROOT" \
  DS_ARM="$ARM_BASE" DS_ARM_LABEL="$arm" DS_TARGET="$TARGET" DS_DRAFT="$DRAFT_DIR" DS_NUM_SPEC="$NUM_SPEC" \
  DS_DFLASH_MODEL="$DFLASH_MODEL" DS_DFLASH_NUM_SPEC="$ARM_DFLASH_SPEC" \
  DS_EAGLE_MODEL="$EAGLE_MODEL" DS_EAGLE_NUM_SPEC="$EAGLE_NUM_SPEC" \
  DS_EAGLE_PARALLEL="$EAGLE_PARALLEL" \
  DS_MAX_TOKENS="$MAX_TOKENS" DS_MAX_MODEL_LEN="$MAX_MODEL_LEN" DS_N_PROMPTS="$NP" DS_DATASET="$DATASET" \
  DS_PROMPTS_FILE="$PROMPTS_FILE" \
  DS_EAGER="$EAGER" DS_THINKING="$THINKING" DS_IGNORE_EOS="$IGNORE_EOS" DS_DRAFT_WINDOW="$DRAFT_WINDOW" DS_MAX_NUM_SEQS="$bs" DS_REPEATS="$REPEATS" \
    $TIMEOUT \
    "$PY" -u "$DS_ROOT/vllm_port/bench_arm.py" 2>&1 \
    | tee "$LOG" \
    | $LINEBUF grep -E --line-buffered \
        "Starting to load|Loading drafter|adapter parameters|share target KV|"\
"GPU KV cache size|attention group|Capturing|torch.compile|Compiling|Dynamo|"\
"Inductor|init engine|Processed prompts|DS_RESULT|WARNING|ERROR|Traceback|"\
"warmup|timed pass" \
    | sed 's/^/      /'
  rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" = 124 ]; then
    echo "  TIMED OUT after ${ARM_TIMEOUT}. Most likely a per-shape recompile storm, not a"
    echo "  hang: this port calls flash-attn inside the traced region instead of behind a"
    echo "  custom op, so Python-int slicing specializes the graph per cudagraph size."
    echo "  Re-run this arm with VLLM_DSTREAMER_DISABLE_COMPILE=1 to get a number now."
    echo "  full log: $LOG"
    continue
  fi
  if [ $rc -ne 0 ]; then
    echo "  FAILED (rc=$rc)"
    # NOT `tail`. vLLM runs the engine in a child process; on death the parent re-raises
    # EngineDeadError and the tail of the log is the parent's call chain through
    # offline_utils/llm_engine/core_client -- which never names the cause. The real
    # traceback sits hundreds of lines earlier behind an (EngineCore pid=...) prefix.
    "$PY" "$DS_ROOT/vllm_port/show_arm_failure.py" "$LOG"
    echo "    full log: $LOG"
    # A failed arm must NOT abort the others: a DFlash download failure should still leave
    # a baseline-vs-dstreamer comparison, and reporting three arms when two ran is worse
    # than reporting two.
    echo "  continuing with the remaining arms"
    continue
  fi
  collect_arm "$LOG"
  grep '^DS_RESULT ' "$LOG" | sed 's/^DS_RESULT //' | "$PY" -c "
import json, sys
r = json.load(sys.stdin)
print(f\"    {r['decode_tok_per_s']:>8.1f} tok/s   {r['decode_tokens']:>6} tokens in \"
      f\"{r['wall_s']:.2f}s   tok/iter={r['tok_per_iter']}   acc={r['acceptance_rate']}\")
"
done
done
fi

# ---- report ----------------------------------------------------------------------------
hr
DS_PARALLEL="$PARALLEL" "$PY" - "$OUT.lines" "$OUT" "$DS_ROOT" <<'P'
import json, os, pathlib, sys

lines = [json.loads(l) for l in pathlib.Path(sys.argv[1]).read_text().splitlines() if l.strip()]
if not lines:
    print("  no arm produced a result; see /tmp/ds_bench_*.log")
    raise SystemExit(1)

ARM_ORDER = ("baseline", "dstreamer", "dflash", "eagle3", "eagle")


def arms_in(present):
    """Arm labels in display order; DFlash variants (dflash, dflash:3, ...) by window."""
    def key(a):
        base, _, spec = a.partition(":")
        return (ARM_ORDER.index(base) if base in ARM_ORDER else len(ARM_ORDER),
                int(spec) if spec.isdigit() else 0, a)
    return sorted(present, key=key)


def is_dflash(a):
    return a.split(":")[0] == "dflash"
batches = sorted({r.get("max_num_seqs") or 0 for r in lines})
print("=" * 78)
print("  RESULTS -- ranked on wall-clock decode tok/s, by concurrency")
if os.environ.get("DS_PARALLEL") == "1":
    print("  *** MEASURED IN PARALLEL ACROSS GPUs -- INDICATIVE ONLY ***")
    print("  Concurrent arms share host CPU and memory bandwidth, and vLLM's scheduler is")
    print("  CPU-heavy per step, so tok/s can be perturbed. Re-run the points that matter")
    print("  without --parallel before quoting any speedup.")
print("=" * 78)

crossover = []
for bs in batches:
    at = {r["arm"]: r for r in lines if (r.get("max_num_seqs") or 0) == bs}
    base = at.get("baseline")
    print()
    print(f"  concurrency {bs if bs else '(unset)'}"
          + ("" if base else "   [NO BASELINE -- speedups unavailable]"))
    hdr = (f"    {'arm':<11} {'tok/s':>9} {'speedup':>9} {'tok/iter':>9} "
           f"{'accept':>8}  {'passes(s)':>13} {'load':>7} {'kv cap':>7}")
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    # WORKLOADS MUST MATCH BEFORE ANY SPEEDUP MEANS ANYTHING. An arm that silently fell back
    # to the built-in toy prompts processes different prompt and decode token counts, so
    # differing prompt_tokens invalidate the speedups at this concurrency.
    toks = {a: r.get("prompt_tokens") for a, r in at.items() if r.get("prompt_tokens")}
    if len(set(toks.values())) > 1:
        print("    *** WORKLOADS DIFFER -- SPEEDUPS AT THIS CONCURRENCY ARE INVALID ***")
        for a, t in toks.items():
            print(f"      {a:<11} prompt_tokens={t:<8} "
                  f"decode_tokens={at[a].get('decode_tokens')}"
                  f"{'  [toy prompts]' if at[a].get('toy_prompts') else ''}")
    if any(r.get("toy_prompts") for r in at.values()):
        print("    (toy prompts: repeated built-in set + prefix caching, not a benchmark)")
    # THE SPLIT WAS CYCLED. Same degeneracy as toy prompts, reached by asking for more
    # prompts than the dataset holds: datasets_bench does ds[i % len]. Prefix caching makes
    # the repeats far cheaper than real traffic, and identical prompts give identical greedy
    # continuations, so acceptance has only as many independent samples as the split has
    # rows. A small split (e.g. a 30-problem AIME set) at the default n_prompts repeats
    # every problem many times while still reporting the full n_prompts.
    rf = max((r.get("prompt_repeat_factor") or 1.0) for r in at.values())
    if rf > 1.05:
        rows = next((r.get("dataset_rows") for r in at.values() if r.get("dataset_rows")),
                    None)
        print(f"    *** PROMPTS REPEATED {rf:.1f}x -- the split has {rows} rows ***")
        print(f"        Throughput is inflated by prefix-cache hits and acceptance rests")
        print(f"        on {rows} independent problems, not n_prompts. Comparable BETWEEN")
        print(f"        arms (all saw the same list), not to a single-pass run. Use")
        print(f"        --n-prompts {rows} for one clean pass.")
    sp_of = {}
    for arm in arms_in(at):
        r = at.get(arm)
        if not r:
            continue
        sp = r["decode_tok_per_s"] / base["decode_tok_per_s"] if base else None
        if sp is not None:
            sp_of[arm] = sp
        flag = " !" if r.get("warning") else ""
        kv = r.get("kv_cache_tokens")
        kv_s = f"{kv/1000:.0f}k" if kv else "--"
        # BOTH timed passes, always visible. The reported figure is the last; showing the
        # first alongside it lets a reader see for themselves that compilation is out of
        # the window, instead of trusting a flag. load_s is the engine build, where vLLM
        # captures cudagraphs -- it is excluded from wall_s by construction.
        passes = r.get("wall_s_all") or [r["wall_s"]]
        passes_s = "/".join(f"{t:.2f}" for t in passes)
        print(f"    {arm:<11} {r['decode_tok_per_s']:>9.1f} "
              f"{(f'{sp:.3f}x' if sp else '--'):>9} {r['tok_per_iter']:>9} "
              f"{str(r['acceptance_rate']):>8}  {passes_s:>13} "
              f"{r.get('load_s', 0):>6.0f}s {kv_s:>7}{flag}")
    dfl = [a for a in sp_of if is_dflash(a)]
    if "dstreamer" in sp_of and dfl:
        best = max(dfl, key=lambda a: sp_of[a])   # dStreamer vs DFlash at its best window
        crossover.append((bs, sp_of["dstreamer"], sp_of[best]))

stale = [r for r in lines if r.get("warmup_incomplete")]
if stale:
    print()
    print("  WARMUP LOOKS INCOMPLETE (first timed pass >15% slower than the last):")
    for r in stale:
        print(f"    {r['arm']} @ batch {r.get('max_num_seqs')}: passes "
              f"{r.get('wall_s_all')} s -- compilation or capture is still inside the")
        print("      measured window. The reported figure is the LAST pass.")

if any(r.get("warning") for r in lines):
    print()
    print("  ! = timing window under 3s; treat that row as indicative only.")
    print("      passes(s) lists every timed repeat; the tok/s above uses the LAST.")
    print("      load = engine build (cudagraph capture), excluded from the timing.")
    print("      Raise --n-prompts (total work) -- NOT --batch-sizes, which sets concurrency.")

if crossover:
    print()
    print("  dStreamer vs DFlash by concurrency:")
    for bs, z, d in crossover:
        verdict = "dStreamer" if z > d else "DFlash"
        print(f"    batch {bs:>4}:  dStreamer {z:.3f}x   DFlash {d:.3f}x   -> {verdict}")
    wins = [bs for bs, z, d in crossover if z > d]
    if wins:
        print(f"  dStreamer leads at concurrency {wins}.")
    else:
        # DECOMPOSE IT FROM THE MEASUREMENTS, do not assert a cause. The gap can come from
        # acceptance, draft cost or the per-window bookkeeping floor, and a canned cause can
        # contradict the numbers printed alongside it.
        print("  DFlash leads at every concurrency measured. Where that comes from, from")
        print("  this run's own numbers rather than from a stock explanation:")
        for bs, z, d in crossover:
            at = {r["arm"]: r for r in lines if (r.get("max_num_seqs") or 0) == bs}
            dfl = [a for a in at if is_dflash(a)]
            zr = at.get("dstreamer")
            dr = max((at[a] for a in dfl), key=lambda r: r["decode_tok_per_s"], default=None)
            if not (zr and dr and zr.get("tok_per_iter") and dr.get("tok_per_iter")):
                continue
            zt, dt = zr["tok_per_iter"], dr["tok_per_iter"]
            zw = 1000.0 * bs * zt / zr["decode_tok_per_s"]
            dw = 1000.0 * bs * dt / dr["decode_tok_per_s"]
            parts = [f"acceptance {dt / zt:.3f}x", f"window {zw / dw:.3f}x"]
            zc = (zr.get("draft_cost") or {}).get("median_ms")
            dc = (dr.get("draft_cost") or {}).get("median_ms")
            if zc and dc:
                parts.append(f"of which draft {dc / zc:.3f}x")
                parts.append(f"verify+bk {(dw - dc) / (zw - zc):.3f}x")
            print(f"    batch {bs:>4}: " + ", ".join(parts) + "  (>1 favours DFlash)")
        print("  Read the two together: a draft ratio near 1.0 with a verify+bk ratio below")
        print("  1.0 means the deficit is acceptance plus our per-window floor, which does")
        print("  not amortise at low batch -- not the cost of the adapter's")
        print("  per-depth paged reads. That cost is real, but it shows up at HIGH batch and")
        print("  in long contexts, where the read scales with depths x context.")

# LOSSLESSNESS, asserted for dStreamer at every concurrency. Its verify path is the
# unmodified target, so a divergence is a port bug and not a quality tradeoff.
print()
for bs in batches:
    at = {r["arm"]: r for r in lines if (r.get("max_num_seqs") or 0) == bs}
    base = at.get("baseline")
    if not base:
        continue
    for arm in [a for a in arms_in(at) if a == "dstreamer" or is_dflash(a)]:
        r = at.get(arm)
        if not r:
            continue
        same = r["first_output_ids"] == base["first_output_ids"]
        if arm == "dstreamer":
            if same:
                print(f"  batch {bs:>4}: dstreamer LOSSLESS vs baseline (first 64 tokens)")
            else:
                # SHOW WHERE THEY DIVERGE: a window around the first differing index,
                # since the difference can sit past the first few ids and a fixed prefix
                # would print two identical lists under a "DIVERGED" heading.
                a, b = base["first_output_ids"], r["first_output_ids"]
                i = next(
                    (j for j in range(min(len(a), len(b))) if a[j] != b[j]),
                    min(len(a), len(b)),
                )
                lo, hi = max(0, i - 3), i + 4
                print(f"  batch {bs:>4}: dstreamer *** DIVERGED FROM BASELINE ***"
                      f"  first difference at index {i}")
                print(f"      baseline [{lo}:{hi}] : {a[lo:hi]}")
                print(f"      dstreamer[{lo}:{hi}] : {b[lo:hi]}")
                print("      Greedy dStreamer verifies with the UNMODIFIED target, so a")
                print("      systematic logic error would diverge at EVERY concurrency.")
                print("      If other rows are lossless, the likelier cause is a")
                print("      floating-point tie: the verify pass scores K tokens at once")
                print("      while the baseline scores one, so reduction order differs and")
                print("      a near-tied argmax can flip. That is a real caveat on")
                print("      'lossless', not a proven bug -- isolate it before quoting")
                print("      either claim.")
        else:
            print(f"  batch {bs:>4}: {arm} {'matches' if same else 'differs from'} "
                  f"baseline (not asserted)")

# KV FOOTPRINT. The drafter's own cache is the one architectural difference that is not a
# speed/accuracy tradeoff: dStreamer reads KV the target already computed, DFlash projects
# and stores its own. Capacity is reported in tokens because that is what bounds concurrency.
foot = {}
for r in lines:
    if r.get("kv_cache_tokens"):
        foot.setdefault(r["arm"], r["kv_cache_tokens"])
if len(foot) > 1:
    print()
    print("  KV cache capacity (tokens available for the target's context):")
    ref = foot.get("baseline")
    for arm in arms_in(foot):
        if arm not in foot:
            continue
        d = f"  ({(foot[arm]/ref - 1) * 100:+.1f}% vs baseline)" if ref else ""
        zb = ""
        if arm == "dstreamer":
            zb = "   drafter allocates ZERO blocks" if any(
                r.get("drafter_zero_kv_blocks") for r in lines if r["arm"] == arm) else ""
        print(f"    {arm:<11} {foot[arm]:>10,}{d}{zb}")
    dfl_foot = [a for a in foot if is_dflash(a)]
    if "dstreamer" in foot and dfl_foot:
        pct = (1 - foot[dfl_foot[0]] / foot["dstreamer"]) * 100
        print(f"    -> DFlash's own draft cache costs {abs(pct):.1f}% of the context "
              f"capacity dStreamer keeps.")
        print("       DFlash's draft attention sets no kv_sharing_target_layer_name, so")
        print("       vLLM gives it its own paged blocks; dStreamer's adapter aliases the")
        print("       target's layers and allocates none.")

# OVERHEAD BREAKDOWN. This is the number the work is aimed at, so the harness computes it
# rather than leaving it to be done by hand from the tok/s column each time.
#
# Speedup would equal tok/iter if drafting were free, so the shortfall against that ceiling IS
# the overhead. Both quantities are derived from throughput, not timed separately, so they
# cannot disagree with the tok/s above:
#
#   baseline step ms  = 1000 * B / baseline_tok_per_s      (B tokens per step at concurrency B)
#   draft window ms   = 1000 * B * tok_iter / ds_tok_per_s (B * tok_iter tokens per window)
#   overhead          = window / step - 1
#
# The draft's own share comes from the CUDA-event profile when VLLM_DSTREAMER_PROFILE=1; what
# is left over is the verify pass plus vLLM's per-window bookkeeping.
print()
print("=" * 78)
print("  OVERHEAD -- and how much of it is intrinsic to verifying K tokens wide")
print("=" * 78)

# The verify pass is K tokens wide, so a window pushes K*batch tokens through the target
# where a baseline step pushes batch. At low concurrency that is nearly free -- the GPU is
# latency-bound, so 4 tokens cost about what 1 does. At high concurrency it approaches K
# times the marginal cost, and NO amount of draft optimisation recovers it.
#
# So tok/iter is only the ceiling in the memory-bound regime; at high concurrency it
# overstates the headroom. The width-aware ceiling holds tok/iter but charges the verify
# pass its real width, and "of real" is measured against that.
width_curve = sorted(
    (r["max_num_seqs"], 1000.0 * r["max_num_seqs"] / r["decode_tok_per_s"])
    for r in lines
    if r["arm"] == "baseline" and r.get("decode_tok_per_s") and r.get("max_num_seqs")
)


def step_at(n):
    """Baseline ms for an n-token decode forward: measured, interpolated, or fitted.

    Returns (ms, provenance). Provenance is reported rather than hidden: an
    extrapolated ceiling is a weaker claim than a measured one, and at batch 128
    the ceiling depends on a 512-token forward the default sweep does not run.
    """
    for w, ms in width_curve:
        if w == n:
            return ms, "meas"
    if len(width_curve) < 2:
        return None, "--"
    lo = [p for p in width_curve if p[0] < n]
    hi = [p for p in width_curve if p[0] > n]
    if lo and hi:
        (x0, y0), (x1, y1) = lo[-1], hi[0]
        tag = "interp"
    else:
        (x0, y0), (x1, y1) = (width_curve[-2:] if lo else width_curve[:2])
        tag = "extrap"
    return y0 + (y1 - y0) * (n - x0) / (x1 - x0), tag


PROV_WORD = {"interp": "interpolated", "extrap": "extrapolated"}
hdr = (f"  {'batch':>6} {'step ms':>8} {'window ms':>10} {'overhead':>9} "
       f"{'draft':>7} {'verify+bk':>10} {'K-wide':>9} {'naive':>7} {'real':>7} "
       f"{'of real':>8}")
print(hdr)
print("  " + "-" * (len(hdr) - 2))
extrapolated, impossible, drained, neg_verify = [], [], [], []
for bs in batches:
    at = {r["arm"]: r for r in lines if (r.get("max_num_seqs") or 0) == bs}
    base, zs = at.get("baseline"), at.get("dstreamer")
    if not base or not zs or not base.get("decode_tok_per_s") or not bs:
        continue
    # THE BATCH MUST BE ABLE TO STAY FULL, or every per-step and per-window figure below
    # is derived from a concurrency that was never sustained. With n_prompts == batch there
    # is exactly ONE wave: from the first sequence to finish, the batch only drains, and
    # heterogeneous output lengths make the tail long. The symptoms are a baseline step
    # that is slower at a smaller batch (fewer sequences cannot make a decode step slower)
    # and a negative verify+bk.
    #
    # WAVES ALONE IS THE WRONG TEST: a single wave in which nearly every sequence runs to
    # the token cap finishes together and keeps the batch full the whole time. What
    # actually drains a batch is UNEVEN finish times, and a run where everything hits the
    # token cap is the most synchronised case there is.
    #
    # So require both: too few waves to refill AND sequences that stopped early.
    waves = (base.get("n_prompts") or 0) / bs if bs else 0.0
    cap = (base.get("n_prompts") or 0) * (base.get("max_tokens") or 0)
    ran_to_cap = (base.get("decode_tokens") or 0) / cap if cap else 1.0
    if waves < 3.0 and ran_to_cap < 0.9:
        drained.append((bs, base.get("n_prompts"), waves, ran_to_cap))
    step_ms = 1000.0 * bs / base["decode_tok_per_s"]
    window_ms = 1000.0 * bs * zs["tok_per_iter"] / zs["decode_tok_per_s"]
    overhead = window_ms / step_ms - 1.0
    speedup = zs["decode_tok_per_s"] / base["decode_tok_per_s"]
    tpi = zs["tok_per_iter"]
    # K = one bonus token plus the drafted ones, taken from the run rather than assumed
    k = zs["draft_tokens"] // max(zs["drafts"], 1) + 1
    wide_ms, prov = step_at(k * bs)
    if wide_ms:
        achievable = tpi * step_ms / wide_ms
        of_real = 100.0 * speedup / achievable
        wide_s = f"{wide_ms:.2f}{'*' if prov != 'meas' else ''}"
        real_s = f"{achievable:.2f}x"
        # >100% is impossible: you cannot beat your own ceiling. When it happens the model
        # has overcharged the verify pass, so say so instead of printing a number that
        # looks like a measurement. It happens because
        # step(N) is measured at CONCURRENCY N and so charges N sequences' worth of KV
        # reads -- but a K-wide verify at batch B has only B sequences, whose K query
        # tokens share one KV read.
        of_real_s = f"{of_real:.0f}%" if of_real <= 100.0 else f"{of_real:.0f}%!"
        if of_real > 100.0:
            impossible.append((bs, of_real))
        if prov != "meas":
            extrapolated.append((bs, k * bs, prov))
    else:
        wide_s = real_s = of_real_s = "--"
    dc = zs.get("draft_cost")
    if dc:
        draft_s = f"{dc['median_ms'] / step_ms * 100:.0f}%"
        rest = (window_ms - dc['median_ms']) / step_ms - 1.0
        # A window is at least one decode step plus the draft, so this cannot be negative.
        # When it is, the baseline's step_ms is inflated -- almost always a drained batch.
        if rest < 0:
            neg_verify.append((bs, rest))
        rest_s = f"{rest:.0%}" + ("!" if rest < 0 else "")
    else:
        draft_s = rest_s = "--"
    print(f"  {bs:>6} {step_ms:>8.2f} {window_ms:>10.2f} {overhead * 100:>8.0f}% "
          f"{draft_s:>7} {rest_s:>10} {wide_s:>9} {tpi:>6.2f}x {real_s:>7} "
          f"{of_real_s:>8}")
print()
print("  draft     = median CUDA-event time per draft window, as a share of a decode step")
print("  verify+bk = everything else in the window beyond one step: the K-wide verify pass")
print("              and vLLM's per-window bookkeeping. Mostly the former -- a window is")
print("              very nearly a baseline step at K*batch tokens plus the draft.")
print("  K-wide    = baseline ms for a K*batch-token forward, the verify pass's real cost")
print("  naive     = tok/iter: the ceiling only if the verify pass were free")
print("  real      = tok/iter * step(batch)/step(K*batch): free draft, honest verify")
print("  of real   = speedup / real. THIS is the number with headroom left in it.")
if extrapolated:
    print()
    for bs, wide, prov in extrapolated:
        print(f"  * batch {bs}'s ceiling is {PROV_WORD[prov]}: a {wide}-token forward was never "
              f"measured here.")
    # The widths have to be in the SAME run to clear the stars -- the ceiling is computed
    # from this invocation's baseline curve, so a separate sweep would measure them and
    # change nothing here.
    allb = sorted(set(batches) | {w for _, w, _ in extrapolated})
    print(f"    To measure them, put those widths in the same sweep as concurrencies:")
    print(f"      bash scripts/benchmark_vllm_vs_dflash.sh --arms \"baseline dstreamer\" \\")
    print(f"        --batch-sizes \"{' '.join(str(b) for b in allb)}\" --prompts-per-seq 16")
if drained:
    print()
    print("  ! THE BATCH COULD NOT STAY FULL, so every figure in this table rests on a")
    print("    concurrency that was never sustained:")
    for bs, n, w, rc in drained:
        print(f"      batch {bs}: only {n} prompts = {w:.1f} wave(s), and sequences "
              f"stopped at {rc:.0%} of the token cap")
    print("    With one wave the batch drains from the first completion onward, and")
    print("    uneven output lengths make that tail long. The symptom to check is the")
    print("    baseline step: if it is LARGER at a smaller batch, the batch was not full,")
    print("    because fewer sequences cannot make a decode step slower.")
    print("    Fix by giving it at least ~3 waves of work: raise --n-prompts, or lower")
    print("    --batch-sizes to what the dataset can fill. A 30-row split like aime25")
    print("    cannot support batch 30 -- run it at a smaller concurrency, and read")
    print("    ACCEPTANCE (which is per-window and unaffected) rather than throughput.")
if neg_verify:
    print()
    print("  ! verify+bk CAME OUT NEGATIVE. Decomposed, it should not: a baseline step is")
    print("    F(batch) + per-forward overhead, and a window minus its draft is")
    print("    F(K*batch) + the same overhead + bookkeeping, so the difference is")
    print("    F(K*batch) - F(batch) >= 0. A SMALL negative is not proof of a broken run,")
    print("    though -- at low batch the baseline amortises that per-forward overhead over")
    print("    one token where a window covers K, which squeezes this term. Treat it as")
    print("    unexplained rather than impossible, and check the baseline arm first.")
    for bs, v in neg_verify:
        print(f"      batch {bs}: verify+bk {v:.0%}")
    print("    It means the baseline's step is overstated relative to the speculative")
    print("    arms', which in practice means a drained batch -- see above.")
if impossible:
    print()
    print("  ! THE CEILING IS WRONG WHERE MARKED. of-real above 100% is impossible -- the")
    print("    model overcharges the verify pass, so the true ceiling is HIGHER and there is")
    print("    MORE headroom than the column shows, not less:")
    for bs, v in impossible:
        print(f"      batch {bs}: of-real {v:.0f}%")
    print("    Cause: step(N) is measured at concurrency N, charging N sequences of KV")
    print("    reads; a K-wide verify at batch B has B sequences sharing one read per")
    print("    sequence.")
if not any(r.get("draft_cost") for r in lines):
    print("  (draft/verify split needs VLLM_DSTREAMER_PROFILE=1)")

# DRAFT COST, when profiled. This is what decides whether a V2 speculator (for FULL
# cudagraph capture of the adapter) is worth building: compare the median draft window
# against the per-step budget implied by the baseline's tok/s.
prof = [r for r in lines if r.get("draft_cost")]
if prof:
    print()
    print("  draft cost per window (VLLM_DSTREAMER_PROFILE=1, CUDA events):")
    for r in prof:
        d = r["draft_cost"]
        base = next((b for b in lines
                     if b["arm"] == "baseline"
                     and (b.get("max_num_seqs") or 0) == (r.get("max_num_seqs") or 0)), None)
        budget = ""
        if base and base.get("decode_tok_per_s") and base.get("max_num_seqs"):
            # ms per baseline decode step at this concurrency = 1000 * batch / tok_per_s
            step_ms = 1000.0 * base["max_num_seqs"] / base["decode_tok_per_s"]
            budget = (f"   baseline step ~{step_ms:.2f} ms -> draft is "
                      f"{100.0 * d['median_ms'] / step_ms:.0f}% of a step")
        # NAME THE ARM. Once DFlash reports DF_DRAFT_COST too, this loop emits two lines
        # per batch, and unlabelled they are distinguishable only by the 'max' column
        # (each arm's first-window JIT spike differs).
        print(f"    batch {r.get('max_num_seqs'):>4} {r['arm']:>9}: median "
              f"{d['median_ms']} ms (p10 {d['p10_ms']}, p90 {d['p90_ms']}, "
              f"max {d['max_ms']}){budget}")
    print("    max is usually first-window Triton JIT, not steady state.")
    # THE CROSS-ARM COMPARISON, when both arms were profiled at the same K. Same K means the
    # target verifies identical width, so window-minus-draft isolates vLLM's per-window
    # bookkeeping.
    by_bs = {}
    for r in prof:
        by_bs.setdefault(r.get("max_num_seqs"), {})[r["arm"]] = r
    pairs = {b: {**a, "dflash": next(a[k] for k in a if is_dflash(k))}
             for b, a in by_bs.items() if "dstreamer" in a and any(is_dflash(k) for k in a)}
    if pairs:
        print()
        print("  matched-K draft vs bookkeeping (both arms measured):")
        print(f"    {'batch':>5} {'zS draft':>9} {'DF draft':>9} {'zS ver+bk':>10} "
              f"{'DF ver+bk':>10} {'where the gap is':>20}")
        for bs in sorted(pairs):
            z, f_ = pairs[bs]["dstreamer"], pairs[bs]["dflash"]
            if z["tok_per_iter"] and f_["tok_per_iter"]:
                zw = 1000.0 * bs * z["tok_per_iter"] / z["decode_tok_per_s"]
                fw = 1000.0 * bs * f_["tok_per_iter"] / f_["decode_tok_per_s"]
                zd, fd = z["draft_cost"]["median_ms"], f_["draft_cost"]["median_ms"]
                dd, db = fd - zd, (fw - fd) - (zw - zd)
                where = ("bookkeeping" if abs(db) > abs(dd) * 2 else
                         "draft" if abs(dd) > abs(db) * 2 else "both")
                print(f"    {bs:>5} {zd:>9.3f} {fd:>9.3f} {zw-zd:>10.3f} {fw-fd:>10.3f} "
                      f"{where:>20}")
        print("    A draft difference near zero with a bookkeeping difference means the gap")
        print("    is vLLM's per-window path rather than the drafter. Both arms run")
        print("    the V2 runner with FULL capture, so at matched K this SHOULD be zero;")
        print("    a residual is a real asymmetry in the per-window path, not a runner")
        print("    difference, and should be isolated before either window cost is quoted")
        print("    as intrinsic.")

zs = [r for r in lines if r["arm"] == "dstreamer"]
df = [r for r in lines if is_dflash(r["arm"])]
if zs and df:
    z_per = zs[0]["draft_tokens"] // max(zs[0]["drafts"], 1)
    d_per = df[0]["draft_tokens"] // max(df[0]["drafts"], 1)
    print()
    print(f"  NOTE: tok/iter is NOT comparable across arms -- dStreamer drafts {z_per} "
          f"token(s) per")
    print(f"        window, DFlash {d_per}. That is why tok/s is the ranking column.")

pathlib.Path(sys.argv[2]).write_text(json.dumps(lines, indent=2))

# THE HEADLINE TABLE, PRINTED LAST. Everything above is diagnosis; this is the result, and
# it belongs at the end of the log where it can be read without scrolling. Rendered by
# scripts/summary_table.py so a single run and a whole suite print the identical thing.
if len(sys.argv) > 3:
    sys.path.insert(0, str(pathlib.Path(sys.argv[3]) / "scripts"))
    try:
        import summary_table
        print()
        print("=" * 78)
        print("  SUMMARY")
        print("=" * 78)
        for _l in summary_table.render([("this run", lines)]):
            print(_l)
    except Exception as _exc:  # noqa: BLE001 - a table bug must not fail a measured run
        print(f"\n  (summary table unavailable: {_exc})")

print()
print(f"  full results: {sys.argv[2]}")
print("=" * 78)
P
