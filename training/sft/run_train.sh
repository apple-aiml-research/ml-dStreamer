#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Train the dStreamer adapter (SFT) from the repo root.
#
#   # your own completions
#   DATA=/path/completions.jsonl bash training/sft/run_train.sh
#
#   # no data yet: self-distil GSM8K train with the target itself
#   GEN=1 bash training/sft/run_train.sh
#
#   # prove the pipeline first: 256 prompts, 300 steps
#   GEN=1 SMOKE=1 bash training/sft/run_train.sh
#
# THE DATA MUST BE THE TARGET'S OWN GREEDY OUTPUT. The adapter predicts what THIS model
# would say, so corpus text or sampled completions train it toward tokens the greedy verify
# path then rejects. Records need "prompt" (the RAW question) and "completion"; the loader
# re-applies the chat template itself. Stage 2 checks this rather than trusting it -- a
# template that differs by one token from what generated the data collapses acceptance even
# with a converged loss.
#
# EVAL IS GSM8K TEST BY DEFAULT and --eval-prompts is left unset on purpose: it is the
# real-decode acceptance number, and it is only meaningful if the training data excludes it.
# check_dataset.py reports the overlap; if it is nonzero, pass EVAL_PROMPTS=<held-out.jsonl>.
set -uo pipefail

PY=${PYTHON:-python}
if [ ! -f training/sft/train_adapter.py ] || [ ! -d inference/dstreamer ]; then
  echo "*** run from the dStreamer repo root (cwd is $(pwd))"; exit 1
fi
export PYTHONPATH="${PYTHONPATH:-$PWD}"

SMOKE=${SMOKE:-0}
DRYRUN=${DRYRUN:-0}
GEN=${GEN:-0}
MODEL=${MODEL:-Qwen/Qwen3-4B}
WORK=${WORK:-/tmp/ds_train}
DATA=${DATA:-${WORK}/completions.jsonl}
EVAL_PROMPTS=${EVAL_PROMPTS:-}

if [ "${SMOKE}" = "1" ]; then
  N_PROMPTS=${N_PROMPTS:-256}; MAX_NEW=${MAX_NEW:-320}; STEPS=${STEPS:-300}
  EVAL_EVERY=${EVAL_EVERY:-100}; SAVE_EVERY=${SAVE_EVERY:-300}; GEN_BATCH=${GEN_BATCH:-32}
  TAG=smoke
else
  N_PROMPTS=${N_PROMPTS:-7473}; MAX_NEW=${MAX_NEW:-512}; STEPS=${STEPS:-20000}
  EVAL_EVERY=${EVAL_EVERY:-1000}; SAVE_EVERY=${SAVE_EVERY:-2500}; GEN_BATCH=${GEN_BATCH:-64}
  TAG=full
fi

# The default geometry, matching the released checkpoint. Change these and the adapter is no
# longer comparable to it.
N_LAYERS=${N_LAYERS:-8}; Q_HEADS=${Q_HEADS:-8}; MLP_RANK=${MLP_RANK:-256}
K=${K:-4}; N_MASK=${N_MASK:-4}; ANCHORS=${ANCHORS:-16}
BATCH=${BATCH:-4}; LR=${LR:-1e-4}; MAX_SEQ=${MAX_SEQ:-1024}
OUT=${OUT:-${WORK}/adapter_${TAG}}
SHARDS=${WORK}/shards
mkdir -p "${WORK}" "${SHARDS}"

N_GPU=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
[ "${N_GPU}" = "0" ] && N_GPU=1
GEN_GPUS=${GEN_GPUS:-${N_GPU}}; TRAIN_GPUS=${TRAIN_GPUS:-${N_GPU}}

run() { if [ "${DRYRUN}" = "1" ]; then printf '  DRYRUN: %s\n' "$*"; else eval "$@"; fi; }

echo "=== dStreamer adapter SFT (${TAG}) ====================================="
echo "    model     ${MODEL}"
echo "    adapter   ${N_LAYERS} layers, q_heads ${Q_HEADS}, rank ${MLP_RANK}"
echo "    window    K=${K} n_mask=${N_MASK} anchors/seq=${ANCHORS}"
echo "    train     ${STEPS} steps, lr ${LR}, batch ${BATCH}/rank x ${TRAIN_GPUS} ranks"
echo "    data      ${DATA}"
echo "    eval      ${EVAL_PROMPTS:-GSM8K test (default)}, every ${EVAL_EVERY} steps"
echo "    output    ${OUT}"
echo

# ── 1. data ──────────────────────────────────────────────────────────────────
if [ -s "${DATA}" ]; then
  echo "=== 1/3  using existing ${DATA} ($(wc -l < "${DATA}" 2>/dev/null || echo ?) rows)"
elif [ "${GEN}" = "1" ]; then
  echo "=== 1/3  self-distilling ${N_PROMPTS} greedy completions on ${GEN_GPUS} GPU(s)"
  # Strided shards: gen_completions takes rows[:n] then rows[shard::num_shards], so each
  # shard gets the SAME --n and they partition it. Each needs its own --output.
  pids=(); i=0
  while [ "${i}" -lt "${GEN_GPUS}" ]; do
    run "CUDA_VISIBLE_DEVICES=${i} ${PY} training/sft/gen_completions.py \
      --model ${MODEL} --dataset gsm8k --split train --n ${N_PROMPTS} \
      --num-shards ${GEN_GPUS} --shard-idx ${i} \
      --batch-size ${GEN_BATCH} --max-new-tokens ${MAX_NEW} --sort-by-length \
      --output ${SHARDS}/shard_${i}.jsonl > ${SHARDS}/gen_${i}.log 2>&1 &"
    [ "${DRYRUN}" = "1" ] || pids+=($!)
    i=$((i + 1))
  done
  if [ "${DRYRUN}" != "1" ]; then
    fail=0
    for j in "${!pids[@]}"; do
      wait "${pids[$j]}" || { echo "*** shard ${j} FAILED -- ${SHARDS}/gen_${j}.log"; fail=1; }
    done
    [ "${fail}" = "1" ] && { tail -20 "${SHARDS}"/gen_*.log; exit 1; }
    cat "${SHARDS}"/shard_*.jsonl > "${DATA}"
    echo "    merged $(wc -l < "${DATA}") rows -> ${DATA}"
  fi
else
  echo "*** no data. Pick one:"
  echo "      DATA=/path/completions.jsonl  bash $0"
  echo "      GEN=1                         bash $0   # self-distil GSM8K"
  echo
  echo "    The file must hold the TARGET'S OWN GREEDY completions, with 'prompt' (raw"
  echo "    question) and 'completion' per record. A prompts-only file has nothing to"
  echo "    train on and stage 2 will say so."
  exit 1
fi

# ── 2. validate before spending GPU hours ────────────────────────────────────
echo
echo "=== 2/3  validating (schema, template round-trip, eos, eval overlap)"
if ! run "${PY} training/sft/check_dataset.py --data ${DATA} --model ${MODEL} --max-seq ${MAX_SEQ}"; then
  echo "*** validation FAILED -- do not train on this; see above"; exit 1
fi

# ── 3. train ─────────────────────────────────────────────────────────────────
echo
echo "=== 3/3  training"
WB=""; [ -n "${WANDB_PROJECT:-}" ] && WB="--wandb-project ${WANDB_PROJECT} --wandb-name ds-${TAG}"
EP=""; [ -n "${EVAL_PROMPTS}" ] && EP="--eval-prompts ${EVAL_PROMPTS}"
run "torchrun --nproc_per_node ${TRAIN_GPUS} --standalone \
  training/sft/train_adapter.py \
  --model ${MODEL} --data ${DATA} \
  --n-adapter-layers ${N_LAYERS} --adapter-q-heads ${Q_HEADS} --adapter-mlp-rank ${MLP_RANK} \
  --window-size ${K} --n-mask ${N_MASK} --anchors-per-seq ${ANCHORS} \
  --batch-size ${BATCH} --max-seq-len ${MAX_SEQ} --lr ${LR} --steps ${STEPS} \
  --eval-every ${EVAL_EVERY} --eval-batch 64 --eval-max-new-tokens 256 \
  --save-every ${SAVE_EVERY} --log-every 20 \
  --output-dir ${OUT} ${EP} ${WB}"

echo
echo "=== done ==============================================================="
echo "    checkpoint  ${OUT}/step_${STEPS}/adapter.pt"
echo
echo "    Judge on [REAL-DECODE acc_len X/$((N_MASK - 1))] -- the decode loop's own number on"
echo "    held-out prompts. The teacher-forced acc_len printed every --log-every is an"
echo "    UPPER BOUND: a rejection costs nothing there, but in real decoding it changes the"
echo "    context every later window conditions on."
echo
echo "    Benchmark it:"
echo "      python inference/dstreamer/benchmark_speedup.py \\"
echo "        --adapter-ckpt ${OUT}/step_${STEPS}/adapter.pt"
