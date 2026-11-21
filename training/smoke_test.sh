#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Small end-to-end runs of every training path, on GPUs, in one go. Each stage feeds the
# next, so a pass here means the whole chain works -- not that it reaches paper numbers.
#
#     bash training/smoke_test.sh                 # all stages
#     STAGES="sft rl" bash training/smoke_test.sh # a subset
#
#   data       self-distil 64 GSM8K completions with the target (gen_completions.py);
#              skipped when data/toy/gsm8k_qwen3_4b_greedy.jsonl is present (GEN=1 forces it)
#   sft        adapter SFT, --objective allmask        (the decode condition)
#   diffusion  adapter SFT, --objective diffusion      (random reveal ratio)
#   distill    consistency distillation, resumed from the diffusion checkpoint
#   rl         adapter GRPO with the top-k acceptance reward, from the distill checkpoint
#   arhead     GRU draft head on top of the distill checkpoint
#   rlvr       base-policy RLVR from the RL checkpoint: --mode ar, frozen and online
#              (dStreamer++), 3 steps each
#
# Needs the base environment (pip install -r requirements.txt, transformers==4.51.0) and
# >= 2 GPUs (RLVR uses 2; everything else 1). Runs from the repo root; outputs go to
# $WORK (default /tmp/ds_smoke).

set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python}
MODEL=${MODEL:-Qwen/Qwen3-4B}
WORK=${WORK:-/tmp/ds_smoke}
STAGES=${STAGES:-"data sft diffusion distill rl arhead rlvr"}
GPU=${GPU:-0}
RLVR_GPUS=${RLVR_GPUS:-0,1}
STEPS=${STEPS:-30}
mkdir -p "$WORK"

TOY=data/toy/gsm8k_qwen3_4b_greedy.jsonl
if [ -f "$TOY" ] && [ "${GEN:-0}" != 1 ]; then
  DATA=$TOY; STAGES=" $STAGES "; STAGES=${STAGES/ data / }
  echo "  using the shipped toy dataset $TOY (GEN=1 regenerates it)"
else
  DATA=$WORK/data.jsonl
fi
# shared adapter geometry: the shipping K=4 recipe
GEOM="--n-adapter-layers 8 --adapter-q-heads 8 --adapter-mlp-rank 256 --window-size 4 --n-mask 4"
SFT_COMMON="--model $MODEL --data $DATA $GEOM --anchors-per-seq 16 --batch-size 2
  --max-seq-len 512 --steps $STEPS --warmup 5 --log-every 5 --eval-every 0 --val-every 0
  --save-every 0"

declare -a RESULTS
hr() { printf '%s\n' "=============================================================================="; }
run_stage() {
  local name=$1; shift
  case " $STAGES " in *" $name "*) ;; *) return 0 ;; esac
  hr; echo "  STAGE $name"; hr
  local log="$WORK/$name.log"
  if ( "$@" ) > >(tee "$log") 2>&1; then
    RESULTS+=("PASS  $name"); return 0
  fi
  RESULTS+=("FAIL  $name   (log: $log)")
  echo "  *** $name FAILED -- see $log"
  return 1
}

ckpt() { echo "$WORK/$1/step_$STEPS"; }

run_stage data env CUDA_VISIBLE_DEVICES=$GPU $PY training/sft/gen_completions.py \
  --model "$MODEL" --dataset gsm8k --split train --n 64 --batch-size 32 \
  --max-new-tokens 160 --output "$DATA"

run_stage sft env CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc_per_node 1 --standalone \
  training/sft/train_adapter.py $SFT_COMMON --objective allmask --output-dir "$WORK/sft"

run_stage diffusion env CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc_per_node 1 --standalone \
  training/sft/train_adapter.py $SFT_COMMON --objective diffusion --output-dir "$WORK/diffusion"

run_stage distill env CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc_per_node 1 --standalone \
  training/sft/train_adapter.py $SFT_COMMON --objective distill --lr 3e-5 \
  --resume-adapter "$(ckpt diffusion)/adapter.pt" --output-dir "$WORK/distill"

run_stage rl env CUDA_VISIBLE_DEVICES=$GPU $PY training/rl/train_rl.py \
  --target-model "$MODEL" --sft-ckpt "$(ckpt distill)" --data "$DATA" \
  --output-dir "$WORK/rl" --n-mask 4 --window-size 4 --anchors-per-example 1 \
  --anchors-per-sequence 8 --group-size 8 --max-seq 512 --reward topk --reward-topk 2 \
  --lr 1e-5 --max-steps 20 --warmup-steps 2 --log-interval 5 --eval-interval 0

run_stage arhead env CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc_per_node 1 --standalone \
  training/ar_head/train_arhead.py --model "$MODEL" --data "$DATA" $GEOM \
  --resume-adapter "$(ckpt distill)/adapter.pt" --freeze-adapter \
  --anchors-per-seq 8 --batch-size 2 --max-seq-len 512 --steps $STEPS \
  --eval-every 0 --save-every $STEPS --output-dir "$WORK/arhead"

# one line on purpose: it is expanded inside `bash -c`, where a newline ends the command
RLVR="CUDA_VISIBLE_DEVICES=$RLVR_GPUS torchrun --nproc_per_node 2 --standalone training/rlvr/train_rlvr.py --model $MODEL --window-size 4 --n-mask 4 --batch-size 1 --n-samples 4 --max-new-tokens 128 --steps 3 --save-every 0"
run_stage rlvr bash -c "set -e
  env $RLVR --mode ar --verify-lossless-every 0 --output-jsonl $WORK/rlvr_ar.jsonl
  env $RLVR --mode frozen --adapter-ckpt $WORK/rl/step_20/adapter.pt --output-jsonl $WORK/rlvr_frozen.jsonl
  env $RLVR --mode online --adapter-ckpt $WORK/rl/step_20/adapter.pt --n-collect 4 \
      --output-jsonl $WORK/rlvr_online.jsonl"

hr
echo "  SMOKE TEST SUMMARY   ($WORK)"
for r in "${RESULTS[@]}"; do echo "    $r"; done
hr
case "${RESULTS[*]}" in *FAIL*) exit 1 ;; esac
