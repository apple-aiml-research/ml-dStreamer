#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Convert the adapter and run dStreamer speculative decoding under vLLM. GPU required.
#
#     bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <path/to/dstreamer-qwen3-4b-adapter.pt>
#     bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <path/to/adapter.pt> --cudagraphs
#
# Assumes `bash vllm-port/setup.sh` has succeeded.
#
# WHAT TO JUDGE THIS RUN BY -- and it is NOT the output text
# Every failure mode in this port costs ACCEPTANCE, not correctness. dStreamer's verify
# path is pure base model, so a mis-wired adapter proposes valid-but-bad tokens: greedy
# output stays exactly right while the speedup silently disappears. So a run that prints a
# correct answer proves almost nothing. The number that matters is the acceptance rate,
# printed at the end; compare it against what the eager implementation reports for the
# same adapter.
#
# enforce_eager is ON by default, deliberately: it takes cudagraph capture out of the
# picture so a first-contact failure is unambiguous. Add --cudagraphs once it passes.

set -e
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
# The prompt formatter and dataset loader come from the eager implementation at the repo
# root, so check up front rather than failing several frames into a python import.
[ -n "$DSTREAMER_ROOT" ] || { echo "FATAL: no inference/dstreamer/modeling.py above $DS_ROOT."; \
  echo "  vllm-port/ holds only the vLLM port; run it from a full dStreamer checkout."; exit 1; }
export PYTHONPATH="$DS_ROOT:$DSTREAMER_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Optional per-host exports (e.g. an LD_LIBRARY_PATH every GPU process needs).
[ -f "$DS_ROOT/.vllm_env.sh" ] && . "$DS_ROOT/.vllm_env.sh"

ADAPTER=""            # required: --adapter <path/to/dstreamer-qwen3-4b-adapter.pt>
TARGET=Qwen/Qwen3-4B
DRAFT_DIR=/tmp/dstreamer-qwen3-4b-draft
NUM_SPEC=""           # default: the adapter's n_mask - 1 (MASK slot 0's logits are discarded)
MAX_TOKENS=128
ENFORCE_EAGER=True
GPU=0

while [ $# -gt 0 ]; do
  case "$1" in
    --adapter)    ADAPTER="$2"; shift 2 ;;
    --target)     TARGET="$2"; shift 2 ;;
    --draft-dir)  DRAFT_DIR="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --num-spec)   NUM_SPEC="$2"; shift 2 ;;
    --gpu-id)     GPU="$2"; shift 2 ;;
    --cudagraphs) ENFORCE_EAGER=False; shift ;;
    --reconvert)  RECONVERT=1; shift ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done
ADAPTER=$(in_path "$ADAPTER"); DRAFT_DIR=$(out_path "$DRAFT_DIR")
[ -n "$ADAPTER" ] || { echo "usage: $0 --adapter <path/to/dstreamer-qwen3-4b-adapter.pt> [--target ID] [--cudagraphs] ..."; exit 2; }

RECONVERT=${RECONVERT:-0}

hr() { printf '%s\n' "------------------------------------------------------------------------------"; }

printf '==============================================================================\n'
printf '  dStreamer under vLLM\n'
printf '    adapter    : %s\n' "$ADAPTER"
printf '    target     : %s\n' "$TARGET"
printf '    draft dir  : %s\n' "$DRAFT_DIR"
printf '    enforce_eager: %s\n' "$ENFORCE_EAGER"
printf '==============================================================================\n'

hr
if [ ! -f "$ADAPTER" ]; then
  echo "  adapter not found at $ADAPTER"
  echo "  pass a trained adapter checkpoint (training/sft/train_adapter.py writes adapter.pt)"
  exit 1
fi

# RECONVERT WHEN THE CONVERTER HAS CHANGED. Skipping conversion just because config.json
# exists would keep serving a stale draft directory after a converter fix (e.g. a wrong
# mask token id), and the only symptom would be low acceptance. The converter stamps its
# own md5 into config.json, so staleness is detectable instead of remembered.
CONVERTER_MD5=$( { md5sum "$DS_ROOT/scripts/convert_adapter_to_vllm.py" 2>/dev/null \
                   || md5 -q "$DS_ROOT/scripts/convert_adapter_to_vllm.py"; } | cut -d' ' -f1 )
DRAFT_MD5=""
[ -f "$DRAFT_DIR/config.json" ] && DRAFT_MD5=$("$PY" - "$DRAFT_DIR/config.json" <<'P' 2>/dev/null
import json, sys
print(json.load(open(sys.argv[1])).get("_dstreamer_converter_md5", ""))
P
)
if [ -f "$DRAFT_DIR/config.json" ] && [ "$DRAFT_MD5" = "$CONVERTER_MD5" ] && [ "$RECONVERT" != 1 ]; then
  echo "  draft dir already converted by THIS converter: $DRAFT_DIR"
  "$PY" - "$DRAFT_DIR/config.json" <<'P'
import json, sys
c = json.load(open(sys.argv[1]))
print(f"    mask_token_id={c.get('mask_token_id')}  vocab_size={c.get('vocab_size')}"
      f"  (vocab_size-1={c.get('vocab_size', 1) - 1})")
if c.get("mask_token_id") != c.get("vocab_size", 1) - 1:
    print("    WARNING: mask_token_id is not vocab_size-1. Unless it was overridden on")
    print("             purpose, acceptance will be near zero and nothing will raise.")
P
else
  if [ -n "$DRAFT_MD5" ] && [ "$DRAFT_MD5" != "$CONVERTER_MD5" ]; then
    echo "  the draft dir was built by a DIFFERENT converter revision -- reconverting"
  fi
  echo "  converting the adapter to a vLLM-loadable draft directory"
  # vLLM's speculative_config.model must be a directory with a config.json naming a
  # registered architecture; the training side ships a bare .pt.
  PYTHONPATH="$DS_ROOT" "$PY" scripts/convert_adapter_to_vllm.py \
    --adapter "$ADAPTER" --target "$TARGET" --out "$DRAFT_DIR"
fi

# num_speculative_tokens must equal the trained n_mask - 1; the proposer asserts it.
if [ -z "$NUM_SPEC" ]; then
  NUM_SPEC=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['dstreamer_config']['n_mask'] - 1)" \
             "$DRAFT_DIR/config.json")
fi
echo "  num_speculative_tokens = $NUM_SPEC (n_mask - 1)"

hr
echo "  generating"
cd "$VLLM_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" \
DS_TARGET="$TARGET" DS_DRAFT="$DRAFT_DIR" DS_NUM_SPEC="$NUM_SPEC" \
DS_MAX_TOKENS="$MAX_TOKENS" DS_EAGER="$ENFORCE_EAGER" \
"$PY" - <<'PYRUN'
import os
from vllm import LLM, SamplingParams

llm = LLM(
    model=os.environ["DS_TARGET"],
    dtype="bfloat16",
    gpu_memory_utilization=0.85,
    max_model_len=2048,
    enforce_eager=os.environ["DS_EAGER"] == "True",
    speculative_config={
        "method": "dstreamer",
        "model": os.environ["DS_DRAFT"],
        "num_speculative_tokens": int(os.environ["DS_NUM_SPEC"]),
    },
    disable_log_stats=False,
)

questions = [
    "What is 17 * 23? Think step by step.",
    "Natalia sold clips to 48 friends in April, and half as many in May. "
    "How many clips did she sell altogether?",
    "If a train travels 60 miles in 1.5 hours, what is its average speed?",
]

# THE CHAT TEMPLATE IS NOT OPTIONAL. The Qwen3 adapter was trained with
# prompt_style="chat" (it is in the checkpoint's own saved config), and the eager harness
# feeds it apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)
# -- see inference/dstreamer/prompt_format.py:format_prompt(tok, q, "chat", ...).
#
# Passing raw strings to llm.generate() skips the template entirely, which puts the
# adapter off-distribution: it drafts only generic filler (space, comma, newline,
# " the") and acceptance collapses. Nothing about that failure is visible as an error.
tok = llm.get_tokenizer()
try:
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in questions
    ]
except TypeError:
    # older chat templates reject enable_thinking; the template then decides
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
print(f"\n  chat template applied; first prompt begins: {prompts[0][:70]!r}\n")

out = llm.generate(
    prompts,
    SamplingParams(temperature=0, max_tokens=int(os.environ["DS_MAX_TOKENS"])),
)
for i, o in enumerate(out):
    print(f"\n--- prompt {i} ---\n{o.outputs[0].text}")

print("\n" + "-" * 78)
# vLLM's metric reader returns several TYPES: Counter/Gauge carry .value, while
# vllm:spec_decode_num_accepted_tokens_per_pos is a Vector carrying .values (a list).
# Reading .value off every metric would raise AttributeError after a successful
# generation, so both shapes are handled.
metrics = {}
for m in llm.get_metrics():
    if hasattr(m, "value"):
        metrics[m.name] = m.value
    elif hasattr(m, "values"):
        metrics[m.name] = list(m.values)

print("  spec-decode metrics:")
for name in sorted(n for n in metrics if "spec_decode" in n):
    print(f"    {name} = {metrics[name]}")

drafts = metrics.get("vllm:spec_decode_num_drafts")
drafted = metrics.get("vllm:spec_decode_num_draft_tokens")
accepted = metrics.get("vllm:spec_decode_num_accepted_tokens")
per_pos = metrics.get("vllm:spec_decode_num_accepted_tokens_per_pos")

if not drafts:
    print("\n    NO DRAFTS RECORDED -- the drafter never proposed anything.")
    print("    The output above is then plain autoregressive decoding and says nothing")
    print("    about dStreamer. Check that method='dstreamer' actually selected our")
    print("    proposer (the log should show 'self.drafter = DStreamerProposer').")
else:
    # tok/iter is what the eager harness reports: tokens COMMITTED per window, i.e. the
    # bonus token plus however many drafts were accepted, averaged over windows.
    tok_per_iter = 1.0 + accepted / drafts
    rate = accepted / drafted if drafted else 0.0
    print(f"\n    drafts (windows)   : {drafts}")
    print(f"    draft tokens       : {drafted}")
    print(f"    accepted tokens    : {accepted}")
    print(f"    acceptance rate    : {rate:.3f}   (accepted / drafted)")
    print(f"    tok/iter           : {tok_per_iter:.2f}   (1 + accepted/drafts)")
    if per_pos:
        print(f"    accepted per pos   : {per_pos}  (position 0 is the first drafted slot)")
    if tok_per_iter < 2.0:
        print("\n    *** tok/iter is far below what a trained adapter gives. The text above may still")
        print("    *** be correct -- the verify path is pure base model -- so this is the")
        print("    *** signature of a WIRING bug, not of the method. Check in order:")
        print("    ***   1. adapter_depth_map in the draft config.json matches training")
        print("    ***   2. mask_token_id matches what training fed the MASK slots")
        print("    ***   3. the per-position histogram above: all-zeros past position 0")
        print("    ***      means only the bonus token is ever right, i.e. the adapter's")
        print("    ***      own predictions are garbage")
PYRUN
