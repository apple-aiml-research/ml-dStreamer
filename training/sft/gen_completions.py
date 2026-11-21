#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Generate the target's OWN greedy continuations as a training JSONL.

Self-distillation data: the adapter's job is to predict what THIS model would say,
so the completions must be this model's own output, not corpus text. Emits
    {"prompt": "<RAW question>", "completion": "<generated text>", "thinking": bool, ...}
one per line -- the format training/sft/train_adapter.py::load_completions expects.

NOTE the "prompt" field holds the RAW question, NOT the chat-templated string.
That is deliberate, and it is why load_completions re-applies the template before
concatenating: naively concatenating a raw prompt with a completion trains the adapter
on windows whose context contains no chat-template tokens at all, while inference always
has them -- alone enough to collapse acceptance no matter how well the loss converged.

Greedy (temperature 0) so the data is exactly reproducible and exactly what the
verify pass will accept. Sampling would train the adapter toward tokens the greedy
verify path then rejects.

Usage (from the repo root):
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python \
        training/sft/gen_completions.py \
        --model Qwen/Qwen3-4B --n 64 --max-new-tokens 96 \
        --output /tmp/completions_64.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from inference.dstreamer.decode_ar import decode_ar


def load_ar_model(model_id, dtype, attn_impl, device):
    """Plain frozen AR target. Inlined rather than imported from the benchmark module so
    training does not depend on benchmark code."""
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True, attn_implementation=attn_impl,
    ).to(device).eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m
from inference.dstreamer.prompt_format import (
    encode_prompt, describe, DEFAULT_STOPS, truncate_at_stop,
    format_prompt as format_prompt_for_len,
)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--prompts-jsonl", default=None,
                   help="JSONL of prompts, one per line, read from 'text' / 'prompt' / 'question'. "
                        "Overrides --dataset. Any other fields (e.g. source) are carried through to "
                        "the output so a later per-source eval is possible.")
    p.add_argument("--num-shards", type=int, default=1,
                   help="Split the prompt list into this many shards and process only --shard-idx, "
                        "so generation can run one shard per GPU in parallel. Shards are "
                        "STRIDED (i::n) not contiguous, so each shard sees the same source mix even "
                        "though the file is source-clustered.")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=64, help="how many prompts")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32,
                   help="generation batch. Rows are left-padded to the batch's longest prompt, so "
                        "grouping similar lengths together wastes less; irrelevant for correctness.")
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--sort-by-length", action="store_true",
                   help="Sort prompts by token length so each batch pads less. Changes output "
                        "ORDER only; the stored text is unaffected.")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--prompt-style", default="auto", choices=["auto", "chat", "plain"],
                   help="auto = chat if the tokenizer has a template, else plain. Qwen3-4B-Base has "
                        "no template so it resolves to plain. Whatever is used here MUST be reused "
                        "for training and inference.")
    p.add_argument("--thinking", action="store_true",
                   help="render prompts in THINKING mode (enable_thinking=True: leaves <think> open "
                        "for the model to reason, instead of injecting an empty <think></think>). "
                        "Pair with a large --max-new-tokens; the stored completion is the model's "
                        "full reasoning + answer. Must match how the adapter will be trained/eval'd.")
    p.add_argument("--stop", nargs="*", default=None,
                   help="Stop markers; the completion is cut at the earliest one. Default for "
                        "plain/base style is [\\n[Question], \\nQuestion:, \\nQ:, \\nA:, \\n\\n]. "
                        "Pass --stop with no values to DISABLE truncation. Ignored for chat style, "
                        "where the model emits EOS on its own.")
    p.add_argument("--min-tokens", type=int, default=8,
                   help="Drop rows whose completion is shorter than this after truncation -- too "
                        "short to yield anchors (each needs n_spec labels after it).")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.prompts_jsonl:
        rows = []
        with open(args.prompts_jsonl) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("text") or r.get("prompt") or r.get("question")
                if q is None:
                    raise ValueError(f"record has no text/prompt/question field: {list(r)}")
                rows.append({"question": q, **{k: v for k, v in r.items()
                                               if k not in ("text", "prompt", "question")}})
        rows = rows[args.start:]
        if args.n > 0:
            rows = rows[:args.n]
        if args.num_shards > 1:
            # STRIDED so a source-clustered file still gives every shard the same mix
            rows = rows[args.shard_idx::args.num_shards]
    else:
        ds = load_dataset(args.dataset, "main", split=args.split)
        n = min(args.n, len(ds) - args.start)
        rows = [ds[args.start + i] for i in range(n)]
        if args.num_shards > 1:
            rows = rows[args.shard_idx::args.num_shards]
    n = len(rows)
    model = load_ar_model(args.model, dt, "sdpa", device)

    style = args.prompt_style
    from inference.dstreamer.prompt_format import resolve_style
    stops = (DEFAULT_STOPS if args.stop is None and resolve_style(tok, style) == "plain"
             else (args.stop or []))
    print(f"\n[gen] {describe(tok, args.prompt_style)}", flush=True)
    print(f"[gen] stop markers: {stops if stops else 'NONE (completions run to max_new_tokens)'}",
          flush=True)
    srcname = args.prompts_jsonl or f"{args.dataset}/{args.split}"
    print(f"[gen] {args.model}  {n} prompts from {srcname}"
          + (f"  shard {args.shard_idx}/{args.num_shards}" if args.num_shards > 1 else "")
          + f"  max_new={args.max_new_tokens}  batch={args.batch_size}  greedy", flush=True)
    if args.sort_by_length:
        # Rows are left-padded to the BATCH's longest prompt, so grouping similar
        # lengths cuts wasted compute when prompt lengths vary widely. Order of the
        # OUTPUT changes; the data itself does not, since we store text, not padded ids.
        rows.sort(key=lambda r: len(tok.encode(
            format_prompt_for_len(tok, r["question"], args.prompt_style, args.thinking),
            add_special_tokens=False)))
        print(f"[gen] sorted by prompt length to reduce padding waste", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_written = n_cut = n_short = 0
    with out.open("w") as f:
        for s in range(0, n, args.batch_size):
            chunk = rows[s:s + args.batch_size]
            pil = [encode_prompt(tok, r["question"], args.prompt_style, args.thinking) for r in chunk]
            L = max(len(x) for x in pil)
            comps = decode_ar(
                model, pil, args.max_new_tokens, tok.eos_token_id, device, dt,
                max_cache_len=L + args.max_new_tokens + 8, prompt_pad_len=L)
            kept_lens = []
            for j, (r, c) in enumerate(zip(chunk, comps)):
                # skip_special_tokens=False: the completion is concatenated onto the
                # formatted prompt at training time, so an EOS the model actually
                # emitted must survive into the data -- dropping it would train the
                # adapter to continue past where generation really stopped.
                ids, txt, cut = truncate_at_stop(tok, c, stops) if stops else (
                    c, tok.decode(c, skip_special_tokens=False), None)
                if len(ids) < args.min_tokens:
                    n_short += 1
                    continue
                if cut is not None:
                    n_cut += 1
                kept_lens.append(len(ids))
                # prompt_tokens lets a checker compare OUR template's length
                # against the generation's -- it is the one field that catches a train/inference prompt
                # mismatch, which is otherwise silent (loss converges, acceptance ~0).
                # rendered_prompt + source let check_dataset.py verify the template
                # round-trip and the eval-set overlap instead of skipping them.
                rec = {"prompt": r["question"], "completion": txt,
                       "thinking": args.thinking,
                       "rendered_prompt": format_prompt_for_len(
                           tok, r["question"], args.prompt_style, args.thinking),
                       "source": r.get("source") or srcname,
                       "prompt_tokens": len(pil[j]),
                       "completion_tokens": len(ids),
                       "total_tokens": len(pil[j]) + len(ids),
                       "n_tokens": len(ids), "n_tokens_raw": len(c),
                       "model": args.model}
                for k, v in r.items():
                    if k != "question" and k not in rec:
                        rec[k] = v
                rec = {k: v for k, v in rec.items() if v is not None}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
            print(f"[gen]   {n_written}/{n}  ({time.perf_counter()-t0:.0f}s)  "
                  f"kept lens {min(kept_lens)}-{max(kept_lens)} "
                  f"(raw {min(len(c) for c in comps)}-{max(len(c) for c in comps)})", flush=True)

    print(f"[gen] wrote {n_written} records -> {out}  ({time.perf_counter()-t0:.0f}s)")
    print(f"[gen]   truncated at a stop marker: {n_cut}/{n_cut+n_written-n_cut} "
          f"| dropped as too short (<{args.min_tokens} tok): {n_short}", flush=True)
    first = json.loads(out.read_text().splitlines()[0])
    print(f"[gen] first record: prompt={first['prompt'][:60]!r}...")
    print(f"[gen]               completion={first['completion'][:80]!r}...")
    print(f"[gen]               n_tokens={first['n_tokens']}")


if __name__ == "__main__":
    main()
