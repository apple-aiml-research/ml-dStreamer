#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""TOKEN EXACTNESS: does speculative streaming reproduce the target's greedy stream?

The citable evidence that greedy speculative streaming is lossless. The controls are the
point:

  SAME MODEL OBJECT for both paths. The AR baseline runs through THIS package's own
    target stack (input_stream_ids=None -> target only, adapter never invoked), NOT
    HuggingFace's Qwen3ForCausalLM. Those are two correct implementations of identical
    math: bit-exact in fp64, but they can disagree on bf16 argmaxes at near-ties. Comparing
    across them produces phantom "divergences" even at K=1, where no speculation happens.

  SAME CACHE WIDTH for both. Attention reads the whole cache, so a different width is a
    different reduction shape and a different floating-point result.

  ONE DTYPE, swept. bf16 diverges (expected, below); fp32 is where exactness holds.

WHY bf16 IS EXPECTED TO DIVERGE, AND WHY THAT IS NOT A DEFECT
AR computes position p's logits with ONE query row; dStreamer computes it with K rows batched
together. Same math, but a K-row matmul accumulates in a different order, and floating
point addition is not associative. bf16 has 8 mantissa bits, so a large logit carries
rounding error wider than the top-2 gap at a genuine near-tie. argmax is a hard
decision with no tolerance, and greedy acceptance has no probabilistic slack (unlike
rejection-sampling speculative decoding), so one flipped argmax changes the prefix and
everything after it in that row. Judge exactness in fp32.

WHAT "EXACT" MEANS
Not "byte-identical to some other implementation's AR run" -- unachievable in bf16 and not
a property anyone needs. It means: given the same arithmetic, accepting on argmax-match
reproduces the target's own greedy stream.

THREE OUTCOMES, classified separately because conflating them misreads the result:
  exact   : identical token lists
  prefix  : every shared token agrees, one list is longer. EXPECTED -- AR stops at exactly
            max_new_tokens while dStreamer accepts a whole window first, so dStreamer can overshoot by
            up to K-1. Not a defect.
  diverge : differ at an index before either ends. THE violation.

Usage (from the repo root):
    PYTHONPATH=. python inference/dstreamer/verify_exactness.py \
        --model Qwen/Qwen3-4B --adapter-ckpt /path/adapter.pt \
        --batch-size 32 --n-batches 4 --dtype fp32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.decode_ar import decode_ar
from inference.dstreamer.decode_spec import decode_spec
from inference.dstreamer.contiguous_kv import ContiguousKV, make_pack_contiguous
from inference.dstreamer.benchmark_speedup import classify, load_adapter
from inference.dstreamer.prompt_format import (
    format_prompt as _fmt, StopChecker, DEFAULT_STOPS,
)


def compare(name_a, a_list, name_b, b_list, tok, examples):
    counts = {"exact": 0, "prefix": 0, "diverge": 0}
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        kind, idx = classify(a, b)
        counts[kind] += 1
        if kind == "diverge" and len(examples) < 5:
            examples.append(dict(
                pair=f"{name_a} vs {name_b}", row=i, first_diff=idx,
                len_a=len(a), len_b=len(b), tok_a=a[idx], tok_b=b[idx],
                ctx_a=tok.decode(a[max(0, idx - 12):idx + 8]),
                ctx_b=tok.decode(b[max(0, idx - 12):idx + 8])))
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--adapter-ckpt", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-batches", type=int, default=4)
    p.add_argument("--window-size", type=int, default=4)
    p.add_argument("--n-mask", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--n-adapter-layers", type=int, default=None,
                   help="Defaults to the checkpoint's own saved config.")
    p.add_argument("--adapter-q-heads", type=int, default=None)
    p.add_argument("--adapter-mlp-rank", type=int, default=None)
    p.add_argument("--dtype", default="fp32", choices=["bf16", "fp32", "fp64"],
                   help="fp64 on a 4B model needs ~32GB for weights alone and is much "
                        "slower; use tiny batch/tokens if you try it.")
    p.add_argument("--attn-impl", default="sdpa", choices=["eager", "sdpa"])
    p.add_argument("--prompt-style", default="chat", choices=["auto", "chat", "plain"])
    p.add_argument("--stop", nargs="*", default=None,
                   help="Stop markers for ALL THREE paths. Bare --stop uses DEFAULT_STOPS. "
                        "Exercises the stop_checker branch. AR and dStreamer run byte-identical "
                        "stop logic, so with stops on the comparison should be EXACT rather "
                        "than 'prefix': both halt at the same marker instead of AR running "
                        "to the token limit.")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0.0 (default) is the greedy argmax path. >0 samples "
                        "via position-indexed inverse-CDF (accept.py) -- AR and dStreamer get "
                        "the SAME seed per batch below, which is what makes exactness "
                        "hold at temperature>0 the same way it already holds at 0.")
    p.add_argument("--seed", type=int, default=0,
                   help="Base seed; batch bi uses seed+bi so batches don't all draw "
                        "the identical table, while AR and dStreamer still share one seed "
                        "within a batch.")
    p.add_argument("--output", default="/tmp/v_exactness.json")
    args = p.parse_args()

    device = torch.device("cuda:0")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp64": torch.float64}[args.dtype]
    # TF32 would give fp32 only ~10 mantissa bits, comparable to bf16, making an fp32
    # run useless as a precision control.
    torch.set_float32_matmul_precision("highest" if args.dtype != "bf16" else "high")
    K, n_mask = args.window_size, args.n_mask

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ds = load_dataset("gsm8k", "main", split="test")
    n = args.batch_size * args.n_batches
    samples = list(ds.select(range(min(n, len(ds)))))
    all_pil = [tok.encode(_fmt(tok, s["question"], args.prompt_style),
                          add_special_tokens=False) for s in samples]
    L_max = max(len(x) for x in all_pil)

    # ONE width for both paths. dStreamer needs L_max + max_new + 2K (its frontier bound); AR
    # needs only +1, but giving AR a narrower cache would change its reduction shape and
    # manufacture differences that have nothing to do with speculation.
    cache = L_max + args.max_new_tokens + 2 * K

    print(f"\n[exact] {args.model}  B={args.batch_size} x {args.n_batches}  K={K} "
          f"n_mask={n_mask}  {args.dtype}  attn={args.attn_impl}  "
          f"temperature={args.temperature}  seed={args.seed}")
    print(f"[exact] ONE cache width {cache} for AR and dStreamer; AR runs through the dStreamer "
          f"target stack", flush=True)

    # Read the geometry from the checkpoint BEFORE building, or from_pretrained uses
    # its defaults (4 layers / 32 q-heads / rank 1024) and load_adapter then rejects
    # the mismatched tensors. The assert catches it, but reading the config is the fix.
    blob = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=False)
    ck = blob.get("config", {}) if isinstance(blob, dict) else {}
    del blob
    n_layers = args.n_adapter_layers or ck.get("n_adapter_layers") or 8
    q_heads = args.adapter_q_heads or ck.get("adapter_q_heads") or 8
    mlp_rank = args.adapter_mlp_rank or ck.get("adapter_mlp_rank") or 256
    for key, got in (("window_size", K), ("n_mask", n_mask), ("prompt_style", args.prompt_style)):
        if key in ck and ck[key] != got:
            print(f"[warn] checkpoint trained with {key}={ck[key]}, running with {got}",
                  flush=True)
    print(f"[exact] adapter geometry: {n_layers} layers / {q_heads} q-heads / "
          f"rank {mlp_rank}  (from checkpoint config)", flush=True)

    ds_model = DiffSpecQwen3ForCausalLM.from_pretrained(
        args.model, n_adapter_layers=n_layers, adapter_q_heads=q_heads,
        adapter_mlp_rank=mlp_rank, torch_dtype=dtype,
        attn_implementation=args.attn_impl).to(device).eval()
    n_t, n_p, saved, step = load_adapter(ds_model, args.adapter_ckpt, device)
    print(f"[exact] loaded {n_t} adapter tensors ({n_p/1e6:.1f}M) from step {step}", flush=True)
    for prm in ds_model.parameters():
        prm.requires_grad_(False)
    mask_id = tok.convert_tokens_to_ids("[MASK]")
    if mask_id is None or mask_id == tok.unk_token_id:
        mask_id = ds_model.config.vocab_size - 1

    spec_fn, model = ds_model.forward_spec, ds_model
    if not args.no_graph:
        torch._dynamo.config.recompile_limit = max(
            getattr(torch._dynamo.config, "recompile_limit", 8), 64)
        spec_fn = torch.compile(ds_model.forward_spec, mode="reduce-overhead")
        model = torch.compile(ds_model, mode="reduce-overhead")

    tot = {"AR-dStreamer": {"exact": 0, "prefix": 0, "diverge": 0}}
    examples, per_batch = [], []

    for bi in range(args.n_batches):
        s = bi * args.batch_size
        pil = all_pil[s:s + args.batch_size]
        if not pil:
            break

        stops = (DEFAULT_STOPS if args.stop == [] else args.stop) if args.stop is not None else None
        mk_sc = (lambda: StopChecker(tok, stops, len(pil))) if stops else (lambda: None)
        batch_seed = args.seed + bi

        ar_c, _ = decode_ar(
            model, pil, args.max_new_tokens, tok.eos_token_id, device, dtype,
            max_cache_len=cache, prompt_pad_len=L_max, stop_checker=mk_sc(),
            collect_timings=True, temperature=args.temperature, seed=batch_seed)

        holder = ContiguousKV(ds_model.config, len(pil), cache, dtype, device)
        ds_c, ds_t = decode_spec(
            model, spec_fn, pil, mask_id, K, n_mask, args.max_new_tokens,
            tok.eos_token_id, device, dtype, cache, prompt_pad_len=L_max,
            kv=holder.kv, packer=make_pack_contiguous(holder.buf, "gather"),
            stop_checker=mk_sc(), collect_timings=True,
            temperature=args.temperature, seed=batch_seed)
        holder.assert_views_intact()
        del holder
        torch.cuda.empty_cache()

        c2 = compare("AR", ar_c, "dStreamer", ds_c, tok, examples)
        for kk in c2:
            tot["AR-dStreamer"][kk] += c2[kk]
        per_batch.append(dict(batch=bi, AR_DS=c2, acc_len=ds_t["mean_accept_len"]))
        print(f"[batch {bi}] acc_len {ds_t['mean_accept_len']:.3f}   "
              f"AR-dStreamer {c2['exact']}/{c2['prefix']}/{c2['diverge']}   "
              f"(exact/prefix/DIVERGE)", flush=True)

    n_rows = sum(tot["AR-dStreamer"].values())
    print(f"\n{'='*78}")
    print(f"  TOKEN EXACTNESS  --  {args.dtype}, {n_rows} rows, cache {cache} shared")
    print(f"{'='*78}")
    print(f"  {'comparison':<12}{'exact':>8}{'prefix':>8}{'DIVERGE':>9}   verdict")
    ok = True
    for k in ("AR-dStreamer",):
        t = tot[k]
        good = t["diverge"] == 0
        ok &= good
        print(f"  {k:<12}{t['exact']:>8}{t['prefix']:>8}{t['diverge']:>9}   "
              f"{'EXACT' if good else '*** DIVERGES ***'}")
    for e in examples:
        print(f"\n  {e['pair']} row {e['row']} @tok {e['first_diff']} "
              f"(lens {e['len_a']}/{e['len_b']}) {e['tok_a']} vs {e['tok_b']}")
        print(f"    A ...{e['ctx_a']!r}")
        print(f"    B ...{e['ctx_b']!r}")
    print(f"\n  prefix != divergence: dStreamer overshoots max_new_tokens by up to K-1={K-1} "
          f"because it accepts a whole window before checking the limit. Every shared "
          f"token still agrees.")
    print(f"\n  {'SPECULATIVE STREAMING IS TOKEN-EXACT in ' + args.dtype if ok else 'NOT exact -- see above'}")
    print(f"{'='*78}\n")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(
        config=vars(args), cache=cache, totals=tot, per_batch=per_batch,
        diverging=examples, all_exact=ok), indent=2))
    print(f"[save] {args.output}", flush=True)


if __name__ == "__main__":
    main()
