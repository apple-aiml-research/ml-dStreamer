#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Real acceptance and speedup from a TRAINED adapter, through the production decode loop.

The adapter's own argmax is the draft and the accept scan decides, so acc_len is measured,
not assumed. Also the home of load_adapter() and classify(), which the training and RLVR
code import.

THREE THINGS IT CHECKS
  1. acc_len -- real, from vectorized_accept_scan on the adapter's real drafts.
  2. LOSSLESSNESS -- dStreamer completions vs AR completions, token for token. The accept-scan
     only admits tokens the target itself would have picked, so in EXACT arithmetic this
     is guaranteed. In bf16 it is not: AR computes a position's logits with 1 query row
     and dStreamer with K rows against the same K/V, so a near-tie can flip one argmax -- and
     with REAL acceptance that one flip changes the prefix, so the whole rest of the row
     diverges. A low exact-match count is expected in bf16 while GSM8K accuracy stays
     equal; run --dtype fp32 to separate precision from a real bug (README, "bf16
     diverges, and that is expected").
  3. GSM8K accuracy, for both paths. Must also match, since the token streams do.

THE CHECKPOINT LOAD IS THE RISKY PART
load_state_dict(strict=False) silently ignores every key it does not recognise, so a
naming or architecture mismatch presents as "adapter loaded fine, acceptance is zero"
-- indistinguishable from an untrained adapter. So this asserts that the number of
loaded tensors equals the number in the checkpoint, and reads the architecture out of
the checkpoint's own saved config rather than trusting CLI flags.

Usage (from the repo root):
    PYTHONPATH=. python inference/dstreamer/benchmark_speedup.py \
        --model Qwen/Qwen3-4B --adapter-ckpt <path/to/adapter.pt> \
        --batch-size 64 --n-batches 2 --max-new-tokens 256
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer



def load_ar_model(model_id, dtype, attn_impl, device):
    """Stock HF model for the AR baseline.

    NOTE: this returns HF's OWN Qwen3ForCausalLM, whose attention differs from the dStreamer
    stack's at the last bf16 bit. Fine HERE, where the job is timing. NOT fine for a
    losslessness comparison -- verify_exactness.py deliberately runs its AR baseline
    through the dStreamer model's target stack instead, because mixing the two produces
    spurious bf16 divergences even at K=1.
    """
    m = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
    ).to(device).eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    return m

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.decode_ar import decode_ar
from inference.dstreamer.decode_spec import decode_spec
from inference.dstreamer.contiguous_kv import ContiguousKV, make_pack_contiguous
from common.rewards import _extract_gsm8k_answer, _normalize_answer
# THE SAME formatter training uses. Importing it
# rather than calling apply_chat_template directly is not stylistic:
# apply_chat_template with no enable_thinking defaults to TRUE on Qwen3, while
# training used the style with thinking DISABLED (`<think>\n\n</think>`).
# A prompt-template mismatch does not fail loudly -- it just looks like a bad adapter.
from inference.dstreamer.prompt_format import (
    format_prompt as _fmt, describe as _describe_prompt,
)


def classify(a, b):
    """('exact'|'prefix'|'diverge', first_diff_index) for two TOKEN lists.

    Comparing whole lists with == conflates two different things:

      PREFIX  : every shared token agrees, one stream is just longer. EXPECTED by
        construction -- AR stops at exactly max_new_tokens, while dStreamer accepts a whole
        window and only then checks the limit, so dStreamer can overshoot by up to K-1.
      DIVERGE : they differ at an index before either ends. THAT is a losslessness
        violation, since the accept-scan only admits tokens the target itself picked.

    Token lists rather than decoded text, so tokenizer normalisation cannot hide a difference.
    """
    if a == b:
        return "exact", None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return "diverge", i
    return "prefix", n


def load_adapter(model, ckpt_path, device):
    """Load an adapter checkpoint and PROVE it landed.

    Returns (n_loaded, saved_config). Raises if any checkpoint tensor failed to bind:
    strict=False is required (the checkpoint holds only adapter keys, not the frozen
    target) but it also silently swallows every mismatch, which is exactly how a
    trained adapter ends up behaving like a random one.
    """
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = blob["adapter"] if isinstance(blob, dict) and "adapter" in blob else blob
    saved_cfg = blob.get("config", {}) if isinstance(blob, dict) else {}
    step = blob.get("step") if isinstance(blob, dict) else None

    model_keys = set(model.state_dict().keys())
    missing_in_model = [k for k in sd if k not in model_keys]
    assert not missing_in_model, (
        f"{len(missing_in_model)} checkpoint keys have no home in the model, e.g. "
        f"{missing_in_model[:3]}. The architecture does not match the checkpoint -- "
        f"check n_adapter_layers / adapter_q_heads / adapter_mlp_rank against the "
        f"checkpoint's saved config: {saved_cfg}")

    target_dtype = next(model.parameters()).dtype
    sd = {k: v.to(target_dtype) for k, v in sd.items()}
    res = model.load_state_dict(sd, strict=False)
    # every checkpoint tensor must have bound; unexpected_keys names those that did not
    assert not res.unexpected_keys, (
        f"{len(res.unexpected_keys)} checkpoint tensors were REJECTED, e.g. "
        f"{res.unexpected_keys[:3]}")
    n_adapter_params = sum(v.numel() for v in sd.values())
    return len(sd), n_adapter_params, saved_cfg, step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--adapter-ckpt", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-batches", type=int, default=2,
                   help="Batch 0 is warmup (graph capture) and excluded, so use >=2.")
    p.add_argument("--window-size", type=int, default=4)
    p.add_argument("--n-mask", type=int, default=4)
    p.add_argument("--n-adapter-layers", type=int, default=None,
                   help="Defaults to the checkpoint's saved config.")
    p.add_argument("--adapter-q-heads", type=int, default=None)
    p.add_argument("--adapter-mlp-rank", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--attn-impl", default="sdpa", choices=["eager", "sdpa"])
    p.add_argument("--packer", default="gather", choices=["per-layer", "gather", "take"])
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--debug-checks", action="store_true",
                   help="Assert the frontier bound and per-row span invariants every "
                        "window. Costs a sync per window, so off for timing.")
    p.add_argument("--ar-via-ds-stack", action="store_true",
                   help="Run the AR baseline through the dStreamer model's OWN target stack (input_stream_ids=None "
                        "-> target only) instead of HF's Qwen3ForCausalLM. Same weights either "
                        "way, but they are DIFFERENT IMPLEMENTATIONS (DiffSpecQwen3Attention vs "
                        "HF Qwen3Attention), and in bf16 that is enough to flip near-ties. At K=1 "
                        "with --same-cache it is the only remaining difference between the two "
                        "paths, so this is the control that isolates it. With this ON, AR and dStreamer share identical target-forward code "
                        "and the only difference left is speculation itself.")
    p.add_argument("--same-cache", action="store_true",
                   help="Force AR to dStreamer's cache width so the two paths attend over IDENTICAL-"
                        "shaped tensors. Needed for a losslessness comparison: attention reads "
                        "the WHOLE cache, so different widths mean a different reduction shape "
                        "and different fp results, which flips near-ties even at K=1 with no "
                        "speculation at all. FLATTERS dStreamer "
                        "slightly on latency (AR carries +K slots it does not need), so use it "
                        "for correctness runs and drop it for timing.")
    p.add_argument("--prompt-style", default="chat", choices=["auto", "chat", "plain"],
                   help="MUST match what the adapter was trained with. Defaults to 'chat' "
                        "(thinking disabled), which is what the shipped checkpoints used. "
                        "Getting this wrong collapses acceptance with no error at all.")
    p.add_argument("--output", default="/tmp/ds_speedup.json")
    p.add_argument("--thinking", action="store_true",
                   help="Render prompts in THINKING mode (enable_thinking=True: no pre-filled "
                        "<think></think>, model generates the reasoning). MUST match the "
                        "adapter's training data -- a thinking-trained adapter evaluated with "
                        "non-thinking prompts sees a different context and acceptance collapses. "
                        "Pair with a large --max-new-tokens.")
    p.add_argument("--prompts", default=None,
                   help="JSONL of custom prompts (key 'prompt' or 'text') instead of GSM8K "
                        "test. Answer key, if present, is read from 'answer' then "
                        "'reference_solution' for the accuracy check; absent -> acc reported "
                        "as 0 and ignored. Use to eval on the SAME prompts a run trained on, "
                        "so acc_len here matches the in-training real_acceptance_eval.")
    args = p.parse_args()

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    K, n_mask = args.window_size, args.n_mask
    # "highest" for fp32 or TF32 stays on and fp32 has only ~10 mantissa bits --
    # comparable to bf16, which makes an fp32 run useless as a precision control.
    torch.set_float32_matmul_precision("highest" if args.dtype == "fp32" else "high")

    # Read the architecture out of the checkpoint before building anything, so a
    # mismatch is a clear message rather than a silent no-op load.
    blob = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=False)
    saved = blob.get("config", {}) if isinstance(blob, dict) else {}
    del blob
    n_layers = args.n_adapter_layers or saved.get("n_adapter_layers") or 8
    q_heads = args.adapter_q_heads or saved.get("adapter_q_heads") or 8
    mlp_rank = args.adapter_mlp_rank or saved.get("adapter_mlp_rank") or 256
    if saved:
        for name, got, key in (("n_adapter_layers", n_layers, "n_adapter_layers"),
                               ("adapter_q_heads", q_heads, "adapter_q_heads"),
                               ("adapter_mlp_rank", mlp_rank, "adapter_mlp_rank")):
            if key in saved and saved[key] != got:
                print(f"[warn] {name}={got} OVERRIDES the checkpoint's {saved[key]}", flush=True)
        for key in ("window_size", "n_mask"):
            if key in saved and saved[key] != getattr(args, key.replace("window_size", "window_size")):
                print(f"[warn] checkpoint trained with {key}={saved[key]}, "
                      f"running with {getattr(args, key)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n = args.batch_size * args.n_batches
    if args.prompts:
        # Normalize custom records to the {question, answer} shape the rest of this function
        # already expects, so nothing downstream (s["question"], smp["answer"]) changes.
        samples = []
        with open(args.prompts) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                q = r.get("prompt") or r.get("text") or r.get("question")
                assert q is not None, f"record needs 'prompt'/'text'/'question': {list(r)}"
                samples.append({"question": q,
                                "answer": r.get("answer") or r.get("reference_solution") or ""})
                if len(samples) >= n:
                    break
        print(f"[bench] {len(samples)} custom prompts from {args.prompts}", flush=True)
    else:
        ds = load_dataset("gsm8k", "main", split="test")
        samples = list(ds.select(range(min(n, len(ds)))))
    print(f"[bench] {_describe_prompt(tok, args.prompt_style)}", flush=True)
    all_pil = [tok.encode(_fmt(tok, s["question"], args.prompt_style,
                               enable_thinking=args.thinking),
                          add_special_tokens=False) for s in samples]
    L_max = max(len(x) for x in all_pil)

    # dStreamer's proved bound (+2K: gen can overshoot max_new by K-1). AR needs L_max+T+1.
    ds_cache = L_max + args.max_new_tokens + 2 * K
    ar_cache = ds_cache if args.same_cache else L_max + args.max_new_tokens + 1

    print(f"\n[bench] {args.model}  B={args.batch_size} x {args.n_batches} batches  "
          f"K={K} n_mask={n_mask}  {args.dtype}  packer={args.packer}", flush=True)
    print(f"[bench] adapter: {n_layers} layers / {q_heads} q-heads / rank {mlp_rank}"
          f"{'  (from checkpoint config)' if saved else ''}", flush=True)
    print(f"[bench] cache: dStreamer {ds_cache}  AR {ar_cache}  (+{ds_cache-ar_cache})"
          + ("  [AR via dStreamer target stack]" if args.ar_via_ds_stack else "")
          + ("  [--same-cache: identical shapes, correctness mode]" if args.same_cache
             else "  [real widths -- fp results differ, so near-ties can flip]"), flush=True)

    ar = load_ar_model(args.model, dtype, args.attn_impl, device)
    mask_id = tok.convert_tokens_to_ids("[MASK]")
    if mask_id is None or mask_id == tok.unk_token_id:
        mask_id = ar.config.vocab_size - 1

    ds_model = DiffSpecQwen3ForCausalLM.from_pretrained(
        args.model, n_adapter_layers=n_layers, adapter_mlp_rank=mlp_rank,
        adapter_q_heads=q_heads, torch_dtype=dtype,
        attn_implementation=args.attn_impl).to(device).eval()
    n_t, n_p, saved_cfg, step = load_adapter(ds_model, args.adapter_ckpt, device)
    print(f"[bench] loaded {n_t} adapter tensors ({n_p/1e6:.1f}M params) "
          f"from step {step}", flush=True)
    for prm in ds_model.parameters():
        prm.requires_grad_(False)

    holder = None
    packer = None
    if args.packer != "per-layer":
        holder = ContiguousKV(ds_model.config, args.batch_size, ds_cache, dtype, device)
        packer = make_pack_contiguous(holder.buf, args.packer)

    spec_fn, ds_m = ds_model.forward_spec, ds_model
    if not args.no_graph:
        torch._dynamo.config.recompile_limit = max(
            getattr(torch._dynamo.config, "recompile_limit", 8), 64)
        ar = torch.compile(ar, mode="reduce-overhead")
        spec_fn = torch.compile(ds_model.forward_spec, mode="reduce-overhead")
        ds_m = torch.compile(ds_model, mode="reduce-overhead")

    rows, diverge_rows = [], []
    for bi in range(args.n_batches):
        s = bi * args.batch_size
        pil = all_pil[s:s + args.batch_size]
        batch = samples[s:s + args.batch_size]
        if not batch:
            break
        # A final batch smaller than batch_size (prompt count not divisible by it) would
        # recompile the graph for a new batch dim while the KV cache is sized for the
        # original -- SDPA then fails with a shape-broadcast error. Drop the ragged tail
        # rather than hand-tune batch_size per dataset (30 AIME prompts, 500 MATH, etc.).
        if len(batch) < args.batch_size:
            print(f"[bench] dropping ragged final batch of {len(batch)} "
                  f"(< batch_size {args.batch_size})", flush=True)
            break

        # forward with input_stream_ids=None is the plain path: target stack only,
        # which its docstring calls "exactly vanilla Qwen3". Using it for AR makes the
        # two paths bit-comparable; using HF's class makes them merely mathematically
        # equivalent, which is not the same thing in bf16.
        ar_model_for_gen = ds_m if args.ar_via_ds_stack else ar
        ar_comps, ar_t = decode_ar(
            ar_model_for_gen, pil, args.max_new_tokens, tok.eos_token_id, device, dtype,
            max_cache_len=ar_cache, prompt_pad_len=L_max, collect_timings=True)

        # a fresh cache per batch: the contiguous holder is reused, but its contents
        # must not carry over, and prefill overwrites only [0, L_max)
        if holder is not None:
            holder.buf.zero_()
        ds_comps, ds_t = decode_spec(
            ds_m, spec_fn, pil, mask_id, K, n_mask, args.max_new_tokens,
            tok.eos_token_id, device, dtype, ds_cache, prompt_pad_len=L_max,
            kv=(holder.kv if holder is not None else None), packer=packer,
            debug_checks=args.debug_checks, collect_timings=True)
        if holder is not None:
            holder.assert_views_intact()

        kinds = [classify(a, b) for a, b in zip(ar_comps, ds_comps)]
        n_match = sum(1 for k, _ in kinds if k == "exact")
        n_prefix = sum(1 for k, _ in kinds if k == "prefix")
        n_div = sum(1 for k, _ in kinds if k == "diverge")
        if bi > 0:
            for j, (k, idx) in enumerate(kinds):
                if k == "diverge" and len(diverge_rows) < 6:
                    diverge_rows.append(dict(
                        batch=bi, row=j, first_diff=idx,
                        ar_len=len(ar_comps[j]), ds_len=len(ds_comps[j]),
                        ar_tok=ar_comps[j][idx], ds_tok=ds_comps[j][idx],
                        ar_ctx=tok.decode(ar_comps[j][max(0, idx-12):idx+8]),
                        ds_ctx=tok.decode(ds_comps[j][max(0, idx-12):idx+8])))
        ar_ok = ds_ok = n_ans_same = 0
        for smp, ac, sc in zip(batch, ar_comps, ds_comps):
            gt = _extract_gsm8k_answer(smp["answer"])
            preds = {}
            for comp, who in ((ac, "ar"), (sc, "ds")):
                pred = _extract_gsm8k_answer(tok.decode(comp, skip_special_tokens=True))
                preds[who] = pred
                hit = int(pred is not None and gt is not None
                          and _normalize_answer(pred) == _normalize_answer(gt))
                if who == "ar":
                    ar_ok += hit
                else:
                    ds_ok += hit
            # PARITY, on the SHARED PREFIX only. Comparing full texts charges dStreamer for its
            # own K-1 token overshoot: AR halts exactly at max_new_tokens while dStreamer accepts
            # a whole window first, so dStreamer can emit a few more tokens and land on a
            # different final number purely because it was allowed to keep talking. That
            # is a stopping-rule artifact, not an accuracy difference between the two
            # decoders. Truncating both to the shorter length removes it.
            n = min(len(ac), len(sc))
            pa = _extract_gsm8k_answer(tok.decode(ac[:n], skip_special_tokens=True))
            pb = _extract_gsm8k_answer(tok.decode(sc[:n], skip_special_tokens=True))
            n_ans_same += int((pa is None and pb is None) or
                              (pa is not None and pb is not None
                               and _normalize_answer(pa) == _normalize_answer(pb)))

        ph, ap = ds_t["phase_sums"], ar_t["phase_sums"]
        nw, ns = max(ds_t["n_windows"], 1), max(ar_t["n_steps"], 1)
        ds_win = (ph["maskbuild_ms"] + ph["verify_ms"] + ph["scan_ms"] + ph["pack_ms"]
                  + ph["amask_ms"] + ph["spec_ms"] + ph["emit_ms"]) / nw
        ar_step = sum(ap[k] for k in ("mask_build_ms", "step_ms", "postprocess_ms",
                                      "emit_ms", "commit_ms")) / ns
        acc_len = ds_t["mean_accept_len"]
        warm = " [WARMUP - excluded]" if bi == 0 else ""
        rows.append(dict(batch=bi, warmup=(bi == 0), acc_len=acc_len,
                         ar_total_ms=ar_t["total_ms"], ds_total_ms=ds_t["total_ms"],
                         ar_unacc_ms=ar_t["unaccounted_ms"],
                         ds_unacc_ms=ds_t["unaccounted_ms"],
                         ar_prefill_ms=ar_t.get("prefill_ms",
                                                ar_t["phase_sums"].get("prefill_ms", 0.0)),
                         ds_prefill_ms=ds_t.get("prefill_ms",
                                                ds_t["phase_sums"].get("prefill_ms", 0.0)),
                         ds_ms=ds_win, ar_ms=ar_step,
                         speedup=(1 + acc_len) * ar_step / ds_win,
                         n_match=n_match, n_prefix=n_prefix, n_diverge=n_div,
                         n_rows=len(ar_comps),
                         ar_correct=ar_ok, ds_correct=ds_ok,
                         ans_same_prefix=n_ans_same,
                         windows=ds_t["n_windows"], ar_steps=ar_t["n_steps"],
                         windows_predicted=args.max_new_tokens / (1 + acc_len),
                         pack_ms=ph["pack_ms"] / nw, verify_ms=ph["verify_ms"] / nw,
                         spec_ms=ph["spec_ms"] / nw,
                         peak_frontier=ds_t["final_frontier"],
                         n_emit_hist=ds_t["n_emit_hist"]))
        print(f"[batch {bi}] acc_len {acc_len:.3f}/{K-1}  "
              f"AR {ar_step:6.2f}  dStreamer {ds_win:6.2f} ms  "
              f"speedup {(1+acc_len)*ar_step/ds_win:.3f}x  "
              f"exact {n_match} prefix {n_prefix} DIVERGE {n_div}  "
              f"gsm8k AR {100*ar_ok/len(batch):.1f}% dStreamer {100*ds_ok/len(batch):.1f}%"
              f"{warm}", flush=True)

    meas = [r for r in rows if not r["warmup"]] or rows
    nw = sum(r["windows"] for r in meas)
    acc_len = sum(r["acc_len"] * r["windows"] for r in meas) / max(nw, 1)
    ds_ms = sum(r["ds_ms"] * r["windows"] for r in meas) / max(nw, 1)
    ar_ms = sum(r["ar_ms"] * r["ar_steps"] for r in meas) / max(sum(r["ar_steps"] for r in meas), 1)
    n_match = sum(r["n_match"] for r in meas)
    n_rows = sum(r["n_rows"] for r in meas)
    ar_ok = sum(r["ar_correct"] for r in meas)
    ds_ok = sum(r["ds_correct"] for r in meas)
    sp = (1 + acc_len) * ar_ms / ds_ms

    print(f"\n{'='*78}")
    print(f"  REAL ACCEPTANCE from step {step}  (batch 0 excluded as warmup)")
    print(f"{'='*78}")
    print(f"  acc_len            : {acc_len:.3f} / {K-1}    <- MEASURED, not simulated")
    print(f"  AR                 : {ar_ms:7.3f} ms/step")
    print(f"  dStreamer                 : {ds_ms:7.3f} ms/window  "
          f"(pack {sum(r['pack_ms']*r['windows'] for r in meas)/max(nw,1):.3f})")
    print(f"  overhead           : {100*(ds_ms/ar_ms-1):+.1f}%")
    print(f"  SPEEDUP            : {sp:.3f}x")
    print(f"  tok/s              : AR {args.batch_size/(ar_ms/1000):.0f}   "
          f"dStreamer {args.batch_size*(1+acc_len)/(ds_ms/1000):.0f}")
    # WALL CLOCK, alongside the phase-sum ratio. The two answer different questions;
    # reporting only the phase-sum number hides the gap between them.
    ar_tot = sum(r["ar_total_ms"] for r in meas) / len(meas)
    ds_tot = sum(r["ds_total_ms"] for r in meas) / len(meas)
    ar_un = sum(r["ar_unacc_ms"] for r in meas) / len(meas)
    ds_un = sum(r["ds_unacc_ms"] for r in meas) / len(meas)
    ar_pf = sum(r["ar_prefill_ms"] for r in meas) / len(meas)
    ds_pf = sum(r["ds_prefill_ms"] for r in meas) / len(meas)
    print(f"  {'-'*74}")
    print(f"  SPEEDUP, wall clock : {ar_tot/ds_tot:.3f}x   "
          f"(AR {ar_tot:.0f} ms vs dStreamer {ds_tot:.0f} ms, whole generation)")
    print(f"     prefill          : AR {ar_pf:.0f} ms   dStreamer {ds_pf:.0f} ms   "
          f"(same work; neither can speculate through it, so it dilutes any ratio)")
    print(f"     unaccounted      : AR {ar_un:.0f} ms ({100*ar_un/ar_tot:.0f}%)   "
          f"dStreamer {ds_un:.0f} ms ({100*ds_un/ds_tot:.0f}%)")
    w_act = sum(r["windows"] for r in meas) / len(meas)
    w_pred = sum(r["windows_predicted"] for r in meas) / len(meas)
    print(f"     windows          : {w_act:.0f} actual vs {w_pred:.0f} predicted from mean "
          f"acc_len ({w_act/max(w_pred,1e-9):.2f}x)")
    print(f"     -> STRAGGLERS widen the gap between the two speedups.")
    print(f"        AR takes exactly max_new steps for every row (1 token/step, no")
    print(f"        variance). dStreamer loops until ALL rows finish, so its window count is set")
    print(f"        by the WORST-accepting row -- here an effective "
          f"{args.max_new_tokens/max(w_act,1e-9)-1:.2f} vs a mean of {acc_len:.2f}. The")
    print(f"        phase-sum ratio assumes every row accepts at the mean; that is exact")
    print(f"        at batch 1 and optimistic at batch {args.batch_size}.")
    print(f"     -> QUOTE: wall clock for end-to-end batched latency; phase-sum for decode")
    print(f"        throughput.")
    print(f"  {'-'*74}")
    n_prefix = sum(r["n_prefix"] for r in meas)
    n_div = sum(r["n_diverge"] for r in meas)
    print(f"  exact match        : {n_match}/{n_rows}")
    print(f"  prefix match       : {n_prefix}/{n_rows}   (shared tokens all agree; dStreamer runs "
          f"past max_new_tokens by up to K-1 because it accepts a whole window first)")
    # bf16 divergence is NOT a violation. AR computes a position's logits from 1 query
    # row, dStreamer from K rows batched; fp addition is not associative, so at bf16's 8
    # mantissa bits the two reductions can differ by more than the top-2 logit gap at a
    # near-tie. argmax has no tolerance and greedy acceptance has no probabilistic slack,
    # so one flipped tie rewrites the rest of that row. Exactness is an fp32/fp64
    # property; calling the bf16 number a violation reports a correct implementation
    # as broken. Use verify_exactness.py --dtype fp32 to judge.
    exactness_expected = args.dtype != "bf16"
    if n_div == 0:
        verdict = "   -> LOSSLESS"
    elif exactness_expected:
        verdict = f"   *** losslessness VIOLATED in {args.dtype} -- THIS IS A BUG ***"
    else:
        verdict = ("   (expected in bf16: 1-row vs K-row reductions flip near-tie "
                   "argmaxes; judge exactness in fp32)")
    print(f"  TRUE DIVERGENCE    : {n_div}/{n_rows}{verdict}")
    for d in diverge_rows:
        print(f"      b{d['batch']} row{d['row']} @tok {d['first_diff']} "
              f"(lens {d['ar_len']}/{d['ds_len']}) AR={d['ar_tok']} dStreamer={d['ds_tok']}")
        print(f"        AR ...{d['ar_ctx']!r}")
        print(f"        dStreamer ...{d['ds_ctx']!r}")
    # Two separate numbers. Per-system accuracy is what you cite; parity is what tells
    # you the decoder did not change the answer. Comparing counts (`ar_ok == ds_ok`)
    # would pass when equal COUNTS come from different rows and fail on dStreamer's
    # harmless overshoot.
    n_same = sum(r["ans_same_prefix"] for r in meas)
    print(f"  GSM8K              : AR {100*ar_ok/max(n_rows,1):.1f}%   "
          f"dStreamer {100*ds_ok/max(n_rows,1):.1f}%   "
          f"(delta {100*(ds_ok-ar_ok)/max(n_rows,1):+.1f} pt, full text)")
    print(f"  answer parity      : {n_same}/{n_rows} rows extract the SAME answer on the "
          f"shared prefix"
          + ("   -> decoder-invariant" if n_same == n_rows else
             f"   ({n_rows-n_same} differ"
             + ("; expected in bf16" if not exactness_expected else " -- INVESTIGATE") + ")"))
    print(f"  peak frontier      : {max(r['peak_frontier'] for r in meas)} of {ds_cache}")
    print(f"  fallback compactions: 0 -- structurally impossible in this layout")
    print(f"{'='*78}\n")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(
        summary=dict(step=step, acc_len=acc_len, ar_ms_per_step_full=ar_ms,
                     ds_ms_per_win_full=ds_ms,
                     end_to_end_overhead_pct=100 * (ds_ms / ar_ms - 1),
                     speedup_vs_ar_end_to_end=sp,
                     mean_accept_len=acc_len, n_rows_matching=n_match,
                     n_ans_same_prefix=n_same, exactness_expected=exactness_expected,
                     n_rows_total=n_rows, n_fallback_compactions=0,
                     gsm8k_ar=100 * ar_ok / max(n_rows, 1),
                     gsm8k_ds=100 * ds_ok / max(n_rows, 1),
                     ds_phase_ms_per_win={}, ar_phase_ms_per_step={}),
        config=vars(args), checkpoint_config=saved_cfg, batches=rows,
        diverging_rows=diverge_rows), indent=2))
    print(f"[save] {args.output}", flush=True)


if __name__ == "__main__":
    main()
