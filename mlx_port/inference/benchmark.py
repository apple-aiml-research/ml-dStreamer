#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Batch-1 speedup, acceptance and losslessness of the parallel-head adapter on Apple silicon.

Per prompt: plain greedy decode, then speculative decode, then compare the two token streams.

    PYTHONPATH=. python mlx_port/inference/benchmark.py \
        --model ~/models/Qwen3-4B --adapter-dir adapters/openmath \
        --prompts prompts.jsonl --n 8 --max-new-tokens 256 --small-m-gemv

--model is a local Qwen3 directory loadable by mlx_lm. In bf16 a stream can differ from AR at a
near-tie logit; the report gives the index of the first divergence, and the unit tests are exact in
fp32. acc_len is accepted drafts per window (not divided by the window size).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx

from mlx_port.inference import decode as D
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.adapter import AdapterConfig, load_adapter


def bench_prompts(model, spec_fn, prompts: list[list[int]], mask_token_id: int, K: int,
                  n_mask: int, max_new_tokens: int, eos_ids=None, warmup: bool = True,
                  stock_ar_baseline: bool = False):
    """AR then speculative decode on each tokenized prompt. Returns (per-prompt rows, summary).

    stock_ar_baseline also times AR with the custom kernels off (MLX's own matmul), reported as
    `vs_stock_ar`.
    """
    if warmup and prompts:
        D.decode_ar(model, prompts[0], 8, eos_ids)
        D.decode_spec(model, spec_fn, prompts[0], mask_token_id, K, n_mask, 8, eos_ids)

    rows = []
    for i, p in enumerate(prompts):
        ar, ar_st = D.decode_ar(model, p, max_new_tokens, eos_ids, collect=True)
        ds, ds_st = D.decode_spec(model, spec_fn, p, mask_token_id, K, n_mask, max_new_tokens,
                                eos_ids, collect=True)
        verdict, at = D.compare_streams(ds, ar)
        stock_tok_s = None
        if stock_ar_baseline:
            G.set_enabled(False)
            _, st0 = D.decode_ar(model, p, max_new_tokens, eos_ids, collect=True)
            G.set_enabled(True)
            stock_tok_s = st0["tok_per_s"]
        rows.append({"i": i, "prompt_tokens": len(p), "ar_tokens": len(ar), "ds_tokens": len(ds),
                     "ar_tok_s": ar_st["tok_per_s"], "ds_tok_s": ds_st["tok_per_s"],
                     "stock_ar_tok_s": stock_tok_s,
                     "ar_s": ar_st["decode_s"], "ds_s": ds_st["decode_s"],
                     "accept_len": ds_st["mean_accept_len"], "n_windows": ds_st["n_windows"],
                     "n_emit_hist": ds_st["n_emit_hist"], "verdict": verdict, "diverge_at": at})

    ar_t = sum(r["ar_s"] for r in rows)
    ds_t = sum(r["ds_s"] for r in rows)
    ar_n = sum(r["ar_tokens"] for r in rows)
    ds_n = sum(r["ds_tokens"] for r in rows)
    wins = sum(r["n_windows"] for r in rows)
    hist = [sum(r["n_emit_hist"][k] for r in rows) for k in range(K)]
    summary = {
        "n_prompts": len(rows),
        "ar_tok_s": ar_n / max(ar_t, 1e-9), "ds_tok_s": ds_n / max(ds_t, 1e-9),
        "speedup": (ds_n / max(ds_t, 1e-9)) / max(ar_n / max(ar_t, 1e-9), 1e-9),
        "mean_accept_len": sum((k + 1) * c for k, c in enumerate(hist)) / max(sum(hist), 1) - 1,
        "tokens_per_window": ds_n / max(wins, 1),
        "n_emit_hist": hist,
        "vs_stock_ar": None,
        "exact": sum(r["verdict"] == "exact" for r in rows),
        "diverge": sum(r["verdict"] == "diverge" for r in rows),
        "prefix": sum(r["verdict"] == "prefix" for r in rows),
    }
    if stock_ar_baseline:
        stock_t = sum(r["ar_tokens"] / r["stock_ar_tok_s"] for r in rows)
        summary["stock_ar_tok_s"] = ar_n / max(stock_t, 1e-9)
        summary["vs_stock_ar"] = summary["ds_tok_s"] / summary["stock_ar_tok_s"]
    return rows, summary


def top2_gap_ulps(model, prompt: list[int], ar: list[int], at: int, other_tok: int | None = None):
    """The AR stream's top-2 logit gap at index `at`, in bf16 ulps of the top logit, from a cache-free
    forward with MLX's own matmul. Returns (gap, other) where `other` is how far `other_tok` sits below
    the top (None if not given). A gap of <= 2 ulp means a divergence there is a rounding tie."""
    was = G._STATE["enabled"]
    G.set_enabled(False)
    try:
        lg = model(mx.array([prompt + ar[:at]]))[0, -1].astype(mx.float32)
    finally:
        G.set_enabled(was)
    top2 = mx.sort(lg)[-2:]
    top = float(top2[1])
    ulp = 2.0 ** (math.floor(math.log2(max(abs(top), 1e-6))) - 7)
    other = None if other_tok is None else (top - float(lg[other_tok])) / ulp
    return float(top2[1] - top2[0]) / ulp, other


def render_prompts(tokenizer, questions: list[str], thinking: bool) -> list[list[int]]:
    """Qwen chat template: thinking leaves <think> open, non-thinking injects the empty think block."""
    out = []
    for q in questions:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking)
        out.append(tokenizer.encode(text, add_special_tokens=False))
    return out


def load_questions(path: str, n: int) -> list[str]:
    qs = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                q = r.get("prompt") or r.get("text") or r.get("question")
                assert q is not None, f"record needs prompt/text/question: {list(r)}"
                qs.append(q)
            if len(qs) >= n:
                break
    return qs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local Qwen3 directory (mlx_lm.load)")
    ap.add_argument("--adapter-dir", required=True,
                    help="output of convert_adapter.py (adapter.safetensors + adapter_config.json)")
    ap.add_argument("--prompts", required=True, help="jsonl with prompt/text/question")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--window-size", type=int, default=None, help="K (default: the adapter's)")
    ap.add_argument("--n-mask", type=int, default=None, help="default: the adapter's")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--quantize", type=int, default=0, choices=[0, 4, 8],
                    help="quantize the target in memory; AR and dStreamer both use it, so the ratio is like-for-like")
    ap.add_argument("--small-m-gemv", action="store_true",
                    help="bf16 only: route few-row matmuls through the custom Metal kernels")
    ap.add_argument("--output", default=None, help="write rows and summary json here")
    args = ap.parse_args()

    from mlx_lm import load
    model, tokenizer = load(args.model)
    acfg = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text())
    K = args.window_size or acfg.get("window_size") or 4
    n_mask = args.n_mask or acfg.get("n_mask") or K
    if acfg.get("window_size") and acfg["window_size"] != K:
        print(f"[warn] adapter trained at window_size={acfg['window_size']}, running K={K}")

    dtype = model.model.embed_tokens.weight.dtype
    if args.quantize:
        D.quantize_target(model, args.quantize)
    adapter = load_adapter(
        str(Path(args.adapter_dir) / "adapter.safetensors"),
        AdapterConfig.from_target(model.args, acfg["n_layers"], acfg["q_heads"],
                                  acfg["mlp_rank"], acfg.get("depth_map")),
        dtype=dtype)
    if args.small_m_gemv:
        n = G.patch_small_m(model) + G.patch_small_m(adapter)
        G.set_backend("auto")          # scalar kernel up to 8 rows, MMA above
        print(f"[bench] small_m_gemv: patched {n} modules", flush=True)
    spec_fn = D.make_spec_fn(model, adapter)
    mask_id = D.mask_token_id_for(tokenizer, model)
    eos = getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id]

    prompts = render_prompts(tokenizer, load_questions(args.prompts, args.n), args.thinking)
    target = f"int{args.quantize}" if args.quantize else "bf16"
    print(f"[bench] {len(prompts)} prompts  K={K} n_mask={n_mask}  dtype={dtype}  target={target}  "
          f"thinking={args.thinking}  max_new={args.max_new_tokens}  mask_id={mask_id}", flush=True)

    rows, s = bench_prompts(model, spec_fn, prompts, mask_id, K, n_mask, args.max_new_tokens, eos,
                            stock_ar_baseline=args.small_m_gemv)
    for r in rows:
        print(f"  [{r['i']:>3}] prompt={r['prompt_tokens']:>4} gen={r['ds_tokens']:>5}  "
              f"AR {r['ar_tok_s']:6.1f} tok/s  dStreamer {r['ds_tok_s']:6.1f} tok/s  "
              f"acc_len {r['accept_len']:.2f}  {r['verdict']}"
              + (f"@{r['diverge_at']}" if r['diverge_at'] is not None else ""))
    print(f"\n[summary] AR {s['ar_tok_s']:.1f} tok/s | dStreamer {s['ds_tok_s']:.1f} tok/s | "
          f"speedup {s['speedup']:.2f}x | acc_len {s['mean_accept_len']:.2f}/{K - 1} | "
          f"{s['tokens_per_window']:.2f} tok/window")
    if s.get("vs_stock_ar"):
        print(f"[summary] vs stock MLX AR ({s['stock_ar_tok_s']:.1f} tok/s): {s['vs_stock_ar']:.2f}x")
    print(f"[summary] n_emit hist {s['n_emit_hist']} | stream vs AR: exact {s['exact']}  "
          f"diverge {s['diverge']}  prefix {s['prefix']}  of {s['n_prompts']}")
    if args.output:
        Path(args.output).write_text(json.dumps({"rows": rows, "summary": s}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
