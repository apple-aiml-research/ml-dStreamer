#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Batched speedup, acceptance and losslessness on Apple silicon: AR vs speculative at batch B.

Prompts are chunked into batches of B. Each batch runs batched AR and batched speculative decode on
the same cache and mask code, so the ratio isolates speculation, and every stream is checked against
AR. Throughput is generated tokens over wall time across all batches.

    PYTHONPATH=. python mlx_port/inference/benchmark_batch.py \
        --model ~/models/Qwen3-4B --adapter-dir adapters/openmath \
        --prompts prompts.jsonl --n 16 --batch-sizes 1,2,4,8 --small-m-gemv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_port.inference import decode as D
from mlx_port.inference import decode_batch as DB
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.adapter import AdapterConfig, load_adapter
from mlx_port.inference.benchmark import load_questions, render_prompts, top2_gap_ulps


def _tie_report(model, prompts, ds, ar):
    """For each row where dStreamer differs from AR: AR's top-2 logit gap at the first divergence, in bf16 ulps."""
    out = []
    for b, p in enumerate(prompts):
        verdict, at = D.compare_streams(ds[b], ar[b])
        if verdict == "diverge":
            gap, ds_gap = top2_gap_ulps(model, p, ar[b], at, other_tok=ds[b][at])
            out.append({"at": at, "gap_ulps": gap, "ds_tok_gap_ulps": ds_gap})
    return out


def _timed_ar(model, bt, max_new_tokens, eos_ids, backend):
    """Batched AR under one matmul backend: 'mma', 'scalar', 'auto' or 'stock' (MLX's own matmul)."""
    prev = G._STATE["backend"]
    if backend == "stock":
        G.set_enabled(False)
    else:
        G.set_backend(backend)
    try:
        return DB.decode_ar_batch(model, bt, max_new_tokens, eos_ids, collect=True)
    finally:
        G.set_enabled(True)
        G.set_backend(prev)


def bench_batches(model, spec_fn, prompts, B, mask_token_id, K, n_mask, max_new_tokens,
                  eos_ids=None, warmup=True, ar_backends=("mma",), ds_backend="mma"):
    """Summary dict for batch size B over `prompts` (token-id lists).

    Speculative decode runs under `ds_backend`, and stream exactness is checked against AR under the
    same backend. The speedup baseline is the fastest AR among `ar_backends`: the scalar kernel and
    MLX's own matmul beat the MMA kernel at small row counts, and a slow baseline would flatter dStreamer.
    """
    batches = [prompts[i:i + B] for i in range(0, len(prompts), B)]
    if warmup:
        DB.decode_ar_batch(model, batches[0], 8, eos_ids)
        DB.decode_spec_batch(model, spec_fn, batches[0], mask_token_id, K, n_mask, 8, eos_ids)
    G.set_backend(ds_backend)
    ar_backends = tuple(dict.fromkeys((ds_backend,) + tuple(ar_backends)))
    ar_t = ds_t = 0.0
    ar_n = ds_n = windows = 0
    ties = []
    alt_t = {b: 0.0 for b in ar_backends}
    hist = [0] * K
    verdicts = {"exact": 0, "diverge": 0, "prefix": 0}
    for bt in batches:
        ar, ar_st = _timed_ar(model, bt, max_new_tokens, eos_ids, ds_backend)
        for be in ar_backends:
            st = ar_st if be == ds_backend else _timed_ar(model, bt, max_new_tokens, eos_ids, be)[1]
            alt_t[be] += st["decode_s"]
        ds, ds_st = DB.decode_spec_batch(model, spec_fn, bt, mask_token_id, K, n_mask,
                                       max_new_tokens, eos_ids, collect=True)
        ar_t += ar_st["decode_s"]
        ds_t += ds_st["decode_s"]
        ar_n += ar_st["tokens"]
        ds_n += ds_st["tokens"]
        windows += ds_st["n_windows"]
        hist = [a + b for a, b in zip(hist, ds_st["n_emit_hist"])]
        ties += _tie_report(model, bt, ds, ar)
        for a, b in zip(ds, ar):
            verdicts[D.compare_streams(a, b)[0]] += 1

    best_be = min(alt_t, key=alt_t.get)
    best_ar_tok_s = ar_n / max(alt_t[best_be], 1e-9)
    ds_tok_s = ds_n / max(ds_t, 1e-9)
    return {
        "B": B, "n_prompts": len(prompts),
        "ar_best_backend": best_be, "ar_best_tok_s": best_ar_tok_s,
        "ar_backend_tok_s": {b: ar_n / max(t, 1e-9) for b, t in alt_t.items()},
        "ar_tok_s": ar_n / max(ar_t, 1e-9), "ds_tok_s": ds_tok_s,
        "speedup": ds_tok_s / max(ar_n / max(ar_t, 1e-9), 1e-9),
        "speedup_vs_best_ar": ds_tok_s / max(best_ar_tok_s, 1e-9),
        "mean_accept_len": sum((i + 1) * c for i, c in enumerate(hist)) / max(sum(hist), 1) - 1,
        "tokens_per_window": ds_n / max(windows, 1), "windows": windows, "n_emit_hist": hist,
        "ties": ties, "max_tie_gap_ulps": max((t["gap_ulps"] for t in ties), default=0.0),
        **verdicts,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local Qwen3 directory (mlx_lm.load)")
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--batch-sizes", default="1,2,4,8")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--window-size", type=int, default=None)
    ap.add_argument("--n-mask", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--quantize", type=int, default=0, choices=[0, 4, 8])
    ap.add_argument("--small-m-gemv", action="store_true",
                    help="bf16 only: route few-row matmuls through the custom Metal kernels")
    ap.add_argument("--max-m", type=int, default=64,
                    help="largest row count sent to the kernels (the LM head: min(this, 32))")
    ap.add_argument("--ds-backend", default="auto", choices=["mma", "auto"],
                    help="kernel policy for speculative decode: mma = one kernel for every row count, "
                         "auto = scalar kernel up to 8 rows, MMA above (fastest at small B)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    model, tok = load(args.model)
    acfg = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text())
    K = args.window_size or acfg.get("window_size") or 4
    n_mask = args.n_mask or acfg.get("n_mask") or K
    dtype = model.model.embed_tokens.weight.dtype
    if args.quantize:
        D.quantize_target(model, args.quantize)
    adapter = load_adapter(str(Path(args.adapter_dir) / "adapter.safetensors"),
                           AdapterConfig.from_target(model.args, acfg["n_layers"], acfg["q_heads"],
                                                     acfg["mlp_rank"], acfg.get("depth_map")),
                           dtype=dtype)
    if args.small_m_gemv:
        n = G.patch_small_m(model, max_m=args.max_m) + G.patch_small_m(adapter, max_m=args.max_m)
        print(f"[bench] small_m_gemv patched {n} modules (rows 1..{args.max_m})", flush=True)
    spec_fn = DB.make_spec_fn_batch(model, adapter)
    mask_id = D.mask_token_id_for(tok, model)
    eos = getattr(tok, "eos_token_ids", None) or [tok.eos_token_id]
    prompts = render_prompts(tok, load_questions(args.prompts, args.n), args.thinking)
    target = f"int{args.quantize}" if args.quantize else "bf16"
    print(f"[bench] {len(prompts)} prompts K={K}  target={target}  max_new={args.max_new_tokens}\n",
          flush=True)

    backends = ("mma", "scalar", "auto", "stock") if args.small_m_gemv else ("mma",)
    rows = []
    print(f"{'B':>3} {'bestAR':>8} {'(which)':>8} {'dStreamer tok/s':>9} {'SPEEDUP':>8} {'acc_len':>8} "
          f"{'tok/win':>8} {'exact':>6} {'diverge':>8} {'maxgap(ulp)':>12}   AR by backend")
    for B in [int(b) for b in args.batch_sizes.split(",")]:
        s = bench_batches(model, spec_fn, prompts, B, mask_id, K, n_mask, args.max_new_tokens, eos,
                          ar_backends=backends, ds_backend=args.ds_backend)
        rows.append(s)
        by = "  ".join(f"{k} {v:.0f}" for k, v in s["ar_backend_tok_s"].items())
        print(f"{B:>3} {s['ar_best_tok_s']:8.1f} {s['ar_best_backend']:>8} {s['ds_tok_s']:9.1f} "
              f"{s['speedup_vs_best_ar']:7.2f}x {s['mean_accept_len']:8.2f} {s['tokens_per_window']:8.2f} "
              f"{s['exact']:>6} {s['diverge']:>8} {s['max_tie_gap_ulps']:12.2f}   {by}", flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
