#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Where a batched window's time goes, next to a batched AR step, per batch size B.

  AR step   model([B, 1])
  verify    model([B, K]) including mask construction
  adapter   the mask-token pass over the live columns
  lm_head   the vocabulary projection alone at B*K rows

Measured on a prefilled batch with a few holes; nothing is committed, so every sample sees the same
state. The last column estimates the speedup for an ASSUMED tokens-per-window (--tokens-per-window),
against the fastest AR step among the kernel backends and MLX's own matmul.

    PYTHONPATH=. python mlx_port/inference/tools/profile_batch.py --model ~/models/Qwen3-4B \
        --adapter-dir adapters/openmath --prompts prompts.jsonl --small-m-gemv
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from mlx_port.inference import decode as D
from mlx_port.inference import decode_batch as DB
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.adapter import AdapterConfig, load_adapter
from mlx_port.inference.batch_cache import make_batch_cache, prefill_batch
from mlx_port.inference.benchmark import load_questions, render_prompts


def timed_ms(fn, n=15, warm=4):
    for _ in range(warm):
        mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(n):
        mx.eval(fn())
    return (time.perf_counter() - t0) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--batch-sizes", default="1,2,4,8,16")
    ap.add_argument("--small-m-gemv", action="store_true")
    ap.add_argument("--max-m", type=int, default=64)
    ap.add_argument("--live", type=int, default=200, help="approximate live tokens per row")
    ap.add_argument("--tokens-per-window", type=float, default=2.9,
                    help="assumed accepted tokens per window per row, for the speedup estimate")
    args = ap.parse_args()

    model, tok = load(args.model)
    acfg = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text())
    K = acfg.get("window_size") or 4
    dtype = model.model.embed_tokens.weight.dtype
    adapter = load_adapter(str(Path(args.adapter_dir) / "adapter.safetensors"),
                           AdapterConfig.from_target(model.args, acfg["n_layers"], acfg["q_heads"],
                                                     acfg["mlp_rank"], acfg.get("depth_map")), dtype=dtype)
    if args.small_m_gemv:
        G.patch_small_m(model, max_m=args.max_m)
        G.patch_small_m(adapter, max_m=args.max_m)
    spec_fn = DB.make_spec_fn_batch(model, adapter)
    base = render_prompts(tok, load_questions(args.prompts, 1), False)[0]
    base = (base * 10)[:args.live]

    kernel = f"on (rows<={args.max_m})" if args.small_m_gemv else "off"
    print(f"[profile] K={K} live~{args.live}  kernel={kernel}  assumed tokens/window={args.tokens_per_window}\n")
    print(f"{'B':>3} {'rows':>5} | {'AR step':>8} {'verify':>8} {'adapter':>8} {'window':>8} | "
          f"{'lm_head(B*K)':>13} | {'dStreamer/AR est':>9}")
    for B in [int(b) for b in args.batch_sizes.split(",")]:
        prompts = [base[: args.live - 3 * b] for b in range(B)]          # mixed lengths -> padding
        state, caches = make_batch_cache(model.args, B, ((args.live + K + 255) // 256 + 1) * 256, dtype)
        prefill_batch(model, state, caches, prompts)
        n_live = mx.array([1 + (b % 3) for b in range(B)], dtype=mx.int32)      # leave some holes
        for _ in range(2):
            state.ensure_capacity(K)
            state.new_live = None
            model(mx.zeros((B, K), dtype=mx.int32) + 1000, cache=caches)
            state.commit(mx.arange(K)[None, :] < n_live[:, None])
            state.offset = state.offset + n_live
        mx.eval(state.live, state.offset)
        wp0 = state.wp
        y1, yk = mx.full((B, 1), 1000, dtype=mx.int32), mx.full((B, K), 1000, dtype=mx.int32)
        mask_ids = mx.full((B, acfg.get("n_mask") or K), D.mask_token_id_for(tok, model), dtype=mx.int32)

        def ar():
            state.wp = wp0
            state.ensure_capacity(1)
            state.new_live = None
            return mx.argmax(model(y1, cache=caches)[:, -1], axis=-1)

        def verify():
            state.wp = wp0
            state.ensure_capacity(K)
            state.new_live = None
            return mx.argmax(model(yk, cache=caches), axis=-1)

        def draft():
            state.wp = wp0 + K
            return mx.argmax(spec_fn(mask_ids, state, caches)[:, 1:], axis=-1)

        hk = mx.random.normal((1, B * K, model.args.hidden_size)).astype(dtype)
        a, v, d = timed_ms(ar), timed_ms(verify), timed_ms(draft)
        G.set_backend("scalar")
        a_scalar = timed_ms(ar)
        G.set_backend("mma")
        G.set_enabled(False)
        a_stock = timed_ms(ar)
        G.set_enabled(True)
        head_ms = timed_ms(lambda: D.head(model, hk))
        state.wp = wp0
        window = v + d
        best_ar = min(a, a_scalar, a_stock)
        est = (args.tokens_per_window * B / window) / (B / best_ar)
        print(f"{B:>3} {B * K:>5} | {a:8.1f} {v:8.1f} {d:8.1f} {window:8.1f} | {head_ms:13.2f} | "
              f"{est:8.2f}x   AR: mma {a:.1f} scalar {a_scalar:.1f} stock {a_stock:.1f}")


if __name__ == "__main__":
    main()
