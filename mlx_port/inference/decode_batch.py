#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Batched speculative-streaming decode in MLX (B rows), plus the batched greedy baseline.

Mirrors inference/dstreamer/decode_spec.py window for window, on the cache layout of batch_cache.py:
  VERIFY  all rows run the target on their K draft tokens, written at the shared column
  ACCEPT  per row, n_emit_b in [1, K]
  COMMIT  the first n_emit_b of the K columns are live for row b, the rest are holes; the row's
          RoPE position advances by n_emit_b only
  DRAFT   mask tokens at positions offset_b + m cross-attend the row's live columns

A finished row keeps riding along on dummy tokens with a frozen frontier and n_emit reported as 1.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

import mlx.core as mx

from mlx_port.inference.batch_cache import (STEP, SpecBatchState, make_batch_cache,
                                            prefill_batch)
from mlx_port.inference.decode import _eos_set, draft_tokens, head


def adapter_features_batch(model, adapter, mask_ids, state: SpecBatchState, caches,
                           attn_window: int = 0) -> mx.array:
    """The adapter's per-slot features [B, S, H]: what a parallel head feeds the LM head and an
    autoregressive head threads its recurrence through."""
    B, S = mask_ids.shape
    wp = state.wp
    h = model.model.embed_tokens(mask_ids)
    live = state.live[:, :wp]
    if attn_window and attn_window > 0:
        # keep each row's last `attn_window` LIVE tokens. With holes a column is not a position:
        # the position of a live column is its rank among live columns, and the anchor is at offset_b.
        pos = mx.cumsum(live.astype(mx.int32), axis=1) - 1
        live = live & (pos >= (state.offset[:, None] - attn_window))
    past = mx.broadcast_to(live[:, None, None, :], (B, 1, S, wp))
    mask = mx.concatenate([past, mx.ones((B, 1, S, S), dtype=mx.bool_)], axis=-1)
    views = [(c.keys[:, :, :wp, :], c.values[:, :, :wp, :]) for c in caches]
    return adapter(h, views, state.offset, mask)


def make_spec_fn_batch(model, adapter, attn_window: int = 0) -> Callable:
    """Parallel-head draft function: (mask_ids [B,S], state, caches) -> logits [B,S,V]."""
    def spec_fn(mask_ids, state: SpecBatchState, caches):
        return head(model, adapter_features_batch(model, adapter, mask_ids, state, caches, attn_window))
    return spec_fn


def _new_cache(model, B, L0, K, dtype):
    cap = ((L0 + K + STEP - 1) // STEP) * STEP
    return make_batch_cache(model.args, B, cap, dtype)


def decode_ar_batch(model, prompts: list[list[int]], max_new_tokens: int, eos_ids=None,
                    prefill_chunk: int = 2048, collect: bool = False):
    """Batched greedy decode on the same cache and mask code as the speculative path, so a
    speedup against it isolates speculation."""
    B = len(prompts)
    eos = _eos_set(eos_ids)
    dtype = model.model.embed_tokens.weight.dtype
    state, caches = _new_cache(model, B, max(map(len, prompts)), 1, dtype)
    t0 = time.perf_counter()
    y = mx.argmax(prefill_batch(model, state, caches, prompts, prefill_chunk), axis=-1)
    mx.eval(y)
    prefill_s = time.perf_counter() - t0

    outs = [[] for _ in range(B)]
    done = [False] * B
    t1 = time.perf_counter()
    while True:
        state.ensure_capacity(1)
        state.new_live = None
        nxt = mx.argmax(model(y[:, None].astype(mx.int32), cache=caches)[:, -1], axis=-1)
        alive = mx.array([not d for d in done])
        state.commit(alive[:, None])
        state.offset = state.offset + alive.astype(mx.int32)
        mx.async_eval(nxt, state.offset)
        ys = y.tolist()
        for b in range(B):
            if done[b]:
                continue
            outs[b].append(ys[b])
            if ys[b] in eos or len(outs[b]) >= max_new_tokens:
                done[b] = True
        if all(done):
            break
        y = nxt
    decode_s = time.perf_counter() - t1
    if collect:
        n = sum(map(len, outs))
        return outs, {"prefill_s": prefill_s, "decode_s": decode_s, "tokens": n,
                      "tok_per_s": n / max(decode_s, 1e-9), "batch_size": B}
    return outs


def decode_spec_batch(model, spec_fn: Callable, prompts: list[list[int]], mask_token_id: int,
                    K: int, n_mask: int, max_new_tokens: int, eos_ids=None,
                    prefill_chunk: int = 2048, collect: bool = False,
                    emit_log: Optional[list] = None, compact_dead_frac: Optional[float] = 0.5,
                    compact_min_wp: int = 512):
    """Greedy speculative-streaming decode for B rows. Returns per-row completions cut to
    max_new_tokens, or (completions, stats) with collect=True.

    emit_log, if a list, gets the per-row n_emit appended each window (finished rows report 1).
    compact_dead_frac: gather live columns left once this share of the cache is holes (None = never).
    """
    assert K >= 2 and n_mask >= K, (K, n_mask)
    B = len(prompts)
    eos = _eos_set(eos_ids)
    dtype = model.model.embed_tokens.weight.dtype
    state, caches = _new_cache(model, B, max(map(len, prompts)), K, dtype)

    t0 = time.perf_counter()
    pending = mx.argmax(prefill_batch(model, state, caches, prompts, prefill_chunk), axis=-1)
    mx.eval(pending)
    prefill_s = time.perf_counter() - t0

    draft = mx.broadcast_to(pending[:, None].astype(mx.int32), (B, K))
    mask_tail = mx.full((B, n_mask - 1), mask_token_id, dtype=mx.int32)
    cols = mx.arange(K)[None, :]

    outs = [[] for _ in range(B)]
    done = [False] * B
    hist = [0] * K
    n_windows = n_compactions = 0
    t1 = time.perf_counter()

    while True:
        state.ensure_capacity(K)
        state.new_live = None
        logits = model(draft, cache=caches)                           # [B, K, V]
        am = mx.argmax(logits, axis=-1)
        match = (am[:, :K - 1] == draft[:, 1:]).astype(mx.int32)
        n_emit = mx.cumprod(match, axis=1).sum(axis=1) + 1            # [B] in [1, K]
        pending = mx.take_along_axis(am, (n_emit - 1)[:, None], axis=1)[:, 0]
        done_before = list(done)
        n_live = mx.where(mx.array(done_before), 0, n_emit)           # finished rows claim nothing
        state.commit(cols < n_live[:, None])
        state.offset = state.offset + n_live
        check = [state.dead_fraction()] if compact_dead_frac is not None else []
        mx.eval(draft, n_emit, pending, state.offset, state.live, *check)   # the one sync per window

        n_list, d_list = n_emit.tolist(), draft.tolist()
        if emit_log is not None:
            emit_log.append([1 if done_before[b] else n_list[b] for b in range(B)])
        n_windows += 1
        for b in range(B):
            if done[b]:
                continue
            n = n_list[b]
            hist[n - 1] += 1
            newly = d_list[b][:n]
            for i, t in enumerate(newly):
                if t in eos:
                    newly = newly[:i + 1]
                    done[b] = True
                    break
            outs[b].extend(newly)
            if len(outs[b]) >= max_new_tokens:
                done[b] = True
        if all(done):
            break

        if check and state.wp >= compact_min_wp and float(check[0].item()) > compact_dead_frac:
            state.compact()
            n_compactions += 1

        mask_ids = mx.concatenate([pending[:, None].astype(mx.int32), mask_tail], axis=1)
        new_spec = draft_tokens(spec_fn(mask_ids, state, caches))
        draft = mx.concatenate([pending[:, None].astype(mx.int32), new_spec[:, :K - 1]], axis=1)

    decode_s = time.perf_counter() - t1
    outs = [o[:max_new_tokens] for o in outs]
    if collect:
        total, n_tok = sum(hist), sum(map(len, outs))
        return outs, {
            "prefill_s": prefill_s, "decode_s": decode_s, "tokens": n_tok,
            "tok_per_s": n_tok / max(decode_s, 1e-9), "n_windows": n_windows, "batch_size": B,
            "n_emit_hist": hist, "n_compactions": n_compactions,
            "mean_accept_len": sum((i + 1) * c for i, c in enumerate(hist)) / max(total, 1) - 1,
            "final_wp": state.wp, "final_cap": state.cap,
        }
    return outs
