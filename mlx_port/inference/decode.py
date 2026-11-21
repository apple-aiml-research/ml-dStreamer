#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Batch-1 speculative-streaming decode in MLX, plus the greedy baseline it must match.

One window (mirrors inference/dstreamer/decode_spec.py):
  VERIFY  run the target on the K draft tokens [pending, d1..d_{K-1}]
  ACCEPT  n_emit = 1 + leading run of draft[i+1] == argmax(logits[i]); slot 0 is always right
  TRIM    drop the K - n_emit rejected cache slots (always the cache's suffix: no holes at B=1)
  DRAFT   mask tokens [pending', MASK, ...] cross-attend the target KV -> the next window's drafts

Verification is the stock target forward and accepted tokens are the target's own argmax, so the
output equals greedy decode: exactly in fp32, up to bf16 near-ties otherwise (compare_streams
reports where a stream first diverges). One host sync per window, when n_emit is read.
"""

from __future__ import annotations

import time
from typing import Callable, Iterable, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache

from mlx_port.inference.adapter import AdapterStack


def head(model, h: mx.array) -> mx.array:
    """Final hidden -> logits, honouring tied embeddings."""
    if model.args.tie_word_embeddings:
        return model.model.embed_tokens.as_linear(h)
    return model.lm_head(h)


def quantize_target(model, bits: int, group_size: int = 64):
    """Quantize the target in place. Lossless is then defined against the quantized weights."""
    nn.quantize(model, group_size=group_size, bits=bits)
    mx.eval(model.parameters())
    return model


def kv_views(caches) -> list:
    """Live (k, v) of every layer, [1, Hkv, offset, D]; slicing hides slots a trim left past the end."""
    return [(c.keys[..., :c.offset, :], c.values[..., :c.offset, :]) for c in caches]


def windowed_views(caches, attn_window: int = 0) -> list:
    """kv_views restricted to the last `attn_window` tokens (0 = all).

    Matches training's build_multi_anchor_inputs(attn_window=W): an anchor at position p reads
    positions [p - W, p). A checkpoint trained with a window must be decoded with it.
    """
    views = kv_views(caches)
    if attn_window and attn_window > 0:
        lo = max(0, caches[0].offset - attn_window)
        views = [(k[..., lo:, :], v[..., lo:, :]) for k, v in views]
    return views


def make_spec_fn(model, adapter: AdapterStack, attn_window: int = 0) -> Callable:
    """Parallel-head draft function: (mask_ids [1,n_mask], offset, caches) -> logits [1,n_mask,V]."""
    def spec_fn(mask_ids, offset, caches):
        h = model.model.embed_tokens(mask_ids)
        return head(model, adapter(h, windowed_views(caches, attn_window), offset))
    return spec_fn


def draft_tokens(out: mx.array) -> mx.array:
    """Draft tokens [B, n_mask-1] from a draft function's output.

    A parallel head returns logits [B, n_mask, V] (drafts = argmax of slots 1..; slot 0 embeds
    `pending`). An autoregressive head picks its tokens serially and returns them directly.
    """
    if out.ndim == 2:
        return out.astype(mx.int32)
    return mx.argmax(out[:, 1:], axis=-1).astype(mx.int32)


def mask_token_id_for(tokenizer, model) -> int:
    """[MASK] if the tokenizer has it, else the last vocab row (what training falls back to)."""
    mid = tokenizer.convert_tokens_to_ids("[MASK]")
    unk = getattr(tokenizer, "unk_token_id", None)
    if mid is None or (unk is not None and mid == unk):
        mid = model.args.vocab_size - 1
    return int(mid)


def prefill(model, caches, prompt_ids: list[int], chunk: int = 2048) -> mx.array:
    """Fill the cache with the prompt and return last-position logits [1, V].
    Chunked, and only the final position goes through the LM head."""
    x = mx.array(prompt_ids, dtype=mx.int32)[None]
    h = None
    for s in range(0, x.shape[1], chunk):
        h = model.model(x[:, s:s + chunk], cache=caches)
        mx.eval(h, [c.keys for c in caches], [c.values for c in caches])
    return head(model, h[:, -1])


def _eos_set(eos_ids) -> set:
    if eos_ids is None:
        return set()
    return {int(eos_ids)} if isinstance(eos_ids, int) else {int(e) for e in eos_ids}


def decode_ar(model, prompt_ids: list[int], max_new_tokens: int, eos_ids=None,
              prefill_chunk: int = 2048, collect: bool = False,
              timeline: Optional[list] = None):
    """Greedy decode, one token per step, with the next step dispatched before the host reads.

    timeline, if a list, gets (seconds since decode start, tokens emitted) appended per step."""
    eos = _eos_set(eos_ids)
    caches = make_prompt_cache(model)
    t0 = time.perf_counter()
    y = mx.argmax(prefill(model, caches, prompt_ids, prefill_chunk), axis=-1)
    mx.eval(y)
    prefill_s = time.perf_counter() - t0

    out: list[int] = []
    t1 = time.perf_counter()
    while len(out) < max_new_tokens:
        nxt = mx.argmax(model(y[:, None].astype(mx.int32), cache=caches)[:, -1], axis=-1)
        mx.async_eval(nxt)
        tok = int(y.item())
        out.append(tok)
        if timeline is not None:
            timeline.append((time.perf_counter() - t1, 1))
        if tok in eos:
            break
        y = nxt
    decode_s = time.perf_counter() - t1
    if collect:
        return out, {"prefill_s": prefill_s, "decode_s": decode_s, "tokens": len(out),
                     "tok_per_s": len(out) / max(decode_s, 1e-9)}
    return out


def decode_spec(model, spec_fn: Callable, prompt_ids: list[int], mask_token_id: int,
              K: int, n_mask: int, max_new_tokens: int, eos_ids=None,
              prefill_chunk: int = 2048, collect: bool = False, profile: bool = False,
              emit_log: Optional[list] = None, timeline: Optional[list] = None):
    """Greedy speculative-streaming decode, batch 1.

    K is the verify width and n_mask the adapter's slot count (n_mask >= K, so the adapter supplies
    the K-1 drafts a verify consumes). emit_log, if a list, gets n_emit appended per window;
    timeline, if a list, gets (seconds since decode start, tokens emitted) per window.
    Returns the completion cut to max_new_tokens (a window is accepted whole, so the raw stream can
    overshoot by up to K-1), or (completion, stats). profile=True adds a sync after the draft so
    verify and draft can be timed separately.
    """
    assert K >= 2, "K=1 is plain AR; use decode_ar"
    assert n_mask >= K, f"n_mask={n_mask} < K={K}: the adapter must supply K-1 drafts"
    eos = _eos_set(eos_ids)

    caches = make_prompt_cache(model)
    t0 = time.perf_counter()
    pending = mx.argmax(prefill(model, caches, prompt_ids, prefill_chunk), axis=-1)
    mx.eval(pending)
    prefill_s = time.perf_counter() - t0

    # no adapter pass has run yet: slot 0 is certain, the rest are placeholders verify will reject
    draft = mx.broadcast_to(pending[:, None].astype(mx.int32), (1, K))
    mask_tail = mx.full((1, n_mask - 1), mask_token_id, dtype=mx.int32)

    out: list[int] = []
    hist = [0] * K
    n_windows = 0
    t_verify = t_adapter = 0.0
    t1 = time.perf_counter()

    while True:
        logits = model(draft, cache=caches)                       # [1, K, V]
        am = mx.argmax(logits, axis=-1)
        match = (am[:, :K - 1] == draft[:, 1:]).astype(mx.int32)
        n_emit = mx.cumprod(match, axis=1).sum(axis=1) + 1        # cumprod: 1s up to the first miss
        # the target's next token after the last accepted slot: the rejection token, or the fresh
        # argmax of slot K-1 on a full accept
        pending = mx.take_along_axis(am, (n_emit - 1)[:, None], axis=1)[:, 0]
        tv = time.perf_counter()
        mx.eval(draft, n_emit, pending)
        if profile:
            t_verify += time.perf_counter() - tv

        n = int(n_emit.item())
        newly = draft[0, :n].tolist()
        hist[n - 1] += 1
        n_windows += 1
        if emit_log is not None:
            emit_log.append([n])

        if n < K:
            for c in caches:
                c.trim(K - n)

        done = False
        for i, t in enumerate(newly):
            if t in eos:
                newly = newly[:i + 1]
                done = True
                break
        out.extend(newly)
        if timeline is not None:
            timeline.append((time.perf_counter() - t1, len(newly)))
        if len(out) >= max_new_tokens:
            done = True
        if done:
            break

        offset = caches[0].offset                                 # position of `pending`
        mask_ids = mx.concatenate([pending[:, None].astype(mx.int32), mask_tail], axis=1)
        ta = time.perf_counter()
        new_spec = draft_tokens(spec_fn(mask_ids, offset, caches))
        draft = mx.concatenate([pending[:, None].astype(mx.int32), new_spec[:, :K - 1]], axis=1)
        if profile:
            mx.eval(draft)
            t_adapter += time.perf_counter() - ta

    decode_s = time.perf_counter() - t1
    out = out[:max_new_tokens]
    if collect:
        total = sum(hist)
        return out, {
            "prefill_s": prefill_s, "decode_s": decode_s, "tokens": len(out),
            "tok_per_s": len(out) / max(decode_s, 1e-9), "n_windows": n_windows,
            "n_emit_hist": hist,
            "mean_accept_len": sum((i + 1) * c for i, c in enumerate(hist)) / max(total, 1) - 1,
            "verify_s": t_verify if profile else None,
            "adapter_s": t_adapter if profile else None,
        }
    return out


def compare_streams(a: Iterable[int], b: Iterable[int]):
    """('exact', None) | ('prefix', n) | ('diverge', first_differing_index), on token lists."""
    a, b = list(a), list(b)
    if a == b:
        return "exact", None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return "diverge", i
    return "prefix", n
