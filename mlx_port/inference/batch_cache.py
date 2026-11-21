#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Batched KV cache for speculative decoding in MLX: one shared write column, per-row liveness.

Rows accept different numbers of verified tokens per window, so their caches drift apart. The CUDA
path packs each row's accepted slots down to its own frontier (a ragged scatter over every layer).
MLX has no in-place ragged scatter and a functional one copies the whole cache each window, so here
every window writes K slots at the shared column `wp` and the rejected slots simply stay as holes:

  live[b, col]  which columns row b may attend to
  offset[b]     tokens row b has accepted = its RoPE position, so positions skip the holes

compact() gathers each row's live columns left when too many are dead. This is safe because RoPE is
baked into K at write time: where a K/V pair sits does not change what attention computes.

Holes must stay finite: a masked column still multiplies its V row by an exactly-zero probability,
and 0 * NaN is NaN. For the same reason every query may always attend to its own diagonal, otherwise
left-padding rows would attend to nothing and produce NaN K/V at later layers.

mlx_lm's Qwen3 attention uses cache.update_and_fetch(), cache.offset (here a [B] array, which
mx.fast.rope accepts) and cache[0].make_mask(N, ...); this class provides those.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

STEP = 256


class SpecBatchState:
    """State shared by every layer's cache. The decode loop owns it; layers only read it."""

    def __init__(self, B: int, cap: int):
        self.B = B
        self.cap = cap
        self.wp = 0                                          # shared write column (python int)
        self.offset = mx.zeros((B,), dtype=mx.int32)         # live tokens per row == RoPE position
        self.live = mx.zeros((B, cap), dtype=mx.bool_)
        self.new_live = None                                 # [B,S] validity of the tokens being fed
        self.layers: list = []

    def ensure_capacity(self, S: int) -> None:
        """Grow every layer's buffer (and `live`) so S more columns fit at wp."""
        need = self.wp + S
        if need <= self.cap:
            return
        extra = ((need - self.cap + STEP - 1) // STEP) * STEP
        for lc in self.layers:
            lc.grow(extra)
        self.live = mx.concatenate([self.live, mx.zeros((self.B, extra), dtype=mx.bool_)], axis=1)
        self.cap += extra

    def commit(self, cols_live: mx.array) -> None:
        """Record which of the S columns just written are live for each row, advance wp."""
        S = cols_live.shape[1]
        self.live[:, self.wp:self.wp + S] = cols_live
        self.wp += S

    def dead_fraction(self) -> mx.array:
        """Scalar array: share of [0, wp) x B that is dead. Lazy -- fold into an existing eval."""
        if self.wp == 0:
            return mx.array(0.0)
        return 1.0 - self.live[:, :self.wp].sum() / (self.B * self.wp)

    def compact(self) -> int:
        """Gather every row's live columns to the left, order kept. Returns the new wp (one host sync)."""
        wp = self.wp
        col = mx.arange(wp)[None, :]
        live = self.live[:, :wp]
        order = mx.argsort(mx.where(live, col, wp + col), axis=1)           # live cols first, in order
        n_live = live.sum(axis=1)                                            # [B]
        for lc in self.layers:
            H, D = lc.keys.shape[1], lc.keys.shape[3]
            idx = mx.broadcast_to(order[:, None, :, None], (self.B, H, wp, D))
            lc.keys[..., :wp, :] = mx.take_along_axis(lc.keys[..., :wp, :], idx, axis=2)
            lc.values[..., :wp, :] = mx.take_along_axis(lc.values[..., :wp, :], idx, axis=2)
        self.live[:, :wp] = col < n_live[:, None]
        new_wp = int(n_live.max().item())
        self.wp = new_wp
        return new_wp


class SpecLayerCache:
    """One layer's K/V buffers [B, Hkv, cap, D]; everything else lives on the shared state."""

    def __init__(self, state: SpecBatchState, n_kv_heads: int, head_dim: int, dtype):
        self.state = state
        self.keys = mx.zeros((state.B, n_kv_heads, state.cap, head_dim), dtype=dtype)
        self.values = mx.zeros((state.B, n_kv_heads, state.cap, head_dim), dtype=dtype)
        state.layers.append(self)

    @property
    def offset(self):
        return self.state.offset            # per-row [B] array -> mx.fast.rope batch offsets

    def grow(self, extra: int) -> None:
        B, H, _, D = self.keys.shape
        z = mx.zeros((B, H, extra, D), dtype=self.keys.dtype)
        self.keys = mx.concatenate([self.keys, z], axis=2)
        self.values = mx.concatenate([self.values, z], axis=2)

    def update_and_fetch(self, k: mx.array, v: mx.array):
        S, wp = k.shape[2], self.state.wp
        self.keys[..., wp:wp + S, :] = k                    # shared column: in-place slice write
        self.values[..., wp:wp + S, :] = v
        return self.keys[..., :wp + S, :], self.values[..., :wp + S, :]

    def make_mask(self, N: int, return_array: bool = False, window_size=None):
        """Boolean [B,1,N,wp+N]: past columns by `live`, the N new columns causally among valid new
        tokens, plus every query's own diagonal."""
        st = self.state
        B, wp = st.B, st.wp
        new_live = st.new_live if st.new_live is not None else mx.ones((B, N), dtype=mx.bool_)
        i = mx.arange(N)
        causal = i[:, None] >= i[None, :]
        cur = (causal[None, None] & new_live[:, None, None, :]) | (i[:, None] == i[None, :])[None, None]
        if wp == 0:
            return cur
        past = mx.broadcast_to(st.live[:, None, None, :wp], (B, 1, N, wp))
        return mx.concatenate([past, cur], axis=-1)


def make_batch_cache(model_args, B: int, cap: int, dtype):
    """(state, per-layer caches) for a mlx_lm Qwen3 `model.args`."""
    state = SpecBatchState(B, cap)
    caches = [SpecLayerCache(state, model_args.num_key_value_heads, model_args.head_dim, dtype)
              for _ in range(model_args.num_hidden_layers)]
    return state, caches


def prefill_batch(model, state: SpecBatchState, caches, prompts: list[list[int]],
                  chunk: int = 2048, pad_id: int = 0):
    """Left-pad the prompts to a common length, fill the cache in chunks, return last-position
    logits [B, V]. Pads are dead columns at negative RoPE positions; every row's real tokens end
    at the last column, so the final position is real for all rows."""
    from mlx_port.inference.decode import head          # local: avoid an import cycle

    B = len(prompts)
    lens = [len(p) for p in prompts]
    L0 = max(lens)
    ids = np.full((B, L0), pad_id, dtype=np.int32)
    live = np.zeros((B, L0), dtype=bool)
    for b, p in enumerate(prompts):
        ids[b, L0 - len(p):] = p
        live[b, L0 - len(p):] = True
    ids, live = mx.array(ids), mx.array(live)
    pad = mx.array([L0 - n for n in lens], dtype=mx.int32)

    state.ensure_capacity(L0)
    h = None
    for s in range(0, L0, chunk):
        e = min(L0, s + chunk)
        state.offset = s - pad                  # RoPE position of column s (negative on pads)
        state.new_live = live[:, s:e]
        h = model.model(ids[:, s:e], cache=caches)
        state.commit(live[:, s:e])
        mx.eval(h, state.live, [c.keys for c in caches], [c.values for c in caches])
    state.offset = mx.array(lens, dtype=mx.int32)
    state.new_live = None
    return head(model, h[:, -1])
