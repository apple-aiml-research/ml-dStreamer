#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Attention masks, position IDs and the KV pack -- everything the decode loop needs.

THE LAYOUT, in one paragraph
Each row b owns a half-open span [start_b, end_b) of the shared KV buffer. Rows are LEFT
aligned: real tokens are packed at the low end and the holes are on the RIGHT, past end_b.
A window writes its K verify slots at column wp = max_b(end_b) -- one shared column for
the whole batch, so the write is a single slice, not a gather. After the accept scan
resolves n_emit per row, the pack moves each row's accepted slots DOWN from wp to its own
end_b, and end_b advances by n_emit. Holes never accumulate in the middle, so there is no
compaction pass and no fallback -- which is the entire point of the design.

WHY THE HOLES GO ON THE RIGHT
The mirror-image layout (right-aligned rows, holes on the left) needs every row's KV
re-gathered whenever the per-row accept counts differ -- and they differ constantly, since
n_emit varies by row every window. Left alignment makes the same bookkeeping an O(K)
slice copy.
"""

from __future__ import annotations

import torch


def build_prefill_mask(
    prompt_mask: torch.Tensor,   # [B, L] -- 1 real, 0 pad (left-padded)
    max_cache_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """[B, 1, L, max_cache_len] prefill mask that also excludes left-pad
    hole columns, not just the not-yet-written tail beyond L. Prompts of
    different real lengths are left-padded to a shared L, so causal alone is
    not enough -- a row must not attend to its own padding. One-time cost
    (prefill happens once per batch), so the O(L * max_cache_len) here is
    fine; only the per-window masks need to be cheap.
    """
    B, L = prompt_mask.shape
    device = prompt_mask.device
    neg_inf = torch.finfo(dtype).min

    row = torch.arange(L, device=device).unsqueeze(1)               # [L, 1]
    col = torch.arange(max_cache_len, device=device).unsqueeze(0)    # [1, max_cache_len]
    causal = (col <= row)                                            # [L, max_cache_len]

    live_cols = torch.zeros(B, max_cache_len, dtype=torch.bool, device=device)
    live_cols[:, :L] = prompt_mask.bool()

    combined = causal.unsqueeze(0) & live_cols.unsqueeze(1)          # [B, L, max_cache_len]
    mask = torch.where(
        combined,
        torch.zeros(1, dtype=dtype, device=device),
        torch.full((1,), neg_inf, dtype=dtype, device=device),
    )
    return mask.unsqueeze(1)   # [B, 1, L, max_cache_len]


def build_verify_positions(cur_pos: torch.Tensor, K: int) -> torch.Tensor:
    """[B, K] verify positions only.

    A general position builder would ALSO build the K-branch tree mask positions -- a Python
    loop of K small ops plus a cat -- which the serial path discards, costing wasted kernel
    launches every window. This builds only what the serial path needs.
    """
    return cur_pos.unsqueeze(1) + torch.arange(K, device=cur_pos.device)


def build_serial_positions(cur_pos: torch.Tensor, n_emit: torch.Tensor, Ks: int) -> torch.Tensor:
    """[B, Ks] positions for the serial (single-branch) mask tokens.

    Mask slot m sits at cur_pos + n_emit + m -- identical to the tree's
    branch_b[m] = cur_pos + b + 1 + m under the identity b = n_emit - 1.
    (A token at position p predicts position p+1, so slot m supplies the next
    window's draft_toks[m+1].)
    """
    device = cur_pos.device
    return (cur_pos + n_emit).unsqueeze(1) + torch.arange(Ks, device=device)


def build_span_verify_mask(start: torch.Tensor, end: torch.Tensor,
                              write_pos_t: torch.Tensor, K: int, max_L: int,
                              dtype: torch.dtype) -> torch.Tensor:
    """[B, 1, K, max_L] verify mask for the PACKED layout.

    Row b attends to its own contiguous span [start_b, end_b) plus a causal
    prefix of this window's K fresh slots at [write_pos, write_pos+K).

    The gap between end_b and write_pos (for rows behind the frontier) holds
    other rows' KV and is excluded by the span test -- which is the whole reason
    liveness needs no [B, max_cache_len] buffer here: two [B] counters describe
    it exactly, and no builder needs a Python int (so no per-window sync).
    """
    device = start.device
    col = torch.arange(max_L, device=device)
    past = (col.unsqueeze(0) >= start.unsqueeze(1)) & (col.unsqueeze(0) < end.unsqueeze(1))
    off = (col - write_pos_t).unsqueeze(0)                          # [1, max_L]
    row = torch.arange(K, device=device).unsqueeze(1)               # [K, 1]
    win = (off >= 0) & (off < K) & (off <= row)                     # [K, max_L]
    allow = past.unsqueeze(1) | win.unsqueeze(0)                    # [B, K, max_L]
    return torch.where(
        allow.unsqueeze(1),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device),
    )


def build_span_adapter_mask(start: torch.Tensor, end_new: torch.Tensor,
                               n_mask: int, max_L: int,
                               dtype: torch.dtype) -> torch.Tensor:
    """[B, 1, n_mask, max_L + n_mask] adapter mask for the PACKED layout.

    Because packing runs BEFORE the adapter's attention, the accepted verify
    tokens are already inside [start_b, end_new_b) -- so the target region is
    just the span, with no separate "accepted prefix of this window" term at all
    (the serial variant needs one). The mask region is
    bidirectional across all n_mask slots, as in the tree.
    """
    B = start.shape[0]
    device = start.device
    col = torch.arange(max_L, device=device)
    past = (col.unsqueeze(0) >= start.unsqueeze(1)) & (col.unsqueeze(0) < end_new.unsqueeze(1))
    tgt = torch.where(
        past,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device),
    ).view(B, 1, 1, max_L).expand(B, 1, n_mask, max_L)
    own = torch.zeros(B, 1, n_mask, n_mask, dtype=dtype, device=device)
    return torch.cat([tgt, own], dim=-1)


def build_pack_indices(write_pos_t: torch.Tensor, end: torch.Tensor,
                       n_emit: torch.Tensor, K: int):
    """(src, dst) [B, K] long -- move row b's accepted slots to its own frontier.

    src = write_pos + j          (where the verify pass just wrote them)
    dst = end_b + j              (row b's own next free slot) for j < n_emit_b
          src                    otherwise -> harmless self-write, keeping this
                                   branch-free and shape-static for cudagraphs

    write_pos_t is a TENSOR on purpose: as a Python int dynamo would guard on its
    value and recompile once per window.

    n_emit must be the LIVE count (0 for already-finished rows), or a finished row
    would advance its frontier over stale KV every remaining window.
    """
    B = end.shape[0]
    j = torch.arange(K, device=end.device)
    valid = j.unsqueeze(0) < n_emit.unsqueeze(1)                   # [B, K]
    src = (write_pos_t + j).unsqueeze(0).expand(B, K)              # [B, K]
    dst = torch.where(valid, end.unsqueeze(1) + j, src)            # [B, K]
    return src, dst


def pack_kv_slots_(key_cache, value_cache, src: torch.Tensor, dst: torch.Tensor):
    """In-place per-row KV move for every layer. src/dst are [B, K] long.

    ALIASING: src and dst can overlap (a row whose end_b is within K of write_pos
    has dst_j = end_b + j straddling src_0 = write_pos), so the gather MUST be
    materialized before the scatter. It is -- torch.gather returns a new tensor.
    Kept as its own function so the compiled version can be checked against eager:
    if inductor ever fused the gather into the scatter the result would be a
    read-after-write race.
    """
    B, K = src.shape
    for k_t, v_t in zip(key_cache, value_cache):
        H, D = k_t.shape[1], k_t.shape[3]
        si = src.view(B, 1, K, 1).expand(B, H, K, D)
        di = dst.view(B, 1, K, 1).expand(B, H, K, D)
        k_t.scatter_(2, di, torch.gather(k_t, 2, si))
        v_t.scatter_(2, di, torch.gather(v_t, 2, si))
