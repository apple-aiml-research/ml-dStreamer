#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The opt-in local-window context read, validated in float64 without a GPU.

WHAT THE WINDOW IS FOR
The adapter reads the target's KV at 8 depths every draft window and holds no cache of its
own, so that read is O(context) and dominates the draft on long generations. Capping the
read to the last W context tokens makes it O(W), constant in total context, while keeping the zero-draft-KV
property (still the target's cache, just a suffix). Only the paged CONTEXT read is windowed;
the local n_mask x n_mask MASK block is untouched.

WHAT THIS FILE PROVES, and what it deliberately cannot
Following the CPU-test pattern of test_attention_split.py, this reimplements the attention
math and proves the IDENTITY the design rests on:

    merge( windowed_paged_read(last W of context), local_block )
      == dense_attention over ( last-W-context ++ local_block )

i.e. windowing the paged part and leaving the local part alone equals a full dense attention
whose context has simply been truncated to its last W tokens. It also checks the two degenerate
ends (W >= seq is the full read unchanged; W < seq genuinely drops the oldest keys) and
fault-injects a wrong window to be sure the check can fail.

What it CANNOT check here: that flash-attn's `window_size=(W-1, n_mask)` in _paged_attend
produces exactly this truncation. That is GPU-only (flash-attn is absent on the CPU box) and
is a HYPOTHESIS until diffed against _paged_attend_reference(window=W) on a node -- the
docstring at the bottom says how. The default path (_DS_DRAFT_WINDOW=0) is unchanged; this
is a separate path behind a flag.

Run: python vllm_port/tests/test_draft_window.py
"""

from __future__ import annotations

import torch

NEG = float("-inf")


def _attend(q, k, v, additive_mask, scale):
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if additive_mask is not None:
        scores = scores + additive_mask
    lse = torch.logsumexp(scores, dim=-1)
    out = torch.matmul(torch.softmax(scores, dim=-1), v)
    return out, lse


def _lse_merge(out_a, lse_a, out_b, lse_b):
    m = torch.maximum(lse_a, lse_b)
    wa, wb = torch.exp(lse_a - m), torch.exp(lse_b - m)
    denom = (wa + wb).unsqueeze(-1)
    return (out_a * wa.unsqueeze(-1) + out_b * wb.unsqueeze(-1)) / denom


def main() -> int:
    torch.manual_seed(0)
    B, HKV, L, D = 3, 8, 64, 16
    N_MASK, W = 4, 16
    scale = D ** -0.5
    dt = torch.float64
    fails = []

    q = torch.randn(B, HKV, N_MASK, D, dtype=dt)
    ck = torch.randn(B, HKV, L, D, dtype=dt)          # context K/V
    cv = torch.randn(B, HKV, L, D, dtype=dt)
    ok = torch.randn(B, HKV, N_MASK, D, dtype=dt)     # local MASK-block K/V
    ov = torch.randn(B, HKV, N_MASK, D, dtype=dt)
    local_mask = torch.zeros(B, 1, N_MASK, N_MASK, dtype=dt)

    def windowed(w):
        """merge( paged read of last w context tokens, local block )."""
        lo = max(0, L - w)
        out_p, lse_p = _attend(q, ck[:, :, lo:], cv[:, :, lo:], None, scale)
        out_l, lse_l = _attend(q, ok, ov, local_mask, scale)
        return _lse_merge(out_p, lse_p, out_l, lse_l)

    def dense_over_last(w):
        """One dense attention over (last-w context ++ local block) -- the ground truth."""
        lo = max(0, L - w)
        k = torch.cat([ck[:, :, lo:], ok], dim=2)
        v = torch.cat([cv[:, :, lo:], ov], dim=2)
        out, _ = _attend(q, k, v, None, scale)
        return out

    # --- the identity, at a real window ------------------------------------------------
    err = (windowed(W) - dense_over_last(W)).abs().max().item()
    print(f"  windowed split vs dense-over-last-{W}: max abs err {err:.3e}")
    ok_id = err < 1e-12
    print(f"  {'PASS' if ok_id else 'FAIL'}  windowing the paged read alone is exact")
    fails += [] if ok_id else ["identity"]

    # --- W >= seq is the FULL read, unchanged ------------------------------------------
    out_p, lse_p = _attend(q, ck, cv, None, scale)
    out_l, lse_l = _attend(q, ok, ov, local_mask, scale)
    full = _lse_merge(out_p, lse_p, out_l, lse_l)
    err_full = (windowed(L) - full).abs().max().item()
    print(f"\n  W>=seq equals the full read           : max abs err {err_full:.3e}")
    ok_full = err_full < 1e-12
    print(f"  {'PASS' if ok_full else 'FAIL'}  a window >= context is a no-op")
    fails += [] if ok_full else ["w>=seq no-op"]

    # --- a small window MUST change the result (else it is not doing anything) ---------
    drift = (windowed(W) - full).abs().max().item()
    print(f"\n  W<seq differs from the full read      : max abs diff {drift:.3e}")
    ok_drop = drift > 1e-6
    print(f"  {'PASS' if ok_drop else 'FAIL'}  a window < context really drops old keys")
    fails += [] if ok_drop else ["window is inert"]

    # --- FAULT INJECTION: comparing to the WRONG window must be caught ------------------
    print("\n  fault injection (each must be CAUGHT):")
    bad = (windowed(W) - dense_over_last(W + 5)).abs().max().item()
    hit = bad > 1e-9
    print(f"    off-by-5 window                 -> err {bad:.3e}  "
          f"{'CAUGHT' if hit else '*** NOT CAUGHT ***'}")
    fails += [] if hit else ["fault not caught"]

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL WINDOW CHECKS PASSED (float64, CPU)")
    print("""
  STILL TO VALIDATE ON A GPU, before trusting acceptance -- flash-attn is absent here:
    Diff the flash path against the reference for a few W, with a real cache:
      DS_DRAFT_WINDOW=1024   (both _paged_attend and _paged_attend_reference read it)
    then in one process compare flash_attn_varlen_func(window_size=(W-1, n_mask)) against
    _paged_attend_reference over the same (qh, kv_cache, attn_metadata). If they match to a
    few 1e-3 (bf16), the window_size semantics are confirmed; then measure acceptance vs W.
    The default DS_DRAFT_WINDOW=0 leaves the validated full-read path byte-identical.""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
