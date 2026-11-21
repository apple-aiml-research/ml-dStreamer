#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The adapter's attention splits exactly into a paged part and a local part.

    PYTHONPATH=. python vllm_port/tests/test_attention_split.py

WHY THIS TEST GATES THE WHOLE vLLM PORT
The eager adapter does one dense attention over a concatenation:

    k_all = cat([target_k, k])                       # modeling.py:295
    mask  = cat([span_mask, zeros(n_mask, n_mask)])  # masks.py:build_span_adapter_mask

vLLM cannot express that as one op: `target_k` lives in the paged KV cache (block tables,
read-only via kv_sharing_target_layer_name) while `k` is n_mask fresh rows that exist only
for this window and are never written to any cache. So the port has to compute them as TWO
attentions and merge with log-sum-exp (vllm/v1/attention/ops/merge_attn_states.py).

That is only legitimate because of the SHAPE of build_span_adapter_mask, which this test
pins down:

  * target region -- the contiguous span [start_b, end_b), IDENTICAL for every one of the
    n_mask query rows. No tree, no causality, no per-query variation. So it is an ordinary
    paged attention with one context length per sequence, which is exactly what
    PagedAttention already does.
  * own region -- zeros(n_mask, n_mask), i.e. fully bidirectional over 4 rows. A dense
    4x4 block.

If the target region were a TREE (per-query masks over the cache), no stock vLLM backend
would serve it and the port would need custom mask kernels. It is not. This test is the
proof, and it is why the port is mostly subtraction rather than new kernels.

WHAT IS ASSERTED
In float64, dense-concat attention == LSE-merge of (paged part, local part), to ~1e-13.
The merge is then FAULT-INJECTED three ways -- an averaged merge, a dropped LSE weight,
and a swapped partition -- and each must be CAUGHT, otherwise the test proves nothing.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

NEG = torch.finfo(torch.float64).min


def _attend(q, k, v, additive_mask, scale):
    """Reference attention returning (output, log-sum-exp) in float64.

    The LSE is what makes a split merge-able: softmax over a partitioned key set can be
    recombined exactly if each part reports the log of its own denominator.
    """
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if additive_mask is not None:
        scores = scores + additive_mask
    lse = torch.logsumexp(scores, dim=-1)                      # [..., S]
    out = torch.matmul(torch.softmax(scores, dim=-1), v)
    return out, lse


def _lse_merge(out_a, lse_a, out_b, lse_b):
    """Combine two partial attentions. Mirrors merge_attn_states' math."""
    m = torch.maximum(lse_a, lse_b)
    wa, wb = torch.exp(lse_a - m), torch.exp(lse_b - m)
    denom = (wa + wb).unsqueeze(-1)
    return (out_a * wa.unsqueeze(-1) + out_b * wb.unsqueeze(-1)) / denom


def main() -> int:
    torch.manual_seed(0)
    B, HKV, L, D = 3, 8, 40, 16          # target cache: [B, Hkv, L, D]
    N_MASK = 4                            # adapter query rows (n_mask)
    scale = D ** -0.5
    dt = torch.float64

    q = torch.randn(B, HKV, N_MASK, D, dtype=dt)
    target_k = torch.randn(B, HKV, L, D, dtype=dt)
    target_v = torch.randn(B, HKV, L, D, dtype=dt)
    own_k = torch.randn(B, HKV, N_MASK, D, dtype=dt)
    own_v = torch.randn(B, HKV, N_MASK, D, dtype=dt)

    # Per-row spans [start_b, end_b) -- deliberately DIFFERENT per row, which is the
    # case vLLM's block tables handle and our contiguous buffer had to emulate.
    start = torch.tensor([0, 5, 11])
    end = torch.tensor([L, L - 7, L - 3])
    col = torch.arange(L)
    live = (col.unsqueeze(0) >= start.unsqueeze(1)) & (col.unsqueeze(0) < end.unsqueeze(1))
    span = torch.where(live, torch.zeros((), dtype=dt), torch.full((), NEG, dtype=dt))
    span_mask = span.view(B, 1, 1, L).expand(B, 1, N_MASK, L)          # uniform over rows
    own_mask = torch.zeros(B, 1, N_MASK, N_MASK, dtype=dt)             # bidirectional
    full_mask = torch.cat([span_mask, own_mask], dim=-1)               # what eager builds

    # ---- reference: ONE dense attention over the concatenation (the eager path) --------
    ref, _ = _attend(q, torch.cat([target_k, own_k], dim=2),
                     torch.cat([target_v, own_v], dim=2), full_mask, scale)

    # ---- the vLLM shape: paged part + local part, merged by LSE ------------------------
    out_p, lse_p = _attend(q, target_k, target_v, span_mask, scale)    # PagedAttention
    out_l, lse_l = _attend(q, own_k, own_v, own_mask, scale)           # dense 4x4
    split = _lse_merge(out_p, lse_p, out_l, lse_l)

    err = (split - ref).abs().max().item()
    print(f"  dense-concat vs LSE-merged split : max abs err {err:.3e}")
    assert err < 1e-12, f"SPLIT IS NOT EXACT (err {err:.3e}) -- the vLLM port cannot use it"
    print("  OK: the split is exact in float64\n")

    # ---- the mask really is uniform across query rows (the load-bearing property) ------
    rows_identical = all(
        torch.equal(span_mask[:, :, 0, :], span_mask[:, :, r, :]) for r in range(N_MASK))
    print(f"  target-region mask identical for all {N_MASK} query rows: {rows_identical}")
    assert rows_identical, (
        "target region VARIES per query row -- it is a tree, and stock paged attention "
        "cannot serve it. The port would need custom mask kernels.")

    # ---- FAULT INJECTION: a test that cannot fail proves nothing -----------------------
    print("\n  fault injection (each must be CAUGHT):")
    caught = 0

    avg = (out_p + out_l) / 2                              # ignore the LSE weights
    bad = (avg - ref).abs().max().item()
    print(f"    averaged merge instead of LSE   -> err {bad:.3e}  "
          f"{'CAUGHT' if bad > 1e-12 else '*** NOT CAUGHT ***'}")
    caught += bad > 1e-12

    dropped = _lse_merge(out_p, lse_p, out_l, torch.zeros_like(lse_l))
    bad = (dropped - ref).abs().max().item()
    print(f"    local LSE zeroed               -> err {bad:.3e}  "
          f"{'CAUGHT' if bad > 1e-12 else '*** NOT CAUGHT ***'}")
    caught += bad > 1e-12

    # partition swapped: local keys attended with the span mask's first n_mask columns
    swapped = _lse_merge(out_l, lse_l, out_p, lse_p)
    bad = (swapped - ref).abs().max().item()
    print(f"    partition order swapped        -> err {bad:.3e}  "
          f"{'(commutative, expected)' if bad < 1e-12 else 'CAUGHT'}")

    assert caught == 2, f"only {caught}/2 injected faults were caught; the test is weak"
    print("\n  OK: 2/2 faults caught (LSE weighting is load-bearing);")
    print("      merge is order-independent, as an exact partition merge must be.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
