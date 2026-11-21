#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Split adapter attention: paged target KV + local mask KV, merged by log-sum-exp.

The eager adapter does ONE dense attention over a concatenation (modeling.py:295):

    k_all = cat([target_k, k]);  mask = cat([span_mask, zeros(n_mask, n_mask)])

vLLM cannot express that as one op. `target_k` lives in the paged KV cache -- read-only,
block-addressed, reached via kv_sharing_target_layer_name -- while `k` is n_mask fresh rows
that exist only for this window and are written to no cache at all. So the port computes
two attentions and merges them.

That merge is EXACT, not an approximation: softmax over a partitioned key set recombines
exactly when each part reports the log of its own denominator. Checked to float64 round-off
by tests/test_attention_split.py, with the LSE weighting fault-injected to show it is
load-bearing.

WHY THIS MODULE HAS NO vllm AND NO transformers IMPORT
The two callers cannot share an environment. vLLM requires transformers >= 5.10.4
(requirements/common.txt:10); the eager benchmark harness is pinned to 4.51.0 because 5.x
restructures StaticCache and breaks contiguous_kv.py's one-buffer views. Keeping the math
dependency-free means ONE implementation is used by both and tested once, rather than a
vLLM copy that drifts from the reference it is supposed to match.

(The port does not need the 4.51 pin itself: contiguous_kv, the hole-packing, and the
left-aligned frontier all disappear in vLLM, where block tables do that job.)
"""

from __future__ import annotations

import torch


def merge_lse(out_a: torch.Tensor, lse_a: torch.Tensor,
              out_b: torch.Tensor, lse_b: torch.Tensor) -> torch.Tensor:
    """Combine two partial attentions given their log-sum-exps.

    Mirrors vllm/v1/attention/ops/merge_attn_states.py. Subtracting the row-wise max
    before exponentiating is what keeps this stable when one part's logits dominate --
    which happens constantly here, since the paged part spans thousands of keys and the
    local part only n_mask.
    """
    m = torch.maximum(lse_a, lse_b)
    wa = torch.exp(lse_a - m).unsqueeze(-1)
    wb = torch.exp(lse_b - m).unsqueeze(-1)
    return (out_a * wa + out_b * wb) / (wa + wb)


def attend_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    additive_mask: torch.Tensor | None, scale: float,
                    softmax_dtype: torch.dtype | None = torch.float32):
    """Attention that also returns the LSE, so its result can be merged.

    softmax_dtype defaults to float32 to match the eager adapter, which accumulates the
    softmax in float32 because HF's own eager_attention_forward does. The LSE must be
    computed in the SAME dtype as the softmax or the merge reweights by a slightly
    different denominator than the one used inside each part.
    """
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if additive_mask is not None:
        scores = scores + additive_mask
    sd = softmax_dtype if softmax_dtype is not None else scores.dtype
    s = scores.to(sd)
    lse = torch.logsumexp(s, dim=-1)
    out = torch.matmul(torch.softmax(s, dim=-1).to(q.dtype), v)
    return out, lse


def split_adapter_attention(
    q: torch.Tensor,              # [B, Hq, S, D]  rotated adapter queries
    target_k: torch.Tensor,       # [B, Hkv, L, D] paged target KV (already RoPE'd)
    target_v: torch.Tensor,       # [B, Hkv, L, D]
    local_k: torch.Tensor,        # [B, Hkv, S, D] this window's mask KV (never cached)
    local_v: torch.Tensor,        # [B, Hkv, S, D]
    span_mask: torch.Tensor | None,   # [B, 1, S, L] additive; uniform across the S rows
    scale: float,
    n_rep: int = 1,
    softmax_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    """[B, Hq, S, D] -- identical to dense attention over cat([target, local]).

    GQA is handled by expanding K/V here, which is fine for a parity reference. The vLLM
    path does NOT expand: the paged part is served by PagedAttention (GQA-native) and the
    local part is S=n_mask rows, so the eager trick of folding query heads into the
    sequence dim applies there instead. Both compute the same function; only the memory
    traffic differs, which is why this reference is allowed to be the simple version.
    """
    if n_rep > 1:
        def rep(x):
            B, H, T, D = x.shape
            return (x[:, :, None].expand(B, H, n_rep, T, D)
                     .reshape(B, H * n_rep, T, D))
        target_k, target_v = rep(target_k), rep(target_v)
        local_k, local_v = rep(local_k), rep(local_v)

    out_p, lse_p = attend_with_lse(q, target_k, target_v, span_mask, scale, softmax_dtype)
    # The local block is fully bidirectional over the n_mask slots (masks.py's `own`
    # term is zeros), so it needs no mask at all -- passing None is the same function
    # and skips an add over the whole score tensor.
    out_l, lse_l = attend_with_lse(q, local_k, local_v, None, scale, softmax_dtype)
    return merge_lse(out_p, lse_p, out_l, lse_l)


def span_mask_from_bounds(start: torch.Tensor, end: torch.Tensor, n_mask: int,
                          max_L: int, dtype: torch.dtype) -> torch.Tensor:
    """[B, 1, n_mask, max_L] -- the target-region half of build_span_adapter_mask.

    Kept here so the parity test builds the mask the same way the eager path does. In
    vLLM this tensor does not exist: `end - start` becomes the per-sequence seq_len that
    paged attention already takes as metadata, which is the whole reason the port needs
    no custom mask kernel.
    """
    device = start.device
    col = torch.arange(max_L, device=device)
    live = (col.unsqueeze(0) >= start.unsqueeze(1)) & (col.unsqueeze(0) < end.unsqueeze(1))
    m = torch.where(live, torch.zeros((), dtype=dtype, device=device),
                    torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device))
    B = start.shape[0]
    return m.view(B, 1, 1, max_L).expand(B, 1, n_mask, max_L)
