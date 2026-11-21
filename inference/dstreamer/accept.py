#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Greedy acceptance and position bookkeeping -- the decode-loop core, dependency-free.

The accept scan, position bookkeeping, and the position-indexed sampling table that makes
temperature > 0 decoding lossless. Nothing here imports from the rest of the package,
deliberately -- it is the bottom of the dependency graph.
"""

from __future__ import annotations

import torch


def build_u_table(B: int, width: int, seed: int, device) -> torch.Tensor:
    """[B, width] uniform(0,1), one draw per (row, absolute generated-token position).

    POSITION-INDEXED, not stream-consumed: decode_ar and decode_spec look up
    u_table[b, p] by row and absolute generated-token index p (0 = the first
    generated token), never by call order. That is what makes temperature>0
    sampling reproducible ACROSS the two decode loops despite their different
    control flow -- AR draws exactly one sample per loop iteration; dStreamer verifies
    a whole window of K-1 candidate positions per step, some of which are never
    used because an earlier position in that window already mismatched. A
    stream-consumed RNG (plain torch.multinomial per call) would desync the two
    loops' draws after the first window with a partial accept; a fixed lookup
    table cannot desync, because computing (and discarding) an unused slot
    never advances anything.

    seed/B/width must be IDENTICAL between the AR and dStreamer caller for the tables
    to agree -- same principle as verify_exactness.py's shared `cache` width
    for both paths' KV (a narrower table would manufacture differences that
    have nothing to do with speculation). width should be the same
    max_cache_len passed to both decode_ar and decode_spec, even though AR only
    ever indexes the first max_new_tokens columns: torch.rand fills row-major,
    so two DIFFERENTLY-SHAPED calls with the same seed only agree on row 0.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.rand(B, width, generator=gen, device=device)


def sample_token(
    logits: torch.Tensor,            # [..., V]
    u: torch.Tensor | None,          # [...] matching logits.shape[:-1]; unused if temperature==0
    temperature: float,
) -> torch.Tensor:
    """Inverse-CDF sample from softmax(logits/temperature); argmax at temperature==0.

    Inverse-CDF (not torch.multinomial) specifically because it is a pure function
    of (logits, u) -- no internal RNG state to keep aligned across separate calls.
    cdf.argmax(-1) on a bool tensor relies on argmax returning the FIRST maximal
    index: cdf is non-decreasing, so (cdf >= u) is False then True, and argmax of
    a 0/1 tensor with a single trailing run of 1s returns the first 1.
    """
    if temperature == 0.0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    cdf = probs.cumsum(-1)
    return (cdf >= u.unsqueeze(-1)).to(torch.uint8).argmax(-1)


def ctx_position_ids(mask: torch.Tensor, device) -> torch.Tensor:
    """[B, L] position IDs for left-padded context (real tokens only, 0-indexed).

    Left padding means position != column index: a row padded by 3 has its first real
    token at column 3 but at position 0. Counting real tokens gives the true position,
    which is what RoPE must see -- feeding column indices instead silently rotates every
    padded row's embeddings by its pad length.
    """
    cumsum = mask.long().cumsum(dim=1)   # [B, L]
    return (cumsum - 1).clamp(min=0)


def vectorized_accept_scan(
    verify_logits: torch.Tensor,   # [B, K, V]
    draft_toks:    torch.Tensor,   # [B, K] -- slot 0 already-emitted (always accepted)
    K: int,
    temperature: float = 0.0,
    u_window:   torch.Tensor | None = None,   # [B, K-1], required iff temperature > 0
    u_fallback: torch.Tensor | None = None,   # [B],      required iff temperature > 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept-scan: no python loop over B or K, no .item() syncs.

    ACCEPTANCE RULE at temperature==0 is exact-match against the target's own greedy
    choice. A drafted token survives only if it is precisely the token the target would
    have emitted, which is what makes the scheme lossless at temperature 0: the accepted
    stream is by construction the target's greedy stream. It also means there is no
    probabilistic slack, so a single flipped argmax (bf16 near-ties) rewrites the rest of
    that row -- see verify_exactness.py.

    At temperature>0, "the target's own choice" generalizes from argmax to ONE
    position-indexed sample via sample_token(..., u, temperature) -- see that function's
    docstring and build_u_table's for why position-indexed (not torch.multinomial)
    is what keeps this lossless: the output is, by construction, draft_toks wherever
    they match that sample and the sample itself wherever they do not, so either way
    the emitted token IS a sample from the target's own distribution at that position.
    u_window/u_fallback are gathered by the caller from a shared build_u_table(...)
    using each row's own absolute generated-token position (decode_spec's rows can be at
    different positions due to variable per-window acceptance; decode_ar's cannot).

    The leading-run is computed with cumprod rather than a scan: cumprod of a 0/1 match
    vector is 1 exactly up to the first mismatch and 0 after, so its sum IS the length of
    the leading run of matches. That avoids a per-row python loop with O(B*K) .item()
    syncs.

    Returns (n_emit, pending_correction):
      n_emit:              [B] long, in [1, K] -- accepted count this window
      pending_correction:  [B] long -- slot-0 draft token for the NEXT window (the
                           target's own sample at the rejection position if n_emit < K,
                           else a fresh target sample from the last verify slot)
    """
    if temperature > 0.0:
        assert u_window is not None and u_fallback is not None, (
            "temperature > 0 requires u_window and u_fallback (position-indexed draws)")

    B = verify_logits.shape[0]
    device = verify_logits.device

    if K == 1:
        n_emit = torch.ones(B, dtype=torch.long, device=device)
        pending_correction = sample_token(verify_logits[:, 0, :], u_fallback, temperature)
        return n_emit, pending_correction

    pred = sample_token(verify_logits[:, :K - 1, :], u_window, temperature)  # [B, K-1]
    match = (pred == draft_toks[:, 1:K])                    # [B, K-1] bool
    cum = torch.cumprod(match.long(), dim=1)                # leading-run-of-True trick
    leading = cum.sum(dim=1)                                # [B], in [0, K-1]
    n_emit = 1 + leading                                    # [B], in [1, K]

    fully_accepted = leading == (K - 1)                     # [B] bool
    gather_idx = leading.clamp(max=K - 2)                   # safe index into pred's K-1 cols
    rejection_tok = pred.gather(1, gather_idx.unsqueeze(1)).squeeze(1)

    ll_idx = (n_emit - 1).clamp(max=K - 1)
    row_idx = torch.arange(B, device=device)
    fallback_tok = sample_token(verify_logits[row_idx, ll_idx, :], u_fallback, temperature)

    pending_correction = torch.where(fully_accepted, fallback_tok, rejection_tok)
    return n_emit, pending_correction

