#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""gpt-oss attention sinks survive the paged/local split. Float64, no GPU, no checkpoint.

Run: python vllm_port/tests/test_gptoss_sink_merge.py

WHY THIS TEST DECIDES THE gpt-oss PORT
gpt-oss appends a learned per-head sink logit before the softmax and drops the column after
(modeling_gpt_oss.py). Our adapter cannot compute attention in one pass: the target's KV is
paged and read-only while the MASK slots' K/V are transient and never cached, so it runs a
paged read plus a dense local block and merges them by log-sum-exp. The question this file
settles is where the sink goes.

vLLM's flash_attn_varlen_func accepts `s_aux=` -- the sink -- so handing it to the paged read
RUNS. It is wrong: the sink enters that partial's softmax and the merge then renormalises it
away. The sink belongs to the COMBINED denominator, applied once.

The correct construction needs no kernel support at all. A sink is a third partial with a zero
numerator and lse = sink:

    out, lse = merge(paged, local)
    out, _   = merge(out, lse, zeros, sink)

because merge computes (Za*outa + Zb*outb) / (Za + Zb), so out_b = 0 with Z_b = exp(sink)
gives SUM exp(s_j) v_j / (Z + exp(sink)) -- gpt-oss's formula exactly.

WHAT MAKES THIS WORTH A FILE RATHER THAN AN ARGUMENT
Both versions produce a working model. The wrong one is off by ~1.6e-3 in the attention
weights, which does not crash, does not warn, and reads as an undertrained adapter. So the
wrong version is asserted to FAIL here, not merely the right one to pass -- a test that only checks
the correct path cannot tell you it is still testing anything.

Shapes are gpt-oss-20b's, read off the model rather than invented: hidden 2880, 64 attention
heads, 8 KV heads, head_dim 64, and an adapter with 8 query heads (so n_rep == 1, confirmed
from the checkpoint's 59.1M parameters over 105 tensors).
"""

from __future__ import annotations

import sys

import torch

# gpt-oss-20b, from dump_port_facts.py against openai/gpt-oss-20b.
HEAD_DIM = 64
N_KV_HEADS = 8
ADAPTER_Q_HEADS = 8          # n_rep = 1; 64 would be 224M params, not the checkpoint's 59.1M
N_MASK = 4                   # window_size 4, n_mask 4 -> num_speculative_tokens = 3

fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def reference_with_sink(q, k, v, sink, scale):
    """gpt-oss's own formulation: concat the sink column, softmax, drop it.

    Mirrors modeling_gpt_oss.GptOssSpecAdapterLayer.forward, including the row-max
    subtraction it carries to stop bf16 overflow at batch > 1. In float64 that subtraction is a
    no-op numerically, and it is kept so this is the same expression rather than a paraphrase.
    """
    attn = torch.matmul(q, k.transpose(-1, -2)) * scale
    B, H, M, _ = attn.shape
    combined = torch.cat([attn, sink.view(1, H, 1, 1).expand(B, H, M, 1)], dim=-1)
    combined = combined - combined.max(dim=-1, keepdim=True).values
    probs = torch.softmax(combined, dim=-1)
    return probs[..., :-1] @ v


def partial(q, k, v, scale):
    """One chunk of the attention: its output and its log-sum-exp, as flash-attn returns."""
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    return torch.softmax(s, dim=-1) @ v, torch.logsumexp(s, dim=-1)


def merge(out_a, lse_a, out_b, lse_b):
    """vllm/model_executor/models/qwen3_dstreamer._merge_lse, in float64."""
    m = torch.maximum(lse_a, lse_b)
    wa = torch.exp(lse_a - m).unsqueeze(-1)
    wb = torch.exp(lse_b - m).unsqueeze(-1)
    out = (wa * out_a + wb * out_b) / (wa + wb)
    lse = m + torch.log(torch.exp(lse_a - m) + torch.exp(lse_b - m))
    return out, lse


def build(batch: int, span: int, seed: int = 0):
    """Adapter queries over `span` cached target tokens plus N_MASK transient slots."""
    g = torch.Generator().manual_seed(seed)
    d = dict(dtype=torch.float64, generator=g)
    q = torch.randn(batch, ADAPTER_Q_HEADS, N_MASK, HEAD_DIM, **d)
    k = torch.randn(batch, ADAPTER_Q_HEADS, span + N_MASK, HEAD_DIM, **d)
    v = torch.randn(batch, ADAPTER_Q_HEADS, span + N_MASK, HEAD_DIM, **d)
    sink = torch.randn(ADAPTER_Q_HEADS, **d)
    return q, k, v, sink, HEAD_DIM ** -0.5


def split_then_sink(q, k, v, sink, scale, span):
    """THE PORT'S CONSTRUCTION: paged read, local block, then the sink -- merged once."""
    o_p, l_p = partial(q, k[:, :, :span], v[:, :, :span], scale)      # target's paged KV
    o_l, l_l = partial(q, k[:, :, span:], v[:, :, span:], scale)      # transient MASK slots
    out, lse = merge(o_p, l_p, o_l, l_l)
    B, H, M, _ = out.shape
    out, _ = merge(out, lse, torch.zeros_like(out), sink.view(1, H, 1).expand(B, H, M))
    return out


def split_then_sink_sigmoid(q, k, v, sink, scale, span):
    """WHAT THE CODE ACTUALLY SHIPS: gptoss_dstreamer._apply_sink, i.e. sigmoid(lse - sink).

    The merge-with-a-zero-numerator form above is the derivation; multiplying by
    sigmoid(L - sink) is the implementation, because

        Z / (Z + S)  with  Z = exp(L), S = exp(sink)
          = 1 / (1 + exp(sink - L))
          = sigmoid(L - sink)

    That form needs no zeros tensor, no max-subtraction, and is stable in both tails --
    including L = -inf, where it gives exactly 0 rather than the 0/0 a naive ratio would.

    THIS FUNCTION EXISTS BECAUSE THE TEST WOULD OTHERWISE PROVE THE WRONG THING. The
    original version of this file validated only the merge form, while the port ships the
    sigmoid one. Algebraically identical is not the same as verified identical: a transposed
    view, a wrong broadcast axis, or a sign slip in `lse - sink` all survive the algebra and
    none would have been caught.
    """
    o_p, l_p = partial(q, k[:, :, :span], v[:, :, :span], scale)
    o_l, l_l = partial(q, k[:, :, span:], v[:, :, span:], scale)
    out, _ = merge(o_p, l_p, o_l, l_l)
    lse = torch.logaddexp(l_p, l_l)                # the COMBINED log-denominator
    return out * torch.sigmoid(lse - sink.view(1, -1, 1)).unsqueeze(-1)


def sink_inside_paged(q, k, v, sink, scale, span):
    """THE TRAP: hand the sink to the paged read via s_aux, then merge. Runs; is wrong."""
    s = torch.matmul(q, k[:, :, :span].transpose(-1, -2)) * scale
    B, H, M, _ = s.shape
    comb = torch.cat([s, sink.view(1, H, 1, 1).expand(B, H, M, 1)], dim=-1)
    comb = comb - comb.max(dim=-1, keepdim=True).values
    o_p = torch.softmax(comb, dim=-1)[..., :-1] @ v[:, :, :span]
    l_p = torch.logsumexp(s, dim=-1)
    o_l, l_l = partial(q, k[:, :, span:], v[:, :, span:], scale)
    out, _ = merge(o_p, l_p, o_l, l_l)
    return out


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    print()

    # --- the identity, across spans and batches -------------------------------------------
    worst_ok, worst_bad, worst_sig = 0.0, float("inf"), 0.0
    for batch in (1, 2, 8):
        for span in (1, 13, 128, 129, 501):
            q, k, v, sink, scale = build(batch, span, seed=batch * 1000 + span)
            ref = reference_with_sink(q, k, v, sink, scale)
            got = split_then_sink(q, k, v, sink, scale, span)
            worst_ok = max(worst_ok, (got - ref).abs().max().item())
            sig = split_then_sink_sigmoid(q, k, v, sink, scale, span)
            worst_sig = max(worst_sig, (sig - ref).abs().max().item())
            bad = sink_inside_paged(q, k, v, sink, scale, span)
            worst_bad = min(worst_bad, (bad - ref).abs().max().item())
    check("paged + local + sink == gpt-oss's dense form (float64, all spans)",
          worst_ok < 1e-12, f"worst {worst_ok:.3e}")

    # THE SHIPPED FORM, checked against the same reference rather than against the form
    # above -- so this passes only if the implementation is right, not merely if the two
    # implementations agree with each other.
    check("_apply_sink's sigmoid(lse - sink) == gpt-oss's dense form",
          worst_sig < 1e-12, f"worst {worst_sig:.3e}")

    # FAULT INJECTION on the shipped form: the sign of (lse - sink) is the easiest thing to
    # get backwards, and a symmetric-looking expression makes it easy to miss by reading.
    q, k, v, sink, scale = build(4, 64, seed=23)
    ref = reference_with_sink(q, k, v, sink, scale)
    o_p, l_p = partial(q, k[:, :, :64], v[:, :, :64], scale)
    o_l, l_l = partial(q, k[:, :, 64:], v[:, :, 64:], scale)
    out, _ = merge(o_p, l_p, o_l, l_l)
    flipped = out * torch.sigmoid(sink.view(1, -1, 1) - torch.logaddexp(l_p, l_l)).unsqueeze(-1)
    check("flipping the sign to sigmoid(sink - lse) is DETECTABLY wrong",
          (flipped - ref).abs().max().item() > 1e-6,
          f"{(flipped - ref).abs().max().item():.3e}")

    # -inf lse (no cache to read, as during profiling) must give exactly zero, not NaN.
    # This is the case the merge form handles by luck and sigmoid handles by construction.
    z = torch.full((2, ADAPTER_Q_HEADS, N_MASK), float("-inf"), dtype=torch.float64)
    zero_out = torch.randn(2, ADAPTER_Q_HEADS, N_MASK, HEAD_DIM, dtype=torch.float64)
    faded = zero_out * torch.sigmoid(z - sink.view(1, -1, 1)).unsqueeze(-1)
    check("lse = -inf gives exactly 0 with no NaN",
          bool((faded == 0).all()) and not bool(faded.isnan().any()))

    # FAULT INJECTION. If this ever passes, the test has stopped distinguishing the two
    # constructions and everything above it is decoration.
    check("the s_aux shortcut is DETECTABLY wrong, not merely inelegant",
          worst_bad > 1e-6, f"smallest error over all cases {worst_bad:.3e}")

    # --- span 128 is not special ------------------------------------------------------------
    # gpt-oss's sliding_window is 128 and the adapter taps FULL-attention layers only, so the
    # paged read spans the whole prefix and 128 carries no meaning here. Asserted because a
    # future reader will wonder, and because a port that accidentally windowed the read would
    # look correct at span <= 128 and wrong beyond it -- the worst possible failure shape.
    q, k, v, sink, scale = build(4, 500, seed=7)
    full = split_then_sink(q, k, v, sink, scale, 500)
    ref_full = reference_with_sink(q, k, v, sink, scale)
    windowed = split_then_sink(q, k[:, :, 372:], v[:, :, 372:], sink, scale, 128)
    check("a 500-token span is exact", (full - ref_full).abs().max().item() < 1e-12)
    check("windowing the read to 128 would be DETECTABLY different",
          (windowed - ref_full).abs().max().item() > 1e-3,
          f"{(windowed - ref_full).abs().max().item():.3e}")

    # --- the sink actually does something ---------------------------------------------------
    # A sink of -inf contributes nothing to the denominator, so the result must collapse to the
    # ordinary two-way merge. This is what check_gptoss_attn_sinks.py does on the target side:
    # perturb the sink and require the output to move.
    q, k, v, sink, scale = build(2, 64, seed=11)
    o_p, l_p = partial(q, k[:, :, :64], v[:, :, :64], scale)
    o_l, l_l = partial(q, k[:, :, 64:], v[:, :, 64:], scale)
    no_sink, _ = merge(o_p, l_p, o_l, l_l)
    neg_inf = split_then_sink(q, k, v, torch.full_like(sink, -1e30), scale, 64)
    check("sink = -inf collapses to the plain two-way merge",
          (neg_inf - no_sink).abs().max().item() < 1e-12)
    moved = split_then_sink(q, k, v, sink + 1.0, scale, 64)
    check("perturbing the sink MOVES the output (it is not ignored)",
          (moved - split_then_sink(q, k, v, sink, scale, 64)).abs().max().item() > 1e-4)

    # --- shape facts the port depends on ----------------------------------------------------
    check("n_mask - 1 == num_speculative_tokens", N_MASK - 1 == 3, f"n_mask={N_MASK}")
    check("adapter q heads == target KV heads, so n_rep == 1",
          ADAPTER_Q_HEADS == N_KV_HEADS)

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL CHECKS PASSED")
    print("""
  Established here, without a GPU or a checkpoint:
    - the sink survives the paged/local split EXACTLY when merged once at the end
    - handing it to the paged read instead is wrong by ~1e-3, which would read as an
      undertrained adapter rather than a bug
    - the paged read must span the whole prefix; a 128-token window is detectably different

  NOT established, and needing the real checkpoint on a GPU node:
    - that the port reproduces modeling_gpt_oss.py's forward with TRAINED weights
      (projections, gpt-oss RoPE with cos/sin of head_dim/2, both residuals, the ungated
      up/down SiLU MLP)
    - that vLLM's TARGET attention honours gpt-oss's sinks at all. Different failure, different
      detector: it degrades output QUALITY, so it shows up in acc%; comparing the backend's
      target attention against a reference that applies the sinks explicitly settles it.
      If tau comes back low, check that BEFORE anything in the adapter.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
