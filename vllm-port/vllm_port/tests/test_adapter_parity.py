#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The split path is a drop-in for DiffSpecAdapterLayer.forward, in float64.

    PYTHONPATH=. python vllm_port/tests/test_adapter_parity.py

test_attention_split.py proves the LSE merge is exact on synthetic tensors. This test
is the one that matters for the port: it runs a REAL DiffSpecAdapterLayer -- its own
q/k/v/o projections, q_norm/k_norm, RoPE, o_proj, SwiGLU MLP and both residuals -- and
asserts the split attention produces the same LAYER OUTPUT as the eager dense-concat path.

If this passes, the vLLM model can compute adapter attention as
(PagedAttention over the target's cache) + (dense n_mask x n_mask block) + merge_lse,
and be the same function as the checkpoint was trained for.

COVERED, because each has its own way to be silently wrong:
  * n_rep = 1  (the shipped config: adapter_q_heads == num_key_value_heads)
  * n_rep > 1  (GQA grouping -- head j belongs to kv-group j // n_rep; getting the
                grouping convention wrong still runs and still trains)
  * ragged per-row spans [start_b, end_b), the case block tables handle in vLLM
  * a row whose span is EMPTY (start == end), which happens for a finished row and
    would produce NaN from softmax over an all-masked region if handled naively
"""

from __future__ import annotations

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from inference.dstreamer.modeling import DiffSpecAdapterLayer
from vllm_port.split_attention import (
    span_mask_from_bounds,
    split_adapter_attention,
)


def _eager_layer_output(layer, hidden, target_k, target_v, full_mask, pos_emb):
    """The reference: the shipped forward, unmodified."""
    return layer(hidden, target_k, target_v, full_mask, pos_emb)


def _split_layer_output(layer, hidden, target_k, target_v, span_mask, pos_emb):
    """The same layer, with the ONE attention replaced by the split+merge.

    Everything outside the attention is copied from modeling.py:283-341 verbatim so that
    any difference in the result is attributable to the attention alone.
    """
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    residual = hidden
    h = layer.input_layernorm(hidden)
    B, S, _ = h.shape
    shape = (B, S, -1, layer.head_dim)

    q = layer.q_norm(layer.q_proj(h).view(shape)).transpose(1, 2)
    k = layer.k_norm(layer.k_proj(h).view(shape)).transpose(1, 2)
    v = layer.v_proj(h).view(shape).transpose(1, 2)
    cos, sin = pos_emb
    q, k = apply_rotary_pos_emb(q, k, cos, sin)

    attn = split_adapter_attention(
        q, target_k, target_v, k, v, span_mask,
        scale=layer.scaling, n_rep=layer.n_rep, softmax_dtype=layer.softmax_dtype)
    attn = attn.transpose(1, 2).reshape(B, S, -1)

    h = residual + layer.o_proj(attn)
    residual = h
    h = layer.post_attention_layernorm(h)
    gate, up = layer.gate_up_proj(h).split(layer.mlp_rank, dim=-1)
    return residual + layer.down_proj(layer.act_fn(gate) * up)


def _run_case(name, n_q_heads, n_kv_heads, spans, B, L, N_MASK, H, HEAD_DIM,
              softmax_dtype=None, tol=1e-10):
    """softmax_dtype=None accumulates the softmax in float64, which is what makes a
    STRICT comparison possible. The shipped layer uses float32 (matching HF's
    eager_attention_forward), and modeling.py:243 already documents why that forbids
    bit-comparison: the float32 cast amplifies harmless float64 matmul-ORDERING
    differences into a full float32 ULP (~6e-8). The split necessarily reassociates the
    softmax denominator -- that is what a partition merge does -- so it lands exactly on
    that ULP. Both regimes are checked below, each at its own honest tolerance.
    """
    torch.manual_seed(0)
    cfg = Qwen3Config(
        hidden_size=H, num_attention_heads=n_q_heads, num_key_value_heads=n_kv_heads,
        head_dim=HEAD_DIM, intermediate_size=2 * H, num_hidden_layers=4,
        vocab_size=128, rms_norm_eps=1e-6,
    )
    cfg.adapter_q_heads = n_q_heads
    cfg.adapter_mlp_rank = 32
    layer = DiffSpecAdapterLayer(cfg, target_layer_idx=0).double().eval()
    layer.softmax_dtype = softmax_dtype

    hidden = torch.randn(B, N_MASK, H, dtype=torch.float64)
    target_k = torch.randn(B, n_kv_heads, L, HEAD_DIM, dtype=torch.float64)
    target_v = torch.randn(B, n_kv_heads, L, HEAD_DIM, dtype=torch.float64)

    start = torch.tensor([s for s, _ in spans])
    end = torch.tensor([e for _, e in spans])
    span_mask = span_mask_from_bounds(start, end, N_MASK, L, torch.float64)
    own = torch.zeros(B, 1, N_MASK, N_MASK, dtype=torch.float64)
    full_mask = torch.cat([span_mask, own], dim=-1)

    # RoPE tables for the mask tokens' own absolute positions
    pos = torch.arange(N_MASK, dtype=torch.float64).unsqueeze(0).expand(B, N_MASK)
    inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
    ang = pos.unsqueeze(-1) * inv
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()

    with torch.no_grad():
        ref = _eager_layer_output(layer, hidden, target_k, target_v, full_mask, (cos, sin))
        got = _split_layer_output(layer, hidden, target_k, target_v, span_mask, (cos, sin))

    err = (got - ref).abs().max().item()
    nan = bool(got.isnan().any())
    sd = "fp64" if softmax_dtype is None else "fp32"
    print(f"  {name:<40} softmax={sd}  n_rep={layer.n_rep}  err {err:.3e}"
          + ("  *** NaN ***" if nan else ""))
    assert not nan, f"{name}: split path produced NaN"
    assert err < tol, f"{name}: split diverges from eager by {err:.3e} (tol {tol:.1e})"
    return ref, got, layer, hidden, target_k, target_v, span_mask, (cos, sin)


def main() -> int:
    B, L, N_MASK, H, HD = 3, 24, 4, 64, 16
    print("float64 parity, real DiffSpecAdapterLayer (projections, norms, RoPE, MLP):")

    ragged = [(0, L), (3, L - 5), (7, L - 2)]
    print("\n  STRICT (softmax in float64) -- the split must be exact:")
    _run_case("n_rep=1 (shipped: q_heads==kv_heads)", 4, 4, ragged, B, L, N_MASK, H, HD)
    packed = _run_case("n_rep=2 (GQA grouping)", 8, 4, ragged, B, L, N_MASK, H, HD)
    _run_case("empty span on one row", 4, 4,
              [(0, L), (5, 5), (7, L - 2)], B, L, N_MASK, H, HD)

    # The SHIPPED layer accumulates the softmax in float32. The split reassociates the
    # denominator, so it differs by ~1 float32 ULP (~6e-8) -- documented at
    # modeling.py:243 as inherent, not a defect. Bound it explicitly rather than
    # loosening the strict test.
    print("\n  PRODUCTION (softmax in float32) -- bounded by one fp32 ULP:")
    for nm, nq, nkv in (("n_rep=1", 4, 4), ("n_rep=2", 8, 4)):
        _run_case(nm, nq, nkv, ragged, B, L, N_MASK, H, HD,
                  softmax_dtype=torch.float32, tol=1e-6)

    # ---- fault injection: the parity check must be able to fail -----------------------
    print("\n  fault injection (each must be CAUGHT):")
    ref, got, layer, hidden, tk, tv, sm, pe = packed
    caught = 0
    with torch.no_grad():
        # wrong GQA grouping: interleave heads instead of group-major
        bad_layer = layer
        saved = bad_layer.n_rep
        bad_layer.n_rep = 1                     # under-replicate -> shape/grouping wrong
        try:
            bad = _split_layer_output(bad_layer, hidden, tk, tv, sm, pe)
            d = (bad - ref).abs().max().item()
            print(f"    n_rep forced to 1                -> err {d:.3e}  "
                  f"{'CAUGHT' if d > 1e-10 else '*** NOT CAUGHT ***'}")
            caught += d > 1e-10
        except RuntimeError as e:
            print(f"    n_rep forced to 1                -> CAUGHT (raised {type(e).__name__})")
            caught += 1
        bad_layer.n_rep = saved

        # a span mask that ignores start_b (attends to other rows' KV)
        bad_sm = torch.zeros_like(sm)
        bad = _split_layer_output(layer, hidden, tk, tv, bad_sm, pe)
        d = (bad - ref).abs().max().item()
        print(f"    span mask replaced with all-live -> err {d:.3e}  "
              f"{'CAUGHT' if d > 1e-10 else '*** NOT CAUGHT ***'}")
        caught += d > 1e-10

    assert caught == 2, f"only {caught}/2 faults caught; the parity test is weak"
    print("\n  OK: 3/3 configs match eager in float64; 2/2 injected faults caught.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
