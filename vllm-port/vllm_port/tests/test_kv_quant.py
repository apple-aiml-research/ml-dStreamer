#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""vLLM's fp8 KV-cache quantization, simulated exactly, plus its effect on the adapter.

    PYTHONPATH=. python vllm_port/tests/test_kv_quant.py

dStreamer's adapter reads the TARGET's KV cache -- that is its only channel for target
information -- so serving with --kv-cache-dtype fp8_e4m3 feeds it quantized K/V while it
was trained on bf16. DFlash has no such exposure: it reads hidden states and projects its
own K/V, and hidden states are never quantized.

This test pins the scheme (traced in the vLLM tree, not inferred) and measures what the
quantization does to the adapter's OUTPUT, which is the quantity that turns into lost
acceptance.
"""

from __future__ import annotations

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from inference.dstreamer.modeling import DiffSpecAdapterLayer
from vllm_port.kv_quant import kv_quant_error, quantize_kv_like_vllm


def main() -> int:
    torch.manual_seed(0)
    f8 = torch.float8_e4m3fn
    fmax = torch.finfo(f8).max

    # ---- 1. the scheme itself --------------------------------------------------------
    print("vLLM scheme (csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh:238):")
    print("    fp8 = __nv_cvt_float_to_fp8(x / scale, __NV_SATFINITE, E4M3)")
    print("  scale: PER-TENSOR, = 1.0 when the checkpoint carries no k_scale/v_scale")
    print("         (kv_cache.py:107) -- true for stock Qwen3.\n")

    # SATFINITE saturates; torch's cast NaNs. If the clamp is dropped, training sees NaN.
    big = torch.tensor([1e4, -1e4, 449.0], dtype=torch.bfloat16)
    got = quantize_kv_like_vllm(big, "fp8_e4m3")
    print(f"  saturation: {big.tolist()} -> {got.tolist()}  (expect +/-{fmax})")
    assert not got.isnan().any(), "clamp missing: vLLM saturates, torch would NaN"
    assert got.abs().max().item() == fmax

    raw = (big.float() / 1.0).to(f8).float()
    # WHY THIS IS REPORTED AND NOT ASSERTED.
    # It is a claim about TORCH, not about this port: whether torch's cast NaNs or saturates
    # on overflow depends on the torch release. What this file guarantees (our clamp
    # reproduces vLLM's SATFINITE) is asserted above, and with `set -e` in run_tests.sh a
    # failing torch-behaviour canary would hide every test after it.
    #
    # The clamp STAYS regardless. vLLM's kernel specifies SATFINITE, so matching it is the
    # contract; inheriting the behaviour from whatever torch happens to do this release is
    # how a silent divergence gets introduced on an upgrade.
    if raw.isnan().any():
        print(f"  without the clamp torch gives  {raw.tolist()}  <- NaN, diverges from vLLM")
        print("  -> the clamp is LOAD-BEARING on this torch")
    else:
        print(f"  without the clamp torch gives  {raw.tolist()}  <- saturates, same as vLLM")
        print(f"  -> torch {torch.__version__} saturates too, so the clamp is belt-and-braces")
        print("     here rather than load-bearing. Keep it: SATFINITE is vLLM's contract,")
        print("     and matching torch's current behaviour by accident is not the same thing.")

    # pass-through dtypes must be exact identities, so this can sit in a training forward
    x = torch.randn(4, 8, dtype=torch.bfloat16)
    for dt in ("auto", "bfloat16", "float16", None):
        assert quantize_kv_like_vllm(x, dt) is x, f"{dt} is not a no-op"
    print(f"  pass-through dtypes are identities: auto/bfloat16/float16/None  OK")

    # idempotent: once on the grid, requantizing changes nothing
    q = quantize_kv_like_vllm(x, "fp8_e4m3")
    assert torch.equal(quantize_kv_like_vllm(q, "fp8_e4m3"), q), "not idempotent"
    print(f"  idempotent on-grid  OK\n")

    # ---- 2. error on realistic post-norm, post-RoPE K --------------------------------
    k = torch.randn(2, 8, 256, 128, dtype=torch.bfloat16)   # RMSNorm'd -> ~N(0,1)
    print("relative error on RMSNorm'd K (scale=1.0):")
    for dt in ("fp8_e4m3", "fp8_e5m2"):
        e = kv_quant_error(k, dt)
        print(f"  {dt:<9} mean {e['rel_err_mean']:.2%}  p99 {e['rel_err_p99']:.2%}  "
              f"clipped {e['clipped_frac']:.3%}")
    e4 = kv_quant_error(k, "fp8_e4m3")
    e5 = kv_quant_error(k, "fp8_e5m2")
    assert e4["rel_err_mean"] < e5["rel_err_mean"], (
        "e4m3 should beat e5m2 on RMSNorm'd K: the values need mantissa, not exponent "
        "range. If this flips, re-check which dtype to train against.")
    assert e4["clipped_frac"] == 0.0, "K is clipping at scale=1.0 -- revisit the scale"

    # ---- 3. what it does to the ADAPTER OUTPUT (the quantity that costs acceptance) ---
    H, HD, NKV, N_MASK, L, B = 128, 32, 4, 4, 64, 2
    cfg = Qwen3Config(hidden_size=H, num_attention_heads=NKV, num_key_value_heads=NKV,
                      head_dim=HD, intermediate_size=2 * H, num_hidden_layers=4,
                      vocab_size=128, rms_norm_eps=1e-6)
    cfg.adapter_q_heads, cfg.adapter_mlp_rank = NKV, 32
    layer = DiffSpecAdapterLayer(cfg, target_layer_idx=0).eval()

    hidden = torch.randn(B, N_MASK, H)
    tk = torch.randn(B, NKV, L, HD)
    tv = torch.randn(B, NKV, L, HD)
    mask = torch.zeros(B, 1, N_MASK, L + N_MASK)
    pos = torch.arange(N_MASK).unsqueeze(0).expand(B, N_MASK).float()
    inv = 1.0 / (10000 ** (torch.arange(0, HD, 2).float() / HD))
    ang = pos.unsqueeze(-1) * inv
    pe = (torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin())

    with torch.no_grad():
        ref = layer(hidden, tk, tv, mask, pe)
        qz = layer(hidden, quantize_kv_like_vllm(tk, "fp8_e4m3"),
                   quantize_kv_like_vllm(tv, "fp8_e4m3"), mask, pe)
    rel = ((qz - ref).abs() / ref.abs().clamp_min(1e-9))
    print(f"\nadapter OUTPUT shift from fp8 target KV:")
    print(f"  mean {rel.mean():.2%}  p99 {rel.flatten().quantile(0.99):.2%}")
    print(f"  (random weights, so this bounds the mechanism -- NOT a prediction of the")
    print(f"   acceptance drop on the trained adapter. That needs the real checkpoint.)")
    assert (qz - ref).abs().max() > 0, "quantization had no effect: it is not wired in"

    print("\n  OK: scheme pinned, saturation guarded, e4m3 preferred over e5m2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
