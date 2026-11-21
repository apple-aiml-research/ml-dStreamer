#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Bit-faithful simulation of vLLM's quantized KV cache, for training against it.

    from vllm_port.kv_quant import quantize_kv_like_vllm

    k = quantize_kv_like_vllm(k, "fp8_e4m3")      # scale defaults to 1.0
    v = quantize_kv_like_vllm(v, "fp8_e4m3")

WHY THIS FILE EXISTS
dStreamer's adapter cross-attends into the TARGET's KV cache -- that is its only channel
for target information. If vLLM serves with --kv-cache-dtype fp8_e4m3, the adapter reads
quantized K/V, while it was trained on bf16 K/V. That is a train/test distribution shift,
not merely added noise, and it costs acceptance (never correctness -- the verify path is
pure base model). Training the adapter on quantized KV removes the shift.

DFlash does not have this exposure: it reads target HIDDEN STATES and projects its own
K/V, and hidden states are never quantized. So this is specific to our design.

THE SCHEME, traced in the vLLM tree (not inferred)
  csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh:238
      fp8 = __nv_cvt_float_to_fp8(bf16_val / scale, __NV_SATFINITE, E4M3)
  vllm/model_executor/layers/quantization/kv_cache.py:107
      if no k_scale/v_scale in the checkpoint (both < 0)  ->  scale = 1.0
  vllm/model_executor/layers/quantization/kv_cache.py:124
      "Only support per-tensor scaling factor for fp8 KV cache"  -> one scalar per
      layer per tensor; NOT per-head, NOT per-token

So for a stock Qwen3-4B, which carries no KV scales, the scale is EXACTLY 1.0 and the
whole scheme reduces to a per-element round to the e4m3 grid.

TWO THINGS THAT SILENTLY DIVERGE FROM vLLM IF YOU SKIP THEM
  1. CLAMP FIRST. __NV_SATFINITE saturates to +/-448. torch's .to(float8_e4m3fn) can
     return NaN above 448 instead, depending on the torch release. Without the clamp,
     training could see NaNs where vLLM sees 448.
  2. Quantize AFTER RoPE and AFTER k_norm. vLLM writes to the cache at the end of the
     attention layer, so what lands in the cache -- and therefore what our adapter reads
     -- is post-norm, post-rotation. Quantizing the pre-RoPE K trains against a tensor
     that never exists at inference.
"""

from __future__ import annotations

import torch

# Per-tensor scale is 1.0 for any checkpoint without calibrated KV scales, which is the
# case for stock Qwen3. Pass an explicit scale only if you are serving a checkpoint that
# ships k_scale/v_scale.
_FP8_DTYPES = {
    "fp8": torch.float8_e4m3fn,          # vLLM's "fp8" alias resolves to e4m3
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


def quantize_kv_like_vllm(
    x: torch.Tensor,
    kv_cache_dtype: str = "fp8_e4m3",
    scale: float = 1.0,
) -> torch.Tensor:
    """Round x through vLLM's KV cache grid and back, preserving dtype and shape.

    Returns x unchanged for the unquantized dtypes ("auto"/bf16/fp16), so this can sit
    unconditionally in a training forward.

    Call this on K and V SEPARATELY, after k_norm and after RoPE -- that is the point in
    the layer where vLLM writes the cache.
    """
    if kv_cache_dtype in ("auto", "bfloat16", "float16", "half", None):
        return x
    if kv_cache_dtype not in _FP8_DTYPES:
        raise NotImplementedError(
            f"kv_cache_dtype {kv_cache_dtype!r} is not simulated here. Supported: "
            f"{sorted(_FP8_DTYPES)} plus the pass-through dtypes. Note that vLLM's "
            f"'*_per_token_head' variants compute scales DYNAMICALLY per (token, head) "
            f"in the kernel and are a different scheme -- see kv_cache.py:82."
        )
    fp8 = _FP8_DTYPES[kv_cache_dtype]
    fmax = torch.finfo(fp8).max
    orig = x.dtype
    # clamp BEFORE the cast: __NV_SATFINITE saturates, torch's cast may NaN.
    q = (x.float() / scale).clamp(-fmax, fmax).to(fp8)
    return (q.float() * scale).to(orig)


def kv_quant_error(x: torch.Tensor, kv_cache_dtype: str = "fp8_e4m3",
                   scale: float = 1.0) -> dict:
    """Relative error this quantization introduces on x -- to report, not to guess at."""
    xq = quantize_kv_like_vllm(x, kv_cache_dtype, scale)
    d = (xq.float() - x.float()).abs()
    denom = x.float().abs().clamp_min(1e-12)
    rel = d / denom
    return {
        "dtype": kv_cache_dtype,
        "abs_max_input": float(x.float().abs().max()),
        "clipped_frac": float((x.float().abs() > torch.finfo(
            _FP8_DTYPES[kv_cache_dtype]).max * scale).float().mean()),
        "rel_err_mean": float(rel.mean()),
        "rel_err_p99": float(rel.flatten().quantile(0.99)),
        "rel_err_max": float(rel.max()),
    }
