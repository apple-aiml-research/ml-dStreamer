#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Attention and mask primitives for speculative streaming.

DiffSpecQwen3Attention takes a pre-built 4-D mask (every row owns its own span of the
shared KV buffer, so the mask cannot be derived from a padding vector), plus the
_create_4d_causal_mask and GradientCheckpointingLayer helpers modeling.py uses.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn

from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RMSNorm,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

try:
    from transformers.models.qwen3.modeling_qwen3 import GradientCheckpointingLayer
except ImportError:
    # transformers 4.51.0 (the pinned version) does NOT export this, so this fallback is
    # the live path, not a safety net -- decoder layers subclass a bare nn.Module and
    # gradient checkpointing is a no-op. On a newer transformers the real class binds
    # instead and the base class genuinely changes.
    class GradientCheckpointingLayer(nn.Module):  # type: ignore[misc]
        pass


def _create_4d_causal_mask(
    batch_size: int,
    query_size: int,
    past_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    total = past_len + query_size
    row = torch.arange(query_size, device=device)
    col = torch.arange(total,       device=device)
    causal = col.unsqueeze(0) <= (row + past_len).unsqueeze(1)
    neg_inf = torch.finfo(dtype).min
    mask = torch.where(causal,
                       torch.zeros(1, dtype=dtype, device=device),
                       torch.full((1,), neg_inf, dtype=dtype, device=device))
    return mask.unsqueeze(0).unsqueeze(1).expand(batch_size, 1, -1, -1)


class DiffSpecQwen3Attention(nn.Module):
    """Qwen3 multi-head attention that accepts a pre-built 4-D additive mask.

    The stock HF Qwen3Attention builds its own
    causal mask; speculative streaming needs to supply an arbitrary per-row one (verify
    spans, adapter windows, left-pad holes), so it cannot be used directly.

    NOTE ON EXACTNESS: this class and HF's Qwen3Attention are two correct implementations
    of the same math, and they are bit-identical in fp64 but can disagree on bf16 argmaxes
    at near-ties. Comparing an AR baseline built on HF's class against dStreamer built on
    this one produces phantom "divergences" even at K=1, where no speculation happens at all.
    Any losslessness comparison must run BOTH paths through this class.

    q_proj/k_proj/v_proj all take the same input (hidden_states) and ARE
    fusable in principle, but that would change the base Qwen3 architecture's
    own weights and require remapping every vanilla HF Qwen3 checkpoint on
    load, so they stay separate.
    """

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        layer_types = getattr(config, "layer_types", None)
        self.sliding_window = (
            config.sliding_window
            if layer_types is not None and layer_types[layer_idx] == "sliding_attention"
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states   = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            if use_cache:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )
            else:
                if hasattr(past_key_values, 'key_cache'):
                    if self.layer_idx < len(past_key_values.key_cache):
                        key_states   = torch.cat([past_key_values.key_cache[self.layer_idx],   key_states],   dim=2)
                        value_states = torch.cat([past_key_values.value_cache[self.layer_idx], value_states], dim=2)
                elif self.layer_idx < len(past_key_values):
                    k_c, v_c = past_key_values[self.layer_idx]
                    key_states   = torch.cat([k_c, key_states],   dim=2)
                    value_states = torch.cat([v_c, value_states], dim=2)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        if self.config._attn_implementation == "flex_attention":
            # Not supported: no entry point in this package exposes flex (all offer
            # eager/sdpa/flash_attention_2 only), and flex builds its own block mask --
            # which is incompatible with the explicit per-row 4-D masks the whole
            # dStreamer scheme is built on.
            raise NotImplementedError(
                "flex_attention is not supported by the speculative-streaming attention "
                "path; use sdpa or eager (dStreamer relies on explicit 4-D additive masks)")

        attn_output, attn_weights = attention_interface(
            self,
            query_states, key_states, value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

