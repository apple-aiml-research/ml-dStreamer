#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The dStreamer v6 adapter in MLX (mirrors inference/dstreamer/modeling.py::DiffSpecAdapterLayer).

MASK tokens touch no target parameter: a short stack of adapter-owned layers reads the target only by
cross-attending its cached KV (adapter layer i reads target layer depth_map[i]). The cached keys are
already RoPE-rotated, so queries are rotated by the mask tokens' own positions and nothing else is.
At B=1 every cached column is live, so no attention mask is needed; a batch passes a boolean one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


def default_depth_map(n_adapter_layers: int, n_target_layers: int) -> list[int]:
    """Strided coverage of the target's depth (same rule as the torch model): adapter layer
    i reads target layer i * (n_target // n_adapter). 8 adapter / 36 target -> [0,4,...,28]."""
    if n_adapter_layers <= 0:
        return []
    stride = max(1, n_target_layers // n_adapter_layers)
    return [min(i * stride, n_target_layers - 1) for i in range(n_adapter_layers)]


@dataclass
class AdapterConfig:
    n_layers: int = 8
    q_heads: int = 8
    mlp_rank: int = 256
    depth_map: Optional[list[int]] = None   # None -> default_depth_map
    # facts of the target the adapter must agree with (see from_target)
    hidden_size: int = 2560
    kv_heads: int = 8
    head_dim: int = 128
    n_target_layers: int = 36
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0

    @classmethod
    def from_target(cls, target_args, n_layers=8, q_heads=8, mlp_rank=256, depth_map=None):
        """target_args: the mlx_lm ModelArgs of the loaded Qwen3 (model.args)."""
        return cls(
            n_layers=n_layers, q_heads=q_heads, mlp_rank=mlp_rank, depth_map=depth_map,
            hidden_size=target_args.hidden_size, kv_heads=target_args.num_key_value_heads,
            head_dim=target_args.head_dim, n_target_layers=target_args.num_hidden_layers,
            rms_norm_eps=target_args.rms_norm_eps, rope_theta=float(target_args.rope_theta))

    def resolved_depth_map(self) -> list[int]:
        dm = self.depth_map if self.depth_map is not None else default_depth_map(
            self.n_layers, self.n_target_layers)
        assert len(dm) == self.n_layers, f"depth_map {dm} length != n_layers {self.n_layers}"
        assert all(0 <= d < self.n_target_layers for d in dm), (
            f"depth_map {dm} out of range for {self.n_target_layers} target layers")
        return list(dm)


class AdapterLayer(nn.Module):
    """One adapter layer, MASK tokens only. Own q/k/v/o, q/k norms and SwiGLU MLP (rank r).

    n_kv_heads is FIXED by the target (the adapter consumes the target's KV layout
    directly); n_q_heads is free, and must be a multiple of n_kv_heads for GQA grouping.
    """

    def __init__(self, cfg: AdapterConfig, target_layer_idx: int):
        super().__init__()
        assert cfg.q_heads % cfg.kv_heads == 0, (
            f"adapter q_heads ({cfg.q_heads}) must be a multiple of the target's "
            f"kv heads ({cfg.kv_heads})")
        self.n_q_heads, self.n_kv_heads, self.head_dim = cfg.q_heads, cfg.kv_heads, cfg.head_dim
        self.mlp_rank = cfg.mlp_rank
        self.scale = cfg.head_dim ** -0.5
        self.target_layer_idx = target_layer_idx
        H = cfg.hidden_size

        self.q_proj = nn.Linear(H, cfg.q_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(H, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(H, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.q_heads * cfg.head_dim, H, bias=False)
        self.q_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.input_layernorm = nn.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(H, eps=cfg.rms_norm_eps)
        self.gate_up_proj = nn.Linear(H, 2 * cfg.mlp_rank, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_rank, H, bias=False)
        # split-half rotation, as HF Qwen3
        self.rope = nn.RoPE(cfg.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, h: mx.array, target_k: mx.array, target_v: mx.array,
                 offset, mask: Optional[mx.array] = None) -> mx.array:
        """h: [B,S,H] mask tokens. target_k/v: [B,Hkv,L,D] target cache at this layer's depth.
        offset: absolute position of mask slot 0 -- an int, or a [B] array when rows differ.
        mask: None at B=1 (every cached column is live); for a batch, a boolean [B,1,S,L+S]
        that hides each row's dead columns (rejected-slot holes, left padding)."""
        B, S, _ = h.shape
        x = self.input_layernorm(h)
        q = self.q_norm(self.q_proj(x).reshape(B, S, self.n_q_heads, -1)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        k_all = mx.concatenate([target_k, k], axis=2)
        v_all = mx.concatenate([target_v, v], axis=2)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        h = h + self.o_proj(out)

        x = self.post_attention_layernorm(h)
        gate, up = mx.split(self.gate_up_proj(x), [self.mlp_rank], axis=-1)
        return h + self.down_proj(nn.silu(gate) * up)


class AdapterStack(nn.Module):
    """adapter_layers + adapter_norm. Parameter names (after the leading `model.` is
    stripped from a torch checkpoint) are `layers.{i}.*` and `norm.weight`."""

    def __init__(self, cfg: AdapterConfig):
        super().__init__()
        self.cfg = cfg
        self.depth_map = cfg.resolved_depth_map()
        self.layers = [AdapterLayer(cfg, d) for d in self.depth_map]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(self, h: mx.array, kv_views: list, offset, mask: Optional[mx.array] = None) -> mx.array:
        """h: [B,S,H] embedded mask tokens. kv_views[li] = (k, v) live view of target layer
        li's cache. Returns the post-norm hidden [B,S,H]; the caller applies lm_head."""
        for layer in self.layers:
            k, v = kv_views[layer.target_layer_idx]
            h = layer(h, k, v, offset, mask)
        return self.norm(h)


# ── checkpoint I/O ───────────────────────────────────────────────────────────

_PREFIX = "model."


def _to_local_name(torch_key: str) -> str:
    """model.adapter_layers.3.q_proj.weight -> layers.3.q_proj.weight ;
    model.adapter_norm.weight -> norm.weight"""
    k = torch_key[len(_PREFIX):] if torch_key.startswith(_PREFIX) else torch_key
    if k.startswith("adapter_layers."):
        return "layers." + k[len("adapter_layers."):]
    if k.startswith("adapter_norm."):
        return "norm." + k[len("adapter_norm."):]
    raise KeyError(f"not an adapter key: {torch_key}")


def load_adapter_weights(adapter: AdapterStack, weights: dict, dtype=None) -> int:
    """Bind a {torch_key: array} dict into `adapter`. Strict: a missing or extra key is an
    architecture mismatch (n_layers / q_heads / mlp_rank) and must not leave a half-random adapter."""
    pairs = [(_to_local_name(k), v) for k, v in weights.items()]
    adapter.load_weights(pairs, strict=True)
    if dtype is not None:
        adapter.set_dtype(dtype)
    mx.eval(adapter.parameters())
    return len(pairs)


def load_adapter(path: str, cfg: AdapterConfig, dtype=None) -> AdapterStack:
    """Load `adapter.safetensors` (written by convert_adapter.py) into a fresh stack."""
    adapter = AdapterStack(cfg)
    n = load_adapter_weights(adapter, mx.load(path), dtype)
    print(f"[mlx_port] adapter: {n} tensors from {path}  depth_map={adapter.depth_map}",
          flush=True)
    return adapter
