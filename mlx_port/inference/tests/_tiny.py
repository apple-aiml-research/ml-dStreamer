#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""A tiny random Qwen3 + adapter built twice with identical weights, on the torch reference
(inference.dstreamer.DiffSpecQwen3ForCausalLM) and on the MLX port, so they can be compared numerically.
Weights are drawn wide enough that logits have real gaps; HF's default init (std 0.02) gives a nearly
flat distribution whose argmax is decided by floating-point noise."""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.qwen3 import Model, ModelArgs

from mlx_port.inference.adapter import AdapterConfig, AdapterStack, load_adapter_weights

# tiny but structurally faithful: GQA (4 q / 2 kv), head_dim != hidden/heads is fine
HIDDEN, LAYERS, HEADS, KV_HEADS, HEAD_DIM = 64, 8, 4, 2, 16
INTER, VOCAB, ROPE_THETA, EPS = 128, 256, 10000.0, 1e-6
N_ADAPTER, ADAPTER_Q_HEADS, ADAPTER_RANK = 4, 4, 32
MASK_ID = VOCAB - 1


def mlx_args() -> ModelArgs:
    return ModelArgs(
        model_type="qwen3", hidden_size=HIDDEN, num_hidden_layers=LAYERS,
        intermediate_size=INTER, num_attention_heads=HEADS, rms_norm_eps=EPS,
        vocab_size=VOCAB, num_key_value_heads=KV_HEADS, max_position_embeddings=2048,
        rope_theta=ROPE_THETA, head_dim=HEAD_DIM, tie_word_embeddings=False)


def adapter_cfg() -> AdapterConfig:
    return AdapterConfig.from_target(mlx_args(), n_layers=N_ADAPTER,
                                     q_heads=ADAPTER_Q_HEADS, mlp_rank=ADAPTER_RANK)


def build_torch(seed: int = 0, w_std: float = 0.15):
    """Randomised torch DiffSpecQwen3ForCausalLM (fp32, eval)."""
    import torch
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER,
        num_hidden_layers=LAYERS, num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM, rope_theta=ROPE_THETA, rms_norm_eps=EPS,
        max_position_embeddings=2048, tie_word_embeddings=False, attention_bias=False)
    cfg.n_adapter_layers = N_ADAPTER
    cfg.adapter_depth_map = None
    cfg.adapter_mlp_rank = ADAPTER_RANK
    cfg.adapter_q_heads = ADAPTER_Q_HEADS
    torch.manual_seed(seed)
    model = DiffSpecQwen3ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 1:                       # norm scales: near 1 but not exactly
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(w_std * torch.randn_like(p))
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _np(t):
    return t.detach().float().numpy()


def torch_adapter_sd(tmodel) -> dict:
    """{torch_key: mx.array} for the adapter tensors only (the checkpoint layout)."""
    return {k: mx.array(_np(v)) for k, v in tmodel.state_dict().items()
            if ".adapter_layers." in k or k.startswith("model.adapter_norm")}


def build_mlx_from_torch(tmodel):
    """(target Model, AdapterStack) in MLX carrying exactly tmodel's weights."""
    sd = tmodel.state_dict()
    target = Model(mlx_args())
    pairs = [(k, mx.array(_np(v))) for k, v in sd.items()
             if ".adapter_layers." not in k and not k.startswith("model.adapter_norm")]
    target.load_weights(pairs, strict=True)
    adapter = AdapterStack(adapter_cfg())
    load_adapter_weights(adapter, torch_adapter_sd(tmodel))
    mx.eval(target.parameters(), adapter.parameters())
    return target, adapter


def build_mlx_random(seed: int = 0, w_std: float = 0.15):
    """MLX-only random (target, adapter) -- no torch needed."""
    mx.random.seed(seed)
    target, adapter = Model(mlx_args()), AdapterStack(adapter_cfg())
    for m in (target, adapter):
        m.update(_randomise(m.parameters(), w_std))
    mx.eval(target.parameters(), adapter.parameters())
    return target, adapter


def _randomise(tree, w_std):
    if isinstance(tree, dict):
        return {k: _randomise(v, w_std) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_randomise(v, w_std) for v in tree]
    if tree.ndim == 1:
        return 1.0 + 0.1 * mx.random.normal(tree.shape)
    return w_std * mx.random.normal(tree.shape)


# ── GRU head fixtures ────────────────────────────────────────────────────────

GRU_HIDDEN = 48


def build_torch_head(tmodel, feedback="token", gru_hidden=GRU_HIDDEN, seed=0, w_std=0.3):
    """torch GRUSpecHead over `tmodel` with RANDOM cell AND to_logit (training zero-inits to_logit,
    which would make every test an identity test)."""
    import torch
    from inference.dstreamer.arhead import GRUSpecHead
    torch.manual_seed(seed)
    head = GRUSpecHead(tmodel, gru_hidden=gru_hidden, feedback=feedback).float().eval()
    with torch.no_grad():
        for p in head.trainable_parameters():
            p.copy_(w_std * torch.randn_like(p))
    return head


def head_tensors(thead) -> dict:
    """Flattened torch head tensors as head.pt stores them, as float32 mx arrays (local names)."""
    from mlx_port.inference.arhead import to_local_keys
    flat = {f"cell.{k}": v for k, v in thead.cell.state_dict().items()}
    flat.update({f"to_logit.{k}": v for k, v in thead.to_logit.state_dict().items()})
    return {k: mx.array(_np(v)) for k, v in to_local_keys(flat).items()}


def build_mlx_head(thead):
    """MLX GRUSpecHead carrying the torch head's exact weights."""
    from mlx_port.inference.arhead import GRUSpecHead
    h = GRUSpecHead(HIDDEN, thead.gru_hidden, thead.feedback)
    h.load_weights(list(head_tensors(thead).items()), strict=True)
    mx.eval(h.parameters())
    return h


def build_mlx_head_random(hidden, gru_hidden, feedback="token", seed=0, w_std=0.3):
    from mlx_port.inference.arhead import GRUSpecHead
    mx.random.seed(seed)
    h = GRUSpecHead(hidden, gru_hidden, feedback)
    h.update(_randomise(h.parameters(), w_std))
    mx.eval(h.parameters())
    return h
