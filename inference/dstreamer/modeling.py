#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""DiffSpecQwen3 -- speculative-streaming adapter that keeps MASK tokens off the target.

THE PROBLEM THIS SOLVES
Running the adapter's MASK tokens through the full target stack makes every mask token pay
for the target's attention projections (q/k/v/o, BASE params) at every target layer. Those
projections dominate the per-mask-token cost; the adapter's own MLP and attention adapters
are small next to them. Routing mask tokens away from the base MLP alone does not help,
because the base attention projections remain.

THE ARCHITECTURE
MASK tokens never touch a target parameter. They run through a SHORT stack of
adapter-owned layers (default 8) with their own q/k/v/o/MLP, and receive target-model
information ONLY by cross-attending to the target's already-computed KV cache at strided
depths:

    adapter layer 0 -> reads target layer  0 KV
    adapter layer 1 -> reads target layer  4 KV
    adapter layer 2 -> reads target layer  8 KV        (depth_map, configurable)
    ...

Mask-token compute then scales with the short adapter stack instead of the full target.

TWO STRUCTURAL CONSEQUENCES, both intentional
  1. TWO PASSES per window, not one fused pass. Adapter layer i needs target layer
     depth_map[i]'s KV for the CURRENT verify tokens, so the target pass must finish
     first. The adapter pass is a small fraction of the work, so sequential is cheap; interleaving would
     keep it to one pass but is far harder to capture in a cudagraph.
  2. KV writes drop from n_new (16) to K (4) slots per window -- mask tokens write nothing
     to the target cache.

THE LOSSLESSNESS INVARIANT -- the reason any of this is safe
The VERIFY path is pure base model, untouched by anything adapter-related. So this model's
verify logits are bit-exact with vanilla Qwen3ForCausalLM on the same tokens and cache
state, and losslessness is STRUCTURAL rather than empirical: the adapter can only propose,
never alter what the target would have produced. tests/test_verify_is_pure_base.py asserts
the bit-exactness in fp64; verify_exactness.py confirms the end-to-end consequence on real
weights.

CHECKPOINTS: the adapter parameter set is specific to this architecture (adapter-owned
q/k/v/o/MLP over n_adapter_layers). Adapters trained against other speculative-streaming
variants are not loadable; the target weights are stock Qwen3 and load normally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.utils import ModelOutput

from inference.dstreamer.attention import (
    DiffSpecQwen3Attention,
    GradientCheckpointingLayer,
    _create_4d_causal_mask,
)


# ── output dataclass ─────────────────────────────────────────────────────────

@dataclass
class DiffSpecCausalLMOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    spec_logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


def _probe_sdpa_gqa() -> bool:
    """Feature-probe enable_gqa by CALLING sdpa (signature introspection fails
    on the C builtin). Runs once at import; trivially cheap."""
    try:
        q = torch.zeros(1, 2, 1, 8)
        k = torch.zeros(1, 1, 2, 8)
        v = torch.zeros(1, 1, 2, 8)
        F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return True
    except Exception:
        return False


_SDPA_HAS_GQA = _probe_sdpa_gqa()


def default_depth_map(n_adapter_layers: int, n_target_layers: int) -> list[int]:
    """Strided coverage across the target's depth: adapter layer i reads
    target layer i * (n_target // n_adapter). For 4 adapter / 36 target ->
    [0, 9, 18, 27]. Configurable via config.adapter_depth_map so
    deep-skewed alternatives (e.g. [18, 27, 32, 35] -- deeper layers carry
    more next-token-predictive signal) are a one-flag ablation.
    """
    if n_adapter_layers <= 0:
        return []
    stride = max(1, n_target_layers // n_adapter_layers)
    return [min(i * stride, n_target_layers - 1) for i in range(n_adapter_layers)]


# ── target-side layer: a plain Qwen3 layer that accepts a prebuilt 4D mask ──

class DiffSpecQwen3TargetLayer(GradientCheckpointingLayer):
    """Vanilla Qwen3 decoder layer -- NO adapter of any kind.

    Exists (rather than reusing HF's Qwen3DecoderLayer directly) only because
    we pass an explicit prebuilt 4-D attention mask, which
    DiffSpecQwen3Attention honors as-is while HF's own layer may rebuild it.
    Parameter names match vanilla Qwen3 exactly, so base checkpoints load
    without remapping. Verify tokens see nothing but this -- that is what
    makes the losslessness invariant hold structurally.
    """

    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.self_attn = DiffSpecQwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = (
            config.layer_types[layer_idx] if getattr(config, "layer_types", None) is not None
            else "full_attention"
        )

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, cache_position=None,
                position_embeddings=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


# ── adapter-side layer: own params, cross-attends into target KV ─────────────

class DiffSpecAdapterLayer(nn.Module):
    """One adapter layer, operating on MASK tokens only.

    Fully self-contained: own q/k/v/o projections, own q/k norms, own SwiGLU
    MLP (rank adapter_mlp_rank). Reads target-model information ONLY through
    `target_k`/`target_v` -- the target's KV cache at layer
    self.target_layer_idx, which the caller supplies. No target parameter is
    ever touched here.

    Attention is over [target KV | this window's mask KV]:
      - target KV columns cover the live past AND this window's verify tokens
        (verify writes its KV at every target layer before the adapter runs),
        which is how a mask token still sees its branch's verify prefix.
      - mask KV columns give intra-branch coordination between the Ks spec
        slots of the same branch.
    The caller's mask enforces the branch topology over both regions.

    target_k/target_v arrive ALREADY RoPE-rotated (rotation is applied at KV
    write time inside the target pass), so this layer's queries are rotated
    with the mask tokens' own absolute positions and are directly comparable
    -- no re-rotation of the target KV.
    """

    def __init__(self, config: Qwen3Config, target_layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        # n_kv_heads is FIXED by the target: the adapter cross-attends directly
        # into the target's KV cache, so it must consume exactly the target's
        # kv-head layout. n_q_heads, however, is free -- fewer query heads
        # shrinks q_proj/o_proj (the two largest matmuls here) proportionally,
        # and setting it equal to n_kv_heads makes n_rep = 1, removing the GQA
        # expansion entirely. An adapter layer is far from FLOP-bound, so
        # attention-side width is the knob more likely to matter than
        # adapter_mlp_rank.
        self.n_kv_heads = config.num_key_value_heads
        self.n_q_heads = getattr(config, "adapter_q_heads", None) or config.num_attention_heads
        assert self.n_q_heads % self.n_kv_heads == 0, (
            f"adapter_q_heads ({self.n_q_heads}) must be a multiple of the target's "
            f"num_key_value_heads ({self.n_kv_heads}) for GQA grouping"
        )
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.scaling = self.head_dim ** -0.5
        self.target_layer_idx = target_layer_idx

        self.q_proj = nn.Linear(self.hidden_size, self.n_q_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.n_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.n_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.n_q_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.input_layernorm = Qwen3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        rank = getattr(config, "adapter_mlp_rank", 1024)
        self.mlp_rank = rank
        self.gate_up_proj = nn.Linear(self.hidden_size, 2 * rank, bias=False)
        self.down_proj = nn.Linear(rank, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

        # Softmax accumulation dtype. float32 matches HF's own
        # eager_attention_forward (and therefore the target stack), so it is the
        # right production default. Tests can set this to None to accumulate in
        # the model's dtype instead: the float32 CAST amplifies otherwise-
        # harmless float64 matmul-ordering differences into a full float32 ULP
        # (~6e-8), which makes strict bit-comparison against a differently-
        # shaped reference implementation impossible even when the masking is
        # provably identical.
        self.softmax_dtype = torch.float32

        # Attention backend. The manual ("eager") path calls repeat_kv, which
        # MATERIALIZES the GQA expansion of the FULL cache -- [B, n_q_heads,
        # max_cache_len + n_spec, head_dim] for both K and V. Reading and
        # writing that copy is pure data movement, not FLOPs, yet it dominates
        # the mask-token cost. SDPA with enable_gqa avoids the expansion
        # entirely, so it is the default; "eager" is kept because the
        # verification suite compares against a slow explicit reference and
        # needs a path whose arithmetic it can match exactly.
        self.attn_backend = "sdpa"

    def _sdpa_supports_gqa(self) -> bool:
        """DO NOT use inspect.signature here: scaled_dot_product_attention is a
        C builtin, so signature introspection raises ValueError('no signature
        found for builtin') on at least some torch builds; swallowing that
        error would silently return False and fall back to the expensive
        repeat_kv path. Probe by CALLING it instead; the result is cached
        module-wide.
        """
        return _SDPA_HAS_GQA

    def forward(self, hidden_states, target_k, target_v, attention_mask, position_embeddings):
        """
        hidden_states:   [B, S, H]      mask tokens (S = n_spec)
        target_k/v:      [B, Hkv, L, D] target cache at self.target_layer_idx
        attention_mask:  [B, 1, S, L+S] additive; caller owns the branch topology
        position_embeddings: (cos, sin) for the mask tokens' own positions
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        B, S, H = hidden_states.shape
        shape = (B, S, -1, self.head_dim)

        q = self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        k_all = torch.cat([target_k, k], dim=2)
        v_all = torch.cat([target_v, v], dim=2)

        if self.attn_backend == "sdpa":
            if self._sdpa_supports_gqa():
                attn_out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=attention_mask, enable_gqa=True,
                    scale=self.scaling,
                )
            else:
                # GQA WITHOUT expanding K/V: fold the n_rep query heads of each
                # kv-group into the query's sequence dim instead. q is [B, S, D]
                # per head with S = n_spec (3 at K=4) -- tiny -- whereas K/V span
                # the whole cache, so reshaping q costs ~nothing while
                # repeat_kv on K/V would materialize the full expanded cache. Head j
                # belongs to kv-group j // n_rep (repeat_kv's own convention),
                # so a plain view groups them correctly.
                Hkv, n_rep = self.n_kv_heads, self.n_rep
                qg = q.view(B, Hkv, n_rep, S, self.head_dim).reshape(B, Hkv, n_rep * S, self.head_dim)
                # mask is head-independent; expand it the same (group-major) way
                mg = attention_mask
                if mg is not None:
                    mg = (mg.unsqueeze(2)
                            .expand(mg.shape[0], mg.shape[1], n_rep, S, mg.shape[-1])
                            .reshape(mg.shape[0], mg.shape[1], n_rep * S, mg.shape[-1]))
                og = F.scaled_dot_product_attention(
                    qg, k_all, v_all, attn_mask=mg, scale=self.scaling)
                attn_out = og.view(B, Hkv, n_rep, S, self.head_dim).reshape(
                    B, Hkv * n_rep, S, self.head_dim)
            attn_out = attn_out.transpose(1, 2).reshape(B, S, -1)
        else:
            k_rep = repeat_kv(k_all, self.n_rep)
            v_rep = repeat_kv(v_all, self.n_rep)
            scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling
            scores = scores + attention_mask
            sm_dtype = self.softmax_dtype if self.softmax_dtype is not None else scores.dtype
            probs = F.softmax(scores, dim=-1, dtype=sm_dtype).to(q.dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(B, S, -1)

        hidden_states = residual + self.o_proj(attn_out)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        gate_up = self.gate_up_proj(hidden_states)
        gate, up = gate_up.split(self.mlp_rank, dim=-1)
        hidden_states = self.down_proj(self.act_fn(gate) * up)
        return residual + hidden_states


# ── backbone ─────────────────────────────────────────────────────────────────

class DiffSpecQwen3Model(Qwen3PreTrainedModel):
    """Target stack (all layers, verify tokens only) + short adapter stack
    (mask tokens only, cross-attending into the target's KV cache).
    """

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([
            DiffSpecQwen3TargetLayer(config, i) for i in range(config.num_hidden_layers)
        ])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)

        n_ad = getattr(config, "n_adapter_layers", 4)
        dmap = getattr(config, "adapter_depth_map", None)
        if dmap is None:
            dmap = default_depth_map(n_ad, config.num_hidden_layers)
        assert len(dmap) == n_ad, f"adapter_depth_map {dmap} length != n_adapter_layers {n_ad}"
        assert all(0 <= d < config.num_hidden_layers for d in dmap), (
            f"adapter_depth_map {dmap} out of range for {config.num_hidden_layers} target layers"
        )
        self.adapter_depth_map = list(dmap)
        self.adapter_layers = nn.ModuleList([
            DiffSpecAdapterLayer(config, target_layer_idx=d) for d in self.adapter_depth_map
        ])
        self.adapter_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        self.post_init()

    def _run_target(self, inputs_embeds, attention_mask, position_ids, past_key_values,
                    use_cache, cache_position, **kwargs):
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)

    def _run_adapter(self, mask_ids, mask_position_ids, adapter_mask, past_key_values):
        h = self.embed_tokens(mask_ids)
        pos_emb = self.rotary_emb(h, mask_position_ids)
        # Read the cache plainly. Subclassing StaticCache to return prefix views
        # would defeat dynamo's special handling of StaticCache, graph-break every
        # attention layer, and drop the whole model to eager mode.
        for alayer in self.adapter_layers:
            li = alayer.target_layer_idx
            target_k = past_key_values.key_cache[li]
            target_v = past_key_values.value_cache[li]
            h = alayer(h, target_k, target_v, adapter_mask, pos_emb)
        return self.adapter_norm(h)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_stream_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        stream_window_size: Optional[int] = None,
        adapter_attention_mask: Optional[torch.Tensor] = None,
        adapter_position_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        """Plain path (input_stream_ids None): target stack only, exactly
        vanilla Qwen3 -- used for prefill and for pure-AR calls.

        dStreamer path: input_ids holds ONLY the verify tokens; the mask tokens are
        generated internally from mask_token_id (they carry no information
        beyond "this is a MASK slot"), so the caller never has to materialize
        them. adapter_attention_mask / adapter_position_ids describe the
        branch topology and mask-token positions -- see masks.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            try:
                past_key_values = DynamicCache(config=self.config)
            except TypeError:
                past_key_values = DynamicCache()

        if position_ids is not None:
            position_ids = position_ids.to(device=inputs_embeds.device, dtype=torch.long)
        else:
            past_len = 0
            if past_key_values is not None:
                past_len = past_key_values.get_seq_length(0)
                if isinstance(past_len, tuple):
                    past_len = past_len[0]
            position_ids = torch.arange(
                past_len, past_len + inputs_embeds.shape[1],
                dtype=torch.long, device=inputs_embeds.device,
            ).unsqueeze(0)

        if attention_mask is None or attention_mask.dim() != 4:
            past_len = past_key_values.get_seq_length(0) if past_key_values is not None else 0
            if isinstance(past_len, tuple):
                past_len = past_len[0]
            attention_mask = _create_4d_causal_mask(
                batch_size=inputs_embeds.shape[0],
                query_size=inputs_embeds.shape[1],
                past_len=past_len,
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )

        verify_hidden = self._run_target(
            inputs_embeds, attention_mask, position_ids, past_key_values,
            use_cache, cache_position, **kwargs,
        )

        spec_hidden = None
        if input_stream_ids is not None:
            assert adapter_attention_mask is not None and adapter_position_ids is not None, (
                "dStreamer path needs adapter_attention_mask and adapter_position_ids "
                "(build them with masks)"
            )
            mask_ids = input_stream_ids  # [B, n_spec] filled with mask_token_id
            spec_hidden = self._run_adapter(
                mask_ids, adapter_position_ids, adapter_attention_mask, past_key_values,
            )

        return BaseModelOutputWithPast(
            last_hidden_state=verify_hidden,
            past_key_values=past_key_values if use_cache else None,
        ), spec_hidden


# ── causal LM ────────────────────────────────────────────────────────────────

class DiffSpecQwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin):
    """DiffSpecQwen3 -- mask tokens fully off the target stack.

    NOT checkpoint-compatible with other adapter variants (see module docstring). Base Qwen3
    weights DO load cleanly into the target stack (names match vanilla), so
    from_pretrained gives a correct target and randomly-initialized adapter.
    """

    _tied_weights_keys = ["lm_head.weight"]

    def get_expanded_tied_weights_keys(self, all_submodels=False):
        return {}

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.model = DiffSpecQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        from transformers import Qwen3ForCausalLM

        n_adapter_layers  = kwargs.pop("n_adapter_layers", 4)
        adapter_depth_map = kwargs.pop("adapter_depth_map", None)
        adapter_mlp_rank  = kwargs.pop("adapter_mlp_rank", 1024)
        adapter_q_heads   = kwargs.pop("adapter_q_heads", None)
        kwargs.pop("config", None)
        # Knobs of other adapter variants are meaningless here; accept and ignore so existing
        # callers/scripts don't break, but say so rather than silently dropping.
        for dead in ("stream_adapter_rank", "use_attn_adapter", "num_streams"):
            if dead in kwargs:
                kwargs.pop(dead)
                print(f"  [dstreamer] ignoring '{dead}' -- no such parameter in this "
                      f"(use n_adapter_layers / adapter_mlp_rank / adapter_depth_map)", flush=True)

        print("Loading Qwen3ForCausalLM (base) ...", flush=True)
        base = Qwen3ForCausalLM.from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        config = base.config
        config.n_adapter_layers  = n_adapter_layers
        config.adapter_depth_map = adapter_depth_map
        config.adapter_mlp_rank  = adapter_mlp_rank
        config.adapter_q_heads   = adapter_q_heads

        torch_dtype = next(base.parameters()).dtype
        model = cls(config).to(torch_dtype)
        dmap = model.model.adapter_depth_map
        _qh = adapter_q_heads or config.num_attention_heads
        print(
            f"Building DiffSpecQwen3ForCausalLM (n_adapter_layers={n_adapter_layers}, "
            f"depth_map={dmap}, adapter_mlp_rank={adapter_mlp_rank}, "
            f"adapter_q_heads={_qh} (target has {config.num_attention_heads}q/"
            f"{config.num_key_value_heads}kv, n_rep={_qh // config.num_key_value_heads}), "
            f"dtype={torch_dtype}) ...",
            flush=True,
        )

        base_sd = base.state_dict()
        del base
        missing, unexpected = model.load_state_dict(base_sd, strict=False)
        del base_sd

        adapter_keys = [k for k in missing if ".adapter_layers." in k or k.startswith("model.adapter_norm")]
        non_adapter_missing = [k for k in missing if k not in set(adapter_keys)]
        if non_adapter_missing:
            import warnings
            warnings.warn(
                f"DiffSpecQwen3: {len(non_adapter_missing)} NON-adapter keys missing -- the target "
                f"stack must load exactly for the losslessness invariant to hold "
                f"(first 5: {non_adapter_missing[:5]})"
            )

        model._init_adapter_weights()
        n_adapter = sum(p.numel() for n, p in model.named_parameters()
                        if ".adapter_layers." in n or n.startswith("model.adapter_norm"))
        print(
            f"DiffSpecQwen3: loaded '{pretrained_model_name_or_path}' | "
            f"{n_adapter / 1e6:.1f}M adapter params ({len(adapter_keys)} keys, random init) | "
            f"target stack loaded from base",
            flush=True,
        )
        return model

    def _init_adapter_weights(self):
        """Adapter layers are a real (small) transformer, so they get standard
        transformer init -- NOT a zero-output init that starts the adapter as
        an exact no-op on top of a working base path. That trick is
        meaningless here: mask tokens have no base path to fall back
        on, so a zero-init adapter would emit identically-zero hidden states
        and produce no gradient signal through o_proj/down_proj at all.
        """
        std = getattr(self.config, "initializer_range", 0.02)
        for alayer in self.model.adapter_layers:
            for lin in (alayer.q_proj, alayer.k_proj, alayer.v_proj, alayer.o_proj,
                        alayer.gate_up_proj, alayer.down_proj):
                nn.init.normal_(lin.weight, mean=0.0, std=std)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)

    def freeze_base_model(self):
        """Train adapter only: everything under model.adapter_layers /
        model.adapter_norm. The target stack, embeddings and lm_head stay frozen,
        which is what keeps the verify path bit-exact with the base model.
        """
        for name, param in self.named_parameters():
            param.requires_grad = (".adapter_layers." in name or name.startswith("model.adapter_norm"))

    def forward_spec(
        self,
        mask_ids: torch.LongTensor,
        adapter_position_ids: torch.LongTensor,
        adapter_attention_mask: torch.Tensor,
        past_key_values: Cache,
    ) -> torch.Tensor:
        """Adapter pass ONLY -> spec logits [B, n_mask, vocab].

        Needed because the serial design's adapter mask/positions depend on
        n_emit, which is only known AFTER the verify pass produces logits. So a
        real decode loop cannot use the fused forward() (which takes the adapter
        mask as an input); it must run:

            out    = model(verify_ids, ...)                  # writes verify KV
            n_emit = accept_scan(out.logits, draft_toks)     # n_emit now known
            spec   = model.forward_spec(mask_ids, pos(n_emit), mask(n_emit), kv)

        Compile this SEPARATELY from forward(): torch.compile(model) only wraps
        __call__/forward, so this method would otherwise silently run eager --
            spec_fn = torch.compile(model.forward_spec, mode="reduce-overhead")

        Reads the target KV the verify pass just wrote, so it must be called
        after the verify pass for the same window, never before.
        """
        h = self.model._run_adapter(
            mask_ids, adapter_position_ids, adapter_attention_mask, past_key_values)
        return self.lm_head(h)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        input_stream_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        stream_window_size: Optional[int] = None,
        adapter_attention_mask: Optional[torch.Tensor] = None,
        adapter_position_ids: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> DiffSpecCausalLMOutput:
        outputs, spec_hidden = self.model(
            input_ids=input_ids,
            input_stream_ids=input_stream_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            stream_window_size=stream_window_size,
            adapter_attention_mask=adapter_attention_mask,
            adapter_position_ids=adapter_position_ids,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        spec_logits = None
        if spec_hidden is not None:
            spec_logits = self.lm_head(spec_hidden)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                logits[..., :-1, :].contiguous().view(-1, self.vocab_size),
                labels[..., 1:].contiguous().view(-1),
            )

        return DiffSpecCausalLMOutput(
            loss=loss,
            logits=logits,
            spec_logits=spec_logits,
            past_key_values=outputs.past_key_values,
        )
