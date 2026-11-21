#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Autoregressive GRU draft head over the parallel adapter, in MLX (mirrors inference/dstreamer/arhead.py).

The adapter produces per-slot features [B, S, H] in one pass; a small GRU then threads the slots
serially so slot i+1 is conditioned on the token drafted at slot i. With to_logit = 0 (the training
init) the head reproduces the parallel draft exactly.

Feedback mode comes from the checkpoint config:
  token    step i consumes embed(previous drafted token): one LM-head matmul per slot, serial.
  feature  step i consumes the previous slot's feature: a single batched LM head at the end.

The embedding and LM head are the target's and are not copied. The GRU projections are bias-free
nn.Linear modules, with the biases added separately, so small_m_gemv.patch_small_m can swap them.
Greedy drafting only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_port.inference.decode import head as lm_head_fn
from mlx_port.inference.decode import windowed_views


class GRUCell(nn.Module):
    """torch.nn.GRUCell semantics (gate order r, z, n; the reset gate scales the hidden projection
    including its bias). mlx.nn.GRU is parameterised differently and cannot load these weights."""

    def __init__(self, input_size: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.w_ih = nn.Linear(input_size, 3 * hidden, bias=False)
        self.w_hh = nn.Linear(hidden, 3 * hidden, bias=False)
        self.b_ih = mx.zeros((3 * hidden,))
        self.b_hh = mx.zeros((3 * hidden,))

    def __call__(self, x: mx.array, h: mx.array) -> mx.array:
        i_r, i_z, i_n = mx.split(self.w_ih(x) + self.b_ih, 3, axis=-1)
        h_r, h_z, h_n = mx.split(self.w_hh(h) + self.b_hh, 3, axis=-1)
        r = mx.sigmoid(i_r + h_r)
        z = mx.sigmoid(i_z + h_z)
        n = mx.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h


class _QuantHead:
    """Quantized LM-head copy used only to pick draft tokens. A plain object so Module does not
    treat it as a parameter."""

    def __init__(self, w, scales, biases, bits, group_size):
        self.w, self.scales, self.biases, self.bits, self.group_size = w, scales, biases, bits, group_size


class GRUSpecHead(nn.Module):
    def __init__(self, hidden_size: int, gru_hidden: Optional[int] = None, feedback: str = "token"):
        super().__init__()
        assert feedback in ("token", "feature"), feedback
        self._qhead: Optional[_QuantHead] = None
        self.feedback = feedback
        self.gru_hidden = gru_hidden or hidden_size
        self.cell = GRUCell(2 * hidden_size, self.gru_hidden)
        self.to_logit = nn.Linear(self.gru_hidden, hidden_size, bias=False)

    def quantize_draft_head(self, model, bits: int = 8, group_size: int = 64) -> None:
        """Use a quantized copy of the LM head for drafting (0 restores full precision).

        Token feedback reads the whole LM head once per slot just to take an argmax. A draft only
        has to be a good guess and the target still verifies every token, so this changes
        acceptance, never the output."""
        if not bits:
            self._qhead = None
            return
        assert bits in (4, 8), bits
        # the matrix the target's LM head multiplies by: the embedding table when tied
        src = model.model.embed_tokens.weight if model.args.tie_word_embeddings else model.lm_head.weight
        w, sc, bi = mx.quantize(src, group_size=group_size, bits=bits)
        mx.eval(w, sc, bi)
        self._qhead = _QuantHead(w, sc, bi, bits, group_size)

    def _draft_logits(self, model, x: mx.array) -> mx.array:
        q = self._qhead
        if q is None:
            return lm_head_fn(model, x)
        return mx.quantized_matmul(x, q.w, q.scales, q.biases, transpose=True,
                                   group_size=q.group_size, bits=q.bits)

    def _step_feature(self, slot_feat, prev_feat, g):
        g = self.cell(mx.concatenate([slot_feat, prev_feat], axis=-1), g)
        return slot_feat + self.to_logit(g), g

    def _run_feature(self, model, slot_feats, anchor):
        """Feature-feedback recurrence -> [B, S, H]. prev_feat seeds from the anchor's embedding."""
        B, S, _ = slot_feats.shape
        g = mx.zeros((B, self.gru_hidden), dtype=slot_feats.dtype)
        prev = model.model.embed_tokens(anchor)
        feats = []
        for i in range(S):
            f, g = self._step_feature(slot_feats[:, i], prev, g)
            feats.append(f)
            prev = f
        return mx.stack(feats, axis=1)

    def draft(self, slot_feats: mx.array, anchor: mx.array, model) -> mx.array:
        """Greedy AR draft. slot_feats [B,S,H] = the adapter's features for the MASK slots;
        anchor [B] = the real token before the window (the `pending` token). Returns [B,S] int32."""
        if self.feedback == "feature":
            return mx.argmax(self._draft_logits(model, self._run_feature(model, slot_feats, anchor)),
                             axis=-1).astype(mx.int32)
        B, S, _ = slot_feats.shape
        g = mx.zeros((B, self.gru_hidden), dtype=slot_feats.dtype)
        prev = anchor
        toks = []
        for i in range(S):
            x = mx.concatenate([slot_feats[:, i], model.model.embed_tokens(prev)], axis=-1)
            g = self.cell(x, g)
            logit = self._draft_logits(model, slot_feats[:, i] + self.to_logit(g))
            prev = mx.argmax(logit, axis=-1).astype(mx.int32)
            toks.append(prev)
        return mx.stack(toks, axis=1)


def make_draft_fn(model, adapter, head: GRUSpecHead, attn_window: int = 0):
    """Draft function for decode_spec: returns tokens [1, n_mask-1]. attn_window is the checkpoint's
    config value (0 = full read)."""
    def draft_fn(mask_ids, offset, caches):
        feats = adapter(model.model.embed_tokens(mask_ids), windowed_views(caches, attn_window), offset)
        return head.draft(feats[:, 1:, :], mask_ids[:, 0], model)
    return draft_fn


def make_draft_fn_batch(model, adapter, head: GRUSpecHead, attn_window: int = 0):
    """Draft function for decode_spec_batch: returns tokens [B, n_mask-1]."""
    from mlx_port.inference.decode_batch import adapter_features_batch

    def draft_fn(mask_ids, state, caches):
        feats = adapter_features_batch(model, adapter, mask_ids, state, caches, attn_window)
        return head.draft(feats[:, 1:, :], mask_ids[:, 0], model)
    return draft_fn


# torch key -> local parameter name
_KEYMAP = {
    "cell.weight_ih": "cell.w_ih.weight", "cell.weight_hh": "cell.w_hh.weight",
    "cell.bias_ih": "cell.b_ih", "cell.bias_hh": "cell.b_hh", "to_logit.weight": "to_logit.weight",
}


def to_local_keys(torch_tensors: dict) -> dict:
    """Flattened head.pt tensors -> local names. Strict, so a different architecture cannot load."""
    unknown = [k for k in torch_tensors if k not in _KEYMAP]
    assert not unknown, f"unexpected head tensors {unknown}"
    missing = [k for k in _KEYMAP if k not in torch_tensors]
    assert not missing, f"head checkpoint is missing {missing}"
    return {_KEYMAP[k]: v for k, v in torch_tensors.items()}


@dataclass
class HeadConfig:
    gru_hidden: int
    feedback: str = "token"


def load_head(path: str, hidden_size: int, cfg: HeadConfig, dtype=None) -> GRUSpecHead:
    """Load head.safetensors (written by convert_arhead.py) into a fresh head, strictly."""
    head = GRUSpecHead(hidden_size, cfg.gru_hidden, cfg.feedback)
    head.load_weights(list(mx.load(path).items()), strict=True)
    if dtype is not None:
        head.set_dtype(dtype)
    mx.eval(head.parameters())
    print(f"[mlx_port] GRU head: gru_hidden={cfg.gru_hidden} feedback={cfg.feedback} from {path}",
          flush=True)
    return head
