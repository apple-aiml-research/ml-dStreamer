#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Autoregressive (EAGLE-style) draft head on top of the frozen parallel dStreamer adapter.

WHY
    The parallel adapter drafts the n_spec speculative slots INDEPENDENTLY -- slot i+1 never
    sees the token drafted at slot i, so the joint over a window is factorized and far-slot
    acceptance decays with slot depth (the depth ceiling). This head threads a
    small GRU across the slots so slot i+1 is conditioned on slot i's drafted token, capturing
    exactly the inter-slot dependency the parallel heads cannot represent.

HOW IT COMPOSES THE BASE (edits nothing in modeling.py)
    base.model._run_adapter(...) already returns the per-slot features h [B, S, H]  (S = n_spec)
    -- the same features the parallel path feeds straight to lm_head. We take those features
    (one parallel KV-cross-attn pass, as today) and run a cheap serial GRU over the S slots.
    The expensive part (cross-attn into target KV) stays parallel; only the tiny GRU recurrence
    is serial. The target verify pass is completely unchanged.

IDENTITY INIT (strict generalization of the parallel head)
    to_logit starts at zero, so at init  logits_i = lm_head(h_i)  EXACTLY the parallel draft.
    Resume a trained adapter and this head begins lossless-equal to it, then learns the AR
    correction -- it can only help, never regress below the parallel baseline at init.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GRUSpecHead(nn.Module):
    """Small autoregressive draft head wrapping a frozen DiffSpecQwen3ForCausalLM.

    Only `cell` and `to_logit` are trainable; embed_tokens and lm_head are the base's
    (tied, frozen). See module docstring for the identity-init property.
    """

    def __init__(self, base, gru_hidden: int | None = None, feedback: str = "token"):
        super().__init__()
        assert feedback in ("token", "feature"), feedback
        self.base = base  # frozen DiffSpecQwen3ForCausalLM
        self.feedback = feedback
        H = base.config.hidden_size
        G = gru_hidden or H
        self.gru_hidden = G
        self.cell = nn.GRUCell(2 * H, G)
        self.to_logit = nn.Linear(G, H, bias=False)
        nn.init.zeros_(self.to_logit.weight)  # identity init -> parallel behaviour at step 0

    # base-owned (tied, frozen) pieces -- accessed via properties so no params are duplicated
    @property
    def embed_tokens(self):
        return self.base.model.embed_tokens

    @property
    def lm_head(self):
        return self.base.lm_head

    def trainable_parameters(self):
        return list(self.cell.parameters()) + list(self.to_logit.parameters())

    def slot_features(self, mask_ids, adapter_position_ids, adapter_attention_mask,
                      past_key_values) -> torch.Tensor:
        """Parallel adapter features h [B, S, H]. Base is frozen so this runs under no_grad;
        the GRU head's gradient flows only through `cell`/`to_logit` which consume `h` as a
        constant input."""
        with torch.no_grad():
            return self.base.model._run_adapter(
                mask_ids, adapter_position_ids, adapter_attention_mask, past_key_values)

    def step(self, slot_feat_i: torch.Tensor, prev_token_i: torch.Tensor, g: torch.Tensor):
        """One AR step (TOKEN feedback). slot_feat_i [B,H], prev_token_i [B] long, g [B,G] ->
        (logits [B,V], g'). Needs an lm_head per step because the next step consumes the token."""
        x = torch.cat([slot_feat_i, self.embed_tokens(prev_token_i)], dim=-1)
        g = self.cell(x, g)
        resid = slot_feat_i + self.to_logit(g)
        return self.lm_head(resid), g

    def step_feature(self, slot_feat_i: torch.Tensor, prev_feat: torch.Tensor, g: torch.Tensor):
        """One AR step (FEATURE feedback). prev_feat [B,H] is the previous slot's residual
        feature (not a token embedding). Returns (feature [B,H], g'). NO lm_head here -- the
        caller applies ONE batched lm_head over all slot features at the end, so the serial loop
        costs only tiny GRU steps (the 'very minor overhead' path)."""
        x = torch.cat([slot_feat_i, prev_feat], dim=-1)
        g = self.cell(x, g)
        return slot_feat_i + self.to_logit(g), g

    def _run_feature(self, slot_feats: torch.Tensor, anchor_token: torch.Tensor) -> torch.Tensor:
        """Feature-feedback recurrence -> stacked slot features [B,S,H]. prev_feat seeds from the
        anchor token's embedding, then is the previous slot's computed feature. DETERMINISTIC in
        (slot_feats, anchor), so training and decode compute IDENTICAL features -> no exposure
        bias (the recurrence never depends on a discrete draft that could be wrong at decode)."""
        B, S, _ = slot_feats.shape
        g = slot_feats.new_zeros(B, self.gru_hidden)
        prev_feat = self.embed_tokens(anchor_token)
        feats = []
        for i in range(S):
            f, g = self.step_feature(slot_feats[:, i], prev_feat, g)
            feats.append(f)
            prev_feat = f
        return torch.stack(feats, dim=1)

    def forward_train(self, slot_feats: torch.Tensor, prev_tokens: torch.Tensor,
                      sched_prob: float = 0.0) -> torch.Tensor:
        """Teacher-forced logits [B,S,V].

        slot_feats  [B,S,H]  parallel adapter features for the window.
        prev_tokens [B,S]    the token PRECEDING each slot: prev_tokens[:,0] = the real anchor
                             token (offset 0); prev_tokens[:,i] = the true token at slot i-1.
        The label for slot i is the true token at slot i (built by the trainer).

        FEATURE feedback: the recurrence is deterministic in slot_feats + anchor, so there is no
        train/decode mismatch and sched_prob is ignored (no exposure bias to correct). One batched
        lm_head at the end.

        TOKEN feedback: sched_prob > 0 enables SCHEDULED SAMPLING -- at each step i>0, with prob
        sched_prob feed the head's OWN previous-step argmax instead of the true token, matching the
        free-running decode and fixing the exposure bias that collapses free-running acc_len.
        sched_prob=0 is pure teacher forcing (default); sched_prob=1 is full free-running.
        """
        if self.feedback == "feature":
            return self.lm_head(self._run_feature(slot_feats, prev_tokens[:, 0]))

        B, S, _ = slot_feats.shape
        g = slot_feats.new_zeros(B, self.gru_hidden)
        out = []
        prev = prev_tokens[:, 0]
        prev_logit = None
        for i in range(S):
            if i > 0:
                prev = prev_tokens[:, i]
                if sched_prob > 0.0:
                    own = prev_logit.argmax(-1)                       # head's own prediction
                    use_own = torch.rand(B, device=slot_feats.device) < sched_prob
                    prev = torch.where(use_own, own, prev)
            logit, g = self.step(slot_feats[:, i], prev, g)
            out.append(logit)
            prev_logit = logit
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def draft(self, slot_feats: torch.Tensor, anchor_token: torch.Tensor,
              sample: bool = False, temperature: float = 1.0, generator=None,
              need_logprobs: bool = True):
        """AR greedy/sample drafting over the window.

        slot_feats   [B,S,H];  anchor_token [B] = the real token before the window (offset 0).
        Returns drafted tokens [B,S] and per-step logprobs [B,S] (or None if need_logprobs=False).

        FEATURE feedback: one batched lm_head over the recurrence features -> minor overhead vs
        the parallel head (only the tiny serial GRU is added). TOKEN feedback: an lm_head per
        step (needed to embed the drafted token for the next step); need_logprobs=False skips the
        unused per-step log_softmax on the greedy path.
        """
        if self.feedback == "feature":
            logits = self.lm_head(self._run_feature(slot_feats, anchor_token))   # [B,S,V]
            if sample:
                p = (logits.float() / max(temperature, 1e-6)).softmax(-1)
                toks = torch.multinomial(p.reshape(-1, p.shape[-1]), 1,
                                         generator=generator).reshape(p.shape[:-1])
            else:
                toks = logits.argmax(-1)
            lps = None
            if need_logprobs:
                lps = torch.log_softmax(logits.float(), dim=-1).gather(
                    -1, toks.unsqueeze(-1)).squeeze(-1)
            return toks, lps

        B, S, _ = slot_feats.shape
        g = slot_feats.new_zeros(B, self.gru_hidden)
        prev = anchor_token
        toks, lps = [], []
        for i in range(S):
            logit, g = self.step(slot_feats[:, i], prev, g)
            if sample:
                p = (logit.float() / max(temperature, 1e-6)).softmax(-1)
                nxt = torch.multinomial(p, 1, generator=generator).squeeze(-1)
            else:
                nxt = logit.argmax(-1)
            toks.append(nxt)
            if need_logprobs:
                lps.append(torch.log_softmax(logit.float(), dim=-1)
                           .gather(-1, nxt[:, None]).squeeze(-1))
            prev = nxt
        return torch.stack(toks, dim=1), (torch.stack(lps, dim=1) if need_logprobs else None)

    def path_logprob(self, slot_feats: torch.Tensor, anchor_token: torch.Tensor,
                     tokens: torch.Tensor) -> torch.Tensor:
        """Per-slot logprob [B,S] of a GIVEN token path under the CURRENT policy, differentiable
        (for the PPO ratio). TOKEN mode feeds the given tokens through the recurrence (so the
        gradient flows through the AR path -- the whole point of on-policy RL on an AR head);
        FEATURE mode is deterministic in the features, so logprobs are per-slot independent."""
        if self.feedback == "feature":
            logits = self.lm_head(self._run_feature(slot_feats, anchor_token))   # [B,S,V]
            logp = torch.log_softmax(logits.float(), dim=-1)
            return logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        B, S, _ = slot_feats.shape
        g = slot_feats.new_zeros(B, self.gru_hidden)
        prev = anchor_token
        out = []
        for i in range(S):
            logit, g = self.step(slot_feats[:, i], prev, g)
            out.append(torch.log_softmax(logit.float(), dim=-1)
                       .gather(-1, tokens[:, i:i + 1]).squeeze(-1))
            prev = tokens[:, i]          # feed the GIVEN path token forward (teacher-forced path)
        return torch.stack(out, dim=1)

