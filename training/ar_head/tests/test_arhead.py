#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU unit tests for GRUSpecHead -- no Qwen download, a tiny stub base stands in for
DiffSpecQwen3ForCausalLM so this runs anywhere torch is installed.

    PYTHONPATH=. python training/ar_head/tests/test_arhead.py

Checks:
  1. shapes: forward_train -> [B,S,V]; draft -> ([B,S],[B,S])
  2. IDENTITY INIT: at init (to_logit=0) forward_train logits == lm_head(slot_feats), i.e. the
     head reproduces the parallel adapter EXACTLY -> strict generalization, lossless resume.
  3. AR threading: greedy draft tokens == argmax of a teacher-forced forward fed the head's own
     drafts as prev_tokens -> the recurrence is wired through prev_token correctly.
  4. trainable set is ONLY the GRU + to_logit (base stays frozen).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from inference.dstreamer.arhead import GRUSpecHead


class _StubModel(nn.Module):
    def __init__(self, vocab, H):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, H)

    def _run_adapter(self, mask_ids, pos, mask, kv):
        # not exercised directly here; slot features are passed in by the tests
        raise NotImplementedError


class _StubConfig:
    def __init__(self, H):
        self.hidden_size = H


class _StubBase(nn.Module):
    """Minimal stand-in exposing exactly what GRUSpecHead touches: config.hidden_size,
    model.embed_tokens, lm_head."""

    def __init__(self, vocab, H):
        super().__init__()
        self.config = _StubConfig(H)
        self.model = _StubModel(vocab, H)
        self.lm_head = nn.Linear(H, vocab, bias=False)


def main() -> int:
    torch.manual_seed(0)
    B, S, H, V = 3, 7, 16, 48
    base = _StubBase(V, H)
    head = GRUSpecHead(base, gru_hidden=H)
    head.eval()

    slot_feats = torch.randn(B, S, H)
    prev_tokens = torch.randint(0, V, (B, S))
    anchor_token = torch.randint(0, V, (B,))

    # 1) shapes
    logits = head.forward_train(slot_feats, prev_tokens)
    assert logits.shape == (B, S, V), logits.shape
    toks, lps = head.draft(slot_feats, anchor_token)
    assert toks.shape == (B, S) and lps.shape == (B, S), (toks.shape, lps.shape)
    print("[1] shapes ok:", tuple(logits.shape), tuple(toks.shape))

    # 2) identity init == parallel head (lm_head applied to slot features directly)
    parallel = base.lm_head(slot_feats)
    assert torch.allclose(logits, parallel, atol=1e-5), \
        (logits - parallel).abs().max().item()
    print("[2] identity init: forward_train == lm_head(slot_feats)  (max diff "
          f"{(logits - parallel).abs().max().item():.2e})")

    # 3) AR threading: greedy draft == argmax of teacher-forced forward on the head's own drafts
    #    (prev[:,0]=anchor, prev[:,i]=draft[i-1]).  Make to_logit nonzero so the recurrence
    #    actually influences outputs -- otherwise every step is independent and the check is vacuous.
    with torch.no_grad():
        head.to_logit.weight.normal_(0, 0.5)
    toks2, _ = head.draft(slot_feats, anchor_token)
    prev_from_draft = torch.cat([anchor_token[:, None], toks2[:, :-1]], dim=1)
    tf_logits = head.forward_train(slot_feats, prev_from_draft)
    assert torch.equal(tf_logits.argmax(-1), toks2), "AR recurrence not threaded through prev_token"
    print("[3] AR threading ok: greedy draft == teacher-forced argmax on its own drafts")

    # 4) trainable params are only GRU + to_logit
    tp = {id(p) for p in head.trainable_parameters()}
    base_params = {id(p) for p in base.parameters()}
    assert tp.isdisjoint(base_params), "trainable set leaked base params"
    assert len(tp) == len(list(head.cell.parameters())) + 1, "unexpected trainable params"
    print(f"[4] trainable params: {len(tp)} tensors (GRU + to_logit); base frozen")

    # 5) FEATURE-feedback mode: identity init == parallel head, shapes, and determinism
    #    (feature recurrence is a deterministic fn of slot_feats + anchor -> no exposure bias)
    fhead = GRUSpecHead(base, gru_hidden=H, feedback="feature")
    fhead.eval()
    flogits = fhead.forward_train(slot_feats, prev_tokens)        # prev_tokens[:,0] = anchor
    assert flogits.shape == (B, S, V), flogits.shape
    assert torch.allclose(flogits, parallel, atol=1e-5), \
        (flogits - parallel).abs().max().item()
    ftoks, flps = fhead.draft(slot_feats, anchor_token, need_logprobs=False)
    assert ftoks.shape == (B, S) and flps is None, (ftoks.shape, flps)
    # determinism: draft tokens == argmax of forward_train on the same anchor (train==decode)
    tf_feat = fhead.forward_train(slot_feats, anchor_token[:, None].expand(B, S))
    assert torch.equal(tf_feat.argmax(-1), ftoks), "feature train != decode (should be identical)"
    print("[5] feature-feedback: identity init == parallel, shapes ok, train==decode (no exposure bias)")

    # 6) GRPO primitive: path_logprob must reproduce draft's own per-step logprobs, so the PPO
    #    ratio is exactly 1 at the sampling params (old_lp == behaviour logprob). to_logit is
    #    already non-zero from check [3], so this is a non-trivial recurrence.
    gtoks, glps = head.draft(slot_feats, anchor_token, sample=False, need_logprobs=True)
    plps = head.path_logprob(slot_feats, anchor_token, gtoks)
    assert plps.shape == (B, S), plps.shape
    assert torch.allclose(plps, glps, atol=1e-5), (plps - glps).abs().max().item()
    print("[6] path_logprob == draft logprobs (token mode): PPO ratio = 1 at sampling params")

    # 7) scheduled sampling is actually wired: with to_logit != 0, sched_prob=1 (feed own argmax)
    #    must change the token-mode forward vs sched_prob=0 (teacher forcing) at slots i>0.
    torch.manual_seed(1)
    l_tf = head.forward_train(slot_feats, prev_tokens, sched_prob=0.0)
    torch.manual_seed(1)
    l_sched = head.forward_train(slot_feats, prev_tokens, sched_prob=1.0)
    assert not torch.allclose(l_tf, l_sched), "scheduled sampling had no effect on the forward"
    print("[7] scheduled sampling changes the token-feedback forward (exposure-bias knob live)")

    print("\nALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
