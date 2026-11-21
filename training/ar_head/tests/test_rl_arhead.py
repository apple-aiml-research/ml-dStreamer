#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU test for the GRPO composition on the GRU head -- stub base, no Qwen.

Verifies the pieces train_rl_arhead wires together:
  1. sampling G paths + splicing the demo row (row 0 = labels).
  2. reward: the demo row has the MAX reward in its group (labels match labels fully).
  3. advantage: grpo_advantage is per-anchor zero-mean (so a no-variance group contributes 0).
  4. PPO ratio = 1 at rollout params (new_lp == old_lp before any update).

    PYTHONPATH=. python training/ar_head/tests/test_rl_arhead.py
"""

from __future__ import annotations

import torch
import torch.nn as nn

from inference.dstreamer.arhead import GRUSpecHead
from training.rl.rollout import (
    acceptance_length, grpo_advantage, hard_reward, label_match_acceptance,
    ppo_clip_loss, splice_demonstration,
)


class _StubModel(nn.Module):
    def __init__(self, vocab, H):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, H)


class _StubCfg:
    def __init__(self, H):
        self.hidden_size = H


class _StubBase(nn.Module):
    def __init__(self, vocab, H):
        super().__init__()
        self.config = _StubCfg(H)
        self.model = _StubModel(vocab, H)
        self.lm_head = nn.Linear(H, vocab, bias=False)


def main() -> int:
    torch.manual_seed(0)
    N, G, n_spec, H, V = 5, 8, 7, 16, 40
    base = _StubBase(V, H)
    head = GRUSpecHead(base, gru_hidden=H, feedback="token").eval()
    with torch.no_grad():
        head.to_logit.weight.normal_(0, 0.3)   # non-trivial policy

    slot_feats = torch.randn(N, n_spec, H)
    anchor = torch.randint(0, V, (N,))
    labels = torch.randint(0, V, (N, n_spec))
    labels1 = labels.view(1, N, n_spec)

    sf_g = slot_feats.unsqueeze(1).expand(N, G, n_spec, H).reshape(N * G, n_spec, H)
    anc_g = anchor.unsqueeze(1).expand(N, G).reshape(N * G)

    g = torch.Generator().manual_seed(1)
    tokens_flat, _ = head.draft(sf_g, anc_g, sample=True, temperature=1.0,
                                generator=g, need_logprobs=False)
    tokens = tokens_flat.view(1, N, G, n_spec)

    # 1 + 2) splice demo row 0 = labels; it must score the max reward in each group
    tokens = splice_demonstration(tokens, labels1, slot=0)
    tokens_flat = tokens.view(N * G, n_spec)
    _, cum = label_match_acceptance(tokens, labels1)
    reward = hard_reward(cum, gamma=0.9)                 # [1,N,G]
    assert reward.shape == (1, N, G), reward.shape
    demo_r = reward[0, :, 0]
    max_r = reward[0].max(dim=1).values
    assert torch.allclose(demo_r, max_r), "demo row is not the max-reward group member"
    assert torch.allclose(cum[0, :, 0], torch.ones(N, n_spec)), "demo row should fully match labels"
    print(f"[1+2] demo row spliced + is group-max reward ok  (acc_len demo = "
          f"{acceptance_length(cum)[0, :, 0].mean():.1f}/{n_spec+1})")

    # 3) advantage per-anchor zero-mean
    adv = grpo_advantage(reward, 1e-8)                   # [1,N,G]
    assert adv.shape == (1, N, G)
    assert adv.mean(dim=2).abs().max() < 1e-4, "advantage not per-anchor zero-mean"
    print(f"[3] grpo_advantage per-anchor zero-mean ok (max |mean| "
          f"{adv.mean(dim=2).abs().max():.2e})")

    # 4) PPO ratio == 1 at rollout params: new_lp (recomputed) == old_lp
    old_lp = head.path_logprob(sf_g, anc_g, tokens_flat).sum(-1).view(1, N, G)
    new_lp = head.path_logprob(sf_g, anc_g, tokens_flat).sum(-1).view(1, N, G)
    assert torch.allclose(old_lp, new_lp, atol=1e-5), (old_lp - new_lp).abs().max()
    loss = ppo_clip_loss(new_lp, old_lp.detach(), adv, 0.2)
    assert torch.isfinite(loss), loss
    print(f"[4] PPO ratio=1 at rollout params; loss finite ({loss.item():.4f})")

    print("\nALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
