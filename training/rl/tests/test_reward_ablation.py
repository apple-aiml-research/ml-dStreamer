#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Unit tests for the reward-ablation reward functions -- pure tensor math, no model.

    PYTHONPATH=. python training/rl/tests/test_reward_ablation.py

Verifies reward_from_slot_logits (the model-free core of score_target_reward) against
hand-computed values, and the key design properties reviewers will probe:
  - topk with k=1 reproduces the hard greedy-exact-match reward,
  - topk with k>1 is a strict relaxation (accepts 2nd-best),
  - soft_prob == sum gamma^i p_target(draft_i),
  - combo == hard + lambda*soft,
  - soft is DENSE (credits slots after a mismatch) where hard/topk are sparse (zero after).
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from training.rl.rollout import (
    label_match_acceptance, reward_from_slot_logits,
)


def main() -> int:
    gamma = 0.9
    V, n_spec = 5, 3
    # identical per-slot logits so argmax = token0, 2nd-best = token1, deterministically.
    base = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])
    slot_logits = base.view(1, 1, V).expand(2, n_spec, V).contiguous()   # [G=2, n_spec, V]
    drafts = torch.tensor([[0, 0, 0],       # g0: all argmax  -> fully accepted
                           [0, 1, 0]])       # g1: 2nd-best at slot1 -> rejected there under k=1
    labels = torch.tensor([0, 0, 0])         # target greedy argmax
    disc = gamma ** torch.arange(n_spec, dtype=torch.float32)

    # hard reference via the label-match shortcut
    _, cum = label_match_acceptance(drafts.view(1, 1, 2, n_spec), labels.view(1, 1, n_spec))
    cum = cum[0, 0]                                                       # [G, n_spec]
    hard = (cum * disc).sum(-1)                                          # [G]

    # 1. topk k=1 == hard (top-1 membership is exactly greedy exact-match)
    r_topk1 = reward_from_slot_logits(slot_logits, drafts, gamma, "topk", 1, 0.0, cum)
    assert torch.allclose(r_topk1, hard, atol=1e-5), (r_topk1, hard)
    print(f"OK  topk k=1 == hard: {r_topk1.tolist()}")

    # 2. topk k=2 is a strict relaxation: g1's 2nd-best slot is now accepted -> fully accepted
    r_topk2 = reward_from_slot_logits(slot_logits, drafts, gamma, "topk", 2, 0.0, cum)
    assert r_topk2[1] > r_topk1[1] + 1e-4, (r_topk2, r_topk1)
    assert torch.allclose(r_topk2[1], disc.sum(), atol=1e-5), r_topk2
    print(f"OK  topk k=2 relaxes vs k=1: k1={r_topk1.tolist()} k2={r_topk2.tolist()}")

    # 3. soft_prob == sum_i gamma^i p_target(draft_i)
    p = torch.softmax(base, -1)
    exp_soft = torch.stack([(p[drafts[g]] * disc).sum() for g in range(2)])
    r_soft = reward_from_slot_logits(slot_logits, drafts, gamma, "soft_prob", 0, 0.0, cum)
    assert torch.allclose(r_soft, exp_soft, atol=1e-5), (r_soft, exp_soft)
    print(f"OK  soft_prob == sum gamma^i p(draft): {r_soft.tolist()}")

    # 4. combo == hard + lambda*soft
    lam = 0.5
    r_combo = reward_from_slot_logits(slot_logits, drafts, gamma, "combo", 0, lam, cum)
    assert torch.allclose(r_combo, hard + lam * exp_soft, atol=1e-5), (r_combo, hard + lam * exp_soft)
    print(f"OK  combo == hard + {lam}*soft: {r_combo.tolist()}")

    # 5. soft is DENSE where hard is sparse: g1 misses slot1, hard/topk zero slot2, soft credits it
    assert r_soft[1] > hard[1] + 1e-4, (r_soft[1], hard[1])
    print(f"OK  soft dense vs hard sparse: soft(g1)={r_soft[1]:.3f} > hard(g1)={hard[1]:.3f}")

    integration()

    print("\nALL REWARD-ABLATION MATH TESTS PASSED")
    return 0


def integration() -> None:
    """score_target_reward on a real (tiny) model: shapes/finiteness for every reward type,
    and the load-bearing check that logits_to_keep=n_spec+1 -> [:n_spec] is token-identical to
    a full-forward slice at positions p..p+n_spec-1 (the indexing optimization must be exact)."""
    from training.rl.tests.test_train_step import tiny_v6
    from training.rl.rollout import (
        V6RolloutConfig, score_target_reward,
    )
    torch.manual_seed(0)
    v6 = tiny_v6()
    n_spec = 3
    cfg = V6RolloutConfig(n_mask=4, n_anchors=3, group_size=5, gamma=0.9)
    B, A, G, L = 1, 3, 5, 40
    g = torch.Generator().manual_seed(1)
    seq = torch.randint(1, 120, (B, L), generator=g)
    anchors = torch.tensor([[10, 20, 30]])
    tokens = torch.randint(1, 120, (B, A, G, n_spec), generator=g)
    cum = torch.ones(B, A, G, n_spec)                     # dummy hard prefix for combo

    for rt, k, lam in [("topk", 1, 0.0), ("topk", 2, 0.0), ("soft_prob", 0, 0.0),
                       ("combo", 0, 0.5)]:
        r = score_target_reward(v6, seq, anchors, tokens, cfg, rt, k, lam, cum)
        assert r.shape == (B, A, G), (rt, r.shape)
        assert torch.isfinite(r).all(), (rt, r)
        print(f"OK  score_target_reward[{rt:9s}] shape {tuple(r.shape)} finite, "
              f"range [{r.min():.3f}, {r.max():.3f}]")

    # logits_to_keep indexing == full-forward slice at positions p..p+n_spec-1
    p = int(anchors[0, 0])
    draft = tokens[0, 0, 0]
    inp = torch.cat([seq[0, : p + 1], draft]).unsqueeze(0)
    full = v6(input_ids=inp, use_cache=False, return_dict=True).logits[0, p: p + n_spec, :]
    kept = v6(input_ids=inp, use_cache=False, return_dict=True,
              logits_to_keep=n_spec + 1).logits[0, :n_spec, :]
    md = (full - kept).abs().max().item()
    assert torch.allclose(full, kept, atol=1e-4), md
    print(f"OK  logits_to_keep[:n_spec] == full-forward[p:p+n_spec] (max diff {md:.2e})")


if __name__ == "__main__":
    sys.exit(main())
