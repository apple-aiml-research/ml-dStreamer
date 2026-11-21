#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU tests for training/rl/rollout.py: reward correctness, per-anchor baseline, PPO ratio.

    PYTHONPATH=. python training/rl/tests/test_rollout.py

No model, no GPU. Every check has a fault injection, because the failures this module can
have are all silent -- a wrong baseline or a mis-summed log-prob still trains, just worse.
The two most dangerous:

  * ADVANTAGE POOLED ACROSS ANCHORS instead of within. Anchors differ hugely in difficulty,
    so a pooled baseline credits "landed on an easy anchor" as skill. Nothing crashes; the
    policy just learns the anchor distribution.
  * LOG-PROB SUMMED OVER THE WRONG AXIS. A v6 window is non-autoregressive, so a proposal's
    log-prob is the sum over slots; summing over G or averaging instead still yields a
    finite ratio and a plausible loss.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from training.rl.rollout import (
    V6RolloutConfig, acceptance_length, grpo_advantage, hard_reward,
    label_match_acceptance, ppo_clip_loss, proposal_logprob, sample_proposals,
)


def main() -> int:
    torch.manual_seed(0)
    cfg = V6RolloutConfig(n_mask=4, n_anchors=3, group_size=5, temperature=1.0)
    B, A, G, ns = 1, cfg.n_anchors, cfg.group_size, cfg.n_spec
    V = 11
    assert ns == 3

    # ---- 1. acceptance is the LEADING RUN, not the total count ----------------------
    labels = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]])                 # [1,3,3]
    tokens = torch.tensor([[
        [[1, 2, 3], [1, 2, 0], [1, 0, 3], [0, 2, 3], [0, 0, 0]],   # anchor 0
        [[4, 5, 6], [4, 0, 6], [0, 5, 6], [4, 5, 0], [4, 0, 0]],   # anchor 1
        [[7, 8, 9], [0, 8, 9], [7, 8, 0], [7, 0, 9], [0, 0, 9]],   # anchor 2
    ]])
    match, cum = label_match_acceptance(tokens, labels)
    got = cum.sum(-1)[0].tolist()
    want = [[3, 2, 1, 0, 0], [3, 1, 0, 2, 1], [3, 0, 2, 1, 0]]
    assert got == want, f"leading run wrong:\n got {got}\n want {want}"
    print(f"OK  leading-run acceptance: {want[0]} for anchor 0 "
          f"(note [0,2,3] scores 0, NOT 2 -- a miss at slot 0 voids the rest)")
    # fault: total matches instead of the leading run
    total = match.sum(-1)[0].tolist()
    assert total != want, "match.sum() equals cumprod().sum() here; test cannot distinguish"
    print(f"OK  fault injection: summing matches instead gives {total[0]} for anchor 0 "
          f"-- CAUGHT (would over-credit by {total[0][3]-want[0][3]} on proposal 3)")

    # acc_len counts the always-committed anchor token
    al = acceptance_length(cum)[0]
    assert al.tolist() == [[v + 1 for v in row] for row in want], al.tolist()
    print(f"OK  acceptance_length adds the clean anchor token: max {al.max():.0f} of "
          f"n_mask={cfg.n_mask}, so it is on the benchmark's tok/iter scale")

    # ---- 2. discount makes early accepts worth more ---------------------------------
    early = torch.tensor([[[[1., 1., 0.]]]])      # accepted slots 0,1
    late = torch.tensor([[[[0., 0., 0.]]]])
    two_late = torch.tensor([[[[1., 0., 0.]]]])
    r_e, r_l, r_2 = (float(hard_reward(x, 0.9)) for x in (early, late, two_late))
    assert r_e > r_2 > r_l, (r_e, r_2, r_l)
    print(f"OK  hard_reward gamma=0.9: 2 accepts {r_e:.3f} > 1 accept {r_2:.3f} > none {r_l:.3f}")

    # ---- 3. ADVANTAGE IS PER-ANCHOR ------------------------------------------------
    # anchor 0 easy (high rewards), anchor 1 hard (low). Within each, one proposal is best.
    reward = torch.tensor([[[9., 9., 9., 9., 10.],      # easy anchor
                           [0., 0., 0., 0., 1.]]])     # hard anchor
    adv = grpo_advantage(reward)
    assert adv.shape == reward.shape
    # the BEST proposal of each anchor must get the same positive advantage, because each is
    # equally better than its own peers
    assert abs(float(adv[0, 0, 4]) - float(adv[0, 1, 4])) < 1e-5, adv
    assert float(adv[0, 0, 0]) < 0 and float(adv[0, 1, 0]) < 0
    print(f"OK  per-anchor baseline: best-of-easy adv {float(adv[0,0,4]):+.3f} == "
          f"best-of-hard adv {float(adv[0,1,4]):+.3f} -- difficulty cancels")
    # fault: pool across anchors
    flat = reward.reshape(1, -1)
    pooled = ((flat - flat.mean()) / flat.std()).reshape(1, 2, 5)
    assert abs(float(pooled[0, 0, 0]) - float(adv[0, 0, 0])) > 0.5, "pooling looks identical"
    print(f"OK  fault injection: pooled baseline gives a LOSING easy proposal "
          f"adv {float(pooled[0,0,0]):+.3f} vs correct {float(adv[0,0,0]):+.3f} "
          f"-- CAUGHT (pooling rewards landing on an easy anchor)")

    # ---- 4. log-prob is summed over SLOTS, and matches an explicit recompute ---------
    logits = torch.randn(B, A * ns, V)
    toks, lp = sample_proposals(logits, cfg, gen=torch.Generator().manual_seed(1))
    assert toks.shape == (B, A, G, ns), toks.shape
    assert lp.shape == (B, A, G), lp.shape
    ref = torch.zeros(B, A, G)
    lsm = F.log_softmax(logits.view(B, A, ns, V).float(), dim=-1)
    for a in range(A):
        for g in range(G):
            ref[0, a, g] = sum(lsm[0, a, m, toks[0, a, g, m]] for m in range(ns))
    assert torch.allclose(lp, ref, atol=1e-5), (lp - ref).abs().max()
    print(f"OK  proposal log-prob == sum over {ns} slots, checked elementwise "
          f"({A*G} proposals)")
    # fault: mean instead of sum
    assert not torch.allclose(lp, ref / ns, atol=1e-3), "mean and sum indistinguishable"
    print(f"OK  fault injection: mean-over-slots differs by "
          f"{(lp - ref/ns).abs().mean():.3f} nats -- CAUGHT")

    # scoring the SAME tokens with grad must reproduce the rollout log-prob exactly
    logits_g = logits.clone().requires_grad_(True)
    lp2 = proposal_logprob(logits_g, toks, cfg)
    assert torch.allclose(lp2, lp, atol=1e-6), (lp2 - lp).abs().max()
    print("OK  proposal_logprob reproduces sample_proposals' log-prob for fixed tokens "
          "(so the PPO ratio starts at exactly 1.0)")

    # ---- 5. PPO ratio and clipping ---------------------------------------------------
    old = lp.detach()
    # advantage for the ACTUAL sampled proposals, so this is the loss a real step sees
    _, cum_s = label_match_acceptance(toks, labels)
    adv_s = grpo_advantage(hard_reward(cum_s, cfg.gamma))                 # [B, A, G]
    assert adv_s.shape == (B, A, G), adv_s.shape
    loss0 = ppo_clip_loss(lp2, old, adv_s, clip_eps=0.2)
    assert torch.isfinite(loss0)
    ratio0 = (lp2 - old).exp()
    assert torch.allclose(ratio0, torch.ones_like(ratio0), atol=1e-5)
    print(f"OK  at rollout time ratio == 1.0 and loss is finite ({float(loss0):+.4f})")
    # a large positive advantage with a ratio pushed past 1+eps must be CLIPPED
    a_pos = torch.ones(1, 1, 1)
    far = ppo_clip_loss(torch.tensor([[[2.0]]]), torch.tensor([[[0.0]]]), a_pos, 0.2)
    near = ppo_clip_loss(torch.tensor([[[0.5]]]), torch.tensor([[[0.0]]]), a_pos, 0.2)
    assert abs(float(far) - float(-1.2)) < 1e-5, float(far)
    print(f"OK  clipping active: ratio e^2=7.39 with adv=+1 gives loss {float(far):+.3f} "
          f"(= -(1+eps)), not {float(-torch.tensor(2.0).exp()):+.3f}; "
          f"ratio e^0.5 unclipped gives {float(near):+.3f}")

    # ---- 6. A GROUP WITH NO REWARD VARIANCE CONTRIBUTES NO GRADIENT ------------------
    # Correct GRPO, not a bug: if all G proposals in an anchor score the same, the
    # group-relative advantage is 0 and there is nothing to learn from it. Asserted here
    # because it has a sharp practical consequence -- at low acceptance almost every group
    # is degenerate, so an adapter starting near zero acceptance gets almost no signal.
    # That is the cold-start problem dflash's train.py answers with --ground-truth-tokens
    # ("demonstration-augmented GRPO -- guaranteed maximum"); a v6 RL run needs the same
    # mitigation or it will look like RL simply not working.
    # built degenerate ON PURPOSE -- every proposal in every anchor misses slot 0, so all
    # G rewards in a group are identical. Relying on a random sample to be degenerate would
    # make this check pass or fail with the seed.
    dead = torch.zeros(B, A, G, ns, dtype=torch.long)          # token 0 matches no label
    _, cum_d = label_match_acceptance(dead, labels)
    adv_d = grpo_advantage(hard_reward(cum_d, cfg.gamma))
    assert float(adv_d.abs().max()) == 0.0, adv_d
    logits_d = torch.randn(B, A * ns, V, requires_grad=True)
    ppo_clip_loss(proposal_logprob(logits_d, dead, cfg),
                  proposal_logprob(logits_d, dead, cfg).detach(), adv_d, 0.2).backward()
    assert float(logits_d.grad.abs().max()) == 0.0
    print(f"OK  degenerate group (all G rewards equal): advantage 0 -> gradient EXACTLY 0. "
          f"Correct GRPO, and the reason a cold-start adapter needs demonstration "
          f"augmentation.")

    # ---- 7. a group WITH variance does produce gradient, on the right slots -----------
    logits_v = torch.randn(B, A * ns, V, requires_grad=True)
    lp_v = proposal_logprob(logits_v, tokens, cfg)          # hand-built varied proposals
    _, cum_v = label_match_acceptance(tokens, labels)
    adv_v = grpo_advantage(hard_reward(cum_v, cfg.gamma))
    assert float(adv_v.abs().max()) > 0.1, adv_v
    ppo_clip_loss(lp_v, lp_v.detach(), adv_v, 0.2).backward()
    g = logits_v.grad.view(B, A, ns, V)
    touched = (g != 0).any(-1)
    assert touched.all(), f"slots without gradient: {(~touched).nonzero().tolist()}"
    print(f"OK  group with reward variance (adv up to {float(adv_v.abs().max()):.2f}): "
          f"gradient reaches all {A*ns} slots, {(g != 0).sum().item()} of {g.numel()} "
          f"logit entries nonzero")

    print("\nALL rollout.py CPU TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
