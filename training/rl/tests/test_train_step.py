#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU smoke test for train_rl.run_train_step -- the real wiring, on a tiny model.

    PYTHONPATH=. python training/rl/tests/test_train_step.py

WHY THIS EXISTS. test_rollout.py checks the reward/advantage/PPO math on hand-built
tensors; this test covers the WIRING that math tests cannot see: setup_distributed's arity,
an unwrapped checkpoint, n_mask forwarded into Qwen3ForCausalLM.__init__, a CPU generator
handed to torch.multinomial on CUDA. It runs in seconds on CPU.

A real model class at an
absurd size, so shapes and dtypes and call signatures are exercised for real while the whole
thing still runs on a laptop. No from_pretrained, no tokenizer, no data file.
"""

from __future__ import annotations

import os
import sys
import types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from inference.dstreamer.modeling import (
    DiffSpecQwen3ForCausalLM,
)
from training.rl.train_rl import (
    make_batch, run_train_step, save_checkpoint,
)
from training.rl.rollout import V6RolloutConfig


def tiny_v6(n_mask: int = 4):
    from transformers import Qwen3Config
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=512, attn_implementation="eager",
    )
    cfg.n_adapter_layers = 2
    cfg.adapter_depth_map = None
    cfg.adapter_mlp_rank = 32
    cfg.adapter_q_heads = 4
    cfg._attn_implementation = "eager"
    m = DiffSpecQwen3ForCausalLM(cfg)
    m._init_adapter_weights()
    m.freeze_base_model()
    return m.to(torch.float32).eval()


def fake_args(**over):
    a = types.SimpleNamespace(
        n_mask=4, anchors_per_example=2, anchors_per_sequence=3, group_size=5,
        gamma=0.9, clip_eps=0.2, temperature=1.0, use_ground_truth_anchor=True,
        lambda_ce=0.0, max_grad_norm=1.0, _pad_id=0, max_seq=128, seed=0,
        fixed_anchors=False, _anchor_cache=None, _world=1,
        reward="hard", reward_topk=2, reward_lambda=0.5,
    )
    for k, v in over.items():
        setattr(a, k, v)
    return a


def main() -> int:
    torch.manual_seed(0)
    device = torch.device("cpu")
    v6 = tiny_v6()
    n_layers = v6.config.num_hidden_layers
    mask_id = v6.config.vocab_size - 1

    from training.sft.train_adapter import V6AdapterTrainStep
    step_mod = V6AdapterTrainStep(v6)

    args = fake_args()
    cfg = V6RolloutConfig(n_mask=args.n_mask, n_anchors=args.anchors_per_sequence,
                          group_size=args.group_size, temperature=args.temperature,
                          gamma=args.gamma)

    # sequences: (ids, prompt_len) -- load_completions' contract, without the file
    g = torch.Generator().manual_seed(0)
    sequences = [(torch.randint(1, 120, (60 + 7 * i,), generator=g), 8) for i in range(4)]

    n_ad_before = sum(p.numel() for p in v6.parameters() if p.requires_grad)
    print(f"OK  tiny v6 built: {n_ad_before/1e3:.1f}K trainable adapter params of "
          f"{sum(p.numel() for p in v6.parameters())/1e3:.1f}K total "
          f"(freeze_base_model works on a real instance)")

    # ---- 1. make_batch shapes -------------------------------------------------------
    ids, anchors, L, si = make_batch(sequences, 0, args.anchors_per_example,
                                     cfg.n_anchors, cfg.n_spec, args._pad_id, g, device)
    assert ids is not None, "make_batch found no usable sequence"
    assert ids.shape == (args.anchors_per_example, L), ids.shape
    assert anchors.shape == (args.anchors_per_example, cfg.n_anchors), anchors.shape
    assert si == args.anchors_per_example, si
    print(f"OK  make_batch: ids {tuple(ids.shape)}, anchors {tuple(anchors.shape)}, "
          f"L={L}, seq_idx advanced to {si}")

    # ---- 2. a real step runs, and MOVES the adapter --------------------------------
    opt = torch.optim.AdamW([p for p in v6.parameters() if p.requires_grad], lr=1e-3)
    before = {n: p.detach().clone() for n, p in v6.named_parameters() if p.requires_grad}
    frozen_before = {n: p.detach().clone()
                     for n, p in v6.named_parameters() if not p.requires_grad}

    sample_gen = torch.Generator().manual_seed(1)
    m, si = run_train_step(v6, step_mod, opt, sequences, 0, g, sample_gen, cfg, args,
                           device, torch.float32, mask_id, n_layers)

    assert m["n_anchors_done"] == args.anchors_per_example * cfg.n_anchors, m
    for k in ("loss", "tau", "tau_policy", "reward", "grad_norm", "ratio", "degen"):
        assert k in m, f"metric {k} missing"
        assert m[k] == m[k], f"metric {k} is NaN"
    print(f"OK  run_train_step: { {k: round(v, 4) for k, v in m.items()} }")

    # reward ablation: a NON-hard reward (combo) must flow through run_train_step end to end
    # (target-forward scorer -> advantage -> backward), producing finite metrics and a step.
    for rt in ("topk", "soft_prob", "combo"):
        args_r = fake_args(reward=rt, reward_topk=2, reward_lambda=0.5)
        mr, _ = run_train_step(v6, step_mod, opt, sequences, 0,
                               torch.Generator().manual_seed(0),
                               torch.Generator().manual_seed(1), cfg, args_r,
                               device, torch.float32, mask_id, n_layers)
        assert mr["n_anchors_done"] == args_r.anchors_per_example * cfg.n_anchors, (rt, mr)
        assert mr["reward"] == mr["reward"], (rt, "reward NaN")
        assert 1.0 <= mr["tau"] <= args_r.n_mask, (rt, mr["tau"])
        print(f"OK  run_train_step[--reward {rt}]: reward={mr['reward']:.4f} tau={mr['tau']:.3f}")


    # tau must be on the benchmark's scale: 1 <= tau <= n_mask
    assert 1.0 <= m["tau"] <= args.n_mask, m["tau"]
    print(f"OK  tau={m['tau']:.3f} within [1, n_mask={args.n_mask}] -- the committed-tokens "
          f"scale, not 'accepted drafts'")
    # ratio starts at exactly 1 (same tokens, params not yet moved when it was measured)
    assert abs(m["ratio"] - 1.0) < 1e-4, m["ratio"]
    print(f"OK  ratio={m['ratio']:.6f} == 1.0 at rollout time")

    n_moved = sum(1 for n, p in v6.named_parameters()
                  if p.requires_grad and not torch.equal(p.detach(), before[n]))
    assert n_moved > 0, "NO adapter parameter changed -- the optimizer step did nothing"
    print(f"OK  {n_moved}/{len(before)} adapter tensors moved")

    # ---- 3. THE TARGET MUST NOT MOVE. losslessness depends on it -------------------
    still = [n for n, p in v6.named_parameters()
             if not p.requires_grad and not torch.equal(p.detach(), frozen_before[n])]
    assert not still, f"FROZEN target parameters changed: {still[:3]}"
    print(f"OK  all {len(frozen_before)} frozen target tensors unchanged "
          f"(the verify path stays bit-exact)")

    # ---- 4. demonstration row is row 0 and is the reward ceiling -------------------
    args_nodemo = fake_args(use_ground_truth_anchor=False)
    m2, _ = run_train_step(v6, step_mod, opt, sequences, 0, torch.Generator().manual_seed(0),
                           torch.Generator().manual_seed(1), cfg, args_nodemo, device,
                           torch.float32, mask_id, n_layers)
    assert m2["tau"] == m2["tau_policy"], (m2["tau"], m2["tau_policy"])
    print(f"OK  --no-ground-truth-anchor: tau == tau_policy ({m2['tau']:.3f}); with the demo "
          f"row on, tau {m['tau']:.3f} >= tau_policy {m['tau_policy']:.3f} "
          f"({'strictly greater' if m['tau'] > m['tau_policy'] else 'equal here'})")
    assert m["tau"] >= m["tau_policy"] - 1e-6, (m["tau"], m["tau_policy"])

    # ---- 5. CE mix path runs (it reshapes logits against labels) -------------------
    args_ce = fake_args(lambda_ce=0.5)
    m3, _ = run_train_step(v6, step_mod, opt, sequences, 0, torch.Generator().manual_seed(0),
                           torch.Generator().manual_seed(1), cfg, args_ce, device,
                           torch.float32, mask_id, n_layers)
    assert m3["ce"] > 0, m3["ce"]
    print(f"OK  --lambda-ce 0.5 path: ce={m3['ce']:.4f} (logits/labels reshape agrees)")

    # ---- 6. too-short sequences -> n_anchors_done 0, no crash ---------------------
    # sample_anchors accepts p in [prompt_len-1, real_len-1-n_spec]. Too short means that
    # range is EMPTY: len 4 with prompt_len 2 gives lo=1 > hi=0. (len 5 does NOT qualify --
    # lo=hi=1, one valid anchor, which sample_anchors then draws A times with replacement.)
    too_short = [(torch.randint(1, 120, (4,), generator=g), 2)]
    from training.sft.train_adapter import sample_anchors
    assert sample_anchors(2, 4, cfg.n_spec, cfg.n_anchors, g) is None, \
        "fixture is not actually too short"
    ids_n, _, _, _ = make_batch(too_short, 0, args.anchors_per_example, cfg.n_anchors,
                                cfg.n_spec, args._pad_id, g, device)
    assert ids_n is None, "make_batch should give up when no sequence admits a window"
    m4, _ = run_train_step(v6, step_mod, opt, too_short, 0, g, sample_gen, cfg, args,
                           device, torch.float32, mask_id, n_layers)
    assert m4["n_anchors_done"] == 0, m4
    print("OK  all-too-short batch: make_batch returns None and run_train_step reports "
          "n_anchors_done=0 for the caller to skip -- no optimizer step on an undefined loss")

    # ---- 7. --fixed-anchors: the SAME windows every step ---------------------------
    # Without this the small-subset sanity check is meaningless -- fresh anchors per step mean the policy
    # never revisits a window, so tau measures generalisation across positions and stays flat
    # even when learning is working.
    one_seq = [sequences[0]]
    args_fx = fake_args(fixed_anchors=True, _anchor_cache={}, anchors_per_example=1)
    seen = []
    for _ in range(3):
        mf, _ = run_train_step(v6, step_mod, opt, one_seq, 0, g, sample_gen, cfg, args_fx,
                               device, torch.float32, mask_id, n_layers)
        seen.append(args_fx._anchor_cache[0].clone())
    assert all(torch.equal(seen[0], x) for x in seen[1:]), "anchors changed between steps"
    assert len(args_fx._anchor_cache) == 1, args_fx._anchor_cache.keys()
    print(f"OK  --fixed-anchors: same {cfg.n_anchors} windows across 3 steps "
          f"({seen[0].tolist()}) -- tau is now measured on a fixed set")

    # ---- 8. SELF-ROLLOUT: real anchors flow through make_batch and a real step ------
    # Buffer entries are 3-tuples (ids, prompt_len, real_anchors) from the decode loop's own
    # window boundaries. make_batch must use those verbatim instead of sampling uniformly --
    # using the wrong branch here silently reverts to uniform anchor sampling.
    from training.rl.self_rollout import (
        buffer_stats, derive_anchors,
    )
    real_anchors, _emits = derive_anchors([4, 4, 4, 4, 4], prompt_len=8, gen_len=40,
                                          n_spec=cfg.n_spec)
    assert real_anchors, real_anchors
    buf = [(torch.randint(1, 120, (48,), generator=g), 8, real_anchors) for _ in range(2)]
    ids_b, anch_b, L_b, _ = make_batch(buf, 0, args.anchors_per_example, cfg.n_anchors,
                                       cfg.n_spec, args._pad_id, g, device)
    assert ids_b is not None
    drawn = set(anch_b.flatten().tolist())
    assert drawn <= set(real_anchors), (
        f"make_batch invented anchors {drawn - set(real_anchors)} not in the real candidate "
        f"list {real_anchors} -- it took the uniform-sampling branch")
    print(f"OK  self-rollout 3-tuples: all drawn anchors {sorted(drawn)} come from the real "
          f"candidate list {real_anchors}")

    m5, _ = run_train_step(v6, step_mod, opt, buf, 0, g, sample_gen, cfg, args, device,
                           torch.float32, mask_id, n_layers)
    assert m5["n_anchors_done"] == args.anchors_per_example * cfg.n_anchors, m5
    assert 1.0 <= m5["tau"] <= args.n_mask, m5["tau"]
    print(f"OK  a real step on a self-rollout buffer: tau={m5['tau']:.3f}, "
          f"reward={m5['reward']:.3f}")

    st = buffer_stats(buf)
    assert st["buf_seqs"] == 2 and st["buf_anchors"] == 2 * len(real_anchors), st
    assert buffer_stats([])["buf_seqs"] == 0, "empty buffer must not divide by zero"
    print(f"OK  buffer_stats: {st}; empty buffer handled")

    # ---- 9. checkpoint round-trips in the format every consumer reads --------------
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        save_checkpoint(v6, Path(td), 7, args)
        blob = torch.load(Path(td) / "step_7" / "adapter.pt", map_location="cpu",
                          weights_only=False)
        assert set(blob) == {"step", "adapter", "config"}, set(blob)
        assert blob["step"] == 7
        sd = blob["adapter"]
        assert sd, "no adapter tensors saved"
        assert all(".adapter_layers." in k or k.startswith("model.adapter_norm") for k in sd)
        # and it must load back into a fresh model
        fresh = tiny_v6()
        _, unexpected = fresh.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        print(f"OK  checkpoint: {{step, adapter, config}} wrapper, {len(sd)} adapter tensors, "
              f"reloads into a fresh model with no unexpected keys")

    print("\nALL v6 RL TRAIN-STEP SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
