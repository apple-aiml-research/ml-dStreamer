#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU test for training/rlvr/train_rlvr.py -- tiny fp64 model, seconds, no GPU.

FSDP2 sharding itself needs multiple GPUs and is not exercised here. What is checked:
  - argument validation for the three modes;
  - split_params freezes the adapter for ar/frozen and trains it for online;
  - rollout() in each mode: ar/frozen/online produce the same completions at the same
    seed (lossless), and only online collects spec_log;
  - spec_log/anchor_pos line up with what build_ground_truth_pairs and
    adapter_window_loss reconstruct;
  - the adapter loss writes gradient only to the adapter (plus the shared embed_tokens/
    lm_head), and the target GRPO loss only to the target.

Usage:
    PYTHONPATH=. python training/rlvr/tests/test_train_rlvr.py
"""

from __future__ import annotations

import random

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from training.rlvr.train_rlvr import (
    _is_adapter_param,
    adapter_window_loss,
    build_ground_truth_pairs,
    parse_args,
    per_row_acc_len,
    real_window_counts,
    rollout,
    score_and_backward_target,
    split_params,
)

FAIL = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else '*** FAIL ***'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def tiny_cfg(n_layers=4, n_adapter_layers=2, mlp_rank=16):
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=512,
    )
    cfg.n_adapter_layers = n_adapter_layers
    cfg.adapter_depth_map = None
    cfg.adapter_mlp_rank = mlp_rank
    cfg.adapter_q_heads = 2
    return cfg


def build(dtype, seed=0):
    torch.manual_seed(seed)
    m = DiffSpecQwen3ForCausalLM(tiny_cfg())
    return m.to(dtype).eval()


def main():
    dtype, device = torch.float64, torch.device("cpu")
    B, G, K, n_mask, T = 2, 2, 4, 4, 20
    mask_id, pad_id, eos_id = 62, 0, 63
    prompts = [[7, 9, 11, 13], [7, 9, 11, 13, 15, 17]]
    L_max = max(len(p) for p in prompts)
    cache = L_max + T + 2 * K

    print(f"\n{'='*78}")
    print("  train_rlvr.py test -- tiny model, CPU")
    print(f"{'='*78}")

    m = build(dtype)
    spec_fn = m.forward_spec   # plain, no FSDP2 wrapper -- CPU has no FSDP2 at all;
                                # the FSDP2 unshard/reshard mechanism itself is GPU-only.

    # ---- parse_args: mode/flag validation ----
    def rejects(argv):
        try:
            parse_args(argv)
        except SystemExit:
            return True
        return False
    check("parse_args: --mode frozen without --adapter-ckpt is rejected",
          rejects(["--mode", "frozen"]))
    check("parse_args: --mode ar with the shadow check needs --adapter-ckpt",
          rejects(["--mode", "ar"]))
    check("parse_args: --mode ar without the shadow check needs no adapter",
          not rejects(["--mode", "ar", "--verify-lossless-every", "0"]))
    check("parse_args: --freeze-target outside online is rejected",
          rejects(["--mode", "frozen", "--adapter-ckpt", "x.pt", "--freeze-target"]))
    check("parse_args: --single-prompt requires --batch-size 1",
          rejects(["--mode", "online", "--adapter-ckpt", "x.pt", "--single-prompt",
                   "--batch-size", "2"]))
    check("parse_args: online + --freeze-target + --single-prompt is accepted",
          not rejects(["--mode", "online", "--adapter-ckpt", "x.pt", "--single-prompt",
                       "--freeze-target"]))

    # ---- split_params: adapter frozen for ar/frozen, trained for online ----
    target_params, adapter_params = split_params(m, train_adapter=False)
    check("split_params(train_adapter=False): adapter frozen, target trainable",
          all(p_.requires_grad != _is_adapter_param(n) for n, p_ in m.named_parameters()))
    target_params, adapter_params = split_params(m, train_adapter=True)
    check("split_params(train_adapter=True): every param requires_grad",
          all(p_.requires_grad for p_ in m.parameters()))
    check("split_params: partition covers every param exactly once",
          len(target_params) + len(adapter_params) == len(list(m.parameters())))
    check("split_params: adapter_params are exactly the adapter params",
          len(adapter_params) == sum(_is_adapter_param(n) for n, _ in m.named_parameters())
          and all(any(p_ is ap for ap in adapter_params)
                  for n, p_ in m.named_parameters() if _is_adapter_param(n)))

    # ---- rollout: the three modes agree (lossless) and log what they should ----
    prompt_ids_list = [p for p in prompts for _ in range(G)]
    with torch.no_grad():
        by_mode = {mode: rollout(mode, m, spec_fn, prompt_ids_list, mask_id, K, n_mask, T,
                                 eos_id, device, dtype, cache, L_max, temperature=1.0, seed=0)
                   for mode in ("ar", "frozen", "online")}
    check("rollout: ar logs neither emit_log nor spec_log",
          by_mode["ar"][2] is None and by_mode["ar"][3] is None)
    check("rollout: frozen logs emit_log but not spec_log",
          by_mode["frozen"][2] is not None and by_mode["frozen"][3] is None)
    check("rollout: ar, frozen and online give identical completions at the same seed",
          by_mode["ar"][0] == by_mode["frozen"][0] == by_mode["online"][0])

    # ---- rollout(online): spec_log populated, shapes sane, anchor_pos present ----
    comps, timing, emit_log, spec_log = by_mode["online"]
    check("rollout(online): emit_log and spec_log have the same window count",
          len(emit_log) == len(spec_log), f"emit={len(emit_log)} spec={len(spec_log)}")
    n_spec_used = min(n_mask - 1, K - 1)
    check("rollout(online): each spec_log window has one entry per row with "
          "the right draft_logits shape and an anchor_pos",
          all(len(w) == len(prompt_ids_list) for w in spec_log)
          and all(rec["draft_logits"].shape == (n_spec_used, m.config.vocab_size)
                  and "anchor_pos" in rec
                  for w in spec_log for rec in w),
          f"n_spec_used={n_spec_used}")
    check("rollout(online): ctx_tokens grows monotonically across windows per row",
          all(len(spec_log[w][b]["ctx_tokens"]) <= len(spec_log[w + 1][b]["ctx_tokens"])
              for w in range(len(spec_log) - 1) for b in range(len(prompt_ids_list))))
    check("rollout(online): anchor_pos is non-decreasing across windows per row "
          "(each window's draft lands further into the eventual completion than the "
          "last)",
          all(spec_log[w][b]["anchor_pos"] <= spec_log[w + 1][b]["anchor_pos"]
              for w in range(len(spec_log) - 1) for b in range(len(prompt_ids_list))))

    # ---- real_window_counts / per_row_acc_len agree on window accounting ----
    counts = real_window_counts(comps, emit_log)
    row_lens = per_row_acc_len(comps, emit_log)
    check("real_window_counts: one count per row, all >= 0 and <= total windows",
          len(counts) == len(comps) and all(0 <= c <= len(emit_log) for c in counts),
          f"counts={counts}")
    check("per_row_acc_len: finite, non-negative per row", all(v == v and v >= 0 for v in row_lens))

    # ---- build_ground_truth_pairs: the core data construction ----
    rng = random.Random(0)
    n_collect = 3
    pairs = build_ground_truth_pairs(spec_log, emit_log, comps, n_collect, rng, pad_id)
    check("build_ground_truth_pairs: collected at least one window (rollout had real "
          "generation)", pairs is not None)
    N = pairs["draft_logits"].shape[0]
    check("build_ground_truth_pairs: never exceeds n_collect per row",
          N <= n_collect * len(comps))
    check("build_ground_truth_pairs: all required fields present with consistent shapes",
          pairs["ground_truth"].shape == (N, n_spec_used)
          and pairs["valid_mask"].shape == (N, n_spec_used)
          and pairs["reward_gt"].shape == (N,)
          and pairs["reward_draft"].shape == (N,)
          and len(pairs["ctx_tokens_list"]) == N)
    check("build_ground_truth_pairs: reward_gt >= reward_draft always (ground truth "
          "is 'fully accepted' by construction, the adapter's own draft can only "
          "match it or fall short)",
          bool((pairs["reward_gt"] >= pairs["reward_draft"]).all()),
          f"reward_gt={pairs['reward_gt'].tolist()} reward_draft={pairs['reward_draft'].tolist()}")
    check("build_ground_truth_pairs: reward_gt equals the valid_mask's own count "
          "(ground truth 'reward' is just how many real continuation tokens exist)",
          torch.equal(pairs["reward_gt"], pairs["valid_mask"].sum(-1).float()))
    check("build_ground_truth_pairs: reward_draft never exceeds Ks or reward_gt",
          bool((pairs["reward_draft"] <= n_spec_used).all())
          and bool((pairs["reward_draft"] <= pairs["reward_gt"]).all()))

    # ---- adapter_window_loss: THE critical alignment check ----
    # Backward happens INSIDE adapter_window_loss, once per micro_batch chunk (see
    # its docstring) -- the return values are plain floats, not a backward-able tensor.
    # Run it twice from the SAME zero-grad state: once with micro_batch=N (single
    # chunk, i.e. un-chunked) and once with micro_batch=1 (full chunking, the
    # default) -- loss AND resulting gradients must match,
    # since the per-chunk normalization (.sum()/N, not .mean()/n_mb) exists specifically
    # to make repeated .backward() calls sum to the same total as one un-chunked call.
    N_pairs = pairs["draft_logits"].shape[0]

    m.zero_grad()
    loss_full, loss_pref_full, loss_kl_full = adapter_window_loss(
        m, spec_fn, pairs, kl_weight=1.0, mask_id=mask_id, n_mask=n_mask, K=K,
        pad_id=pad_id, device=device, dtype=dtype, micro_batch=N_pairs)
    grad_full = {n: p_.grad.clone() for n, p_ in m.named_parameters() if p_.grad is not None}
    check("adapter_window_loss: loss is finite (micro_batch=N)",
          loss_full == loss_full and abs(loss_full) < float("inf"),
          f"loss={loss_full} pref={loss_pref_full} kl={loss_kl_full}")
    check("adapter_window_loss: KL term is non-negative (true KL divergence)",
          loss_kl_full >= -1e-8, f"loss_kl={loss_kl_full}")

    m.zero_grad()
    loss_chunked, loss_pref_chunked, loss_kl_chunked = adapter_window_loss(
        m, spec_fn, pairs, kl_weight=1.0, mask_id=mask_id, n_mask=n_mask, K=K,
        pad_id=pad_id, device=device, dtype=dtype, micro_batch=1)
    check("adapter_window_loss: micro_batch=1 gives the SAME total loss as "
          "micro_batch=N (chunk-normalization correctness)",
          abs(loss_chunked - loss_full) < 1e-6,
          f"full={loss_full} chunked={loss_chunked}")
    check("adapter_window_loss: micro_batch=1 gives the SAME loss_pref/loss_kl as "
          "micro_batch=N",
          abs(loss_pref_chunked - loss_pref_full) < 1e-6
          and abs(loss_kl_chunked - loss_kl_full) < 1e-6,
          f"pref full={loss_pref_full} chunked={loss_pref_chunked}  "
          f"kl full={loss_kl_full} chunked={loss_kl_chunked}")
    grads_match = all(
        n in grad_full and torch.allclose(p_.grad, grad_full[n], atol=1e-6)
        for n, p_ in m.named_parameters() if p_.grad is not None)
    check("adapter_window_loss: micro_batch=1 produces the SAME gradients as "
          "micro_batch=N (not just the same scalar loss)", grads_match)

    adapter_grad_nonzero = any(
        p_.grad is not None and torch.any(p_.grad != 0) for n, p_ in m.named_parameters()
        if _is_adapter_param(n))
    # lm_head AND embed_tokens are EXCLUDED here deliberately -- both are modules the
    # TARGET's own forward() uses that forward_spec's _run_adapter ALSO calls directly
    # (self.embed_tokens(mask_ids) to embed the pending+MASK tokens, self.lm_head(h)
    # to produce spec_logits) -- same shared-module instances, not copies, so this
    # loss legitimately produces gradient on both (see adapter_window_loss's NOTE).
    # Only the actual target STACK (the DiffSpecQwen3TargetLayer modules + final norm)
    # must stay untouched -- those never appear in this loss's graph (the teacher-forced
    # prefill that touches them runs entirely under torch.no_grad()).
    target_layers_grad_zero = all(
        (p_.grad is None or torch.all(p_.grad == 0)) for n, p_ in m.named_parameters()
        if not _is_adapter_param(n)
        and not n.startswith("lm_head")
        and not n.startswith("model.embed_tokens"))
    check("adapter_window_loss: ADAPTER params got a REAL gradient", adapter_grad_nonzero)
    check("adapter_window_loss: TARGET LAYER params (excl. shared lm_head/embed_tokens) "
          "got NO gradient (this loss must only ever update the adapter + the two "
          "shared modules)", target_layers_grad_zero)

    # ---- sanity: reward_gt == reward_draft for every pair -> preference loss is exactly
    # zero (group-of-2 advantage is (r-mean)/std with r-mean==0 for both entries) ----
    m.zero_grad()
    equal_reward_pairs = dict(pairs)
    equal_reward_pairs["reward_draft"] = pairs["reward_gt"].clone()
    _, loss_pref_equal, _ = adapter_window_loss(
        m, spec_fn, equal_reward_pairs, kl_weight=0.0, mask_id=mask_id, n_mask=n_mask,
        K=K, pad_id=pad_id, device=device, dtype=dtype, micro_batch=1)
    check("adapter_window_loss: reward_gt == reward_draft -> preference loss is exactly "
          "zero (zero advantage on both paths of the group-of-2)",
          abs(loss_pref_equal) < 1e-10, f"loss_pref={loss_pref_equal}")


    # ---- score_and_backward_target: still target-only, unaffected by the adapter path ----
    m.zero_grad()
    target_advantages = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=dtype)
    t_loss, fwd_ms, bwd_ms = score_and_backward_target(
        m, prompt_ids_list, comps, target_advantages, L_max, pad_id, device, dtype, micro_batch=2)
    check("score_and_backward_target: loss is finite", torch.isfinite(torch.tensor(t_loss)).item())
    target_grad_nonzero = any(
        p_.grad is not None and torch.any(p_.grad != 0) for n, p_ in m.named_parameters()
        if not _is_adapter_param(n))
    adapter_grad_zero_from_target = all(
        (p_.grad is None or torch.all(p_.grad == 0)) for n, p_ in m.named_parameters()
        if _is_adapter_param(n))
    check("score_and_backward_target: TARGET params got a REAL gradient", target_grad_nonzero)
    check("score_and_backward_target: ADAPTER params got NO gradient from the target's "
          "own loss", adapter_grad_zero_from_target)

    print(f"\n{'='*78}")
    if FAIL:
        print(f"  *** FAILED: {FAIL}")
    else:
        print("  PASSED")
    print(f"{'='*78}\n")
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
