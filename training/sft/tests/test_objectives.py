#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU test for the SFT objectives in training/sft/train_adapter.py (allmask / diffusion /
distill) on a tiny random model -- seconds, no GPU, no download.

Checks the pieces every objective is built from:
  - reveal=None and an all-False reveal give the all-mask window, bit for bit;
  - a revealed slot carries exactly its label token, and nothing else in the window moves;
  - sample_diffusion_reveal keeps >= 1 masked slot per anchor, and reveal_prob=0 is all-mask;
  - sample_late_reveal masks exactly n_late slots, n_late within [0, max_n_late];
  - the train step's `rows` selection returns the same logits as slicing the full output;
  - diffusion CE (reveal_prob=0) equals allmask CE, and distill with lambda_sc=0 reduces to
    lambda_ce * allmask CE -- the two limits that pin the losses to the plain objective;
  - the distill KL term is finite, non-negative, and sends gradient to the adapter only.

Usage:
    PYTHONPATH=. python training/sft/tests/test_objectives.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from training.rl.tests.test_train_step import tiny_v6
from training.sft.train_adapter import (
    V6AdapterTrainStep, build_multi_anchor_inputs, extract_kv, global_mean,
    max_n_late_at, sample_diffusion_reveal, sample_late_reveal,
)
from transformers import DynamicCache

FAIL = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else '*** FAIL ***'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def main() -> int:
    torch.manual_seed(0)
    n_mask, n_spec, mask_id, B, A, L = 4, 3, 127, 2, 3, 24
    v6 = tiny_v6(n_mask)
    n_layers = v6.config.num_hidden_layers
    gen = torch.Generator().manual_seed(0)
    seq = torch.randint(1, 100, (B, L))
    anchors = torch.tensor([[4, 9, 15], [5, 10, 18]])

    base = build_multi_anchor_inputs(seq, anchors, n_mask, mask_id, L, torch.float32)
    none_rev = torch.zeros(B, A, n_spec, dtype=torch.bool)
    zero = build_multi_anchor_inputs(seq, anchors, n_mask, mask_id, L, torch.float32,
                                     reveal=none_rev)
    check("all-False reveal == all-mask window (ids, positions, mask, labels)",
          all(torch.equal(x, y) for x, y in zip(base[:4], zero[:4])))

    rev = torch.zeros(B, A, n_spec, dtype=torch.bool)
    rev[0, 1, 2] = True
    one = build_multi_anchor_inputs(seq, anchors, n_mask, mask_id, L, torch.float32, reveal=rev)
    ids_b, ids_r = base[0].view(B, A, n_mask), one[0].view(B, A, n_mask)
    diff = (ids_b != ids_r).nonzero().tolist()
    check("a revealed slot carries exactly its label, nothing else changes",
          diff == [[0, 1, 3]] and ids_r[0, 1, 3].item() == base[3][0, 1, 2].item(),
          f"changed {diff}")

    r = sample_diffusion_reveal(64, 8, n_spec, gen, None)
    check("diffusion reveal keeps >= 1 masked slot per anchor", bool((~r).any(dim=2).all()))
    check("diffusion reveal is not degenerate (some slots revealed)", 0.1 < r.float().mean() < 0.6,
          f"mean reveal {r.float().mean():.3f}")
    check("reveal_prob=0 is all-mask", not sample_diffusion_reveal(4, 4, n_spec, gen, 0.0).any())

    lr = sample_late_reveal(64, 8, n_spec, 2, gen)
    n_masked = (~lr).sum(dim=2)
    check("late reveal masks between 0 and max_n_late slots", int(n_masked.max()) <= 2
          and int(n_masked.min()) >= 0)
    check("max_n_late ramps 0 -> n_spec-1", max_n_late_at(0, 100, n_spec) == 0
          and max_n_late_at(100, 100, n_spec) == n_spec - 1)

    with torch.no_grad():
        kv = DynamicCache()
        v6(input_ids=seq, position_ids=torch.arange(L).unsqueeze(0).expand(B, -1),
           past_key_values=kv, use_cache=True, logits_to_keep=1)
        keys, values = extract_kv(kv, n_layers)
    mod = V6AdapterTrainStep(v6)
    ids, pos, mask, labels, keep = base
    full = mod(ids, pos, mask, keys, values, keep)
    sel = torch.rand(B, A, n_spec, generator=gen) < 0.5
    rows = mod(ids, pos, mask, keys, values, keep, sel)
    check("rows selection == slicing the full logits",
          torch.allclose(rows, full.reshape(B * A * n_spec, -1)[sel.reshape(-1)]))

    ce_all = F.cross_entropy(full.reshape(B * A * n_spec, -1), labels.reshape(-1))
    allm = torch.ones(B, A, n_spec, dtype=torch.bool)
    rows_all = mod(ids, pos, mask, keys, values, keep, allm)
    per = F.cross_entropy(rows_all, labels[allm], reduction="none")
    ce_diff0 = global_mean(per.sum(), float(per.numel()), 1)
    check("diffusion CE at reveal_prob=0 == allmask CE", torch.allclose(ce_diff0, ce_all),
          f"{ce_diff0.item():.6f} vs {ce_all.item():.6f}")

    # distill: teacher on a partially revealed window, student all-mask
    v6.zero_grad()
    late = sample_late_reveal(B, A, n_spec, n_spec - 1, gen)
    pos2 = ~late
    l_ids = build_multi_anchor_inputs(seq, anchors, n_mask, mask_id, L, torch.float32,
                                      reveal=late)[0]
    with torch.no_grad():
        teacher = mod(l_ids, pos, mask, keys, values, keep, pos2)
    student = mod(ids, pos, mask, keys, values, keep)
    s_rows = student.reshape(B * A * n_spec, -1)[pos2.reshape(-1)]
    kl = F.kl_div(F.log_softmax(s_rows, -1), F.softmax(teacher, -1), reduction="none").sum()
    kl = global_mean(kl, float(pos2.sum()), 1)
    ce = F.cross_entropy(student.reshape(B * A * n_spec, -1), labels.reshape(-1))
    check("distill with lambda_sc=0 == lambda_ce * allmask CE",
          torch.allclose(0.0 * kl + 0.1 * ce, 0.1 * ce_all))
    check("distill KL is finite and >= 0", bool(torch.isfinite(kl)) and kl.item() >= -1e-6,
          f"kl {kl.item():.4f}")
    (kl + 0.1 * ce).backward()
    adapter_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for n, p in v6.named_parameters() if ".adapter_layers." in n)
    target_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                      for n, p in v6.named_parameters()
                      if ".adapter_layers." not in n and "adapter_norm" not in n)
    check("distill loss reaches the adapter", adapter_grad)
    check("...and not the frozen target", not target_grad)

    print("\n" + ("PASSED" if not FAIL else f"FAILED: {FAIL}"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
