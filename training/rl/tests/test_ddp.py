#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""2-rank DDP test for training/rl/train_rl.py, on CPU/gloo. Catches the deadlocks, not the math.

    PYTHONPATH=. torchrun --nproc_per_node 2 --standalone training/rl/tests/test_ddp.py

WHAT THIS IS FOR. The DDP failure modes are all silent or hanging, never a clean traceback:

  * A RANK THAT SKIPS ALONE HANGS THE JOB. DDP's backward is a collective. If one rank
    returns early on a too-short batch while the others call backward, they block in the
    all-reduce forever -- no error, no output, just a dead job burning 8 GPUs. Checked below
    by giving rank 1 nothing usable and asserting BOTH ranks skip.
  * GRADIENTS NOT SYNCED. If the adapter were called outside the DDP wrapper, each rank
    would apply its own local gradients and the ranks would silently diverge into different
    models. Checked by asserting every adapter tensor is bit-identical across ranks after a
    step on DIFFERENT data per rank.
  * THE FROZEN TARGET DRIFTING, which would break the losslessness invariant.

gloo/CPU is deliberate: it exercises the same collectives and the same DDP reducer as nccl,
and it runs anywhere. A test that needs 2 GPUs is a test nobody runs.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))

from training.rl.tests.test_train_step import (
    fake_args, tiny_v6,
)
from training.sft.train_adapter import V6AdapterTrainStep
from training.rl.train_rl import run_train_step
from training.rl.rollout import V6RolloutConfig


def all_ranks_agree(t: torch.Tensor) -> bool:
    """True iff every rank holds a bit-identical tensor."""
    gathered = [torch.zeros_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, t)
    return all(torch.equal(gathered[0], x) for x in gathered[1:])


def main() -> int:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2, f"run with --nproc_per_node 2 (got {world})"
    device = torch.device("cpu")

    torch.manual_seed(0)                       # identical init on both ranks
    v6 = tiny_v6()
    step_mod = torch.nn.parallel.DistributedDataParallel(V6AdapterTrainStep(v6))

    args = fake_args(_world=world, anchors_per_example=1)
    cfg = V6RolloutConfig(n_mask=args.n_mask, n_anchors=args.anchors_per_sequence,
                          group_size=args.group_size, temperature=args.temperature,
                          gamma=args.gamma)
    mask_id = v6.config.vocab_size - 1
    n_layers = v6.config.num_hidden_layers

    if rank == 0:
        print(f"[ddp] world={world}, gloo, tiny v6 "
              f"({sum(p.numel() for p in v6.parameters() if p.requires_grad)/1e3:.1f}K "
              f"trainable)", flush=True)

    # Parameters must START identical, or nothing downstream means anything.
    for n, p in v6.named_parameters():
        assert all_ranks_agree(p.detach()), f"ranks disagree on {n} BEFORE any step"
    if rank == 0:
        print("OK  all parameters bit-identical across ranks at init", flush=True)

    # ---- 1. a step on DIFFERENT data per rank must leave the ranks IDENTICAL ---------
    # This is the whole point of DDP. Disjoint shards, exactly as main() builds them.
    g = torch.Generator().manual_seed(0)
    allseq = [(torch.randint(1, 120, (60 + 7 * i,), generator=g), 8) for i in range(4)]
    shard = allseq[rank::world]
    assert len(shard) == 2, len(shard)

    opt = torch.optim.AdamW([p for p in v6.parameters() if p.requires_grad], lr=1e-3)
    frozen_before = {n: p.detach().clone()
                     for n, p in v6.named_parameters() if not p.requires_grad}
    before = {n: p.detach().clone() for n, p in v6.named_parameters() if p.requires_grad}

    m, _ = run_train_step(v6, step_mod, opt, shard, 0, torch.Generator().manual_seed(rank),
                          torch.Generator().manual_seed(100 + rank), cfg, args, device,
                          torch.float32, mask_id, n_layers)

    moved = [n for n, p in v6.named_parameters()
             if p.requires_grad and not torch.equal(p.detach(), before[n])]
    assert moved, "no adapter parameter moved"
    disagree = [n for n, p in v6.named_parameters()
                if p.requires_grad and not all_ranks_agree(p.detach())]
    assert not disagree, (
        f"RANKS DIVERGED on {len(disagree)} adapter tensors, e.g. {disagree[:3]} -- "
        f"gradients were not synced, so the adapter is being called outside the DDP wrapper")
    if rank == 0:
        print(f"OK  after one step on DISJOINT shards: {len(moved)} adapter tensors moved "
              f"and ALL remain bit-identical across ranks (gradients really are synced)",
              flush=True)

    # ---- 2. the frozen target must not have moved on either rank -------------------
    drifted = [n for n, p in v6.named_parameters()
               if not p.requires_grad and not torch.equal(p.detach(), frozen_before[n])]
    assert not drifted, f"FROZEN target changed: {drifted[:3]}"
    if rank == 0:
        print(f"OK  all {len(frozen_before)} frozen target tensors unchanged on both ranks",
              flush=True)

    # ---- 3. metrics are all-reduced, so both ranks log the SAME number -------------
    for k in ("tau", "tau_policy", "reward", "loss"):
        t = torch.tensor([m[k]], dtype=torch.float64)
        assert all_ranks_agree(t), f"metric {k} differs across ranks: not all-reduced"
    if rank == 0:
        print(f"OK  metrics all-reduced -- both ranks report tau={m['tau']:.4f}, "
              f"reward={m['reward']:.4f} (the job's mean, not one shard's)", flush=True)
    assert m["n_anchors_done"] == world * args.anchors_per_example * cfg.n_anchors, m
    if rank == 0:
        print(f"OK  n_anchors_done={m['n_anchors_done']} is SUMMED across ranks, not averaged",
              flush=True)

    # ---- 4. THE DEADLOCK CASE: rank 1 has nothing usable ---------------------------
    # Without the collective skip this call hangs forever instead of failing. Reaching the
    # print below at all is the assertion.
    lopsided = shard if rank == 0 else [(torch.randint(1, 120, (4,), generator=g), 2)]
    m2, _ = run_train_step(v6, step_mod, opt, lopsided, 0,
                           torch.Generator().manual_seed(rank),
                           torch.Generator().manual_seed(200 + rank), cfg, args, device,
                           torch.float32, mask_id, n_layers)
    assert m2["n_anchors_done"] == 0, (
        f"rank {rank} did NOT skip (n_anchors_done={m2['n_anchors_done']}) while its peer had "
        f"nothing usable -- the ranks disagreed on whether to run backward")
    if rank == 0:
        print("OK  one rank with no usable sequence => BOTH ranks skip, no hang "
              "(this is the failure that silently wedges an 8-GPU job)", flush=True)

    dist.barrier()
    if rank == 0:
        print("\nALL v6 RL DDP TESTS PASSED", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
