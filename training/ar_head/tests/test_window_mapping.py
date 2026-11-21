#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""CPU test for the AR-head window mapping: prev_tokens / labels / slot-feature alignment.

The AR head must draft slot m from (slot feature m, token at m-1). If prev_tokens is off by one,
or the MASK-slot slice is wrong, loss still converges but real acceptance is capped -- the exact
silent failure mode train_adapter warns about. This checks the mapping against a hand-built seq.

    PYTHONPATH=. python training/ar_head/tests/test_window_mapping.py
"""

from __future__ import annotations

import torch

from training.sft.train_adapter import build_multi_anchor_inputs
from training.ar_head.train_arhead import _prev_tokens


def main() -> int:
    # one sequence 0,1,2,...,19 ; two anchors at positions 5 and 10 ; window n_mask=4 (n_spec=3)
    n_mask = 4
    n_spec = n_mask - 1
    seq = torch.arange(20).unsqueeze(0)                       # [1, 20], token id == position
    anchors = torch.tensor([[5, 10]])                        # [1, 2]
    mask_id = 999
    L = seq.shape[1]

    a_ids, a_pos, a_mask, labels, keep = build_multi_anchor_inputs(
        seq, anchors, n_mask, mask_id, L, torch.float32)

    # labels[a, m] must be seq[p+1+m] = p+1+m (token id == position)
    exp_labels = torch.tensor([[[6, 7, 8], [11, 12, 13]]])
    assert torch.equal(labels, exp_labels), (labels, exp_labels)
    print("[1] labels ok:", labels.tolist())

    # slot-0 of each anchor carries the real anchor token seq[p]; MASK slots carry mask_id
    anchor_tok = a_ids[:, 0::n_mask]                          # [1, 2]
    assert torch.equal(anchor_tok, torch.tensor([[5, 10]])), anchor_tok
    mask_slots = a_ids.view(1, 2, n_mask)[:, :, 1:]
    assert (mask_slots == mask_id).all(), mask_slots
    print("[2] anchor tokens ok:", anchor_tok.tolist(), " MASK slots all mask_id")

    # prev_tokens[a, 0] = anchor token p ; prev_tokens[a, m>0] = label[m-1] = p+m
    prev = _prev_tokens(a_ids, labels, n_mask).view(1, 2, n_spec)
    exp_prev = torch.tensor([[[5, 6, 7], [10, 11, 12]]])
    assert torch.equal(prev, exp_prev), (prev, exp_prev)
    print("[3] prev_tokens ok:", prev.tolist())

    # the drafting chain: at slot m the head sees prev=p+m and must predict label=p+1+m,
    # i.e. prev and label are offset by exactly one -> a clean next-token target per slot.
    assert torch.equal(labels, prev + 1), "prev/label must be offset by exactly 1"
    print("[4] prev/label offset == 1 for every slot (next-token alignment)")

    print("\nALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
