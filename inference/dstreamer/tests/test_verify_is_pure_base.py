#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The verify path must be bit-exact with vanilla Qwen3. This is WHY the scheme is safe.

verify_exactness.py shows losslessness EMPIRICALLY: run both decoders, compare tokens, get
zero divergences. That is the end-to-end evidence, but it is a measurement -- it holds for
the prompts tested and says nothing about the ones that were not.

This test proves the STRUCTURAL reason behind it. The adapter never touches the verify
path: MASK tokens run through adapter-owned layers and cross-attend to the target's KV,
but they write nothing back to the target cache and no adapter parameter appears in the
target forward. So the verify logits must be bit-exact -- not close, EXACTLY equal -- to
what a stock Qwen3ForCausalLM produces on the same tokens.

That makes losslessness a property of the architecture rather than a lucky empirical
result: the adapter can only ever PROPOSE tokens; the target alone decides which survive.
If this test fails, some adapter weight has leaked into the target path and no amount of
passing end-to-end comparison would make the scheme trustworthy.

fp64 and an exact `== 0.0`, deliberately. A tolerance here would hide precisely the bug
this is looking for: a small contamination of the target path is still contamination.

Usage (from the repo root):
    PYTHONPATH=. python inference/dstreamer/tests/test_verify_is_pure_base.py
"""

from __future__ import annotations

import argparse

import torch
from transformers import Qwen3ForCausalLM
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject-bug", action="store_true",
                    help="Perturb one target weight, to prove this test can fail. A "
                         "bit-exactness check that cannot go red proves nothing.")
    args = ap.parse_args()
    dtype = torch.float64

    print(f"\n{'='*74}")
    print(f"  VERIFY PATH == VANILLA QWEN3   (bit-exact, {dtype})")
    if args.inject_bug:
        print(f"  FAULT INJECTED -- this run MUST FAIL")
    print(f"{'='*74}")

    torch.manual_seed(0)
    cfg = tiny_cfg()
    ds_model = DiffSpecQwen3ForCausalLM(cfg).to(dtype).eval()

    # The target-stack parameter NAMES match vanilla Qwen3 exactly -- that is deliberate,
    # and it is what lets a stock checkpoint load into this model unchanged. So building
    # the reference is a direct state_dict transplant with the adapter keys dropped.
    base_cfg = Qwen3Config(
        vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size, num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, max_position_embeddings=cfg.max_position_embeddings,
    )
    base = Qwen3ForCausalLM(base_cfg).to(dtype).eval()
    sd = ds_model.state_dict()
    tgt = {k: v for k, v in sd.items()
           if ".adapter_layers." not in k and not k.startswith("model.adapter_norm")}
    missing, unexpected = base.load_state_dict(tgt, strict=False)

    n_adapter = len(sd) - len(tgt)
    print(f"\n  target-stack tensors transplanted : {len(tgt)}")
    print(f"  adapter tensors excluded          : {n_adapter}")
    ok_keys = not list(missing)
    print(f"  {'PASS' if ok_keys else '*** FAIL ***'}  vanilla Qwen3 needs no key the "
          f"target stack lacks" + ("" if ok_keys else f"   missing {missing[:5]}"))
    ok_adapter = n_adapter > 0
    print(f"  {'PASS' if ok_adapter else '*** FAIL ***'}  the model actually HAS adapter "
          f"params (else this test is vacuous)   {n_adapter} excluded")

    if args.inject_bug:
        # Contaminate the target path exactly as a real leak would. 1e-6, not 1e-9: at
        # this weight's magnitude a 1e-9 nudge falls below fp64 resolution in the
        # downstream matmul and leaves the logits exactly unchanged, so the injected fault
        # would be fake. 1e-6 moves the logits far above zero but far below anything a
        # tolerance-based check would notice.
        with torch.no_grad():
            base.model.layers[0].mlp.down_proj.weight[0, 0] += 1e-6

    B, L = 2, 12
    ids = torch.randint(1, 60, (B, L), dtype=torch.long)
    with torch.no_grad():
        a = ds_model(input_ids=ids, use_cache=False).logits
        b = base(input_ids=ids, use_cache=False).logits

    diff = (a - b).abs().max().item()
    exact = diff == 0.0
    print(f"\n  max|verify_logits - vanilla_logits| = {diff:.3e}")
    print(f"  {'PASS' if exact else '*** FAIL ***'}  bit-exact"
          f"{'' if exact else '  -- an adapter weight has leaked into the target path'}")

    failed = (not exact) or (not ok_keys) or (not ok_adapter)
    print(f"\n{'='*74}")
    if args.inject_bug:
        print(f"  FAULT INJECTION {'CAUGHT -- test is load-bearing' if failed else '*** NOT CAUGHT -- TEST IS VACUOUS ***'}")
        print(f"{'='*74}\n")
        return 0 if failed else 1
    print(f"  {'LOSSLESSNESS IS STRUCTURAL -- the adapter cannot alter the target' if not failed else 'FAILED'}")
    print(f"{'='*74}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
