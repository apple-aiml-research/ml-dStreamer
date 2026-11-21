#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The converter's gpt-oss path, on CPU: arch detection, the rename, the depth map, shapes.

Run: python vllm_port/tests/test_gptoss_converter.py

WHAT THIS GUARDS
The converter is the only place the eager checkpoint's module layout is translated onto the
vLLM model's parameter names, and it is the place the served adapter_depth_map is decided.
Both failures are silent: the model loads, the outputs stay correct because the verify path is the unmodified target, and only acceptance
drops.

The three specific things asserted here each have a matching real hazard:

  detect_arch      a gpt-oss checkpoint pushed through the Qwen3 path finds no q_norm and
                   no gate_up, so it fails -- but a FUTURE architecture with overlapping
                   names would not, which is why "exactly one marker" is asserted rather
                   than "the gpt-oss marker".
  rename_gptoss    the eager stack is `layers.N.*` / `norm.weight`; vLLM's is
                   `adapter_layers.N.*` / `adapter_norm.weight`. A rename that DROPS a
                   tensor is caught by load_weights (an unloaded parameter raises); a
                   rename that COLLIDES two tensors is not, so it is caught here.
  depth map        endpoint-inclusive over FULL-ATTENTION layers. A floor-divided stride
                   gives [1,5,7,11,13,17,19,23] -> [1,5,9,13,17,21,...] wrong, and a stride
                   over ALL layers taps sliding layers, which read a 128-token window where
                   training read the prefix. Neither raises at serving time.

NO GPU, NO vLLM, NO CHECKPOINT, and no transformers: the shapes are gpt-oss-20b's real ones
(read off the model by dump_port_facts.py) written as literals, so this runs anywhere.
"""

from __future__ import annotations

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
from convert_adapter_to_vllm import (  # noqa: E402
    detect_arch,
    gptoss_default_depth_map,
    rename_gptoss,
)

# gpt-oss-20b, from dump_port_facts.py against openai/gpt-oss-20b.
HIDDEN = 2880
HEAD_DIM = 64
N_KV_HEADS = 8
ADAPTER_Q_HEADS = 8           # n_rep == 1
MLP_RANK = 256
N_LAYERS = 24
N_ADAPTER = 8
VOCAB = 201088
# 24 alternating layers, sliding on the EVEN indices (vLLM: sliding if idx % 2 == 0).
LAYER_TYPES = ["sliding_attention" if i % 2 == 0 else "full_attention"
               for i in range(N_LAYERS)]
FULL_LAYERS = [i for i, t in enumerate(LAYER_TYPES) if t == "full_attention"]

# The trained checkpoint: 105 tensors, 59.1M parameters (dump_port_facts.py).
CKPT_TENSORS = 105
CKPT_PARAMS_M = 59.1

fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def raises(fn, name: str) -> None:
    """A guard that does not fire is a guard that is not there."""
    try:
        fn()
    except BaseException:  # noqa: BLE001 - SystemExit and ValueError are both fine
        check(name, True)
        return
    check(name, False, "did NOT raise")


def gptoss_state_dict(n_layers: int = N_ADAPTER, bias: bool = True) -> dict:
    """The eager gpt-oss adapter's state_dict, at gpt-oss-20b's real shapes.

    Names and shapes follow modeling_gpt_oss.GptOssSpecAdapter: `self.layers` (a
    ModuleList of GptOssSpecAdapterLayer) plus a final `self.norm`.
    """
    q = ADAPTER_Q_HEADS * HEAD_DIM
    kv = N_KV_HEADS * HEAD_DIM
    sd = {}
    for i in range(n_layers):
        p = f"layers.{i}."
        sd[p + "q_proj.weight"] = torch.zeros(q, HIDDEN)
        sd[p + "k_proj.weight"] = torch.zeros(kv, HIDDEN)
        sd[p + "v_proj.weight"] = torch.zeros(kv, HIDDEN)
        sd[p + "o_proj.weight"] = torch.zeros(HIDDEN, q)
        if bias:
            sd[p + "q_proj.bias"] = torch.zeros(q)
            sd[p + "k_proj.bias"] = torch.zeros(kv)
            sd[p + "v_proj.bias"] = torch.zeros(kv)
            sd[p + "o_proj.bias"] = torch.zeros(HIDDEN)
        sd[p + "sinks"] = torch.zeros(ADAPTER_Q_HEADS)
        sd[p + "norm1.weight"] = torch.ones(HIDDEN)
        sd[p + "norm2.weight"] = torch.ones(HIDDEN)
        sd[p + "up.weight"] = torch.zeros(MLP_RANK, HIDDEN)
        sd[p + "down.weight"] = torch.zeros(HIDDEN, MLP_RANK)
    sd["norm.weight"] = torch.ones(HIDDEN)
    return sd


def qwen3_state_dict() -> dict:
    """Enough of a Qwen3 adapter to be recognised: q_norm is its distinguishing marker."""
    sd = {}
    for i in range(2):
        p = f"adapter_layers.{i}."
        sd[p + "q_proj.weight"] = torch.zeros(1024, 2560)
        sd[p + "k_proj.weight"] = torch.zeros(1024, 2560)
        sd[p + "q_norm.weight"] = torch.ones(128)
        sd[p + "k_norm.weight"] = torch.ones(128)
        sd[p + "gate_up_proj.weight"] = torch.zeros(2048, 2560)
    sd["adapter_norm.weight"] = torch.ones(2560)
    return sd


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    print()

    # --- the synthetic checkpoint IS the real one, by the numbers ---------------------
    # If this drifts, every shape assertion below is testing a fiction. 105 tensors and
    # 59.1M parameters are what dump_port_facts.py read off the trained checkpoint, and
    # they are what pin adapter_q_heads at 8: with 64 query heads the same
    # architecture would be ~224M.
    sd = gptoss_state_dict()
    n_params = sum(v.numel() for v in sd.values())
    check("synthetic state dict has the trained checkpoint's tensor count",
          len(sd) == CKPT_TENSORS, f"{len(sd)} vs {CKPT_TENSORS}")
    check("...and its parameter count, which is what pins adapter_q_heads = 8",
          abs(n_params / 1e6 - CKPT_PARAMS_M) < 0.1,
          f"{n_params / 1e6:.1f}M vs {CKPT_PARAMS_M}M")
    per_layer = sum(1 for k in sd if k.startswith("layers.0."))
    check("13 tensors per gpt-oss adapter layer (q,k,v,o x weight+bias, sinks, 2 norms, "
          "up, down)", per_layer == 13, f"{per_layer}")

    # A 64-head adapter is the wrong reading of the checkpoint, and the parameter count is
    # what rules it out. Asserted so the number in the comment is not just a claim.
    q64 = 64 * HEAD_DIM
    p64 = n_params + N_ADAPTER * 2 * (q64 - ADAPTER_Q_HEADS * HEAD_DIM) * HIDDEN
    check("64 query heads would be a far larger adapter, so 8 is not a guess",
          p64 / 1e6 > 150, f"{p64 / 1e6:.0f}M vs the measured {CKPT_PARAMS_M}M")

    # --- detect_arch ------------------------------------------------------------------
    check("a gpt-oss checkpoint is detected as gptoss", detect_arch(sd) == "gptoss")
    check("a Qwen3 checkpoint is detected as qwen3",
          detect_arch(qwen3_state_dict()) == "qwen3")
    # BOTH markers, or NEITHER, must raise rather than pick one. A future architecture that
    # carries sinks AND per-head norms would otherwise be silently converted as gpt-oss.
    raises(lambda: detect_arch({**sd, **qwen3_state_dict()}),
           "a checkpoint with BOTH markers is refused, not resolved")
    raises(lambda: detect_arch({"layers.0.o_proj.weight": torch.zeros(1)}),
           "a checkpoint with NEITHER marker is refused")

    # --- rename_gptoss ----------------------------------------------------------------
    renamed = rename_gptoss(sd)
    check("renaming is bijective (no tensor lost, none collided)",
          len(renamed) == len(sd), f"{len(sd)} -> {len(renamed)}")
    expect = {
        "adapter_layers.0.q_proj.weight",      # fused into qkv_proj by load_weights
        "adapter_layers.0.q_proj.bias",
        "adapter_layers.0.o_proj.weight",
        "adapter_layers.0.o_proj.bias",
        "adapter_layers.0.sinks",
        "adapter_layers.0.input_layernorm.weight",
        "adapter_layers.0.post_attention_layernorm.weight",
        "adapter_layers.0.up_proj.weight",
        "adapter_layers.0.down_proj.weight",
        "adapter_norm.weight",
    }
    missing = sorted(expect - set(renamed))
    check("every expected vLLM parameter name is produced", not missing, f"missing {missing}")
    check("nothing keeps the eager `layers.N.` prefix",
          not any(k.startswith("layers.") for k in renamed))
    check("nothing keeps the eager norm1/norm2/up/down names",
          not any(k.endswith((".norm1.weight", ".norm2.weight", ".up.weight",
                              ".down.weight")) for k in renamed))
    # Values must ride along with the names. A rename that returns fresh zeros would pass
    # every name check above and serve an untrained adapter.
    sd2 = gptoss_state_dict(n_layers=1)
    sd2["layers.0.up.weight"] = torch.full((MLP_RANK, HIDDEN), 0.5)
    check("tensor VALUES survive the rename",
          bool(torch.equal(rename_gptoss(sd2)["adapter_layers.0.up_proj.weight"],
                           sd2["layers.0.up.weight"])))
    raises(lambda: rename_gptoss({"something.unexpected": torch.zeros(1)}),
           "an unmapped tensor raises instead of being dropped")

    # --- the depth map ----------------------------------------------------------------
    dm = gptoss_default_depth_map(N_ADAPTER, FULL_LAYERS)
    check("8 taps over gpt-oss-20b's full-attention layers == [1,5,7,11,13,17,19,23]",
          dm == [1, 5, 7, 11, 13, 17, 19, 23], f"{dm}")
    check("every tap is a FULL-attention layer", all(d in FULL_LAYERS for d in dm))
    # ENDPOINT-INCLUSIVE is the property that matters: the deepest full-attention layer
    # carries the most next-token-predictive signal, and a floor-divided stride drops it.
    check("the deepest full-attention layer is tapped", dm[-1] == FULL_LAYERS[-1])
    check("the shallowest full-attention layer is tapped", dm[0] == FULL_LAYERS[0])
    stride = [FULL_LAYERS[min(i * (len(FULL_LAYERS) // N_ADAPTER), len(FULL_LAYERS) - 1)]
              for i in range(N_ADAPTER)]
    check("a floor-divided stride would give a DIFFERENT (wrong) map",
          stride != dm, f"stride -> {stride}")
    check("1 tap reads the LAST full-attention layer",
          gptoss_default_depth_map(1, FULL_LAYERS) == [FULL_LAYERS[-1]])
    check("taps are sorted and unique", dm == sorted(set(dm)))
    raises(lambda: gptoss_default_depth_map(len(FULL_LAYERS) + 1, FULL_LAYERS),
           "asking for more taps than there are full-prefix layers raises")

    # A stride over ALL 24 layers -- the Qwen3 rule -- lands on sliding layers. This is the
    # concrete reason the two architectures cannot share the fallback.
    qwen3_rule = [min(i * (N_LAYERS // N_ADAPTER), N_LAYERS - 1) for i in range(N_ADAPTER)]
    sliding_taps = [d for d in qwen3_rule if LAYER_TYPES[d] != "full_attention"]
    check("the Qwen3 stride rule would tap SLIDING layers on gpt-oss",
          len(sliding_taps) > 0, f"{qwen3_rule} taps sliding {sliding_taps}")

    # --- the mask token ---------------------------------------------------------------
    check("mask_token_id = vocab_size - 1 = 201087", VOCAB - 1 == 201087)

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL CHECKS PASSED")
    print("""
  Established here (CPU, no vLLM, no checkpoint):
    - the gpt-oss adapter is 13 tensors/layer, 105 total, 59.1M params -> 8 query heads
    - arch detection is by marker and refuses ambiguity rather than resolving it
    - the eager -> vLLM rename is bijective and carries values, not just names
    - the depth map is endpoint-inclusive over FULL-attention layers only, and the Qwen3
      stride rule would tap sliding layers (a 128-token window, silently)

  NOT established, and needing the real checkpoint:
    - that the RENAMED tensors land on the parameters that mathematically want them. A
      rename mapping one real name to a different real name of the same shape passes every
      check here. load_weights catches unloaded parameters; only a numerical parity test
      against modeling_gpt_oss.GptOssSpecAdapterLayer catches a swap.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
