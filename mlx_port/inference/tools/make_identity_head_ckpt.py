#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Write a train_arhead-format checkpoint (config.json + adapter.pt + head.pt) for an identity head:
a random GRU cell with to_logit = 0, the training init. Its drafts equal the parallel adapter's, so
it exercises the whole GRU path (conversion, loading, decode loop, timing) before a trained head
exists. With --adapter-dir it reuses a converted adapter; without, it synthesises a random adapter of
the given shape, which is only good for timing.

    PYTHONPATH=. python mlx_port/inference/tools/make_identity_head_ckpt.py \
        --adapter-dir adapters/openmath --out-dir /tmp/identity_head --feedback token
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default=None,
                    help="converted adapter dir to reuse; omit to synthesise a RANDOM adapter of the shape "
                         "given by --n-layers/--q-heads/--mlp-rank (timing only: acceptance is meaningless)")
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--q-heads", type=int, default=8)
    ap.add_argument("--mlp-rank", type=int, default=1024)
    ap.add_argument("--window", type=int, default=16, help="window_size == n_mask for a synthetic adapter")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hidden", type=int, default=2560, help="target hidden size (Qwen3-4B: 2560)")
    ap.add_argument("--gru-hidden", type=int, default=0, help="default: = hidden")
    ap.add_argument("--feedback", default="token", choices=["token", "feature"])
    ap.add_argument("--std", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    args = ap.parse_args()

    out = Path(args.out_dir)
    G, H = args.gru_hidden or args.hidden, args.hidden
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(args.seed)

    if args.adapter_dir:
        a = Path(args.adapter_dir)
        acfg = json.loads((a / "adapter_config.json").read_text())
        adapter = {k: torch.from_numpy(np.array(v)) for k, v in mx.load(str(a / "adapter.safetensors")).items()}
    else:                                   # random adapter with the architecture's exact tensor shapes
        acfg = {"n_layers": args.n_layers, "q_heads": args.q_heads, "mlp_rank": args.mlp_rank,
                "depth_map": None, "window_size": args.window, "n_mask": args.window}
        HD, KV, rank = 128, 8, args.mlp_rank
        shapes = {"q_proj.weight": (args.q_heads * HD, H), "k_proj.weight": (KV * HD, H),
                  "v_proj.weight": (KV * HD, H), "o_proj.weight": (H, args.q_heads * HD),
                  "q_norm.weight": (HD,), "k_norm.weight": (HD,), "input_layernorm.weight": (H,),
                  "post_attention_layernorm.weight": (H,), "gate_up_proj.weight": (2 * rank, H),
                  "down_proj.weight": (H, rank)}
        adapter = {}
        for i in range(args.n_layers):
            for name, shp in shapes.items():
                adapter[f"model.adapter_layers.{i}.{name}"] = (
                    torch.ones(*shp) if "norm" in name else args.std * torch.randn(*shp, generator=g))
        adapter["model.adapter_norm.weight"] = torch.ones(H)
    torch.save({"adapter": adapter, "step": 0}, out / "adapter.pt")

    def r(*shape):
        return args.std * torch.randn(*shape, generator=g)

    torch.save({"cell": {"weight_ih": r(3 * G, 2 * H), "weight_hh": r(3 * G, G),
                         "bias_ih": r(3 * G), "bias_hh": r(3 * G)},
                "to_logit": {"weight": torch.zeros(H, G)},          # identity init
                "gru_hidden": G, "step": 0}, out / "head.pt")
    (out / "config.json").write_text(json.dumps({
        "model": args.model, "n_adapter_layers": acfg["n_layers"], "adapter_q_heads": acfg["q_heads"],
        "adapter_mlp_rank": acfg["mlp_rank"], "adapter_depth_map": acfg.get("depth_map"),
        "window_size": acfg.get("window_size") or 4, "n_mask": acfg.get("n_mask") or 4,
        "gru_hidden": G, "feedback": args.feedback, "step": 0}, indent=2))
    print(f"[identity-head] wrote {out}  (gru_hidden={G}, feedback={args.feedback}, to_logit=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
