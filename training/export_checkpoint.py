#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Export a trained adapter checkpoint for publishing.

    PYTHONPATH=. python training/export_checkpoint.py <step_N/adapter.pt> <out_dir>

Writes <out_dir>/adapter.pt and <out_dir>/config.json. The weights are copied unchanged;
the embedded config is reduced to the fields the loaders read (architecture, window,
prompt style), so training arguments such as data paths are not published. A missing
adapter_depth_map is filled in with the stride the model uses by default, so consumers
never have to infer it.

Works for checkpoints from training/sft (train_adapter.py) and training/rl (train_rl.py),
which share the {"step", "adapter", "config"} format.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

from inference.dstreamer.modeling import default_depth_map

ARCH_KEYS = ("model", "n_adapter_layers", "adapter_q_heads", "adapter_mlp_rank",
             "adapter_depth_map", "window_size", "n_mask", "attn_window", "prompt_style")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("adapter", help="checkpoint written by train_adapter.py or train_rl.py")
    p.add_argument("out_dir")
    p.add_argument("--n-target-layers", type=int, default=None,
                   help="target depth, for the default depth map; read from the target's "
                        "config when omitted")
    args = p.parse_args()

    blob = torch.load(args.adapter, map_location="cpu", weights_only=False)
    if not (isinstance(blob, dict) and "adapter" in blob and "config" in blob):
        raise SystemExit(f"{args.adapter} is not a {{step, adapter, config}} checkpoint")
    src = blob["config"]
    missing = [k for k in ARCH_KEYS if k not in src and k not in ("adapter_depth_map", "attn_window")]
    if missing:
        raise SystemExit(f"checkpoint config lacks {missing}; cannot export it unambiguously")

    cfg = {k: src.get(k) for k in ARCH_KEYS}
    cfg["attn_window"] = cfg["attn_window"] or 0
    if not cfg["adapter_depth_map"]:
        n_target = args.n_target_layers
        if n_target is None:
            from transformers import AutoConfig
            n_target = AutoConfig.from_pretrained(cfg["model"]).num_hidden_layers
        cfg["adapter_depth_map"] = default_depth_map(cfg["n_adapter_layers"], n_target)

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"step": blob.get("step"), "adapter": blob["adapter"], "config": cfg},
               out / "adapter.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    n = sum(v.numel() for v in blob["adapter"].values())
    print(f"[export] {len(blob['adapter'])} tensors, {n / 1e6:.1f}M params -> {out}")
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
