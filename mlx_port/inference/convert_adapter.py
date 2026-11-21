#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Convert a dStreamer adapter checkpoint (adapter.pt) to MLX files.

Writes <out-dir>/adapter.safetensors (tensor names unchanged, float32) and adapter_config.json
(architecture and trained window). Needs torch; decoding and benchmarking do not.

    PYTHONPATH=. python mlx_port/inference/convert_adapter.py \
        --adapter-ckpt path/to/adapter.pt --out-dir adapters/coding_w4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(ckpt_path: str, out_dir: str) -> dict:
    import mlx.core as mx
    import torch

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = blob["adapter"] if isinstance(blob, dict) and "adapter" in blob else blob
    saved = blob.get("config", {}) if isinstance(blob, dict) else {}
    bad = [k for k in sd if ".adapter_layers." not in k and not k.startswith("model.adapter_norm")]
    assert not bad, f"non-adapter tensors in checkpoint (expected adapter keys only): {bad[:3]}"

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {k: mx.array(v.detach().float().numpy()) for k, v in sd.items()}
    mx.save_safetensors(str(out / "adapter.safetensors"), tensors)

    cfg = {
        "n_layers": saved.get("n_adapter_layers"),
        "q_heads": saved.get("adapter_q_heads"),
        "mlp_rank": saved.get("adapter_mlp_rank"),
        "depth_map": saved.get("adapter_depth_map"),
        "window_size": saved.get("window_size"),
        "n_mask": saved.get("n_mask"),
        "step": blob.get("step") if isinstance(blob, dict) else None,
        "n_tensors": len(tensors),
        "n_params": int(sum(v.size for v in tensors.values())),
    }
    # Fall back to inferring the architecture from tensor shapes when the checkpoint carries
    # no config (older runs), so a missing config never silently yields the wrong stack.
    if cfg["n_layers"] is None:
        cfg["n_layers"] = 1 + max(int(k.split(".adapter_layers.")[1].split(".")[0])
                                  for k in sd if ".adapter_layers." in k)
    if cfg["mlp_rank"] is None:
        cfg["mlp_rank"] = sd["model.adapter_layers.0.down_proj.weight"].shape[1]
    if cfg["q_heads"] is None:
        head_dim = sd["model.adapter_layers.0.q_norm.weight"].shape[0]
        cfg["q_heads"] = sd["model.adapter_layers.0.q_proj.weight"].shape[0] // head_dim
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    cfg = convert(args.adapter_ckpt, args.out_dir)
    print(f"[convert] wrote {args.out_dir}/adapter.safetensors + adapter_config.json")
    print(json.dumps(cfg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
