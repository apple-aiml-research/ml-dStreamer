#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Convert a train_arhead checkpoint directory (config.json + adapter.pt + head.pt) to MLX files.

Writes adapter.safetensors, head.safetensors and mlx_config.json, which also records the checkpoint's
mask_id and attn_window. Needs torch; decoding and benchmarking do not.

    PYTHONPATH=. python mlx_port/inference/convert_arhead.py \
        --ckpt-dir path/to/step_N --out-dir converted/arhead
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlx_port.inference.arhead import to_local_keys


def find_ckpt_files(d: Path) -> tuple[Path, Path, Path]:
    """(config, adapter, head) in a checkpoint dir. train_arhead writes config.json /
    adapter.pt / head.pt; a renamed copy (e.g. generic_trained_config_qwen_4b.json) is also
    accepted as long as exactly one file matches each role."""
    found = []
    for std, pattern in (("config.json", "*config*.json"), ("adapter.pt", "*adapter*.pt"),
                         ("head.pt", "*head*.pt")):
        if (d / std).exists():
            found.append(d / std)
            continue
        hits = sorted(d.glob(pattern))
        if len(hits) != 1:
            names = ", ".join(sorted(p.name for p in d.iterdir() if p.is_file()))
            raise FileNotFoundError(
                f"{d}: need exactly one {std} (or one file matching {pattern}), found "
                f"{len(hits)}. Files here: {names}")
        found.append(hits[0])
    return tuple(found)


def convert(ckpt_dir: str, out_dir: str) -> dict:
    import mlx.core as mx
    import torch

    d, out = Path(ckpt_dir), Path(out_dir)
    cfg_path, adapter_path, head_path = find_ckpt_files(d)
    print(f"[convert] config {cfg_path.name}, adapter {adapter_path.name}, head {head_path.name}",
          flush=True)
    cfg = json.load(open(cfg_path))

    blob = torch.load(adapter_path, map_location="cpu", weights_only=False)
    sd = blob["adapter"] if isinstance(blob, dict) and "adapter" in blob else blob
    bad = [k for k in sd if ".adapter_layers." not in k and not k.startswith("model.adapter_norm")]
    assert not bad, f"non-adapter tensors in adapter.pt: {bad[:3]}"

    hb = torch.load(head_path, map_location="cpu", weights_only=False)
    flat = {f"cell.{k}": v for k, v in hb["cell"].items()}
    flat.update({f"to_logit.{k}": v for k, v in hb["to_logit"].items()})
    head = to_local_keys(flat)

    gru_hidden = head["cell.w_hh.weight"].shape[1]
    for name, v in (("config.json", cfg.get("gru_hidden")), ("head.pt", hb.get("gru_hidden"))):
        assert v is None or v == gru_hidden, f"{name} says gru_hidden={v} but the tensors say {gru_hidden}"
    assert head["cell.w_ih.weight"].shape[0] == 3 * gru_hidden
    assert head["to_logit.weight"].shape == (head["cell.w_ih.weight"].shape[1] // 2, gru_hidden)

    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "adapter.safetensors"),
                        {k: mx.array(v.detach().float().numpy()) for k, v in sd.items()})
    mx.save_safetensors(str(out / "head.safetensors"),
                        {k: mx.array(v.detach().float().numpy()) for k, v in head.items()})
    mcfg = {
        "model": cfg.get("model"), "n_layers": cfg["n_adapter_layers"], "q_heads": cfg["adapter_q_heads"],
        "mlp_rank": cfg["adapter_mlp_rank"], "depth_map": cfg.get("adapter_depth_map"),
        "window_size": cfg["window_size"], "n_mask": cfg["n_mask"], "gru_hidden": int(gru_hidden),
        "feedback": cfg.get("feedback", "token"), "step": cfg.get("step"),
        # exactly what training used: the [MASK] id fed to the adapter, and the windowed-read size
        # (0 = full read). Inference must reproduce both or acceptance silently drops.
        "mask_id": cfg.get("mask_id"), "attn_window": int(cfg.get("attn_window") or 0),
    }
    (out / "mlx_config.json").write_text(json.dumps(mcfg, indent=2))
    return mcfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, help="a step_N dir: config.json + adapter.pt + head.pt")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    cfg = convert(args.ckpt_dir, args.out_dir)
    print(f"[convert] wrote {args.out_dir}/{{adapter,head}}.safetensors + mlx_config.json")
    print(json.dumps(cfg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
