<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# GRU draft head (optional, used by the MLX port)

A small GRU on top of the adapter that drafts the window slot by slot. Run from the repository
root with `export PYTHONPATH=$PWD`.

**SFT** (head only, on a trained adapter):
```bash
torchrun --nproc_per_node 8 training/ar_head/train_arhead.py --model Qwen/Qwen3-4B --data data.jsonl \
    --resume-adapter out/rl/step_N/adapter.pt --freeze-adapter \
    --n-adapter-layers 8 --adapter-q-heads 8 --adapter-mlp-rank 256 --window-size 8 --n-mask 8 \
    --steps 20000 --output-dir out/arhead
```

**GRPO:**
```bash
torchrun --nproc_per_node 8 training/ar_head/train_rl_arhead.py --ckpt-dir out/arhead/step_N \
    --data data.jsonl --group-size 8 --gamma 0.9 --lr 2e-6 --steps 3000 --output-dir out/arhead_rl
```

| flag | default | |
|---|---|---|
| `--resume-adapter` + `--freeze-adapter` | | train the head on a fixed adapter; geometry flags must match it |
| `--train-adapter` | off | train adapter and head together |
| `--feedback` | `token` | `token` (previous drafted token) or `feature`; GRPO needs `token` |
| `--scheduled-sampling` | 0.0 | probability of feeding the head its own previous draft |
| `--window-size` / `--n-mask` | 8 / 8 | |
| `--batch-size` / `--lr` / `--steps` | 2 / 1e-3 / 20000 | SFT |
| `--ckpt-dir` | required | GRPO: an SFT `step_N/` (architecture is read from its `config.json`) |

A checkpoint is a `step_N/` directory with `config.json`, `adapter.pt` and `head.pt`.

Tests:
```bash
python training/ar_head/tests/test_arhead.py
python training/ar_head/tests/test_window_mapping.py
python training/ar_head/tests/test_rl_arhead.py
```
