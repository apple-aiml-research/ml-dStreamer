<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# RLVR on the base model

GRPO on the target model with a verifiable math reward, under FSDP2. Run from the repository
root with `export PYTHONPATH=$PWD`.

| `--mode` | rollouts | drafter |
|---|---|---|
| `ar` | autoregressive | not used |
| `frozen` | DStreamer | fixed |
| `online` | DStreamer | trained on the same rollouts (DStreamer++) |

```bash
torchrun --nproc_per_node 8 training/rlvr/train_rlvr.py --mode online --dataset dapo \
    --adapter-ckpt out/rl/step_N/adapter.pt --window-size 4 --n-mask 4 \
    --batch-size 8 --n-samples 8 --steps 500 --save-dir out/rlvr
```

| flag | default | |
|---|---|---|
| `--mode` | required | `ar`, `frozen` or `online` |
| `--model` | `Qwen/Qwen3-4B` | |
| `--adapter-ckpt` | none | required for `frozen` and `online` |
| `--window-size` / `--n-mask` | 8 / 8 | must match the adapter |
| `--dataset` | `gsm8k` | `gsm8k` or `dapo` (`--dapo-dataset-path` for a local copy) |
| `--batch-size` / `--n-samples` | 1 / 4 | prompts per step and completions per prompt |
| `--temperature` | 1.0 | |
| `--lr` / `--steps` | 1e-6 / 20 | target learning rate and training steps |
| `--lr-adapter` | 1e-5 | `online`: adapter learning rate |
| `--n-collect` | 8 | `online`: windows used per completion |
| `--kl-weight` | 1.0 | `online`: weight of the KL term |
| `--freeze-target` | off | `online`: train only the adapter |
| `--verify-lossless-every` | 1 | every N steps, re-run the rollout in the other mode and log diverging rows; 0 disables |
| `--output-jsonl` / `--save-dir` / `--save-every` | / / 50 | per-step logs and checkpoints |

Compare runs:
```bash
python training/rlvr/tools/compare_runs.py <run_a.jsonl> <run_b.jsonl>
python training/rlvr/tools/plot_ar_vs_dstreamer.py <ar.jsonl> <dstreamer.jsonl> -o ar_vs_dstreamer.png
```
Use `--verify-lossless-every 0` when comparing wall time.

Tests: `python training/rlvr/tests/test_train_rlvr.py`
