<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# Adapter SFT: diffusion initialization and consistency distillation

Run from the repository root with `export PYTHONPATH=$PWD`.

**1. Data:** the target model's own greedy completions.

```bash
python training/sft/gen_completions.py --model Qwen/Qwen3-4B --dataset gsm8k --split train --n 7473 --output data.jsonl
python training/sft/check_dataset.py --data data.jsonl --model Qwen/Qwen3-4B
```

**2. Diffusion initialization:**

```bash
torchrun --nproc_per_node 8 training/sft/train_adapter.py --data data.jsonl \
    --objective diffusion --steps 8000 --output-dir out/diffusion
```

**3. Consistency distillation:**

```bash
torchrun --nproc_per_node 8 training/sft/train_adapter.py --data data.jsonl \
    --objective distill --lambda-sc 1.0 --lambda-ce 0.1 --lr 3e-5 --steps 22000 \
    --resume-adapter out/diffusion/step_8000/adapter.pt --output-dir out/distill
```

| flag | default | |
|---|---|---|
| `--model` | `Qwen/Qwen3-4B` | target model (frozen) |
| `--objective` | `allmask` | `allmask`, `diffusion` or `distill` |
| `--window-size` / `--n-mask` | 4 / 4 | speculative window; fixed for the checkpoint's lifetime |
| `--anchors-per-seq` | 16 | windows per sequence, all served by one target forward |
| `--batch-size` / `--lr` / `--steps` | 4 per GPU / 1e-4 / 20000 | |
| `--max-seq-len` | 1024 | raise it for long or thinking-mode data |
| `--lambda-sc` / `--lambda-ce` | 1.0 / 0.1 | `distill`: consistency (KL) and cross-entropy weights |
| `--attn-window` | 0 | adapter reads only the last N context tokens (0 = all); must match inference |
| `--resume-adapter` | none | continue from a checkpoint |
| `--eval-prompts` | GSM8K test | held-out prompts for the real-decode evaluation |
| `--save-every` | 2000 | checkpoints at `<output-dir>/step_N/adapter.pt` |

Notes:
- The completions must be the target's own greedy output; other text trains the adapter
  toward tokens verification rejects.
- Judge a run by the `[REAL-DECODE acc_len ...]` lines; the teacher-forced `acc_len` is
  an upper bound.

Tests: `python training/sft/tests/test_objectives.py`
