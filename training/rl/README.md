<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# Acceptance-aligned RL for the drafter

Run from the repository root with `export PYTHONPATH=$PWD`. Only the adapter is trained;
the target stays frozen.

```bash
torchrun --nproc_per_node 8 training/rl/train_rl.py \
    --target-model Qwen/Qwen3-4B --sft-ckpt out/distill/step_22000 --data data.jsonl \
    --n-mask 4 --window-size 4 --group-size 8 --reward topk --reward-topk 1 \
    --use-self-rollout --lr 3e-5 --max-steps 10000 --output-dir out/rl
```

| flag | default | |
|---|---|---|
| `--sft-ckpt` | required | a `step_N/` directory containing `adapter.pt` |
| `--data` | required | the target's greedy completions (bf16) |
| `--n-mask` / `--window-size` | 4 / n-mask | must match the SFT checkpoint |
| `--group-size` | 8 | candidate paths per window |
| `--reward` | `hard` | `hard`, `topk` (`--reward-topk k`), `soft_prob`, `combo` (`--reward-lambda`) |
| `--gamma` | 0.9 | discount over draft positions |
| `--use-self-rollout` | off | on-policy anchors from the current adapter's own decoding |
| `--lr` / `--max-steps` / `--warmup-steps` | 1e-5 / 2000 / 20 | |
| `--max-seq` | 2048 | |
| `--verify-shortcut N` | 0 | check the reward against an explicit target verify on N samples |
| `--save-interval` | 500 | |

Reward variants (`--reward`):

| | reward per path |
|---|---|
| `hard` | discounted length of the accepted prefix (greedy match) |
| `topk` | accepted while each draft is in the target's top-k (k = 1 equals `hard`) |
| `soft_prob` | discounted sum of the target's probability for each draft |
| `combo` | `hard` + λ · `soft_prob` |

Tests:
```bash
python training/rl/tests/test_rollout.py
python training/rl/tests/test_reward_ablation.py
python training/rl/tests/test_train_step.py
```
