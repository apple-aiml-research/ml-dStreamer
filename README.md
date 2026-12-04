<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# DStreamer

<p align="center"><a href="https://apple-aiml-research.github.io/ml-dStreamer/"><b>Blog</b></a> · <a href="https://huggingface.co/apple/dStreamer"><b>Models</b></a> · <a href="https://arxiv.org/abs/2612.04814"><b>Paper</b></a></p>

<p align="center"><b>DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR</b></p>

DStreamer is a lossless, diffusion-based speculative decoding method built for high-throughput
serving and RLVR. Its drafter is a small adapter that reuses the target model's KV cache ([shared-KV
drafting](https://arxiv.org/abs/2402.11131)), so it drafts a full window in one pass with no
separate draft model or draft KV cache. Because verification rejects everything after the first
wrong token, we train the adapter in three stages: $\color{#3fb950}{\textbf{diffusion initialization}}$, $\color{#3fb950}{\textbf{consistency distillation}}$,
and $\color{#3fb950}{\textbf{acceptance-aligned RL}}$ that rewards drafts the target accepts. During RLVR
the policy keeps changing and a fixed drafter goes stale; **DStreamer++** keeps updating the adapter
on the same rollouts, and the rollouts stay exact samples from the current policy.

<p align="center">
  <a href="https://apple-aiml-research.github.io/ml-dStreamer/"><img src="assets/rlvr.gif" width="94%" alt="Online RLVR on Qwen3-4B: a frozen drafter's speedup decays as the policy changes, DStreamer++ keeps it, and the training reward is unchanged"></a>
</p>
<p align="center"><a href="https://apple-aiml-research.github.io/ml-dStreamer/">▶ Interactive version on the blog</a></p>

## Faster RLVR

In synchronous GRPO, rollout generation dominates step time, and lossless speculative rollouts leave
the policy update untouched. DStreamer++ trains the adapter alongside the policy through disjoint
parameters: task rewards update the policy, acceptance rewards (scored under the pre-update policy)
update the adapter. On Qwen3-4B/8B/14B under 8×H100 FSDP2 training this gives a **1.93–2.15×**
end-to-end speedup over AR-GRPO with matched final accuracy.

## Faster serving, no draft KV cache

Under vLLM continuous batching (Qwen3-4B, H100), DStreamer traces the outer throughput frontier against
DFlash and EAGLE-3 across concurrencies 64–1024, reaching up to **3.8×** the aggregate throughput of
autoregressive decoding at matched per-request rate, with zero draft KV cache.

<p align="center">
  <img src="assets/demo.gif" width="94%" alt="Race between autoregressive decoding, EAGLE-3, DFlash and DStreamer on 256 concurrent requests">
</p>

| GPT-OSS-20B, AIME 2025, batch 128 | EAGLE-3 | DFlash-4 | DStreamer |
|---|:---:|:---:|:---:|
| Speedup, max length 2048 | 1.51× | 1.56× | **2.33×** |
| Speedup, max length 8192 | 1.74× | out of memory | **2.65×** |
| Draft KV cache, context 2048 | 2.14 GiB | 4.28 GiB | **0** |

## Repository

```
ml-dStreamer/
├── training/
│   ├── sft/          diffusion initialization and consistency distillation
│   ├── rl/           reinforcement learning for the drafter
│   ├── rlvr/         RLVR on the base model, with or without online drafter updates
│   └── ar_head/      optional GRU drafter head (used by the MLX port)
├── inference/
│   └── dstreamer/    reference decoding in PyTorch, losslessness tests
├── vllm-port/        serving in vLLM: patch, setup, benchmarks
├── mlx_port/         inference on Apple silicon
├── common/           shared code: FSDP2, rewards, datasets
├── data/toy/         a tiny example dataset in the training format
├── docs/             the interactive blog (served with GitHub Pages)
└── assets/           figures
```

## Setup

```bash
pip install -r requirements.txt     # training and PyTorch inference
bash vllm-port/setup.sh             # vLLM serving (builds its own environment)
pip install mlx mlx-lm              # Apple silicon only
huggingface-cli download apple/dStreamer --local-dir checkpoints   # pretrained drafters for Qwen3-4B
```

Run commands from the repository root with `export PYTHONPATH=$PWD`. `checkpoints/qwen3-4b-k4` is the
drafter for vLLM and PyTorch; `checkpoints/qwen3-4b-gru-k16` (with a GRU draft head) is for MLX.

## Training

Each step starts from the previous step's checkpoint. `data/toy` has a small example dataset, and
`bash training/smoke_test.sh` runs every step briefly to check your setup.

**1. Data.** Self-distillation: the adapter is trained on the target model's own completions.

```bash
python training/sft/gen_completions.py --model Qwen/Qwen3-4B --dataset gsm8k --split train --n 7473 --output data.jsonl
```

**2. Diffusion initialization.**

```bash
torchrun --nproc_per_node 8 training/sft/train_adapter.py --data data.jsonl --objective diffusion --steps 8000 --output-dir out/diffusion
```

**3. Consistency distillation.**

```bash
torchrun --nproc_per_node 8 training/sft/train_adapter.py --data data.jsonl --objective distill --steps 22000 \
    --resume-adapter out/diffusion/step_8000/adapter.pt --lr 3e-5 --output-dir out/distill
```

**4. Reinforcement learning for the drafter.**

```bash
torchrun --nproc_per_node 8 training/rl/train_rl.py --sft-ckpt out/distill/step_22000 --data data.jsonl \
    --reward topk --reward-topk 1 --use-self-rollout --lr 3e-5 --max-steps 10000 --output-dir out/rl
```

**5. RLVR on the base model.** Choose `--mode ar` (normal decoding), `frozen` (DStreamer, fixed drafter)
or `online` (DStreamer++, drafter updated during training):

```bash
torchrun --nproc_per_node 8 training/rlvr/train_rlvr.py --mode online --dataset dapo \
    --adapter-ckpt out/rl/step_N/adapter.pt --window-size 4 --n-mask 4
```

## Inference

### vLLM

```bash
bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter checkpoints/qwen3-4b-k4/adapter.pt --cudagraphs
```

Compare with normal decoding, DFlash and EAGLE-3:

```bash
bash vllm-port/scripts/benchmark_vllm_vs_dflash.sh --adapter checkpoints/qwen3-4b-k4/adapter.pt --dataset gsm8k \
    --batch-sizes "64 128 256 512" --arms "baseline dstreamer dflash:3 dflash:15 eagle3" \
    --eagle AngelSlim/Qwen3-4B_eagle3
```

### Apple silicon (MLX)

<p align="center">
  <img src="assets/demo_mlx.gif" width="94%" alt="Autoregressive decoding vs DStreamer on an Apple M3 Max">
</p>

```bash
python mlx_port/inference/benchmark_rnn_head.py --model Qwen/Qwen3-4B --ckpt-dir checkpoints/qwen3-4b-gru-k16 \
    --prompts data/toy/gsm8k_qwen3_4b_greedy.jsonl --limit 4 --dtype bf16 --small-m-gemv --show-text
```

The `training/*` folders and `vllm-port/` have READMEs listing every option.

## Citation

```bibtex
@article{bhendawade2026dstreamer,
  title   = {DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR},
  author  = {Bhendawade, Nikhil and Bartels, Chris and Boominathan, Lokesh and Moosavi Dezfooli, Seyed Mohsen and Nabi, Moin and Belousova, Irina},
  journal = {arXiv preprint arXiv:2612.04814},
  year    = {2026}
}
```

## License

See [LICENSE](LICENSE); third-party code is credited in [ACKNOWLEDGEMENTS](ACKNOWLEDGEMENTS).
