<!--
For licensing see accompanying LICENSE file.
Copyright (C) 2026 Apple Inc. All Rights Reserved.
-->

# DStreamer in vLLM

The vLLM changes ship as one patch (`vllm_patches/dstreamer.patch`) against a pinned upstream
commit (`vllm_patches/BASE_COMMIT`), so a plain `pip install vllm` will not work.

## Install

From the repository root:

```bash
bash vllm-port/setup.sh
```

This downloads vLLM at the pinned commit into `vllm-port/vllm-src`, applies the patch, builds a
virtual environment in `vllm-port/.venv-vllm` (precompiled kernels, no CUDA build) and runs the
CPU tests. It is safe to re-run. Requirements: an NVIDIA GPU with a driver that supports CUDA 13.
`bash vllm-port/scripts/doctor.sh` reports the environment without changing it. To patch an
existing vLLM checkout instead: `VLLM_ROOT=/path/to/vllm bash vllm-port/setup.sh`.

The vLLM environment uses transformers 5.x, while the training code pins transformers 4.51.0, so
keep the two environments separate.

## Run

```bash
bash vllm-port/scripts/run_dstreamer_vllm.sh --adapter <adapter.pt> --cudagraphs
```

This converts the adapter, generates a few completions and prints the acceptance rate. To use an
adapter in your own code, convert it once (the architecture, Qwen3 or gpt-oss, is detected
automatically):

```bash
python vllm-port/scripts/convert_adapter_to_vllm.py --adapter <adapter.pt> --target Qwen/Qwen3-4B --out /tmp/dstreamer-draft
```

**Offline:**

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-4B",
    speculative_config={"method": "dstreamer", "model": "/tmp/dstreamer-draft", "num_speculative_tokens": 3},
)
print(llm.generate(["What is 17 * 24?"], SamplingParams(temperature=0, max_tokens=256))[0].outputs[0].text)
```

**Server:**

```bash
vllm serve Qwen/Qwen3-4B \
  --speculative-config '{"method":"dstreamer","model":"/tmp/dstreamer-draft","num_speculative_tokens":3}'
```

`num_speculative_tokens` must be the adapter's `n_mask - 1` (3 for a 4-slot adapter).
`DS_DRAFT_WINDOW=N` limits the adapter to the last N context tokens and must match the
`--attn-window` it was trained with.

## Benchmark

Compares no speculation, DStreamer, DFlash (block size 4 and 16) and EAGLE-3 on identical prompts:

```bash
bash vllm-port/scripts/benchmark_vllm_vs_dflash.sh --adapter <adapter.pt> --dataset gsm8k \
    --batch-sizes "64 128 256 512" --arms "baseline dstreamer dflash:3 dflash:15 eagle3" \
    --eagle AngelSlim/Qwen3-4B_eagle3
```

`bash vllm-port/scripts/benchmark_vllm_vs_dflash.sh --help` lists all options.

## Tests

```bash
bash vllm-port/vllm_port/tests/run_tests.sh                 # CPU
bash vllm-port/scripts/run_vllm_integration_tests.sh        # CPU, inside the patched vLLM checkout
```
