#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Check that the MLX benchmark renders prompts exactly as the adapter was trained on them.

Three renders of each question are compared at the token level, in both thinking modes:
  train  training/sft format_prompt
  hf     transformers apply_chat_template
  mlx    benchmark.render_prompts through the mlx_lm tokenizer
A mismatch silently lowers acceptance, since the adapter sees a prefix the target never trained on.

    PYTHONPATH=. python mlx_port/inference/tools/check_prompt_alignment.py \
        --model ~/models/Qwen3-4B [--prompts prompts.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os

from transformers import AutoTokenizer

from inference.dstreamer.prompt_format import format_prompt
from mlx_port.inference.benchmark import render_prompts

DEFAULT_QS = [
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast and bakes muffins with "
    "four. She sells the rest at $2 each. How much does she make daily?",
    "What is 2+2?",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    path = os.path.expanduser(args.model)

    hf = AutoTokenizer.from_pretrained(path)
    from mlx_lm import load
    _, mlx_tok = load(path, lazy=True)

    qs = list(DEFAULT_QS)
    if args.prompts:
        with open(os.path.expanduser(args.prompts)) as f:
            qs += [json.loads(line).get("prompt") or json.loads(line).get("question")
                   for line in f if line.strip()][:args.n]

    ok = True
    for think in (False, True):
        mlx_ids = render_prompts(mlx_tok, qs, think)
        for q, m in zip(qs, mlx_ids):
            train = hf.encode(format_prompt(hf, q, "chat", think), add_special_tokens=False)
            ref = hf.encode(hf.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                enable_thinking=think), add_special_tokens=False)
            same = train == ref == m
            ok &= same
            if not same:
                print(f"MISMATCH thinking={think} q={q[:50]!r}: "
                      f"train==hf {train == ref}, mlx==hf {m == ref}, lens {len(train)}/{len(ref)}/{len(m)}")
        print(f"[thinking={think}] {len(qs)} prompts: train == hf == mlx -> "
              f"{all(hf.encode(format_prompt(hf, q, 'chat', think), add_special_tokens=False) == m for q, m in zip(qs, mlx_ids))}")

    print("\nrendered tails (what the model sees right before generating):")
    for think in (False, True):
        t = mlx_tok.decode(render_prompts(mlx_tok, ["QUESTION"], think)[0])
        print(f"  thinking={think}: {t!r}")
    print("\nRESULT:", "ALIGNED (train == Qwen template == MLX benchmark)" if ok else "MISALIGNED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
