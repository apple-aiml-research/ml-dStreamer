#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Validate a completions JSONL before spending GPU hours on it.

    PYTHONPATH=. python training/sft/check_dataset.py \\
        --data benchmark_prompts.jsonl --model Qwen/Qwen3-4B

THE CHECK THAT MATTERS IS #3. load_completions IGNORES the file's own
"rendered_prompt" and RE-DERIVES the template from "prompt" + "thinking". If the two
disagree by even one token, the adapter trains on windows whose context differs from the
context that generated the completions -- and load_completions' own docstring notes that
this alone collapses acceptance at eval no matter how well the loss converged. Nothing else
in the pipeline notices, which is why it is checked here rather than assumed.

Also checks the eval set for contamination: --eval-prompts defaults to GSM8K *test*, so a
training file drawn from GSM8K needs to be the *train* split or real/acc_len measures
memorisation rather than generalisation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--n-check", type=int, default=200,
                    help="records to template-check (the expensive one)")
    ap.add_argument("--check-gsm8k-overlap", action="store_true", default=True,
                    help="compare against GSM8K test, the default --eval-prompts set")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from training.sft.train_adapter import format_prompt

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    recs = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    print(f"=== 1/5  {len(recs)} records from {args.data}")
    assert recs, "empty file"

    # ---- 2. schema ----------------------------------------------------------------
    missing = [i for i, r in enumerate(recs) if "prompt" not in r or "completion" not in r]
    assert not missing, (
        f"{len(missing)} records lack 'prompt' or 'completion' (first: {missing[:3]}). "
        f"load_completions raises on these. A prompts-ONLY file has no continuations to "
        f"train on and is the classic wrong input here.")
    think = Counter(bool(r.get("thinking")) if r.get("thinking") is not None else "ABSENT"
                    for r in recs)
    print(f"=== 2/5  schema OK. fields: {sorted(recs[0])}")
    print(f"         thinking: {dict(think)}")
    if "ABSENT" in think:
        print(f"         NOTE {think['ABSENT']} records have no 'thinking' field -> "
              f"load_completions falls back to --no-thinking. Wrong if any of them were "
              f"generated WITH thinking.")

    # ---- 3. THE TEMPLATE MUST ROUND-TRIP ------------------------------------------
    n_rt = n_bad = 0
    first_bad = None
    for r in recs[: args.n_check]:
        rp = r.get("rendered_prompt")
        if rp is None:
            continue
        derived = format_prompt(tok, r["prompt"], bool(r.get("thinking", False)))
        n_rt += 1
        if derived != rp:
            n_bad += 1
            if first_bad is None:
                first_bad = (rp, derived)
    if n_rt == 0:
        print("=== 3/5  no 'rendered_prompt' field -- cannot verify the template round-trip. "
              "load_completions will re-derive it and you are trusting that it matches "
              "whatever generated these completions.")
    elif n_bad:
        rp, dv = first_bad
        print(f"=== 3/5  *** {n_bad}/{n_rt} TEMPLATE MISMATCHES")
        print(f"         file says : {rp!r}")
        print(f"         re-derived: {dv!r}")
        raise AssertionError(
            "load_completions would build training contexts that differ from the contexts "
            "that generated these completions. This is the documented route to collapsed "
            "acceptance with a converged loss. Do not train on this file until it matches.")
    else:
        print(f"=== 3/5  template round-trips EXACTLY on {n_rt}/{n_rt} checked records")
        print(f"         {format_prompt(tok, 'Q?', False)!r}")

    # ---- 4. lengths vs --max-seq ---------------------------------------------------
    # ---- 3b. HOW THE COMPLETION'S TRAILING SPECIAL TOKEN TOKENIZES ------------------
    # Many completions files end with a literal "<|im_end|>". load_completions does
    # encode(formatted_prompt + completion, add_special_tokens=False), so whether that string
    # becomes ONE special id or several literal pieces decides what the adapter learns at
    # every sequence end. One id is what inference produces and is what we want; a split
    # means the last window of every sequence supervises against tokens the model will never
    # emit there.
    trail = [r["completion"][-12:] for r in recs[:200]]
    n_imend = sum(1 for t in trail if t.endswith("<|im_end|>"))
    if n_imend:
        ex = next(r for r in recs[:200] if r["completion"].endswith("<|im_end|>"))
        ids_full = tok.encode(ex["completion"], add_special_tokens=False)
        ids_wo = tok.encode(ex["completion"][: -len("<|im_end|>")], add_special_tokens=False)
        n_extra = len(ids_full) - len(ids_wo)
        eos = tok.eos_token_id
        print(f"=== 3b/5 {n_imend}/{len(trail)} completions end with a literal '<|im_end|>'")
        print(f"         it tokenizes to {n_extra} token(s): {ids_full[len(ids_wo):]}  "
              f"(eos_token_id={eos})")
        if n_extra == 1 and ids_full[-1] == eos:
            print(f"         GOOD: one special id == eos. The adapter learns to predict the "
                  f"stop token, which is what the decode loop emits.")
        else:
            print(f"         *** SPLIT INTO {n_extra} PIECES, not the single eos id. Every "
                  f"sequence's final window would supervise against tokens inference never "
                  f"emits there. Strip the marker from the completions, or confirm the "
                  f"tokenizer is meant to parse it.")
    else:
        print("=== 3b/5  no trailing '<|im_end|>' in the sampled completions")

    tot = [r.get("total_tokens") for r in recs if r.get("total_tokens")]
    if tot:
        tot.sort()
        over = sum(1 for t in tot if t > args.max_seq)
        print(f"=== 4/5  total_tokens: median {tot[len(tot)//2]}, p95 {tot[int(len(tot)*.95)]}, "
              f"max {tot[-1]}")
        print(f"         {over} ({100*over/len(tot):.1f}%) exceed --max-seq {args.max_seq} "
              f"and will be TRUNCATED (completion tail lost, not the prompt)")
    else:
        print("=== 4/5  no total_tokens field; skipping length audit")

    # ---- 5. eval contamination ----------------------------------------------------
    srcs = Counter(r.get("source", "unknown") for r in recs)
    print(f"=== 5/5  sources: {dict(srcs)}")
    if args.check_gsm8k_overlap and any("gsm8k" in str(s).lower() for s in srcs):
        try:
            from datasets import load_dataset
            test_q = {q.strip() for q in load_dataset("gsm8k", "main", split="test")["question"]}
            train_p = {r["prompt"] for r in recs}
            # The stored prompt has an instruction appended ("Please reason step by step..."),
            # so an exact set-intersection would report zero however contaminated the file is.
            # Match on the question STEM instead: the first 80 chars, which precede the
            # appended text.
            stems = {q[:80] for q in test_q}
            hits = sum(1 for p in train_p if p.strip()[:80] in stems)
            print(f"         GSM8K TEST overlap: {hits}/{len(train_p)} training prompts match "
                  f"a test question stem")
            if hits:
                print(f"         *** --eval-prompts DEFAULTS TO GSM8K TEST. With {hits} "
                      f"overlapping prompts, real/acc_len measures memorisation. Pass an "
                      f"explicit held-out --eval-prompts, or confirm this file is the "
                      f"train split.")
            else:
                print(f"         clean: safe to leave --eval-prompts at the GSM8K test default")
        except Exception as e:
            print(f"         (overlap check skipped: {type(e).__name__}: {e})")

    print("\nDATASET OK -- usable as --data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
