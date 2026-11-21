#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Compare two training/rlvr/train_rlvr.py jsonl logs (e.g. --mode ar vs --mode
frozen, same seed) for reward-curve agreement and completion-level agreement.

Usage:
    python3 training/rlvr/tools/compare_runs.py /tmp/fsdp2_ar_cmp.jsonl /tmp/fsdp2_frozen_cmp.jsonl
"""
import json
import sys


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            lo = max(0, i - 25)
            return i, a[lo:i + 25], b[lo:i + 25]
    if len(a) != len(b):
        return n, a[max(0, n - 25):], b[max(0, n - 25):]
    return None, None, None


def main():
    path_a, path_b = sys.argv[1], sys.argv[2]
    a_steps, b_steps = load(path_a), load(path_b)
    n = min(len(a_steps), len(b_steps))
    print(f"{len(a_steps)} steps in {path_a}, {len(b_steps)} steps in {path_b} -- comparing {n}\n")

    print("=== reward curve ===")
    reward_mismatches = 0
    first_mismatch_step = None
    for a, b in zip(a_steps, b_steps):
        same = a["reward_mean"] == b["reward_mean"]
        tag = "" if same else "  <-- MISMATCH"
        print(f"step {a['step']:3d}  a={a['reward_mean']:.3f}  b={b['reward_mean']:.3f}{tag}")
        if not same:
            reward_mismatches += 1
            if first_mismatch_step is None:
                first_mismatch_step = a["step"]
    print(f"\n{n - reward_mismatches}/{n} steps have IDENTICAL reward_mean "
          f"({reward_mismatches} mismatching"
          + (f", first at step {first_mismatch_step}" if first_mismatch_step is not None else "")
          + ")\n")

    # Chunked averages -- the trend that actually matters once completions/rewards
    # diverge after some step (see note below): does the LEARNING CURVE look the
    # same in aggregate, not just per-step exact match.
    chunk = 10
    print(f"avg reward per {chunk}-step chunk:")
    for i in range(0, n, chunk):
        a_chunk = a_steps[i:i + chunk]
        b_chunk = b_steps[i:i + chunk]
        a_avg = sum(x["reward_mean"] for x in a_chunk) / len(a_chunk)
        b_avg = sum(x["reward_mean"] for x in b_chunk) / len(b_chunk)
        print(f"  steps {i:3d}-{i + len(a_chunk) - 1:3d}:  a={a_avg:.3f}  b={b_avg:.3f}")
    a_overall = sum(x["reward_mean"] for x in a_steps) / len(a_steps)
    b_overall = sum(x["reward_mean"] for x in b_steps) / len(b_steps)
    print(f"  overall:        a={a_overall:.3f}  b={b_overall:.3f}\n")

    print("=== wall-time / speedup ===")
    # gen_ms/gen_tokens here are each run's OWN rollout (--verify-lossless-every 0,
    # so there's no shadow call inflating this) -- a direct ar-vs-dStreamer throughput read.
    a_gen_ms = sum(x["gen_ms"] for x in a_steps)
    b_gen_ms = sum(x["gen_ms"] for x in b_steps)
    a_tok = sum(x["gen_tokens"] for x in a_steps)
    b_tok = sum(x["gen_tokens"] for x in b_steps)
    a_step_ms = sum(x["step_ms"] for x in a_steps)
    b_step_ms = sum(x["step_ms"] for x in b_steps)
    print(f"total gen time:   a={a_gen_ms/1000:.1f}s  b={b_gen_ms/1000:.1f}s  "
          f"(a/b = {a_gen_ms / b_gen_ms:.2f}x)")
    print(f"total tokens:     a={a_tok}  b={b_tok}")
    print(f"gen ms/tok:       a={a_gen_ms / a_tok:.2f}  b={b_gen_ms / b_tok:.2f}  "
          f"(a/b = {(a_gen_ms / a_tok) / (b_gen_ms / b_tok):.2f}x)")
    print(f"total step time:  a={a_step_ms/1000:.1f}s  b={b_step_ms/1000:.1f}s  "
          f"(a/b = {a_step_ms / b_step_ms:.2f}x, includes reward+fwd+bwd+optim "
          f"which cost the same regardless of mode -- Amdahl's law caps the "
          f"overall speedup below the gen-only speedup above)\n")

    print("=== completions ===")
    total_comps = 0
    exact_comps = 0
    diverging = []
    for a, b in zip(a_steps, b_steps):
        ca, cb = a["completions_text"], b["completions_text"]
        for i, (ta, tb) in enumerate(zip(ca, cb)):
            total_comps += 1
            if ta == tb:
                exact_comps += 1
            else:
                pos, ctx_a, ctx_b = first_diff(ta, tb)
                diverging.append((a["step"], i, pos, ctx_a, ctx_b, len(ta), len(tb)))

    print(f"{exact_comps}/{total_comps} completions are byte-identical "
          f"({total_comps - exact_comps} differ)\n")

    for step, row, pos, ctx_a, ctx_b, len_a, len_b in diverging:
        print(f"-- step {step} row {row}: first diff at char {pos} "
              f"(len a={len_a} len b={len_b}) --")
        print(f"   a: ...{ctx_a!r}...")
        print(f"   b: ...{ctx_b!r}...")
        print()

    if not diverging:
        print("No divergences at all -- fully identical.")
    else:
        print(f"{len(diverging)} completion(s) differ. Check whether each is a "
              f"brief near-tie (short local diff, same final answer) vs a real "
              f"structural divergence -- compare completions_len fields and the "
              f"surrounding context printed above.")


if __name__ == "__main__":
    main()
