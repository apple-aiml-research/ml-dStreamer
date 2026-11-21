#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Per-step generation time, wall time, and reward-curve comparison for a pure
AR run vs a pure dStreamer run of training/rlvr/train_rlvr.py (--verify-lossless-every
0 -- no shadow calls, so gen_ms/step_ms are real production cost with nothing
masking the speedup, unlike a --verify-lossless-every 1 run where both arms pay
for both decode paths every step).

    python training/rlvr/tools/plot_ar_vs_dstreamer.py /tmp/dapo_fsdp2_ar_pure.jsonl \\
        /tmp/dapo_fsdp2_dstreamer.jsonl -o /tmp/dapo_ar_vs_dstreamer.png

PANELS
  1. gen_ms per step      -- the actual generation-time comparison (this is
                              where dStreamer's speedup should show up directly).
  2. step_ms per step     -- end-to-end wall time per step (gen + reward +
                              fwd + bwd + optim). Caps below the gen_ms
                              speedup via Amdahl's law, since fwd/bwd/optim
                              cost the same regardless of decode mode.
  3. cumulative wall time -- running sum of step_ms for both arms; the final
                              value IS the end-to-end speedup over the run.
  4. reward per step      -- raw (faint) + rolling-average (bold) for both
                              arms overlaid, to see if the learning curves
                              track each other, not just match exactly
                              (training-trajectory chaos means exact
                              per-step match isn't the right bar once any
                              single step's completions differ).

COLOUR: Okabe-Ito blue/vermillion, colourblind-safe, same convention as
vllm-port/scripts/plot_overhead_vs_dflash.py.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AR_C, DS_C = "#D55E00", "#0072B2"
INK, MUTED, GRID = "#1F2328", "#57606A", "#D8DEE4"


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def rolling_mean(xs, window):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - window + 1)
        chunk = xs[lo:i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ar_jsonl")
    p.add_argument("ds_jsonl")
    p.add_argument("-o", "--output", default="/tmp/rlvr_ar_vs_dstreamer.png")
    p.add_argument("--reward-window", type=int, default=10,
                   help="Rolling-average window for the reward panel.")
    args = p.parse_args()

    ar = load(args.ar_jsonl)
    ds = load(args.ds_jsonl)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ((ax_gen, ax_step), (ax_cum, ax_reward)) = axes

    for ax, key, title in ((ax_gen, "gen_ms", "gen_ms per step (generation only)"),
                            (ax_step, "step_ms", "step_ms per step (end-to-end)")):
        ar_y = [r[key] for r in ar]
        ds_y = [r[key] for r in ds]
        ax.plot([r["step"] for r in ar], ar_y, color=AR_C, label="AR", linewidth=1.3)
        ax.plot([r["step"] for r in ds], ds_y, color=DS_C, label="dStreamer", linewidth=1.3)
        ax.set_title(title, color=INK)
        ax.set_xlabel("step")
        ax.set_ylabel("ms")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.legend()

    ar_cum = [sum(r["step_ms"] for r in ar[:i + 1]) / 1000 for i in range(len(ar))]
    ds_cum = [sum(r["step_ms"] for r in ds[:i + 1]) / 1000 for i in range(len(ds))]
    ax_cum.plot([r["step"] for r in ar], ar_cum, color=AR_C, label="AR", linewidth=1.6)
    ax_cum.plot([r["step"] for r in ds], ds_cum, color=DS_C, label="dStreamer", linewidth=1.6)
    ax_cum.set_title("cumulative wall time", color=INK)
    ax_cum.set_xlabel("step")
    ax_cum.set_ylabel("seconds (cumulative)")
    ax_cum.grid(True, color=GRID, linewidth=0.6)
    ax_cum.legend()
    if ar_cum and ds_cum:
        speedup = ar_cum[-1] / ds_cum[-1] if ds_cum[-1] > 0 else float("nan")
        ax_cum.annotate(f"e2e speedup: {speedup:.2f}x",
                         xy=(0.98, 0.04), xycoords="axes fraction",
                         ha="right", color=MUTED, fontsize=10)

    ar_reward = [r["reward_mean"] for r in ar]
    ds_reward = [r["reward_mean"] for r in ds]
    ax_reward.plot([r["step"] for r in ar], ar_reward, color=AR_C, alpha=0.25, linewidth=1.0)
    ax_reward.plot([r["step"] for r in ds], ds_reward, color=DS_C, alpha=0.25, linewidth=1.0)
    ax_reward.plot([r["step"] for r in ar], rolling_mean(ar_reward, args.reward_window),
                    color=AR_C, label=f"AR (rolling {args.reward_window})", linewidth=2.0)
    ax_reward.plot([r["step"] for r in ds], rolling_mean(ds_reward, args.reward_window),
                    color=DS_C, label=f"dStreamer (rolling {args.reward_window})", linewidth=2.0)
    ax_reward.set_title("reward per step (raw faint, rolling bold)", color=INK)
    ax_reward.set_xlabel("step")
    ax_reward.set_ylabel("reward_mean")
    ax_reward.grid(True, color=GRID, linewidth=0.6)
    ax_reward.legend()

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"saved {args.output}")

    # Printed summary -- the numbers that actually answer "is this worth it".
    n = min(len(ar), len(ds))
    ar_gen_total = sum(r["gen_ms"] for r in ar) / 1000
    ds_gen_total = sum(r["gen_ms"] for r in ds) / 1000
    ar_tok_total = sum(r["gen_tokens"] for r in ar)
    ds_tok_total = sum(r["gen_tokens"] for r in ds)
    print(f"\n{len(ar)} AR steps, {len(ds)} dStreamer steps")
    print(f"total gen time:   AR={ar_gen_total:.1f}s  dStreamer={ds_gen_total:.1f}s  "
          f"(AR/dStreamer = {ar_gen_total / ds_gen_total:.2f}x)")
    print(f"gen ms/tok:       AR={1000 * ar_gen_total / ar_tok_total:.2f}  "
          f"dStreamer={1000 * ds_gen_total / ds_tok_total:.2f}")
    print(f"total wall time:  AR={ar_cum[-1]:.1f}s  dStreamer={ds_cum[-1]:.1f}s  "
          f"(AR/dStreamer = {ar_cum[-1] / ds_cum[-1]:.2f}x)")
    ds_acc_lens = [r["acc_len_mean"] for r in ds if r.get("acc_len_mean") is not None]
    if ds_acc_lens:
        print(f"dStreamer mean acc_len:  {sum(ds_acc_lens) / len(ds_acc_lens):.3f}")
    print(f"final rolling reward (window={args.reward_window}):  "
          f"AR={rolling_mean(ar_reward, args.reward_window)[-1]:.3f}  "
          f"dStreamer={rolling_mean(ds_reward, args.reward_window)[-1]:.3f}")


if __name__ == "__main__":
    main()
