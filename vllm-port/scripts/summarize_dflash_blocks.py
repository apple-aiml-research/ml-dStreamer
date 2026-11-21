#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Combine the per-block DFlash runs into one verdict.

    python scripts/summarize_dflash_blocks.py dflash_block_sweep/

Answers one question: at each concurrency, does dStreamer beat DFlash at EVERY block size, or
only at 16? At block 16 DFlash pays a 4x-wider verify pass than dStreamer's K=4, so a win
there alone is not a win against DFlash tuned for that concurrency.

It also cross-checks dStreamer against itself. Each block run re-measures baseline and
dStreamer, so the spread across runs is a free reproducibility estimate; if it is wide, the
DFlash differences are not trustworthy either.
"""

import json
import pathlib
import sys


def load(d):
    runs = {}
    for f in sorted(pathlib.Path(d).glob("block_*.json")):
        block = int(f.stem.split("_")[1])
        try:
            runs[block] = json.loads(f.read_text())
        except (json.JSONDecodeError, ValueError):
            # An empty or truncated file means that block's run died. Record it as failed
            # rather than skipping the key, so the report can say so out loud.
            runs[block] = None
    return runs


def row(rows, arm, bs):
    return next((r for r in rows
                 if r["arm"] == arm and (r.get("max_num_seqs") or 0) == bs), None)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    runs = load(sys.argv[1])
    if not runs:
        sys.exit(f"no block_*.json under {sys.argv[1]}")

    # NAME THE BLOCKS THAT DIED. Silently dropping them would draw a verdict from a partial
    # sweep. A verdict is only as good as its coverage, so the coverage gets stated.
    dead = sorted(b for b, rows in runs.items()
                  if not rows or not any(r.get("arm") == "dflash" for r in rows))
    runs = {b: rows for b, rows in runs.items() if rows and b not in dead}
    if dead:
        print(f"  BLOCK(S) WITH NO DFLASH RESULT: {', '.join(str(b) for b in dead)}")
        print("  Those runs failed or were clobbered -- an empty or truncated output JSON.")
        print("  The verdict below covers only "
              f"{', '.join(str(b) for b in sorted(runs))}, so it CANNOT establish which block")
        print("  size is DFlash's best. Re-run the missing blocks rather than trusting a")
        print("  partial sweep.")
        print()
    if not runs:
        sys.exit("  every block failed; nothing to compare")

    batches = sorted({r.get("max_num_seqs") or 0
                      for rows in runs.values() for r in rows} - {0})

    # Reproducibility first: if dStreamer moves between runs, nothing below means much.
    print("dStreamer, re-measured once per block run (should be identical -- same config):")
    print(f"  {'batch':>6} " + " ".join(f"{'run@b' + str(b):>11}" for b in sorted(runs))
          + f" {'spread':>8}")
    shaky = []
    for bs in batches:
        sp = []
        for b in sorted(runs):
            base, ds = row(runs[b], "baseline", bs), row(runs[b], "dstreamer", bs)
            sp.append(ds["decode_tok_per_s"] / base["decode_tok_per_s"]
                      if base and ds else None)
        got = [x for x in sp if x]
        spread = (max(got) - min(got)) / min(got) if len(got) > 1 else 0.0
        if spread > 0.05:
            shaky.append((bs, spread))
        print(f"  {bs:>6} " + " ".join(f"{(f'{x:.3f}x' if x else '--'):>11}" for x in sp)
              + f" {spread:>7.1%}")
    if shaky:
        print("  WARNING: dStreamer is not reproducing across runs at "
              + ", ".join(f"batch {b} ({s:.0%})" for b, s in shaky))
        print("  Treat the DFlash comparison below as indicative only -- something is varying")
        print("  that is not the block size (GPU contention, thermals, or an unwarmed shape).")
    else:
        print("  reproducible within 5% -- the comparison below is trustworthy")

    # PER-ARM VALIDITY, BEFORE ANY VERDICT. dStreamer reproducing across runs is not enough:
    # a DFlash row that fails the harness's own timing checks must not be eligible to win.
    suspect = []
    for blk, rows in runs.items():
        for r in rows:
            if r["arm"] != "dflash":
                continue
            bs = r.get("max_num_seqs")
            if r.get("warmup_incomplete"):
                suspect.append((blk, bs, "warmup incomplete"))
            passes = r.get("wall_s_all") or [r.get("wall_s", 0)]
            if min(passes) < 3.0:
                suspect.append((blk, bs, f"timing window {min(passes):.2f}s < 3s"))
    if suspect:
        print("  ARM ROWS THAT FAIL THE HARNESS'S OWN TIMING CHECKS:")
        for blk, bs, why in suspect:
            print(f"    DFlash b{blk} @ batch {bs}: {why}")
        print("  These are excluded from 'best DF' below. A flagged row winning a")
        print("  comparison is a measurement artefact, not a result.")
        print()
    bad = {(blk, bs) for blk, bs, _ in suspect}

    print()
    print("Speedup vs the no-speculation baseline measured in the SAME run:")
    hdr = f"  {'batch':>6} {'dStreamer':>10}"
    for b in sorted(runs):
        hdr += f" {'DF-b' + str(b):>9}"
    hdr += f" {'best DF':>9} {'verdict':>22}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    verdicts = []
    for bs in batches:
        base = next((row(runs[b], "baseline", bs) for b in sorted(runs)
                     if row(runs[b], "baseline", bs)), None)
        ds_sp = []
        line = f"  {bs:>6}"
        best_df, best_b = 0.0, None
        cells = []
        for b in sorted(runs):
            bl, ds, df = (row(runs[b], "baseline", bs), row(runs[b], "dstreamer", bs),
                          row(runs[b], "dflash", bs))
            if bl and ds:
                ds_sp.append(ds["decode_tok_per_s"] / bl["decode_tok_per_s"])
            if bl and df:
                s = df["decode_tok_per_s"] / bl["decode_tok_per_s"]
                flagged = (b, bs) in bad
                cells.append(f"{s:.3f}x" + ("!" if flagged else ""))
                if s > best_df and not flagged:
                    best_df, best_b = s, b
            else:
                cells.append("--")
        zmean = sum(ds_sp) / len(ds_sp) if ds_sp else 0.0
        line += f" {zmean:>9.3f}x"
        for c in cells:
            line += f" {c:>9}"
        if best_b:
            margin = zmean / best_df
            v = (f"zS by {margin:.2f}x" if margin > 1 else f"DF-b{best_b} by {1/margin:.2f}x")
            line += f" {f'b{best_b} {best_df:.3f}x':>9} {v:>22}"
            verdicts.append((bs, margin, best_b))
        else:
            line += f" {'--':>9} {'--':>22}"
        print(line)

    print("\n  dStreamer's column is the MEAN of its re-measurements; DFlash columns are")
    print("  each from the run that measured them, against that run's own baseline.")

    # COHERENCE, not just validity. A wider verify pass costs strictly more once the GPU is
    # compute-bound, so DFlash's speedup should be MONOTONE in block size at a given batch,
    # and its best block should not jump around with batch. A block that beats both of its
    # neighbours is the shape of a measurement artefact.
    blocks = sorted(runs)
    if len(blocks) >= 3:
        odd = []
        for bs in batches:
            v = []
            for b in blocks:
                bl, df = row(runs[b], "baseline", bs), row(runs[b], "dflash", bs)
                v.append(df["decode_tok_per_s"] / bl["decode_tok_per_s"]
                         if (bl and df) else None)
            if any(x is None for x in v):
                continue
            for i in range(1, len(v) - 1):
                if v[i] > v[i - 1] and v[i] > v[i + 1]:
                    odd.append((bs, blocks[i], v[i], v[i - 1], v[i + 1]))
        if odd:
            print()
            print("  NOT PHYSICALLY COHERENT -- a block beating BOTH its neighbours:")
            for bs, b, mid, lo, hi in odd:
                print(f"    batch {bs}: b{b} at {mid:.3f}x against {lo:.3f}x and {hi:.3f}x")
            print("    A wider verify pass costs strictly more once the GPU is compute-bound,")
            print("    so this should be monotone in block size. Re-measure the flagged")
            print("    point before believing it; check tok_per_iter and wall_s_all in the")
            print("    JSON, and that the run's own baseline is sane.")

    print()
    if verdicts and all(m > 1.0 for _, m, _ in verdicts):
        print("VERDICT: dStreamer leads at every concurrency tested, against DFlash's BEST")
        print("         block size at each -- not just against b16.")
    elif verdicts:
        lost = [(bs, b) for bs, m, b in verdicts if m <= 1.0]
        print("VERDICT: dStreamer does NOT lead everywhere. DFlash takes "
              + ", ".join(f"batch {bs} (at b{b})" for bs, b in lost) + ".")
    for bs, m, b in verdicts:
        print(f"  batch {bs:>3}: DFlash's best is b{b}; dStreamer is {m:.2f}x that")

    _matched_k(runs, batches)


def _matched_k(runs, batches):
    """Block 4 is the only apples-to-apples comparison: same K, so the same verify pass.

    That matters because it splits the two things a speculative method can be better at.
    Same K means the target does identical work, so any window difference is DRAFT cost --
    and per-position acceptance says directly whether the drafts are of comparable quality.
    Every other block size confounds the two.
    """
    if 4 not in runs:
        return
    print()
    print("=" * 74)
    print("MATCHED K=4 -- the only comparison where verify cost is identical")
    print("=" * 74)
    for bs in batches:
        ds, df, bl = (row(runs[4], a, bs) for a in ("dstreamer", "dflash", "baseline"))
        if not (ds and df and bl):
            continue
        step = 1000.0 * bs / bl["decode_tok_per_s"]
        print(f"\n  batch {bs}   (baseline step {step:.2f} ms)")
        zp = [c / max(ds["drafts"], 1) for c in (ds.get("accepted_per_pos") or [])]
        dp = [c / max(df["drafts"], 1) for c in (df.get("accepted_per_pos") or [])][:len(zp)]
        if zp and dp:
            print(f"    {'pos':>5} {'dStreamer':>10} {'DFlash':>10} {'DF/zS':>8}")
            for i, (a, b) in enumerate(zip(zp, dp), 1):
                print(f"    {i:>5} {a:>10.4f} {b:>10.4f} {b/a if a else 0:>7.3f}x")
        zt, dt = ds["tok_per_iter"], df["tok_per_iter"]
        print(f"    tok/iter: dStreamer {zt:.3f}   DFlash-b4 {dt:.3f}   "
              f"({100 * (dt / zt - 1):+.1f}%)")

        zw = 1000.0 * bs * zt / ds["decode_tok_per_s"]
        dw = 1000.0 * bs * dt / df["decode_tok_per_s"]
        zd = (ds.get("draft_cost") or {}).get("median_ms")
        dd_meas = (df.get("draft_cost") or {}).get("median_ms")
        if zd and dd_meas:
            # BOTH ARMS MEASURED, so nothing is inferred and the equal-verify assumption is
            # TESTED rather than assumed. Inferring one arm's draft as a residual would absorb
            # any verify+bk difference into that draft.
            zv, dv = zw - zd, dw - dd_meas
            print(f"    window:   dStreamer {zw:.2f} = verify+bk {zv:.2f} + draft "
                  f"{zd:.2f}   (both measured)")
            print(f"              DFlash-b4 {dw:.2f} = verify+bk {dv:.2f} + draft "
                  f"{dd_meas:.2f}   (both measured)")
            ratio = dd_meas / zd
            verb = (f"{ratio:.2f}x MORE expensive than ours" if ratio > 1
                    else f"{1 / ratio:.2f}x cheaper than ours")
            print(f"    -> DFlash's draft is {verb} at matched K (measured).")
            gap = dv - zv
            if abs(gap) > 0.05 * max(zv, dv):
                side = "DFlash" if gap > 0 else "dStreamer"
                print(f"    -> verify+bk is NOT equal: {abs(gap):.2f} ms more on "
                      f"{side}'s side ({abs(gap) / min(zv, dv):.1%}).")
                print("       Same K and same runner should make this identical, so the")
                print("       difference is per-window bookkeeping, not the verify pass.")
                print("       Worth isolating before either arm's window cost is quoted")
                print("       as intrinsic.")
            else:
                print(f"    -> verify+bk agrees within 5% ({zv:.2f} vs {dv:.2f}), which is")
                print("       what matched K on a matched runner should give. The window")
                print("       difference is therefore all draft.")
        elif zd:
            # DFlash unmeasured: fall back to inference, and say so plainly. Reachable when
            # VLLM_DFLASH_PROFILE was off for that run.
            verify = zw - zd
            dd = dw - verify
            print(f"    window:   dStreamer {zw:.2f} = verify {verify:.2f} + draft {zd:.2f}"
                  f"  (draft measured)")
            print(f"              DFlash-b4 {dw:.2f} = verify {verify:.2f} + draft {dd:.2f}"
                  f"  (draft INFERRED, assuming equal verify -- rerun with "
                  f"VLLM_DFLASH_PROFILE=1 to measure it)")
        if abs(dt / zt - 1) < 0.05:
            side = "DFlash" if dt > zt else "dStreamer"
            print(f"    -> acceptance is within 5% ({side} ahead by "
                  f"{abs(100 * (dt / zt - 1)):.1f}%), small enough that the speedup gap is")
            print("       mostly WINDOW cost rather than draft quality -- but it is a")
            print("       consistent one-sided difference, not noise, and it is worth "
                  f"{abs(100 * (dt / zt - 1)):.1f}% of throughput on its own.")
        else:
            better = "DFlash" if dt > zt else "dStreamer"
            print(f"    -> acceptance differs by {abs(100 * (dt / zt - 1)):.1f}% in "
                  f"{better}'s favour, so the gap is NOT purely draft cost.")


if __name__ == "__main__":
    main()
