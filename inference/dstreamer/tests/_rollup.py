#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Check a verify_all.sh run against reference numbers.

The CPU suite catches logic breaks; this holds a GPU run to reference values measured on
Qwen3-4B with the reference adapter checkpoint (K=4, n_mask=4). They are hard-coded on
purpose: reading them from a file the run also produces would compare the run to itself.
With a different adapter checkpoint the EXACT tier still applies to the losslessness
counts' DIVERGE column (must be 0); acc_len, GSM8K and timing will legitimately differ.

Three tiers, because they are not equally strict:
  EXACT     token counts. Any drift is a bug.
  STABLE    acc_len, GSM8K, answer parity -- model/checkpoint properties, not timing.
  TIMING    ms and speedup. Reported with a tolerance: a different GPU, a different
            driver, or thermal state moves these legitimately. A large move still means
            something and is flagged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Reference run: CPU gate + arms A/B/C/D all green.
REF = dict(
    exact={"exact": 88, "prefix": 40, "diverge": 0},
    stops={"exact": 64, "prefix": 0, "diverge": 0},
    acc_len=2.126, ar_ms=21.044, ds_ms=26.324, speedup=2.499,
    gsm8k_ar=57.8, gsm8k_ds=58.3, parity=160, rows=192,
    n_exact=86, n_prefix=22, n_diverge=84, pack_ms=0.28,
)
SPEEDUP_TOL = 0.15      # covers GPU/driver/thermal variation, not a real regression

fails, notes = [], []


def ok(cond, label, detail=""):
    print(f"  {'PASS' if cond else '*** FAIL ***'}  {label}" + (f"   {detail}" if detail else ""))
    if not cond:
        fails.append(label)


def main(outdir):
    d = Path(outdir)
    try:
        a = json.load(open(d / "exact_fp32.json"))
        b = json.load(open(d / "exact_fp32_stops.json"))
        c = json.load(open(d / "speedup_bf16.json"))
    except Exception as e:
        print(f"  *** cannot read artifacts: {type(e).__name__}: {e}")
        return 1

    print("\nEXACT -- token-level, zero tolerance")
    for name, blob, want in (("no stops", a, REF["exact"]), ("with stops", b, REF["stops"])):
        # verify_exactness.py reports a single AR vs dStreamer comparison.
        t = blob["totals"]
        key = "AR-dStreamer" if "AR-dStreamer" in t else next(iter(t))
        got = {k: t[key][k] for k in ("exact", "prefix", "diverge")}
        ok(got["diverge"] == 0, f"{name}: zero divergence in fp32",
           f"{got['exact']}/{got['prefix']}/{got['diverge']}")
        ok(got == want, f"{name}: reproduces the reference counts",
           "" if got == want else f"expected {want}, got {got}")

    print("\nSTABLE -- model/checkpoint properties, independent of hardware")
    s = c["summary"]
    for label, got, want, tol in (
        ("acc_len", s["acc_len"], REF["acc_len"], 0.02),
        ("GSM8K AR %", s["gsm8k_ar"], REF["gsm8k_ar"], 1.0),
        ("GSM8K dStreamer %", s["gsm8k_ds"], REF["gsm8k_ds"], 1.0),
    ):
        ok(abs(got - want) <= tol, f"{label} ~ {want}", f"got {got:.3f}")
    if s["n_rows_total"] == REF["rows"]:
        ok(s["n_ans_same_prefix"] == REF["parity"],
           f"answer parity {REF['parity']}/{REF['rows']}",
           f"got {s['n_ans_same_prefix']}/{s['n_rows_total']}")
        ok(s["n_rows_matching"] == REF["n_exact"],
           f"bf16 exact-match rows {REF['n_exact']}/{REF['rows']}",
           f"got {s['n_rows_matching']}")
    else:
        notes.append(f"sample count {s['n_rows_total']} != {REF['rows']}; "
                     f"row-count checks skipped (different --n-batches or --max-new-tokens)")

    print("\nSTRUCTURAL")
    ok(s["n_fallback_compactions"] == 0, "zero fallback compactions")
    ok(not s["exactness_expected"], "bf16 arm does not assert exactness (by design)")

    print("\nTIMING -- tolerance applies; hardware legitimately moves these")
    print(f"  {'metric':<18}{'reference':>12}{'measured':>12}{'delta':>12}")
    for label, got, was in (("AR ms/step", s["ar_ms_per_step_full"], REF["ar_ms"]),
                            ("dStreamer ms/window", s["ds_ms_per_win_full"], REF["ds_ms"]),
                            ("speedup", s["speedup_vs_ar_end_to_end"], REF["speedup"])):
        print(f"  {label:<18}{was:>12.3f}{got:>12.3f}{got-was:>+12.3f}")
    dsp = s["speedup_vs_ar_end_to_end"] - REF["speedup"]
    ok(abs(dsp) <= SPEEDUP_TOL, f"speedup within {SPEEDUP_TOL} of {REF['speedup']}",
       f"got {s['speedup_vs_ar_end_to_end']:.3f} ({dsp:+.3f})")
    if abs(dsp) > 0.05:
        notes.append(f"speedup moved {dsp:+.3f}x -- within tolerance, but if this is the "
                     f"same GPU as the reference run it is worth understanding.")

    print(f"\n{'='*74}")
    for n in notes:
        print(f"  note: {n}")
    if notes:
        print()
    print(f"  HEADLINE: {s['speedup_vs_ar_end_to_end']:.3f}x   acc_len {s['acc_len']:.3f}   "
          f"GSM8K {s['gsm8k_ar']:.1f}/{s['gsm8k_ds']:.1f}   "
          f"@ max_new={c['config']['max_new_tokens']} B={c['config']['batch_size']}")
    print(f"  {'MATCHES REFERENCE' if not fails else 'FAILED: ' + str(fails)}")
    print(f"{'='*74}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/dstreamer_release"))
