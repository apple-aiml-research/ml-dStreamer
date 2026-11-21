#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The overhead report's ceiling arithmetic, against a 1/8/32/128 sweep fixture.

WHY THIS EXISTS
Dividing speedup by tok/iter silently assumes the verify pass is free. That is nearly true
at batch 1 and badly wrong at high batch, where it overstates the remaining headroom. The
report instead prices the ceiling against a verify pass of its real width.

Two properties are asserted here:

  1. the width-aware ceiling must reproduce hand-computed values from the fixture sweep;
  2. an extrapolated ceiling must be REPORTED as extrapolated, because the batch-128 row
     rests entirely on a 512-token forward that sweep does not contain.

This drives the SHIPPED report block, extracted from the benchmark script, rather than a
copy of its arithmetic -- a copy would keep passing after the real formula drifted.
"""

import json
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
BENCH = REPO / "scripts" / "benchmark_vllm_vs_dflash.sh"

# Fixture sweep, gamma=3 (so K=4).
# Baseline tok/s, then dStreamer tok/s / tok_per_iter / median draft ms.
SWEEP = {
    1: (234.4, 570.1, 3.104, 0.876),
    8: (1743.9, 4137.0, 3.149, 0.960),
    32: (5967.1, 12472.9, 3.186, 1.105),
    128: (16262.9, 21419.7, 3.195, 1.760),
}


def _lines():
    # first_output_ids identical across arms so the losslessness check reports LOSSLESS and
    # prompt_tokens identical so the WORKLOADS DIFFER guard stays quiet -- neither is what
    # this test is about, but the report reads both and refuses to render without them.
    ids = [10061, 594, 1438, 1495, 279, 3491, 3019, 553, 3019, 311]
    out = []
    for bs, (base_tps, ds_tps, tpi, draft) in SWEEP.items():
        common = {
            "max_num_seqs": bs, "dataset": "gsm8k", "toy_prompts": False,
            "n_prompts": bs * 16, "prompt_tokens": bs * 90, "max_tokens": 512,
            "enforce_eager": False, "warmup_incomplete": False, "load_s": 18.0,
            "first_output_ids": ids, "decode_tokens": 1000,
        }
        out.append({
            "arm": "baseline", "decode_tok_per_s": base_tps, "tok_per_iter": 1.0,
            "drafts": 0, "draft_tokens": 0, "accepted_tokens": 0,
            "acceptance_rate": None, "wall_s": 20.0, "wall_s_all": [20.0, 20.0],
            **common,
        })
        out.append({
            "arm": "dstreamer", "decode_tok_per_s": ds_tps, "tok_per_iter": tpi,
            "drafts": 1000, "draft_tokens": 3000, "accepted_tokens": 720,
            "acceptance_rate": 0.72, "wall_s": 10.0, "wall_s_all": [10.0, 10.0],
            "draft_cost": {"median_ms": draft, "p10_ms": draft * 0.98,
                           "p90_ms": draft * 1.04, "max_ms": 72.0},
            **common,
        })
    return out


def _report_block():
    """The python heredoc that renders the report, lifted out of the shell script."""
    src = BENCH.read_text()
    m = re.search(r"^DS_PARALLEL=.*?<<'P'\n(.*?)\n^P$", src, re.S | re.M)
    assert m, "could not find the report heredoc in %s -- has it moved?" % BENCH.name
    return m.group(1)


def run_report(lines, batches):
    block = _report_block()
    with tempfile.TemporaryDirectory() as d:
        lf = pathlib.Path(d) / "r.lines"
        lf.write_text("\n".join(json.dumps(x) for x in lines))
        out = pathlib.Path(d) / "r.json"
        script = pathlib.Path(d) / "report.py"
        script.write_text(block)
        env = {"DS_PARALLEL": " ".join(str(b) for b in batches), "PATH": "/usr/bin:/bin"}
        p = subprocess.run([sys.executable, str(script), str(lf), str(out)],
                           capture_output=True, text=True, env=env)
        if p.returncode != 0:
            raise AssertionError(f"report block failed:\n{p.stdout}\n{p.stderr}")
        return p.stdout


def overhead_rows(text):
    """Parse the OVERHEAD table into {batch: [cells]}."""
    rows = {}
    inside = False
    for ln in text.splitlines():
        if "OVERHEAD" in ln:
            inside = True
            continue
        if inside:
            if ln.startswith("  draft ") or ln.strip().startswith("naive"):
                break
            cells = ln.split()
            if cells and re.fullmatch(r"\d+", cells[0]):
                rows[int(cells[0])] = cells
    return rows


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        raise AssertionError(name + " " + detail)


def main():
    print(__doc__.strip().splitlines()[0])
    print()
    batches = sorted(SWEEP)
    text = run_report(_lines(), batches)
    rows = overhead_rows(text)
    check("all four batches appear in the overhead table",
          sorted(rows) == batches, f"got {sorted(rows)}")

    # Hand-computed, from the sweep above. step = 1000*B/base_tps;
    # window = 1000*B*tpi/ds_tps; real ceiling = tpi * step(B)/step(4B).
    #
    # step(4B) is in the sweep for B in {8,32} (4B = 32,128 are both in the sweep). For the
    # others it is derived from the curve the same way the report does it, and the
    # distinction matters: step(4) must come from INTERPOLATING 1..8, not from a fit on the
    # 32..128 tail. The tail slope is the compute-bound one, and using it out at 4 tokens
    # overprices the verify pass and understates batch 1's ceiling.
    step = {b: 1000.0 * b / SWEEP[b][0] for b in batches}

    def want_step_at(n):
        if n in step:
            return step[n]
        pts = sorted(step.items())
        lo = [p for p in pts if p[0] < n]
        hi = [p for p in pts if p[0] > n]
        (x0, y0), (x1, y1) = (lo[-1], hi[0]) if (lo and hi) else (
            pts[-2:] if lo else pts[:2])
        return y0 + (y1 - y0) * (n - x0) / (x1 - x0)

    for b in batches:
        base_tps, ds_tps, tpi, _ = SWEEP[b]
        wide_ms = want_step_at(4 * b)
        want_real = tpi * step[b] / wide_ms
        want_of = 100.0 * (ds_tps / base_tps) / want_real
        got_real = float(rows[b][-2].rstrip("x"))
        got_of = float(rows[b][-1].rstrip("%"))
        check(f"batch {b:>3} real ceiling {want_real:.2f}x",
              abs(got_real - want_real) < 0.02, f"report says {got_real:.2f}x")
        check(f"batch {b:>3} of-real {want_of:.0f}%",
              abs(got_of - want_of) <= 1.0, f"report says {got_of:.0f}%")

    # The whole point: the naive column must NOT be what headroom is judged against.
    of_real_128 = float(rows[128][-1].rstrip("%"))
    naive_128 = 100.0 * (SWEEP[128][1] / SWEEP[128][0]) / SWEEP[128][2]
    check("batch 128 is nearly optimal on the width-aware ceiling",
          of_real_128 > 90, f"of-real {of_real_128:.0f}%")
    check("...while the naive ceiling would have claimed huge headroom",
          naive_128 < 50, f"naive would say {naive_128:.0f}%")

    # Provenance must be surfaced, not buried: batch 1 needs step(4) and batch 128 needs
    # step(512), neither in the sweep.
    check("extrapolated/interpolated ceilings are flagged with *",
          "*" in rows[128][6] or "*" in " ".join(rows[128]),
          f"row: {' '.join(rows[128])}")
    check("the missing widths are named in the output",
          "512-token forward was never measured" in text)
    check("and a command to measure them is given",
          "--batch-sizes" in text and "512" in text and "--arms" in text)

    # The >100% guard. of-real above 100% is impossible -- you cannot beat your own
    # ceiling -- and it can happen because step(N) charges N sequences of KV reads while a K-wide verify at batch B has only
    # B sequences. When that happens the report must SAY the model is wrong rather than
    # print a number that reads like a measurement.
    hot = [dict(r) for r in _lines()]
    for r in hot:
        if r["arm"] == "dstreamer" and r["max_num_seqs"] == 128:
            r["decode_tok_per_s"] *= 1.9      # push speedup past the ceiling
    t3 = run_report(hot, batches)
    r3 = overhead_rows(t3)
    of3 = r3[128][-1]
    check("of-real past 100% is marked with !", of3.endswith("!"), f"got {of3}")
    check("...and explained as the model overcharging the verify pass",
          "THE CEILING IS WRONG WHERE MARKED" in t3 and "MORE headroom" in t3)
    check("the unmodified sweep does NOT trip that guard",
          "THE CEILING IS WRONG WHERE MARKED" not in text)

    # Provenance words must be spelled out in full, not built from a truncated stem
    # ("{prov}ated" would yield "interpated"/"extrapated").
    check("provenance is a real word",
          "interpolated" in text or "extrapolated" in text,
          str([w for w in text.split() if "polat" in w or "rapat" in w][:3]))
    check("...and not the truncated form", "interpated" not in text
          and "extrapated" not in text)

    # Widths in the sweep must NOT be flagged -- 4*8=32 and 4*32=128 are both in the sweep.
    check("batch 8's ceiling is measured, not starred",
          "*" not in rows[8][6], f"row: {' '.join(rows[8])}")

    # FAULT INJECTION: drop the baseline points the ceiling depends on. Batch 8's ceiling
    # is read directly off step(32); without it the report must fall back to extrapolation and
    # produce a different number. If it comes out unchanged, the column is not reading the
    # measured width curve at all and every ceiling above is a coincidence.
    thin = [r for r in _lines()
            if not (r["arm"] == "baseline" and r["max_num_seqs"] in (32, 128))]
    r2 = overhead_rows(run_report(thin, [1, 8]))
    before = rows[8][-2]
    after = r2[8][-2] if 8 in r2 and len(r2[8]) > 2 else "<row gone>"
    check("FAULT INJECTION: losing step(32) changes batch 8's ceiling",
          after != before, f"{before} -> {after} (must differ)")
    check("FAULT INJECTION: and the now-derived ceiling is flagged",
          after == "<row gone>" or "*" in " ".join(r2[8]),
          f"row: {' '.join(r2.get(8, []))}")

    print("\n  naive vs width-aware ceiling for this sweep:")
    print(f"    {'batch':>6} {'naive':>7} {'real':>7} {'of real':>8}")
    for b in batches:
        base_tps, ds_tps, tpi, _ = SWEEP[b]
        print(f"    {b:>6} {tpi:>6.2f}x {rows[b][-2]:>7} {rows[b][-1]:>8}")
    print("\n  ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
