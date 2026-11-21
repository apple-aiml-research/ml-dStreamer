#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The headline table, in one place, so a run and a suite print the identical thing.

    python scripts/summary_table.py /tmp/gsm8k_artifacts/gsm8k_full
    python scripts/summary_table.py results.json

Importable as `render(rows_by_run)` so scripts/benchmark_vllm_vs_dflash.sh can print it at
the end of a run and scripts/run_benchmark_suite.py can print it across a whole suite.

COLUMNS, and why each is here

  tot tok/s (prompt + generated) / wall. The system-level number: every token moved.
  out tok/s generated / wall. Prefill sits inside that wall clock and is identical across
            arms, so it is a constant on both sides of any ratio taken from this column,
            which COMPRESSES the speedup.
  dec tok/s generated / (wall - measured prefill). The rate speculation actually acts on.
            Prefill is measured directly by a timed max_tokens=1 pass over the same prompts,
            because continuous batching has NO clean wall-clock prefill/decode boundary --
            chunked prefill for a newly admitted request interleaves with decode for the
            ones already running, so the last request's first token lands near the end of
            the run and per-request TTFT cannot be turned into a split.
  spd/e2e   out tok/s over the baseline's, measured IN THE SAME RUN.
  spd/dec   dec tok/s over the baseline's, same run. Blank unless both arms have it, rather
            than silently falling back to the e2e ratio.
            Absolute throughput is NOT comparable across runs -- the same config varies
            from machine to machine -- which is why a speedup column always sits beside
            it. Mixing denominators across runs is the one thing this table exists to
            prevent: DFlash's block sizes come from a different invocation than the
            four-way run.
  tok/iter  accepted + 1 per window. NOT comparable across arms with different K -- DFlash-b16
            drafts 15 tokens where dStreamer drafts 3, and this metric rewards drafting more
            regardless of cost. That is exactly why tok/s is the ranking column.
  tok/row   decode_tokens / n_prompts. The check that every arm did the same work; if this
            column diverges the speedups are invalid however good they look.
  KVdrf     GiB of the KV pool the DRAFTER takes, so the target keeps less context. Measured,
            not modelled: bytes/token comes from the baseline arm's own pool and capacity, and
            each arm's draft KV is pool - capacity * that rate.
  acc%      task accuracy over every output. Speculative decoding is supposed to be
            output-identical, so this subsumes the first-64-token divergence check.

THERE IS NO KVtgt COLUMN, deliberately. The pool is fixed by gpu_memory_utilization, so the
target's SHARE of it is just the pool minus KVdrf -- guaranteed to be largest for the method
with no draft cache. Printing it would restate the same advantage twice under a name that
implies the target's cache differs between methods, which it does not.
"""

from __future__ import annotations

import json
import pathlib
import sys

ORDER = ["baseline", "dstreamer", "dflash", "eagle3", "eagle"]
LABEL = {"baseline": "AR (baseline)", "dstreamer": "dStreamer",
         "dflash": "dflash", "eagle3": "eagle3", "eagle": "eagle"}


def arm_label(r: dict) -> str:
    arm = r["arm"].split(":")[0]          # dflash:3 -> dflash (the window comes from the row)
    base = LABEL.get(arm, arm)
    if arm == "dstreamer" and r.get("drafts"):
        return f"{base} K={r['draft_tokens'] // max(r['drafts'], 1) + 1}"
    if arm == "dflash" and r.get("drafts"):
        return f"{base} blk={r['draft_tokens'] // max(r['drafts'], 1) + 1}"
    return base


def _sort_key(label: str):
    # numeric window last, so "dflash blk=4" sorts before "dflash blk=16"
    tail = label.rsplit("=", 1)[-1]
    n = int(tail) if tail.isdigit() else 0
    for i, a in enumerate(ORDER):
        if label.startswith(LABEL.get(a, a)):
            return (i, n, label)
    return (len(ORDER), n, label)


def render(rows_by_run: list[tuple[str, list[dict]]], show_run: bool = False) -> list[str]:
    """rows_by_run: [(run_name, [result dicts])]. Returns lines, ready to print."""
    cells: dict[int, dict[str, list]] = {}
    ds_of: dict[int, str] = {}
    for run, rows in rows_by_run:
        by_bs: dict[int, list[dict]] = {}
        for r in rows:
            by_bs.setdefault(r.get("max_num_seqs") or 0, []).append(r)
        for bs, group in by_bs.items():
            base = next((x for x in group if x["arm"] == "baseline"), None)
            if base is None or not base.get("decode_tok_per_s"):
                continue
            ds_of[bs] = group[0].get("dataset", "?")
            for r in group:
                cells.setdefault(bs, {}).setdefault(arm_label(r), []).append((run, r, base))

    out: list[str] = []
    for bs in sorted(cells):
        arms = cells[bs]
        any_r = next(iter(arms.values()))[0][1]
        out.append("")
        out.append(f"  {ds_of[bs]}  batch {bs}  n_prompts={any_r.get('n_prompts')}  "
                   f"max_tokens={any_r.get('max_tokens')}")
        hdr = (f"  {'B':>4}  {'method':<18}{'tot tok/s':>10}{'out tok/s':>10}"
               f"{'dec tok/s':>10}{'spd/e2e':>9}{'spd/dec':>9}{'tok/iter':>9}"
               f"{'tok/row':>8}{'KVdrf':>7}{'acc%':>7}")
        if show_run:
            hdr += "  run"
        out.append(hdr)
        out.append("  " + "-" * (len(hdr) - 2))

        # bytes/token of the TARGET's KV, from the baseline arm itself: its whole pool serves
        # the target, so pool / capacity is the rate. Everything else follows from it.
        _, _, base = next(iter(arms.values()))[0]
        rate = None
        if base.get("kv_pool_gib") and base.get("kv_cache_tokens"):
            rate = base["kv_pool_gib"] / base["kv_cache_tokens"]

        first = True
        for label in sorted(arms, key=_sort_key):
            entries = arms[label]
            run, r, b = entries[0]
            sps = [x["decode_tok_per_s"] / y["decode_tok_per_s"] for _, x, y in entries]
            sp = sum(sps) / len(sps)
            npr = r.get("n_prompts") or 0
            tok_row = (r.get("decode_tokens") or 0) / npr if npr else 0
            if r["arm"] == "baseline":
                kvd = "0.0"
            elif r.get("drafter_zero_kv_blocks"):
                # Asserted by vLLM's own log line, not inferred from a subtraction.
                kvd = "0.0"
            elif rate and r.get("kv_pool_gib") and r.get("kv_cache_tokens"):
                kvd = f"{max(0.0, r['kv_pool_gib'] - r['kv_cache_tokens'] * rate):.1f}"
            else:
                kvd = "--"
            acc = r.get("accuracy")
            # spd/dec uses the decode-only rate when BOTH this arm and the baseline have it;
            # otherwise it is left blank rather than silently falling back to the e2e ratio.
            dec = r.get("decode_only_tok_per_s")
            bdec = b.get("decode_only_tok_per_s")
            spd_dec = f"{dec / bdec:.2f}x" if (dec and bdec) else "--"
            tot = r.get("total_tok_per_s")
            line = (f"  {(str(bs) if first else ''):>4}  {label:<18}"
                    f"{(f'{tot:,.0f}' if tot else '--'):>10}"
                    f"{r['decode_tok_per_s']:>10,.0f}"
                    f"{(f'{dec:,.0f}' if dec else '--'):>10}"
                    f"{sp:>8.2f}x{spd_dec:>9}"
                    f"{(r.get('tok_per_iter') or 1.0):>9.2f}{tok_row:>8.0f}{kvd:>7}"
                    f"{(f'{100 * acc:.1f}' if acc is not None else '--'):>7}")
            if show_run:
                line += f"  {run}"
            out.append(line)
            first = False

        spreads = {l: (min(s), max(s)) for l, s in
                   ((l, [x["decode_tok_per_s"] / y["decode_tok_per_s"]
                         for _, x, y in arms[l]]) for l in arms) if len(s) > 1}
        if spreads:
            out.append("")
            for l, (lo, hi) in spreads.items():
                out.append(f"    {l} re-measured across runs: {lo:.3f}x - {hi:.3f}x "
                           f"(spread {100 * (hi / lo - 1):.1f}%)")
        if any(r.get("drafter_zero_kv_blocks") for e in arms.values() for _, r, _ in e):
            out.append("")
            out.append("    KVdrf = GiB of the KV pool the DRAFTER holds, so the target keeps"
                       " less context.")
            out.append("    dStreamer's 0.0 is asserted, not derived: vLLM logs \"the drafter"
                       " allocates no")
            out.append("    KV cache blocks\" because its adapter aliases the target's layers"
                       " via")
            out.append("    kv_sharing_target_layer_name. The others hold their own paged"
                       " blocks.")
    out.append("")
    out.append("  tot tok/s = (prompt + generated) / wall, the system-level number.")
    out.append("  out tok/s = generated / wall. dec tok/s = generated / (wall - measured")
    out.append("  prefill), the rate speculation actually acts on -- its denominator is the")
    out.append("  only estimated one, from a timed max_tokens=1 pass over the same prompts.")
    out.append("  spd/e2e and spd/dec are both against the baseline measured in the SAME run;")
    out.append("  absolute tok/s is NOT comparable across runs. tok/iter is not comparable")
    out.append("  across arms with different K -- rank on throughput, which prices the draft.")
    out.append("  tok/row equal across arms is the check that they all did the same work.")
    return out


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = pathlib.Path(sys.argv[1])
    runs: list[tuple[str, list[dict]]] = []
    if target.is_dir():
        for f in sorted(target.rglob("*.json")):
            if f.name == "suite_summary.json":
                continue
            try:
                rows = json.loads(f.read_text())
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(rows, list) and rows:
                runs.append((str(f.relative_to(target).with_suffix("")), rows))
    else:
        runs.append((target.stem, json.loads(target.read_text())))
    if not runs:
        sys.exit(f"FATAL: no result JSONs at {target}")
    for line in render(runs, show_run=len(runs) > 1):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
