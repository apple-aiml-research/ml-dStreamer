#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Run a whole benchmark suite from one config, unattended.

    PYTHONPATH=. <venv>/bin/python scripts/run_benchmark_suite.py suites/gsm8k_full.yaml
    ... --dry-run          # print the exact commands, run nothing
    ... --only gsm8k_b64_four_way   # one run by name
    ... --outdir <dir>     # default: $DS_ARTIFACT_DIR/<suite>, else vllm-port/results/<suite>

WHY A SUITE RUNNER RATHER THAN A SHELL LOOP
Results typed into an interactive shell live in scroll-back rather than in the repo, and a
disconnect kills the run. Here the suite is a committed file, the run is non-interactive, and
every result plus its log lands in one output directory.

WHAT IT GUARANTEES, each because the alternative has already gone wrong:

  * ONE FAILING RUN DOES NOT KILL THE SUITE. Each run is independent, failures are recorded,
    and the exit status is non-zero at the end so a scheduler still marks the job failed.
  * INPUT FILES ARE CHECKED BEFORE A RUN STARTS. `adapter:` and `prompts:` are local paths
    (the shipped suites carry <path/to/...> placeholders to fill in); a missing one fails
    that run up front instead of after several model loads.
  * --dry-run, so a bad config is discovered without loading a model.

SUITE FORMAT
    name: my_suite
    defaults:            # merged into every run; a run's own keys win
      adapter: <path/to/dstreamer-qwen3-4b-adapter.pt>
      repeats: 3
    runs:
      - name: math500_b64
        kind: benchmark        # or block_sweep
        dataset: math500
        arms: baseline dstreamer dflash
        batch_sizes: "64"
Keys map onto the harness flags of the same name (n_prompts -> --n-prompts, and so on;
prompts -> --prompts-file); `profile: true` sets VLLM_DSTREAMER_PROFILE=1, which times BOTH
drafts.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
ARTIFACTS = pathlib.Path(os.environ.get("DS_ARTIFACT_DIR", str(REPO / "results")))

# suite key -> harness flag. Anything not listed is rejected rather than ignored, so a typo
# in a suite is a startup error instead of a silently dropped setting.
FLAGS = {
    "adapter": "--adapter", "target": "--target", "draft_dir": "--draft-dir",
    "dflash": "--dflash", "dflash_spec": "--dflash-spec", "num_spec": "--num-spec",
    "eagle": "--eagle", "eagle_spec": "--eagle-spec",
    "max_tokens": "--max-tokens", "n_prompts": "--n-prompts",
    "prompts_per_seq": "--prompts-per-seq", "dataset": "--dataset",
    "prompts": "--prompts-file",
    "arms": "--arms", "batch_sizes": "--batch-sizes", "gpu_id": "--gpu-id",
    "draft_window": "--draft-window",
    # As a FLAG, not only the DS_MAX_MODEL_LEN env: benchmark_vllm_vs_dflash.sh re-sets that
    # env from its own --max-model-len default (2048) when it launches each arm, clobbering an
    # inherited value. Coding needs 6144 (max_tokens 4096 + prompt + <think>), so it must
    # arrive as the flag or the >2048 guard fires and the job dies.
    "max_model_len": "--max-model-len",
    # Coding runs generate 4096 thinking tokens over thousands of prompts, so a single arm
    # can exceed the 900s per-arm default. Raise it via the suite rather than editing the
    # harness default, which every math run depends on.
    "arm_timeout": "--arm-timeout",
}
SWEEP_FLAGS = {
    "blocks": "--blocks", "specs": "--specs", "batch_sizes": "--batch-sizes",
    "prompts_per_seq": "--prompts-per-seq", "gpu_id": "--gpu-id",
    # sweep_dflash_blocks.sh forwards anything it does not recognise to the benchmark.
    "adapter": "--adapter", "draft_dir": "--draft-dir", "dataset": "--dataset",
    "n_prompts": "--n-prompts", "max_tokens": "--max-tokens", "dflash": "--dflash",
    "target": "--target", "eagle": "--eagle", "eagle_spec": "--eagle-spec",
    "prompts": "--prompts-file",
    # Forwarded through the sweep's EXTRA passthrough to the benchmark; needed for coding's
    # 4096 max_tokens, same as the benchmark table above.
    "max_model_len": "--max-model-len",
    # Forwarded to the benchmark for the same long-coding-run reason as the table above.
    "arm_timeout": "--arm-timeout",
}
# dflash_spec is deliberately ABSENT from SWEEP_FLAGS: the sweep sets --dflash-spec itself,
# once per block, so accepting it here would let a suite silently fight the sweep.
# `prompts` names a PRE-RENDERED prompt file. For gpt-oss that is required rather than
# optional: re-rendering would re-run a chat template that bakes the current DATE into the
# system block, so two runs on different days would measure different prefixes -- silently,
# since nothing in the results would differ but the acceptance number. One file makes every
# batch in the ladder byte-identical by construction.
META = {"name", "kind", "repeats", "profile", "eager", "skip",
        "thinking", "ignore_eos", "max_model_len", "gpu_mem_util", "eagle_parallel"}
# Keys naming local input files, checked for existence before a run starts.
INPUT_FILES = ("adapter", "prompts")


def load_suite(path: pathlib.Path) -> dict:
    try:
        import yaml
    except ImportError:
        sys.exit(
            "FATAL: PyYAML is missing. Run this with the project venv's python "
            "(vLLM depends on PyYAML, so it is present there)."
        )
    suite = yaml.safe_load(path.read_text())
    if not isinstance(suite, dict) or "runs" not in suite:
        sys.exit(f"FATAL: {path} has no 'runs:' list")
    return suite


def build(run: dict, outdir: pathlib.Path) -> tuple[list[str], dict]:
    kind = run.get("kind", "benchmark")
    table = SWEEP_FLAGS if kind == "block_sweep" else FLAGS
    # A null value CLEARS an inherited default -- `dflash_spec: null` on a block_sweep run
    # drops the suite-wide value the sweep would otherwise fight. Cleared keys are not
    # "unknown", so they do not have to be valid for this kind.
    present = {k for k, v in run.items() if v is not None}
    unknown = sorted(present - set(table) - META)
    if unknown:
        sys.exit(
            f"FATAL: run {run.get('name')!r} ({kind}) has unknown key(s) {unknown}.\n"
            f"  Known: {sorted(set(table) | META)}\n"
            f"  Rejected rather than ignored, because a silently dropped setting means the\n"
            f"  suite measured something other than what it says."
        )
    if kind == "block_sweep":
        cmd = ["bash", str(REPO / "scripts/sweep_dflash_blocks.sh"),
               "--outdir", str(outdir / run["name"])]
    else:
        cmd = ["bash", str(REPO / "scripts/benchmark_vllm_vs_dflash.sh"),
               "--out", str(outdir / f"{run['name']}.json")]
        if run.get("eager"):
            cmd.append("--eager")
    # --thinking is a store-true flag (no value), so it cannot go through the valued FLAGS
    # loop; the coding adapter trained with <think> blocks and needs it. Applies to either
    # kind -- the block sweep forwards it to the benchmark.
    if run.get("thinking"):
        cmd.append("--thinking")
    # --ignore-eos: force fixed-length generation for a context-scaling probe. Store-true.
    if run.get("ignore_eos"):
        cmd.append("--ignore-eos")
    # --eagle-parallel is store-true. REQUIRED for amazon/GPT-OSS-20B-P-EAGLE, which drafts
    # all K in one pass; without it vLLM silently runs autoregressive EAGLE-3 instead.
    if run.get("eagle_parallel"):
        cmd.append("--eagle-parallel")
    for key, flag in table.items():
        if key in run and run[key] is not None:
            cmd += [flag, str(run[key])]
    env = dict(os.environ)
    if run.get("repeats"):
        env["REPEATS"] = str(run["repeats"])
    if run.get("profile"):
        env["VLLM_DSTREAMER_PROFILE"] = "1"
    # ENGINE SIZING travels as env rather than a flag, because bench_arm.py reads it there
    # and the harness passes the environment straight through to every arm -- so all arms in
    # a run are sized identically by construction. 2048 / 0.85 (sized for Qwen3-4B) are the
    # defaults; a 20B target needs both raised, and a run at different settings is not comparable to one
    # at the defaults (bench_arm records both in the result row so that is visible).
    if run.get("max_model_len"):
        env["DS_MAX_MODEL_LEN"] = str(run["max_model_len"])
    if run.get("gpu_mem_util"):
        env["DS_GPU_MEM_UTIL"] = str(run["gpu_mem_util"])
    return cmd, env


def missing_inputs(run: dict) -> list[str]:
    """Input-file keys of `run` that are unset placeholders or do not exist on disk.

    The adapter only matters when the dstreamer arm runs (block sweeps always include it).
    """
    needs_adapter = (run.get("kind") == "block_sweep"
                     or "dstreamer" in str(run.get("arms", "dstreamer")).split())
    out = []
    for key in INPUT_FILES:
        val = run.get(key)
        if val is None or (key == "adapter" and not needs_adapter):
            continue
        if str(val).startswith("<") or not pathlib.Path(str(val)).expanduser().is_file():
            out.append(f"{key}: {val}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="run just this run's name")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()

    suite_path = pathlib.Path(a.suite)
    if not suite_path.is_absolute():
        suite_path = REPO / a.suite
    if not suite_path.is_file():
        sys.exit(f"FATAL: no suite at {suite_path}")
    suite = load_suite(suite_path)
    name = suite.get("name") or suite_path.stem
    defaults = suite.get("defaults") or {}
    runs = [dict(defaults, **r) for r in suite["runs"]]
    if a.only:
        runs = [r for r in runs if r.get("name") == a.only]
        if not runs:
            sys.exit(f"FATAL: no run named {a.only!r} in {suite_path}")

    outdir = pathlib.Path(a.outdir) if a.outdir else ARTIFACTS / name
    print("=" * 78)
    print(f"  suite   : {name}  ({suite_path})")
    print(f"  runs    : {len(runs)}")
    print(f"  outdir  : {outdir}")
    print("=" * 78)

    if a.dry_run:
        for r in runs:
            cmd, env = build(r, outdir)
            extra = " ".join(f"{k}={v}" for k, v in sorted(env.items())
                             if k in ("REPEATS", "VLLM_DSTREAMER_PROFILE"))
            print(f"\n  {r.get('name')}"
                  f"{'  [SKIP]' if r.get('skip') else ''}")
            for miss in missing_inputs(r):
                print(f"    MISSING INPUT  {miss}")
            print(f"    {extra} {' '.join(shlex.quote(c) for c in cmd)}")
        print("\n  --dry-run: nothing executed")
        return 0

    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for i, run in enumerate(runs, 1):
        rn = run.get("name") or f"run{i}"
        print("\n" + "-" * 78)
        print(f"  [{i}/{len(runs)}] {rn}")
        print("-" * 78)
        if run.get("skip"):
            print("    skip: true")
            results.append({"name": rn, "status": "skipped"})
            continue
        missing = missing_inputs(run)
        if missing:
            for miss in missing:
                print(f"    MISSING INPUT  {miss}  -- set it to a local file in the suite")
            results.append({"name": rn, "status": "missing_input"})
            continue
        cmd, env = build(run, outdir)
        log = outdir / f"{rn}.log"
        print(f"    {' '.join(shlex.quote(c) for c in cmd)}")
        print(f"    log: {log}")
        t0 = time.perf_counter()
        with log.open("w") as fh:
            # Stream to the log AND to stdout, so a job log shows progress rather than
            # going silent for an hour.
            proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                fh.write(line)
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait()
        dt = time.perf_counter() - t0
        status = "ok" if rc == 0 else f"exit {rc}"
        print(f"    -> {status} in {dt / 60:.1f} min")
        results.append({"name": rn, "status": status, "minutes": round(dt / 60, 1),
                        "log": str(log)})

    # THE COMBINED TABLE, ACROSS RUNS. A per-run table cannot show DFlash's other block
    # sizes, because those come from a separate invocation with its own baseline. This one
    # keeps each arm against the baseline measured in ITS run and names the run per row.
    try:
        sys.path.insert(0, str(REPO / "scripts"))
        import summary_table
        runs_out = []
        for f in sorted(outdir.rglob("*.json")):
            if f.name == "suite_summary.json":
                continue
            try:
                rows = json.loads(f.read_text())
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(rows, list) and rows:
                runs_out.append((str(f.relative_to(outdir).with_suffix("")), rows))
        if runs_out:
            print("\n" + "=" * 78)
            print("  SUITE SUMMARY -- every arm, each against its own run's baseline")
            print("=" * 78)
            for line in summary_table.render(runs_out, show_run=len(runs_out) > 1):
                print(line)
    except Exception as exc:  # noqa: BLE001 - never fail a finished suite on a table
        print(f"\n  (combined table unavailable: {exc})")

    summary = outdir / "suite_summary.json"
    summary.write_text(json.dumps({"suite": name, "runs": results}, indent=2))
    print("\n" + "=" * 78)
    for r in results:
        print(f"  {r['status']:<10} {r['name']}")
    print(f"  summary: {summary}")
    print("=" * 78)
    bad = [r for r in results if r["status"] not in ("ok", "skipped")]
    if bad:
        print(f"  {len(bad)} run(s) FAILED -- exiting non-zero so the job is marked failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
