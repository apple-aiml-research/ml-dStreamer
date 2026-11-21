#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Run ONE benchmark arm under vLLM and print its result as a JSON line.

    DS_ARM=dstreamer python vllm_port/bench_arm.py

Driven by scripts/benchmark_vllm_vs_dflash.sh, which runs the arms in sequence. All
configuration arrives through the environment so the shell owns the matrix and this file
owns one measurement.

WHY ONE ARM PER PROCESS
vLLM does not release a built engine's KV cache, cudagraph pool or compiled artifacts
cleanly enough to construct a second engine in the same interpreter; the second load
reports a fraction of the memory and captures graphs against a polluted allocator. So
each arm runs in its own process and pays its own model load.

WHAT MAKES THE ARMS COMPARABLE
  - identical prompts, from the same loader and chat template the eager harness uses
    (common/datasets_bench.py, inference/dstreamer/prompt_format.py), so a
    number here is directly comparable with the eager implementation's
  - identical target, dtype, max_model_len, gpu_memory_utilization and sampling
  - a WARMUP pass excluded from timing, because the first call compiles and captures
  - decode tokens counted from the actual output ids, not estimated

WHAT tok/s MEASURES, AND WHY IT IS THE HEADLINE
tok/iter (1 + accepted/drafts) rewards drafting more tokens per window regardless of what
that costs. DFlash-b16 drafts a 16-token block; dStreamer at K=4 drafts 3. Comparing
tok/iter across those is comparing different quantities. Wall-clock output tok/s is the
thing a user experiences and the only figure that prices the draft's own cost, so it is
reported first and tok/iter is kept as a diagnostic.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time

# THE EAGER IMPLEMENTATION LIVES AT THE REPO ROOT, NOT IN vllm-port/. The prompt formatter
# and dataset loader come from there; dstreamer_root() locates it and puts it on sys.path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from vllm_port import dstreamer_root  # noqa: E402

DS_ROOT = dstreamer_root()


def env(name: str, default: str | None = None) -> str:
    v = os.environ.get(name, default)
    if v is None:
        raise SystemExit(f"{name} must be set")
    return v


_DATASET_ROWS: int | None = None
_REPEAT_FACTOR: float = 1.0
# (reference answer, dataset name) per prompt, in order, for scoring. The
# dataset name is per-row because a pooled dataset mixes scorers.
_REFS: list[tuple[str, str]] = []
# Whether acc% means anything for THIS prompt set. A pre-rendered file can legitimately carry
# prompts whose answers are unscoreable -- render_gptoss_prompts.py --style bare matches the
# gpt-oss adapter's TRAINING prefix, which never asks for \boxed{}, so math500's scorer finds
# nothing to extract and returns 0. That is a property of the prompts, not a regression, and
# must not read as one.
# None means "not stated", which is the case for every dataset built here.
_ACC_MEANINGFUL: bool | None = None


def load_prompts_file(tokenizer, path: str, n: int) -> list:
    """Pre-rendered prompts from a jsonl, fed to the engine as TOKEN IDS.

    WHY THIS EXISTS, and why it is the only safe path for gpt-oss.
    gpt-oss's harmony chat template bakes a DATE into the system block:

        Current date: <date>

    The adapter was trained on prompts rendered on one fixed date with reasoning_effort="low".
    Re-rendering the template at benchmark time puts TODAY's date in the system block, so the
    drafter conditions on a prefix it never saw. The rendered prompt matches the training
    reference only when BOTH the effort and the date are pinned. Nothing raises; acceptance
    just drops -- the same prefix-mismatch failure as an unexpected <think> block.

    So the prompts are supplied already rendered, and TOKEN IDS are preferred over the string:
    passing a str lets the engine tokenize it, and whether that adds a BOS is a property of the
    tokenizer rather than of anything we control. TokensPrompt removes the question.

    Accepted per line: prompt_token_ids (best), else rendered_prompt, else prompt. A reference
    answer under ref/answer/solution is kept for the acc% column.
    """
    from vllm.inputs.llm import TokensPrompt

    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"\nFATAL: {path} has no rows")

    ids_seen = sum(1 for r in rows if r.get("prompt_token_ids"))
    out, refs = [], []
    for i in range(n):
        r = rows[i % len(rows)]
        tid = r.get("prompt_token_ids")
        if not tid:
            text = r.get("rendered_prompt") or r.get("prompt")
            if not text:
                raise SystemExit(
                    f"\nFATAL: {path} row {i % len(rows)} has none of prompt_token_ids, "
                    f"rendered_prompt, prompt.\n  A pre-rendered prompt file must carry the "
                    f"EXACT string served at training time; this one carries nothing usable."
                )
            # add_special_tokens=False: the rendered string already contains every control
            # token the template emits, and a tokenizer-added BOS would be one the adapter
            # never saw at position 0.
            tid = tokenizer.encode(text, add_special_tokens=False)
        out.append(TokensPrompt(prompt_token_ids=list(tid)))
        refs.append((str(r.get("ref") or r.get("answer") or r.get("solution") or ""),
                     r.get("source") or "prompts_file"))
    _REFS.clear()
    _REFS.extend(refs)
    global _DATASET_ROWS, _REPEAT_FACTOR, _ACC_MEANINGFUL
    # False if ANY row says so: a pooled file mixing scoreable and unscoreable prompts gives
    # one accuracy figure over both, so the weaker claim is the only honest one.
    flags = [r["accuracy_meaningful"] for r in rows if "accuracy_meaningful" in r]
    _ACC_MEANINGFUL = all(flags) if flags else None
    _DATASET_ROWS = len(rows)
    _REPEAT_FACTOR = n / len(rows)
    print(f"  prompts: {path} ({len(rows)} rows, {ids_seen} with token ids), n={n}, "
          f"repeat {_REPEAT_FACTOR:.2f}x", file=sys.stderr)
    if ids_seen < len(rows):
        print(f"  note: {len(rows) - ids_seen} row(s) lacked prompt_token_ids and were "
              f"tokenized here with add_special_tokens=False", file=sys.stderr)
    if n > len(rows):
        print(f"  WARNING: asked for {n} prompts from {len(rows)} rows, so each repeats "
              f"{_REPEAT_FACTOR:.1f}x; prefix caching makes repeats cheap and acceptance has "
              f"only {len(rows)} independent samples.", file=sys.stderr)
    return out


def build_prompts(tokenizer, dataset: str, n: int,
                  enable_thinking: bool = False) -> list[str]:
    """The eager harness's prompts, verbatim, so the two runs are the same experiment.

    A MISSING `datasets` IS A HARD ERROR, NOT A FALLBACK. Substituting the 4 built-in
    prompts would be a degenerate workload: with prefix caching on, many copies of 4
    prompts have throughput inflated by cache hits, and an arm that did have `datasets`
    would process a different workload from the arms it is compared against. A warning
    would be invisible among thousands of lines of engine logs.

    Set DS_ALLOW_TOY_PROMPTS=1 to opt into the built-in set deliberately, for a smoke
    test. Results from that mode are marked so they cannot be mistaken for a benchmark.
    """
    from inference.dstreamer.prompt_format import format_prompt

    try:
        from common import datasets_bench

        # POOLING, so small splits can be combined. "aime25+aime26" loads both in full and
        # concatenates before slicing to n.
        #
        # WHY: the independent unit of an acceptance measurement is the PROBLEM, not the
        # window. Thousands of windows nested inside a 30-problem split still have an
        # effective n near 30, so the standard error is set by the problem count; pooling
        # splits shrinks it.
        if "+" in dataset:
            names = [x for x in dataset.split("+") if x]
            pooled, totals = [], []
            for nm in names:
                spec = datasets_bench.SPECS.get(nm)
                if spec is None:
                    raise SystemExit(
                        f"\nFATAL: unknown dataset {nm!r} in {dataset!r}; have "
                        f"{sorted(datasets_bench.SPECS)}\n"
                    )
                sub, sub_total = datasets_bench.load(nm, spec["n_rows"])
                for r in sub:
                    r["_ds"] = nm          # which scorer this row belongs to
                pooled.extend(sub)
                totals.append(f"{nm}={sub_total}")
            total = len(pooled)
            # Cycle only if asked for more than the pool holds, matching load()'s own rule.
            rows = [pooled[i % total] for i in range(n)]
            _REFS.clear()
            _REFS.extend((r.get("ref", ""), r.get("_ds", names[0])) for r in rows)
            print(f"  prompts: pooled {dataset} ({', '.join(totals)}; {total} total), "
                  f"n={n}", file=sys.stderr)
            # ASKING FOR FEWER THAN THE POOL HOLDS DEFEATS THE POOLING. The slice is taken
            # in order, so n=30 from a 60-problem aime25+aime26 pool returns aime25 alone --
            # the exact single-set measurement the pool was meant to replace, wearing a
            # pooled label.
            if n < total:
                print(
                    f"  WARNING: n={n} is fewer than the {total} pooled rows, so this used "
                    f"only the first {n} in order and NOT the whole pool. Pass "
                    f"--n-prompts {total} (or a multiple) to use every problem.",
                    file=sys.stderr,
                )
        else:
            rows, total = datasets_bench.load(dataset, n)
            _REFS.clear()
            _REFS.extend((r.get("ref", ""), dataset) for r in rows)
            print(f"  prompts: {dataset} ({total} rows available), n={n}", file=sys.stderr)
        # DEGENERATE WORKLOAD BY A SECOND ROUTE. datasets_bench.load cycles -- ds[i % len]
        # -- so asking for more prompts than the split holds silently repeats them. That is
        # the same failure the toy-prompt path hard-errors on: with prefix caching on,
        # repeated prompts measure cache hits, and identical prompts produce identical
        # greedy continuations, so the acceptance statistic has the effective sample size of
        # the SPLIT, not of n.
        global _REPEAT_FACTOR, _DATASET_ROWS
        _DATASET_ROWS = total
        _REPEAT_FACTOR = n / total if total else 0.0
        if n > total:
            print(
                f"  WARNING: {dataset} has {total} rows but {n} prompts were requested, so "
                f"each is repeated {_REPEAT_FACTOR:.1f}x. Prefix caching makes repeats far "
                f"cheaper than real traffic, and acceptance has only {total} independent "
                f"samples. Pass --n-prompts {total} for one clean pass.",
                file=sys.stderr,
            )
        return [format_prompt(tokenizer, r["prompt_text"], "chat",
                              enable_thinking=enable_thinking) for r in rows]
    except ImportError as exc:
        if os.environ.get("DS_ALLOW_TOY_PROMPTS") != "1":
            raise SystemExit(
                f"\nFATAL: cannot load the {dataset} dataset ({exc}).\n\n"
                f"  Every arm must run the SAME prompts or the comparison is meaningless,\n"
                f"  and a small repeated set is not a benchmark: with prefix caching on,\n"
                f"  512 copies of 4 prompts measures cache hits.\n\n"
                f"  Fix it:\n"
                f"    <venv>/bin/pip install datasets\n\n"
                f"  Or, to smoke-test with built-in prompts and NOT benchmark:\n"
                f"    DS_ALLOW_TOY_PROMPTS=1 ...\n"
            ) from exc
        print(
            "  DS_ALLOW_TOY_PROMPTS=1: using 4 built-in prompts. NOT A BENCHMARK -- "
            "prefix caching makes repeated prompts far faster than real traffic.",
            file=sys.stderr,
        )
        base = [
            "What is 17 * 23? Think step by step.",
            "Natalia sold clips to 48 friends in April, and half as many in May. "
            "How many clips did she sell altogether?",
            "If a train travels 60 miles in 1.5 hours, what is its average speed?",
            "A rectangle has perimeter 34 and area 60. What are its side lengths?",
        ]
        return [format_prompt(tokenizer, base[i % len(base)], "chat",
                              enable_thinking=enable_thinking) for i in range(n)]


def spec_config(arm: str) -> dict | None:
    if arm == "baseline":
        return None
    if arm == "dstreamer":
        return {
            "method": "dstreamer",
            "model": env("DS_DRAFT"),
            "num_speculative_tokens": int(env("DS_NUM_SPEC")),
        }
    if arm == "dflash":
        # num_speculative_tokens is REQUIRED even though the draft config carries the
        # block size; vLLM does not infer it. b16 means a 16-token block, so 15 drafted
        # tokens follow the bonus token -- the same K-1 relationship dStreamer has.
        return {
            "method": "dflash",
            "model": env("DS_DFLASH_MODEL"),
            "num_speculative_tokens": int(env("DS_DFLASH_NUM_SPEC")),
        }
    if arm in ("eagle", "eagle3"):
        # EAGLE-3 CONSUMES THE TARGET'S HIDDEN STATES, and more of them than DFlash does:
        # it concatenates several layers' outputs (eagle_aux_hidden_state_layer_ids) into
        # its draft input, where the dStreamer adapter sees only cached K/V. That makes it a
        # useful third point for comparing drafters by how much target state they consume.
        #
        # THE CHECKPOINT MUST MATCH THE TARGET'S hidden_size. The draft's fc layer is sized
        # target_hidden_size * num_aux_features (qwen3_eagle3.py:209-212), so a Qwen3-8B
        # drafter (4096) cannot serve Qwen3-4B (2560). It will not silently degrade -- it
        # fails to load.
        cfg = {
            "method": arm,
            "model": env("DS_EAGLE_MODEL"),
            "num_speculative_tokens": int(env("DS_EAGLE_NUM_SPEC", "3")),
        }
        # PARALLEL DRAFTING IS PART OF THE CHECKPOINT, NOT A TUNING KNOB. P-EAGLE
        # (amazon/GPT-OSS-20B-P-EAGLE) emits all K drafts in ONE forward and its model card's
        # launch config passes parallel_drafting: true. Omitting it does NOT fail -- vLLM runs
        # autoregressive EAGLE-3 instead, which is a different method, so the arm would report
        # results for a different method than the checkpoint's. AngelSlim/Qwen3-4B_eagle3 is
        # autoregressive and must not get it, so it is opt-in per run rather than inferred.
        if os.environ.get("DS_EAGLE_PARALLEL") == "1":
            cfg["parallel_drafting"] = True
            print("  eagle: parallel_drafting=True (P-EAGLE emits all K drafts in one pass)",
                  file=sys.stderr)
        return cfg
    raise SystemExit(f"unknown arm {arm!r}")


def read_metrics(llm) -> dict:
    """vLLM's metrics come in several TYPES: Counter/Gauge carry .value, Vector .values."""
    out = {}
    for m in llm.get_metrics():
        if hasattr(m, "value"):
            out[m.name] = m.value
        elif hasattr(m, "values"):
            out[m.name] = list(m.values)
    return out


def _pos_delta(before: dict, after: dict) -> list[int] | None:
    """after - before, elementwise, for the per-position accepted-token vector."""
    key = "vllm:spec_decode_num_accepted_tokens_per_pos"
    a = after.get(key)
    if a is None:
        return None
    b = before.get(key) or [0] * len(a)
    return [int(x) - int(y) for x, y in zip(a, b)]


def main() -> int:
    arm = env("DS_ARM")
    target = env("DS_TARGET", "Qwen/Qwen3-4B")
    max_tokens = int(env("DS_MAX_TOKENS", "512"))
    n_prompts = int(env("DS_N_PROMPTS", "128"))
    dataset = env("DS_DATASET", "gsm8k")
    # THINKING MODE, off by default. A thinking-trained adapter (coding+thinking) learned to
    # draft <think> content, so rendering non-thinking removes the reasoning block it expects
    # and acceptance collapses -- the same prefix-mismatch failure as gpt-oss date-pinning.
    # It must match how the adapter was trained, which is why it is an explicit flag, not a
    # guess from the dataset.
    enable_thinking = env("DS_THINKING", "0") == "1"
    eager = env("DS_EAGER", "False") == "True"
    # CONCURRENCY, SEPARATE FROM TOTAL WORK. With n_prompts alone, measuring a low-batch
    # latency point would mean submitting few prompts and a timing window too short to
    # trust. max_num_seqs caps how many run at once, so a long queue can be measured at
    # batch 1 -- the latency regime is where speculative decoding pays off.
    max_num_seqs = int(env("DS_MAX_NUM_SEQS", "0")) or None
    repeats = max(1, int(env("DS_REPEATS", "2")))

    from vllm import LLM, SamplingParams

    t_load = time.perf_counter()
    # ESCAPE HATCH FOR AN INCOMPLETE ENVIRONMENT. kernel_warmup calls
    # kimi_k3_triton_warmup for EVERY model whenever kernel_config.enable_jit_warmup is
    # true (kernel_warmup.py:154), and that helper imports kimi_k3 -> deepseek_v4 ->
    # sparse_swa -> flashmla unconditionally. On a node missing the wheel-provided
    # vllm/third_party/flashmla/flash_mla_interface.py -- which is NOT in git, so a fresh
    # checkout does not have it -- the engine dies during warmup before the model loads:
    #     ModuleNotFoundError: No module named
    #     'vllm.third_party.flashmla.flash_mla_interface'
    # None of those kernels are on any path this benchmark exercises.
    #
    # OPT-IN, not the default, so the engine runs with vLLM's default kernel config.
    # Turning it off is safe for timing: the harness does its own warmup pass and reports
    # the LAST timed repeat, and JIT-during-inference already happens with the warmup
    # enabled (the _rejection_kernel / _resample_kernel notices in the log).
    kernel_kwargs = {}
    if os.environ.get("DS_DISABLE_JIT_WARMUP") == "1":
        print("  DS_DISABLE_JIT_WARMUP=1: kernel_config.enable_jit_warmup=False",
              file=sys.stderr)
        kernel_kwargs["kernel_config"] = {"enable_jit_warmup": False}
    # MoE BACKEND OVERRIDE, an escape hatch for a broken triton_kernels install.
    # gpt-oss-20b ships MXFP4, and vLLM's auto selection prefers the Triton MoE backend. On a
    # node where `triton_kernels` resolves as a PACKAGE but its `matmul_ogs` submodule is
    # missing -- which a partial or copied install can leave behind -- has_triton_kernels()
    # still returns true, so auto picks Triton and only then
    # fails. Every arm dies identically, including the baseline, which is the tell that it is
    # the TARGET's weight loading and not the drafter.
    #
    # The proper fix is to repair the install. This exists so a measurement is not blocked
    # on that, and because naming the backend explicitly is the
    # cheapest way to CONFIRM the diagnosis: if `marlin` loads where `auto` does not, the
    # Triton path is the problem.
    #
    # It is recorded in the result row: MXFP4 backends differ in arithmetic, so a run at
    # `marlin` is not numerically identical to one at `triton`, and the two must not be
    # silently pooled.
    moe_backend = os.environ.get("DS_MOE_BACKEND", "")
    if moe_backend:
        print(f"  DS_MOE_BACKEND={moe_backend}: overriding vLLM's auto MoE backend "
              f"selection. Numbers are NOT comparable across backends.", file=sys.stderr)
        kernel_kwargs.setdefault("kernel_config", {})["moe_backend"] = moe_backend

    # ENGINE SIZING IS OVERRIDABLE, because 2048 / 0.85 are sized for Qwen3-4B. They are
    # DEFAULTS rather than constants so a larger target can be sized without editing this
    # file. Both are echoed into the result row, so a run at different settings cannot be
    # mistaken for a comparable one.
    #   max_model_len       gpt-oss's analysis channel is real output even at
    #                       reasoning_effort=low, so 2048 can truncate, and truncation
    #                       shortens sequences unevenly PER ARM -- which corrupts the
    #                       comparison, not just the absolute number.
    #   gpu_memory_util     the fraction of the card for weights + KV pool. Raising it buys
    #                       context and risks an OOM at capture.
    max_model_len = int(env("DS_MAX_MODEL_LEN", "2048"))
    gpu_mem_util = float(env("DS_GPU_MEM_UTIL", "0.85"))
    if max_model_len < max_tokens:
        raise SystemExit(
            f"\nFATAL: DS_MAX_MODEL_LEN={max_model_len} is below max_tokens={max_tokens}, so "
            f"every sequence would be truncated by the engine rather than by the sampler.\n"
            f"  Set DS_MAX_MODEL_LEN to at least max_tokens plus the longest prompt."
        )
    print(f"  engine: max_model_len={max_model_len} gpu_memory_utilization={gpu_mem_util}",
          file=sys.stderr)

    llm = LLM(
        model=target,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        enforce_eager=eager,
        speculative_config=spec_config(arm),
        disable_log_stats=False,
        **kernel_kwargs,
        **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}),
    )
    load_s = time.perf_counter() - t_load

    tok = llm.get_tokenizer()
    prompts_file = env("DS_PROMPTS_FILE", "")
    if prompts_file:
        prompts = load_prompts_file(tok, prompts_file, n_prompts)
    else:
        prompts = build_prompts(tok, dataset, n_prompts, enable_thinking)
    sp = SamplingParams(temperature=0, max_tokens=max_tokens)
    # CONTEXT-SCALING PROBE. Real prompts stop at EOS after a few hundred tokens, so raising
    # max_tokens alone never reaches a long context. DS_IGNORE_EOS forces EVERY sequence to
    # generate exactly max_tokens, pinning the sequence length (= the context the adapter reads
    # each draft window) to max_tokens. It is a DRAFT-COST / throughput probe only: the model
    # runs past its natural stop, so acc% is meaningless under it, and the number to read is the
    # per-window draft ms (VLLM_DSTREAMER_PROFILE=1) as context grows.
    if env("DS_IGNORE_EOS", "0") == "1":
        sp = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
        print(f"  DS_IGNORE_EOS=1: forcing exactly {max_tokens} generated tokens/sequence "
              f"(context probe; acc% is NOT meaningful)")

    # WARMUP, EXCLUDED FROM TIMING -- AT THE SAME CONCURRENCY AS THE MEASURED RUN.
    # The first generate() compiles the draft model and captures cudagraphs, and it does so
    # PER SHAPE. Warming up at a smaller concurrency would leave the measured run's decode
    # shapes uncompiled and charge their compilation to the timed window.
    # max_tokens is cut short: the shapes depend on how many sequences run concurrently, not
    # on how long they run, so a few tokens at full width is enough and much cheaper.
    warm_n = min(len(prompts), max_num_seqs or len(prompts))
    llm.generate(
        prompts[:warm_n],
        SamplingParams(temperature=0, max_tokens=min(32, max_tokens)),
        use_tqdm=False,
    )

    # PREFILL, MEASURED. Two throughput numbers are wanted -- overall (every token the
    # system moved) and decode-only (the tokens speculation actually accelerates) -- and the
    # second needs prefill separated out.
    #
    # THERE IS NO CLEAN WALL-CLOCK PREFILL/DECODE BOUNDARY under continuous batching with
    # several waves: chunked prefill for a newly admitted request is interleaved with decode
    # for the ones already running, so the last request's first token arrives near the END of
    # the run. Per-request TTFT cannot be turned into a wall-clock split, which is why this
    # measures the cost directly instead: one timed pass over ALL prompts at max_tokens=1.
    #
    # It also makes what follows well defined. Prefix caching is ON, and warmup only covered
    # the first max_num_seqs prompts, so without this the timed passes would pay a partial,
    # uncontrolled prefill -- the first pays most of it and later ones hit whatever survived
    # eviction. Priming every prompt here makes every timed pass
    # consistently cache-warm, so decode_tokens / wall_s is decode throughput rather than
    # something between the two.
    t0 = time.perf_counter()
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
    prefill_s = time.perf_counter() - t0

    # TIMED REPEATEDLY (DS_REPEATS). Warmup cannot be proven complete, only made likely, so the run is
    # repeated and every time is reported: a large gap between them means something was
    # still compiling or capturing in the first, and the number should not be trusted.
    timings, outs = [], None
    for _ in range(repeats):
        before = read_metrics(llm)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        timings.append(time.perf_counter() - t0)
        after_i = read_metrics(llm)
    wall_s = timings[-1]
    after = after_i

    # DRAFT COST is NOT collected here. EngineCore runs in a separate process, so the
    # drafter object is not addressable from this one. The proposer logs a DS_DRAFT_COST
    # line from inside the engine instead, and the orchestrator greps the arm's log for it,
    # exactly as it already does for "GPU KV cache size".

    decode_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    prompt_toks = sum(len(o.prompt_token_ids) for o in outs)

    def delta(name: str) -> float:
        return float(after.get(name, 0) or 0) - float(before.get(name, 0) or 0)

    drafts = delta("vllm:spec_decode_num_drafts")
    draft_toks = delta("vllm:spec_decode_num_draft_tokens")
    accepted = delta("vllm:spec_decode_num_accepted_tokens")

    # TASK ACCURACY over every output of the reported pass. For math this is a cheap
    # string/latex compare; for coding it EXECUTES the model's code against unit tests, which
    # is why scoring goes through score_batch -- hundreds of python3 subprocesses per arm are
    # slow sequentially, and threaded (subprocess-bound, no GIL) they run concurrently.
    # It subsumes the first-64-token divergence check: speculative decoding is supposed to be
    # output-identical, so a drop here is a real regression rather than a near-tied argmax
    # flipping.
    accuracy = n_scored = None
    if outs is not None and _REFS:
        try:
            from common import datasets_bench
            todo, ds_of = [], []
            for o, (ref, ds) in zip(outs, _REFS):
                if not ref:
                    continue
                todo.append((o.outputs[0].text if o.outputs else "", ref))
                ds_of.append(ds)
            # One dataset per run (pooled sets share a scorer family), so batch by the first.
            correct = n_scored = 0
            if todo:
                name = ds_of[0]
                if hasattr(datasets_bench, "score_batch"):
                    scores = datasets_bench.score_batch(name, todo)
                else:
                    scores = [datasets_bench.score(d, g, r)
                              for (g, r), d in zip(todo, ds_of)]
                correct = sum(int(x) for x in scores)
                n_scored = len(scores)
            accuracy = (correct / n_scored) if n_scored else None
            print(f"  accuracy: {correct}/{n_scored}"
                  f"{'' if accuracy is None else f' = {accuracy:.4f}'}"
                  f"{'' if _ACC_MEANINGFUL is not False else '   <- NOT MEANINGFUL for this prompt set'}",
                  file=sys.stderr)
            if not n_scored:
                # NOTHING WAS SCOREABLE, which is a legitimate state and must not read as
                # "0% correct". An acceptance eval set carries the prompts and the target's
                # own completion but no GROUND TRUTH -- a self-generated acceptance set is exactly that --
                # so there is nothing to score against. Saying so beats printing "0/0" and
                # letting a reader supply their own interpretation.
                print("    no row carried a ref/answer/solution field, so acc% is "
                      "UNAVAILABLE (not zero). This is normal for an acceptance eval set: "
                      "judge the run on tok/iter and tok/s, and on agreement with the "
                      "baseline arm measured in this same run.", file=sys.stderr)
            if _ACC_MEANINGFUL is False:
                print("    the prompt file declares accuracy_meaningful=false, so this figure "
                      "measures the SCORER's ability to parse an un-prompted answer format, "
                      "not the model. Compare acceptance and tok/s; ignore acc%.",
                      file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"  accuracy unavailable ({exc})", file=sys.stderr)

    # THREE THROUGHPUTS, each named for exactly what it counts.
    #   total    every token the system moved, prompt + generated, over the wall clock. The
    #            system-level number a deployment cares about.
    #   output   generated tokens over the wall clock (decode_tok_per_s in the result row).
    #   decode   generated tokens over the wall clock MINUS the measured prefill. The one
    #            speculative decoding actually acts on, and the only one of the three whose
    #            denominator is estimated rather than observed.
    total_tps = (prompt_toks + decode_toks) / wall_s if wall_s else None
    decode_only_s = wall_s - prefill_s
    decode_tps = (decode_toks / decode_only_s) if decode_only_s > 0 else None

    # WHERE THE RESULT CAME FROM, so a row can be traced back to the machine / job that
    # produced it. DS_JOB_ID is optional (set it to a scheduler's job id); the field is then
    # None when unset.
    import socket
    job_id = os.environ.get("DS_JOB_ID")

    result = {
        "arm": os.environ.get("DS_ARM_LABEL") or arm,   # e.g. dflash:3 when one job runs two windows
        "host": socket.gethostname(),
        "job_id": job_id,
        "accuracy": accuracy,
        "n_scored": n_scored,
        "accuracy_meaningful": _ACC_MEANINGFUL,
        "prefill_s": round(prefill_s, 3),
        "total_tok_per_s": round(total_tps, 1) if total_tps else None,
        "decode_only_tok_per_s": round(decode_tps, 1) if decode_tps else None,
        "enforce_eager": eager,
        "max_num_seqs": max_num_seqs,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_mem_util,
        "moe_backend": moe_backend or None,
        "eagle_parallel_drafting": os.environ.get("DS_EAGLE_PARALLEL") == "1",
        "dataset": dataset,
        "prompts_file": prompts_file or None,
        "prompts_file_md5": (
            __import__("hashlib").md5(open(prompts_file, "rb").read()).hexdigest()
            if prompts_file else None),
        # PROVENANCE, so the report can refuse to compare arms whose workloads differ.
        "toy_prompts": os.environ.get("DS_ALLOW_TOY_PROMPTS") == "1",
        "n_prompts": len(prompts),
        # Distinct rows behind n_prompts. Below 1.0x nothing repeated; above it, the split
        # was cycled and both throughput and acceptance are weaker evidence than n suggests.
        "dataset_rows": _DATASET_ROWS,
        "prompt_repeat_factor": round(_REPEAT_FACTOR, 2),
        "max_tokens": max_tokens,
        "load_s": round(load_s, 1),
        "wall_s": round(wall_s, 3),
        "wall_s_all": [round(t, 3) for t in timings],
        # JUDGE THE PASSES THE REPORTED FIGURE ACTUALLY RESTS ON.
        #
        # With two repeats, first pass against second is the only check available. With >=3
        # the first pass is EXPECTED to absorb compilation and capture; what matters is
        # whether the ones after it agree with each other. Raising repeats is the remedy for
        # this warning, so a slow first pass alone must not trip it.
        "warmup_incomplete": (
            (max(timings[1:]) > 1.15 * min(timings[1:])) if len(timings) >= 3
            else (timings[0] > 1.15 * timings[1]) if len(timings) == 2
            else False
        ),
        "prompt_tokens": prompt_toks,
        "decode_tokens": decode_toks,
        "decode_tok_per_s": round(decode_toks / wall_s, 1) if wall_s else 0.0,
        "drafts": int(drafts),
        "draft_tokens": int(draft_toks),
        "accepted_tokens": int(accepted),
        "acceptance_rate": round(accepted / draft_toks, 4) if draft_toks else None,
        "tok_per_iter": round(1 + accepted / drafts, 3) if drafts else 1.0,
        # A DELTA, like every other spec figure here. Reading it off `after` alone would fold
        # the warmup pass into it, so the per-position counts would describe a different
        # workload than the acceptance rate printed beside them.
        "accepted_per_pos": _pos_delta(before, after),
        # The first 64 decoded ids of prompt 0, so the orchestrator can prove the
        # speculative arms produced the SAME text as the baseline. Greedy dStreamer is
        # lossless by construction, so any divergence is a bug, not a tradeoff.
        "first_output_ids": list(outs[0].outputs[0].token_ids[:64]),
        "first_output_text": outs[0].outputs[0].text,
    }
    # A MEASUREMENT WINDOW TOO SHORT TO TRUST IS WORSE THAN NO NUMBER. In a sub-second
    # window, scheduler ramp-up, the tail of the warmup batch and ordinary noise are a
    # large fraction of the total, so flag it.
    if wall_s < 3.0:
        result["warning"] = (
            f"measured window is only {wall_s:.2f}s -- too short to be reliable. "
            f"Raise --n-prompts / --max-tokens until it exceeds ~5s."
        )
        print(f"  WARNING: {result['warning']}", file=sys.stderr)
    print("DS_RESULT " + json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
