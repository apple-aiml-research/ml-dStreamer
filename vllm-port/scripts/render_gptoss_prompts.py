#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

r"""Render benchmark prompts for gpt-oss EXACTLY as the adapter's training data was rendered.

    # the normal invocation: render GSM8K, proving the renderer first
    python scripts/render_gptoss_prompts.py --dataset gsm8k --n 1319 \
        --reference <path/to/training_completions.jsonl> \
        --out prompts_gsm8k_gptoss.jsonl

    # what the renderer does, on one row, without touching a dataset
    python scripts/render_gptoss_prompts.py --self-test \
        --reference <path/to/training_completions.jsonl>

--reference is the gpt-oss training jsonl (rows carrying both `prompt` and the
`rendered_prompt` the target saw), e.g. the self-generated completions the adapter trained on.

Feed the result to an arm with DS_PROMPTS_FILE, or to the harness with --prompts-file.

WHY A SEPARATE RENDERER INSTEAD OF LETTING vLLM APPLY THE CHAT TEMPLATE
The draft adapter conditions on the whole prompt prefix through the target's KV, so the prefix
is part of its input distribution, not decoration. gpt-oss's harmony template makes two
independent ways to get it wrong, and neither raises:

  1. "Current date: YYYY-MM-DD" is written into the SYSTEM block by the template calling
     strftime_now() at render time. There is no kwarg for it. Render on any day other than the
     training day and the prefix differs -- silently, and differently every day.
  2. "Reasoning: <effort>" is also in the system block. The template's own default is `medium`;
     this adapter was trained at `low`.

Both sit at the very front of the prefix, which is the worst place for a mismatch. The same
class of bug arises on Qwen3 from an unexpected <think> block: the loss converges, the verify
loop stays lossless, acceptance drops, and nothing but a prompt diff detects it.

BARE QUESTION IS THE DEFAULT, AND IT IS A REAL CHOICE
dStreamer's benchmark loader (common/datasets_bench.py) appends

    "\nPlease reason step by step, and put your final answer within \boxed{}."

to every question. The gpt-oss training rows carry the BARE question -- row 0's `prompt` field
is "Emily needs to get her car serviced...", with no suffix. So "same format as training" and
"what the Qwen3 benchmarks use" are different prompts, and the difference lands in the last
~15 tokens before <|start|>assistant -- the position the drafter is most sensitive to.

  --style bare   (default) matches TRAINING. Comparable to the eager tau. ACCURACY SUFFERS:
                 nothing asks for \boxed{}, so math500's scorer (extract_boxed) mostly returns
                 None and scores 0, and gsm8k's falls back to a loose numeric parse. The
                 written rows carry accuracy_meaningful=false so the report can say so instead
                 of printing a misleading number.
  --style boxed  matches the QWEN3 BENCHMARKS. acc% is scoreable; the prefix is ~15 tokens
                 longer than anything the adapter trained on.

Run both if the acceptance gap matters; the difference quantifies the cost of the prompt
format.

WHY --reference IS A GATE AND NOT A DEBUG FLAG
The claim this file makes is "our render equals training's render". That is checkable, not
arguable: the training jsonl stores both the raw `prompt` and the `rendered_prompt` the target
actually saw. So we re-render that row's raw prompt here and require byte equality AND token-id
equality. If it holds, this renderer IS the training renderer and the assumption is discharged.
If it does not, refuse to write -- a prompt file that is wrong is worse than no prompt file,
because everything downstream still runs and only acceptance suffers.

The date regex below is deliberately a small local copy of the data-generation side's
date-pinning helper rather than an import, so the renderer runs with nothing but this
directory and a tokenizer. Sharing code would guard against drift in the helper; the
reference check guards against drift in the RESULT, which is the thing that actually matters
and strictly stronger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

# THE PROJECT VENV, BECAUSE THE PROOF IS ABOUT A SPECIFIC TOKENIZER.
# --self-test only needs a tokenizer, so it RUNS under the system interpreter and reports
# "this renderer reproduces training's prefix exactly" -- a claim about a tokenizer the
# serving engine will never load. A prefix proof against the wrong tokenizer is not a proof,
# and a silent pass is worse than a failure. Requiring transformers.models.gpt_oss forces
# the interpreter that vLLM itself uses; plain "transformers" would not, since the system
# venv has one, just too old to know gpt_oss.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from vllm_port.venv import reexec_in_venv  # noqa: E402

reexec_in_venv(require="transformers.models.gpt_oss")

# "Current date: 2026-09-06" -- the exact shape the harmony template emits via strftime_now().
_DATE_RE = re.compile(r"(Current date:\s*)(\d{4}-\d{2}-\d{2})")

# datasets_bench's suffix, copied verbatim so --style boxed reproduces the Qwen3 benchmarks
# byte-for-byte. Asserted against the real module when it is importable (see check_suffix).
PROMPT_SUFFIX = ("\nPlease reason step by step, and put your final answer within "
                 "\\boxed{}.")

def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Ordinary use always passes --reference; without it the renderer is unproven.")
    p.add_argument("--model", default="openai/gpt-oss-20b",
                   help="tokenizer whose chat template renders the prompt")
    p.add_argument("--dataset", default=None,
                   help="gsm8k | math500 | aime25 | aime26, or 'a+b' to pool")
    p.add_argument("--n", type=int, default=None,
                   help="prompts to write; cycles the split if larger (default: whole split)")
    p.add_argument("--style", choices=("bare", "boxed"), default="bare",
                   help="bare (matches TRAINING, default) or boxed (matches the Qwen3 benchmarks)")
    p.add_argument("--reasoning-effort", default="low",
                   help="goes in the system block; the adapter was trained at low")
    p.add_argument("--pin-date", default="2026-09-06", metavar="YYYY-MM-DD",
                   help="overrides the template's render-time date; must match training")
    p.add_argument("--reference", default=None,
                   help="training jsonl to prove the renderer against (required unless "
                        "--allow-unproven)")
    p.add_argument("--reference-row", type=int, default=0)
    p.add_argument("--self-test", action="store_true",
                   help="prove the renderer against --reference and stop; writes nothing")
    p.add_argument("--allow-unproven", action="store_true",
                   help="write even with no --reference. Only for a machine that has no copy "
                        "of the training data; the prefix is then UNVERIFIED.")
    p.add_argument("--out", default=None)
    return p.parse_args()


def pin_date(rendered: str, date: str) -> str:
    """Replace the template's render-time date with a fixed one. Raises if it cannot.

    The raise is the point: a str.replace() that matches nothing is how a flag gets accepted
    and then silently ignored. If the template stops emitting "Current date:", pinning has
    become a no-op and the caller must find out here rather than from a bad tau.
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise SystemExit(f"FATAL: --pin-date must be YYYY-MM-DD, got {date!r}")
    out, n = _DATE_RE.subn(lambda m: m.group(1) + date, rendered)
    if n != 1:
        raise SystemExit(
            f"FATAL: expected exactly ONE 'Current date: YYYY-MM-DD' in the rendered prompt, "
            f"found {n}. The chat template changed shape, so pinning would silently do "
            f"nothing.\n  Rendered prefix was:\n{rendered[:400]}")
    return out


def rendered_date(rendered: str) -> str | None:
    m = _DATE_RE.search(rendered)
    return m.group(2) if m else None


def render(tok, question: str, effort: str, date: str) -> str:
    """One user turn through the harmony template, with effort and date pinned."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
    return pin_date(text, date)


def encode(tok, text: str) -> list[int]:
    """add_special_tokens=False: the rendered string already carries every control token the
    template emits, and a tokenizer-added BOS would be one the adapter never saw at position 0.
    """
    return tok.encode(text, add_special_tokens=False)


def check_suffix() -> None:
    """PROMPT_SUFFIX above must equal datasets_bench's, or --style boxed is not 'the Qwen3
    benchmarks' at all -- it is a third prompt shape matching neither. Checked when the
    repo root's common/ package is importable, skipped with a note when it is not.
    """
    try:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
        from vllm_port import dstreamer_root
        dstreamer_root()
        from common import datasets_bench
    except Exception as e:                                     # noqa: BLE001
        print(f"  note: could not import datasets_bench to verify the boxed suffix ({e}); "
              f"using the copy in this file", file=sys.stderr)
        return
    real = getattr(datasets_bench, "_PROMPT_SUFFIX", None)
    if real != PROMPT_SUFFIX:
        raise SystemExit(
            f"FATAL: this file's PROMPT_SUFFIX no longer matches datasets_bench's, so "
            f"--style boxed would NOT reproduce the Qwen3 benchmark prompts.\n"
            f"  here: {PROMPT_SUFFIX!r}\n  there: {real!r}")
    print("  boxed suffix matches datasets_bench._PROMPT_SUFFIX", file=sys.stderr)


def prove(tok, path: str, row_i: int, effort: str, date: str) -> dict:
    """Re-render a real training row and require byte AND token-id equality. Exits on failure.

    Returns the reference record so the caller can stamp its provenance into the output.
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) > row_i:
                break
    if len(rows) <= row_i:
        raise SystemExit(f"FATAL: {path} has fewer than {row_i + 1} rows")
    rec = rows[row_i]
    ref, raw = rec.get("rendered_prompt"), rec.get("prompt")
    if ref is None or raw is None:
        raise SystemExit(
            f"FATAL: {path} row {row_i} lacks 'rendered_prompt' and/or 'prompt'. The renderer "
            f"can only be proven against a file that stores BOTH the raw question and the "
            f"exact string the target saw. Wrong file?")

    print(f"\n=== proving the renderer against {path} row {row_i} ===", file=sys.stderr)
    for k in ("source", "reasoning_effort", "template_date", "thinking", "prompt_tokens"):
        print(f"  {k:<18}{rec.get(k)!r}", file=sys.stderr)
    print(f"  {'date in the string':<18}{rendered_date(ref)!r}", file=sys.stderr)

    # A mismatch in these is the likely cause of any byte diff below, so say it before diffing.
    if rec.get("reasoning_effort") not in (None, effort):
        print(f"  WARNING: row was generated at reasoning_effort="
              f"{rec.get('reasoning_effort')!r} but --reasoning-effort={effort!r}",
              file=sys.stderr)
    if rec.get("template_date") not in (None, date):
        print(f"  WARNING: row was generated at template_date="
              f"{rec.get('template_date')!r} but --pin-date={date!r}", file=sys.stderr)

    got = render(tok, raw, effort, date)
    ref_ids, got_ids = encode(tok, ref), encode(tok, got)

    if got != ref:
        i = next((k for k in range(min(len(got), len(ref))) if got[k] != ref[k]),
                 min(len(got), len(ref)))
        raise SystemExit(
            f"\nFATAL: our render does NOT reproduce the training prefix.\n"
            f"  first difference at char {i} (lengths {len(got)} ours vs {len(ref)} theirs)\n"
            f"  ours   ...{got[max(0, i - 60):i + 60]!r}\n"
            f"  theirs ...{ref[max(0, i - 60):i + 60]!r}\n\n"
            f"  Do NOT write a prompt file from this renderer. Serving a prefix the adapter "
            f"never saw degrades acceptance and NOTHING downstream will report it: the verify "
            f"loop stays lossless and the outputs stay correct.")
    if got_ids != ref_ids:
        j = next((k for k in range(min(len(got_ids), len(ref_ids)))
                  if got_ids[k] != ref_ids[k]), min(len(got_ids), len(ref_ids)))
        raise SystemExit(
            f"\nFATAL: byte-identical but the TOKEN IDS differ at index {j} "
            f"(lengths {len(got_ids)} vs {len(ref_ids)}).\n"
            f"  ours   {got_ids[max(0, j - 6):j + 6]}\n"
            f"  theirs {ref_ids[max(0, j - 6):j + 6]}\n"
            f"  Same string, different tokenization -- almost always add_special_tokens or a "
            f"tokenizer version change. This is exactly what byte comparison alone misses.")
    stored = rec.get("prompt_tokens")
    if stored is not None and stored != len(ref_ids):
        print(f"  note: row records prompt_tokens={stored} but the stored string re-tokenizes "
              f"to {len(ref_ids)}. Ours matches the STRING, which is what the target sees.",
              file=sys.stderr)

    print(f"  BYTES IDENTICAL ({len(ref)} chars)", file=sys.stderr)
    print(f"  TOKEN IDS IDENTICAL ({len(ref_ids)} tokens)", file=sys.stderr)
    print("  => this renderer reproduces training's prefix exactly. Assumption discharged.",
          file=sys.stderr)
    return rec


def load_rows(names: str, n: int | None):
    """[(question, ref, dataset)] from datasets_bench's SPECS, questions BARE.

    datasets_bench.load() is not used because it returns prompt_text with the boxed suffix
    already glued on and no way to ask for the bare question. The SPECS table it owns -- which
    dataset, which split, which field is the question -- is reused so the two cannot point at
    different data. That table is the part that has been wrong before (aime25 once pointed at a
    different dataset entirely).
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from vllm_port import dstreamer_root
    dstreamer_root()
    from datasets import load_dataset
    from common import datasets_bench

    pool = [x for x in names.split("+") if x]
    unknown = [x for x in pool if x not in datasets_bench.SPECS]
    if unknown:
        raise SystemExit(f"FATAL: unknown dataset(s) {unknown}; "
                         f"have {sorted(datasets_bench.SPECS)}")

    rows, meaningful = [], True
    for name in pool:
        sp = datasets_bench.SPECS[name]
        ds = load_dataset(*sp["load_args"], **sp["load_kwargs"])
        meaningful = meaningful and bool(sp.get("accuracy_meaningful"))
        for r in ds:
            rows.append((sp["question"](r), sp["answer"](r), name, sp["scorer"]))
        print(f"  {name}: {len(ds)} rows (scorer {sp['scorer']}, "
              f"accuracy_meaningful={sp.get('accuracy_meaningful')})", file=sys.stderr)

    total = len(rows)
    if n is None:
        n = total
    if n > total:
        print(f"  note: asked for {n} from {total} rows, so the split cycles "
              f"({n / total:.2f}x). Prefix caching makes the repeats cheap for every arm "
              f"equally, so arm-to-arm comparison holds.", file=sys.stderr)
    return [rows[i % total] for i in range(n)], total, meaningful


def main() -> int:
    a = parse_args()
    if not a.self_test and not a.dataset:
        raise SystemExit("FATAL: pass --dataset (or --self-test)")

    ref_path = a.reference

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)

    ref_rec = None
    if ref_path:
        ref_rec = prove(tok, ref_path, a.reference_row, a.reasoning_effort, a.pin_date)
    elif a.self_test:
        raise SystemExit("FATAL: --self-test needs --reference (there is nothing to prove "
                         "against otherwise)")
    elif not a.allow_unproven:
        raise SystemExit(
            f"FATAL: no reference to prove the renderer against.\n"
            f"  Pass --reference <path/to/training_completions.jsonl>.\n"
            f"  The whole point of this script is that the prefix is VERIFIED rather than\n"
            f"  assumed; an unverified prompt file fails silently as low acceptance.\n"
            f"  Pass --allow-unproven only if this machine has no copy of the training data.")
    else:
        print("  WARNING: --allow-unproven, so the prefix is NOT verified against training. "
              "If acceptance comes back low, prove the renderer before debugging the adapter.",
              file=sys.stderr)

    if a.self_test:
        return 0
    if a.style == "boxed":
        check_suffix()

    rows, split_size, meaningful = load_rows(a.dataset, a.n)
    if a.style == "bare" and meaningful:
        print(f"\n  NOTE: --style bare asks nothing about \\boxed{{}}, so the acc% column will "
              f"be UNRELIABLE for {a.dataset} (math500's scorer needs a \\boxed{{}}; gsm8k's "
              f"falls back to a loose numeric parse). Rows are written with "
              f"accuracy_meaningful=false. Acceptance and throughput are unaffected -- they "
              f"are what bare mode is for.", file=sys.stderr)
        meaningful = False

    out_path = pathlib.Path(
        a.out or f"prompts_{a.dataset.replace('+', '_')}_{a.style}.jsonl")
    n_tok = []
    with out_path.open("w") as fh:
        for q, ref, name, scorer in rows:
            question = q if a.style == "bare" else q + PROMPT_SUFFIX
            text = render(tok, question, a.reasoning_effort, a.pin_date)
            ids = encode(tok, text)
            n_tok.append(len(ids))
            fh.write(json.dumps({
                "source": name,
                "question": q,
                "ref": ref,
                "scorer": scorer,
                "prompt": question,             # what went INTO the template
                "rendered_prompt": text,        # what the target sees
                "prompt_token_ids": ids,        # what the engine is actually fed
                "prompt_tokens": len(ids),
                "prompt_style": a.style,
                "reasoning_effort": a.reasoning_effort,
                "template_date": a.pin_date,
                "thinking": None,               # enable_thinking is a NO-OP on gpt-oss's template
                "accuracy_meaningful": meaningful,
                "renderer": "scripts/render_gptoss_prompts.py",
                "renderer_proved_against": (
                    f"{ref_path}#{a.reference_row}" if ref_path else None),
            }) + "\n")

    md5 = hashlib.md5(out_path.read_bytes()).hexdigest()
    n_tok.sort()
    print(f"\n  wrote {out_path}  ({len(n_tok)} rows, md5 {md5})", file=sys.stderr)
    print(f"    dataset          {a.dataset} (split {split_size} rows)", file=sys.stderr)
    print(f"    style            {a.style}"
          f"{'  <- matches TRAINING' if a.style == 'bare' else '  <- matches the Qwen3 runs'}",
          file=sys.stderr)
    print(f"    effort / date    {a.reasoning_effort} / {a.pin_date}", file=sys.stderr)
    print(f"    prompt tokens    min {n_tok[0]}  median {n_tok[len(n_tok) // 2]}  "
          f"max {n_tok[-1]}", file=sys.stderr)
    if ref_rec is not None:
        print(f"    proved against   {ref_path} row {a.reference_row} "
              f"(source {ref_rec.get('source')!r}) -- bytes and token ids", file=sys.stderr)
    print(f"    acc% meaningful  {meaningful}", file=sys.stderr)
    print(f"\n  use it:  DS_PROMPTS_FILE={out_path} DS_ARM=dstreamer "
          f"python vllm_port/bench_arm.py", file=sys.stderr)
    print(f"  or:      bash scripts/benchmark_vllm_vs_dflash.sh --prompts-file {out_path} ...",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
