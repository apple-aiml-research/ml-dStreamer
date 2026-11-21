#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""End-to-end eval of the GRU draft head on Apple silicon: acceptance, losslessness vs AR, speedup.

It reads the same checkpoint directory (config.json + adapter.pt + head.pt); the first run converts it
once into <ckpt-dir>/mlx/ (needs torch), after which torch is not used.

    PYTHONPATH=. python mlx_port/inference/benchmark_rnn_head.py \
        --model ~/models/Qwen3-4B --ckpt-dir <step_dir> --prompts prompts.jsonl \
        --mode nonthinking --limit 1 --max-new-tokens 256 --small-m-gemv --draft-head-bits 4 --show-text

Per prompt (B=1): greedy AR, then speculative decode with the GRU head.
  acc_len   mean accepted drafts per window (max n_mask - 1)
  kind      dStreamer stream vs AR stream: exact / prefix / diverge. In bf16 a divergence is normally a rounding
            tie; each one is reported with AR's top-2 logit gap in bf16 ulps (<= 2 ulp is a tie).
  speedup   AR time / dStreamer time. With --small-m-gemv the AR baseline is the faster of MLX's own matmul
            and the custom kernels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx

from mlx_port.inference import arhead as A
from mlx_port.inference import decode as D
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.adapter import AdapterConfig, load_adapter
from mlx_port.inference.benchmark import top2_gap_ulps


def load_records(path: str, mode: str = "all", limit: int = 0) -> list[dict]:
    with open(path) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    if mode != "all":
        want = mode == "thinking"
        recs = [r for r in recs if bool(r.get("thinking")) == want]
    return recs[:limit] if limit else recs


def render_record(tokenizer, rec: dict, style: str = "chat") -> list[int]:
    """Tokenize one record in its own thinking mode."""
    q = rec.get("prompt") or rec.get("question") or rec.get("text")
    assert q is not None, f"record needs prompt/question/text: {list(rec)}"
    if style == "plain":
        return tokenizer.encode(q, add_special_tokens=False)
    text = tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=bool(rec.get("thinking")))
    return tokenizer.encode(text, add_special_tokens=False)


def resolve_mlx_dir(ckpt_dir: str) -> Path:
    """A converted dir (has mlx_config.json) is used as is; a raw train_arhead dir is converted once
    into <dir>/mlx/."""
    d = Path(ckpt_dir)
    if (d / "mlx_config.json").exists():
        return d
    out = d / "mlx"
    if not (out / "mlx_config.json").exists():
        from mlx_port.inference.convert_arhead import convert
        print(f"[bench] converting {d} -> {out} (one-time, needs torch)", flush=True)
        convert(str(d), str(out))
    return out


def run_samples(model, draft_fn, prompts: list[list[int]], recs: list[dict], mask_id: int, K: int,
                n_mask: int, max_new: int, eos, ds_backend: str = "auto", stock_ar_baseline: bool = False,
                breakdown: bool = False, keep_tokens: bool = False):
    """Per-sample AR and speculative decode at B=1. Returns (rows, overhead breakdown)."""
    prev_backend = G._STATE["backend"]
    G.set_backend(ds_backend)
    rows, bd = [], {"verify_s": 0.0, "adapter_s": 0.0, "windows": 0}
    for i, p in enumerate(prompts):
        ar, ar_st = D.decode_ar(model, p, max_new, eos, collect=True)       # same backend as dStreamer
        ar_ms = ar_st["decode_s"] * 1e3
        if stock_ar_baseline:
            G.set_enabled(False)
            _, st0 = D.decode_ar(model, p, max_new, eos, collect=True)
            G.set_enabled(True)
            ar_ms = min(ar_ms, st0["decode_s"] * 1e3)
        ds, ds_st = D.decode_spec(model, draft_fn, p, mask_id, K, n_mask, max_new, eos, collect=True)
        kind, at = D.compare_streams(ds, ar)
        gap = top2_gap_ulps(model, p, ar, at)[0] if kind == "diverge" else None
        if breakdown:
            _, pst = D.decode_spec(model, draft_fn, p, mask_id, K, n_mask, max_new, eos, collect=True,
                                 profile=True)
            bd["verify_s"] += pst["verify_s"]
            bd["adapter_s"] += pst["adapter_s"]
            bd["windows"] += pst["n_windows"]
        rows.append({"i": i, "src": recs[i].get("source", "?"), "think": bool(recs[i].get("thinking")),
                     "acc_len": ds_st["mean_accept_len"], "kind": kind, "first_diff": at,
                     "tie_gap_ulps": gap, "gen": len(ds), "wins": ds_st["n_windows"],
                     "ar_ms": ar_ms, "ds_ms": ds_st["decode_s"] * 1e3,
                     "speedup": ar_ms / max(ds_st["decode_s"] * 1e3, 1e-9),
                     **({"ds_ids": ds, "ar_ids": ar} if keep_tokens else {})})
    G.set_backend(prev_backend)
    return rows, bd


def report(rows, bd, n_mask, dtype_name):
    print("\n==== PER-SAMPLE ====")
    print(f"{'#':>2} {'source':22s} {'think':5s} {'acc_len':>7s} {'kind':7s} {'gen':>5s} {'wins':>5s} "
          f"{'AR_ms':>7s} {'DS_ms':>7s} {'speedup':>7s}  tie")
    for r in rows:
        tie = f"{r['tie_gap_ulps']:.2f}ulp@{r['first_diff']}" if r["tie_gap_ulps"] is not None else ""
        print(f"{r['i']:>2} {r['src'][:22]:22s} {str(r['think']):5s} {r['acc_len']:>7.2f} {r['kind']:7s} "
              f"{r['gen']:>5d} {r['wins']:>5d} {r['ar_ms']:>7.0f} {r['ds_ms']:>7.0f} "
              f"{r['speedup']:>6.2f}x  {tie}")
    ok = [r for r in rows if r["kind"] in ("exact", "prefix")]
    div = [r for r in rows if r["kind"] == "diverge"]
    n = len(rows)
    print("\n==== AGGREGATE ====")
    print(f"losslessness : {len(ok)}/{n} lossless  ({sum(r['kind'] == 'exact' for r in rows)} exact, "
          f"{sum(r['kind'] == 'prefix' for r in rows)} prefix)  |  {len(div)} diverge")
    if rows:
        print(f"acc_len  (all samples)      : {sum(r['acc_len'] for r in rows) / n:.3f}   (max {n_mask - 1})")
        print(f"speedup  (all samples)      : {sum(r['speedup'] for r in rows) / n:.2f}x")
        gen, ar_ms, ds_ms = (sum(r[k] for r in rows) for k in ("gen", "ar_ms", "ds_ms"))
        print(f"throughput                  : AR {gen / ar_ms * 1e3:.1f} tok/s | dStreamer {gen / ds_ms * 1e3:.1f} tok/s")
    if ok:
        print(f"acc_len  (lossless samples) : {sum(r['acc_len'] for r in ok) / len(ok):.3f}")
        print(f"speedup  (lossless samples) : {sum(r['speedup'] for r in ok) / len(ok):.2f}x")
    if div:
        worst = max(r["tie_gap_ulps"] for r in div)
        verdict = "all are genuine ties (<= 2 ulp)" if worst <= 2.0 else "NOT ties -- investigate"
        print(f"diverged samples            : max top-2 gap at the divergence = {worst:.2f} bf16 ulp ({verdict})")
        if dtype_name == "bf16":
            print("NOTE: bf16 near-ties are expected; --dtype fp32 should clear them entirely.")
    if bd["windows"]:
        w = bd["windows"]
        print("\n==== SPECULATION OVERHEAD (per window, profiled pass) ====")
        print(f"verify  (target fwd over K)   : {bd['verify_s'] / w * 1e3:6.2f} ms/win")
        print(f"spec    (adapter + GRU draft) : {bd['adapter_s'] / w * 1e3:6.2f} ms/win")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", required=True, help="a step_N dir (config.json + adapter.pt + head.pt)")
    p.add_argument("--model", default=None, help="local Qwen3 directory for mlx_lm.load (default: the config's id)")
    p.add_argument("--prompts", required=True, help="jsonl with prompt/question/text and optional thinking")
    p.add_argument("--prompt-style", default="chat", choices=["chat", "plain"])
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--mode", default="all", choices=["all", "thinking", "nonthinking"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--attn-window", type=int, default=None,
                   help="adapter reads only the last N context tokens (default: the checkpoint's value)")
    p.add_argument("--draft-head-bits", type=int, default=0, choices=[0, 4, 8],
                   help="quantize the LM-head copy used to pick draft tokens; lossless, only acceptance "
                        "can change (0 = full precision)")
    p.add_argument("--small-m-gemv", action="store_true",
                   help="bf16 only: route few-row matmuls through the custom Metal kernels")
    p.add_argument("--breakdown", action="store_true", help="extra profiled pass for verify/draft ms")
    p.add_argument("--show-text", action="store_true", help="print each prompt and completion in full")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    from mlx_lm import load
    mdir = resolve_mlx_dir(args.ckpt_dir)
    cfg = json.loads((mdir / "mlx_config.json").read_text())
    model_path = args.model or cfg["model"]
    model, tok = load(model_path)
    dtype = mx.bfloat16 if args.dtype == "bf16" else mx.float32
    model.set_dtype(dtype)
    K, n_mask = cfg["window_size"], cfg["n_mask"]
    print(f"[bench] ckpt {args.ckpt_dir}  model={model_path}  n_adapter_layers={cfg['n_layers']} "
          f"rank={cfg['mlp_rank']} q_heads={cfg['q_heads']} K={K} n_mask={n_mask} "
          f"gru_hidden={cfg['gru_hidden']} feedback={cfg['feedback']} step={cfg.get('step')}", flush=True)

    adapter = load_adapter(str(mdir / "adapter.safetensors"),
                           AdapterConfig.from_target(model.args, cfg["n_layers"], cfg["q_heads"],
                                                     cfg["mlp_rank"], cfg.get("depth_map")), dtype=dtype)
    head = A.load_head(str(mdir / "head.safetensors"), model.args.hidden_size,
                       A.HeadConfig(cfg["gru_hidden"], cfg["feedback"]), dtype=dtype)
    if args.small_m_gemv:
        n = sum(G.patch_small_m(m) for m in (model, adapter, head))
        print(f"[bench] small_m_gemv: patched {n} modules (bf16 only)", flush=True)
    if args.draft_head_bits:
        head.quantize_draft_head(model, args.draft_head_bits)
        print(f"[bench] draft LM head quantized to int{args.draft_head_bits} (drafting only)", flush=True)
    attn_window = args.attn_window if args.attn_window is not None else int(cfg.get("attn_window") or 0)
    if attn_window:
        print(f"[bench] attn_window={attn_window}: the adapter reads only the last {attn_window} context "
              f"tokens, as in training.", flush=True)

    recs = load_records(args.prompts, args.mode, args.limit)
    prompts = [render_record(tok, r, args.prompt_style) for r in recs]
    eos = getattr(tok, "eos_token_ids", None) or [tok.eos_token_id]
    # the id training fed the adapter; older checkpoints do not store it
    mask_id = int(cfg["mask_id"]) if cfg.get("mask_id") is not None else D.mask_token_id_for(tok, model)
    print(f"[bench] mask_id={mask_id} ({'from checkpoint' if cfg.get('mask_id') is not None else 'tokenizer'})",
          flush=True)
    draft_fn = A.make_draft_fn(model, adapter, head, attn_window)
    print(f"[bench] {len(prompts)} prompts  max_new={args.max_new_tokens}  dtype={args.dtype}  "
          f"PER-SAMPLE (B=1)", flush=True)

    if prompts:                                        # warm up outside the timings
        D.decode_ar(model, prompts[0], 8, eos)
        D.decode_spec(model, draft_fn, prompts[0], mask_id, K, n_mask, 8, eos)
    rows, bd = run_samples(model, draft_fn, prompts, recs, mask_id, K, n_mask, args.max_new_tokens, eos,
                           ds_backend="auto" if args.small_m_gemv else "mma",
                           stock_ar_baseline=args.small_m_gemv and args.dtype == "bf16",
                           breakdown=args.breakdown, keep_tokens=args.show_text)
    if args.show_text:
        for r, rec in zip(rows, recs):
            print(f"\n==== SAMPLE {r['i']}  source={r['src']}  thinking={r['think']}  "
                  f"({r['gen']} tokens, {r['wins']} windows, acc_len {r['acc_len']:.2f}, {r['kind']}) ====")
            print("---- PROMPT ----")
            print(rec.get("prompt") or rec.get("question") or rec.get("text"))
            print("---- SPECULATIVE COMPLETION ----")
            print(tok.decode(r["ds_ids"]))
            if rec.get("ref") is not None:
                print(f"---- REFERENCE ANSWER: {rec['ref']} ----")
    report(rows, bd, n_mask, args.dtype)
    if args.output:
        slim = [{k: v for k, v in r.items() if k not in ("ds_ids", "ar_ids")} for r in rows]
        Path(args.output).write_text(json.dumps({"rows": slim, "breakdown": bd}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
