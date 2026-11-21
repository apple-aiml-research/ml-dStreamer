#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Plain autoregressive greedy decode on a StaticCache -- the dStreamer baseline.

Same StaticCache machinery and timing structure as decode_spec, so the two are compared on
equal terms; token output agreement is asserted by tests/test_decode_spec.py. At K=1 the
span-mask bookkeeping decode_spec needs reduces to setting one column live per step, which
is all this does.

WHAT IS DELIBERATELY NOT HERE
  bucket_step / bucket_caches -- the trimmed-cache path. Bucketing speeds up AR and
    dStreamer alike, so it does not change the comparison, and it costs a pre-allocated
    cache per rung (memory is sum-of-ladder,
    not max, because cudagraph_trees keys on tensor ADDRESSES so the buffers cannot be
    reallocated).
  phase_timing=False -- the per-phase syncs are load-bearing for
    cudagraph_mark_step_begin, so removing them slows the step down and invalidates the
    timings. There is no flag to turn them off.

THE ONE THING TO NOT "FIX"
prefill's argmax IS the first generated token. The loop feeds cur_tok and appends what
comes back, so T0 must be emitted before the loop or every completion silently shifts by
one.
"""

from __future__ import annotations

import time as _time

import torch

from inference.dstreamer.accept import build_u_table, ctx_position_ids, sample_token
from inference.dstreamer.masks import build_prefill_mask


def build_decode_mask(prompt_mask: torch.Tensor, width: int, dtype: torch.dtype):
    """[B, 1, 1, width] persistent decode bias: prompt live/hole, everything else -inf.

    One query row, because AR has one query. Generated columns are switched on one at a
    time by the loop as they are written.
    """
    B, L = prompt_mask.shape
    device = prompt_mask.device
    neg = torch.finfo(dtype).min
    mask = torch.full((B, 1, 1, width), neg, dtype=dtype, device=device)
    mask[:, 0, 0, :L] = torch.where(
        prompt_mask.bool(),
        torch.zeros(1, dtype=dtype, device=device),
        torch.full((1,), neg, dtype=dtype, device=device))
    return mask


@torch.no_grad()
def decode_ar(
    model,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    eos_id: int,
    device,
    dtype,
    max_cache_len: int,
    pad_id: int = 0,
    prompt_pad_len: int = None,
    collect_timings: bool = False,
    collect_confidence: bool = False,
    stop_checker=None,
    kv=None,
    temperature: float = 0.0,
    seed: int = 0,
) -> tuple:
    """prompt_pad_len forces a FIXED padded width across batches. Without it prefill's
    shape changes batch to batch and torch.compile recaptures the graph every batch --
    a large real cost, not noise.

    temperature/seed: temperature==0.0 (default) is plain greedy --
    argmax, u_table never built. temperature>0 draws position-indexed samples from
    build_u_table(B, max_cache_len, seed, device) -- see accept.py. max_cache_len is
    the table width (not max_new_tokens) so that a decode_spec call with the SAME
    seed and max_cache_len gets the SAME table, column for column; see
    verify_exactness.py, which already passes both paths one shared max_cache_len
    for exactly this kind of cross-path consistency.

    kv: a StaticCache to REUSE across calls. Pass one when benchmarking a multi-batch
    loop. Allocating a fresh StaticCache per call (the default, kept for single-shot
    callers) moves the cache tensors to new addresses every call, and cudagraph_trees
    keys replay on ADDRESSES -- so every batch recompiles, and every capture pins its
    KV in a cudagraph private pool that empty_cache() cannot release. Over enough
    batches that is both an eager-fallback cliff (dynamo's cache_size_limit) and an OOM.
    """
    from transformers import StaticCache

    def _sync_ms(t0):
        if str(device) != "cpu":
            torch.cuda.synchronize(device)
        return (_time.perf_counter() - t0) * 1000

    B = len(prompt_ids_list)
    L_max = max(len(p) for p in prompt_ids_list)
    if prompt_pad_len is not None:
        assert prompt_pad_len >= L_max, (
            f"prompt_pad_len ({prompt_pad_len}) < this batch's longest prompt ({L_max})")
        L_max = prompt_pad_len
    min_cache_len = L_max + max_new_tokens + 1
    assert max_cache_len >= min_cache_len, (
        f"max_cache_len ({max_cache_len}) too small (need >= {min_cache_len})")

    prompt_ids = torch.full((B, L_max), pad_id, dtype=torch.long, device=device)
    prompt_mask = torch.zeros(B, L_max, dtype=torch.long, device=device)
    for b, ids in enumerate(prompt_ids_list):
        prompt_ids[b, L_max - len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)
        prompt_mask[b, L_max - len(ids):] = 1

    if kv is None:
        kv = StaticCache(config=model.config, max_batch_size=B,
                         max_cache_len=max_cache_len, device=device, dtype=dtype)
    else:
        # Reused buffer: zero it IN PLACE. reset() is in-place by design ("prevents
        # breaking the static address"), which is exactly the property we need.
        assert kv.max_cache_len >= max_cache_len, (
            f"reused kv width {kv.max_cache_len} < needed {max_cache_len}")
        kv.reset()

    wall_t0 = _time.perf_counter()          # includes prefill, so total_ms is honest
    _t0 = wall_t0
    out = model(
        input_ids=prompt_ids,
        attention_mask=build_prefill_mask(prompt_mask, max_cache_len, dtype),
        position_ids=ctx_position_ids(prompt_mask.float(), device),
        past_key_values=kv, use_cache=True,
        cache_position=torch.arange(L_max, device=device),
        logits_to_keep=1,
    )
    prefill_ms = _sync_ms(_t0)
    u_table = build_u_table(B, max_cache_len, seed, device) if temperature > 0.0 else None
    cur_tok = sample_token(out.logits[:, -1, :], u_table[:, 0] if u_table is not None else None,
                           temperature).unsqueeze(1)             # [B, 1] -- this IS T0
    t_idx = 1   # absolute generated-token position of the NEXT token the loop emits

    cur_pos = prompt_mask.long().sum(dim=1)                      # [B]
    write_pos = L_max
    mask_buf = build_decode_mask(prompt_mask, max_cache_len, dtype)
    zero = torch.zeros((), dtype=dtype, device=device)

    completions = [[] for _ in range(B)]
    done, gen_len, n_stopped = [False] * B, [0] * B, 0

    for b in range(B):
        t0 = int(cur_tok[b, 0].item())
        completions[b].append(t0)
        gen_len[b] = 1
        if t0 == eos_id or gen_len[b] >= max_new_tokens:
            done[b] = True

    t_mask_build, t_step, t_postprocess, t_emit, t_commit, t_conf = [], [], [], [], [], []
    confidences = [[] for _ in range(B)] if collect_confidence else None
    if collect_confidence:
        pf = torch.softmax(out.logits[:, -1, :].float(), dim=-1).max(dim=-1).values
        for b in range(B):
            confidences[b].append(float(pf[b]))

    while not all(done):
        if all(gen_len[b] >= max_new_tokens or done[b] for b in range(B)):
            break

        # This slot becomes visible to its own query.
        _t0 = _time.perf_counter()
        mask_buf[:, 0, 0, write_pos] = zero
        cache_pos = write_pos + torch.arange(1, device=device)
        pos = cur_pos.unsqueeze(1)                               # [B, 1]
        t_mask_build.append(_sync_ms(_t0))

        if str(device) != "cpu":
            torch.compiler.cudagraph_mark_step_begin()
        _t0 = _time.perf_counter()
        out = model(input_ids=cur_tok, attention_mask=mask_buf, position_ids=pos,
                    past_key_values=kv, use_cache=True, cache_position=cache_pos)
        t_step.append(_sync_ms(_t0))

        _t0 = _time.perf_counter()
        # .clone(): out.logits lives in cudagraph-managed memory and is overwritten by
        # the next replay. sample_token's temperature==0 branch is a bare argmax on that
        # same memory, so it needs the same protection.
        next_tok = sample_token(
            out.logits[:, -1, :],
            u_table[:, t_idx] if u_table is not None else None,
            temperature,
        ).unsqueeze(1).clone()
        t_idx += 1
        t_postprocess.append(_sync_ms(_t0))

        if collect_confidence:
            _t0 = _time.perf_counter()
            conf_list = torch.softmax(out.logits[:, -1, :].float(),
                                      dim=-1).max(dim=-1).values.tolist()
            t_conf.append(_sync_ms(_t0))   # EXCLUDED from phase_sums -- see below
        else:
            conf_list = None

        _t0 = _time.perf_counter()
        for b in range(B):
            if done[b]:
                continue
            t = int(next_tok[b, 0].item())
            completions[b].append(t)
            if conf_list is not None:
                confidences[b].append(conf_list[b])
            gen_len[b] += 1
            if t == eos_id or gen_len[b] >= max_new_tokens:
                done[b] = True
            elif stop_checker is not None and stop_checker.hit(b, [t]):
                # AR must use the SAME stop rule as dStreamer, or the two generate different
                # amounts of text and the speedup comparison is meaningless.
                completions[b] = stop_checker.trim(completions[b])
                done[b] = True
                n_stopped += 1
        t_emit.append((_time.perf_counter() - _t0) * 1000)

        _t0 = _time.perf_counter()
        cur_pos = cur_pos + 1
        write_pos = write_pos + 1
        cur_tok = next_tok
        t_commit.append(_sync_ms(_t0))

    if str(device) != "cpu":
        torch.cuda.synchronize(device)
    if collect_timings:
        total_ms = (_time.perf_counter() - wall_t0) * 1000
        # Same keys as decode_ar: benchmark_speedup sums mask_build_ms,
        # step_ms, postprocess_ms, emit_ms and commit_ms to form the AR baseline.
        phase_sums = {
            "prefill_ms": prefill_ms, "mask_build_ms": sum(t_mask_build),
            "step_ms": sum(t_step), "postprocess_ms": sum(t_postprocess),
            "emit_ms": sum(t_emit), "commit_ms": sum(t_commit),
        }
        recon = sum(phase_sums.values())
        return completions, {
            "prefill_ms": prefill_ms, "mask_build_ms": t_mask_build, "step_ms": t_step,
            "postprocess_ms": t_postprocess, "emit_ms": t_emit, "commit_ms": t_commit,
            "n_steps": len(t_step), "total_ms": total_ms,
            "reconstructed_total_ms": recon, "unaccounted_ms": total_ms - recon,
            "phase_sums": phase_sums,
            "total_tokens": sum(len(c) for c in completions),
            # Confidence is simulation instrumentation, not AR decode. Charging AR for a
            # softmax it would never run in deployment would silently flatter dStreamer.
            "confidence_ms_excluded": sum(t_conf),
            "n_stopped_on_marker": n_stopped, "confidences": confidences,
            "final_active_len": max_cache_len, "n_bucket_switches": 0,
        }
    if collect_confidence:
        return completions, confidences
    return completions
