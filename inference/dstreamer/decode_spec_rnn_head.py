#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Speculative-streaming decode with an AUTOREGRESSIVE RNN draft head (GRUSpecHead).

This is `decode_spec` with ONLY the draft step changed. Everything else -- the left-aligned
per-row frontier KV layout, the single-slice verify write, the accept scan, the pack, the
frontier bound -- is byte-identical to decode_spec, because none of it depends on HOW the draft
tokens were produced. Read decode_spec.py's module docstring for the layout; it all still holds.

WHAT CHANGED (and only this):
  decode_spec (parallel):  spec_logits = spec_fn(mask_ids, mpos, amask, kv)   # [B, n_mask, V]
                         new_spec    = spec_logits[:, 1:].argmax(-1)        # one-shot, per-slot
  here     (AR / RNN):   h        = model._run_adapter(mask_ids, mpos, amask, kv)  # [B, n_mask, H]
                         new_spec = head.draft(h[:, 1:, :], anchor=pending)        # n_spec serial GRU steps

The slot FEATURES still come from one parallel adapter pass (same cost); only the final token
selection becomes serial -- n_spec tiny GRUCell steps, each conditioned on the previous drafted
token. That serial loop runs EAGER (it is microscopic next to the verify pass); the verify pass
and adapter still go through the same path decode_spec uses.

Verification is unchanged, so losslessness vs plain AR is preserved exactly when the draft is
greedy -- the accept scan only commits tokens the target would have produced anyway.
"""

from __future__ import annotations

import time as _time

import torch

from inference.dstreamer.accept import (
    vectorized_accept_scan, ctx_position_ids as _ctx_position_ids,
)
from inference.dstreamer.masks import (
    build_span_verify_mask, build_span_adapter_mask, build_serial_positions,
    build_verify_positions, build_prefill_mask,
    build_pack_indices, pack_kv_slots_,
)


@torch.no_grad()
def decode_spec_rnn_head(
    head,
    prompt_ids_list: list[list[int]],
    mask_token_id: int,
    K: int,
    n_mask: int,
    max_new_tokens: int,
    eos_id: int,
    device,
    dtype,
    max_cache_len: int,
    pad_id: int = 0,
    prompt_pad_len: int = None,
    kv=None,
    packer=None,
    stop_checker=None,
    debug_checks: bool = False,
    collect_timings: bool = False,
    emit_log: list | None = None,
) -> tuple:
    """Greedy speculative-streaming decode with the RNN draft head. Signature mirrors
    decode_spec except `model, spec_fn` are replaced by `head` (a GRUSpecHead); the frozen
    base is `head.base` and the adapter features come from `head.base.model._run_adapter`."""
    from transformers import StaticCache

    model = head.base

    def _sync_ms(t0):
        if str(device) != "cpu":
            torch.cuda.synchronize(device)
        return (_time.perf_counter() - t0) * 1000

    pack = packer or pack_kv_slots_
    B = len(prompt_ids_list)
    L_max = max(len(p) for p in prompt_ids_list)
    if prompt_pad_len is not None:
        assert prompt_pad_len >= L_max, (
            f"prompt_pad_len ({prompt_pad_len}) < longest prompt ({L_max})")
        L_max = prompt_pad_len

    min_cache_len = L_max + max_new_tokens + 2 * K
    assert max_cache_len >= min_cache_len, (
        f"max_cache_len ({max_cache_len}) < L_max + max_new_tokens + 2K "
        f"({min_cache_len}). There is no compaction fallback.")

    prompt_ids = torch.full((B, L_max), pad_id, dtype=torch.long, device=device)
    prompt_mask = torch.zeros(B, L_max, dtype=torch.long, device=device)
    for b, ids in enumerate(prompt_ids_list):
        prompt_ids[b, L_max - len(ids):] = torch.tensor(ids, dtype=torch.long, device=device)
        prompt_mask[b, L_max - len(ids):] = 1

    if kv is None:
        kv = StaticCache(config=model.config, max_batch_size=B,
                         max_cache_len=max_cache_len, dtype=dtype, device=device)

    wall_t0 = _time.perf_counter()
    _t0 = wall_t0
    out = model(input_ids=prompt_ids,
                attention_mask=build_prefill_mask(prompt_mask, max_cache_len, dtype),
                position_ids=_ctx_position_ids(prompt_mask.float(), device),
                past_key_values=kv, use_cache=True,
                cache_position=torch.arange(L_max, device=device), logits_to_keep=1)
    prefill_ms = _sync_ms(_t0)

    start = torch.tensor([L_max - len(p) for p in prompt_ids_list],
                         dtype=torch.long, device=device)
    end = torch.full((B,), L_max, dtype=torch.long, device=device)

    pending = out.logits[:, -1, :].argmax(-1)
    draft_toks = pending.unsqueeze(1).expand(B, K).contiguous()
    assert n_mask >= 2, f"n_mask={n_mask}: slot 0 carries the correction, so need >= 2"
    mask_ids_tail = torch.full((B, n_mask - 1), mask_token_id, dtype=torch.long, device=device)
    n_spec_used = min(n_mask - 1, K - 1)

    completions = [[] for _ in range(B)]
    done, gen_len = [False] * B, [0] * B
    n_windows = 0
    n_emit_hist = [0] * K
    n_stopped = 0
    t_maskbuild, t_verify, t_scan, t_pack, t_amask, t_spec, t_emit = [], [], [], [], [], [], []
    rec = []

    while not all(done):
        if all(gen_len[b] >= max_new_tokens or done[b] for b in range(B)):
            break

        _t0 = _time.perf_counter()
        wp = end.max()
        cur_pos = end - start
        vmask = build_span_verify_mask(start, end, wp, K, max_cache_len, dtype)
        vpos = build_verify_positions(cur_pos, K)
        cpos = wp + torch.arange(K, device=device)
        t_maskbuild.append(_sync_ms(_t0))

        if str(device) != "cpu":
            torch.compiler.cudagraph_mark_step_begin()
            torch.cuda.synchronize(device)
        _t0 = _time.perf_counter()
        out = model(input_ids=draft_toks, attention_mask=vmask, position_ids=vpos,
                    past_key_values=kv, use_cache=True, cache_position=cpos)
        t_verify.append(_sync_ms(_t0))
        verify_logits = out.logits.clone()

        _t0 = _time.perf_counter()
        n_emit, pending = vectorized_accept_scan(verify_logits, draft_toks, K)
        done_before = torch.tensor(done, dtype=torch.bool, device=device)
        n_emit = torch.where(done_before, torch.ones_like(n_emit), n_emit)
        n_emit_live = torch.where(done_before, torch.zeros_like(n_emit), n_emit)
        t_scan.append(_sync_ms(_t0))

        _t0 = _time.perf_counter()
        src, dst = build_pack_indices(wp, end, n_emit_live, K)
        pack(kv.key_cache, kv.value_cache, src, dst)
        end = end + n_emit_live
        t_pack.append(_sync_ms(_t0))

        _t0 = _time.perf_counter()
        mask_ids = torch.cat([pending.unsqueeze(1), mask_ids_tail], dim=1)
        mpos = build_serial_positions(cur_pos, n_emit, n_mask)
        amask = build_span_adapter_mask(start, end, n_mask, max_cache_len, dtype)
        t_amask.append(_sync_ms(_t0))

        # ---- THE DRAFT (the ONLY change vs decode_spec) --------------------------
        # One parallel adapter pass for all slot features (same as decode_spec's spec_fn up to
        # lm_head), then the GRU threads n_spec serial steps conditioned on `pending`. Runs
        # eager -- the GRUCell is tiny next to the verify pass above.
        if str(device) != "cpu":
            torch.cuda.synchronize(device)
        _t0 = _time.perf_counter()
        h = model.model._run_adapter(mask_ids, mpos, amask, kv)      # [B, n_mask, H]
        slot_feats = h[:, 1:, :]                                     # MASK slots -> [B, n_spec, H]
        new_spec, _ = head.draft(slot_feats, pending, need_logprobs=False)  # [B, n_spec] greedy AR
        new_spec = new_spec.clone()
        t_spec.append(_sync_ms(_t0))

        _t0 = _time.perf_counter()
        n_emit_list = n_emit.tolist()          # the ONE unavoidable sync per window
        if emit_log is not None:
            emit_log.append(list(n_emit_list))
        for b in range(B):
            if done[b]:
                continue
            n_e = n_emit_list[b]
            n_emit_hist[n_e - 1] += 1
            newly = draft_toks[b, :n_e].tolist()
            completions[b].extend(newly)
            gen_len[b] += len(newly)
            if eos_id in newly:
                eos_pos = newly.index(eos_id)
                completions[b] = completions[b][:len(completions[b]) - (len(newly) - eos_pos - 1)]
                done[b] = True
            elif stop_checker is not None and stop_checker.hit(b, newly):
                completions[b] = stop_checker.trim(completions[b])
                done[b] = True
                n_stopped += 1
            elif gen_len[b] >= max_new_tokens:
                done[b] = True
        t_emit.append((_time.perf_counter() - _t0) * 1000)
        n_windows += 1

        if debug_checks:
            e = end.tolist()
            s = start.tolist()
            assert max(e) + K <= max_cache_len, (
                f"frontier {max(e)} + K {K} > cache {max_cache_len}")
            for b in range(B):
                assert e[b] - s[b] == len(completions[b]) + (L_max - s[b]), (
                    f"row {b}: span desynced from the token stream")

        rec.append({"window": n_windows - 1, "frontier": int(wp) if debug_checks else -1,
                    "verify_ms": t_verify[-1], "spec_ms": t_spec[-1],
                    "pack_ms": t_pack[-1],
                    "n_emit_mean": sum(n_emit_list) / B})
        draft_toks = torch.cat([pending.unsqueeze(1), new_spec[:, :n_spec_used]], dim=1)

    if collect_timings:
        total_ms = (_time.perf_counter() - wall_t0) * 1000
        phase = {"prefill_ms": prefill_ms, "maskbuild_ms": sum(t_maskbuild),
                 "verify_ms": sum(t_verify), "scan_ms": sum(t_scan),
                 "pack_ms": sum(t_pack), "amask_ms": sum(t_amask),
                 "spec_ms": sum(t_spec), "emit_ms": sum(t_emit)}
        return completions, {
            "phase_sums": phase, "windows": rec, "n_windows": n_windows,
            "total_ms": total_ms, "reconstructed_total_ms": sum(phase.values()),
            "unaccounted_ms": total_ms - sum(phase.values()),
            "n_emit_hist": n_emit_hist, "batch_size": B,
            "final_frontier": int(end.max().item()),
            "cache_bound": L_max + max_new_tokens + 2 * K,
            "n_fallback_compactions": 0,
            "n_stopped_on_marker": n_stopped,
            "total_tokens": sum(len(c) for c in completions),
            "mean_accept_len": (sum((i + 1) * c for i, c in enumerate(n_emit_hist))
                                / max(sum(n_emit_hist), 1)) - 1,
        }
    return completions
