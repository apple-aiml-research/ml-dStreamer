#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The speculative-streaming decode loop: LEFT-aligned per-row frontiers, no compaction.

THE PROBLEM
Every row in a batch accepts a different number of tokens per window (n_emit varies from 1
to K), so the rows' KV contents drift out of alignment. Some layout has to absorb that
drift, and the obvious choice -- keep all rows RIGHT-aligned so they end at a common
column -- forces a fix-up whenever the counts differ, which is essentially always. That
fix-up is a full re-gather of every row's KV, plus two .item() syncs per window to decide
whether it was needed.

THE LAYOUT
Row b owns a half-open span [start_b, end_b). start_b is fixed at prefill and NEVER moves;
end_b advances by that row's own n_emit. Real tokens sit at the low end, holes on the
RIGHT, past end_b. Each window:

  1. wp = max_b(end_b)              -- one shared write column, kept as a TENSOR (making
                                       it a Python int costs a sync every window)
  2. verify K tokens at [wp, wp+K)  -- a single slice write, not a per-row scatter
  3. accept scan -> n_emit per row
  4. PACK: copy each row's accepted slots DOWN from wp to its own end_b -- O(K) per row,
     two kernels total via a contiguous KV buffer
  5. end_b += n_emit

Holes never accumulate between live tokens, so there is no compaction pass and no
fallback path to test, tune, or have fire unexpectedly mid-run.

WHY THIS IS SAFE WITHOUT A FALLBACK
end_b = L_max + gen_b, and gen_b <= max_new + K - 1 (a window is accepted whole before the
limit is checked), so end_b + K <= L_max + max_new + 2K. Allocate that and the frontier
provably cannot run off the end. With no fallback behind it, a violated bound would be a
silent out-of-bounds KV write, which is why decode_spec asserts the bound on entry and
tests/test_decode_spec.py checks it every window.

THE PACK RUNS EAGER, OUTSIDE ANY GRAPH
The same work is NOT folded into the compiled adapter forward: mutating a graph input
makes torch.compile skip cudagraphs, which costs far more than the pack itself.

The model architecture is unchanged; this is a decode-loop and KV-layout change only, so
any trained adapter drops straight in.
"""

from __future__ import annotations

import time as _time

import torch

from inference.dstreamer.accept import (
    vectorized_accept_scan, ctx_position_ids as _ctx_position_ids,
    build_u_table, sample_token,
)
from inference.dstreamer.masks import (
    build_span_verify_mask, build_span_adapter_mask, build_serial_positions,
    build_verify_positions, build_prefill_mask,
    build_pack_indices, pack_kv_slots_,
)


@torch.no_grad()
def decode_spec(
    model,
    spec_fn,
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
    spec_log: list | None = None,
    temperature: float = 0.0,
    seed: int = 0,
) -> tuple:
    """Greedy speculative-streaming decode. See the module docstring for the layout.

    kv: a preallocated cache. Pass a ContiguousKV-backed StaticCache to get the fast
        packer (2 kernels instead of 144); omit for a plain StaticCache.
    packer: pack_kv_slots_ by default. Swap for a contiguous-buffer variant.
    debug_checks: assert the frontier bound and the per-row invariants every window.
        Each check costs a host sync, so it is OFF for timing runs.
    stop_checker: optional prompt_format.StopChecker. Semantics identical to
        the AR path's -- a base model never emits EOS on a plain prompt, so
        without stop markers the loop runs to max_new_tokens and the adapter is scored
        on tokens past where the training completions were truncated. Costs one
        tokenizer call per row per window, so leave it OFF for latency runs.
    temperature/seed: temperature==0.0 (default) is plain greedy --
        argmax throughout, u_table never built. temperature>0 generalizes the
        accept-scan's "target's own choice" from argmax to a position-indexed sample
        (see accept.py). Rows in this loop advance at DIFFERENT absolute generated-token
        positions (variable per-window acceptance), unlike decode_ar's lockstep loop, so
        each row's u_table columns are gathered by its own tok_pos = end - L_max, not a
        shared counter. Pass the SAME seed and max_cache_len as a sibling decode_ar call
        to get token-for-token agreement; see verify_exactness.py and build_u_table's
        docstring for why max_cache_len (not max_new_tokens) is the required table width.
    spec_log: pass a list to collect one record per (row, window) -- the raw material for
        ONLINE adapter training (training/rlvr/train_rlvr.py --mode online): the
        adapter's own draft logits for that window (detached, moved to CPU immediately --
        [B, n_mask-1, vocab] in fp32 is large enough that leaving it on GPU across a whole rollout is wasteful),
        plus the exact token context needed to later re-prefill and re-score that window
        independently of anything that happened later in this same rollout. Purely
        additive: None (default) changes nothing, same as emit_log.
    """
    from transformers import StaticCache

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

    # PROVED bound. end_b = L_max + gen_b, and gen_b can OVERSHOOT max_new_tokens by
    # up to K-1: a row sitting at gen_len = max_new_tokens - 1 still gets one more
    # window and may accept all K. So gen_b <= max_new_tokens + K - 1 and
    #     write_pos + K <= L_max + max_new_tokens + 2K - 1
    # Off-by-(K-1) in a bound with no compaction fallback behind it would be a
    # silent out-of-range KV write.
    min_cache_len = L_max + max_new_tokens + 2 * K
    assert max_cache_len >= min_cache_len, (
        f"max_cache_len ({max_cache_len}) < L_max + max_new_tokens + 2K "
        f"({min_cache_len}). There is no compaction fallback -- no holes to "
        f"compact -- so this bound must hold exactly.")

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

    # THE ENTIRE liveness state. start is fixed by the prompt's left-padding; end is
    # the only thing that moves. cur_pos (the semantic position feeding RoPE) is
    # end - start, so it is not tracked separately -- one fewer thing to desync.
    start = torch.tensor([L_max - len(p) for p in prompt_ids_list],
                         dtype=torch.long, device=device)
    end = torch.full((B,), L_max, dtype=torch.long, device=device)

    # u_table is indexed by absolute GENERATED-token position (0 = first generated
    # token), not by absolute sequence column -- gen_len = end - L_max gives that for
    # any row at any point, since every row's generated content starts at column L_max.
    # Right here, end == L_max for every row, so gen_len == 0 for every row: this
    # pending IS each row's position-0 token, matching decode_ar's T0 exactly.
    u_table = build_u_table(B, max_cache_len, seed, device) if temperature > 0.0 else None
    pending = sample_token(out.logits[:, -1, :], u_table[:, 0] if u_table is not None else None,
                           temperature)
    draft_toks = pending.unsqueeze(1).expand(B, K).contiguous()
    assert n_mask >= 2, f"n_mask={n_mask}: slot 0 carries the correction, so need >= 2"
    mask_ids_tail = torch.full((B, n_mask - 1), mask_token_id, dtype=torch.long, device=device)
    n_spec_used = min(n_mask - 1, K - 1)

    completions = [[] for _ in range(B)]
    done, gen_len = [False] * B, [0] * B
    n_windows = 0
    n_emit_hist = [0] * K
    n_slots_moved = 0
    n_stopped = 0
    t_maskbuild, t_verify, t_scan, t_pack, t_amask, t_spec, t_emit = [], [], [], [], [], [], []
    rec = []

    while not all(done):
        if all(gen_len[b] >= max_new_tokens or done[b] for b in range(B)):
            break

        _t0 = _time.perf_counter()
        # STAYS A TENSOR. As a Python int this would cost a sync every window and
        # would make dynamo guard on its value. Every consumer below takes it as a tensor.
        wp = end.max()
        cur_pos = end - start
        vmask = build_span_verify_mask(start, end, wp, K, max_cache_len, dtype)
        vpos = build_verify_positions(cur_pos, K)
        cpos = wp + torch.arange(K, device=device)
        t_maskbuild.append(_sync_ms(_t0))

        # u_window/u_fallback: this window's candidate positions, per row, as absolute
        # GENERATED-token indices -- tok_pos (= end - L_max, BEFORE this window's own
        # update below) is row b's count of already-committed tokens, so slot 0
        # (draft_toks[:,0] = pending, already decided) sits at tok_pos[b]; pred[:,j]
        # (j=0..K-2) decides tok_pos[b]+1+j; the fully-accepted fallback decides
        # tok_pos[b]+K. Rows can be at DIFFERENT tok_pos here (variable per-window
        # acceptance), which is exactly why this is a gather and not a shared slice --
        # decode_ar's lockstep loop can use one shared column instead.
        if temperature > 0.0:
            # NOT named gen_len: that name is already the python list of per-row
            # generated-token COUNTS used below for stopping/completion bookkeeping;
            # shadowing it with this tensor would corrupt that list every window.
            tok_pos = end - L_max                                         # [B]
            idx_window = tok_pos.unsqueeze(1) + 1 + torch.arange(K - 1, device=device)
            u_window = u_table.gather(1, idx_window)                      # [B, K-1]
            idx_fallback = (tok_pos + K).unsqueeze(1)
            u_fallback = u_table.gather(1, idx_fallback).squeeze(1)       # [B]
        else:
            u_window = u_fallback = None

        if str(device) != "cpu":
            torch.compiler.cudagraph_mark_step_begin()
            torch.cuda.synchronize(device)
        _t0 = _time.perf_counter()
        out = model(input_ids=draft_toks, attention_mask=vmask, position_ids=vpos,
                    past_key_values=kv, use_cache=True, cache_position=cpos)
        t_verify.append(_sync_ms(_t0))
        verify_logits = out.logits.clone()

        _t0 = _time.perf_counter()
        n_emit, pending = vectorized_accept_scan(
            verify_logits, draft_toks, K, temperature=temperature,
            u_window=u_window, u_fallback=u_fallback,
        )
        done_before = torch.tensor(done, dtype=torch.bool, device=device)
        n_emit = torch.where(done_before, torch.ones_like(n_emit), n_emit)
        # A finished row emits nothing, so it must not advance its frontier -- else it
        # would claim one slot per remaining window over stale KV.
        n_emit_live = torch.where(done_before, torch.zeros_like(n_emit), n_emit)
        t_scan.append(_sync_ms(_t0))

        # ---- THE PACK ----------------------------------------------------------
        # Row b's accepted slots move from where the verify pass put them
        # ([wp, wp+n_emit_b), shared by all rows) down to row b's own frontier
        # ([end_b, end_b+n_emit_b)), consuming the holes its earlier windows left.
        # ALIASING: dst can overlap src when end_b is within n_emit_b of wp;
        # pack_kv_slots_ materializes the gather before the scatter, and that case is
        # covered in tests/test_decode_spec.py.
        _t0 = _time.perf_counter()
        src, dst = build_pack_indices(wp, end, n_emit_live, K)
        pack(kv.key_cache, kv.value_cache, src, dst)
        end = end + n_emit_live
        t_pack.append(_sync_ms(_t0))

        _t0 = _time.perf_counter()
        mask_ids = torch.cat([pending.unsqueeze(1), mask_ids_tail], dim=1)
        mpos = build_serial_positions(cur_pos, n_emit, n_mask)
        # POST-pack layout: the accepted verify tokens now live inside
        # [start_b, end_b), so the target region is just the span -- no separate
        # "accepted prefix of this window" term.
        amask = build_span_adapter_mask(start, end, n_mask, max_cache_len, dtype)
        t_amask.append(_sync_ms(_t0))

        if str(device) != "cpu":
            torch.compiler.cudagraph_mark_step_begin()
            torch.cuda.synchronize(device)
        _t0 = _time.perf_counter()
        spec_logits = spec_fn(mask_ids, mpos, amask, kv)
        t_spec.append(_sync_ms(_t0))
        new_spec = spec_logits[:, 1:].argmax(-1).clone()

        _t0 = _time.perf_counter()
        n_emit_list = n_emit.tolist()          # the ONE unavoidable sync per window
        if emit_log is not None:
            # Per-window committed-token count per row, recorded BEFORE the per-row done
            # check below so window w's entry lines up with every row's own window count.
            # Rows already done contribute a 1 here (n_emit is forced to 1 for them above);
            # the RL self-rollout buffer stops each row's cumsum at its real generated
            # length, so those never become anchors. Purely additive: None (default)
            # changes nothing.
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
                # Byte-for-byte the same rule decode_ar uses, in the same
                # position in the same if/elif chain. Any difference here would show up
                # as an acceptance gap that had nothing to do with the KV layout.
                completions[b] = stop_checker.trim(completions[b])
                done[b] = True
                n_stopped += 1
            elif gen_len[b] >= max_new_tokens:
                done[b] = True
        t_emit.append((_time.perf_counter() - _t0) * 1000)
        n_windows += 1

        if spec_log is not None:
            # Captured AFTER the completions[b] extension above, so completions[b]
            # already reflects this window's accepted tokens -- combined with `pending`
            # (the next window's anchor, decided by the accept-scan a few lines up but
            # not yet appended to completions[b]; it only becomes part of the stream
            # once NEXT window's draft is verified), prompt_ids_list[b] + completions[b]
            # + [pending] is EXACTLY the real token history the KV cache holds at the
            # moment spec_logits was computed -- i.e. a re-prefillable reproduction of
            # this adapter call's context, independent of anything that happens in the
            # REST of this rollout. draft_logits keeps only the n_spec_used slots that
            # actually seeded the next draft (spec_logits[:,0] echoes the anchor, not a
            # real prediction). Moved to CPU/fp32 immediately: [B, n_spec_used, vocab]
            # in fp32 is large enough (B=32, n_spec_used=7, vocab~150k -> ~134MB/window)
            # that leaving it GPU-resident across a whole rollout would be wasteful.
            # Every row/window is logged unconditionally (same convention as emit_log);
            # a done row's entry is stale padding the caller must exclude using its own
            # real window count, exactly as per_row_acc_len already does for emit_log.
            draft_logits_cpu = spec_logits[:, 1:1 + n_spec_used, :].detach().to(
                "cpu", torch.float32)
            pending_list = pending.tolist()
            spec_log.append([
                {
                    "ctx_tokens": prompt_ids_list[b] + completions[b] + [pending_list[b]],
                    "draft_logits": draft_logits_cpu[b].clone(),
                    # Index into completions[b] where THIS window's drafted continuation
                    # (new_spec, below) will land if/when it's tested as the NEXT window's
                    # draft -- completions[b] ends with `pending` NOT yet appended (that
                    # happens at the START of next window's own commit step), so pending
                    # occupies index len(completions[b]) and the draft's own first slot
                    # occupies len(completions[b])+1. Used post-rollout (once completions
                    # is final) to slice the REAL ground-truth continuation for this draft
                    # directly out of what actually got generated -- see
                    # build_ground_truth_pairs in
                    # training/rlvr/train_rlvr.py.
                    "anchor_pos": len(completions[b]) + 1,
                }
                for b in range(B)
            ])

        if debug_checks:
            e = end.tolist()
            s = start.tolist()
            assert max(e) + K <= max_cache_len, (
                f"frontier {max(e)} + K {K} > cache {max_cache_len} -- the proved "
                f"bound was violated, so some row advanced past its real token count")
            for b in range(B):
                assert e[b] - s[b] == len(completions[b]) + (L_max - s[b]), (
                    f"row {b}: span {e[b]-s[b]} != prompt {L_max-s[b]} + generated "
                    f"{len(completions[b])} -- start/end desynced from the token stream")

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
            "n_fallback_compactions": 0,     # structurally impossible in this layout
            "n_stopped_on_marker": n_stopped,
            "total_tokens": sum(len(c) for c in completions),
            "mean_accept_len": (sum((i + 1) * c for i, c in enumerate(n_emit_hist))
                                / max(sum(n_emit_hist), 1)) - 1,
        }
    return completions
