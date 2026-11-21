#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Batched path: cache, mask and hole bookkeeping, then the decode loops, exact in fp32.

The key property: after any mix of accepted and rejected windows, a row's logits equal a fresh
cache-free forward over just that row's live tokens."""

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import decode as D
from mlx_port.inference import decode_batch as DB
from mlx_port.inference.batch_cache import (SpecBatchState, SpecLayerCache, make_batch_cache,
                                            prefill_batch)
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, PROMPTS, ROW_SCHEDULES, expected_n_emit_row, oracle_batch, verify_window

K = 4


def _close(a, b, atol=1e-4):
    np.testing.assert_allclose(np.array(a), np.array(b), atol=atol, rtol=1e-3)


def _setup(target, prompts, extra=0):
    state, caches = make_batch_cache(target.args, len(prompts),
                                     ((max(map(len, prompts)) + 8 + 255) // 256) * 256 + extra,
                                     target.model.embed_tokens.weight.dtype)
    logits = prefill_batch(target, state, caches, prompts)
    return state, caches, logits


def _ref_last_logits(target, seq):
    return target(mx.array([seq]))[0, -1]


# ── prefill / mask ───────────────────────────────────────────────────────────

@ut.mark.parametrize("n", [1, 2, 4])
def test_prefill_rows_match_solo_prefill(mlx_random, n):
    target, _ = mlx_random
    prompts = PROMPTS[:n]
    state, _, logits = _setup(target, prompts)
    for b, p in enumerate(prompts):
        _close(logits[b], _ref_last_logits(target, p), atol=2e-4)
    assert np.array(state.offset).tolist() == [len(p) for p in prompts]
    # pads are dead, real tokens live
    L0 = max(map(len, prompts))
    live = np.array(state.live[:, :L0])
    for b, p in enumerate(prompts):
        assert live[b].tolist() == [False] * (L0 - len(p)) + [True] * len(p)


@ut.mark.parametrize("chunk", [1, 3, 5, 100])
def test_chunked_prefill_is_transparent(mlx_random, chunk):
    target, _ = mlx_random
    ref = _setup(target, PROMPTS)[2]
    state, caches = make_batch_cache(target.args, len(PROMPTS), 256, mx.float32)
    got = prefill_batch(target, state, caches, PROMPTS, chunk=chunk)
    _close(got, ref, atol=2e-4)


def test_mask_semantics():
    st = SpecBatchState(2, 8)
    lc = SpecLayerCache(st, 1, 4, mx.float32)
    st.wp = 3
    st.live[:, :3] = mx.array([[True, False, True], [False, True, True]])
    st.new_live = mx.array([[True, True], [False, True]])
    m = np.array(lc.make_mask(2))
    assert m.shape == (2, 1, 2, 5) and m.dtype == bool
    # past columns follow `live`, identically for every query
    assert m[0, 0, :, :3].tolist() == [[True, False, True]] * 2
    assert m[1, 0, :, :3].tolist() == [[False, True, True]] * 2
    # new columns: causal AND valid, with the diagonal always allowed (finite pad rows)
    assert m[0, 0, :, 3:].tolist() == [[True, False], [True, True]]
    assert m[1, 0, :, 3:].tolist() == [[True, False], [False, True]]   # query 0 sees only itself


def test_mask_without_past_is_just_the_window():
    st = SpecBatchState(1, 8)
    lc = SpecLayerCache(st, 1, 4, mx.float32)
    assert np.array(lc.make_mask(3)).shape == (1, 1, 3, 3)


def test_ensure_capacity_grows_and_preserves(mlx_random):
    target, _ = mlx_random
    state, caches, _ = _setup(target, PROMPTS)
    snap = [np.array(c.keys[:, :, :state.wp]) for c in caches[:2]]
    live = np.array(state.live[:, :state.wp])
    cap0 = state.cap
    state.wp = cap0 - 2
    state.ensure_capacity(K)
    assert state.cap > cap0 and state.cap % 256 == 0
    assert caches[0].keys.shape[2] == state.cap == state.live.shape[1]
    state.wp = max(map(len, PROMPTS))
    for s, c in zip(snap, caches[:2]):
        assert np.array_equal(s, np.array(c.keys[:, :, :state.wp]))
    assert np.array_equal(live, np.array(state.live[:, :state.wp]))


# ── holes: the load-bearing equivalence ──────────────────────────────────────


@ut.mark.parametrize("schedule", [
    [[4, 4, 4, 4]],                       # no holes at all
    [[1, 2, 3, 4]],                       # one window, every row differs
    [[1, 1, 1, 1], [4, 2, 3, 1]],         # holes then more holes
    [[2, 4, 1, 3], [3, 1, 4, 2], [1, 3, 2, 4]],
])
def test_rows_with_holes_equal_cache_free_forward(mlx_random, schedule):
    target, _ = mlx_random
    rng = np.random.RandomState(0)
    state, caches, _ = _setup(target, PROMPTS)
    seqs = [list(p) for p in PROMPTS]                     # each row's LIVE token sequence
    for n_live in schedule:
        draft = rng.randint(1, 250, size=(len(PROMPTS), K)).astype(np.int32)
        verify_window(target, state, caches, mx.array(draft), n_live)
        for b, n in enumerate(n_live):
            seqs[b] += draft[b, :n].tolist()
    assert np.array(state.offset).tolist() == [len(s) for s in seqs]
    # probe: one more token per row against the holey cache vs a fresh forward of the live seq
    probe = rng.randint(1, 250, size=(len(PROMPTS),)).astype(np.int32)
    state.ensure_capacity(1)
    state.new_live = None
    got = target(mx.array(probe)[:, None], cache=caches)[:, -1]
    for b in range(len(PROMPTS)):
        _close(got[b], _ref_last_logits(target, seqs[b] + [int(probe[b])]), atol=3e-4)


def test_dead_columns_are_never_visible(mlx_random):
    """Garbage written into a hole must not change any live row's output (and non-finite garbage
    must not poison it: 0 * NaN is NaN, so this is the NaN guard too)."""
    target, _ = mlx_random
    state, caches, _ = _setup(target, PROMPTS)
    draft = mx.array(np.random.RandomState(1).randint(1, 250, (4, K)).astype(np.int32))
    verify_window(target, state, caches, draft, [1, 2, 1, 3])
    probe = mx.array([[11], [22], [33], [44]])
    state.ensure_capacity(1)
    state.new_live = None
    clean = np.array(target(probe, cache=caches)[:, -1])
    dead = ~np.array(state.live[:, :state.wp])
    assert dead.any()
    for c in caches:
        k = np.array(c.keys)
        v = np.array(c.values)
        k[:, :, :state.wp][np.broadcast_to(dead[:, None, :, None], k[:, :, :state.wp].shape)] = np.nan
        v[:, :, :state.wp][np.broadcast_to(dead[:, None, :, None], v[:, :, :state.wp].shape)] = 1e30
        c.keys, c.values = mx.array(k), mx.array(v)
    state.new_live = None
    dirty = np.array(target(probe, cache=caches)[:, -1])
    assert np.isfinite(dirty).all() and np.array_equal(clean, dirty)


def test_compaction_preserves_outputs_and_reclaims_holes(mlx_random):
    target, _ = mlx_random
    rng = np.random.RandomState(3)
    state, caches, _ = _setup(target, PROMPTS)
    seqs = [list(p) for p in PROMPTS]
    for n_live in ([1, 2, 1, 3], [2, 1, 4, 1], [1, 1, 1, 2]):
        draft = rng.randint(1, 250, size=(4, K)).astype(np.int32)
        verify_window(target, state, caches, mx.array(draft), n_live)
        for b, n in enumerate(n_live):
            seqs[b] += draft[b, :n].tolist()
    wp0 = state.wp
    assert float(state.dead_fraction().item()) > 0.2
    new_wp = state.compact()
    assert new_wp == max(len(s) for s in seqs) < wp0
    live = np.array(state.live[:, :new_wp])
    for b, s in enumerate(seqs):                          # live columns are now a left prefix
        assert live[b].tolist() == [True] * len(s) + [False] * (new_wp - len(s))
    probe = mx.array([[9], [19], [29], [39]])
    state.ensure_capacity(1)
    state.new_live = None
    got = target(probe, cache=caches)[:, -1]
    for b in range(4):
        _close(got[b], _ref_last_logits(target, seqs[b] + [int(probe[b, 0])]), atol=3e-4)


# ── decode loops ─────────────────────────────────────────────────────────────

def _solo_ar(target, prompts, n, eos=None):
    return [D.decode_ar(target, p, n, eos) for p in prompts]


@ut.mark.parametrize("n", [1, 2, 4])
def test_batched_ar_matches_per_row_ar(mlx_random, n):
    target, _ = mlx_random
    assert DB.decode_ar_batch(target, PROMPTS[:n], 20, NO_EOS) == _solo_ar(target, PROMPTS[:n], 20)


def test_batched_ar_eos_and_max_new_per_row(mlx_random):
    target, _ = mlx_random
    refs = _solo_ar(target, PROMPTS, 40)
    eos = refs[1][3]                                       # row 1 stops early, others may too
    want = []
    for r in refs:
        want.append(r[:r.index(eos) + 1] if eos in r else r)
    got = DB.decode_ar_batch(target, PROMPTS, 40, eos)
    assert got == want and len(got[1]) <= 4


@ut.mark.parametrize("name", ROW_SCHEDULES)
@ut.mark.parametrize("n", [1, 3, 4])
def test_batched_spec_lossless_and_n_emit_per_row(mlx_random, name, n):
    target, _ = mlx_random
    prompts, max_new = PROMPTS[:n], 32
    refs = _solo_ar(target, prompts, max_new + 3 * K)
    corrupt = ROW_SCHEDULES[name]
    log = []
    out = DB.decode_spec_batch(target, oracle_batch(refs, [len(p) for p in prompts], K, corrupt),
                             prompts, T.MASK_ID, K, K, max_new, NO_EOS, emit_log=log)
    assert out == [r[:max_new] for r in refs]
    emitted = [0] * n
    for w, row in enumerate(log):
        for b in range(n):
            if emitted[b] < max_new and w >= 1:             # window 0 drafts [pending]*K, no oracle
                assert row[b] == expected_n_emit_row(corrupt, b, w - 1), (name, n, w, b, row)
            if emitted[b] < max_new:
                emitted[b] += row[b]


@ut.mark.parametrize("seed", [0, 1, 2])
@ut.mark.parametrize("n", [1, 2, 4])
def test_batched_spec_real_adapter_lossless(seed, n):
    target, adapter = T.build_mlx_random(seed=seed)
    prompts = [[(seed * 31 + b * 7 + i * 17) % 250 + 1 for i in range(5 + 2 * b)] for b in range(n)]
    out = DB.decode_spec_batch(target, DB.make_spec_fn_batch(target, adapter), prompts, T.MASK_ID,
                             K, K, 30, NO_EOS)
    assert out == _solo_ar(target, prompts, 30)


def test_batched_spec_rows_finish_at_different_times(mlx_random):
    target, _ = mlx_random
    refs = _solo_ar(target, PROMPTS, 48)
    eos = refs[0][5]
    want = [r[:r.index(eos) + 1] if eos in r else r for r in refs]
    assert len({len(w) for w in want}) > 1, "need rows of different lengths for this test"
    log = []
    out = DB.decode_spec_batch(target, oracle_batch(refs, [len(p) for p in PROMPTS], K,
                                                  ROW_SCHEDULES["row_dependent"]),
                             PROMPTS, T.MASK_ID, K, K, 48, eos, emit_log=log)
    assert out == want
    # a finished row reports n_emit == 1 for every later window
    for b in range(4):
        done_at = next((w for w in range(len(log)) if sum(r[b] for r in log[:w + 1]) >= len(want[b])),
                       len(log))
        assert all(log[w][b] == 1 for w in range(done_at + 1, len(log)))


def test_batch_of_one_equals_the_b1_implementation(mlx_random):
    target, adapter = mlx_random
    p = PROMPTS[0]
    a = DB.decode_spec_batch(target, DB.make_spec_fn_batch(target, adapter), [p], T.MASK_ID, K, K,
                           30, NO_EOS)[0]
    b = D.decode_spec(target, D.make_spec_fn(target, adapter), p, T.MASK_ID, K, K, 30, NO_EOS)
    assert a == b


def test_growth_and_compaction_during_decode(mlx_random):
    """Long enough that the buffer must grow past its first 256 columns, with compaction forced
    to fire constantly -- the stream must still equal AR."""
    target, _ = mlx_random
    prompts, max_new = PROMPTS[:3], 300
    refs = _solo_ar(target, prompts, max_new + 3 * K)
    out, st = DB.decode_spec_batch(
        target, oracle_batch(refs, [len(p) for p in prompts], K, ROW_SCHEDULES["row_dependent"]),
        prompts, T.MASK_ID, K, K, max_new, NO_EOS, collect=True,
        compact_dead_frac=0.2, compact_min_wp=16)
    assert out == [r[:max_new] for r in refs]
    assert st["n_compactions"] > 0
    out2, st2 = DB.decode_spec_batch(
        target, oracle_batch(refs, [len(p) for p in prompts], K, ROW_SCHEDULES["row_dependent"]),
        prompts, T.MASK_ID, K, K, max_new, NO_EOS, collect=True, compact_dead_frac=None)
    assert out2 == out and st2["n_compactions"] == 0 and st2["final_cap"] > 256


def test_stats(mlx_random):
    target, adapter = mlx_random
    out, st = DB.decode_spec_batch(target, DB.make_spec_fn_batch(target, adapter), PROMPTS[:2],
                                 T.MASK_ID, K, K, 16, NO_EOS, collect=True)
    assert st["batch_size"] == 2 and st["tokens"] == sum(map(len, out))
    assert sum(st["n_emit_hist"]) >= st["n_windows"]       # one entry per live row per window
    assert 0 <= st["mean_accept_len"] <= K - 1


def test_argument_validation(mlx_random):
    target, adapter = mlx_random
    with ut.raises(AssertionError):
        DB.decode_spec_batch(target, None, PROMPTS[:1], T.MASK_ID, 1, 4, 8)
    with ut.raises(AssertionError):
        DB.decode_spec_batch(target, None, PROMPTS[:1], T.MASK_ID, 6, 4, 8)


# ── parity with the torch batched loop ───────────────────────────────────────

@ut.mark.parametrize("n", [2, 3])
def test_matches_torch_decode_spec_batched(torch_model, mlx_pair, n):
    """Same weights, same mixed-length prompts: tokens AND the per-window per-row n_emit trace equal
    the CUDA-path reference (torch, CPU fp32) -- including its left-padding and pack."""
    import torch
    from inference.dstreamer.decode_spec import decode_spec as torch_decode_spec

    target, adapter = mlx_pair
    prompts, max_new = PROMPTS[:n], 28
    t_log = []
    t_out = torch_decode_spec(
        torch_model, torch_model.forward_spec, prompts, T.MASK_ID, K, K, max_new, NO_EOS,
        torch.device("cpu"), torch.float32,
        max_cache_len=max(map(len, prompts)) + max_new + 2 * K + 4, emit_log=t_log)
    m_log = []
    m_out = DB.decode_spec_batch(target, DB.make_spec_fn_batch(target, adapter), prompts, T.MASK_ID,
                               K, K, max_new, NO_EOS, emit_log=m_log)
    assert m_out == [o[:max_new] for o in t_out]
    assert m_log == t_log[:len(m_log)]


def test_finished_rows_freeze_their_frontier_and_claim_no_columns(mlx_random):
    """A finished row rides along on dummy tokens. Advancing would not change any output but would
    inflate live counts, defeat compaction and waste attention reads, so its frontier must freeze."""
    target, _ = mlx_random
    refs = _solo_ar(target, PROMPTS, 64)
    eos = refs[0][5]
    want = [r[:r.index(eos) + 1] if eos in r else r for r in refs]
    inner = oracle_batch(refs, [len(p) for p in PROMPTS], K, ROW_SCHEDULES["all_right"])
    seen = []

    def spy(mask_ids, state, caches):
        seen.append((np.array(state.offset).tolist(),
                     np.array(state.live[:, :state.wp]).sum(axis=1).tolist()))
        return inner(mask_ids, state, caches)

    log = []
    out = DB.decode_spec_batch(target, spy, PROMPTS, T.MASK_ID, K, K, 64, eos, emit_log=log)
    assert out == want
    checked = 0
    for b in range(4):
        total, done_w = 0, None
        for w, row in enumerate(log):
            total += row[b]
            if total >= len(want[b]):
                done_w = w
                break
        if done_w is None or done_w + 1 >= len(seen):
            continue
        for c in range(done_w + 1, len(seen)):
            assert seen[c][0][b] == seen[done_w][0][b], f"row {b}: position kept advancing after done"
            assert seen[c][1][b] == seen[done_w][1][b], f"row {b}: kept claiming live columns after done"
            checked += 1
    assert checked > 0, "no row finished early enough to check"


load_tests = ut.load_tests_for(__name__)
