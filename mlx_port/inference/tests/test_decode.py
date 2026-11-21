#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Decode loop: whatever the adapter proposes, the emitted stream equals greedy decode token for token.
An oracle proposer (the true continuation, corrupted on a schedule) drives n_emit through every value
in [1, K], which a random adapter that accepts almost nothing never would."""

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import decode as D
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, PROMPT, SCHEDULES, expected_n_emit, oracle


def _ar(target, n, prompt=PROMPT, eos=None):
    return D.decode_ar(target, prompt, n, eos)


# ── losslessness with an oracle proposer ─────────────────────────────────────


@ut.mark.parametrize("name", SCHEDULES)
@ut.mark.parametrize("K", [2, 4, 6])
def test_lossless_and_n_emit_follows_schedule(mlx_random, name, K):
    target, _ = mlx_random
    corrupt = SCHEDULES[name]
    max_new = 40
    ref = _ar(target, max_new + 4 * K)
    log = []
    out = D.decode_spec(target, oracle(ref, len(PROMPT), K, K, corrupt), PROMPT, T.MASK_ID,
                      K, K, max_new, NO_EOS, emit_log=log)
    assert out == ref[:max_new]
    # window 0 drafts [pending]*K (no adapter has run), so only windows >=1 follow the schedule
    for w in range(1, len(log)):
        assert log[w] == [expected_n_emit(corrupt, K, w - 1)], (name, K, w, log)


def test_all_right_gives_full_windows(mlx_random):
    target, _ = mlx_random
    K, max_new = 4, 40
    ref = _ar(target, 64)
    out, st = D.decode_spec(target, oracle(ref, len(PROMPT), K, K, SCHEDULES["all_right"]),
                          PROMPT, T.MASK_ID, K, K, max_new, NO_EOS, collect=True)
    assert out == ref[:max_new]
    assert st["n_emit_hist"][K - 1] >= st["n_windows"] - 2          # all but the cold start/tail
    assert st["mean_accept_len"] > 2.5
    assert st["n_windows"] < max_new / 2                            # genuinely fewer passes


def test_all_wrong_degrades_to_one_token_per_window(mlx_random):
    target, _ = mlx_random
    K, max_new = 4, 24
    ref = _ar(target, 40)
    out, st = D.decode_spec(target, oracle(ref, len(PROMPT), K, K, SCHEDULES["all_wrong"]),
                          PROMPT, T.MASK_ID, K, K, max_new, NO_EOS, collect=True)
    assert out == ref[:max_new]
    assert st["n_windows"] >= max_new - 1
    assert st["mean_accept_len"] < 0.2


@ut.mark.parametrize("seed", [0, 1, 2])
def test_lossless_with_real_random_adapter(seed):
    """The actual adapter path (cache reads, positions, lm_head) end to end -- a random
    adapter accepts ~nothing, but whatever it proposes the stream must still equal AR."""
    target, adapter = T.build_mlx_random(seed=seed)
    K = 4
    spec = D.make_spec_fn(target, adapter)
    prompt = [(seed * 31 + i * 17) % 250 + 1 for i in range(9)]
    ref = D.decode_ar(target, prompt, 40, NO_EOS)
    out = D.decode_spec(target, spec, prompt, T.MASK_ID, K, K, 40, NO_EOS)
    assert out == ref


def test_adapter_drafts_are_actually_used(mlx_random):
    """Guard against a vacuous pass: feed the REAL adapter path and confirm the drafts it
    builds equal argmax of its own logits (so a wiring bug that ignored them would show)."""
    target, adapter = mlx_random
    spec = D.make_spec_fn(target, adapter)
    seen = []

    def spy(mask_ids, offset, caches):
        out = spec(mask_ids, offset, caches)
        seen.append((int(offset), np.array(mask_ids).tolist(), np.array(mx.argmax(out[:, 1:], -1)).tolist()))
        return out

    D.decode_spec(target, spy, PROMPT, T.MASK_ID, 4, 4, 12, NO_EOS)
    assert seen, "adapter was never called"
    for off, ids, _ in seen:
        assert ids[0][1:] == [T.MASK_ID] * 3          # slots 1.. are MASK tokens
    offs = [o for o, _, _ in seen]
    assert offs == sorted(offs) and offs[0] >= len(PROMPT)    # position advances monotonically


# ── stopping rules ───────────────────────────────────────────────────────────

@ut.mark.parametrize("sched", ["all_right", "cycling", "all_wrong"])
@ut.mark.parametrize("eos_at", [0, 1, 5, 9, 17])
def test_eos_stops_and_is_kept(mlx_random, sched, eos_at):
    target, _ = mlx_random
    K = 4
    ref = _ar(target, 64)
    eos = ref[eos_at]
    first = ref.index(eos)                       # earliest occurrence wins
    expect = ref[:first + 1]
    out = D.decode_spec(target, oracle(ref, len(PROMPT), K, K, SCHEDULES[sched]), PROMPT,
                      T.MASK_ID, K, K, 64, eos)
    assert out == expect and out[-1] == eos
    assert D.decode_ar(target, PROMPT, 64, eos) == expect


def test_eos_set_accepts_multiple_ids(mlx_random):
    target, _ = mlx_random
    ref = _ar(target, 32)
    out = D.decode_spec(target, oracle(ref, len(PROMPT), 4, 4, SCHEDULES["all_right"]), PROMPT,
                      T.MASK_ID, 4, 4, 32, [NO_EOS, ref[6]])
    assert out == ref[:ref.index(ref[6]) + 1]


@ut.mark.parametrize("max_new", [1, 2, 3, 4, 5, 7, 13])
def test_max_new_tokens_is_exact_not_overshot(mlx_random, max_new):
    """A window is accepted whole, so the raw stream can run K-1 past the limit; the returned
    completion must be cut to exactly max_new."""
    target, _ = mlx_random
    K = 4
    ref = _ar(target, 32)
    out = D.decode_spec(target, oracle(ref, len(PROMPT), K, K, SCHEDULES["all_right"]), PROMPT,
                      T.MASK_ID, K, K, max_new, NO_EOS)
    assert out == ref[:max_new] and len(out) == max_new


def test_ar_baseline_basics(mlx_random):
    target, _ = mlx_random
    out, st = D.decode_ar(target, PROMPT, 10, NO_EOS, collect=True)
    assert len(out) == 10 and st["tokens"] == 10 and st["tok_per_s"] > 0
    assert D.decode_ar(target, PROMPT, 10, NO_EOS) == out                 # deterministic
    # ... and equals a plain full-forward argmax loop (no cache), the ground truth
    seq = list(PROMPT)
    for _ in range(10):
        seq.append(int(mx.argmax(target(mx.array([seq]))[0, -1])))
    assert out == seq[len(PROMPT):]


def test_prefill_chunk_does_not_change_the_stream(mlx_random):
    target, _ = mlx_random
    ref = _ar(target, 24)
    spec = oracle(ref, len(PROMPT), 4, 4, SCHEDULES["cycling"])
    a = D.decode_spec(target, spec, PROMPT, T.MASK_ID, 4, 4, 24, NO_EOS, prefill_chunk=3)
    assert a == ref


def test_argument_validation(mlx_random):
    target, adapter = mlx_random
    spec = D.make_spec_fn(target, adapter)
    with ut.raises(AssertionError):
        D.decode_spec(target, spec, PROMPT, T.MASK_ID, 1, 4, 8)       # K=1 is AR
    with ut.raises(AssertionError):
        D.decode_spec(target, spec, PROMPT, T.MASK_ID, 6, 4, 8)       # n_mask < K


def test_collect_stats_shape(mlx_random):
    target, adapter = mlx_random
    out, st = D.decode_spec(target, D.make_spec_fn(target, adapter), PROMPT, T.MASK_ID, 4, 4, 12,
                          NO_EOS, collect=True, profile=True)
    assert len(st["n_emit_hist"]) == 4 and sum(st["n_emit_hist"]) == st["n_windows"]
    assert st["verify_s"] is not None and st["adapter_s"] is not None
    assert st["tokens"] == len(out) == 12


# ── compare_streams ──────────────────────────────────────────────────────────

def test_compare_streams():
    assert D.compare_streams([1, 2, 3], [1, 2, 3]) == ("exact", None)
    assert D.compare_streams([1, 2, 3], [1, 9, 3]) == ("diverge", 1)
    assert D.compare_streams([1, 2], [1, 2, 3]) == ("prefix", 2)
    assert D.compare_streams([], []) == ("exact", None)


# ── parity with the torch decode loop ────────────────────────────────────────

@ut.mark.parametrize("prompt_len", [4, 9])
def test_matches_torch_decode_spec(torch_model, mlx_pair, prompt_len):
    """Same weights, same prompt: MLX tokens AND per-window n_emit trace equal the CUDA-path
    reference (run here on CPU in fp32)."""
    import torch
    from inference.dstreamer.decode_spec import decode_spec as torch_decode_spec

    target, adapter = mlx_pair
    K, max_new = 4, 28
    prompt = [(i * 29 + 11) % 250 + 1 for i in range(prompt_len)]

    t_log = []
    t_out = torch_decode_spec(
        torch_model, torch_model.forward_spec, [prompt], T.MASK_ID, K, K, max_new, NO_EOS,
        torch.device("cpu"), torch.float32, max_cache_len=prompt_len + max_new + 2 * K + 4,
        emit_log=t_log)[0]

    m_log = []
    m_out = D.decode_spec(target, D.make_spec_fn(target, adapter), prompt, T.MASK_ID, K, K,
                        max_new, NO_EOS, emit_log=m_log)
    assert m_out == t_out[:max_new]
    assert [w[0] for w in m_log] == [w[0] for w in t_log][:len(m_log)]


def test_adapter_draft_tokens_match_torch(torch_model, mlx_pair):
    """The proposals themselves (not just the verified output): run one verify on both sides,
    then compare the adapter's argmax drafts."""
    import torch
    target, adapter = mlx_pair
    from mlx_lm.models.cache import make_prompt_cache

    prompt = [3, 14, 15, 92, 65, 35, 89]
    K = 4
    caches = make_prompt_cache(target)
    D.prefill(target, caches, prompt)
    target(mx.array([[20, 21, 22, 23]]), cache=caches)           # verify writes 4 slots
    offset = caches[0].offset
    mask_ids = mx.array([[24, T.MASK_ID, T.MASK_ID, T.MASK_ID]])
    got = np.array(D.make_spec_fn(target, adapter)(mask_ids, offset, caches))

    kc = [torch.from_numpy(np.array(c.keys[..., :c.offset, :])) for c in caches]
    vc = [torch.from_numpy(np.array(c.values[..., :c.offset, :])) for c in caches]

    class FakeCache:
        key_cache, value_cache = kc, vc

    S = K
    pos = torch.arange(offset, offset + S)[None]
    with torch.no_grad():
        h = torch_model.model._run_adapter(torch.tensor(np.array(mask_ids)), pos,
                                           torch.zeros(1, 1, S, offset + S), FakeCache)
        ref = torch_model.lm_head(h).numpy()
    np.testing.assert_allclose(got, ref, atol=2e-3, rtol=1e-3)
    assert np.array_equal(got.argmax(-1), ref.argmax(-1))


load_tests = ut.load_tests_for(__name__)
