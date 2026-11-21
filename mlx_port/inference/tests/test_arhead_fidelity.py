#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Fidelity to the training side of the GRU head: the windowed adapter read (checked against the
training mask builder itself), checkpoint config carry-over (mask_id, attn_window), and the draft-only
quantized LM head."""

import sys

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache

from mlx_port.inference import arhead as A
from mlx_port.inference import benchmark_rnn_head as BR
from mlx_port.inference import decode as D
from mlx_port.inference import decode_batch as DB
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.batch_cache import make_batch_cache, prefill_batch
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, PROMPTS, FakeTok, verify_window, write_ckpt, write_prompts

K = 4


def _close(a, b, atol=3e-4):
    np.testing.assert_allclose(np.array(a), np.array(b), atol=atol, rtol=1e-3)


@ut.fixture(autouse=True)
def _reset():
    G.set_enabled(True)
    G.set_backend("mma")
    yield
    G.set_enabled(True)
    G.set_backend("mma")


# ── windowed read vs the TRAINING mask builder ───────────────────────────────

@ut.mark.parametrize("W", [0, 3, 7, 11, 40])
@ut.mark.parametrize("p", [5, 12])
def test_windowed_adapter_features_match_training(torch_model, mlx_pair, W, p):
    import torch
    from training.sft.train_adapter import _FrozenKV, build_multi_anchor_inputs, extract_kv

    target, adapter = mlx_pair
    L = 24
    seq = np.random.RandomState(p * 7 + W).randint(1, 250, size=(1, L)).astype(np.int64)
    st = torch.from_numpy(seq)
    with torch.no_grad():
        kv = torch_model(input_ids=st, use_cache=True).past_key_values
        keys, values = extract_kv(kv, T.LAYERS)
        ids, positions, mask, _, _ = build_multi_anchor_inputs(
            st, torch.tensor([[p]]), K, T.MASK_ID, L, torch.float32, attn_window=W)
        ref = torch_model.model._run_adapter(ids, positions, mask, _FrozenKV(keys, values))

    caches = make_prompt_cache(target)
    D.prefill(target, caches, seq[0, :p].tolist())             # exactly positions [0, p): the anchor's past
    mask_ids = mx.array([[int(seq[0, p])] + [T.MASK_ID] * (K - 1)])
    got = adapter(target.model.embed_tokens(mask_ids), D.windowed_views(caches, W), p)
    _close(got, ref.numpy())


def test_window_actually_changes_the_features(mlx_pair):
    """Guard against a vacuous match: a short window must differ from the full read."""
    target, adapter = mlx_pair
    seq = list(range(3, 23))
    caches = make_prompt_cache(target)
    D.prefill(target, caches, seq)
    ids = target.model.embed_tokens(mx.array([[7, T.MASK_ID, T.MASK_ID, T.MASK_ID]]))
    full = np.array(adapter(ids, D.windowed_views(caches, 0), len(seq)))
    win = np.array(adapter(ids, D.windowed_views(caches, 3), len(seq)))
    assert not np.allclose(full, win, atol=1e-4)
    assert np.allclose(full, np.array(adapter(ids, D.windowed_views(caches, 10 ** 6), len(seq))))


def test_windowed_views_clamps_and_slices(mlx_random):
    target, _ = mlx_random
    caches = make_prompt_cache(target)
    D.prefill(target, caches, list(range(1, 11)))
    assert D.windowed_views(caches, 0)[0][0].shape[2] == 10
    assert D.windowed_views(caches, 4)[0][0].shape[2] == 4
    assert D.windowed_views(caches, 99)[0][0].shape[2] == 10
    k_full, k_win = D.kv_views(caches)[3][0], D.windowed_views(caches, 4)[3][0]
    assert np.array_equal(np.array(k_win), np.array(k_full[..., -4:, :]))


@ut.mark.parametrize("W", [3, 6, 100])
def test_batched_window_with_holes_matches_per_row_reference(mlx_random, W):
    """With rejected-slot holes and left padding, a column is not a position. Each row's windowed
    features must equal the B=1 windowed read over just that row's live token sequence."""
    target, adapter = mlx_random
    rng = np.random.RandomState(W)
    state, caches = make_batch_cache(target.args, len(PROMPTS), 512, mx.float32)
    prefill_batch(target, state, caches, PROMPTS)
    seqs = [list(p) for p in PROMPTS]
    for n_live in ([2, 1, 3, 4], [1, 4, 2, 1], [3, 1, 1, 2]):
        draft = rng.randint(1, 250, size=(len(PROMPTS), K)).astype(np.int32)
        verify_window(target, state, caches, mx.array(draft), n_live)
        for b, n in enumerate(n_live):
            seqs[b] += draft[b, :n].tolist()
    mask_ids = mx.array(rng.randint(1, 250, size=(len(PROMPTS), K)).astype(np.int32))
    got = DB.adapter_features_batch(target, adapter, mask_ids, state, caches, attn_window=W)
    for b, seq in enumerate(seqs):
        c1 = make_prompt_cache(target)
        D.prefill(target, c1, seq)
        want = adapter(target.model.embed_tokens(mask_ids[b:b + 1]), D.windowed_views(c1, W), len(seq))
        _close(got[b:b + 1], want)


def test_make_fns_thread_attn_window(mlx_pair, mlx_head, monkeypatch):
    target, adapter = mlx_pair
    seen = []
    real = D.windowed_views
    import mlx_port.inference.arhead as AH
    monkeypatch.setattr(AH, "windowed_views", lambda c, w=0: (seen.append(w), real(c, w))[1])
    monkeypatch.setattr(D, "windowed_views", lambda c, w=0: (seen.append(("spec", w)), real(c, w))[1])
    p = PROMPTS[1]
    D.decode_spec(target, A.make_draft_fn(target, adapter, mlx_head, attn_window=5), p, T.MASK_ID, K, K, 8, NO_EOS)
    D.decode_spec(target, D.make_spec_fn(target, adapter, attn_window=9), p, T.MASK_ID, K, K, 8, NO_EOS)
    assert 5 in seen and ("spec", 9) in seen


def test_windowed_decode_is_still_lossless(mlx_pair, mlx_head):
    """A different drafter (windowed read) can only change acceptance, never the output."""
    target, adapter = mlx_pair
    p = PROMPTS[0]
    ref = D.decode_ar(target, p, 30, NO_EOS)
    for W in (2, 6):
        assert D.decode_spec(target, A.make_draft_fn(target, adapter, mlx_head, W), p, T.MASK_ID, K, K, 30, NO_EOS) == ref
        assert DB.decode_spec_batch(target, A.make_draft_fn_batch(target, adapter, mlx_head, W), [p, PROMPTS[2]],
                                  T.MASK_ID, K, K, 30, NO_EOS)[0] == ref


# ── checkpoint config carry-over ─────────────────────────────────────────────

def test_convert_carries_mask_id_and_attn_window(torch_model, torch_head, tmp_path):
    from mlx_port.inference.convert_arhead import convert
    d = write_ckpt(tmp_path, torch_model, torch_head, mask_id=151935, attn_window=1024)
    cfg = convert(str(d), str(tmp_path / "mlx"))
    assert cfg["mask_id"] == 151935 and cfg["attn_window"] == 1024
    d2 = tmp_path / "second"
    d2.mkdir()
    d2 = write_ckpt(d2, torch_model, torch_head)                  # old ckpt: neither field
    cfg2 = convert(str(d2), str(tmp_path / "mlx2"))
    assert cfg2["mask_id"] is None and cfg2["attn_window"] == 0


def _run_main(monkeypatch, tmp_path, target, ckpt, extra=()):
    prompts = write_prompts(tmp_path / "p.jsonl", [{"prompt": "one two"}])
    import mlx_lm
    monkeypatch.setattr(mlx_lm, "load", lambda path: (target, FakeTok()))
    seen = {}
    real_ds, real_mk = D.decode_spec, A.make_draft_fn
    monkeypatch.setattr(D, "decode_spec", lambda m, f, p, mask_id, *a, **k: (seen.setdefault("mask_id", mask_id), real_ds(m, f, p, mask_id, *a, **k))[1])
    monkeypatch.setattr(A, "make_draft_fn", lambda m, ad, h, w=0: (seen.setdefault("attn_window", w), real_mk(m, ad, h, w))[1])
    monkeypatch.setattr(sys, "argv", ["b", "--ckpt-dir", str(ckpt), "--model", "x", "--prompts", prompts,
                                      "--max-new-tokens", "8", "--dtype", "fp32", *extra])
    assert BR.main() == 0
    return seen


def test_cli_uses_the_checkpoints_mask_id_and_attn_window(torch_model, torch_head, mlx_pair, tmp_path, monkeypatch, capsys):
    target, _ = mlx_pair
    ckpt = write_ckpt(tmp_path, torch_model, torch_head, mask_id=T.MASK_ID - 3, attn_window=64)
    seen = _run_main(monkeypatch, tmp_path, target, ckpt)
    assert seen == {"mask_id": T.MASK_ID - 3, "attn_window": 64}           # NOT the tokenizer's vocab-1
    out = capsys.readouterr().out
    assert "from checkpoint" in out and "attn_window=64" in out


def test_cli_override_and_fallbacks(torch_model, torch_head, mlx_pair, tmp_path, monkeypatch, capsys):
    target, _ = mlx_pair
    ckpt = write_ckpt(tmp_path, torch_model, torch_head, mask_id=T.MASK_ID - 3, attn_window=64)
    assert _run_main(monkeypatch, tmp_path, target, ckpt, ["--attn-window", "5"])["attn_window"] == 5
    assert _run_main(monkeypatch, tmp_path, target, ckpt, ["--attn-window", "0"])["attn_window"] == 0
    d = tmp_path / "old"
    d.mkdir()
    old = write_ckpt(d, torch_model, torch_head)                          # no mask_id / attn_window keys
    seen = _run_main(monkeypatch, d, target, old)
    assert seen == {"mask_id": T.MASK_ID, "attn_window": 0}                # tokenizer rule, full read
    assert "(tokenizer)" in capsys.readouterr().out          # old ckpt: mask id came from the tokenizer rule


# ── draft-only quantized LM head ─────────────────────────────────────────────

def _structured_head(_unused=None):
    """A PRIVATE target (never the session-shared fixture: its lm_head is rewritten here) whose head rows
    are well separated, so features sitting on a token's own row have a wide argmax margin (5+ sigma) and
    int8 / int4 noise cannot flip it -- the point is the plumbing, not near-tie behaviour."""
    target, _ = T.build_mlx_random(seed=5)
    head = T.build_mlx_head_random(T.HIDDEN, T.GRU_HIDDEN, "token", seed=11)
    head.to_logit.weight = mx.zeros_like(head.to_logit.weight)             # draft == argmax(lm_head(feat))
    mx.random.seed(5)
    target.lm_head.weight = mx.random.normal(target.lm_head.weight.shape)
    mx.eval(target.lm_head.weight)
    return target, head


@ut.mark.parametrize("bits", [8, 4])
def test_quantized_draft_head_agrees_on_clear_margins_and_is_not_a_parameter(mlx_pair, bits):
    target, head = _structured_head(mlx_pair)
    before = sorted(k for k, _ in tree_flatten(head.parameters()))
    toks = np.arange(10, 42)
    feats = mx.repeat(target.lm_head.weight[mx.array(toks)][:, None, :], 3, axis=1)     # [32,3,H] on-row features
    full = np.array(head.draft(feats, mx.array(toks, dtype=mx.int32), target))
    head.quantize_draft_head(target, bits)
    assert head._qhead is not None and head._qhead.bits == bits
    assert sorted(k for k, _ in tree_flatten(head.parameters())) == before           # not saved/trained
    quant = np.array(head.draft(feats, mx.array(toks, dtype=mx.int32), target))
    assert (full == quant).mean() >= (0.97 if bits == 8 else 0.8)
    head.quantize_draft_head(target, 0)
    assert head._qhead is None
    assert np.array_equal(np.array(head.draft(feats, mx.array(toks, dtype=mx.int32), target)), full)


def test_quantized_logits_track_the_real_head(mlx_pair):
    target, head = _structured_head(mlx_pair)
    x = mx.array(np.random.RandomState(0).randn(5, T.HIDDEN).astype(np.float32))
    ref = np.array(D.head(target, x))
    for bits, tol in ((8, 0.03), (4, 0.25)):
        head.quantize_draft_head(target, bits)
        got = np.array(head._draft_logits(target, x))
        assert np.abs(got - ref).max() / np.abs(ref).max() < tol, bits


def test_quantized_head_reads_the_tied_embedding_when_tied(mlx_pair):
    target, head = _structured_head(mlx_pair)
    target.args.tie_word_embeddings = True
    try:
        head.quantize_draft_head(target, 8)
        w = mx.dequantize(head._qhead.w, head._qhead.scales, head._qhead.biases, group_size=64, bits=8)
        assert np.abs(np.array(w) - np.array(target.model.embed_tokens.weight)).max() < 0.05
    finally:
        target.args.tie_word_embeddings = False
        head.quantize_draft_head(target, 0)


@ut.mark.parametrize("bits", [8, 4])
def test_decode_with_quantized_draft_head_is_still_lossless(mlx_pair, mlx_head, bits):
    target, adapter = mlx_pair
    mlx_head.quantize_draft_head(target, bits)
    try:
        for p in (PROMPTS[0], PROMPTS[1]):
            assert D.decode_spec(target, A.make_draft_fn(target, adapter, mlx_head), p, T.MASK_ID, K, K, 28, NO_EOS) \
                == D.decode_ar(target, p, 28, NO_EOS)
        assert DB.decode_spec_batch(target, A.make_draft_fn_batch(target, adapter, mlx_head), PROMPTS[:3],
                                  T.MASK_ID, K, K, 28, NO_EOS) == DB.decode_ar_batch(target, PROMPTS[:3], 28, NO_EOS)
    finally:
        mlx_head.quantize_draft_head(target, 0)


def test_quantize_rejects_bad_bits(mlx_pair):
    target, head = _structured_head(mlx_pair)
    with ut.raises(AssertionError):
        head.quantize_draft_head(target, 3)


def test_quantized_logits_genuinely_differ_from_full_precision():
    """Otherwise 'agreement' would be vacuous: the quantized path must change the numbers."""
    target, head = _structured_head()
    x = mx.array(np.random.RandomState(1).randn(5, T.HIDDEN).astype(np.float32))
    ref = np.array(D.head(target, x))
    assert np.array_equal(np.array(head._draft_logits(target, x)), ref)         # no quantization yet
    head.quantize_draft_head(target, 4)
    assert not np.array_equal(np.array(head._draft_logits(target, x)), ref)


@ut.mark.parametrize("feedback,calls_per_draft", [("token", 3), ("feature", 1)])
def test_draft_uses_the_quantized_head_exactly_where_expected(monkeypatch, feedback, calls_per_draft):
    """Token feedback needs an LM head per slot (S calls); feature feedback one batched call. Nothing
    may go through the full-precision head while a quantized copy is installed."""
    target, _ = _structured_head()
    head = T.build_mlx_head_random(T.HIDDEN, T.GRU_HIDDEN, feedback, seed=3)
    feats = mx.array(np.random.RandomState(2).randn(2, 3, T.HIDDEN).astype(np.float32))
    anchor = mx.array([5, 9], dtype=mx.int32)
    counts = {"quant": 0, "full": 0}
    real_q, real_full = mx.quantized_matmul, A.lm_head_fn
    monkeypatch.setattr(mx, "quantized_matmul", lambda *a, **k: (counts.__setitem__("quant", counts["quant"] + 1), real_q(*a, **k))[1])
    monkeypatch.setattr(A, "lm_head_fn", lambda *a, **k: (counts.__setitem__("full", counts["full"] + 1), real_full(*a, **k))[1])
    head.draft(feats, anchor, target)
    assert counts == {"quant": 0, "full": calls_per_draft}                       # not quantized: full head only
    counts.update(quant=0, full=0)
    head.quantize_draft_head(target, 8)
    head.draft(feats, anchor, target)
    assert counts == {"quant": calls_per_draft, "full": 0}


load_tests = ut.load_tests_for(__name__)
