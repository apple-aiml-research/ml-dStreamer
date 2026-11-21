#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""GRU draft head: numerical parity with the torch module, the identity-init property, checkpoint
conversion, and the decode loops (B=1 and batched) against the torch decode_spec_rnn_head."""

import json

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import arhead as A
from mlx_port.inference import decode as D
from mlx_port.inference import decode_batch as DB
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, PROMPT, PROMPTS, ROW_SCHEDULES, SCHEDULES, assert_equal_or_bf16_tie, bf16_model, oracle, oracle_batch, write_ckpt

K = 4


def _close(a, b, atol=2e-4):
    np.testing.assert_allclose(np.array(a), np.array(b), atol=atol, rtol=1e-3)


@ut.fixture(autouse=True)
def _reset():
    G.set_enabled(True)
    G.set_backend("mma")
    yield
    G.set_enabled(True)
    G.set_backend("mma")


# ── the cell ─────────────────────────────────────────────────────────────────

def test_gru_cell_matches_torch_over_several_steps():
    import torch
    torch.manual_seed(1)
    tc = torch.nn.GRUCell(2 * T.HIDDEN, T.GRU_HIDDEN).float()
    mc = A.GRUCell(2 * T.HIDDEN, T.GRU_HIDDEN)
    mc.load_weights([("w_ih.weight", mx.array(tc.weight_ih.detach().numpy())),
                     ("w_hh.weight", mx.array(tc.weight_hh.detach().numpy())),
                     ("b_ih", mx.array(tc.bias_ih.detach().numpy())),
                     ("b_hh", mx.array(tc.bias_hh.detach().numpy()))], strict=True)
    r = np.random.RandomState(0)
    th = torch.zeros(3, T.GRU_HIDDEN)
    mh = mx.zeros((3, T.GRU_HIDDEN))
    for _ in range(5):
        x = r.randn(3, 2 * T.HIDDEN).astype(np.float32)
        th = tc(torch.from_numpy(x), th)
        mh = mc(mx.array(x), mh)
        _close(mh, th.detach().numpy(), atol=1e-5)


# ── drafting parity ──────────────────────────────────────────────────────────

def test_draft_matches_torch(torch_model, torch_head, mlx_head, mlx_pair):
    import torch
    target, _ = mlx_pair
    r = np.random.RandomState(2)
    for B, S in [(1, 3), (3, 3), (2, 7)]:
        feats = r.randn(B, S, T.HIDDEN).astype(np.float32)
        anchor = r.randint(1, 250, size=(B,)).astype(np.int64)
        ref, _ = torch_head.draft(torch.from_numpy(feats), torch.from_numpy(anchor), need_logprobs=False)
        got = mlx_head.draft(mx.array(feats), mx.array(anchor.astype(np.int32)), target)
        assert got.shape == (B, S) and got.dtype == mx.int32
        assert np.array_equal(np.array(got), ref.numpy()), (torch_head.feedback, B, S)


def test_feature_recurrence_matches_torch(torch_model, mlx_pair):
    import torch
    ut.importorskip("inference.dstreamer.arhead")
    th = T.build_torch_head(torch_model, feedback="feature", seed=4)
    mh = T.build_mlx_head(th)
    target, _ = mlx_pair
    feats = np.random.RandomState(5).randn(2, 3, T.HIDDEN).astype(np.float32)
    anchor = np.array([7, 99])
    ref = th._run_feature(torch.from_numpy(feats), torch.from_numpy(anchor)).detach().numpy()
    got = mh._run_feature(target, mx.array(feats), mx.array(anchor.astype(np.int32)))
    _close(got, ref, atol=3e-4)


@ut.mark.parametrize("feedback", ["token", "feature"])
def test_zero_to_logit_is_exactly_the_parallel_draft(mlx_pair, feedback):
    """The training init (to_logit = 0): the AR head must equal argmax(lm_head(slot_feats)) -- the
    strict-generalisation property the head is built around."""
    target, _ = mlx_pair
    head = T.build_mlx_head_random(T.HIDDEN, T.GRU_HIDDEN, feedback, seed=3)
    head.to_logit.weight = mx.zeros_like(head.to_logit.weight)
    feats = mx.array(np.random.RandomState(6).randn(3, 3, T.HIDDEN).astype(np.float32))
    got = head.draft(feats, mx.array([5, 6, 7], dtype=mx.int32), target)
    assert np.array_equal(np.array(got), np.array(mx.argmax(D.head(target, feats), axis=-1)))


def test_nonzero_head_actually_changes_the_draft(mlx_pair):
    """Guard against a vacuous parity: the random head must not collapse to the parallel draft."""
    target, _ = mlx_pair
    head = T.build_mlx_head_random(T.HIDDEN, T.GRU_HIDDEN, "token", seed=3)
    feats = mx.array(np.random.RandomState(7).randn(8, 3, T.HIDDEN).astype(np.float32))
    ar = np.array(head.draft(feats, mx.arange(8, dtype=mx.int32) + 3, target))
    par = np.array(mx.argmax(D.head(target, feats), axis=-1))
    assert (ar != par).any()


# ── draft_tokens dispatch ────────────────────────────────────────────────────

def test_draft_tokens_accepts_logits_or_tokens():
    logits = mx.zeros((2, 4, 10))
    logits[0, 1, 3] = 1.0
    logits[0, 2, 5] = 1.0
    logits[1, 3, 9] = 1.0
    t = D.draft_tokens(logits)
    assert t.shape == (2, 3) and t.dtype == mx.int32 and np.array(t).tolist() == [[3, 5, 0], [0, 0, 9]]
    toks = mx.array([[4, 5, 6]], dtype=mx.uint32)
    assert np.array_equal(np.array(D.draft_tokens(toks)), [[4, 5, 6]])


# ── checkpoint I/O ───────────────────────────────────────────────────────────

def test_key_mapping_is_strict():
    ok = {"cell.weight_ih": 1, "cell.weight_hh": 2, "cell.bias_ih": 3, "cell.bias_hh": 4, "to_logit.weight": 5}
    assert set(A.to_local_keys(ok)) == {"cell.w_ih.weight", "cell.w_hh.weight", "cell.b_ih", "cell.b_hh",
                                         "to_logit.weight"}
    with ut.raises(AssertionError):
        A.to_local_keys({**ok, "extra.weight": 0})
    with ut.raises(AssertionError):
        A.to_local_keys({k: v for k, v in ok.items() if k != "cell.bias_hh"})


def test_convert_roundtrip_reproduces_the_torch_draft(torch_model, torch_head, mlx_pair, tmp_path):
    import torch
    from mlx_port.inference.adapter import AdapterConfig, load_adapter
    from mlx_port.inference.convert_arhead import convert

    d = write_ckpt(tmp_path, torch_model, torch_head)
    cfg = convert(str(d), str(tmp_path / "mlx"))
    assert cfg["gru_hidden"] == T.GRU_HIDDEN and cfg["feedback"] == torch_head.feedback and cfg["step"] == 7
    assert json.loads((tmp_path / "mlx" / "mlx_config.json").read_text()) == cfg

    target, _ = mlx_pair
    hcfg = A.HeadConfig(cfg["gru_hidden"], cfg["feedback"])
    head = A.load_head(str(tmp_path / "mlx" / "head.safetensors"), T.HIDDEN, hcfg)
    ad = load_adapter(str(tmp_path / "mlx" / "adapter.safetensors"),
                      AdapterConfig.from_target(T.mlx_args(), cfg["n_layers"], cfg["q_heads"], cfg["mlp_rank"]))
    assert len(ad.layers) == T.N_ADAPTER
    feats = np.random.RandomState(8).randn(2, 3, T.HIDDEN).astype(np.float32)
    anchor = np.array([11, 200])
    ref, _ = torch_head.draft(torch.from_numpy(feats), torch.from_numpy(anchor), need_logprobs=False)
    assert np.array_equal(np.array(head.draft(mx.array(feats), mx.array(anchor.astype(np.int32)), target)),
                          ref.numpy())


def test_convert_rejects_inconsistent_gru_hidden(torch_model, torch_head, tmp_path):
    from mlx_port.inference.convert_arhead import convert
    d = write_ckpt(tmp_path, torch_model, torch_head, gru_hidden=T.GRU_HIDDEN + 1)
    with ut.raises(AssertionError):
        convert(str(d), str(tmp_path / "o"))


def test_load_head_rejects_wrong_architecture(torch_head, tmp_path):
    p = str(tmp_path / "h.safetensors")
    mx.save_safetensors(p, T.head_tensors(torch_head))
    with ut.raises(Exception):
        A.load_head(p, T.HIDDEN, A.HeadConfig(T.GRU_HIDDEN + 8, "token"))


# ── decode loops ─────────────────────────────────────────────────────────────

def test_b1_decode_matches_torch_rnn_decode(torch_model, torch_head, mlx_pair, mlx_head):
    import torch
    from inference.dstreamer.decode_spec_rnn_head import decode_spec_rnn_head
    target, adapter = mlx_pair
    for prompt in (PROMPTS[0], PROMPTS[2]):
        max_new = 26
        t_log = []
        t_out = decode_spec_rnn_head(torch_head, [prompt], T.MASK_ID, K, K, max_new, NO_EOS,
                                   torch.device("cpu"), torch.float32,
                                   max_cache_len=len(prompt) + max_new + 2 * K + 4, emit_log=t_log)[0]
        m_log = []
        m_out = D.decode_spec(target, A.make_draft_fn(target, adapter, mlx_head), prompt, T.MASK_ID, K, K,
                            max_new, NO_EOS, emit_log=m_log)
        assert m_out == t_out[:max_new]
        assert [w[0] for w in m_log] == [w[0] for w in t_log][:len(m_log)]


@ut.mark.parametrize("n", [2, 3])
def test_batched_decode_matches_torch_rnn_decode(torch_model, torch_head, mlx_pair, mlx_head, n):
    import torch
    from inference.dstreamer.decode_spec_rnn_head import decode_spec_rnn_head
    target, adapter = mlx_pair
    prompts, max_new = PROMPTS[:n], 26
    t_log = []
    t_out = decode_spec_rnn_head(torch_head, prompts, T.MASK_ID, K, K, max_new, NO_EOS, torch.device("cpu"),
                               torch.float32, max_cache_len=max(map(len, prompts)) + max_new + 2 * K + 4,
                               emit_log=t_log)
    m_log = []
    m_out = DB.decode_spec_batch(target, A.make_draft_fn_batch(target, adapter, mlx_head), prompts, T.MASK_ID,
                               K, K, max_new, NO_EOS, emit_log=m_log)
    assert m_out == [o[:max_new] for o in t_out]
    assert m_log == t_log[:len(m_log)]


def test_ar_head_decode_is_lossless_fp32(mlx_pair, mlx_head):
    target, adapter = mlx_pair
    p = PROMPTS[1]
    assert D.decode_spec(target, A.make_draft_fn(target, adapter, mlx_head), p, T.MASK_ID, K, K, 30, NO_EOS) \
        == D.decode_ar(target, p, 30, NO_EOS)
    assert DB.decode_spec_batch(target, A.make_draft_fn_batch(target, adapter, mlx_head), PROMPTS[:3],
                              T.MASK_ID, K, K, 30, NO_EOS) \
        == DB.decode_ar_batch(target, PROMPTS[:3], 30, NO_EOS)


# An AR head returns TOKENS: drive the same accept/trim/commit paths with a known n_emit schedule.

@ut.mark.parametrize("name", ["all_right", "all_wrong", "cycling"])
def test_token_returning_draft_fn_b1(mlx_random, name):
    target, _ = mlx_random
    ref = D.decode_ar(target, PROMPT, 44, NO_EOS)
    inner = oracle(ref, len(PROMPT), K, K, SCHEDULES[name])
    out = D.decode_spec(target, lambda *a: D.draft_tokens(inner(*a)), PROMPT, T.MASK_ID, K, K, 32, NO_EOS)
    assert out == ref[:32]


@ut.mark.parametrize("name", ["all_right", "row_dependent", "mixed"])
def test_token_returning_draft_fn_batched(mlx_random, name):
    target, _ = mlx_random
    prompts = PROMPTS[:3]
    refs = [D.decode_ar(target, p, 44, NO_EOS) for p in prompts]
    inner = oracle_batch(refs, [len(p) for p in prompts], K, ROW_SCHEDULES[name])
    out = DB.decode_spec_batch(target, lambda *a: D.draft_tokens(inner(*a)), prompts, T.MASK_ID, K, K, 32, NO_EOS)
    assert out == [r[:32] for r in refs]


# ── bf16 + kernels ───────────────────────────────────────────────────────────

def _bf16_head(feedback, seed=0):
    h = T.build_mlx_head_random(256, 256, feedback, seed=seed)
    h.set_dtype(mx.bfloat16)
    return h


@ut.mark.parametrize("feedback", ["token", "feature"])
def test_head_linears_are_patched_by_the_kernel_swap(feedback):
    h = _bf16_head(feedback)
    assert G.patch_small_m(h) == 3                          # w_ih, w_hh, to_logit (biases stay separate)
    assert type(h.cell.w_ih).__name__ == "SmallMLinear" and type(h.to_logit).__name__ == "SmallMLinear"


@ut.mark.parametrize("feedback", ["token", "feature"])
@ut.mark.parametrize("B", [1, 3])
def test_patched_bf16_decode_equals_ar_or_ties(feedback, B):
    m, a = bf16_model(seed=B + 7)
    h = _bf16_head(feedback, seed=B)
    for mod in (m, a, h):
        G.patch_small_m(mod)
    prompts = PROMPTS[:B]
    ar = DB.decode_ar_batch(m, prompts, 24, NO_EOS)
    ds = DB.decode_spec_batch(m, A.make_draft_fn_batch(m, a, h), prompts, 511, K, K, 24, NO_EOS)
    assert_equal_or_bf16_tie(m, prompts, ds, ar, 24)
    if B == 1:
        one = D.decode_spec(m, A.make_draft_fn(m, a, h), prompts[0], 511, K, K, 24, NO_EOS)
        assert_equal_or_bf16_tie(m, prompts, [one], ar, 24)


load_tests = ut.load_tests_for(__name__)
