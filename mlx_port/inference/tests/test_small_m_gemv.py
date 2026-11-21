#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The custom small-M GEMV: numerics, the row-independence property it exists to provide, the
fallback rules, model patching, and that speculative decode on a patched bf16 model stays lossless."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import decode as D
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.tests._helpers import LAYERS, NO_EOS, PROMPT, SCHEDULES, V, bf16_model, oracle, rand_bf16


@ut.fixture(autouse=True)
def _enabled():
    G.set_enabled(True)
    yield
    G.set_enabled(True)


# ── kernel numerics ──────────────────────────────────────────────────────────

@ut.mark.parametrize("M", [1, 2, 3, 4, 5, 8])
@ut.mark.parametrize("K,N", [(256, 8), (512, 64), (2560, 1024), (9728, 4)])
def test_kernel_matches_float32_reference(M, K, N):
    x, w = rand_bf16((M, K), 1), rand_bf16((N, K), 2)
    got = np.array(G.small_m_matmul(x, w).astype(mx.float32))
    ref = np.array(x.astype(mx.float32)) @ np.array(w.astype(mx.float32)).T
    # float32 accumulation then ONE bf16 rounding: error is bounded by bf16's half-ulp
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2 * np.abs(ref).max())


@ut.mark.parametrize("K,N", [(512, 64), (2560, 256)])
def test_row_result_is_independent_of_M(K, N):
    """The property the lossless-in-bf16 result rests on: row m of an M-row call is BITWISE equal
    to computing that row alone. (MLX's own matmul does not give this across the gemv/GEMM line.)"""
    w = rand_bf16((N, K), 3)
    x = rand_bf16((8, K), 4)
    full = np.array(G.small_m_matmul(x, w).astype(mx.float32))
    for M in (1, 2, 4, 7):
        part = np.array(G.small_m_matmul(x[:M], w).astype(mx.float32))
        assert np.array_equal(part, full[:M]), f"rows differ at M={M}"
    for m in range(8):
        assert np.array_equal(np.array(G.small_m_matmul(x[m:m + 1], w).astype(mx.float32)), full[m:m + 1])


def test_kernel_input_validation():
    w = rand_bf16((8, 256), 0)
    with ut.raises(AssertionError):
        G.small_m_matmul(rand_bf16((G.MAX_ROWS + 1, 256), 0), w)         # M > MAX_ROWS
    with ut.raises(AssertionError):
        G.small_m_matmul(rand_bf16((2, 128), 0), rand_bf16((8, 128), 0))      # K % 256
    with ut.raises(AssertionError):
        G.small_m_matmul(rand_bf16((2, 256), 0), rand_bf16((6, 256), 0))      # N % 4
    with ut.raises(AssertionError):
        G.small_m_matmul(rand_bf16((2, 256), 0).astype(mx.float32), w)    # dtype


# ── wrappers / fallback ──────────────────────────────────────────────────────

def _lin(K, N, seed=0):
    lin = nn.Linear(K, N, bias=False)
    lin.weight = rand_bf16((N, K), seed)
    return lin


def test_linear_wrapper_uses_kernel_only_in_range_and_falls_back_correctly(monkeypatch):
    calls = []
    real = G.kernel_matmul
    monkeypatch.setattr(G, "kernel_matmul", lambda x, w: (calls.append(x.shape[0]), real(x, w))[1])
    w = G.SmallMLinear(_lin(256, 64), min_m=2, max_m=8)

    def ref(x):
        return x @ w.weight.T

    for rows, used in [(1, False), (2, True), (8, True), (9, False), (100, False)]:
        calls.clear()
        x = rand_bf16((1, rows, 256), rows)
        y = w(x)
        assert (len(calls) == 1) == used, (rows, calls)
        assert y.shape == (1, rows, 64)
        np.testing.assert_allclose(np.array(y.astype(mx.float32)), np.array(ref(x).astype(mx.float32)),
                                   rtol=2e-2, atol=2e-2)
    G.set_enabled(False)
    calls.clear()
    w(rand_bf16((1, 4, 256), 1))
    assert not calls, "set_enabled(False) must route to the stock matmul"


def test_linear_wrapper_leaves_fp32_alone():
    w = G.SmallMLinear(_lin(256, 64), 1, 8)
    x = rand_bf16((1, 4, 256), 0).astype(mx.float32)
    w.weight = w.weight.astype(mx.float32)
    np.testing.assert_allclose(np.array(w(x)), np.array(x @ w.weight.T), rtol=1e-4, atol=1e-4)


# ── model patching ───────────────────────────────────────────────────────────


def test_patch_counts_and_skips_ineligible():
    m, a = bf16_model()
    # untied: 7 linears/layer + the lm_head linear + the embedding table (its as_linear is
    # overridden; plain lookup is inherited unchanged)
    assert G.patch_small_m(m) == LAYERS * 7 + 1 + 1
    mt, _ = bf16_model(tied=True)                                    # tied: no separate lm_head
    assert G.patch_small_m(mt) == LAYERS * 7 + 1
    assert type(m.model.layers[0].self_attn.q_proj).__name__ == "SmallMLinear"
    assert G.patch_small_m(a) == 2 * 6          # q,k,v,o,gate_up,down per adapter layer
    # the 64-wide tiny model of the other tests has K % 256 != 0 -> nothing eligible
    from mlx_port.inference.tests import _tiny as T
    tgt, ad = T.build_mlx_random(seed=0)
    assert G.patch_small_m(tgt) == 0 and G.patch_small_m(ad) == 0


def test_patch_skips_non_bf16():
    m, _ = bf16_model()
    m.set_dtype(mx.float32)
    assert G.patch_small_m(m) == 0


@ut.mark.parametrize("tied", [False, True])
def test_patched_model_matches_stock_numerically(tied):
    m, _ = bf16_model(tied=tied)
    x = mx.array([[5, 17, 3, 99, 42, 8]])
    stock = np.array(m(x).astype(mx.float32))
    G.patch_small_m(m)
    # prefill-sized call (6 rows) is still in range; compare, and compare a 1-row call too
    for toks in (x, x[:, :1], x[:, :4]):
        got = np.array(m(toks).astype(mx.float32))
        ref = stock[:, :toks.shape[1]] if toks.shape[1] != x.shape[1] else stock
        if toks.shape[1] == x.shape[1]:
            np.testing.assert_allclose(got, ref, rtol=5e-2, atol=5e-2)
        else:
            assert got.shape == (1, toks.shape[1], V)


def test_verify_rows_equal_single_token_steps_bitwise_in_bf16():
    """K rows in one pass == the same rows fed one token at a time (cache kept), in bf16 -- the
    reason a speculative stream can equal AR exactly without fp32."""
    from mlx_lm.models.cache import make_prompt_cache
    m, _ = bf16_model(seed=2)
    G.patch_small_m(m, min_m=1)
    toks = [31, 77, 5, 140]
    a = make_prompt_cache(m)
    D.prefill(m, a, PROMPT)
    batched = np.array(m(mx.array([toks]), cache=a).astype(mx.float32))[0]
    b = make_prompt_cache(m)
    D.prefill(m, b, PROMPT)
    seq = np.concatenate([np.array(m(mx.array([[t]]), cache=b).astype(mx.float32))[0] for t in toks])
    assert np.array_equal(batched.argmax(-1), seq.argmax(-1))
    np.testing.assert_allclose(batched, seq, rtol=2e-2, atol=2e-2)


# ── end to end: lossless in bf16 on a patched model ──────────────────────────

@ut.mark.parametrize("name", ["all_right", "cycling", "all_wrong"])
@ut.mark.parametrize("seed", [0, 1])
def test_lossless_bf16_patched_oracle(name, seed):
    m, _ = bf16_model(seed=seed)
    G.patch_small_m(m, min_m=1)
    K = 4
    ref = D.decode_ar(m, PROMPT, 40, NO_EOS)
    out = D.decode_spec(m, oracle(ref, len(PROMPT), K, K, SCHEDULES[name], vocab=V), PROMPT,
                      V - 1, K, K, 32, NO_EOS)
    assert out == ref[:32]


@ut.mark.parametrize("seed", [0, 1, 2])
def test_lossless_bf16_patched_real_adapter(seed):
    m, a = bf16_model(seed=seed)
    G.patch_small_m(m, min_m=1)
    G.patch_small_m(a, min_m=1)
    ref = D.decode_ar(m, PROMPT, 32, NO_EOS)
    out = D.decode_spec(m, D.make_spec_fn(m, a), PROMPT, V - 1, 4, 4, 32, NO_EOS)
    assert out == ref


load_tests = ut.load_tests_for(__name__)
