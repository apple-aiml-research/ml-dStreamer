#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The simdgroup-MMA skinny GEMM and the unified dispatcher built on it."""

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import decode_batch as DB
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.small_m_mma import MAX_ROWS, mma_matmul
from mlx_port.inference.tests._helpers import BF, NO_EOS, PROMPTS, ROW_SCHEDULES, assert_equal_or_bf16_tie, bf16_model, oracle_batch, rand_bf16


@ut.fixture(autouse=True)
def _enabled():
    G.set_enabled(True)
    yield
    G.set_enabled(True)


# ── numerics ─────────────────────────────────────────────────────────────────

@ut.mark.parametrize("M", [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64])   # ragged tile edges
@ut.mark.parametrize("K,N", [(8, 32), (256, 64), (2560, 1024), (9728, 128)])
def test_mma_matches_float32_reference(M, K, N):
    x, w = rand_bf16((M, K), 1), rand_bf16((N, K), 2)
    got = np.array(mma_matmul(x, w).astype(mx.float32))
    ref = np.array(x.astype(mx.float32)) @ np.array(w.astype(mx.float32)).T
    assert got.shape == (M, N)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2 * np.abs(ref).max())


@ut.mark.parametrize("K,N", [(256, 64), (2560, 256)])
def test_mma_row_result_is_independent_of_M(K, N):
    """The property the lossless-in-bf16 claim rests on, now for the MMA kernel: row m of an
    M-row call is BITWISE the row computed alone / in any other batch composition."""
    w, x = rand_bf16((N, K), 3), rand_bf16((64, K), 4)
    full = np.array(mma_matmul(x, w).astype(mx.float32))
    for M in (1, 2, 5, 8, 9, 16, 31, 33):
        assert np.array_equal(np.array(mma_matmul(x[:M], w).astype(mx.float32)), full[:M]), M
    for m in (0, 7, 8, 40, 63):
        assert np.array_equal(np.array(mma_matmul(x[m:m + 1], w).astype(mx.float32)), full[m:m + 1])
    # same row at a different position inside the batch
    perm = np.random.RandomState(0).permutation(64)
    shuffled = np.array(mma_matmul(x[mx.array(perm)], w).astype(mx.float32))
    assert np.array_equal(shuffled, full[perm])


def test_mma_input_validation():
    w = rand_bf16((32, 256), 0)
    with ut.raises(AssertionError):
        mma_matmul(rand_bf16((MAX_ROWS + 1, 256), 0), w)
    with ut.raises(AssertionError):
        mma_matmul(rand_bf16((2, 12), 0), rand_bf16((32, 12), 0))          # K % 8
    with ut.raises(AssertionError):
        mma_matmul(rand_bf16((2, 256), 0), rand_bf16((24, 256), 0))        # N % 32
    with ut.raises(AssertionError):
        mma_matmul(rand_bf16((2, 256), 0).astype(mx.float32), w)       # dtype


def test_mma_handles_non_finite_inputs_like_a_matmul():
    """Zero padding rows must not leak: a NaN in a real row stays in that row only."""
    x, w = rand_bf16((3, 256), 5), rand_bf16((32, 256), 6)
    x = x.astype(mx.float32)
    x[1, 0] = float("nan")
    out = np.array(mma_matmul(x.astype(BF), w).astype(mx.float32))
    assert np.isnan(out[1]).all() and np.isfinite(out[0]).all() and np.isfinite(out[2]).all()


# ── dispatcher ───────────────────────────────────────────────────────────────

def test_dispatcher_picks_mma_when_it_can_and_scalar_otherwise(monkeypatch):
    seen = []
    import mlx_port.inference.small_m_mma as MMA
    monkeypatch.setattr(MMA, "mma_matmul", lambda x, w: (seen.append("mma"), mx.zeros((x.shape[0], w.shape[0]), BF))[1])
    monkeypatch.setattr(G, "small_m_matmul", lambda x, w, cfg=None: (seen.append("scalar"), mx.zeros((x.shape[0], w.shape[0]), BF))[1])
    G.kernel_matmul(rand_bf16((4, 256), 0), rand_bf16((64, 256), 0))       # K%8, N%32  -> MMA
    G.kernel_matmul(rand_bf16((4, 256), 0), rand_bf16((12, 256), 0))       # N%32 !=0, K%256==0 -> scalar
    G.kernel_matmul(rand_bf16((MAX_ROWS + 1, 256), 0), rand_bf16((64, 256), 0))   # too many rows -> scalar
    assert seen == ["mma", "scalar", "scalar"]


def test_eligibility_covers_every_qwen3_4b_and_adapter_shape():
    shapes = [(2560, 4096), (2560, 1024), (4096, 2560), (2560, 9728), (9728, 2560),
              (2560, 151936), (2560, 3072), (2560, 512), (1024, 2560), (256, 2560)]
    assert all(G._mma_ok(K, N) for K, N in shapes)
    assert not G._eligible(300, 7, mx.bfloat16) and not G._eligible(256, 64, mx.float32)


# ── patched model: exactness at row counts the scalar kernel could not serve ─

def test_patched_head_limit_is_lower_than_linear_limit():
    m, _ = bf16_model(tied=True)
    G.patch_small_m(m, max_m=64, max_m_head=32)
    assert m.model.layers[0].self_attn.q_proj.max_m == 64
    assert m.model.embed_tokens.max_m == 32


@ut.mark.parametrize("B", [2, 3, 4])
def test_batched_decode_lossless_in_bf16_with_mma_rows_beyond_eight(B):
    """B*K = 8, 12, 16 verify rows, served by the MMA kernel: the streams match AR exactly in
    bf16."""
    m, a = bf16_model(seed=B)
    G.patch_small_m(m)
    G.patch_small_m(a)
    prompts, K = PROMPTS[:B], 4
    refs = DB.decode_ar_batch(m, prompts, 40 + 3 * K, NO_EOS)
    out = DB.decode_spec_batch(m, oracle_batch(refs, [len(p) for p in prompts], K, ROW_SCHEDULES["row_dependent"],
                                              vocab=512), prompts, 511, K, K, 40, NO_EOS)
    assert_equal_or_bf16_tie(m, prompts, out, refs, 40)
    real = DB.decode_spec_batch(m, DB.make_spec_fn_batch(m, a), prompts, 511, K, K, 24, NO_EOS)
    assert_equal_or_bf16_tie(m, prompts, real, DB.decode_ar_batch(m, prompts, 24, NO_EOS), 24)


def test_tie_criterion_rejects_a_real_divergence(monkeypatch):
    """The helper must not be a rubber stamp: a wrong token at a large logit gap fails."""
    m, _ = bf16_model(seed=1)
    prompts = [[5, 17, 3, 99]]
    ar = DB.decode_ar_batch(m, prompts, 12, NO_EOS)
    bad = [list(ar[0])]
    lg = np.array(m(mx.array([prompts[0] + ar[0][:4]]))[0, -1].astype(mx.float32))
    bad[0][4] = int(np.argsort(lg)[0])                       # the WORST token at that position
    with ut.raises(AssertionError):
        assert_equal_or_bf16_tie(m, prompts, bad, ar, 12)
    assert_equal_or_bf16_tie(m, prompts, ar, ar, 12)         # identical streams pass


load_tests = ut.load_tests_for(__name__)
