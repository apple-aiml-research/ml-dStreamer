#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""benchmark_batch's core, the tie report, and the 'auto' kernel policy."""

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import benchmark_batch as BB
from mlx_port.inference import decode_batch as DB
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.tests._helpers import NO_EOS, PROMPTS, assert_equal_or_bf16_tie, bf16_model, rand_bf16


@ut.fixture(autouse=True)
def _reset():
    G.set_enabled(True)
    G.set_backend("mma")
    yield
    G.set_enabled(True)
    G.set_backend("mma")


# ── 'auto' policy ────────────────────────────────────────────────────────────

def test_auto_backend_routes_by_row_count(monkeypatch):
    import mlx_port.inference.small_m_mma as MMA
    seen = []
    monkeypatch.setattr(MMA, "mma_matmul", lambda x, w: (seen.append(("mma", x.shape[0])), mx.zeros((x.shape[0], w.shape[0]), mx.bfloat16))[1])
    monkeypatch.setattr(G, "small_m_matmul", lambda x, w, cfg=None: (seen.append(("scalar", x.shape[0])), mx.zeros((x.shape[0], w.shape[0]), mx.bfloat16))[1])
    w = rand_bf16((64, 256), 0)
    G.set_backend("auto")
    for rows in (1, 8, 9, 16):
        G.kernel_matmul(rand_bf16((rows, 256), rows), w)
    assert seen == [("scalar", 1), ("scalar", 8), ("mma", 9), ("mma", 16)]
    seen.clear()
    G.set_backend("mma")
    G.kernel_matmul(rand_bf16((1, 256), 0), w)
    G.set_backend("scalar")
    G.kernel_matmul(rand_bf16((16, 256), 0), w)
    assert seen == [("mma", 1), ("scalar", 16)]


def test_auto_falls_back_to_mma_when_scalar_cannot_tile(monkeypatch):
    import mlx_port.inference.small_m_mma as MMA
    seen = []
    monkeypatch.setattr(MMA, "mma_matmul", lambda x, w: (seen.append("mma"), mx.zeros((x.shape[0], w.shape[0]), mx.bfloat16))[1])
    G.set_backend("auto")
    G.kernel_matmul(rand_bf16((2, 104), 0), rand_bf16((32, 104), 0))     # K % 256 != 0 -> scalar impossible
    assert seen == ["mma"]


def test_invalid_backend_rejected():
    with ut.raises(AssertionError):
        G.set_backend("fast")


def test_every_backend_computes_the_same_matmul():
    x, w = rand_bf16((6, 512), 1), rand_bf16((64, 512), 2)
    ref = np.array(x.astype(mx.float32)) @ np.array(w.astype(mx.float32)).T
    for be in ("mma", "scalar", "auto"):
        G.set_backend(be)
        got = np.array(G.kernel_matmul(x, w).astype(mx.float32))
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-2 * np.abs(ref).max())


# ── tie report ───────────────────────────────────────────────────────────────

def test_tie_report_is_empty_for_identical_streams_and_measures_gap_otherwise():
    m, _ = bf16_model(seed=1)
    prompts = [[5, 17, 3, 99], [7, 31, 2]]
    ar = DB.decode_ar_batch(m, prompts, 10, NO_EOS)
    assert BB._tie_report(m, prompts, ar, ar) == []

    bad = [list(a) for a in ar]
    lg = np.array(m(mx.array([prompts[0] + ar[0][:3]]))[0, -1].astype(mx.float32))
    order = np.argsort(lg)[::-1]
    bad[0][3] = int(order[1])                                  # SECOND-best token
    rep = BB._tie_report(m, prompts, bad, ar)
    assert len(rep) == 1 and rep[0]["at"] == 3
    top = float(lg[order[0]])
    ulp = 2.0 ** (np.floor(np.log2(abs(top))) - 7)
    assert rep[0]["gap_ulps"] == ut.approx((top - float(lg[order[1]])) / ulp, rel=1e-5)
    assert rep[0]["ds_tok_gap_ulps"] == ut.approx(rep[0]["gap_ulps"], rel=1e-5)
    assert rep[0]["gap_ulps"] > 0


# ── bench_batches ────────────────────────────────────────────────────────────

@ut.mark.parametrize("ds_backend", ["mma", "auto"])
def test_bench_batches_reports_consistent_numbers(ds_backend):
    m, a = bf16_model(seed=2)
    G.patch_small_m(m)
    G.patch_small_m(a)
    spec = DB.make_spec_fn_batch(m, a)
    prompts = PROMPTS + [[3, 9, 27]]
    s = BB.bench_batches(m, spec, prompts, 2, 511, 4, 4, 16, NO_EOS,
                         ar_backends=("mma", "scalar", "stock"), ds_backend=ds_backend)
    assert s["B"] == 2 and s["n_prompts"] == 5
    assert s["exact"] + s["diverge"] + s["prefix"] == 5
    assert set(s["ar_backend_tok_s"]) >= {"mma", "scalar", "stock", ds_backend}
    # the baseline is the FASTEST AR variant, never slower than the dStreamer-backend AR
    assert s["ar_best_tok_s"] >= s["ar_backend_tok_s"][ds_backend] - 1e-6
    assert s["ar_best_tok_s"] == ut.approx(max(s["ar_backend_tok_s"].values()))
    assert s["speedup_vs_best_ar"] == ut.approx(s["ds_tok_s"] / s["ar_best_tok_s"])
    assert all(t["gap_ulps"] >= 0 for t in s["ties"])
    # backend state is restored for whoever runs next
    assert G._STATE["backend"] == ds_backend and G._STATE["enabled"]


def test_bf16_streams_from_the_bench_path_satisfy_the_tie_criterion():
    """What benchmark_batch reports as `diverge` must be real ties, by the same ulp rule as the
    unit tests (so a defect cannot hide behind the word 'diverge')."""
    m, a = bf16_model(seed=3)
    G.patch_small_m(m)
    G.patch_small_m(a)
    G.set_backend("auto")
    prompts = PROMPTS[:3]
    ar = DB.decode_ar_batch(m, prompts, 24, NO_EOS)
    ds = DB.decode_spec_batch(m, DB.make_spec_fn_batch(m, a), prompts, 511, 4, 4, 24, NO_EOS)
    assert_equal_or_bf16_tie(m, prompts, ds, ar, 24)


load_tests = ut.load_tests_for(__name__)
