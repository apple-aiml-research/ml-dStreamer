#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""benchmark_rnn_head: records/prompt rendering, checkpoint resolution, the per-sample loop, the report,
and main() end to end on a tiny stand-in for mlx_lm.load."""

import json
import sys

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import arhead as A
from mlx_port.inference import benchmark_rnn_head as BR
from mlx_port.inference.benchmark import top2_gap_ulps
from mlx_port.inference import decode as D
from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, FakeTok, write_ckpt, write_prompts


@ut.fixture(autouse=True)
def _reset():
    G.set_enabled(True)
    G.set_backend("mma")
    yield
    G.set_enabled(True)
    G.set_backend("mma")


# ── records / rendering ──────────────────────────────────────────────────────


RECS = [{"prompt": "aa", "thinking": True, "source": "s1"}, {"prompt": "bb", "thinking": False},
        {"question": "cc", "thinking": True}, {"text": "dd"}]


def test_load_records_mode_filter_and_limit(tmp_path):
    p = write_prompts(tmp_path / "p.jsonl", RECS)
    assert len(BR.load_records(p)) == 4
    assert [r.get("prompt") or r.get("question") for r in BR.load_records(p, "thinking")] == ["aa", "cc"]
    assert len(BR.load_records(p, "nonthinking")) == 2                 # missing `thinking` == False
    assert len(BR.load_records(p, "all", limit=3)) == 3
    assert len(BR.load_records(p, "thinking", limit=1)) == 1


def test_render_uses_each_records_own_thinking_mode():
    tok = FakeTok()
    a = BR.render_record(tok, {"prompt": "x", "thinking": True})
    b = BR.render_record(tok, {"prompt": "x", "thinking": False})
    assert a != b and a[:len("<u>x</u>")] == b[:len("<u>x</u>")]
    assert BR.render_record(tok, {"question": "x"}) == b                # default non-thinking
    assert BR.render_record(tok, {"text": "xy"}, "plain") == tok.encode("xy")
    with ut.raises(AssertionError):
        BR.render_record(tok, {"nope": 1})


# ── checkpoint resolution ────────────────────────────────────────────────────

def test_resolve_converted_dir_is_used_as_is(tmp_path):
    (tmp_path / "mlx_config.json").write_text("{}")
    assert BR.resolve_mlx_dir(str(tmp_path)) == tmp_path


def test_resolve_raw_dir_converts_once(torch_model, torch_head, tmp_path, monkeypatch):
    d = write_ckpt(tmp_path, torch_model, torch_head)
    out = BR.resolve_mlx_dir(str(d))
    assert out == d / "mlx" and (out / "head.safetensors").exists() and (out / "mlx_config.json").exists()
    import mlx_port.inference.convert_arhead as C
    monkeypatch.setattr(C, "convert", lambda *a, **k: ut.fail("converted a second time"))
    assert BR.resolve_mlx_dir(str(d)) == out


# ── the per-sample loop ──────────────────────────────────────────────────────

def test_run_samples_fp32_is_exact_and_reports_consistent_numbers(mlx_pair, mlx_head):
    target, adapter = mlx_pair
    recs = [{"prompt": "hello", "source": "a"}, {"prompt": "world!", "thinking": True}]
    prompts = [BR.render_record(FakeTok(), r) for r in recs]
    rows, bd = BR.run_samples(target, A.make_draft_fn(target, adapter, mlx_head), prompts, recs,
                              T.MASK_ID, 4, 4, 20, NO_EOS, ds_backend="auto", breakdown=True)
    assert len(rows) == 2 and [r["kind"] for r in rows] == ["exact", "exact"]
    assert all(r["gen"] == 20 and r["wins"] > 0 and r["tie_gap_ulps"] is None for r in rows)
    assert rows[1]["think"] is True and rows[0]["src"] == "a"
    assert bd["windows"] == sum(r["wins"] for r in rows) and bd["verify_s"] > 0 and bd["adapter_s"] > 0
    assert all(r["speedup"] == ut.approx(r["ar_ms"] / r["ds_ms"]) for r in rows)
    assert G._STATE["backend"] == "mma" and G._STATE["enabled"]    # run used 'auto'; both restored


def test_ulp_gap_matches_the_definition(mlx_random):
    target, _ = mlx_random
    prompt = [5, 17, 3, 99]
    ar = D.decode_ar(target, prompt, 6, NO_EOS)
    lg = np.array(target(mx.array([prompt + ar[:2]]))[0, -1].astype(mx.float32))
    top2 = np.sort(lg)[-2:]
    ulp = 2.0 ** (np.floor(np.log2(abs(top2[1]))) - 7)
    gap, other = top2_gap_ulps(target, prompt, ar, 2, other_tok=int(np.argsort(lg)[-2]))
    assert gap == ut.approx((top2[1] - top2[0]) / ulp, rel=1e-5)
    assert other == ut.approx(gap, rel=1e-5)                    # the runner-up sits exactly `gap` below


def test_report_flags_a_defect_and_blesses_a_tie(capsys):
    base = {"i": 0, "src": "s", "think": False, "acc_len": 1.5, "kind": "diverge", "first_diff": 9,
            "gen": 50, "wins": 20, "ar_ms": 100.0, "ds_ms": 60.0, "speedup": 1.67}
    BR.report([{**base, "tie_gap_ulps": 1.0}], {"windows": 0}, 4, "bf16")
    out = capsys.readouterr().out
    assert "genuine ties" in out and "1.00ulp@9" in out and "NOT ties" not in out
    BR.report([{**base, "tie_gap_ulps": 37.5}], {"windows": 0}, 4, "bf16")
    assert "NOT ties" in capsys.readouterr().out


# ── main() end to end ────────────────────────────────────────────────────────

@ut.mark.parametrize("small_m", [False, True])
def test_main_end_to_end(torch_model, torch_head, mlx_pair, tmp_path, monkeypatch, capsys, small_m):
    target, _ = mlx_pair
    ckpt = write_ckpt(tmp_path, torch_model, torch_head)
    prompts = write_prompts(tmp_path / "p.jsonl", [
        {"prompt": "one two", "thinking": False, "source": "x"}, {"prompt": "three", "thinking": True},
        {"prompt": "four", "thinking": False}])
    import mlx_lm
    monkeypatch.setattr(mlx_lm, "load", lambda path: (target, FakeTok()))
    out_json = tmp_path / "out.json"
    argv = ["benchmark_rnn_head.py", "--ckpt-dir", str(ckpt), "--model", "ignored", "--prompts", prompts,
            "--mode", "nonthinking", "--limit", "2", "--max-new-tokens", "16", "--dtype", "fp32",
            "--breakdown", "--output", str(out_json)] + (["--small-m-gemv"] if small_m else [])
    monkeypatch.setattr(sys, "argv", argv)
    assert BR.main() == 0
    out = capsys.readouterr().out
    assert "2 prompts" in out and "PER-SAMPLE" in out and "AGGREGATE" in out
    assert "losslessness : 2/2 lossless" in out and "SPECULATION OVERHEAD" in out
    assert f"feedback={torch_head.feedback}" in out
    saved = json.loads(out_json.read_text())
    assert len(saved["rows"]) == 2 and all(r["kind"] == "exact" for r in saved["rows"])
    assert (ckpt / "mlx" / "head.safetensors").exists()


def test_stock_ar_baseline_takes_the_faster_ar_and_restores_the_kernels(mlx_pair, mlx_head, monkeypatch):
    """The speedup baseline is the faster of same-backend AR and stock-matmul AR. Fake timings make
    stock clearly faster, then check it is the one reported and the kernels are switched back on."""
    target, adapter = mlx_pair
    recs = [{"prompt": "hello"}]
    prompts = [BR.render_record(FakeTok(), recs[0])]
    real_ar = D.decode_ar
    seen = []

    def fake_ar(model, p, n, eos, collect=False, **kw):
        out, st = real_ar(model, p, n, eos, collect=True, **kw)
        seen.append(G._STATE["enabled"])
        st = dict(st, decode_s=0.001 if not G._STATE["enabled"] else 0.005)      # stock is 5x faster
        return (out, st) if collect else out

    monkeypatch.setattr(D, "decode_ar", fake_ar)
    rows, _ = BR.run_samples(target, A.make_draft_fn(target, adapter, mlx_head), prompts, recs, T.MASK_ID,
                             4, 4, 12, NO_EOS, ds_backend="mma", stock_ar_baseline=True)
    assert seen == [True, False]                         # reference run, then the stock-matmul run
    assert rows[0]["ar_ms"] == ut.approx(1.0)        # the faster of the two
    assert rows[0]["kind"] == "exact" and G._STATE["enabled"]


load_tests = ut.load_tests_for(__name__)
