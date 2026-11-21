#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""benchmark.py's core + prompt rendering, on the tiny model (the CLI itself needs real weights)."""

import json

from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import benchmark as B
from mlx_port.inference import decode as D
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, SCHEDULES, oracle

PROMPTS = [[5, 17, 3, 99], [42, 8, 61, 200, 14, 7], [1, 2, 3]]


def test_bench_reports_exact_streams_and_consistent_totals(mlx_random):
    target, adapter = mlx_random
    rows, s = B.bench_prompts(target, D.make_spec_fn(target, adapter), PROMPTS, T.MASK_ID,
                              4, 4, 20, NO_EOS)
    assert len(rows) == 3 and s["n_prompts"] == 3
    assert s["exact"] == 3 and s["diverge"] == 0 and s["prefix"] == 0
    assert sum(s["n_emit_hist"]) == sum(r["n_windows"] for r in rows)
    assert s["ar_tok_s"] > 0 and s["ds_tok_s"] > 0 and s["speedup"] > 0
    assert all(r["ar_tokens"] == r["ds_tokens"] == 20 for r in rows)


def test_bench_acceptance_matches_the_oracle(mlx_random):
    """With a perfect proposer the reported acc_len must approach K-1 -- the metric's
    definition (accepted drafts per window, not /gamma) is pinned here."""
    target, _ = mlx_random
    K = 4
    ref = D.decode_ar(target, PROMPTS[0], 60, NO_EOS)
    rows, s = B.bench_prompts(target, oracle(ref, len(PROMPTS[0]), K, K, SCHEDULES["all_right"]),
                              PROMPTS[:1], T.MASK_ID, K, K, 40, NO_EOS, warmup=False)
    assert rows[0]["verdict"] == "exact"
    assert s["mean_accept_len"] > 2.4 and s["mean_accept_len"] <= K - 1
    assert s["tokens_per_window"] == ut.approx(s["mean_accept_len"] + 1, rel=0.15)


def test_bench_flags_a_diverging_stream(mlx_random):
    """A broken proposer path that corrupted the output would be reported, not hidden."""
    target, _ = mlx_random
    good = D.decode_ar(target, PROMPTS[0], 12, NO_EOS)
    bad = list(good)
    bad[5] = (bad[5] + 1) % T.VOCAB
    assert D.compare_streams(bad, good) == ("diverge", 5)


def test_render_prompts_uses_enable_thinking():
    calls = []

    class Tok:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
            calls.append(enable_thinking)
            return f"<u>{msgs[0]['content']}</u>{'<think>' if enable_thinking else '<e/>'}"
        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            return [ord(c) for c in text]

    a = B.render_prompts(Tok(), ["hi"], thinking=True)
    b = B.render_prompts(Tok(), ["hi"], thinking=False)
    assert calls == [True, False] and a != b


def test_load_questions(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in
                           [{"prompt": "a"}, {"text": "b"}, {"question": "c"}, {"prompt": "d"}]) + "\n\n")
    assert B.load_questions(str(p), 3) == ["a", "b", "c"]
    p.write_text(json.dumps({"nope": 1}) + "\n")
    with ut.raises(AssertionError):
        B.load_questions(str(p), 1)


load_tests = ut.load_tests_for(__name__)
