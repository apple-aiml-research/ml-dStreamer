#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Quantizing changes which model is the target, not the algorithm: speculative decode on a quantized
target must equal greedy decode on the same quantized target."""

import mlx.core as mx
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import decode as D
from mlx_port.inference.tests import _tiny as T
from mlx_port.inference.tests._helpers import NO_EOS, PROMPT, SCHEDULES, oracle

GS = 32


def _quantized(bits, seed=3):
    target, adapter = T.build_mlx_random(seed=seed)
    D.quantize_target(target, bits, group_size=GS)
    return target, adapter


@ut.mark.parametrize("bits", [8, 4])
def test_quantize_replaces_layers_and_tied_head_still_works(bits):
    target, _ = _quantized(bits)
    assert type(target.model.layers[0].self_attn.q_proj).__name__ == "QuantizedLinear"
    h = mx.random.normal((1, 2, T.HIDDEN))
    assert D.head(target, h).shape == (1, 2, T.VOCAB)
    target.args.tie_word_embeddings = True
    try:
        target.lm_head = None
        assert D.head(target, h).shape == (1, 2, T.VOCAB)
    finally:
        target.args.tie_word_embeddings = False


@ut.mark.parametrize("bits", [8, 4])
@ut.mark.parametrize("name", ["all_right", "cycling", "all_wrong"])
def test_lossless_on_quantized_target(bits, name):
    target, _ = _quantized(bits)
    K = 4
    ref = D.decode_ar(target, PROMPT, 36, NO_EOS)
    out = D.decode_spec(target, oracle(ref, len(PROMPT), K, K, SCHEDULES[name]), PROMPT,
                      T.MASK_ID, K, K, 32, NO_EOS)
    assert out == ref[:32]


@ut.mark.parametrize("bits", [8, 4])
def test_real_adapter_path_lossless_on_quantized_target(bits):
    target, adapter = _quantized(bits, seed=5)
    ref = D.decode_ar(target, PROMPT, 32, NO_EOS)
    out = D.decode_spec(target, D.make_spec_fn(target, adapter), PROMPT, T.MASK_ID, 4, 4, 32, NO_EOS)
    assert out == ref


def test_quantization_is_in_place():
    target, _ = T.build_mlx_random(seed=9)
    assert D.quantize_target(target, 8, group_size=GS) is target


load_tests = ut.load_tests_for(__name__)
