#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Target-side tests: the MLX Qwen3 matches the torch stack it replaces, prefill chunking is
transparent, and trim() leaves the cache exactly as if the rejected tokens were never run."""

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut
from mlx_lm.models.cache import make_prompt_cache

from mlx_port.inference import decode as D
from mlx_port.inference.tests import _tiny as T

PROMPT = [5, 17, 3, 99, 42, 8, 8, 61, 200, 14, 7]


def _close(a, b, atol=1e-4):
    np.testing.assert_allclose(np.array(a), np.array(b), atol=atol, rtol=1e-3)


def test_target_logits_match_torch(torch_model, mlx_pair):
    import torch
    target, _ = mlx_pair
    ids = torch.tensor([PROMPT])
    with torch.no_grad():
        ref = torch_model(input_ids=ids, use_cache=False).logits.numpy()
    got = target(mx.array([PROMPT]))
    _close(got, ref)


def test_head_handles_tied_and_untied(mlx_random):
    target, _ = mlx_random
    h = mx.random.normal((1, 3, T.HIDDEN))
    untied = D.head(target, h)
    assert untied.shape == (1, 3, T.VOCAB)
    # tied: logits must come from the embedding matrix
    target.args.tie_word_embeddings = True
    try:
        tied = D.head(target, h)
        _close(tied, h @ target.model.embed_tokens.weight.T, atol=1e-5)
    finally:
        target.args.tie_word_embeddings = False


@ut.mark.parametrize("chunk", [1, 3, 4, 11, 100])
def test_prefill_chunking_is_transparent(mlx_random, chunk):
    target, _ = mlx_random
    ref = D.prefill(target, make_prompt_cache(target), PROMPT, chunk=1000)
    c = make_prompt_cache(target)
    got = D.prefill(target, c, PROMPT, chunk=chunk)
    _close(got, ref, atol=1e-4)
    assert c[0].offset == len(PROMPT)


def test_kv_views_hide_stale_slots(mlx_random):
    target, _ = mlx_random
    c = make_prompt_cache(target)
    D.prefill(target, c, PROMPT)
    for layer in c:
        layer.trim(3)
    views = D.kv_views(c)
    assert views[0][0].shape[2] == len(PROMPT) - 3 == c[0].offset
    assert len(views) == T.LAYERS


@ut.mark.parametrize("n", [1, 2, 3, 4])
def test_trim_equals_never_having_run_the_rejected_tokens(mlx_random, n):
    """verify K draft tokens, accept n, trim K-n  ==  prefill(prompt + draft[:n]) -- both the
    cache contents and the logits of the NEXT forward."""
    target, _ = mlx_random
    K = 4
    draft = [31, 77, 5, 140]
    a = make_prompt_cache(target)
    D.prefill(target, a, PROMPT)
    target(mx.array([draft]), cache=a)
    for c in a:
        c.trim(K - n)

    b = make_prompt_cache(target)
    D.prefill(target, b, PROMPT + draft[:n])

    assert a[0].offset == b[0].offset == len(PROMPT) + n
    for (ka, va), (kb, vb) in zip(D.kv_views(a), D.kv_views(b)):
        _close(ka, kb, atol=1e-4)
        _close(va, vb, atol=1e-4)
    nxt = mx.array([[9]])
    _close(target(nxt, cache=a), target(nxt, cache=b), atol=1e-4)


def test_mask_token_id_fallback(mlx_random):
    target, _ = mlx_random

    class Tok:
        unk_token_id = 0
        def __init__(self, m): self.m = m
        def convert_tokens_to_ids(self, t): return self.m

    assert D.mask_token_id_for(Tok(151000), target) == 151000
    assert D.mask_token_id_for(Tok(None), target) == T.VOCAB - 1       # no [MASK] -> last row
    assert D.mask_token_id_for(Tok(0), target) == T.VOCAB - 1          # unk -> last row


load_tests = ut.load_tests_for(__name__)
