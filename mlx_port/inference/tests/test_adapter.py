#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Adapter unit tests: config/depth-map rules, numerical parity with the torch layer and stack,
strict checkpoint binding, safetensors round-trip, and the torch->MLX converter."""

import json

import mlx.core as mx
import numpy as np
from mlx_port.inference.tests import _unit as ut

from mlx_port.inference import adapter as A
from mlx_port.inference.tests import _tiny as T


def _close(a, b, atol=2e-4):
    a, b = np.array(a), np.array(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    np.testing.assert_allclose(a, b, atol=atol, rtol=1e-3)


# ── config / depth map ───────────────────────────────────────────────────────

@ut.mark.parametrize("n_ad,n_t,expect", [
    (8, 36, [0, 4, 8, 12, 16, 20, 24, 28]),      # the shipped adapter on Qwen3-4B
    (4, 36, [0, 9, 18, 27]),
    (3, 10, [0, 3, 6]),
    (0, 36, []),
])
def test_default_depth_map(n_ad, n_t, expect):
    assert A.default_depth_map(n_ad, n_t) == expect


def test_depth_map_matches_torch(torch_model):
    from inference.dstreamer.modeling import default_depth_map
    for n_ad, n_t in [(8, 36), (4, 36), (3, 10), (5, 7)]:
        assert A.default_depth_map(n_ad, n_t) == default_depth_map(n_ad, n_t)


def test_from_target_copies_target_geometry():
    cfg = T.adapter_cfg()
    a = T.mlx_args()
    assert (cfg.hidden_size, cfg.kv_heads, cfg.head_dim, cfg.n_target_layers) == (
        a.hidden_size, a.num_key_value_heads, a.head_dim, a.num_hidden_layers)
    assert cfg.rope_theta == a.rope_theta and cfg.rms_norm_eps == a.rms_norm_eps


def test_bad_depth_map_rejected():
    with ut.raises(AssertionError):
        A.AdapterStack(A.AdapterConfig(n_layers=2, depth_map=[0, 99], n_target_layers=36))
    with ut.raises(AssertionError):
        A.AdapterStack(A.AdapterConfig(n_layers=3, depth_map=[0, 1], n_target_layers=36))


def test_q_heads_must_group_kv_heads():
    cfg = A.AdapterConfig(q_heads=6, kv_heads=4)
    with ut.raises(AssertionError):
        A.AdapterLayer(cfg, 0)


# ── numerical parity with torch ──────────────────────────────────────────────

def _rand_kv(L, seed):
    r = np.random.RandomState(seed)
    return (r.randn(1, T.KV_HEADS, L, T.HEAD_DIM).astype(np.float32),
            r.randn(1, T.KV_HEADS, L, T.HEAD_DIM).astype(np.float32))


@ut.mark.parametrize("L,S", [(5, 4), (17, 4), (1, 4), (33, 8)])
def test_layer_matches_torch(torch_model, mlx_pair, L, S):
    import torch
    _, adapter = mlx_pair
    tl, ml = torch_model.model.adapter_layers[1], adapter.layers[1]
    r = np.random.RandomState(L * 100 + S)
    h = r.randn(1, S, T.HIDDEN).astype(np.float32)
    k, v = _rand_kv(L, L)

    pos = torch.arange(L, L + S)[None]
    pe = torch_model.model.rotary_emb(torch.from_numpy(h), pos)
    with torch.no_grad():
        ref = tl(torch.from_numpy(h), torch.from_numpy(k), torch.from_numpy(v),
                 torch.zeros(1, 1, S, L + S), pe)
    got = ml(mx.array(h), mx.array(k), mx.array(v), offset=L)
    _close(got, ref.numpy())


@ut.mark.parametrize("L", [4, 19])
def test_stack_matches_torch(torch_model, mlx_pair, L):
    """Full 4-layer stack incl. adapter_norm, each layer reading a DIFFERENT target depth."""
    import torch
    target, adapter = mlx_pair
    S = 4
    kvs = [_rand_kv(L, 1000 + li) for li in range(T.LAYERS)]

    class FakeCache:
        key_cache = [torch.from_numpy(k) for k, _ in kvs]
        value_cache = [torch.from_numpy(v) for _, v in kvs]

    ids = torch.tensor([[3, 7, T.MASK_ID, T.MASK_ID]])
    pos = torch.arange(L, L + S)[None]
    with torch.no_grad():
        ref = torch_model.model._run_adapter(ids, pos, torch.zeros(1, 1, S, L + S), FakeCache)
    h = target.model.embed_tokens(mx.array(ids.numpy()))
    got = adapter(h, [(mx.array(k), mx.array(v)) for k, v in kvs], offset=L)
    _close(got, ref.numpy())


def test_layers_read_the_depth_map_levels(mlx_pair):
    """Perturbing a target layer the adapter does NOT read must not change the output; one it
    DOES read must."""
    target, adapter = mlx_pair
    assert adapter.depth_map == [0, 2, 4, 6]
    L = 6
    kvs = [tuple(map(mx.array, _rand_kv(L, 50 + li))) for li in range(T.LAYERS)]
    h = target.model.embed_tokens(mx.array([[1, 2, 3, 4]]))
    base = np.array(adapter(h, kvs, offset=L))

    def with_layer(li):
        k2 = list(kvs)
        k2[li] = (kvs[li][0] + 1.0, kvs[li][1] + 1.0)
        return np.array(adapter(h, k2, offset=L))

    assert np.allclose(with_layer(1), base) and np.allclose(with_layer(7), base)   # not read
    assert not np.allclose(with_layer(0), base) and not np.allclose(with_layer(6), base)  # read


# ── checkpoint binding / I/O ─────────────────────────────────────────────────

def test_key_mapping():
    assert A._to_local_name("model.adapter_layers.3.q_proj.weight") == "layers.3.q_proj.weight"
    assert A._to_local_name("model.adapter_norm.weight") == "norm.weight"
    with ut.raises(KeyError):
        A._to_local_name("model.layers.0.self_attn.q_proj.weight")


def test_load_is_strict_on_wrong_architecture(torch_model):
    sd = T.torch_adapter_sd(torch_model)                       # 4-layer checkpoint
    wrong = A.AdapterStack(A.AdapterConfig.from_target(T.mlx_args(), n_layers=2,
                                                       q_heads=T.ADAPTER_Q_HEADS,
                                                       mlp_rank=T.ADAPTER_RANK))
    with ut.raises(Exception):
        A.load_adapter_weights(wrong, sd)
    wrong_rank = A.AdapterStack(A.AdapterConfig.from_target(T.mlx_args(), n_layers=T.N_ADAPTER,
                                                            q_heads=T.ADAPTER_Q_HEADS, mlp_rank=64))
    with ut.raises(Exception):
        A.load_adapter_weights(wrong_rank, sd)


def test_safetensors_roundtrip(torch_model, mlx_pair, tmp_path):
    _, adapter = mlx_pair
    p = str(tmp_path / "adapter.safetensors")
    mx.save_safetensors(p, T.torch_adapter_sd(torch_model))
    loaded = A.load_adapter(p, T.adapter_cfg())
    L = 5
    kvs = [tuple(map(mx.array, _rand_kv(L, 7 + li))) for li in range(T.LAYERS)]
    h = mx.array(np.random.RandomState(0).randn(1, 4, T.HIDDEN).astype(np.float32))
    _close(loaded(h, kvs, offset=L), adapter(h, kvs, offset=L), atol=1e-6)


def test_load_casts_dtype(torch_model):
    ad = A.AdapterStack(T.adapter_cfg())
    A.load_adapter_weights(ad, T.torch_adapter_sd(torch_model), dtype=mx.bfloat16)
    assert ad.layers[0].q_proj.weight.dtype == mx.bfloat16
    assert ad.norm.weight.dtype == mx.bfloat16


def test_convert_adapter_end_to_end(torch_model, tmp_path):
    """adapter.pt (the real checkpoint layout: {step, adapter, config}) -> safetensors+json
    -> a working stack, with the architecture read back from the saved config."""
    import torch
    from mlx_port.inference.convert_adapter import convert

    sd = {k: v for k, v in torch_model.state_dict().items()
          if ".adapter_layers." in k or k.startswith("model.adapter_norm")}
    ckpt = tmp_path / "adapter.pt"
    torch.save({"step": 123, "adapter": sd,
                "config": {"n_adapter_layers": T.N_ADAPTER, "adapter_q_heads": T.ADAPTER_Q_HEADS,
                           "adapter_mlp_rank": T.ADAPTER_RANK, "adapter_depth_map": None,
                           "window_size": 4, "n_mask": 4}}, ckpt)
    out = tmp_path / "conv"
    cfg = convert(str(ckpt), str(out))
    assert cfg["n_layers"] == T.N_ADAPTER and cfg["step"] == 123 and cfg["window_size"] == 4
    saved = json.loads((out / "adapter_config.json").read_text())
    assert saved["mlp_rank"] == T.ADAPTER_RANK
    ad = A.load_adapter(str(out / "adapter.safetensors"),
                        A.AdapterConfig.from_target(T.mlx_args(), n_layers=saved["n_layers"],
                                                    q_heads=saved["q_heads"],
                                                    mlp_rank=saved["mlp_rank"]))
    assert len(ad.layers) == T.N_ADAPTER


def test_convert_infers_architecture_when_config_missing(torch_model, tmp_path):
    import torch
    from mlx_port.inference.convert_adapter import convert
    sd = {k: v for k, v in torch_model.state_dict().items()
          if ".adapter_layers." in k or k.startswith("model.adapter_norm")}
    ckpt = tmp_path / "bare.pt"
    torch.save(sd, ckpt)                                       # bare state dict, no config
    cfg = convert(str(ckpt), str(tmp_path / "o"))
    assert (cfg["n_layers"], cfg["q_heads"], cfg["mlp_rank"]) == (
        T.N_ADAPTER, T.ADAPTER_Q_HEADS, T.ADAPTER_RANK)


def test_convert_rejects_non_adapter_tensors(torch_model, tmp_path):
    import torch
    from mlx_port.inference.convert_adapter import convert
    ckpt = tmp_path / "full.pt"
    torch.save({"adapter": dict(torch_model.state_dict())}, ckpt)   # includes the target
    with ut.raises(AssertionError):
        convert(str(ckpt), str(tmp_path / "o"))


load_tests = ut.load_tests_for(__name__)
