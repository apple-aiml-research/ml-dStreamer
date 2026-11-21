#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Fixtures. torch-dependent ones skip cleanly when the torch reference is unavailable, so the
MLX-only tests still run on a machine without it."""

from mlx_port.inference.tests import _unit as ut

from mlx_port.inference.tests import _tiny


@ut.fixture(scope="session")
def torch_model():
    ut.importorskip("torch")
    try:
        return _tiny.build_torch(seed=0)
    except Exception as e:          # e.g. transformers != 4.51 (HARD requirement of the torch ref)
        ut.skip(f"torch DiffSpecQwen3 reference unavailable: {e!r}")


@ut.fixture(scope="session")
def mlx_pair(torch_model):
    """(target, adapter) in MLX with the torch model's exact weights."""
    return _tiny.build_mlx_from_torch(torch_model)


@ut.fixture(scope="session")
def mlx_random():
    """(target, adapter) in MLX, random weights, no torch."""
    return _tiny.build_mlx_random(seed=1)


@ut.fixture(scope="session", params=["token", "feature"])
def torch_head(request, torch_model):
    try:
        return _tiny.build_torch_head(torch_model, feedback=request.param)
    except ImportError as e:        # the torch GRU head lives outside mlx_port
        ut.skip(f"torch GRU head reference unavailable: {e}")


@ut.fixture(scope="session")
def mlx_head(torch_head):
    return _tiny.build_mlx_head(torch_head)
