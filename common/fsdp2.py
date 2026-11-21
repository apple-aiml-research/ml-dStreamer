#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""FSDP2 model parallelism: device mesh setup, layer wrapping, parameter sync.

A small standalone library (no config framework) used by training/rlvr/train_rlvr.py.
"""

import os
from datetime import timedelta
from fnmatch import fnmatch
from itertools import chain
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor


def init_distributed() -> int:
    """Initialize NCCL process group. Returns local rank.

    Expects LOCAL_RANK env var to be set by torchrun.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        timeout=timedelta(hours=10),
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    # Post-hoc patch default PG _timeout — the timeout= arg to init_process_group
    # does not always propagate to the internal _timeout attribute used by the
    # NCCL watchdog in all PyTorch versions.
    try:
        _long = timedelta(hours=10)
        default_pg = dist.GroupMember.WORLD
        if default_pg is not None and hasattr(default_pg, "_timeout"):
            default_pg._timeout = _long
    except Exception:
        pass
    return local_rank


def get_device_mesh(dp_size: int, mp_size: int) -> DeviceMesh:
    """Create a 2D DeviceMesh shaped (dp_size, mp_size).

    Parameters are sharded over the mp dimension during forward (allgather).
    Gradients are reduced over the dp dimension during backward.
    Requires dp_size * mp_size == dist.get_world_size().

    :param dp_size: Number of data parallel replicas.
    :param mp_size: Number of model parallel shards per replica.
    :return: DeviceMesh with named dims 'dp' and 'mp'.
    """
    world_size = dist.get_world_size()
    assert mp_size * dp_size == world_size, (
        f"mp_size * dp_size ({mp_size} * {dp_size}) must equal world_size ({world_size})"
    )
    import torch.distributed.distributed_c10d as _c10d
    _long = timedelta(hours=10)

    # Belt: set all known module-level timeout variables (backup; may not propagate)
    for _attr in (
        "_default_pg_nccl_timeout",
        "_default_pg_timeout",
        "default_pg_timeout",
        "_DEFAULT_PG_TIMEOUT",
    ):
        if hasattr(_c10d, _attr):
            setattr(_c10d, _attr, _long)

    # Suspenders: monkey-patch torch.distributed.device_mesh.new_group (the
    # module-level name used by init_device_mesh internally) so every sub-PG
    # created by init_device_mesh gets timeout=10h at construction time.
    # NOTE: device_mesh.py does `from torch.distributed.distributed_c10d import
    # new_group` at module IMPORT TIME, so patching dist.new_group after import
    # has no effect — we must patch the module namespace attribute directly.
    import torch.distributed.device_mesh as _dm
    _orig_dm_ng = _dm.new_group
    def _patched_new_group(*args, **kwargs):
        # Force override — setdefault is silently ignored when init_device_mesh
        # already passes timeout= explicitly as a keyword arg.
        kwargs['timeout'] = _long
        return _orig_dm_ng(*args, **kwargs)
    _dm.new_group = _patched_new_group
    dist.new_group = _patched_new_group  # belt: also cover any other callers
    try:
        mesh = init_device_mesh("cuda", mesh_shape=(dp_size, mp_size), mesh_dim_names=("dp", "mp"))
    finally:
        _dm.new_group = _orig_dm_ng
        dist.new_group = _orig_dm_ng

    # Rope: post-hoc overwrite _timeout on every PG object in the mesh in case
    # the construction-time injection above was ignored by this PyTorch build.
    for dim_name in mesh.mesh_dim_names:
        try:
            pg = mesh.get_group(mesh_dim=dim_name)
            if hasattr(pg, "_timeout"):
                pg._timeout = _long
            opts = getattr(pg, "options", None)
            if opts is not None and hasattr(opts, "_timeout"):
                opts._timeout = _long
        except Exception:
            pass

    return mesh


def _wrap_pattern(
    mod: nn.Module,
    pattern: str,
    wrapper_fn: Callable[[nn.Module], nn.Module],
) -> None:
    """Post-order traversal: wrap matching children before their parent."""
    for name, child in list(mod.named_children()):
        _wrap_pattern(child, pattern, wrapper_fn)
        if fnmatch(child.__class__.__name__, pattern):
            setattr(mod, name, wrapper_fn(child))


def wrap_matching_layers(
    model: nn.Module,
    layer_patterns: list[str],
    wrapper_fn: Callable[[nn.Module], nn.Module],
) -> None:
    """Apply wrapper_fn to all submodules whose class name matches any pattern.

    Each pattern is applied in a separate post-order pass so inner modules are
    wrapped before their parents, as FSDP2 requires.

    :param model: Root module to traverse.
    :param layer_patterns: fnmatch class name patterns, applied in order.
    :param wrapper_fn: e.g. ``lambda m: fully_shard(m, mesh=..., ...)``.
    """
    for pattern in layer_patterns:
        _wrap_pattern(model, pattern, wrapper_fn)


def parallelize_model(
    model: nn.Module,
    device_mesh: DeviceMesh,
    fsdp_layers_to_wrap: list[str],
    reshard_after_forward: bool = True,
    mp_policy: MixedPrecisionPolicy | None = None,
) -> nn.Module:
    """Apply composable FSDP2 to model using a 2D device mesh.

    Inner modules matching fsdp_layers_to_wrap are sharded first, then the
    full model is sharded. This two-level nesting is the standard FSDP2 pattern:
    each transformer block manages its own allgather/reshard independently.

    :param model: Model to shard. Must already be on CUDA.
    :param device_mesh: 2D DeviceMesh (dp, mp) from get_device_mesh().
    :param fsdp_layers_to_wrap: Module class name patterns to wrap first
        (e.g. ``['Qwen3DecoderLayer']``).
    :param reshard_after_forward: Free non-local shards after each forward pass
        to save memory at the cost of a second allgather during backward.
    :param mp_policy: Mixed precision policy; defaults to bf16 params / f32 reduce.
    :return: FSDP2-wrapped model.
    """
    if mp_policy is None:
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )

    fsdp_cfg = dict(
        mesh=device_mesh,
        reshard_after_forward=reshard_after_forward,
        mp_policy=mp_policy,
    )

    wrap_matching_layers(model, fsdp_layers_to_wrap, lambda m: fully_shard(m, **fsdp_cfg))
    return fully_shard(model, **fsdp_cfg)


def sync_model_across_dp_ranks(model: nn.Module, device_mesh: DeviceMesh) -> None:
    """Broadcast all parameters and buffers from DP rank 0 to all other DP ranks.

    Call this after weight initialization to ensure all data-parallel replicas
    start from identical weights.

    :param model: FSDP2-wrapped model.
    :param device_mesh: 2D DeviceMesh with a 'dp' dimension.
    """
    dp_group = device_mesh["dp"].get_group()
    dp_rank_0_global = dist.get_global_rank(dp_group, 0)
    for param in chain(model.parameters(), model.buffers()):
        tensor = param.to_local() if isinstance(param, DTensor) else param.data
        dist.broadcast(tensor, src=dp_rank_0_global, group=dp_group)
