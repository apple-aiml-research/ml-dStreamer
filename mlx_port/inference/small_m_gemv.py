#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Memory-bound matmul kernels for the few-row case, and the model-patching glue.

Speculative verify is a [B*K, hidden] x weights matmul with few rows. MLX sends `min(M, N) == 1` to a
bandwidth-bound gemv and everything else to a tiled GEMM that is slower at a few rows, so
verify would cost far more than one AR step. Two kernels read each weight once instead:

    small_m_matmul   scalar FMA, one simdgroup per output row     (few rows)
    mma_matmul       simdgroup-matrix MMA, see small_m_mma.py     (1..64 rows)

Both accumulate in float32 and round to bf16 once. The reduction order differs from mx.matmul, so
results are close to it, not bitwise equal.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

MAX_ROWS = 64

_SRC = """
    uint lane = thread_position_in_threadgroup.x;
    uint n    = thread_position_in_grid.y;

    float acc[M];
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    device const bfloat16_t* wrow = W + (size_t)n * K;
    for (uint k = lane * 8; k < K; k += 256) {
        float w[8];
        for (int i = 0; i < 8; ++i) w[i] = float(wrow[k + i]);
        for (int m = 0; m < M; ++m) {
            device const bfloat16_t* xr = x + (size_t)m * K + k;
            float a = acc[m];
            for (int i = 0; i < 8; ++i) a += w[i] * float(xr[i]);
            acc[m] = a;
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) out[(size_t)m * N + n] = static_cast<bfloat16_t>(s);
    }
"""

_kernels: dict = {}


def small_m_matmul(x: mx.array, w: mx.array) -> mx.array:
    """x [M, K] @ w[N, K].T in bf16. 1 <= M <= MAX_ROWS, K % 256 == 0, N % 4 == 0."""
    M, K = x.shape
    N = w.shape[0]
    assert 1 <= M <= MAX_ROWS and K % 256 == 0 and N % 4 == 0, (M, K, N)
    assert x.dtype == mx.bfloat16 and w.dtype == mx.bfloat16
    key = (M, K, N)
    if key not in _kernels:
        _kernels[key] = mx.fast.metal_kernel(
            name=f"small_m_gemv_{M}_{K}_{N}", input_names=["x", "W"], output_names=["out"], source=_SRC)
    return _kernels[key](
        inputs=[x, w], template=[("M", M), ("K", K), ("N", N)],
        grid=(32, N, 1), threadgroup=(32, 4, 1),         # grid is the TOTAL thread count
        output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]


# ── dispatch and model patching ──────────────────────────────────────────────

_STATE = {"enabled": True, "backend": "mma"}


def set_backend(name: str) -> None:
    """Which kernel serves a few-row matmul.

    mma     one kernel for every row count: a row's result never depends on how many rows are in the
            call, so a verify row equals the single-token step bit for bit.
    scalar  the FMA kernel wherever it tiles.
    auto    scalar for <= 8 rows, MMA above: fastest, but arithmetic now depends on the row count, so
            streams match AR up to bf16 ties rather than bitwise.
    """
    assert name in ("mma", "scalar", "auto"), name
    _STATE["backend"] = name


def set_enabled(flag: bool) -> None:
    """Global switch read on every call; False routes everything to MLX's own matmul (baselines)."""
    _STATE["enabled"] = bool(flag)


def _mma_ok(K: int, N: int) -> bool:
    return K % 8 == 0 and N % 32 == 0


def _scalar_ok(K: int, N: int) -> bool:
    return K % 256 == 0 and N % 4 == 0


def _eligible(K: int, N: int, dtype) -> bool:
    return dtype == mx.bfloat16 and (_mma_ok(K, N) or _scalar_ok(K, N))


def kernel_matmul(x: mx.array, w: mx.array) -> mx.array:
    """x [M, K] @ w[N, K].T for few rows, using the kernel the active backend selects."""
    from mlx_port.inference.small_m_mma import MAX_ROWS as MMA_ROWS, mma_matmul
    K, N = x.shape[1], w.shape[0]
    be = _STATE["backend"]
    if (be == "scalar" or (be == "auto" and x.shape[0] <= 8)) and _scalar_ok(K, N):
        return small_m_matmul(x, w)
    if _mma_ok(K, N) and x.shape[0] <= MMA_ROWS:
        return mma_matmul(x, w)
    return small_m_matmul(x, w)


class SmallMLinear(nn.Module):
    """Bias-free nn.Linear that uses the kernel for min_m <= rows <= max_m and MLX's matmul otherwise
    (prefill is compute-bound and MLX's GEMM is right for it)."""

    def __init__(self, linear: nn.Linear, min_m: int, max_m: int):
        super().__init__()
        self.weight = linear.weight
        self.min_m, self.max_m = min_m, max_m

    def __call__(self, x):
        K = x.shape[-1]
        rows = x.size // K
        if _STATE["enabled"] and self.min_m <= rows <= self.max_m and x.dtype == mx.bfloat16:
            y = kernel_matmul(x.reshape(rows, K), self.weight)
            return y.reshape(*x.shape[:-1], self.weight.shape[0])
        return x @ self.weight.T


class SmallMEmbedding(nn.Embedding):
    """Embedding whose as_linear (the tied LM head, the largest single weight read) uses the kernel."""

    def __init__(self, emb: nn.Embedding, min_m: int, max_m: int):
        super().__init__(*emb.weight.shape)
        self.weight = emb.weight
        self.min_m, self.max_m = min_m, max_m

    def as_linear(self, x):
        K = x.shape[-1]
        rows = x.size // K
        if _STATE["enabled"] and self.min_m <= rows <= self.max_m and x.dtype == mx.bfloat16 \
                and _eligible(K, self.weight.shape[0], self.weight.dtype):
            y = kernel_matmul(x.reshape(rows, K), self.weight)
            return y.reshape(*x.shape[:-1], self.weight.shape[0])
        return x @ self.weight.T


def patch_small_m(module: nn.Module, min_m: int = 1, max_m: int = 64, max_m_head: int = 32) -> int:
    """Swap eligible bf16 Linears and Embeddings under `module` for the wrappers above, in place.

    Returns how many were swapped. The LM head has a lower row limit than the Linears (max_m_head):
    above it MLX's matmul serves the head. min_m=1 sends single-token steps through the
    kernel too; min_m=2 leaves AR on MLX's gemv (a stock-AR baseline).
    """
    flat = tree_flatten(module.leaf_modules(), is_leaf=nn.Module.is_module)
    new = []
    for key, m in flat:
        if type(m) is nn.Linear and "bias" not in m and \
                _eligible(m.weight.shape[1], m.weight.shape[0], m.weight.dtype):
            new.append((key, SmallMLinear(m, min_m, max_m)))
        elif type(m) is nn.Embedding and _eligible(m.weight.shape[1], m.weight.shape[0], m.weight.dtype):
            new.append((key, SmallMEmbedding(m, min_m, max_m_head)))
    if new:
        module.update_modules(tree_unflatten(new))
    return len(new)
