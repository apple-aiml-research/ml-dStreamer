#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Skinny GEMM on the simdgroup matrix units: out[m, n] = sum_k x[m, k] * W[n, k], 1 <= M <= 64.

The scalar kernel in small_m_gemv.py goes compute-bound as rows grow and MLX's own GEMM is off the
memory roofline at these sizes. Here each simdgroup owns an 8-column output tile, streams its
rows of W once as 8x8 bf16 fragments and multiplies each into all ceil(M/8) row tiles of x
(float32 accumulation, one bf16 rounding). A partial last row tile is built with guarded per-lane
loads, so there is no padding op and no out-of-bounds read.

An output element's reduction order depends only on the k loop and the MMA instruction, so row m is
bitwise identical whatever M is. Using this kernel for every row count therefore makes a verify row
equal the single-token step bit for bit.
"""

from __future__ import annotations

import mlx.core as mx

MAX_ROWS = 64
SG_PER_TG = 4

_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_SRC = """
    constexpr int FULL = M / 8;                 // complete 8-row tiles of x
    constexpr bool RAG = (M % 8) != 0;          // plus one partial tile
    constexpr int MT = FULL + (RAG ? 1 : 0);

    uint lane = thread_index_in_simdgroup;
    uint sg   = simdgroup_index_in_threadgroup;
    uint n0   = (threadgroup_position_in_grid.x * SG_PER_TG + sg) * 8;

    // Fragment coordinates of this lane inside an 8x8 simdgroup_matrix (same mapping MLX's own
    // steel MMA uses): it owns elements (fm, fn) and (fm, fn + 1).
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    simdgroup_matrix<float, 8, 8> C[MT];
    for (int t = 0; t < MT; ++t) C[t] = simdgroup_matrix<float, 8, 8>(0.0f);

    device const bfloat16_t* wp = W + (size_t)n0 * K;
    for (uint k = 0; k < K; k += 8) {
        simdgroup_matrix<bfloat16_t, 8, 8> Bf;
        simdgroup_load(Bf, wp + k, K, ulong2(0, 0), true);          // Bf(kk, nn) = W[n0+nn, k+kk]
        for (int t = 0; t < FULL; ++t) {
            simdgroup_matrix<bfloat16_t, 8, 8> Af;
            simdgroup_load(Af, x + (size_t)t * 8 * K + k, K);        // Af(mm, kk) = x[8t+mm, k+kk]
            simdgroup_multiply_accumulate(C[t], Af, Bf, C[t]);
        }
        if (RAG) {                                                    // rows >= M read as zero:
            simdgroup_matrix<bfloat16_t, 8, 8> Af;                    // no pad op, no OOB read
            uint row = FULL * 8 + fm;
            bfloat16_t v0 = static_cast<bfloat16_t>(0.0f), v1 = static_cast<bfloat16_t>(0.0f);
            if (row < M) {
                v0 = x[(size_t)row * K + k + fn];
                v1 = x[(size_t)row * K + k + fn + 1];
            }
            Af.thread_elements()[0] = v0;
            Af.thread_elements()[1] = v1;
            simdgroup_multiply_accumulate(C[FULL], Af, Bf, C[FULL]);
        }
    }

    threadgroup float tile[SG_PER_TG * 64];
    for (int t = 0; t < MT; ++t) {
        simdgroup_store(C[t], tile + sg * 64, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = 0; e < 2; ++e) {
            uint idx = lane * 2 + e;
            uint r = idx / 8, c = idx % 8;
            if (t * 8 + r < M)
                out[(size_t)(t * 8 + r) * N + n0 + c] = static_cast<bfloat16_t>(tile[sg * 64 + idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_kernels: dict = {}


def mma_matmul(x: mx.array, w: mx.array) -> mx.array:
    """x [M, K] @ w[N, K].T in bf16. 1 <= M <= MAX_ROWS, K % 8 == 0, N % (8 * SG_PER_TG) == 0."""
    M, K = x.shape
    N = w.shape[0]
    assert 1 <= M <= MAX_ROWS and K % 8 == 0 and N % (8 * SG_PER_TG) == 0, (M, K, N)
    assert x.dtype == mx.bfloat16 and w.dtype == mx.bfloat16
    key = (M, K, N)
    if key not in _kernels:
        _kernels[key] = mx.fast.metal_kernel(
            name=f"small_m_mma_{M}_{K}_{N}", input_names=["x", "W"], output_names=["out"],
            source=_SRC, header=_HEADER)
    return _kernels[key](
        inputs=[x, w], template=[("M", M), ("K", K), ("N", N), ("SG_PER_TG", SG_PER_TG)],
        grid=(32 * SG_PER_TG * (N // (8 * SG_PER_TG)), 1, 1), threadgroup=(32 * SG_PER_TG, 1, 1),
        output_shapes=[(M, N)], output_dtypes=[mx.bfloat16])[0]
