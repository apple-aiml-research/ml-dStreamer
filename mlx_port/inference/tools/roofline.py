#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Roofline of a weight-streaming decode step on this chip.

Measures peak bf16 compute and peak memory read bandwidth, then the row count at which a step stops
being memory-bound. A step reads every weight once and does 2 FLOPs per weight per row, so with bf16
weights the intensity is `rows` FLOP/byte and the ridge is peak_FLOPs / peak_BW.

    PYTHONPATH=. python mlx_port/inference/tools/roofline.py
"""

import time

import mlx.core as mx

PARAMS = 4.02e9          # Qwen3-4B incl. the tied LM head read once as a matmul (3.63B body + 0.39B head)
BYTES = PARAMS * 2       # bf16


def best(fn, trials=7):
    mx.eval(fn())
    b = 1e9
    for _ in range(trials):
        t0 = time.perf_counter()
        mx.eval(fn())
        b = min(b, time.perf_counter() - t0)
    return b


def main():
    n = 8192
    a, b = (mx.random.normal((n, n)).astype(mx.bfloat16) for _ in range(2))
    mx.eval(a, b)
    t = best(lambda: [a @ b for _ in range(4)])
    flops = 4 * 2 * n ** 3 / t
    print(f"peak bf16 compute  (8192^3 GEMM, stock MLX) : {flops / 1e12:6.1f} TFLOP/s")

    big = [mx.random.normal((1 << 28,)).astype(mx.bfloat16) for _ in range(4)]       # 4 x 512MB
    mx.eval(big)
    t = best(lambda: [x.sum() for x in big])
    bw = sum(x.nbytes for x in big) / t
    print(f"peak memory read   (streaming sum, 2GB)     : {bw / 1e9:6.0f} GB/s")

    ridge = flops / bw
    print(f"\nridge point = {flops / 1e12:.1f} TFLOP/s / {bw / 1e9:.0f} GB/s = {ridge:.0f} rows "
          f"(bf16 weights: intensity == rows FLOP/byte)")
    print(f"weights {BYTES / 1e9:.1f} GB  ->  memory floor {BYTES / bw * 1e3:.1f} ms per step\n")
    print(f"{'rows':>5} {'memory ms':>10} {'compute ms':>11} {'roofline ms':>12}  bound")
    for rows in (1, 4, 8, 16, 24, 32, 48, 64, 128):
        tm, tc = BYTES / bw * 1e3, 2 * PARAMS * rows / flops * 1e3
        print(f"{rows:>5} {tm:10.1f} {tc:11.1f} {max(tm, tc):12.1f}  {'memory' if tm >= tc else 'COMPUTE'}")
    print("\nfor comparison, an H100 (989 TFLOP/s bf16 dense / 3.35 TB/s HBM3) has ridge = 295 rows")


if __name__ == "__main__":
    main()
