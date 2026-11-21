#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""MMA kernel vs scalar kernel vs MLX's matmul on the Qwen3-4B shapes, for a range of row counts:
max relative error first, then min-of-trials timing with weights cycled so the cache cannot hide
memory traffic.

    PYTHONPATH=. python mlx_port/inference/tools/bench_kernels.py --ms 1,4,8,16,32,64
"""

import argparse
import time

import mlx.core as mx

from mlx_port.inference import small_m_gemv as G
from mlx_port.inference.small_m_mma import mma_matmul

SHAPES = {"mlp gate/up 2560->9728": (2560, 9728), "mlp down 9728->2560": (9728, 2560),
          "attn q 2560->4096": (2560, 4096), "attn k/v 2560->1024": (2560, 1024),
          "lm_head 2560->151936": (2560, 151936)}


def bench(fn, ws, niter=8, trials=5):
    for w in ws:
        mx.eval(fn(w))
    best = float("inf")
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(niter):
            mx.eval([fn(w) for w in ws])
        best = min(best, (time.perf_counter() - t0) / (niter * len(ws)) * 1e3)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,4,8,16,32,64")
    MS = [int(m) for m in ap.parse_args().ms.split(",")]
    for name, (K, N) in SHAPES.items():
        ws = [mx.random.normal((N, K)).astype(mx.bfloat16) for _ in range(2 if N > 100000 else 8)]
        mx.eval(ws)
        print(f"\n== {name}   (floor @400GB/s = {N * K * 2 / 400e9 * 1e3:.3f} ms)")
        print(f"{'':24s}" + "".join(f"  M={m:<3d} " for m in MS))
        xs = {m: mx.random.normal((m, K)).astype(mx.bfloat16) for m in MS}
        mx.eval(list(xs.values()))
        errs = []
        for m in MS:
            a = mma_matmul(xs[m], ws[0]).astype(mx.float32)
            b = (xs[m] @ ws[0].T).astype(mx.float32)
            errs.append(float(mx.max(mx.abs(a - b))) / float(mx.max(mx.abs(b))))
        print(f"{'max rel err vs matmul':24s}" + "".join(f" {e:7.4f}" for e in errs))
        for label, f in [("mx.matmul (stock)", lambda m: (lambda w: xs[m] @ w.T)),
                         ("scalar small_m_gemv", lambda m: (lambda w: G.small_m_matmul(xs[m], w))),
                         ("MMA skinny-GEMM", lambda m: (lambda w: mma_matmul(xs[m], w)))]:
            print(f"{label:24s}" + "".join(f" {bench(f(m), ws):6.3f} " for m in MS) + "  ms")


if __name__ == "__main__":
    main()
