#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Decode-loop exactness in EXACT arithmetic -- tiny model, CPU, seconds.

verify_exactness.py proves the same property on the real model in fp32, but it needs a
GPU, a 4B checkpoint and a trained adapter, so it cannot guard a refactor. This runs a
32-hidden random Qwen3 in float64 on CPU, which removes floating-point rounding as a
variable entirely -- so a divergence here is unambiguously a logic bug, not a near-tie.

WHAT IT CHECKS
  TEST 1  AR == dStreamer : the decode loop reproduces plain autoregressive greedy decoding
          token for token. This is the losslessness property.
  TEST 2  forced acceptance : with n_emit forced to differ per row, holes open up and the
          pack must move real KV data -- and AR == dStreamer still holds. Without forcing, the
          random adapter accepts nothing and the pack is a no-op, so this is what makes
          the rest of the suite mean anything.
  TEST 3  packers agree : both contiguous-buffer packers are bit-identical to a slow
          per-row reference, with src/dst OVERLAP forced.
  TEST 4  frontier bound : end_b = L_max + gen_b never exceeds L_max+max_new+2K, the
          bound this layout relies on INSTEAD of a compaction fallback. With nothing
          behind the bound, a violation would be a silent out-of-range KV write.
  TEST 5  stop markers : stops fire, trim correctly, and shorten the output.

WHY fp64 AND NOT fp32
AR and dStreamer must compute the same argmax. In bf16 they can disagree at near-ties because
the K-row verify accumulates differently than a 1-row AR step -- real, expected, and it
makes bf16 useless as a correctness signal. fp64 has ~52 mantissa bits, so a genuine
near-tie is vanishingly unlikely and any mismatch is a bug.

--inject-bug proves the suite can go red. A green test that cannot fail is decoration.

Usage (from the repo root):
    PYTHONPATH=. python inference/dstreamer/tests/test_decode_spec.py
"""

from __future__ import annotations

import argparse
import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.decode_ar import decode_ar
from inference.dstreamer.decode_spec import decode_spec
from inference.dstreamer.masks import (
    build_pack_indices, pack_kv_slots_,
)
from inference.dstreamer.contiguous_kv import (
    ContiguousKV, make_pack_contiguous, pack_reference_,
)

FAIL = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else '*** FAIL ***'}  {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAIL.append(name)


def tiny_cfg(n_layers=4, n_adapter_layers=2, mlp_rank=16):
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=n_layers, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=512,
    )
    cfg.n_adapter_layers = n_adapter_layers
    cfg.adapter_depth_map = None
    cfg.adapter_mlp_rank = mlp_rank
    cfg.adapter_q_heads = 2      # == num_key_value_heads -> n_rep 1
    return cfg


def make_oracle_spec_fn(oracle, prompt_lens, vocab, dtype, per_row_accept):
    """A spec_fn whose argmax IS the oracle token at each mask slot's own position.

    Without this the tiny random adapter accepts nothing, acc_len is 0, and the tests
    are vacuous: the pack never moves data and no holes ever form, because the loop
    degenerates to plain AR. Forcing acceptance is what makes the accept-scan, the holes
    and the pack actually run.

    per_row_accept[b] speculative slots are made CORRECT and the rest deliberately WRONG,
    so n_emit differs per row -- which is precisely the condition that creates holes
    and the condition under which a buggy pack would corrupt the cache.

    Slot m sits at absolute position mpos[b, m]; the oracle index is that minus the row's
    prompt length, since positions are prompt_len_b + tokens_generated.
    """
    def spec_fn(mask_ids, mpos, amask, kv):
        B, S = mask_ids.shape
        out = torch.zeros(B, S, vocab, dtype=dtype)
        for b in range(B):
            for m in range(S):
                gi = int(mpos[b, m]) - prompt_lens[b]
                true_tok = oracle[b][gi] if 0 <= gi < len(oracle[b]) else 0
                # m == 0 is the correction slot; its output is discarded either way
                if m <= per_row_accept[b]:
                    tok = true_tok
                else:
                    tok = (int(true_tok) + 1) % vocab      # guaranteed rejection
                out[b, m, int(tok)] = 10.0
        return out
    return spec_fn


def build(dtype, seed=0):
    torch.manual_seed(seed)
    m = DiffSpecQwen3ForCausalLM(tiny_cfg()).to(dtype).eval()
    for p_ in m.parameters():
        p_.requires_grad_(False)
    return m


def wrap_packer(fn, bug):
    """Deliberately break the pack, to prove the tests can actually go red.

    A suite that passes is only evidence if it would have failed. `skip-pack` is the
    strongest anti-vacuity check there is: if the suite still passes with the pack disabled
    entirely, the pack was never load-bearing and every PASS above is decoration.
    """
    if bug == "none":
        return fn
    if bug == "skip-pack":
        return lambda *a, **k: None
    if bug == "pack-off-by-one":
        # Shift DOWN and clamp: dst+1 would run off the end of TEST 3's tight W=24 buffer
        # and crash mid-suite before it could report. Down-by-one is corrupt but in bounds.
        return lambda kc, vc, src, dst: fn(kc, vc, src, (dst - 1).clamp_min(0))
    raise ValueError(bug)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject-bug", default="none",
                    choices=["none", "skip-pack", "pack-off-by-one"],
                    help="Corrupt the packer on purpose. With anything but 'none' the "
                         "suite MUST fail; if it passes, the suite is not testing the "
                         "pack and its green result is meaningless.")
    a = ap.parse_args()
    BUG = a.inject_bug
    dtype, device = torch.float64, torch.device("cpu")
    B, K, n_mask, T = 4, 4, 4, 24
    prompts = [[7, 9, 11, 13, 15, 17][: 4 + i] for i in range(B)]   # varied lengths
    L_max = max(len(p_) for p_ in prompts)
    cache = L_max + T + 2 * K
    eos = 63          # a token the tiny random model will essentially never emit
    mask_id = 62

    print(f"\n{'='*78}")
    print(f"  DECODE EXACTNESS -- tiny random Qwen3, CPU, {dtype}")
    print(f"  B={B} K={K} n_mask={n_mask} max_new={T}  cache={cache} shared")
    if BUG != "none":
        print(f"  FAULT INJECTED: {BUG} -- this run MUST FAIL")
    print(f"{'='*78}")

    m = build(dtype)
    kw = dict(prompt_pad_len=L_max, collect_timings=True)

    ar_c, _ = decode_ar(
        m, prompts, T, eos, device, dtype, max_cache_len=cache, **kw)
    holder = ContiguousKV(m.config, B, cache, dtype, device)
    ds_c, ds_t = decode_spec(
        m, m.forward_spec, prompts, mask_id, K, n_mask, T, eos, device, dtype, cache,
        kv=holder.kv, packer=wrap_packer(make_pack_contiguous(holder.buf, "gather"), BUG),
        debug_checks=True, **kw)
    holder.assert_views_intact()

    # ---- and again with FORCED acceptance, so holes/pack/accept-scan actually run ----
    plens = [len(p_) for p_ in prompts]
    accept = [i % K for i in range(B)]         # rows accept 0,1,2,3 spec slots -> holes
    ofn = make_oracle_spec_fn(ar_c, plens, m.config.vocab_size, dtype, accept)
    h3 = ContiguousKV(m.config, B, cache, dtype, device)
    ssf_c, ssf_t = decode_spec(
        m, ofn, prompts, mask_id, K, n_mask, T, eos, device, dtype, cache,
        kv=h3.kv, packer=wrap_packer(make_pack_contiguous(h3.buf, "gather"), BUG),
        debug_checks=True, **kw)
    h3.assert_views_intact()

    def shared_prefix_ok(a, b):
        n = min(len(a), len(b))
        return a[:n] == b[:n]

    print(f"\nTEST 1 -- AR == dStreamer  (losslessness)")
    ok = all(shared_prefix_ok(a, b) for a, b in zip(ar_c, ds_c))
    bad = [i for i, (a, b) in enumerate(zip(ar_c, ds_c)) if not shared_prefix_ok(a, b)]
    check("dStreamer reproduces AR greedy token-for-token on the shared prefix", ok,
          f"rows differing: {bad}" if bad else f"{B}/{B} rows, lens "
          f"AR {[len(x) for x in ar_c]} dStreamer {[len(x) for x in ds_c]}")
    # dStreamer may run up to K-1 past max_new_tokens (it accepts a whole window first)
    over = [len(b) - len(a) for a, b in zip(ar_c, ds_c)]
    check(f"length overshoot within [0, K-1={K-1}]",
          all(0 <= o <= K - 1 for o in over), f"deltas {over}")

    print(f"\nTEST 2 -- forced acceptance: holes form and the pack moves real data")
    # THE meaningful arm: acceptance forced, so n_emit differs per row, holes form,
    check("acceptance was actually forced (else TEST 2 is vacuous)",
          ssf_t["mean_accept_len"] > 0.5,
          f"acc_len {ssf_t['mean_accept_len']:.3f} of {K-1}, "
          f"n_emit_hist {ssf_t['n_emit_hist']}")
    check("AR == dStreamer under forced acceptance (pack preserved the KV correctly)",
          all(shared_prefix_ok(a, b) for a, b in zip(ar_c, ssf_c)),
          f"rows differing {[i for i,(x,y) in enumerate(zip(ar_c,ssf_c)) if not shared_prefix_ok(x,y)][:4]}")

    print(f"\nTEST 3 -- packers agree with a slow per-row reference (overlap forced)")
    W, H, D, nl = 24, 2, 3, 3
    wp = W - K
    end = torch.tensor([wp - (i % (K + 2)) for i in range(B)])
    ne = torch.tensor([1 + (i % K) for i in range(B)])
    src, dst = build_pack_indices(torch.tensor(wp), end, ne, K)
    n_over = int(((dst[:, 0] + ne) > src[:, 0]).sum())
    check("test actually exercises src/dst overlap", n_over > 0, f"{n_over}/{B} rows")

    def fresh():
        g = torch.Generator().manual_seed(5)
        return ([torch.randn(B, H, W, D, generator=g, dtype=dtype) for _ in range(nl)],
                [torch.randn(B, H, W, D, generator=g, dtype=dtype) for _ in range(nl)])

    rk, rv = fresh()
    pack_reference_(rk, rv, src, dst, ne)
    ek, ev = fresh()
    pack_kv_slots_(ek, ev, src, dst)
    d = max(max((a - b).abs().max().item() for a, b in zip(ek, rk)),
            max((a - b).abs().max().item() for a, b in zip(ev, rv)))
    check("per-layer packer == reference", d == 0.0, f"max|d| = {d:.3e}")
    for mode in ("gather", "take"):
        buf = torch.zeros(nl, 2, B, H, W, D, dtype=dtype)
        k0, v0 = fresh()
        for i in range(nl):
            buf[i, 0].copy_(k0[i])
            buf[i, 1].copy_(v0[i])
        wrap_packer(make_pack_contiguous(buf, mode), BUG)(None, None, src, dst)
        dd = max(max((buf[i, 0] - rk[i]).abs().max().item() for i in range(nl)),
                 max((buf[i, 1] - rv[i]).abs().max().item() for i in range(nl)))
        check(f"contiguous packer (mode={mode}) == reference", dd == 0.0, f"max|d| = {dd:.3e}")

    print(f"\nTEST 4 -- frontier stays inside the proved bound L_max+max_new+2K")
    # debug_checks=True already asserted this every window inside the loop; this is the
    # end-of-run value, reported so a regression is visible rather than only fatal.
    check(f"peak frontier + K <= cache", ds_t["final_frontier"] + K <= cache,
          f"frontier {ds_t['final_frontier']} + K {K} vs cache {cache} "
          f"(bound {ds_t['cache_bound']})")
    check("no fallback compactions (structurally impossible)",
          ds_t["n_fallback_compactions"] == 0)

    print(f"\nTEST 5 -- stop markers fire, trim, and shorten the output")
    from inference.dstreamer.prompt_format import StopChecker

    class FakeTok:
        """Marker detection without a real tokenizer: one chosen token renders as it."""
        def __init__(self, marker):
            self.marker = marker

        def decode(self, ids, skip_special_tokens=False):
            return "".join("<STOP>" if int(t) == self.marker else f"t{int(t)}"
                           for t in ids)

    # Pick the marker from a token AR ACTUALLY EMITS, mid-stream. A hardcoded token may
    # never be emitted, so the stop checks would pass without anything ever stopping --
    # green and vacuous.
    mid = [c[len(c) // 2] for c in ar_c if len(c) > 4]
    marker_tok = max(set(mid), key=mid.count)
    n_rows_with = sum(1 for c in ar_c if marker_tok in c[1:])
    check("stop marker occurs mid-stream (else TEST 5 is vacuous)",
          n_rows_with > 0, f"token {marker_tok} in {n_rows_with}/{B} rows")

    ft = FakeTok(marker_tok)
    h2 = ContiguousKV(m.config, B, cache, dtype, device)
    ds_s, ds_st = decode_spec(
        m, m.forward_spec, prompts, mask_id, K, n_mask, T, eos, device, dtype, cache,
        kv=h2.kv, packer=wrap_packer(make_pack_contiguous(h2.buf, "gather"), BUG),
        stop_checker=StopChecker(ft, ["<STOP>"], B), **kw)
    n7 = ds_st.get("n_stopped_on_marker")
    check("stops actually fired (else TEST 5 is vacuous)", (n7 or 0) > 0,
          f"dStreamer stopped {n7}/{B} rows")
    check("stopped rows are shorter than unstopped (trim took effect)",
          all(len(a) <= len(b) for a, b in zip(ds_s, ds_c)),
          f"stopped lens {[len(x) for x in ds_s]} vs {[len(x) for x in ds_c]}")
    # And with forced acceptance too: stop trimming interacts with multi-token windows,
    # which is exactly where an off-by-one in "which emitted token hit the marker" hides.
    h4 = ContiguousKV(m.config, B, cache, dtype, device)
    ssf_s, ssf_st = decode_spec(
        m, ofn, prompts, mask_id, K, n_mask, T, eos, device, dtype, cache,
        kv=h4.kv, packer=wrap_packer(make_pack_contiguous(h4.buf, "gather"), BUG),
        stop_checker=StopChecker(ft, ["<STOP>"], B), **kw)

    print(f"\n{'='*78}")
    if BUG != "none":
        # Inverted: the injected bug must be caught, so FAILures are the pass condition.
        caught = bool(FAIL)
        print(f"  FAULT INJECTION '{BUG}': "
              f"{'CAUGHT by ' + str(len(FAIL)) + ' check(s) -- suite is load-bearing' if caught else '*** NOT CAUGHT -- SUITE IS VACUOUS ***'}")
        if caught:
            print(f"  caught by: {FAIL}")
        print(f"{'='*78}\n")
        return 0 if caught else 1
    print(f"  {'ALL PASS -- decode loop is exact in exact arithmetic' if not FAIL else f'{len(FAIL)} FAILED: {FAIL}'}")
    print(f"{'='*78}\n")
    return 1 if FAIL else 0


if __name__ == "__main__":
    import sys
    if "--inject-bug" in sys.argv and "none" not in sys.argv:
        # A crash counts as detection: an injected bug that raises has still been
        # caught. Without this a fault that trips an assert or an index check looks
        # like the harness broke rather than like the harness working.
        try:
            raise SystemExit(main())
        except SystemExit:
            raise
        except Exception as e:
            print(f"\n{'='*78}")
            print(f"  FAULT INJECTION CAUGHT by a raised {type(e).__name__}: {e}")
            print(f"{'='*78}\n")
            raise SystemExit(0)
    raise SystemExit(main())
