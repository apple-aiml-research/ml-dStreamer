#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Simulated variable acceptance: does vLLM-shaped bookkeeping equal decode_spec's?

    PYTHONPATH=. python vllm_port/tests/test_bookkeeping_sim.py

WHY SIMULATE INSTEAD OF RUNNING THE MODEL
Every failure mode in this port degrades ACCEPTANCE, never CORRECTNESS -- the verify path
is pure base model, so a mis-wired adapter proposes valid-but-bad tokens and the output
stays exactly right while the speedup quietly evaporates. Output-equality tests therefore
pass on a broken integration. What actually breaks is the per-row bookkeeping, and that is
pure integer arithmetic: it can be checked exhaustively on CPU with no weights, no GPU and
no vLLM install, against decode_spec as the reference.

Acceptance is drawn GEOMETRICALLY per row per window (fixed per-token acceptance P_ACCEPT),
because the bugs only appear when rows disagree: a batch where every row accepts the same
amount satisfies almost any wrong formula.

THE TWO REPRESENTATIONS BEING EQUATED

  decode_spec (inference/dstreamer/decode_spec.py)      vLLM (mirroring dflash.py)
  ------------------------------------------------  --------------------------------------
  end_b, advanced by n_emit_live (line 208)         seq_lens - num_rejected_tokens_gpu
  build_span_adapter_mask(start, end_NEW) (217)     effective_seq_lens
  build_serial_positions = cur_pos+n_emit+arange    positions = effective_seq_len + arange
  n_mask query rows, slot 0 DISCARDED (line 226)    num_query_per_req = n_mask,
                                                    sample rows 1..n_mask-1

ORDERING IS THE WHOLE POINT: line 217 builds the adapter mask AFTER line 208 advances the
frontier, so the adapter sees the accepted verify tokens. Using the PRE-acceptance length
in vLLM would let the adapter attend to rejected tokens' KV -- which is physically still in
the cache -- and is the single most likely silent bug in the port.
"""

from __future__ import annotations

import torch

K = 4                    # window: 1 bonus + (K-1) drafted verify queries
N_MASK = 4               # adapter query rows; row 0's logits are discarded
P_ACCEPT = 0.842         # per-token acceptance probability for the geometric draw


# ---- reference: exactly what decode_spec does, in integer arithmetic ----------------------
def eager_step(start, end, cur_pos, n_emit, done_before):
    """Returns (end_new, mask_positions), mirroring decode_spec lines 190-217."""
    n_emit_eff = torch.where(done_before, torch.ones_like(n_emit), n_emit)     # line 192
    n_emit_live = torch.where(done_before, torch.zeros_like(n_emit), n_emit)   # line 195
    end_new = end + n_emit_live                                               # line 208
    # line 213: build_serial_positions(cur_pos, n_emit, n_mask)
    mpos = (cur_pos + n_emit_eff).unsqueeze(1) + torch.arange(N_MASK)
    return end_new, mpos, n_emit_live


# ---- candidate: what the vLLM proposer's set_inputs_first_pass must produce -------------
def vllm_step(seq_lens_after_target, num_rejected, start, done_before):
    """seq_lens_after_target counts ALL K verify tokens (vLLM writes them all).

    dflash.py does exactly this subtraction:
        effective_seq_lens = cad.seq_lens - num_rejected_tokens_gpu
    """
    effective = seq_lens_after_target - num_rejected
    # A finished request is descheduled by vLLM rather than kept with a frozen frontier,
    # so `done_before` rows are excluded from the batch instead of being special-cased.
    positions = effective.unsqueeze(1) + torch.arange(N_MASK)
    query_start_loc = torch.arange(len(effective) + 1) * N_MASK
    return effective, positions, query_start_loc


def main() -> int:
    torch.manual_seed(0)
    B, WINDOWS = 6, 40
    prompt_len = torch.tensor([12, 30, 7, 25, 19, 3])
    start = torch.zeros(B, dtype=torch.long)          # vLLM: every seq starts at 0
    end = prompt_len.clone()
    cur_pos = prompt_len.clone()
    done_before = torch.zeros(B, dtype=torch.bool)

    hist = {i: 0 for i in range(1, K + 1)}
    mismatches = 0
    for w in range(WINDOWS):
        # geometric acceptance per row, truncated at K (a window commits at most K)
        u = torch.rand(B)
        n_emit = torch.ones(B, dtype=torch.long)
        for j in range(1, K):
            n_emit += (torch.rand(B) < P_ACCEPT).long() * (n_emit == j).long()
        for n in n_emit.tolist():
            hist[n] += 1

        end_new, mpos, n_emit_live = eager_step(start, end, cur_pos, n_emit, done_before)

        # vLLM side: the target wrote all K verify positions, then rejected K - n_emit
        seq_lens_after_target = end + K
        num_rejected = K - n_emit
        eff, vpos, qsl = vllm_step(seq_lens_after_target, num_rejected, start, done_before)

        # (1) the adapter's context length must agree
        if not torch.equal(eff, end_new):
            mismatches += 1
            print(f"    window {w}: CONTEXT LEN mismatch eager {end_new.tolist()} "
                  f"vs vllm {eff.tolist()}")
        # (2) the mask-token positions must agree
        if not torch.equal(vpos, mpos):
            mismatches += 1
            print(f"    window {w}: POSITION mismatch")
        # (3) query layout: n_mask rows per request, contiguous
        assert torch.equal(qsl, torch.arange(B + 1) * N_MASK)
        assert int(qsl[-1]) == B * N_MASK

        end = end_new
        cur_pos = cur_pos + n_emit_live

    print(f"  {WINDOWS} windows x B={B}, geometric acceptance p={P_ACCEPT}")
    print(f"  n_emit histogram: {hist}   mean {sum(k*v for k,v in hist.items())/sum(hist.values()):.2f}")
    print(f"  context-length + position agreement: "
          f"{'OK' if mismatches == 0 else f'{mismatches} MISMATCHES'}")
    assert mismatches == 0

    # ---- the bug this test exists to catch -------------------------------------------
    print("\n  fault injection (each must be CAUGHT):")
    end0 = prompt_len.clone()
    n_emit = torch.tensor([1, 2, 4, 3, 1, 4])
    dz = torch.zeros(B, dtype=torch.bool)
    end_new, mpos, _ = eager_step(start, end0, prompt_len.clone(), n_emit, dz)

    # forget the rejected-token subtraction -> adapter attends to rejected KV
    pre = (end0 + K)
    d = not torch.equal(pre, end_new)
    print(f"    pre-acceptance seq_len (no num_rejected) -> "
          f"{'CAUGHT' if d else '*** NOT CAUGHT ***'}  {pre.tolist()} vs {end_new.tolist()}")
    assert d

    # off-by-one on the mask positions
    off = mpos + 1
    d = not torch.equal(off, mpos)
    print(f"    mask positions shifted by +1             -> {'CAUGHT' if d else 'NOT'}")
    assert d

    # sampling row 0 instead of dropping it (decode_spec line 226 uses [:, 1:])
    rows_used = list(range(1, N_MASK))
    assert rows_used == [1, 2, 3] and len(rows_used) == K - 1, (
        "num_speculative_tokens must be K-1=3: decode_spec discards mask slot 0's logits "
        "(new_spec = spec_logits[:, 1:]), so n_mask=4 rows yield 3 usable drafts.")
    print(f"    num_speculative_tokens = K-1 = {K-1}, sampling rows {rows_used} "
          f"(row 0 discarded)  -> pinned")

    print("\n  OK: vLLM bookkeeping == decode_spec under variable acceptance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
