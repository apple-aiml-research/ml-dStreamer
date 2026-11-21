#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""On-policy rollout buffer for v6 GRPO -- the v6 analogue of dflash's self_rollout.py.

WHY THIS EXISTS: training data is captured DIRECTLY from real inference using the CURRENT
adapter + frozen target, so real anchors and real contexts fall out for free.

train_rl.py without --use-self-rollout instead trains on self-distilled (target-only)
completions with uniformly sampled anchors, which has two problems that a flat tau curve
is the symptom of:

  1. THE REWARD IS THE OBJECTIVE SFT ALREADY CONVERGED ON. Acceptance against dataset
     labels, on the dataset SFT trained on. The adapter was fit to maximise precisely that.
     There is very little left to extract, so GRPO re-runs SFT with a noisier estimator.
  2. UNIFORM ANCHORS ARE NOT THE POSITIONS INFERENCE VISITS. Real decoding lands on window
     boundaries set by where acceptance just succeeded or failed, which concentrates on the
     adapter's CURRENT weaknesses. Sampling uniformly over a sequence spends most of the
     batch on windows it already handles.

Both are fixed by generating the training sequences with the adapter being trained, and
taking the anchors the decode loop itself chose.

HOW REAL ANCHORS ARE DERIVED
decode_spec commits n_emit[b] tokens for row b in each window, so row b's window
boundaries are the running sums of its own n_emit. With the prompt occupying [0, prompt_len)
the first window's anchor is prompt_len - 1 (the position whose logits produced the first
committed token), and thereafter

    anchor_{w+1} = anchor_w + n_emit_w

That is the same construction dflash uses ("real anchors = cumsum(acceptance_lengths)
offset by num_input_tokens"), and it is why decode_spec takes an emit_log parameter:
`rec` keeps only n_emit_mean, averaged across rows, which cannot reconstruct per-row
anchors.

THE BUFFER MUST BE REFRESHED. The adapter is being updated, so anchors captured at step 0
stop reflecting its weaknesses. train_rl.py regenerates every --rollout-refresh-interval
steps, mirroring dflash's own --rollout-refresh-interval.

WHAT IS *NOT* ON-POLICY HERE, and must not be misread as such: the REWARD still scores a
proposal against the committed continuation, which for a self-generated sequence is the
adapter's own accepted output plus the target's correction. That correction token is the
target's greedy argmax, so acceptance against it remains the target's true criterion at
slot 0. Beyond the first mismatch the labels are this sequence's continuation rather than
what the target would emit given a different prefix -- exactly the same approximation the
teacher-forced path makes, and the reason --verify-shortcut is worth re-running on a
self-rollout buffer rather than assumed to still hold.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from inference.dstreamer.decode_spec import decode_spec


@dataclass
class V6SelfRolloutConfig:
    """Generation shape for buffer collection. Greedy on purpose.

    temperature is absent, not omitted by oversight: dStreamer's acceptance rule is greedy
    exact-match, and the benchmark measures at temperature 0. Sampling here would collect
    anchors from a trajectory distribution inference never takes.
    """
    max_new_tokens: int = 256
    batch_size: int = 16          # prompts decoded per generate call
    max_windows: int | None = None  # cap anchors per sequence (None = all)
    max_total_tokens: int | None = None
    """Cap on prompt + completion, matching what --max-seq means for file-loaded data.

    Enforced in TWO places, and both are needed. Generation is shortened up front so we do
    not decode tokens that will be thrown away (the expensive half), and the stored sequence
    is truncated per row so a short prompt paired with a long generation cannot slip past the
    chunk-level bound. gen_len is recomputed after truncation before anchors are derived --
    deriving them from the untruncated length would produce anchors whose labels lie past the
    end of the stored sequence, i.e. training against tokens that are not there."""


def derive_anchors(emit_per_window: list[int], prompt_len: int, gen_len: int,
                   n_spec: int) -> tuple[list[int], list[int]]:
    """Window-boundary anchors for ONE row, from its own per-window commit counts.

    anchor_0 = prompt_len - 1, anchor_{w+1} = anchor_w + n_emit_w.

    Returns (anchors, emits), parallel lists: emits[i] is the n_emit (committed token count)
    of the window at anchors[i]. emits < n_mask means the adapter's draft was REJECTED in
    that window. (train_rl ignores emits.)

    An anchor is kept only if the full window of labels exists in the committed sequence:
    p + n_spec <= prompt_len + gen_len - 1, the same bound sample_anchors enforces. The
    trailing window is therefore usually dropped -- it is the one whose labels run past
    where generation stopped, and training on it would supervise against padding.
    """
    anchors, emits, p = [], [], prompt_len - 1
    last_label = prompt_len + gen_len - 1
    for n_e in emit_per_window:
        if p + n_spec <= last_label:
            anchors.append(p)
            emits.append(n_e)
        p += n_e
        if p > last_label:
            break
    return anchors, emits


@torch.no_grad()
def collect_rollout_buffer(v6, prompts, tok, mask_id: int, K: int, n_mask: int,
                           cfg: V6SelfRolloutConfig, device, dtype, stops=None,
                           return_emits: bool = False):
    """Generate with the CURRENT adapter; return [(ids, prompt_len, anchors)].

    With return_emits=True, returns 4-tuples (ids, prompt_len, anchors, emits) where emits is
    the per-anchor committed-token count, e.g. to select only REJECTION windows
    (emit < n_mask). train_rl calls without it and gets the 3-tuple it expects.

    Shaped to drop straight into train_rl.make_batch, which expects (ids, prompt_len) pairs --
    the third element is the real anchor list, consumed via anchor_candidates.

    Uses the UNWRAPPED model deliberately: the decode loop must not run through the DDP
    module, or the collectives DDP expects would deadlock against ranks that are not
    generating. Same reason train_adapter.py (training/sft)'s real_acceptance_eval says so.
    """
    from inference.dstreamer.prompt_format import StopChecker

    n_spec = n_mask - 1
    was_training = v6.training
    v6.eval()
    out = []
    for i in range(0, len(prompts), cfg.batch_size):
        chunk = prompts[i: i + cfg.batch_size]
        L_max = max(len(p_) for p_ in chunk)
        # L_max, not the per-row length: one generate call shares max_new_tokens across the
        # chunk, so bounding by the LONGEST prompt is what keeps every row under the cap.
        n_new = cfg.max_new_tokens
        if cfg.max_total_tokens is not None:
            n_new = max(1, min(n_new, cfg.max_total_tokens - L_max))
            if cfg.max_total_tokens - L_max < n_spec + 1:
                continue      # prompts too long for even one window under the cap
        cache = L_max + n_new + K + 16
        sc = StopChecker(tok, stops, len(chunk)) if stops else None
        emit_log: list[list[int]] = []
        comps, _t = decode_spec(
            v6, v6.forward_spec, chunk, mask_id, K, n_mask, n_new,
            tok.eos_token_id, device, dtype, cache, prompt_pad_len=L_max,
            stop_checker=sc, collect_timings=True, emit_log=emit_log)

        for b, (prompt, comp) in enumerate(zip(chunk, comps)):
            # Per-row truncation, on top of the chunk-level n_new bound above: this row's
            # prompt may be shorter than L_max, so it could otherwise exceed the cap.
            if cfg.max_total_tokens is not None:
                comp = comp[: max(0, cfg.max_total_tokens - len(prompt))]
            if len(comp) < n_spec + 1:
                continue                      # nothing a window could be built on
            per_window = [w[b] for w in emit_log]
            # gen_len is the TRUNCATED length, so no anchor's labels fall off the end.
            anchors, emits = derive_anchors(per_window, len(prompt), len(comp), n_spec)
            if cfg.max_windows:
                anchors, emits = anchors[: cfg.max_windows], emits[: cfg.max_windows]
            if not anchors:
                continue
            ids = torch.tensor(list(prompt) + list(comp), dtype=torch.long)
            out.append((ids, len(prompt), anchors, emits) if return_emits
                       else (ids, len(prompt), anchors))
    if was_training:
        v6.train()
    return out


def buffer_stats(buf) -> dict:
    """Numbers worth logging: a buffer that collapses is the failure mode to watch for.

    If mean_anchors falls toward 1 the adapter is committing ~1 token per window, so real
    acceptance has collapsed and the buffer stops covering anything useful -- which looks
    identical to "RL is not learning" unless this is logged.
    """
    if not buf:
        return {"buf_seqs": 0, "buf_anchors": 0, "buf_mean_anchors": 0.0,
                "buf_mean_gen": 0.0}
    # index positionally so 3- and 4-tuples (return_emits) both work.
    n_anch = sum(len(e[2]) for e in buf)
    return {"buf_seqs": len(buf),
            "buf_anchors": n_anch,
            "buf_mean_anchors": n_anch / len(buf),
            "buf_mean_gen": sum(len(e[0]) - e[1] for e in buf) / len(buf)}
