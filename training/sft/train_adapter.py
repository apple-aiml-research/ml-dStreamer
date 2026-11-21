#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Train the dStreamer adapter (SFT): MULTI-ANCHOR windows per target KV forward.

WHY MULTI-ANCHOR
----------------
The obvious formulation samples ONE context length c per step: run the target
over seq[:c], then run the adapter on [anchor + n_spec masks] and take CE against
seq[c+1 : c+1+n_spec]. Correct, but the compute ratio is terrible -- at c~500 you
push 500 tokens through 36 frozen target layers to produce n_spec = 3 labels.

Anchors are INDEPENDENT: anchor i's mask slots attend only to target KV[< p_i]
and to their own siblings, never to another anchor, so A anchors at once compute
the same thing as each anchor alone.
And a causal target forward over [0, L) produces, at every position j, the SAME KV
a forward over [0, c) would for any c > j -- position j only ever attended to
tokens <= j. So ONE full-sequence target forward yields valid KV for EVERY anchor
simultaneously.

That equality is exact in exact arithmetic. In fp32 it is not bit-exact: layer 0's
KV IS bit-exact (k_proj(input_layernorm(embed)) involves no attention, so no position
can see another), and deeper layers deviate slightly because attn@V contracts over a
key dimension of length L vs c -- identical terms, different matmul tiling. It stays
BOUNDED across layers rather than compounding, because RMSNorm renormalizes each
layer, and it is far below the top1-top2 logit gap, so the deviation is
decision-invariant.

So: one target forward, A anchors, A*n_spec labels. Anchors go in the adapter's
QUERY sequence dimension (not the batch dimension), which means the target KV is
NOT duplicated -- A*n_mask query rows cross-attend into the same [B, Hkv, L, D].

THE CONTRACT (must match inference/dstreamer/decode_spec.py exactly)
-------------------------------------------------------
At inference, for a window with accepted count n_emit and P = cur_pos + n_emit:
  - target KV holds positions < P   (the accepted tokens; P itself is not in it)
  - adapter slot 0 = the CORRECTION token, i.e. the real token AT position P,
    fed as an input embedding; its own output is DISCARDED (<no_sample>)
  - adapter slot m (m >= 1) = MASK at position P+m, and predicts the token AT
    P+m (fill-in-the-blank, NOT next-token)
  - all n_mask slots see each other bidirectionally, slot 0 INCLUDED

Training therefore uses, for anchor p:
  target KV = [0, p)        slot 0 = seq[p]        label for slot m = seq[p+m]

NOTE the last point: slot 0 sees the MASK slots too. Its output is discarded and the
verify path runs in a SEPARATE forward through the target stack, so there is no
contamination concern -- but the training mask must reproduce exactly this topology, or
the adapter learns under an information structure inference never gives it. That mismatch shows up
as a converged loss with near-zero real acceptance.

Usage (from the repo root; training/sft/run_train.sh wraps this):
    PYTHONPATH=. torchrun --nproc_per_node 8 training/sft/train_adapter.py \
        --model Qwen/Qwen3-4B --data <path/to/completions.jsonl> \
        --n-adapter-layers 8 --adapter-q-heads 8 --adapter-mlp-rank 256 \
        --window-size 4 --n-mask 4 --anchors-per-seq 16 \
        --batch-size 4 --lr 1e-4 --steps 20000 --output-dir /tmp/dstreamer_adapter
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, DynamicCache

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.decode_spec import decode_spec

# Per-iteration cost of a dStreamer window relative to an AR step. Used only to
# convert an acceptance number into an estimated speedup in the logs.
SPEC_AR_COST_RATIO = 28.062 / 19.668


# ── data ─────────────────────────────────────────────────────────────────────

# Prompt formatting is deliberately NOT defined here -- see inference/dstreamer/prompt_format.py.
# Generation, training and inference share one definition, because any drift between them
# is the silent "loss converges, acceptance is zero" failure.
from inference.dstreamer.prompt_format import (
    format_prompt as _fmt, describe as _describe_prompt,
    resolve_style as _resolve_style, DEFAULT_STOPS, StopChecker,
)

PROMPT_STYLE = "auto"      # set once from --prompt-style in main()


def format_prompt(tokenizer, question: str, enable_thinking: bool = False) -> str:
    return _fmt(tokenizer, question, PROMPT_STYLE, enable_thinking)


def load_completions(path: str, tokenizer, max_len: int, enable_thinking: bool = False,
                     collect_sources: bool = False):
    """[(ids [L], prompt_len)] from a JSONL of {"prompt": raw question, "completion": str}.

    RE-APPLIES the chat template before concatenating. This is not cosmetic:
    generation scripts store the RAW question under "prompt", not the templated
    string they actually fed the model, so a naive rec["prompt"] + rec["completion"]
    would train the adapter on windows whose context contains no chat-template
    special tokens at all -- while inference always has them. That alone is enough to
    collapse acceptance at eval time no matter how well the loss has converged.

    PER-RECORD THINKING MODE. Because the template is re-applied here, this function
    has to know WHICH mode produced each completion -- the two differ by exactly 4
    tokens ("<think>\\n\\n</think>\\n\\n", pre-filled for non-thinking so the model
    cannot reason, absent for thinking). Gluing a thinking completion onto a
    <think></think>-prefilled prompt is the same context/inference mismatch described
    above, just introduced one layer later.

    gen_completions.py writes a "thinking" field per record, so a MIXED-mode file is
    handled correctly line by line. The `enable_thinking` argument is only the FALLBACK
    for records without that field, and defaults to False (non-thinking). It is not a global override: a record carrying the field always
    wins, so passing enable_thinking=True cannot silently mislabel non-thinking data.

    prompt_len is measured by tokenizing the formatted prompt ALONE, so it can be
    off by a token or two from the true boundary inside the jointly-tokenized
    sequence (BPE can merge across the seam). That only makes the completion-only
    anchor constraint very slightly loose at one position, which is fine -- its
    purpose is "never train on predicting the question", not exact boundary
    precision.
    """
    out = []
    srcs = []
    n_skip_short = 0
    n_think, n_nothink, n_fallback = 0, 0, 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            q = rec.get("prompt") or rec.get("question") or rec.get("text")
            comp = rec.get("completion")
            if q is None or comp is None:
                raise ValueError(
                    f"record needs 'prompt' (raw question) and 'completion'; got keys {list(rec)}")
            # Per-record mode, falling back to the argument for older files.
            rec_think = rec.get("thinking")
            if rec_think is None:
                rec_think = enable_thinking
                n_fallback += 1
            rec_think = bool(rec_think)
            n_think += rec_think
            n_nothink += not rec_think
            fp = format_prompt(tokenizer, q, rec_think)
            prompt_len = len(tokenizer.encode(fp, add_special_tokens=False))
            ids = tokenizer.encode(fp + comp, add_special_tokens=False)[:max_len]
            if len(ids) <= prompt_len:
                n_skip_short += 1     # nothing of the completion survived truncation
                continue
            out.append((torch.tensor(ids, dtype=torch.long), min(prompt_len, len(ids))))
            srcs.append(rec.get("source", "unknown"))
    if not out:
        raise ValueError(f"no usable sequences in {path}")
    print(f"[data] {path}: {n_nothink} non-thinking + {n_think} thinking records"
          + (f" ({n_fallback} had no 'thinking' field -> assumed "
             f"{'thinking' if enable_thinking else 'non-thinking'})" if n_fallback else "")
          + f", {n_skip_short} dropped as too short", flush=True)
    # srcs is parallel to out (same skip logic), so it maps each kept sequence to its
    # benchmark -- used for PER-SOURCE coverage, since an aggregate cov% is dominated by the
    # many short GSM8K sequences and can read 100% while a long benchmark's tail is uncovered.
    return (out, n_skip_short, srcs) if collect_sources else (out, n_skip_short)


def _iter_jsonl_shuffled(path: str, shuffle_buf: int, rng):
    """Lazily yield parsed JSONL records, cycling the file forever, with a bounded shuffle
    buffer. Reads raw strings off disk (no tokenization) so startup is instant even for a huge
    file -- tokenization happens per batch in make_batch_stream. RAM = shuffle_buf lines, not
    the whole file. Approximate (block) shuffle: good enough when the file dwarfs the step
    budget; raise --stream-buffer for better mixing."""
    import json as _json
    while True:                              # new epoch -> reshuffle
        buf = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                buf.append(line)
                if len(buf) >= shuffle_buf:
                    rng.shuffle(buf)
                    for b in buf:
                        yield _json.loads(b)
                    buf = []
        rng.shuffle(buf)
        for b in buf:
            yield _json.loads(b)


def sample_anchors(prompt_len: int, real_len: int, n_spec: int, A: int,
                   gen: torch.Generator) -> torch.Tensor | None:
    """A anchor positions for one sequence, or None if it admits no valid window.

    Valid p must satisfy BOTH:
      p >= prompt_len - 1  -- so every label position p+1..p+n_spec lands at or
        after prompt_len, i.e. strictly inside the completion. A real adapter never
        predicts prompt continuations: at inference the whole prompt is already
        committed context before generation starts. (Context, positions < p, may
        still include the prompt -- only the PREDICTED positions are restricted.)
      p <= real_len - 1 - n_spec  -- so all n_spec labels exist.

    Sampled WITHOUT replacement when the range allows, since duplicate anchors
    would spend compute on identical windows.
    """
    lo = max(prompt_len - 1, 0)
    hi = real_len - 1 - n_spec
    if hi < lo:
        return None
    n = hi - lo + 1
    if n >= A:
        idx = torch.randperm(n, generator=gen)[:A] + lo
    else:
        idx = lo + torch.randint(0, n, (A,), generator=gen)
    return idx.sort().values


# ── the multi-anchor adapter window ──────────────────────────────────────────

def build_multi_anchor_inputs(seq: torch.Tensor, anchors: torch.Tensor, n_mask: int,
                              mask_token_id: int, L: int, dtype: torch.dtype,
                              attn_window: int = 0, reveal: torch.Tensor | None = None):
    """All tensors the adapter needs for A anchors at once.

    Query layout is FLAT over (anchor, slot): query index q = a*n_mask + m. Every
    derived tensor below uses that same q ordering, which is what keeps labels
    aligned with logits.

      seq:      [B, L] right-padded token ids
      anchors:  [B, A] anchor positions p
      reveal:   [B, A, n_spec] bool or None -- True where slot m+1 carries its REAL token
                seq[p+m+1] instead of MASK (diffusion / distill objectives). None is the
                all-mask inference condition.
    returns
      ids:       [B, S]              S = A*n_mask; slot 0 = seq[p], slots>0 = MASK
      positions: [B, S]              p + m  (absolute, matching cur_pos semantics)
      mask:      [B, 1, S, L+S]      additive; target region + own region
      labels:    [B, A, n_spec]      seq[p+m] for m = 1..n_spec
      keep:      [S] bool            True on slots m >= 1 (slot 0 gets no loss)
    """
    B, A = anchors.shape
    n_spec = n_mask - 1
    S = A * n_mask
    device = seq.device

    q_anchor = anchors.repeat_interleave(n_mask, dim=1)                  # [B, S]
    m_idx = torch.arange(S, device=device) % n_mask                      # [S]
    a_idx = torch.arange(S, device=device) // n_mask                     # [S]

    positions = q_anchor + m_idx.unsqueeze(0)                            # [B, S]

    lab_pos = anchors.unsqueeze(2) + torch.arange(1, n_mask, device=device).view(1, 1, -1)
    labels = torch.gather(seq, 1, lab_pos.reshape(B, -1)).view(B, A, n_spec)

    ids = torch.full((B, S), mask_token_id, dtype=torch.long, device=device)
    ids[:, 0::n_mask] = torch.gather(seq, 1, anchors)                    # slot 0 = seq[p]
    if reveal is not None:
        # A revealed slot carries seq[p+m], i.e. labels[..., m-1].
        spec = torch.where(reveal, labels, torch.full_like(labels, mask_token_id))
        ids.view(B, A, n_mask)[:, :, 1:] = spec

    # target region: anchor's rows see KV strictly BEFORE p. Position p itself is
    # NOT in the target cache at inference -- it arrives as slot 0's embedding.
    col = torch.arange(L, device=device)
    tgt_allow = col.view(1, 1, L) < q_anchor.unsqueeze(2)                # [B, S, L]
    if attn_window and attn_window > 0:
        # WINDOWED READ: the anchor sees only the last `attn_window` context tokens,
        # positions [p - attn_window, p), instead of the whole prefix. This must mirror
        # inference exactly (vLLM DS_DRAFT_WINDOW / _paged_attend window_size), so the adapter
        # trains on the same truncated span it will read when served -- that is the whole point
        # of retraining for a window. attn_window <= 0 keeps the original full read.
        tgt_allow = tgt_allow & (col.view(1, 1, L) >= (q_anchor.unsqueeze(2) - attn_window))
    # own region: block-diagonal over anchors, fully bidirectional within one
    # anchor (slot 0 included, see module docstring)
    own_allow = (a_idx.unsqueeze(1) == a_idx.unsqueeze(0))               # [S, S]
    own_allow = own_allow.unsqueeze(0).expand(B, S, S)
    allow = torch.cat([tgt_allow, own_allow], dim=2)                     # [B, S, L+S]

    mask = torch.where(
        allow.unsqueeze(1),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device),
    )

    keep = m_idx != 0
    return ids, positions, mask, labels, keep


class _FrozenKV:
    """Minimal stand-in for a Cache exposing what _run_adapter indexes.

    _run_adapter reads past_key_values.key_cache[li] / .value_cache[li] for the
    adapter's mapped target depths. Wrapping plain lists here (rather than passing
    the DynamicCache through) keeps this independent of which internal layout the
    installed transformers version uses, and makes it obvious the KV is a frozen
    constant input to the adapter, not a growing cache.
    """

    def __init__(self, keys, values):
        self.key_cache = keys
        self.value_cache = values


def extract_kv(cache, n_layers: int):
    """(keys, values) as plain lists, across transformers cache layouts."""
    if getattr(cache, "key_cache", None):
        return list(cache.key_cache), list(cache.value_cache)
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return ([layers[i].keys for i in range(n_layers)],
                [layers[i].values for i in range(n_layers)])
    raise RuntimeError(f"cannot read KV out of {type(cache).__name__}")


class V6AdapterTrainStep(nn.Module):
    """Wraps the ADAPTER compute in a forward() so DDP can see it.

    DDP installs its gradient hooks on the module it wraps and only synchronises
    on the backward of THAT module's forward output. Calling
    v6.model._run_adapter directly would bypass DDP entirely: each rank would
    apply its own local gradients and the ranks would silently diverge -- no
    error, just a worse model. So every op that touches a trainable parameter
    lives here.

    The target forward stays OUTSIDE (under no_grad, on the unwrapped module):
    it holds no trainable parameters, so it needs no gradient sync, and running
    it inside would make DDP traverse 36 frozen layers for nothing.
    """

    def __init__(self, v6: DiffSpecQwen3ForCausalLM):
        super().__init__()
        self.v6 = v6

    def forward(self, ids, positions, mask, keys, values, keep, rows=None):
        """rows: optional [B, A, n_spec] bool -- only those slots reach lm_head (the
        diffusion objective scores masked slots only). Selecting before the 152k-wide
        lm_head, rather than masking after, also halves its cost at a 50% reveal ratio."""
        h = self.v6.model._run_adapter(ids, positions, mask, _FrozenKV(keys, values))
        h = h[:, keep, :]                              # [B, A*n_spec, D]
        if rows is None:
            return self.v6.lm_head(h)                  # [B, A*n_spec, V]
        B, AS, D = h.shape
        return self.v6.lm_head(h.reshape(B * AS, D)[rows.reshape(-1)])   # [N, V]


# ── training objectives ──────────────────────────────────────────────────────
#
#   allmask    (default) slots 1..n_spec are always MASK, CE on all of them: exactly the
#              condition the decode loop runs.
#   diffusion  per anchor a mask ratio r ~ U(0,1); each spec slot carries its real token
#              with probability 1-r (>= 1 always masked); CE on the masked slots only.
#   distill    consistency distillation, two adapter passes over ONE target forward:
#              student = all-mask (grad), teacher = same weights with n_late slots masked
#              and the rest revealed (no grad), n_late ramping 0 -> n_spec-1. Loss =
#              lambda_sc * KL(student || teacher) on slots masked in both
#              + lambda_ce * CE(student, labels) on all slots. Meant to continue from an
#              SFT checkpoint (--resume-adapter) at a low LR (~3e-5): Adam is scale-invariant,
#              so lambda_ce does not damp the step size.

def sample_diffusion_reveal(B: int, A: int, n_spec: int, gen: torch.Generator,
                            reveal_prob: float | None) -> torch.Tensor:
    """[B, A, n_spec] bool, True where the slot carries its real token.

    Default: mask ratio r ~ U(0,1) per anchor, each slot masked with probability r.
    reveal_prob pins a fixed reveal probability instead (0.0 reproduces allmask). At least
    one slot per anchor stays masked so every anchor contributes a loss term."""
    if reveal_prob is not None:
        if reveal_prob <= 0.0:
            return torch.zeros(B, A, n_spec, dtype=torch.bool)
        is_masked = torch.rand(B, A, n_spec, generator=gen) >= reveal_prob
    else:
        r = torch.rand(B, A, 1, generator=gen)
        is_masked = torch.rand(B, A, n_spec, generator=gen) < r
    # force >= 1 masked slot only where none is masked, so no slot's marginal is biased
    none_masked = ~is_masked.any(dim=2, keepdim=True)
    forced = F.one_hot(torch.randint(n_spec, (B, A), generator=gen), n_spec).bool()
    return ~(is_masked | (none_masked & forced))


def sample_late_reveal(B: int, A: int, n_spec: int, max_n_late: int,
                       gen: torch.Generator) -> torch.Tensor:
    """Teacher reveal mask for distill: exactly n_late ~ U{0..max_n_late} slots masked per
    anchor at random positions. n_late = 0 is a fully revealed teacher (pure-CE anchor)."""
    if max_n_late <= 0:
        return torch.ones(B, A, n_spec, dtype=torch.bool)
    n_late = torch.randint(0, max_n_late + 1, (B, A, 1), generator=gen)
    rank_ = torch.argsort(torch.rand(B, A, n_spec, generator=gen), dim=2)
    return ~(rank_ < n_late)


def max_n_late_at(step: int, total: int, n_spec: int) -> int:
    """Teacher difficulty ramp 0 -> n_spec-1: early on the teacher sees most of the window,
    so its predictions are reliable targets; a nearly all-masked teacher is just the
    student and the consistency term degenerates to noise."""
    return int((n_spec - 1) * min(step / max(total, 1), 1.0))


def global_mean(total: torch.Tensor, local_n: float, world: int,
                reduce: bool = True) -> torch.Tensor:
    """Mean over rows pooled across ALL ranks. The diffusion objective selects a different
    number of rows per rank, and DDP averages gradients unweighted, so per-rank means would
    weight rows by 1/count. The *world cancels DDP's 1/world. reduce=False on non-training
    paths, which can run on a subset of ranks (a collective there would deadlock)."""
    n = torch.as_tensor(float(local_n), dtype=torch.float32, device=total.device)
    if world > 1 and reduce:
        dist.all_reduce(n, op=dist.ReduceOp.SUM)
        return total * world / n.clamp(min=1.0)
    return total / n.clamp(min=1.0)


# ── diagnostics ──────────────────────────────────────────────────────────────

@torch.no_grad()
def window_diagnostics(logits: torch.Tensor, labels: torch.Tensor, n_spec: int):
    """Per-slot probability/accuracy plus the acceptance length they imply.

    Three signals, because they fail differently:

      slot_prob[m]: softmax probability on the TRUE token at slot m. CONTINUOUS --
        it moves early and smoothly, long before any argmax flips. slot_prob[0]
        (i.e. position P+1) is the single most diagnostic number: n_emit >= 2 is
        impossible until that token becomes the argmax, so nothing downstream can
        work before this rises.

      slot_acc[m]: argmax correctness at slot m. DISCRETE -- can sit at 0.0 for
        thousands of steps while the model is genuinely learning, since argmax
        only flips once the true token overtakes whatever currently leads. Never
        conclude "not learning" from this alone; read slot_prob.

      acc_len: expected accepted-token count, computed exactly as the decode loop
        does -- the leading run of correct slots, stopping at the first miss. This
        is the number that maps to speedup, and it is strictly harsher than
        slot_acc.mean() because a miss at slot 0 voids slots 1-2 regardless of
        whether they were right.

    Triage: healthy probs + zero acceptance in real
    generation => bug in the decode loop, not training. Both dead => data,
    capacity, or the training contract.
    """
    B, AS, V = logits.shape
    A = AS // n_spec
    lg = logits.view(B, A, n_spec, V).float()
    lb = labels.view(B, A, n_spec)

    probs = F.softmax(lg, dim=-1)
    true_p = probs.gather(-1, lb.unsqueeze(-1)).squeeze(-1)           # [B, A, n_spec]
    correct = lg.argmax(-1) == lb                                     # [B, A, n_spec]

    # cumprod is 1 while every slot so far is correct and 0 forever after the
    # first miss, so its sum IS the leading run length -- same rule as
    # vectorized_accept_scan, without a loop.
    n_acc = torch.cumprod(correct.long(), dim=2).sum(dim=2)           # [B, A]

    return {
        "slot_prob": true_p.mean(dim=(0, 1)).tolist(),
        "slot_acc": correct.float().mean(dim=(0, 1)).tolist(),
        "acc_len": n_acc.float().mean().item(),
    }


# ── train ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def real_acceptance_eval(v6, prompts, tok, mask_id, K, n_mask, max_new,
                         device, model_dtype, amp, stops=None):
    """Acceptance from the ACTUAL decode loop, not teacher forcing.

    The training metric (window_diagnostics) is measured against ground-truth
    continuations, which is optimistic in two ways the decode loop is not:
      - a rejection there costs nothing; in real decoding it changes the context
        every later window conditions on
      - the adapter is fed the true prefix, whereas at inference it is fed its own
        accepted drafts plus a sampled correction
    So teacher-forced acc_len is an upper bound. This runs the shipping decode loop and
    reads mean_accept_len straight out of vectorized_accept_scan -- the same number
    inference/dstreamer/benchmark_speedup.py reports.

    mask_id is PASSED IN rather than re-derived, so it cannot drift from the id the
    training windows are built with. A mismatch would make every MASK token an
    out-of-distribution input at eval time only, which presents as "trains fine,
    doesn't generate".

    Uses the UNWRAPPED model on purpose: it must not be the DDP module, or the
    collectives DDP expects would deadlock against ranks that are not evaluating.

    autocast because under amp the adapter params are fp32 masters while the target
    stack is bf16, and the adapter concatenates its own K/V onto the target's -- the
    two have to meet in one dtype. This matches the training forward's numerics; a
    deployed checkpoint would instead have the adapter cast to bf16 outright, so a
    large gap here vs a --no-amp run would indicate a dtype artifact.
    """
    v6.eval()
    L_max = max(len(p_) for p_ in prompts)
    cache = L_max + max_new + K + 16
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if amp
           else torch.autocast("cuda", enabled=False))
    # Stop markers matter here, not just cosmetically: a base model never emits EOS on
    # a plain prompt, so without them the eval decodes to max_new and the adapter is
    # scored on tokens past where the training completions were truncated.
    sc = StopChecker(tok, stops, len(prompts)) if stops else None
    # decode_spec: left-aligned per-row frontiers, O(K) pack, no compaction. The cache
    # bound L_max+max_new+K+16 satisfies its +2K requirement.
    with ctx:
        comps, t = decode_spec(
            v6, v6.forward_spec, prompts, mask_id, K, n_mask, max_new,
            tok.eos_token_id, device, model_dtype, cache,
            prompt_pad_len=L_max, stop_checker=sc, collect_timings=True)
    v6.train()
    return comps, t


def load_eval_prompts(path, tok, n, max_len, enable_thinking=False):
    """First n chat-templated prompts, from a JSONL of raw questions or GSM8K test.

    Deterministic and FIXED across the run so the acceptance number is comparable
    step to step rather than drifting with the sample.

    Honours a per-record `thinking` field (falling back to enable_thinking when absent),
    exactly as load_completions does -- so a MIXED val (thinking code + non-thinking math)
    renders each prompt in its own mode. A single enable_thinking flag would mis-render half a
    mixed set (the empty-<think> injection that collapses acceptance).
    """
    raws = []                                    # (question, thinking) pairs
    if path:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                q = rec.get("prompt") or rec.get("question") or rec.get("text")
                think = rec.get("thinking")
                raws.append((q, enable_thinking if think is None else bool(think)))
                if len(raws) >= n:
                    break
    else:
        from datasets import load_dataset
        ds = load_dataset("gsm8k", "main", split="test")
        raws = [(ds[i]["question"], enable_thinking) for i in range(min(n, len(ds)))]
    out = []
    for q, think in raws:
        ids = tok.encode(format_prompt(tok, q, think), add_special_tokens=False)
        out.append(ids[:max_len])
    return out



class AnchorCycler:
    """Exhaustive shuffled cycle over EVERY valid anchor of every sequence.

    Random sampling covers all anchors only in expectation. That is not good enough,
    because inference windows land at positions determined by ACCEPTANCE -- unknowable
    in advance -- so any anchor the adapter never trained on is a position it has never
    seen. Partial coverage caps real-decode acceptance even when teacher-forced acc_len
    is saturated.

    So: each sequence gets a shuffled permutation of its valid anchors and a cursor.
    take() hands out the next A, reshuffling on wrap. Every anchor is therefore visited
    exactly once per pass, with zero variance -- and coverage() reports it so it is
    checked rather than assumed.

    Valid anchors are [max(prompt_len-1, 0), real_len-1-n_spec] -- completion-only, and
    far enough from the end that all n_spec labels exist. See sample_anchors.
    """

    def __init__(self, sequences, n_spec: int, gen: torch.Generator):
        self.gen = gen
        self.valid, self.order, self.cursor, self.seen = [], [], [], []
        for seq, prompt_len in sequences:
            lo = max(prompt_len - 1, 0)
            hi = seq.shape[0] - 1 - n_spec
            v = torch.arange(lo, hi + 1) if hi >= lo else torch.empty(0, dtype=torch.long)
            self.valid.append(v)
            self.order.append(self._shuffle(v.numel()))
            self.cursor.append(0)
            self.seen.append(torch.zeros(v.numel(), dtype=torch.bool))

    def _shuffle(self, n):
        return torch.randperm(n, generator=self.gen) if n else torch.empty(0, dtype=torch.long)

    def take(self, i: int, A: int):
        """Next A anchors for sequence i, or None if it admits no valid window."""
        v = self.valid[i]
        if v.numel() == 0:
            return None
        out = []
        while len(out) < A:
            if self.cursor[i] >= self.order[i].numel():
                self.order[i] = self._shuffle(v.numel())
                self.cursor[i] = 0
            k = self.order[i][self.cursor[i]]
            self.cursor[i] += 1
            self.seen[i][k] = True
            out.append(v[k])
            # a sequence with fewer valid anchors than A repeats within the batch
            # rather than changing the tensor shape
        return torch.stack(out)

    def coverage(self):
        """(anchors visited at least once, total valid anchors) across all sequences."""
        tot = sum(int(v.numel()) for v in self.valid)
        seen = sum(int(s.sum()) for s in self.seen)
        return seen, tot

    def untouched_rows(self):
        return sum(1 for v in self.valid if v.numel() == 0)


def source_coverage(cycler, sources):
    """Per-benchmark anchor coverage: {source: (seen, total, frac)}.

    The aggregate cov% is dominated by the many short GSM8K sequences, so it can read 100%
    while a long benchmark (AIME/MATH, ~1000+ anchors/seq) still has an uncovered tail. For a
    checkpoint that is a TRUE simultaneous upper bound on every test set, each source must
    independently reach 100% -- this is how you verify that, rather than trusting the round.
    """
    agg = {}
    for i, src in enumerate(sources):
        seen = int(cycler.seen[i].sum())
        tot = int(cycler.valid[i].numel())
        s_seen, s_tot = agg.get(src, (0, 0))
        agg[src] = (s_seen + seen, s_tot + tot)
    return {src: (se, to, se / max(to, 1)) for src, (se, to) in agg.items()}


def lr_at(step: int, total: int, base: float, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def setup_distributed():
    if "RANK" not in os.environ:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return 0, 1, 0, dev
    # 60 min: the real-acceptance eval runs on rank 0 while every other rank waits
    # in a barrier. The default timeout would abort a healthy job mid-eval.
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    return rank, world, local, torch.device(f"cuda:{local}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", required=True,
                   help="JSONL of {'prompt': raw question, 'completion': str}. Should be the "
                        "TARGET's own greedy generations -- the adapter's job is to predict what "
                        "THIS model would say, so raw corpus text trains the wrong distribution.")
    p.add_argument("--val-data", default=None)
    p.add_argument("--n-adapter-layers", type=int, default=8)
    p.add_argument("--adapter-q-heads", type=int, default=8)
    p.add_argument("--adapter-mlp-rank", type=int, default=256)
    p.add_argument("--adapter-depth-map", type=int, nargs="+", default=None)
    p.add_argument("--window-size", type=int, default=4, help="K, verify width at inference")
    p.add_argument("--attn-window", type=int, default=0,
                   help="If >0, the adapter reads only the last N context tokens per anchor "
                        "(a SLIDING WINDOW), instead of the whole prefix. Makes the draft read "
                        "O(N) instead of O(context). MUST match inference (vLLM DS_DRAFT_WINDOW / "
                        "the eager _paged_attend window). 0 = full read (default). NOT K.")
    p.add_argument("--n-mask", type=int, default=4,
                   help="Adapter slots INCLUDING slot 0 (the correction). n_spec = n_mask-1 "
                        "slots get a loss. Must match the decode loop's n_mask.")
    p.add_argument("--anchors-per-seq", type=int, default=16,
                   help="A: independent windows per sequence per target forward. The whole point "
                        "of this script -- A=16 gives 16x the training signal for one target "
                        "forward. Memory scales as B*A*n_spec*vocab for the logits (B=4, A=16, "
                        "n_spec=3, vocab=152k -> ~58MB bf16, ~175MB with the fp32 CE upcast).")
    p.add_argument("--batch-size", type=int, default=4, help="sequences per rank per step")
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--stream", action="store_true",
                   help="INLINE tokenization: read the data file lazily and tokenize per batch "
                        "instead of tokenizing the whole file upfront. For large datasets "
                        "this makes startup instant and keeps RAM "
                        "bounded, at the cost of the AnchorCycler's exhaustive coverage -- "
                        "anchors are sampled randomly (fine when the stream is far larger than "
                        "the step budget).")
    p.add_argument("--stream-buffer", type=int, default=50000,
                   help="shuffle-buffer size (lines) for --stream; RAM is this many raw lines, "
                        "not the whole file.")
    p.add_argument("--assume-thinking", action="store_true",
                   help="FALLBACK ONLY, for completion records without a per-record "
                        "'thinking' field (gen_completions.py always writes it). Records that "
                        "HAVE the field always use it, so this cannot mislabel them. Note the "
                        "default --max-seq-len truncates much of a typical thinking completion, "
                        "so raise it when training on thinking data.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--objective", default="allmask", choices=["allmask", "diffusion", "distill"],
                   help="allmask: the decode condition, CE on all slots (default). diffusion: "
                        "random per-anchor reveal ratio, CE on masked slots. distill: "
                        "consistency distillation toward a partially revealed teacher pass "
                        "(continue from an SFT checkpoint with --resume-adapter, LR ~3e-5).")
    p.add_argument("--reveal-prob", type=float, default=None,
                   help="diffusion only: fixed per-slot reveal probability instead of r~U(0,1).")
    p.add_argument("--lambda-sc", type=float, default=1.0,
                   help="distill only: weight on KL(student || teacher).")
    p.add_argument("--lambda-ce", type=float, default=0.1,
                   help="distill only: weight on CE(student, labels).")
    p.add_argument("--max-n-late", type=int, default=-1,
                   help="distill only: teacher masked slots; -1 ramps 0 -> n_spec-1 over the run.")
    p.add_argument("--slot-weights", type=float, nargs="+", default=None,
                   help="Per-slot CE weights, length n_spec. Slots are NOT equally valuable: "
                        "n_emit>=2 needs slot 0 (position P+1) correct, so it gates everything "
                        "downstream and later slots only pay off conditional on it. Default is "
                        "uniform -- start there and read the per-slot metrics before reweighting.")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--no-amp", action="store_true",
                   help="Keep adapter params in --dtype instead of fp32-master + autocast. bf16 "
                        "Adam moments lose precision on a 99.7M-param stack trained from random "
                        "init, so the default (fp32 params, bf16 autocast compute) is safer.")
    p.add_argument("--eval-every", type=int, default=1000,
                   help="Run the REAL decode loop this often (0 = off). Teacher-forced acc_len is "
                        "an UPPER BOUND -- it never pays for a rejection changing later context, "
                        "and it feeds the adapter the true prefix instead of its own drafts. This "
                        "is the number that maps to actual speedup.")
    p.add_argument("--eval-batch", type=int, default=64,
                   help="Prompts per acceptance eval. Default 64, the batch size "
                        "SPEC_AR_COST_RATIO corresponds to, so the estimated speedup uses a "
                        "consistent batch. Costs ~3.4GB of StaticCache at K=4/36 layers.")
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--eval-stop", nargs="*", default=None,
                   help="Stop markers for the in-training acceptance eval. Defaults to the same "
                        "set training/sft/gen_completions.py truncates on when --prompt-style resolves to plain. "
                        "Pass with no values to disable.")
    p.add_argument("--eval-prompts", default=None,
                   help="JSONL of raw questions for the acceptance eval. Defaults to GSM8K test. "
                        "Prefer HELD-OUT prompts: acceptance on the training prompts would "
                        "measure memorization, which is what a small-subset sanity check is for.")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompt-style", default="auto", choices=["auto", "chat", "plain"],
                   help="auto = chat if the tokenizer has a template, else plain. Qwen3-4B-Base has "
                        "NO chat template, so it needs plain ('Question: ...\\nAnswer:'). MUST match "
                        "whatever training/sft/gen_completions.py used, or the adapter trains on a context "
                        "inference never produces.")
    p.add_argument("--attn-impl", default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument("--resume-adapter", default=None,
                   help="Load adapter weights from a previous run's step_N/adapter.pt and continue. "
                        "Weights only -- the LR schedule RESTARTS (with its own warmup), which is "
                        "what you want for a second phase: a fresh cosine over the new step budget "
                        "rather than resuming a decayed tail. Pass --resume-optim to also restore "
                        "Adam moments.")
    p.add_argument("--resume-optim", default=None,
                   help="Optional optim.pt alongside --resume-adapter, to restore Adam moments.")
    p.add_argument("--eval2-prompts", default="",
                   help="A SECOND eval set, logged as real2/*. Use 'gsm8k' for GSM8K test, or a "
                        "JSONL path. Tracking an out-of-distribution set alongside the in-"
                        "distribution val set is how you see generalization separately from fit.")
    p.add_argument("--eval2-name", default="gsm8k", help="label for the second eval set in logs")
    p.add_argument("--eval-sources", nargs="*", default=[],
                   help="Extra prompt JSONLs, each logged separately as real/<stem>/acc_len for "
                        "PER-BENCHMARK real-decode curves. Point at the per_bench/*.jsonl split "
                        "so you can watch acceptance rise on gsm8k / MATH / aime independently, "
                        "not just the single --eval-prompts set. --eval-source-n prompts each.")
    p.add_argument("--eval-source-n", type=int, default=24,
                   help="prompts per --eval-sources file (AIME only has 30, so keep it small; "
                        "real decode is the expensive part of an eval).")
    p.add_argument("--eval-thinking", action="store_true",
                   help="Render eval prompts in THINKING mode (enable_thinking=True: assistant "
                        "turn opens with no pre-filled <think></think>, so the model generates "
                        "the reasoning). MUST match the training data's mode -- for a "
                        "thinking:true dataset, a non-thinking eval prompt renders a different "
                        "context than training and the acceptance number collapses even though "
                        "training was fine. Pair with a large --eval-max-new-tokens (thinking "
                        "completions are long).")
    p.add_argument("--wandb-project", default=None,
                   help="Enables wandb logging when set. Rank 0 only.")
    p.add_argument("--wandb-name", default=None)
    p.add_argument("--wandb-entity", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    # BEFORE ANYTHING CONSTRUCTS A CACHE. transformers 5.x renamed the per-layer cache
    # tensors (kv.key_cache[i] -> kv.layers[i].keys). extract_kv here handles both layouts,
    # but inference/dstreamer/decode_spec.py reads the old names directly, so without this
    # the first real-decode eval fails with "'StaticCache' object has no attribute
    # 'key_cache'". install_kv_compat restores the old names on 5.x and is a no-op on
    # 4.51.0, so calling it unconditionally is safe. See inference/dstreamer/_kv_compat.py.
    from inference.dstreamer._kv_compat import install_kv_compat
    _kv_patched = install_kv_compat()
    rank, world, local, device = setup_distributed()
    is_main = rank == 0
    if is_main and _kv_patched:
        import transformers as _tf
        print(f"[compat] transformers {_tf.__version__}: patched key_cache/value_cache back "
              f"onto the 5.x cache classes", flush=True)
    n_spec = args.n_mask - 1
    assert n_spec >= 1, f"n_mask={args.n_mask} leaves no speculative slot"
    assert n_spec <= args.window_size - 1, (
        f"n_mask={args.n_mask} gives {n_spec} speculative slots but K={args.window_size} can only "
        f"verify {args.window_size - 1} of them -- the extra slots would be trained and then "
        f"discarded at inference (see n_spec_used in inference/dstreamer/decode_spec.py)")
    if args.slot_weights is not None:
        assert len(args.slot_weights) == n_spec, (
            f"--slot-weights needs {n_spec} values, got {len(args.slot_weights)}")

    torch.manual_seed(args.seed + rank)
    model_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    amp = (not args.no_amp) and model_dtype == torch.bfloat16
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    global PROMPT_STYLE
    PROMPT_STYLE = args.prompt_style
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    v6 = DiffSpecQwen3ForCausalLM.from_pretrained(
        args.model, n_adapter_layers=args.n_adapter_layers,
        adapter_depth_map=args.adapter_depth_map,
        adapter_mlp_rank=args.adapter_mlp_rank, adapter_q_heads=args.adapter_q_heads,
        torch_dtype=model_dtype, attn_implementation=args.attn_impl,
    ).to(device)
    v6.freeze_base_model()
    n_layers = v6.config.num_hidden_layers

    mask_id = tok.convert_tokens_to_ids("[MASK]")
    if mask_id is None or mask_id == tok.unk_token_id:
        # Same fallback the decode loop and the inference benchmarks use. It MUST agree with
        # them: the adapter learns "this id means empty slot", so a different id at
        # inference makes every mask token an out-of-distribution input.
        mask_id = v6.config.vocab_size - 1

    if amp:
        # fp32 master weights for the trainable stack only; autocast casts them to
        # bf16 per-op for the matmuls, so activations and the concat with the bf16
        # target KV stay bf16.
        for n, prm in v6.named_parameters():
            if prm.requires_grad:
                prm.data = prm.data.float()

    if args.resume_adapter:
        ck = torch.load(args.resume_adapter, map_location="cpu")
        sd = ck.get("adapter", ck)
        loaded = [k for k in sd if ".adapter_layers." in k or k.startswith("model.adapter_norm")]
        assert loaded, (
            f"{args.resume_adapter} holds no adapter keys -- expected names containing "
            f"'.adapter_layers.' or starting with 'model.adapter_norm'; got {list(sd)[:3]}")
        # strict=False because the checkpoint holds ONLY the adapter (the target stack comes
        # from from_pretrained), so nothing would complain if the names did not match at all
        # -- hence the assert above.
        _, unexpected = v6.load_state_dict(sd, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        if amp:
            for _, prm in v6.named_parameters():
                if prm.requires_grad:
                    prm.data = prm.data.float()
        if is_main:
            print(f"[train] RESUMED {len(loaded)} adapter tensors from {args.resume_adapter}"
                  + (f" (was step {ck['step']})" if isinstance(ck, dict) and "step" in ck else ""),
                  flush=True)

    trainable = [p_ for p_ in v6.parameters() if p_.requires_grad]
    n_train = sum(p_.numel() for p_ in trainable)
    step_mod = V6AdapterTrainStep(v6)
    if world > 1:
        step_mod = DDP(step_mod, device_ids=[local] if device.type == "cuda" else None,
                       find_unused_parameters=False)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95))
    if args.resume_optim:
        opt.load_state_dict(torch.load(args.resume_optim, map_location="cpu"))
        if is_main:
            print(f"[train] restored Adam moments from {args.resume_optim}", flush=True)

    rec_iter = None
    train_seqs = n_short = train_sources = None
    if args.stream:
        import random as _random
        rec_iter = _iter_jsonl_shuffled(args.data, args.stream_buffer,
                                        _random.Random(args.seed + rank))
        if is_main:
            print(f"[train] STREAMING (inline tokenization) from {args.data}: tokenizing per "
                  f"batch, shuffle buffer {args.stream_buffer} lines, random anchors "
                  f"(no exhaustive coverage).", flush=True)
    else:
        train_seqs, n_short, train_sources = load_completions(args.data, tok, args.max_seq_len,
                                              args.assume_thinking, collect_sources=True)
    val_seqs = None
    if args.val_data:
        val_seqs, _ = load_completions(args.val_data, tok, args.max_seq_len,
                                       args.assume_thinking)
    eval2_prompts = None
    if args.eval_every and args.eval2_prompts:
        src = None if args.eval2_prompts == "gsm8k" else args.eval2_prompts
        eval2_prompts = load_eval_prompts(src, tok, args.eval_batch, args.max_seq_len,
                                          enable_thinking=args.eval_thinking)
        if is_main:
            print(f"[train] second eval set '{args.eval2_name}': {len(eval2_prompts)} prompts "
                  f"from {args.eval2_prompts}", flush=True)
    eval_prompts = None
    if args.eval_every:
        eval_prompts = load_eval_prompts(
            args.eval_prompts, tok, args.eval_batch, args.max_seq_len,
            enable_thinking=args.eval_thinking)
        assert eval_prompts, "--eval-every is on but no eval prompts loaded"
        eval_stops = (DEFAULT_STOPS
                      if args.eval_stop is None and _resolve_style(tok, args.prompt_style) == "plain"
                      else (args.eval_stop or []))
        if is_main:
            print(f"[train] eval stop markers: "
                  f"{eval_stops if eval_stops else 'NONE (eval runs to --eval-max-new-tokens)'}",
                  flush=True)

    eval_source_sets = []
    if args.eval_every and args.eval_sources:
        from pathlib import Path as _Path
        for f in args.eval_sources:
            prm = load_eval_prompts(f, tok, args.eval_source_n, args.max_seq_len,
                                    enable_thinking=args.eval_thinking)
            if prm:
                eval_source_sets.append((_Path(f).stem, prm))
        if is_main:
            print(f"[train] per-source eval sets: "
                  + ", ".join(f"{n}({len(p)})" for n, p in eval_source_sets), flush=True)

    if is_main:
        print(f"[train] {_describe_prompt(tok, args.prompt_style)}", flush=True)
        print(f"[train] {args.model}  adapter: {args.n_adapter_layers} layers, "
              f"depth_map={v6.model.adapter_depth_map}, q_heads={args.adapter_q_heads}, "
              f"rank={args.adapter_mlp_rank}  -> {n_train/1e6:.1f}M trainable", flush=True)
        print(f"[train] K={args.window_size} n_mask={args.n_mask} (n_spec={n_spec})  "
              f"A={args.anchors_per_seq} anchors/seq  batch={args.batch_size}/rank x {world} ranks",
              flush=True)
        if args.stream:
            print(f"[train] data: streaming from {args.data}  mask_token_id={mask_id}", flush=True)
        else:
            print(f"[train] data: {len(train_seqs)} sequences ({n_short} dropped: completion did "
                  f"not survive --max-seq-len {args.max_seq_len})  mask_token_id={mask_id}",
                  flush=True)
        print(f"[train] windows/step = {args.batch_size*args.anchors_per_seq*world} "
              f"({args.batch_size*args.anchors_per_seq*world*n_spec} label tokens) from "
              f"{args.batch_size*world} target forwards", flush=True)
        print(f"[train] amp={amp} (params fp32, compute bf16)" if amp else
              f"[train] amp=off, everything in {args.dtype}", flush=True)

    wb = None
    if args.wandb_project and is_main:
        import wandb
        # Rank 0 only: every rank calling init would create world_size runs, and the
        # gradients are already synced so the metrics are identical anyway.
        wb = wandb.init(project=args.wandb_project, name=args.wandb_name,
                        entity=args.wandb_entity,
                        config=vars(args) | {"n_trainable": n_train,
                                             "world_size": world,
                                             "windows_per_step":
                                                 args.batch_size * args.anchors_per_seq * world})

    gen = torch.Generator().manual_seed(args.seed + 1234 * (rank + 1))
    order, cycler, cursor = None, None, 0
    if not args.stream:
        order = torch.randperm(len(train_seqs), generator=gen).tolist()
        cycler = AnchorCycler(train_seqs, n_spec, gen)
        _seen0, _tot0 = cycler.coverage()
        if is_main:
            print(f"[train] anchors: {_tot0} valid across {len(train_seqs)} sequences "
                  f"({_tot0/max(len(train_seqs),1):.0f}/seq); {cycler.untouched_rows()} sequences "
                  f"admit none. Cycled EXHAUSTIVELY -- every anchor visited once per pass, "
                  f"{args.anchors_per_seq} per sequence per step, so a full pass takes "
                  f"~{_tot0/max(args.anchors_per_seq*len(train_seqs),1):.0f} steps.", flush=True)
    slot_w = (torch.tensor(args.slot_weights, dtype=torch.float32, device=device)
              if args.slot_weights else None)

    def make_batch(seqs, want, g, cyc=None):
        """A padded batch plus its anchors, skipping sequences with no valid window.

        cyc: an AnchorCycler for `seqs`, which guarantees every anchor of every sequence
        is visited (see its docstring -- partial coverage caps real acceptance). Falls
        back to random sampling when None,
        which is fine for the val spot-check where coverage does not matter.
        """
        nonlocal cursor
        picked = []
        tries = 0
        while len(picked) < want and tries < 20 * want:
            tries += 1
            if seqs is train_seqs:
                if cursor >= len(order):
                    order[:] = torch.randperm(len(seqs), generator=g).tolist()
                    cursor = 0
                idx = order[cursor]
                cursor += 1
            else:
                idx = int(torch.randint(0, len(seqs), (1,), generator=g).item())
            s, pl = seqs[idx]
            a = (cyc.take(idx, args.anchors_per_seq) if cyc is not None
                 else sample_anchors(pl, s.shape[0], n_spec, args.anchors_per_seq, g))
            if a is not None:
                picked.append((s, a))
        if len(picked) < want:
            return None
        L = max(s.shape[0] for s, _ in picked)
        # RIGHT padding: with a causal target forward, every real position j only
        # ever attends to [0, j], all of which are real, so padding cannot leak in
        # and no padding-aware attention mask is needed. Padding positions produce
        # garbage KV, but anchors only reference columns < p <= real_len-1-n_spec,
        # so it is never read. (Left padding, which inference uses, would instead
        # need a per-row start offset in every mask.)
        ids = torch.full((len(picked), L), tok.pad_token_id, dtype=torch.long)
        for i, (s, _) in enumerate(picked):
            ids[i, :s.shape[0]] = s
        anchors = torch.stack([a for _, a in picked])
        return ids.to(device), anchors.to(device), L

    def make_batch_stream(want, g):
        """Inline-tokenized batch for --stream: pull raw records from rec_iter, tokenize on the
        fly (per-record thinking, same as load_completions), sample anchors randomly. No
        AnchorCycler -- over a large stream, uniform anchors cover positions in expectation."""
        picked, tries = [], 0
        while len(picked) < want and tries < 50 * want:
            tries += 1
            rec = next(rec_iter)
            q = rec.get("prompt") or rec.get("question") or rec.get("text")
            comp = rec.get("completion")
            if q is None or comp is None:
                continue
            think = rec.get("thinking")
            think = args.assume_thinking if think is None else bool(think)
            fp = format_prompt(tok, q, think)
            prompt_len = len(tok.encode(fp, add_special_tokens=False))
            ids = tok.encode(fp + comp, add_special_tokens=False)[:args.max_seq_len]
            if len(ids) <= prompt_len:
                continue                       # nothing of the completion survived truncation
            s = torch.tensor(ids, dtype=torch.long)
            a = sample_anchors(min(prompt_len, len(ids)), s.shape[0], n_spec,
                               args.anchors_per_seq, g)
            if a is not None:
                picked.append((s, a))
        if len(picked) < want:
            return None
        L = max(s.shape[0] for s, _ in picked)
        ids_b = torch.full((len(picked), L), tok.pad_token_id, dtype=torch.long)
        for i, (s, _) in enumerate(picked):
            ids_b[i, :s.shape[0]] = s
        anchors = torch.stack([a for _, a in picked])
        return ids_b.to(device), anchors.to(device), L

    bare_mod = step_mod.module if isinstance(step_mod, DDP) else step_mod
    step_now = 0

    def run_step(batch, train: bool):
        ids_seq, anchors, L = batch
        a_ids, a_pos, a_mask, labels, keep = build_multi_anchor_inputs(
            ids_seq, anchors, args.n_mask, mask_id, L, model_dtype,
            attn_window=args.attn_window)

        # Target: frozen, no grad, OUTSIDE DDP. logits_to_keep=1 so the 152k-wide
        # lm_head runs on one position instead of all L (we only want the KV).
        with torch.no_grad():
            kv = DynamicCache()
            v6(input_ids=ids_seq,
               position_ids=torch.arange(L, device=device).unsqueeze(0).expand(ids_seq.shape[0], -1),
               past_key_values=kv, use_cache=True, logits_to_keep=1)
            keys, values = extract_kv(kv, n_layers)
        assert keys[0].shape[2] == L, (
            f"target KV width {keys[0].shape[2]} != L {L}; the adapter mask's target region "
            f"is built for L columns and would be misaligned")

        ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if amp
               else torch.autocast("cuda", enabled=False))
        B, A = anchors.shape
        extra = {}

        def ce(logits_rows, label_rows, w_rows):
            per = F.cross_entropy(logits_rows.float(), label_rows, reduction="none")
            if w_rows is None:
                return global_mean(per.sum(), float(per.numel()), world, train)
            return global_mean((per * w_rows).sum(), float(w_rows.sum().item()), world, train)

        def slot_rows(sel):
            return None if slot_w is None else slot_w.view(1, 1, n_spec).expand(B, A, n_spec)[sel]

        if args.objective == "allmask":
            with ctx:
                logits = step_mod(a_ids, a_pos, a_mask, keys, values, keep)
            lg = logits.float().reshape(B * A * n_spec, -1)
            lb = labels.reshape(B * A * n_spec)
            if slot_w is None:
                loss = F.cross_entropy(lg, lb)
            else:
                per = F.cross_entropy(lg, lb, reduction="none").view(B, A, n_spec)
                loss = (per * slot_w).sum() / (B * A * slot_w.sum())
            diag = window_diagnostics(logits.detach(), labels, n_spec)
            return loss, diag, extra

        if args.objective == "diffusion":
            reveal = sample_diffusion_reveal(B, A, n_spec, gen, args.reveal_prob).to(device)
            sel = ~reveal                                    # loss on masked slots only
            r_ids, _, _, _, _ = build_multi_anchor_inputs(
                ids_seq, anchors, args.n_mask, mask_id, L, model_dtype,
                attn_window=args.attn_window, reveal=reveal)
            with ctx:
                rows = step_mod(r_ids, a_pos, a_mask, keys, values, keep, sel)
            loss = ce(rows, labels[sel], slot_rows(sel))
            # Diagnostics always on the ALL-MASK condition: the training batch has revealed
            # neighbours and would inflate acc_len.
            with torch.no_grad(), ctx:
                diag = window_diagnostics(
                    bare_mod(a_ids, a_pos, a_mask, keys, values, keep), labels, n_spec)
            extra["reveal"] = reveal.float().mean().item()
            return loss, diag, extra

        # distill
        mnl = (max_n_late_at(step_now, args.steps, n_spec) if args.max_n_late < 0
               else min(args.max_n_late, n_spec - 1))
        late_reveal = sample_late_reveal(B, A, n_spec, mnl, gen).to(device)
        pos2 = ~late_reveal                  # masked in the teacher AND (all-mask) student
        l_ids, _, _, _, _ = build_multi_anchor_inputs(
            ids_seq, anchors, args.n_mask, mask_id, L, model_dtype,
            attn_window=args.attn_window, reveal=late_reveal)
        with torch.no_grad(), ctx:           # teacher: same weights, no grad, bare module
            late_rows = bare_mod(l_ids, a_pos, a_mask, keys, values, keep, pos2).detach()
        with ctx:                            # student: the inference condition
            early = step_mod(a_ids, a_pos, a_mask, keys, values, keep)
        sel_all = torch.ones(B, A, n_spec, dtype=torch.bool, device=device)
        loss_ce = ce(early.reshape(B * A * n_spec, -1), labels.reshape(-1), slot_rows(sel_all))
        n_pos2 = int(pos2.sum().item())
        if n_pos2 > 0:
            early_rows = early.reshape(B * A * n_spec, -1)[pos2.reshape(-1)].float()
            kl_sum = F.kl_div(F.log_softmax(early_rows, dim=-1),
                              F.softmax(late_rows.float(), dim=-1), reduction="none").sum()
        else:
            kl_sum = torch.zeros((), dtype=torch.float32, device=device)
        # called on every rank even when n_pos2 == 0, so the all_reduce never deadlocks
        loss_sc = global_mean(kl_sum, float(n_pos2), world, train)
        loss = args.lambda_sc * loss_sc + args.lambda_ce * loss_ce
        diag = window_diagnostics(early.detach(), labels, n_spec)
        extra.update(sc=loss_sc.item(), ce=loss_ce.item(), n_late=mnl)
        return loss, diag, extra

    t0 = time.perf_counter()
    ema = None
    for step in range(args.steps):
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)

        batch = (make_batch_stream(args.batch_size, gen) if args.stream
                 else make_batch(train_seqs, args.batch_size, gen, cycler))
        if batch is None:
            if is_main:
                print(f"[train] step {step}: could not assemble a batch; check --max-seq-len "
                      f"and n_spec against the data's completion lengths", flush=True)
            break

        step_mod.train()
        step_now = step
        loss, diag, extra = run_step(batch, True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        opt.step()

        l = loss.item()
        ema = l if ema is None else 0.98 * ema + 0.02 * l
        if is_main and step % args.log_every == 0:
            proj = (1 + diag["acc_len"]) / SPEC_AR_COST_RATIO
            cov_str = (f"  cov {100*cycler.coverage()[0]/max(cycler.coverage()[1],1):.2f}%"
                       if cycler is not None else "")
            print(f"[{step:6d}] loss {l:.4f} (ema {ema:.4f})  acc_len {diag['acc_len']:.3f}/{n_spec}"
                  f"  -> proj {proj:.2f}x   p={['%.3f'%x for x in diag['slot_prob']]}"
                  f"  acc={['%.3f'%x for x in diag['slot_acc']]}"
                  f"  lr {opt.param_groups[0]['lr']:.2e}  |g| {gnorm:.2f}"
                  f"  {time.perf_counter()-t0:.0f}s{cov_str}"
                  + "".join(f"  {k} {v:.4g}" for k, v in extra.items()), flush=True)
            # PER-SOURCE coverage: the aggregate above hides a long benchmark's uncovered tail
            # behind the many short GSM8K sequences. For a checkpoint that is a simultaneous
            # upper bound on every test set, each source must independently reach 100.00%.
            # (Eager path only -- streaming has no AnchorCycler / per-source tallies.)
            if cycler is not None and step % (args.log_every * 20) == 0:
                sc = source_coverage(cycler, train_sources)
                print("         per-source cov: "
                      + "  ".join(f"{s.split('/')[-1]} {f*100:.1f}% ({se}/{to})"
                                  for s, (se, to, f) in sorted(sc.items())), flush=True)
            if wb:
                _log = {"loss": l, "loss_ema": ema, "grad_norm": float(gnorm),
                        "lr": opt.param_groups[0]["lr"],
                        "train/acc_len": diag["acc_len"], "train/proj_speedup": proj,
                        **{f"train/slot{i}_prob": v for i, v in enumerate(diag["slot_prob"])},
                        **{f"train/slot{i}_acc": v for i, v in enumerate(diag["slot_acc"])}}
                if cycler is not None:
                    # fraction of ALL valid anchors trained at least once (exhaustive path only).
                    _log["train/anchor_coverage"] = (
                        cycler.coverage()[0] / max(cycler.coverage()[1], 1))
                wb.log(_log, step=step)

        if val_seqs and args.val_every and step > 0 and step % args.val_every == 0:
            step_mod.eval()
            with torch.no_grad():
                vb = make_batch(val_seqs, args.batch_size, gen)
                if vb is not None:
                    vl, vd, _ = run_step(vb, False)
                    if is_main:
                        print(f"[{step:6d}] VAL loss {vl.item():.4f}  "
                              f"acc_len {vd['acc_len']:.3f}  "
                              f"p={['%.3f'%x for x in vd['slot_prob']]}", flush=True)
                    if wb:
                        wb.log({"val/loss": vl.item(), "val/acc_len": vd["acc_len"],
                                **{f"val/slot{i}_prob": v
                                   for i, v in enumerate(vd["slot_prob"])}}, step=step)
            step_mod.train()

        # REAL acceptance: rank 0 only, everyone else waits. Rank 0 alone because
        # decode_spec is not written for DDP and because a per-rank shard
        # would give each rank a different window count, so the numbers would not be
        # comparable. The barrier is what keeps the ranks in step; NCCL's timeout is
        # raised to 60 min in setup_distributed for exactly this wait.
        if args.eval_every and step > 0 and step % args.eval_every == 0:
            if is_main:
                _, et = real_acceptance_eval(
                    v6, eval_prompts, tok, mask_id, args.window_size, args.n_mask,
                    args.eval_max_new_tokens, device, model_dtype, amp,
                    stops=eval_stops)
                acc = et["mean_accept_len"]
                proj = (1 + acc) / SPEC_AR_COST_RATIO
                print(f"[{step:6d}] REAL-DECODE acc_len {acc:.3f}/{n_spec}  -> {proj:.2f}x  "
                      f"| windows {et['n_windows']}  n_emit_hist={et['n_emit_hist']}  "
                      f"tok/s {et['total_tokens']/max(et['total_ms']/1000,1e-9):.1f}  "
                      f"| teacher-forced said {diag['acc_len']:.3f} "
                      f"(gap {diag['acc_len']-acc:+.3f})", flush=True)
                if wb:
                    wb.log({"real/acc_len": acc, "real/proj_speedup": proj,
                            "real/windows": et["n_windows"],
                            "real/tok_per_s": et["total_tokens"] / max(et["total_ms"]/1000, 1e-9),
                            "real/fallback_compactions": et["n_fallback_compactions"],
                            # teacher forcing never pays for a rejection changing later
                            # context, so this gap is the optimism of the training metric
                            "real/tf_gap": diag["acc_len"] - acc}, step=step)
                if eval2_prompts:
                    _, e2 = real_acceptance_eval(
                        v6, eval2_prompts, tok, mask_id, args.window_size, args.n_mask,
                        args.eval_max_new_tokens, device, model_dtype, amp, eval_stops)
                    a2 = e2["mean_accept_len"]
                    print(f"[{step:6d}] REAL-DECODE[{args.eval2_name}] acc_len {a2:.3f}/{n_spec}"
                          f"  -> {(1+a2)/SPEC_AR_COST_RATIO:.2f}x  | windows {e2['n_windows']}"
                          f"  (in-dist val said {acc:.3f}, gap {acc-a2:+.3f})", flush=True)
                    if wb:
                        wb.log({f"real2/acc_len": a2,
                                f"real2/proj_speedup": (1 + a2) / SPEC_AR_COST_RATIO,
                                # in-dist minus out-of-dist: generalization, tracked separately
                                # from fit so a rising val with a flat real2 is visible
                                f"real2/dist_gap": acc - a2}, step=step)
                if et["n_fallback_compactions"]:
                    print(f"[{step:6d}]   ({et['n_fallback_compactions']} fallback compactions "
                          f"of {et['n_windows']} windows)", flush=True)
                # PER-BENCHMARK real-decode acceptance: one curve per test set, so a rising
                # aggregate can't hide a benchmark that is NOT improving. A few prompts each
                # (--eval-source-n); real decode is the cost, so this is deliberately small.
                for _name, _prm in eval_source_sets:
                    _, es = real_acceptance_eval(
                        v6, _prm, tok, mask_id, args.window_size, args.n_mask,
                        args.eval_max_new_tokens, device, model_dtype, amp,
                        stops=eval_stops)
                    _a = es["mean_accept_len"]
                    print(f"[{step:6d}] REAL-DECODE[{_name}] acc_len {_a:.3f}/{n_spec}  -> "
                          f"{(1+_a)/SPEC_AR_COST_RATIO:.2f}x  | windows {es['n_windows']}", flush=True)
                    if wb:
                        wb.log({f"real/{_name}/acc_len": _a,
                                f"real/{_name}/proj_speedup": (1 + _a) / SPEC_AR_COST_RATIO},
                               step=step)
                # Each eval builds a fresh static KV cache (L_max+max_new+K+16); without
                # this the caching allocator holds the peak reserved block forever, so
                # GPU 0's memory ratchets up eval-by-eval (1-7 stay flat -- eval is rank-0
                # only) and rank 0 alone drifts toward OOM. Give it back to the training loop.
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if world > 1:
                dist.barrier()

        if is_main and args.save_every and step > 0 and step % args.save_every == 0:
            save(v6, opt, out_dir, step, args)

    if is_main:
        save(v6, opt, out_dir, args.steps, args)
        print(f"[train] done in {time.perf_counter()-t0:.0f}s", flush=True)
    if wb:
        wb.finish()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def save(v6, opt, out_dir: Path, step: int, args):
    """Adapter weights ONLY.

    The target stack is bit-identical to the base checkpoint (freeze_base_model
    guarantees it, and the verify path's losslessness depends on it), so saving it
    would multiply checkpoint size for nothing and invite a subtly-drifted copy
    being loaded later. Keys are stored under their full names so the state dict
    drops straight into a from_pretrained'd v6 with strict=False.
    """
    d = out_dir / f"step_{step}"
    d.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to(torch.float32).cpu()
          for k, v in v6.state_dict().items()
          if ".adapter_layers." in k or k.startswith("model.adapter_norm")}
    torch.save({"step": step, "adapter": sd, "config": vars(args)}, d / "adapter.pt")
    torch.save(opt.state_dict(), d / "optim.pt")
    print(f"[save] {d}  ({len(sd)} tensors, "
          f"{sum(v.numel() for v in sd.values())/1e6:.1f}M params)", flush=True)


if __name__ == "__main__":
    main()
