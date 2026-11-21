#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Base-policy RLVR (GRPO with a verifiable correctness reward) under FSDP2, with three
rollout modes:

    --mode ar      plain autoregressive rollout; the target trains, no adapter needed
    --mode frozen  lossless dStreamer rollout with a FROZEN adapter; the target trains
    --mode online  dStreamer rollout; the target trains AND the adapter trains online on
                   the same rollout, so acceptance tracks the moving target (DStreamer++)

Model: inference/dstreamer/modeling.py's DiffSpecQwen3ForCausalLM. The adapter only
ever proposes tokens; the target verifies every one, so `frozen` and `online` produce the
same completions `ar` would (`--verify-lossless-every` checks this against a shadow
rollout in the other mode, on the same weights and seed).

ONLINE ADAPTER TRAINING (--mode online)
  The target drifts under its own GRPO updates, so a frozen adapter's acceptance decays
  over training. --mode online counters that with a "ground-truth path" signal that costs no
  extra rollout:
    1. decode_spec's `spec_log` records, per window and row, the adapter's draft logits,
       the context, and `anchor_pos` -- where that window's draft lands in the final
       completion.
    2. After the rollout (build_ground_truth_pairs), completions[row][anchor_pos :
       anchor_pos + Ks] IS what the target generated there: an accepted draft token is
       identical to what plain AR would emit. reward_gt = number of real tokens;
       reward_draft = how many leading tokens of the adapter's own draft matched.
    3. adapter_window_loss = a GRPO preference loss over the group-of-2 [ground truth,
       original draft] with those rewards, plus `--kl-weight` x KL(target || adapter)
       at the same positions (target logits from one teacher-forced no_grad forward).
    4. Target and adapter use separate optimizers and separate backward passes.
  `--freeze-target` skips the target update (adapter-only training); `--single-prompt` pins
  every step to one prompt. Together they are the single-prompt sanity checks:
  acc_len should climb toward the window size, and with the target training, reward
  should climb too.

FSDP2 NOTES
  - FSDP2 shards parameters only. The KV cache is a plain per-rank tensor, and the
    decode loops make no collective calls, so they run unmodified on the wrapped model.
  - Default mesh is pure model-parallel (dp_size=1): every rank sees the same prompts
    and seed and computes the same rollout. This lowers memory per GPU; it does not
    parallelize generation.
  - fp32 throughout (MixedPrecisionPolicy with fp32 params and reduction).
  - forward_spec bypasses module __call__, and with it FSDP2's unshard/reshard hooks.
    Rollout wraps it in make_fsdp_spec_fn (unshard, call, reshard). The adapter's
    training step instead unshards after its no_grad target prefill and reshards only
    after backward (unsharded_for_adapter_backward) -- resharding on forward return
    frees weights that backward still needs.

Usage:
    PYTHONPATH=. torchrun --nproc_per_node=4 training/rlvr/train_rlvr.py \\
        --mode online --adapter-ckpt <path/to/adapter.pt> --steps 150 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from datasets import load_dataset
from torch.distributed._composable.fsdp import MixedPrecisionPolicy
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from transformers import AutoTokenizer, StaticCache

from common.fsdp2 import (
    get_device_mesh, init_distributed, parallelize_model, sync_model_across_dp_ranks,
)
from common.rewards import _extract_boxed, _extract_gsm8k_answer, _normalize_answer
from inference.dstreamer.accept import ctx_position_ids
from inference.dstreamer.benchmark_speedup import classify, load_adapter
from inference.dstreamer.contiguous_kv import ContiguousKV, make_pack_contiguous
from inference.dstreamer.decode_ar import decode_ar
from inference.dstreamer.decode_spec import decode_spec
from inference.dstreamer.masks import build_prefill_mask, build_serial_positions, build_span_adapter_mask
from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.prompt_format import format_prompt

MODES = ("ar", "frozen", "online")


def _is_adapter_param(name: str) -> bool:
    return ".adapter_layers." in name or name.startswith("model.adapter_norm")


def gsm8k_correct(text: str, gt_answer: str) -> bool:
    pred = _extract_gsm8k_answer(text)
    if pred is None:
        return False
    return _normalize_answer(pred) == _normalize_answer(gt_answer)


def dapo_correct(text: str, gt_answer: str) -> bool:
    """DAPO answers are boxed (the prompt asks for \\boxed{}), not GSM8K's '#### N'."""
    pred = _extract_boxed(text)
    if pred is None:
        return False
    return _normalize_answer(pred) == _normalize_answer(gt_answer)


def split_params(model, train_adapter: bool):
    """Partition parameters by name into (target_params, adapter_params).

    Call AFTER the FSDP2 wrap: fully_shard needs requires_grad=True on every parameter
    at wrap time, and it does not rename parameters. When the adapter does not train
    (--mode ar/frozen) its parameters are frozen so no gradient memory is spent on them.
    The shared embed_tokens/lm_head belong to the target partition; the adapter loss
    also writes gradient there, but optimizer_target.step() has already run for the
    step and the next zero_grad() discards it.
    """
    target_params, adapter_params = [], []
    for name, param in model.named_parameters():
        if _is_adapter_param(name):
            param.requires_grad = train_adapter
            adapter_params.append(param)
        else:
            param.requires_grad = True
            target_params.append(param)
    return target_params, adapter_params


def apply_warmup(optimizer, step: int, warmup_steps: int, target_lr: float) -> None:
    if step < warmup_steps:
        scale = (step + 1) / max(warmup_steps, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = target_lr * scale


def load_gsm8k_train(tok, prompt_style: str):
    ds = load_dataset("openai/gsm8k", "main", split="train")
    records = []
    for ex in ds:
        prompt = format_prompt(tok, ex["question"], prompt_style)
        ids = tok.encode(prompt, add_special_tokens=False)
        records.append((ids, _extract_gsm8k_answer(ex["answer"])))
    return records


def load_dapo_train(tok, enable_thinking: bool, dataset_path: str | None):
    """open-r1/DAPO-Math-17k-Processed ("en" subset): plain chat template with a
    boxed-answer system prompt."""
    from datasets import load_from_disk
    ds = load_from_disk(dataset_path) if dataset_path is not None else (
        load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split="train"))
    records = []
    for ex in ds:
        messages = [
            {"role": "system", "content": (
                "You are an expert mathematician. Solve the problem step by step. "
                "At the end, write your final answer exactly once as: \\boxed{your_answer}"
            )},
            {"role": "user", "content": ex["prompt"]},
        ]
        chat_kwargs = dict(tokenize=False, add_generation_prompt=True)
        try:
            prompt_text = tok.apply_chat_template(
                messages, **chat_kwargs, enable_thinking=enable_thinking)
        except TypeError:
            prompt_text = tok.apply_chat_template(messages, **chat_kwargs)
        ids = tok.encode(prompt_text, add_special_tokens=False)
        records.append((ids, ex["reward_model"]["ground_truth"]))
    return records


def rollout(mode, model, spec_fn, prompt_ids_list, mask_id, K, n_mask, max_new_tokens,
            eos_id, device, dtype, cache, L_max, temperature, seed):
    """Returns (completions, timing, emit_log, spec_log). emit_log is None for "ar";
    spec_log is only collected for "online" (it holds per-window draft logits on CPU).
    Every rank calls this with the same prompts and seed and gets the same result.
    """
    if mode == "ar":
        comps, timing = decode_ar(
            model, prompt_ids_list, max_new_tokens, eos_id, device, dtype,
            max_cache_len=cache, prompt_pad_len=L_max,
            temperature=temperature, seed=seed, collect_timings=True)
        return comps, timing, None, None
    holder = ContiguousKV(model.config, len(prompt_ids_list), cache, dtype, device)
    emit_log = []
    spec_log = [] if mode == "online" else None
    comps, timing = decode_spec(
        model, spec_fn, prompt_ids_list, mask_id, K, n_mask, max_new_tokens,
        eos_id, device, dtype, cache, prompt_pad_len=L_max,
        kv=holder.kv, packer=make_pack_contiguous(holder.buf, "gather"),
        temperature=temperature, seed=seed, collect_timings=True,
        emit_log=emit_log, spec_log=spec_log)
    return comps, timing, emit_log, spec_log


def real_window_counts(completions, emit_log):
    """Per row, how many emit_log windows are real (before that row finished); later
    windows are filler logged for rows that were already done."""
    counts = []
    for b, comp in enumerate(completions):
        cum, n_real = 0, 0
        for window in emit_log:
            if cum >= len(comp):
                break
            cum += window[b]
            n_real += 1
        counts.append(n_real)
    return counts


def per_row_acc_len(completions, emit_log):
    """Each row's own mean accepted length over its real windows (decode_spec's
    mean_accept_len blends all rows together)."""
    out = []
    for b, n_real in enumerate(real_window_counts(completions, emit_log)):
        real = [emit_log[w][b] for w in range(n_real)]
        out.append((sum(real) / len(real) - 1) if real else float("nan"))
    return out


def build_ground_truth_pairs(spec_log, emit_log, completions, n_collect, rng, pad_id):
    """Sample up to n_collect real windows per row and pair each with the continuation
    the target actually generated there. No model call: both rewards are read off the
    finished rollout.

    For window w, row b, completions[b][anchor_pos : anchor_pos + Ks] is the target's
    own output at that point, so it is exact ground truth for what the adapter should
    have drafted. It is padded with pad_id when the row ended sooner (valid_mask marks
    real positions). original_draft = argmax of the stored draft logits, which is exactly
    the draft decode_spec tested. reward_gt = number of valid positions; reward_draft =
    leading positions where original_draft matches (first-mismatch terminated, the same
    rule as the accept scan).

    Returns None when no window in the batch has any continuation to compare against.
    """
    ctx_list, draft_logits_list, gt_list, valid_list = [], [], [], []
    reward_gt_list, reward_draft_list = [], []
    for b, n_real in enumerate(real_window_counts(completions, emit_log)):
        if n_real == 0:
            continue
        for w in rng.sample(range(n_real), min(n_collect, n_real)):
            rec = spec_log[w][b]
            draft_logits = rec["draft_logits"]   # [Ks, V] cpu fp32
            Ks = draft_logits.shape[0]
            real_gt = completions[b][rec["anchor_pos"]: rec["anchor_pos"] + Ks]
            m = len(real_gt)
            if m == 0:
                continue
            original_draft = draft_logits.argmax(-1).tolist()
            n_match = 0
            for j in range(m):
                if original_draft[j] != real_gt[j]:
                    break
                n_match += 1
            ctx_list.append(rec["ctx_tokens"])
            draft_logits_list.append(draft_logits)
            gt_list.append(list(real_gt) + [pad_id] * (Ks - m))
            valid_list.append([True] * m + [False] * (Ks - m))
            reward_gt_list.append(float(m))
            reward_draft_list.append(float(n_match))
    if not ctx_list:
        return None
    return {
        "ctx_tokens_list": ctx_list,
        "draft_logits": torch.stack(draft_logits_list),              # [N, Ks, V] cpu fp32
        "ground_truth": torch.tensor(gt_list, dtype=torch.long),     # [N, Ks]
        "valid_mask": torch.tensor(valid_list, dtype=torch.bool),    # [N, Ks]
        "reward_gt": torch.tensor(reward_gt_list, dtype=torch.float32),
        "reward_draft": torch.tensor(reward_draft_list, dtype=torch.float32),
    }


def adapter_window_loss(model, spec_fn, pairs, kl_weight, mask_id, n_mask, K, pad_id,
                        device, dtype, micro_batch):
    """Adapter loss for the ground-truth pairs; runs backward itself, once per chunk.

      1. Preference loss: group-of-2 GRPO over [ground_truth, original_draft] with
         rewards [reward_gt, reward_draft] -- raises the adapter's log-prob of the real
         continuation relative to its own draft. No PPO ratio/clip: the rewards are
         exact and each pair is used once.
      2. KL(target || adapter) at the ground-truth positions. The target's logits come
         from teacher-forcing [context, pending, ground_truth[:-1]] through the target
         (its layers never see pending/MASK tokens during decoding, so this is new
         compute).

    The adapter call reproduces decode_spec's exactly (slot 0 = pending, then MASKs; the
    adapter reads only [start, L_cached) of the KV), so the gradient is for the same
    function that drafted during the rollout.

    Micro-batched over the N pairs: the no_grad prefill runs the full target stack over
    [N, cache_width]. Losses are normalized by the global N so per-chunk backward sums
    to the un-chunked gradient. Returns plain floats (total, pref, kl); do not call
    backward on them.
    """
    ctx_tokens_list = pairs["ctx_tokens_list"]
    ground_truth_all = pairs["ground_truth"].to(device)
    valid_mask_all = pairs["valid_mask"].to(device)
    old_draft_logits_all = pairs["draft_logits"]
    N, Ks, _V = old_draft_logits_all.shape
    reward_gt_all = pairs["reward_gt"].to(device)
    reward_draft_all = pairs["reward_draft"].to(device)

    total_pref, total_kl = 0.0, 0.0
    for mb_start in range(0, N, micro_batch):
        mb_end = min(mb_start + micro_batch, N)
        n_mb = mb_end - mb_start
        ctx_mb = ctx_tokens_list[mb_start:mb_end]
        ground_truth = ground_truth_all[mb_start:mb_end]
        valid_mask = valid_mask_all[mb_start:mb_end]
        original_draft = old_draft_logits_all[mb_start:mb_end].argmax(-1).to(device)

        cached_lens = [len(c) - 1 for c in ctx_mb]   # context before `pending`
        L_cached = max(cached_lens)
        # Context (left-padded to L_cached), then pending + ground_truth[:-1] so the
        # target produces real logits at the Ks ground-truth positions.
        cache_width = L_cached + Ks

        full_ids = torch.full((n_mb, cache_width), pad_id, dtype=torch.long, device=device)
        full_mask = torch.zeros(n_mb, cache_width, dtype=torch.long, device=device)
        cached_len_t = torch.zeros(n_mb, dtype=torch.long, device=device)
        pending_list = []
        for i, ctx in enumerate(ctx_mb):
            cl = len(ctx) - 1
            full_ids[i, L_cached - cl:L_cached] = torch.tensor(ctx[:-1], dtype=torch.long, device=device)
            full_mask[i, L_cached - cl:L_cached] = 1
            cached_len_t[i] = cl
            pending_list.append(ctx[-1])
        pending = torch.tensor(pending_list, dtype=torch.long, device=device)
        full_ids[:, L_cached] = pending
        full_mask[:, L_cached] = 1
        if Ks > 1:
            full_ids[:, L_cached + 1:cache_width] = ground_truth[:, :Ks - 1]
            full_mask[:, L_cached + 1:cache_width] = valid_mask[:, :Ks - 1].long()

        kv = StaticCache(config=model.config, max_batch_size=n_mb,
                         max_cache_len=cache_width, dtype=dtype, device=device)
        mask4d = build_prefill_mask(full_mask, cache_width, dtype)
        pos_ids = ctx_position_ids(full_mask.float(), device)
        # One no_grad forward fills the adapter's KV and gives the KL targets. no_grad
        # keeps the target stack out of this loss's graph. Under FSDP2 this __call__
        # reshards embed_tokens/lm_head on return, so the manual unshard below must
        # come after it, every chunk.
        with torch.no_grad():
            target_out = model(input_ids=full_ids, attention_mask=mask4d, position_ids=pos_ids,
                               past_key_values=kv, use_cache=True,
                               cache_position=torch.arange(cache_width, device=device),
                               logits_to_keep=Ks)
        target_logits_kl = target_out.logits.float()   # [n_mb, Ks, V]

        if hasattr(model, "unshard"):
            model.unshard()
            for layer in model.model.adapter_layers:
                layer.unshard()

        mask_ids = torch.cat([
            pending.unsqueeze(1),
            torch.full((n_mb, n_mask - 1), mask_id, dtype=torch.long, device=device),
        ], dim=1)
        mpos = build_serial_positions(cached_len_t, torch.zeros_like(cached_len_t), n_mask)
        start = L_cached - cached_len_t
        end_new = torch.full((n_mb,), L_cached, dtype=torch.long, device=device)
        amask = build_span_adapter_mask(start, end_new, n_mask, cache_width, dtype)

        spec_logits = spec_fn(mask_ids, mpos, amask, kv)   # [n_mb, n_mask, V], with grad
        new_lp = F.log_softmax(spec_logits[:, 1:1 + Ks, :].float(), dim=-1)
        valid_f = valid_mask.float()
        n_valid = valid_f.sum(-1).clamp_min(1)

        lp_gt = (new_lp.gather(-1, ground_truth.unsqueeze(-1)).squeeze(-1) * valid_f).sum(-1) / n_valid
        lp_draft = (new_lp.gather(-1, original_draft.unsqueeze(-1)).squeeze(-1) * valid_f).sum(-1) / n_valid
        rewards = torch.stack(
            [reward_gt_all[mb_start:mb_end], reward_draft_all[mb_start:mb_end]], dim=1)
        adv = ((rewards - rewards.mean(dim=1, keepdim=True))
               / rewards.std(dim=1, keepdim=True).clamp(min=1e-8))
        adv_gt, adv_draft = adv[:, 0].detach(), adv[:, 1].detach()
        loss_pref_mb = -(adv_gt * lp_gt + adv_draft * lp_draft).sum() / N / 2

        target_lp = F.log_softmax(target_logits_kl, dim=-1)
        kl_per_pos = (target_lp.exp() * (target_lp - new_lp)).sum(-1)   # [n_mb, Ks]
        loss_kl_mb = (kl_per_pos * valid_f).sum(-1).div(n_valid).sum() / N

        (loss_pref_mb + kl_weight * loss_kl_mb).backward()
        total_pref += float(loss_pref_mb.item())
        total_kl += float(loss_kl_mb.item())

    return total_pref + kl_weight * total_kl, total_pref, total_kl


def build_scoring_inputs(prompt_ids_list, completions, L_max, pad_id, device):
    """Left-pad prompts to L_max, right-pad completions to the batch's longest;
    returns (full_ids, full_mask, comp_mask, C_max)."""
    N = len(prompt_ids_list)
    C_max = max(len(c) for c in completions)
    full_ids = torch.full((N, L_max + C_max), pad_id, dtype=torch.long, device=device)
    full_mask = torch.zeros(N, L_max + C_max, dtype=torch.long, device=device)
    comp_mask = torch.zeros(N, C_max, dtype=torch.long, device=device)
    for i, (p, c) in enumerate(zip(prompt_ids_list, completions)):
        pstart = L_max - len(p)
        full_ids[i, pstart:L_max] = torch.tensor(p, dtype=torch.long, device=device)
        full_mask[i, pstart:L_max] = 1
        full_ids[i, L_max:L_max + len(c)] = torch.tensor(c, dtype=torch.long, device=device)
        full_mask[i, L_max:L_max + len(c)] = 1
        comp_mask[i, :len(c)] = 1
    return full_ids, full_mask, comp_mask, C_max


def score_and_backward_target(model, prompt_ids_list, completions, advantages, L_max,
                              pad_id, device, dtype, micro_batch):
    """Target GRPO loss: teacher-forced forward with grad, sequence-mean log-prob times
    group-relative advantage, micro-batched with backward per chunk. Uses an explicit
    4-D mask (modeling.py ignores non-4-D masks). Runs on every rank: FSDP2's
    all-gathers and reduce-scatters are collectives. Returns (loss, forward_ms,
    backward_ms).
    """
    full_ids, full_mask, comp_mask, C_max = build_scoring_inputs(
        prompt_ids_list, completions, L_max, pad_id, device)
    N = full_ids.shape[0]
    total_tok = L_max + C_max
    pos_ids_full = ctx_position_ids(full_mask.float(), device)
    is_cuda = str(device).startswith("cuda")   # the CPU test calls this directly

    def sync():
        if is_cuda:
            torch.cuda.synchronize(device)

    total_loss, forward_ms, backward_ms = 0.0, 0.0, 0.0
    for start in range(0, N, micro_batch):
        end = min(start + micro_batch, N)
        ids_mb, mask_mb, pos_mb = full_ids[start:end], full_mask[start:end], pos_ids_full[start:end]
        mask4d = build_prefill_mask(mask_mb, total_tok, dtype)

        sync()
        _t0 = time.perf_counter()
        out = model(input_ids=ids_mb, attention_mask=mask4d, position_ids=pos_mb,
                    use_cache=False)
        comp_logits = out.logits[:, L_max - 1: L_max + C_max - 1, :].float()
        comp_ids_mb = full_ids[start:end, L_max:L_max + C_max]
        chosen = comp_logits.gather(-1, comp_ids_mb.unsqueeze(-1)).squeeze(-1)
        lp = chosen - torch.logsumexp(comp_logits, dim=-1)

        cmask_mb = comp_mask[start:end].to(lp.dtype)
        seq_lp_mb = (lp * cmask_mb).sum(-1) / cmask_mb.sum(-1).clamp_min(1)
        loss_mb = -(advantages[start:end].detach() * seq_lp_mb).sum() / N
        sync()
        forward_ms += (time.perf_counter() - _t0) * 1000

        _t0 = time.perf_counter()
        loss_mb.backward()
        sync()
        backward_ms += (time.perf_counter() - _t0) * 1000
        total_loss += float(loss_mb.item())
    return total_loss, forward_ms, backward_ms


def make_fsdp_spec_fn(model):
    """forward_spec for rollout under FSDP2: unshard the outer unit (embed_tokens,
    lm_head, adapter_norm) and every adapter layer, call, reshard. Forward-only -- the
    reshard frees weights a later backward would need (see
    unsharded_for_adapter_backward). Target layers stay sharded: the adapter reads
    their KV from the cache and never calls their forward.
    """
    def _call(mask_ids, adapter_position_ids, adapter_attention_mask, past_key_values):
        model.unshard()
        for layer in model.model.adapter_layers:
            layer.unshard()
        try:
            return model.forward_spec(
                mask_ids, adapter_position_ids, adapter_attention_mask, past_key_values)
        finally:
            for layer in model.model.adapter_layers:
                layer.reshard()
            model.reshard()
    return _call


class unsharded_for_adapter_backward:
    """Reshards the adapter units on exit. Wrap adapter_window_loss (which unshards
    after its own prefill and runs backward) so the reshard happens only after
    autograd is done. optimizer_adapter.step() is safe outside: it updates the local
    shards, not the gathered copies.
    """
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        return self.model

    def __exit__(self, exc_type, exc_val, exc_tb):
        for layer in self.model.model.adapter_layers:
            layer.reshard()
        self.model.reshard()
        return False


def mem_str(device):
    alloc = torch.cuda.memory_allocated(device) / 1e9
    reserved = torch.cuda.memory_reserved(device) / 1e9
    peak = torch.cuda.max_memory_allocated(device) / 1e9
    return f"alloc={alloc:.1f}GB reserved={reserved:.1f}GB peak={peak:.1f}GB"


def save_checkpoint(model, step, save_dir, rank):
    """Gather a full, unsharded state dict and write it from rank 0. The gather is a
    collective: call on every rank. Saves the whole model (target + adapter)."""
    full_sd = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"step_{step}.pt")
        torch.save({"model_state_dict": full_sd, "step": step}, path)
        print(f"[ckpt] saved {path}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--adapter-ckpt", default=None,
                   help="dStreamer adapter checkpoint. Required for --mode frozen/online, "
                        "and for --mode ar when --verify-lossless-every > 0.")
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--n-mask", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1, help="Distinct prompts per step (B).")
    p.add_argument("--n-samples", type=int, default=4, help="Completions per prompt (G).")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-prompt-len", type=int, default=512,
                   help="Prompts are left-padded to this; longer prompts are dropped.")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="GRPO needs sampling diversity within a group: at 0.0 every "
                        "sample is identical and the target gets zero advantage.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-6, help="Target LR.")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--prompt-style", default="auto")
    p.add_argument("--dataset", default="gsm8k", choices=["gsm8k", "dapo"])
    p.add_argument("--dapo-dataset-path", default=None,
                   help="Local load_from_disk() copy of DAPO; omit to download it.")
    p.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=True,
                   help="Qwen3 thinking mode for --dataset dapo (gsm8k uses --prompt-style).")
    p.add_argument("--no-enable-thinking", dest="enable_thinking", action="store_false")
    p.add_argument("--verify-lossless-every", type=int, default=1,
                   help="Every N steps, re-run the rollout in the other mode (ar <-> frozen) "
                        "on the same weights and seed and count diverging rows. 0 disables.")
    p.add_argument("--single-prompt", action="store_true",
                   help="Use the same single prompt every step. Requires --batch-size 1.")

    g = p.add_argument_group("online adapter training (--mode online)")
    g.add_argument("--lr-adapter", type=float, default=1e-5)
    g.add_argument("--n-collect", type=int, default=8,
                   help="Ground-truth windows sampled per row per step.")
    g.add_argument("--kl-weight", type=float, default=1.0,
                   help="Weight of KL(target || adapter) added to the preference loss.")
    g.add_argument("--freeze-target", action="store_true",
                   help="Skip the target update; only the adapter trains.")

    p.add_argument("--dp-size", type=int, default=1,
                   help="Data-parallel replicas. 1 = pure model-parallel sharding.")
    p.add_argument("--mp-size", type=int, default=None,
                   help="Model-parallel shards; defaults to world_size / dp_size.")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run", default=None)
    p.add_argument("--output-jsonl", default=None,
                   help="Per-step record (rewards, timings, acc_len, completions). "
                        "Read by training/rlvr/tools/.")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--save-every", type=int, default=50,
                   help="Full-model checkpoint every N steps and at the end. 0 disables.")
    args = p.parse_args(argv)

    if args.single_prompt and args.batch_size != 1:
        p.error("--single-prompt requires --batch-size 1")
    if args.freeze_target and args.mode != "online":
        p.error("--freeze-target only applies to --mode online (otherwise nothing trains)")
    needs_adapter = args.mode != "ar" or args.verify_lossless_every > 0
    if needs_adapter and args.adapter_ckpt is None:
        p.error("--adapter-ckpt is required for --mode frozen/online and for the "
                "lossless shadow check (--verify-lossless-every > 0)")
    return args


def main():
    args = parse_args()
    train_adapter = args.mode == "online"
    train_target = not args.freeze_target

    local_rank = init_distributed()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")

    def is_rank0():
        return rank == 0

    mp_size = args.mp_size if args.mp_size is not None else world_size // args.dp_size
    assert args.dp_size * mp_size == world_size, (
        f"--dp-size * --mp-size ({args.dp_size} * {mp_size}) must equal world_size ({world_size})")
    mesh = get_device_mesh(args.dp_size, mp_size)

    run_name = args.wandb_run or "run"
    wandb_run = None
    if is_rank0() and args.wandb_project is not None:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run, config=vars(args))

    jsonl_f = None
    if is_rank0():
        jsonl_path = args.output_jsonl or f"/tmp/rlvr_{args.dataset}_{args.mode}_{run_name}.jsonl"
        jsonl_f = open(jsonl_path, "w")
        print(f"[data] per-step records -> {jsonl_path}", flush=True)

    save_dir = None
    if args.save_every > 0:
        save_dir = args.save_dir or f"/tmp/rlvr_ckpts_{args.dataset}_{args.mode}_{run_name}"
        if is_rank0():
            print(f"[data] checkpoints -> {save_dir}", flush=True)

    dtype = torch.float32
    K, n_mask = args.window_size, args.n_mask
    torch.set_float32_matmul_precision("highest")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Adapter geometry comes from the checkpoint's own config.
    ck = {}
    if args.adapter_ckpt is not None:
        blob = torch.load(args.adapter_ckpt, map_location="cpu", weights_only=False)
        ck = blob.get("config", {}) if isinstance(blob, dict) else {}
        del blob
    # Build the full model, load the adapter, THEN shard.
    model = DiffSpecQwen3ForCausalLM.from_pretrained(
        args.model, n_adapter_layers=ck.get("n_adapter_layers", 8),
        adapter_q_heads=ck.get("adapter_q_heads", 8),
        adapter_mlp_rank=ck.get("adapter_mlp_rank", 512),
        torch_dtype=dtype, attn_implementation="sdpa").to(device)
    if args.adapter_ckpt is not None:
        n_t, n_p, _, ckpt_step = load_adapter(model, args.adapter_ckpt, device)
        if is_rank0():
            print(f"[ckpt] loaded {n_t} adapter tensors ({n_p/1e6:.1f}M) from step {ckpt_step}",
                  flush=True)

    model = parallelize_model(
        model, mesh,
        fsdp_layers_to_wrap=["DiffSpecQwen3TargetLayer", "DiffSpecAdapterLayer"],
        # True: each layer frees its gathered copy right after use. False keeps every
        # layer's full copy resident for the whole step, which on top of AdamW state
        # exceeds 80 GB for Qwen3-4B in fp32.
        reshard_after_forward=True,
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
    )
    sync_model_across_dp_ranks(model, mesh)
    target_params, adapter_params = split_params(model, train_adapter)
    model.eval()

    mask_id = tok.convert_tokens_to_ids("[MASK]")
    if mask_id is None or mask_id == tok.unk_token_id:
        mask_id = model.config.vocab_size - 1
    spec_fn = make_fsdp_spec_fn(model)

    if args.dataset == "gsm8k":
        records = load_gsm8k_train(tok, args.prompt_style)
        correct_fn = gsm8k_correct
    else:
        records = load_dapo_train(tok, args.enable_thinking, args.dapo_dataset_path)
        correct_fn = dapo_correct
    records = [(ids, gt) for ids, gt in records if len(ids) <= args.max_prompt_len]
    if is_rank0():
        print(f"[data] {len(records)} {args.dataset} train prompts "
              f"(<= {args.max_prompt_len} tokens)", flush=True)
    order = list(range(len(records)))
    random.Random(args.seed).shuffle(order)   # same order on every rank

    L_max = args.max_prompt_len
    cache = L_max + args.max_new_tokens + 2 * K

    optimizer_target = torch.optim.AdamW(target_params, lr=args.lr)
    optimizer_adapter = (torch.optim.AdamW(adapter_params, lr=args.lr_adapter)
                         if train_adapter else None)
    window_rng = random.Random(args.seed + 10_000)

    B, G, N_rec = args.batch_size, args.n_samples, len(records)
    total_diverge_rows = total_diverge_checks = 0
    for step in range(args.steps):
        step_t0 = time.perf_counter()
        idxs = [order[0]] if args.single_prompt else [order[(step * B + j) % N_rec] for j in range(B)]
        batch = [records[i] for i in idxs]
        prompt_ids_list = [ids for ids, _ in batch for _ in range(G)]
        gts = [gt for _, gt in batch for _ in range(G)]
        seed = args.seed + step   # shared across ranks, never +rank

        # ── rollout ─────────────────────────────────────────────────────────────────
        if is_rank0():
            print(f"[step {step}] generation ({args.mode}) ...  {mem_str(device)}", flush=True)
        torch.cuda.synchronize(device)
        _t0 = time.perf_counter()
        comps, timing, emit_log, spec_log = rollout(
            args.mode, model, spec_fn, prompt_ids_list, mask_id, K, n_mask,
            args.max_new_tokens, tok.eos_token_id, device, dtype, cache, L_max,
            args.temperature, seed)
        acc_len = timing.get("mean_accept_len") if emit_log is not None else None
        row_acc_lens = per_row_acc_len(comps, emit_log) if emit_log else []
        gen_phase = timing.get("phase_sums", {})
        n_tokens = timing.get("total_tokens", sum(len(c) for c in comps))
        torch.cuda.synchronize(device)
        gen_ms = (time.perf_counter() - _t0) * 1000
        gen_ms_per_tok = gen_ms / max(n_tokens, 1)
        if is_rank0():
            print(f"[step {step}] generation done ({gen_ms:.0f}ms, {gen_ms_per_tok:.2f}ms/tok "
                  f"over {n_tokens} tok, acc_len={acc_len})  {mem_str(device)}", flush=True)
        torch.cuda.empty_cache()

        # ── lossless shadow check ───────────────────────────────────────────────────
        # Rare divergences are expected at temperature > 0 in fp32: a long identical
        # prefix, then one token flips where AR's single-query and dStreamer's windowed
        # kernels round a near-tie differently. Logged, not fatal.
        shadow_mode, shadow_gen_ms, shadow_acc_len, n_diverge = None, 0.0, None, 0
        if args.verify_lossless_every > 0 and step % args.verify_lossless_every == 0:
            shadow_mode = "frozen" if args.mode == "ar" else "ar"
            torch.cuda.synchronize(device)
            _t0 = time.perf_counter()
            shadow, shadow_timing, shadow_emit, _ = rollout(
                shadow_mode, model, spec_fn, prompt_ids_list, mask_id, K, n_mask,
                args.max_new_tokens, tok.eos_token_id, device, dtype, cache, L_max,
                args.temperature, seed)
            shadow_acc_len = shadow_timing.get("mean_accept_len") if shadow_emit is not None else None
            torch.cuda.synchronize(device)
            shadow_gen_ms = (time.perf_counter() - _t0) * 1000
            for row, (a, b) in enumerate(zip(comps, shadow)):
                kind, idx = classify(a, b)
                if kind == "diverge":
                    n_diverge += 1
                    if is_rank0():
                        lo, hi = max(0, idx - 15), idx + 15
                        print(f"[step {step}] DIVERGE row {row} at token {idx}: "
                              f"{tok.decode(a[lo:hi])!r} vs {tok.decode(b[lo:hi])!r}", flush=True)
            total_diverge_rows += n_diverge
            total_diverge_checks += len(comps)
            del shadow
            torch.cuda.empty_cache()

        # ── reward + group-relative advantage ───────────────────────────────────────
        _t0 = time.perf_counter()
        texts = [tok.decode(c, skip_special_tokens=True) for c in comps]
        rewards = torch.tensor([1.0 if correct_fn(t, gt) else 0.0 for t, gt in zip(texts, gts)],
                               device=device, dtype=torch.float32)
        reward_ms = (time.perf_counter() - _t0) * 1000
        advantages = torch.zeros_like(rewards)
        for b in range(B):
            r = rewards[b * G:(b + 1) * G]
            advantages[b * G:(b + 1) * G] = (r - r.mean()) / r.std().clamp(min=1e-8)

        # ── target update ───────────────────────────────────────────────────────────
        target_loss, forward_ms, backward_ms, optim_ms = 0.0, 0.0, 0.0, 0.0
        if train_target:
            optimizer_target.zero_grad()
            apply_warmup(optimizer_target, step, args.warmup_steps, args.lr)
            target_loss, forward_ms, backward_ms = score_and_backward_target(
                model, prompt_ids_list, comps, advantages, L_max, tok.pad_token_id,
                device, dtype, args.micro_batch)
            torch.cuda.synchronize(device)
            _t0 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(target_params, args.max_grad_norm)
            optimizer_target.step()
            torch.cuda.synchronize(device)
            optim_ms = (time.perf_counter() - _t0) * 1000
            torch.cuda.empty_cache()

        # ── online adapter update (online) ───────────────────────────────────────
        adapter_loss, loss_pref, loss_kl, n_windows = 0.0, 0.0, 0.0, 0
        if train_adapter:
            pairs = build_ground_truth_pairs(spec_log, emit_log, comps, args.n_collect,
                                             window_rng, tok.pad_token_id)
            if pairs is not None:
                n_windows = pairs["draft_logits"].shape[0]
                optimizer_adapter.zero_grad()
                apply_warmup(optimizer_adapter, step, args.warmup_steps, args.lr_adapter)
                # forward_spec is called directly (not make_fsdp_spec_fn) so the
                # gathered weights survive until backward finishes.
                with unsharded_for_adapter_backward(model):
                    adapter_loss, loss_pref, loss_kl = adapter_window_loss(
                        model, model.forward_spec, pairs, args.kl_weight, mask_id, n_mask,
                        K, tok.pad_token_id, device, dtype, args.micro_batch)
                torch.nn.utils.clip_grad_norm_(adapter_params, args.max_grad_norm)
                optimizer_adapter.step()
                torch.cuda.empty_cache()
            elif is_rank0():
                print(f"[step {step}] no real windows collected -- adapter update skipped",
                      flush=True)

        step_ms = (time.perf_counter() - step_t0) * 1000
        if is_rank0():
            adapter_str = (f"  adapter_loss={adapter_loss:.4f} (pref={loss_pref:.4f} "
                           f"kl={loss_kl:.4f}, {n_windows} windows)" if train_adapter else "")
            print(f"[step {step}] reward={rewards.mean().item():.3f}  "
                  f"target_loss={target_loss:.4f}{adapter_str}  acc_len={acc_len}  "
                  f"diverge={n_diverge}  step_ms={step_ms:.0f} (gen={gen_ms:.0f} "
                  f"shadow={shadow_gen_ms:.0f} fwd={forward_ms:.0f} bwd={backward_ms:.0f} "
                  f"optim={optim_ms:.0f})", flush=True)

        record = {
            "step": step, "mode": args.mode, "seed": seed, "world_size": world_size,
            "rewards": rewards.tolist(), "reward_mean": rewards.mean().item(),
            "target_loss": target_loss, "adapter_loss": adapter_loss,
            "loss_pref": loss_pref, "loss_kl": loss_kl, "n_windows_used": n_windows,
            "acc_len_mean": acc_len, "acc_len_per_row": row_acc_lens,
            "step_ms": step_ms, "gen_ms": gen_ms, "gen_ms_per_tok": gen_ms_per_tok,
            "gen_tokens": n_tokens, "gen_phase_ms": gen_phase, "reward_ms": reward_ms,
            "forward_ms": forward_ms, "backward_ms": backward_ms, "optim_ms": optim_ms,
            "shadow_mode": shadow_mode, "shadow_gen_ms": shadow_gen_ms,
            "shadow_acc_len_mean": shadow_acc_len, "n_diverge": n_diverge,
            "diverge_rows_cumulative": total_diverge_rows,
            "diverge_checks_cumulative": total_diverge_checks,
            "completions_text": texts, "completions_len": [len(c) for c in comps],
        }
        if jsonl_f is not None:
            jsonl_f.write(json.dumps(record) + "\n")
            jsonl_f.flush()
        if wandb_run is not None:
            log = {k: record[k] for k in (
                "reward_mean", "target_loss", "step_ms", "gen_ms", "gen_ms_per_tok",
                "shadow_gen_ms", "n_diverge", "diverge_rows_cumulative")}
            log["lr"] = optimizer_target.param_groups[0]["lr"]
            if train_adapter:
                log.update(adapter_loss=adapter_loss, loss_pref=loss_pref, loss_kl=loss_kl,
                           n_windows_used=n_windows)
            if acc_len is not None:
                log.update(acc_len=acc_len, acc_len_min=min(row_acc_lens),
                           acc_len_max=max(row_acc_lens))
            if shadow_acc_len is not None:
                log["shadow_acc_len"] = shadow_acc_len
            wandb_run.log(log, step=step)

        if save_dir is not None and ((step + 1) % args.save_every == 0 or step == args.steps - 1):
            save_checkpoint(model, step, save_dir, rank)   # collective: every rank

    print(f"[rank {rank}] final {mem_str(device)}", flush=True)
    if is_rank0() and total_diverge_checks > 0:
        print(f"[summary] lossless check: {total_diverge_rows}/{total_diverge_checks} rows "
              f"diverged ({100.0 * total_diverge_rows / total_diverge_checks:.2f}%)", flush=True)
    if jsonl_f is not None:
        jsonl_f.close()
    if wandb_run is not None:
        wandb_run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
