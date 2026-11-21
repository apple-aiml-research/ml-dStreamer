#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""GRPO for the dStreamer adapter -- RL on top of SFT, to raise acceptance length.

The target stays frozen; only the adapter trains, and the reward is the speculative
acceptance length of its proposals (see training/rl/README.md for the reward variants).

    # 1. the small-subset sanity check, single GPU. tau must climb toward n_mask.
    PYTHONPATH=. python training/rl/train_rl.py \\
        --target-model Qwen/Qwen3-4B \\
        --sft-ckpt <path/to/sft_dir> \\
        --data <path/to/greedy_completions.jsonl> \\
        --subset-n 8 --max-steps 300 --lr 1e-5 \\
        --output-dir /tmp/rl_subset

    # 2. full run on N GPUs: same command under torchrun (DDP).

Every op that touches a trainable parameter lives in V6AdapterTrainStep
(training/sft/train_adapter.py), which is what DDP wraps; the frozen target forward
stays outside it.

DESIGN NOTES (compared with GRPO for a separate draft model such as DFlash)
  target -> policy channel
      ONE model: the frozen target plus the trainable adapter, which cross-attends into
      the target's KV CACHE directly -- no hidden-state projection. freeze_base_model()
      makes "target frozen, policy trainable" true inside a single module.
  a step's unit of work
      B sequences x A anchors, where ONE causal target forward serves every anchor of a
      sequence (a forward over [0, L) yields at position j the same KV a forward over
      [0, c) would for any c > j). That is train_adapter.py's core efficiency argument,
      so anchors are batched per sequence rather than flattened.
  the reward needs no target verify forward
      On self-distilled greedy data, acceptance is greedy exact-match, and while a
      proposal's prefix still matches the sequence the target's greedy next token IS the
      label. See rollout.py's module docstring, and run --verify-shortcut once per
      dataset to prove it on your data rather than trusting it.
  one acceptance rule
      dStreamer has exactly one acceptance rule (greedy exact-match), so there is no
      --acceptance-mode flag.

LR IS 1e-5 BY DEFAULT, NOT SFT's 1e-4
Resuming a converged adapter at a from-scratch LR destroys it, and a loss-scale knob
does not protect you because Adam is scale-invariant to a global scale. RL's gradients
are noisier than SFT's.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.prompt_format import DEFAULT_STOPS
from training.sft.train_adapter import (
    SPEC_AR_COST_RATIO, V6AdapterTrainStep, build_multi_anchor_inputs,
    extract_kv, load_completions, load_eval_prompts, real_acceptance_eval, sample_anchors,
    setup_distributed,
)
from training.rl.self_rollout import (
    V6SelfRolloutConfig, buffer_stats, collect_rollout_buffer,
)
from training.rl.rollout import (
    V6RolloutConfig, acceptance_length, grpo_advantage, hard_reward,
    label_match_acceptance, ppo_clip_loss, proposal_logprob, sample_proposals,
    splice_demonstration, verify_acceptance_against_target, score_target_reward,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # --target-model, not --model: dflash's name for the same thing.
    p.add_argument("--target-model", default="Qwen/Qwen3-4B")
    p.add_argument("--sft-ckpt", required=True,
                   help="SFT adapter checkpoint dir (train_adapter.py (training/sft) output). REQUIRED: "
                        "GRPO from random init has no acceptance to improve, every group is "
                        "degenerate, and the run produces a flat curve that looks like the "
                        "estimator is broken. This is dflash's --draft-checkpoint.")
    p.add_argument("--data", required=True, help="self-distilled completions .jsonl")
    p.add_argument("--output-dir", required=True)

    # geometry. n_mask must match the SFT checkpoint; anchors/group mirror dflash's names.
    p.add_argument("--n-mask", type=int, default=4,
                   help="K, must match the SFT checkpoint. n_spec = n_mask - 1 predicted slots.")
    p.add_argument("--anchors-per-example", type=int, default=2,
                   help="SEQUENCES per step (dflash's name). Each contributes "
                        "--anchors-per-sequence anchors off ONE target forward.")
    p.add_argument("--anchors-per-sequence", type=int, default=16, help="A anchors per sequence")
    p.add_argument("--group-size", type=int, default=8, help="G proposals per anchor")
    p.add_argument("--window-size", type=int, default=None,
                   help="K, the verify width at inference (train_adapter.py (training/sft)'s name). "
                        "Defaults to --n-mask. K must verify every speculative slot: "
                        "n_spec = n_mask-1 <= K-1, so K < n_mask would train slots that "
                        "inference can never check.")
    p.add_argument("--max-seq", type=int, default=2048,
                   help="cap on prompt + completion, in tokens. Applies to BOTH pipelines: "
                        "file-loaded completions are truncated to it, and self-rollout "
                        "generation is shortened so prompt+generated never exceeds it.")

    # objective
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=1.0, help="rollout sampling temperature")
    p.add_argument("--use-ground-truth-anchor", action="store_true", default=True,
                   help="splice the true continuation in as one group member "
                        "(demonstration-augmented GRPO; dflash's flag name). ON by default: "
                        "without it a cold-start group is usually degenerate -- all G rewards "
                        "equal -> advantage 0 -> zero gradient -- and RL looks broken.")
    p.add_argument("--no-ground-truth-anchor", dest="use_ground_truth_anchor",
                   action="store_false")
    p.add_argument("--lambda-ce", type=float, default=0.0,
                   help="weight on teacher-forced CE against the true continuation, added to "
                        "the PPO loss. 0 = pure RL.")

    # reward design (the paper's reward ablation). Everything else fixed; vary only how the
    # scalar reward per proposal is computed. See rollout.score_target_reward.
    p.add_argument("--reward", default="hard",
                   choices=["hard", "topk", "soft_prob", "combo"],
                   help="hard: greedy exact-match accepted-prefix length (target-forward-FREE, "
                        "the deploy objective). topk: accept iff draft in target top-k (k=1 == "
                        "hard); relaxed, aligned. soft_prob: sum gamma^i p_target(draft_i); "
                        "dense but misaligned (credits tokens greedy decode won't accept). "
                        "combo: hard + lambda*soft_prob. topk/soft/combo each run a target "
                        "forward per anchor (extra compute -- an efficiency point for hard).")
    p.add_argument("--reward-topk", type=int, default=2,
                   help="k for --reward topk (k=1 reproduces hard).")
    p.add_argument("--reward-lambda", type=float, default=0.5,
                   help="soft-reward weight for --reward combo.")

    # optimisation
    p.add_argument("--lr", type=float, default=1e-5,
                   help="1e-5, NOT SFT's 1e-4 -- see the module docstring.")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)

    # gates / logging
    p.add_argument("--subset-n", type=int, default=0,
                   help="cycle only the first N sequences. THE gate before a real run: tau "
                        "must climb toward n_mask. A flat curve here means a full run is not "
                        "worth launching.")
    # ── ON-POLICY ROLLOUT. Without this the reward is acceptance against dataset labels
    # on the dataset SFT already converged on, and the anchors are uniform positions rather
    # than the window boundaries inference actually visits. See self_rollout.py's module
    # docstring.
    p.add_argument("--use-self-rollout", action="store_true",
                   help="generate the training sequences with the CURRENT adapter and take "
                        "the anchors the decode loop itself chose, instead of reading "
                        "completions from --data and sampling anchors uniformly.")
    p.add_argument("--rollout-prompts", default=None,
                   help="JSONL of raw questions to generate from. Defaults to --data's "
                        "prompts. Must NOT be --eval-prompts: that set has to stay held out.")
    p.add_argument("--rollout-refresh-interval", type=int, default=100,
                   help="regenerate the buffer every N steps. The adapter is moving, so "
                        "anchors captured at step 0 stop tracking its weaknesses.")
    p.add_argument("--rollout-buffer-prompts", type=int, default=64,
                   help="prompts per buffer refresh, PER RANK")
    p.add_argument("--rollout-max-new-tokens", type=int, default=256)
    p.add_argument("--rollout-batch-size", type=int, default=16,
                   help="prompts decoded per generate call during collection")
    p.add_argument("--fixed-anchors", action="store_true",
                   help="sample each sequence's anchors ONCE and reuse them every step. "
                        "REQUIRED for the small-subset sanity check to mean anything: with anchors "
                        "resampled per step the policy never sees the same window twice, so "
                        "it is still generalising across positions and a flat tau curve is "
                        "the expected result even when learning works. Off for real runs, "
                        "where fresh anchors are the point.")
    p.add_argument("--verify-shortcut", type=int, default=0,
                   help="before training, run the explicit target verify on this many "
                        "sequences and assert it agrees with the label-match reward. Run once "
                        "per dataset; a mismatch means the data is not this target's greedy "
                        "output and the reward is training the wrong criterion.")
    p.add_argument("--verify-tolerance", type=float, default=0.05,
                   help="max fraction of (anchor, proposal) pairs allowed to disagree between "
                        "the label-match reward and an explicit target verify. Not 0: bf16 "
                        "greedy is not bitwise-reproducible across the two code paths, so even "
                        "correct target-greedy data (e.g. a self-rollout buffer) shows a few %% "
                        "near-tie flips. Sampled data disagrees systematically (>>tol) and "
                        "still fails; genuine bf16 noise (a few %%) passes.")
    # ── REAL-DECODE ACCEPTANCE EVAL. Not optional in spirit: the training tau is
    # teacher-forced and is an UPPER BOUND, so a run without this can raise tau while real
    # decode does not move, and nothing in the logs would say so. Same eval
    # train_adapter.py (training/sft) runs, same one benchmark_speedup.py reports.
    p.add_argument("--eval-prompts", default=None,
                   help="JSONL of raw questions for the real-decode acceptance eval; omit to "
                        "use GSM8K test. Use HELD-OUT prompts -- acceptance on training "
                        "prompts measures memorisation, which is what --subset-n is for.")
    p.add_argument("--eval-interval", type=int, default=250,
                   help="run the real-decode eval every N steps (0 = never, NOT recommended)")
    p.add_argument("--eval-n-prompts", type=int, default=64)
    p.add_argument("--eval-max-new-tokens", type=int, default=256)
    p.add_argument("--eval-stop", nargs="*", default=None,
                   help="stop markers for the eval. Defaults to DEFAULT_STOPS. These MATTER: "
                        "a base model never emits EOS on a plain prompt, so without them the "
                        "eval decodes to --eval-max-new-tokens and scores the adapter on "
                        "tokens past where the training completions were truncated.")
    p.add_argument("--eval-thinking", action="store_true",
                   help="render eval (and self-rollout) prompts in THINKING mode "
                        "(enable_thinking=True). MUST match the training data: coding+thinking "
                        "completions are trained thinking-rendered, so a non-thinking eval feeds "
                        "the adapter an out-of-distribution prompt and real acc_len collapses. "
                        "Pair with a large "
                        "--eval-max-new-tokens since thinking traces are long.")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--heartbeat-interval", type=int, default=50,
                   help="every N steps EVERY rank prints a one-line heartbeat (rank, step, "
                        "batch length, elapsed). A rank that stalls -- e.g. OOMs on a long "
                        "shard and hangs -- stops printing, so the silent rank is the culprit. "
                        "0 disables.")
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-run", default=None)
    return p.parse_args()


def _apply_warmup(optimizer, step: int, warmup_steps: int, target_lr: float) -> None:
    """Linear warmup to target_lr over warmup_steps."""
    if step < warmup_steps:
        scale = (step + 1) / max(warmup_steps, 1)
        for pg in optimizer.param_groups:
            pg["lr"] = target_lr * scale


def _is_adapter_key(k: str) -> bool:
    """The adapter's own tensors -- the predicate train_adapter.py (training/sft) saves and resumes with."""
    return ".adapter_layers." in k or k.startswith("model.adapter_norm")


def load_sft_adapter(v6, ckpt_dir: Path) -> tuple[int, dict]:
    """Load the SFT adapter and PROVE it landed. Returns (n_adapter_tensors, saved_config).

    THE UNWRAP IS LOAD-BEARING. train_adapter.py (training/sft):save() writes
    {"step", "adapter", "config"} -- the state_dict is nested one level down. Passing the
    wrapper to load_state_dict(strict=False) matches nothing and raises nothing, so GRPO runs
    from RANDOM INIT with every group degenerate, and the symptom is a flat tau curve that
    reads as a broken estimator rather than as weights that never loaded.

    strict=False is required (the checkpoint holds only the adapter; the target stack comes
    from from_pretrained), which is exactly why both directions are asserted here.
    """
    blob_path = ckpt_dir / "adapter.pt"
    if blob_path.exists():
        blob = torch.load(blob_path, map_location="cpu", weights_only=False)
    else:
        shards = sorted(ckpt_dir.glob("adapter_rank*.pt"))
        assert shards, f"no adapter.pt or adapter_rank*.pt under {ckpt_dir}"
        blob = {}
        for s in shards:
            b = torch.load(s, map_location="cpu", weights_only=False)
            blob.update(b.get("adapter", b) if isinstance(b, dict) else b)

    saved_cfg = blob.get("config", {}) if isinstance(blob, dict) else {}
    sd = blob.get("adapter", blob) if isinstance(blob, dict) and "adapter" in blob else blob

    model_keys = set(v6.state_dict().keys())
    homeless = [k for k in sd if k not in model_keys]
    assert not homeless, (
        f"{len(homeless)} checkpoint keys have no home in the model, e.g. {homeless[:3]}. "
        f"The architecture does not match the checkpoint -- check n_adapter_layers / "
        f"adapter_q_heads / adapter_mlp_rank against the saved config: {saved_cfg}")

    _, unexpected = v6.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    n_ad = len([k for k in sd if _is_adapter_key(k)])
    assert n_ad, ("the checkpoint contributed NOTHING to the trainable set -- GRPO would "
                  "start from random init and every group would be degenerate")
    return n_ad, saved_cfg


def sample_from_candidates(cands, A: int, rng: torch.Generator) -> torch.Tensor:
    """A anchors drawn from a REAL candidate list (self-rollout window boundaries).

    Without replacement when the list allows, since duplicate anchors would spend compute
    on identical windows -- the same policy sample_anchors applies to its own range.
    """
    t = torch.tensor(cands, dtype=torch.long)
    if len(cands) >= A:
        idx = torch.randperm(len(cands), generator=rng)[:A]
    else:
        idx = torch.randint(0, len(cands), (A,), generator=rng)
    return t[idx].sort().values


def make_batch(sequences, seq_idx: int, n_seq: int, A: int, n_spec: int,
               pad_id: int, rng: torch.Generator, device, anchor_cache=None):
    """Pass 1 -- cheap, no model calls: pick sequences and their anchors.

    dflash's Pass 1 builds a flat (sequence, anchor) plan; here anchors stay grouped by
    sequence because one target forward serves all A of them.

    RIGHT padding, matching train_adapter.py (training/sft)'s make_batch: with a causal target forward
    every real position j attends only to [0, j], all real, so padding cannot leak in and no
    padding-aware mask is needed. Padding positions produce garbage KV, but anchors only
    reference columns < p <= real_len-1-n_spec, so it is never read. (Left padding, which
    inference uses, would need a per-row start offset in every mask.)

    Returns (ids, anchors, L, seq_idx) or (None, None, None, seq_idx) if this step's
    sequences were all too short -- the caller skips the optimizer step, as dflash does on
    n_anchors_done == 0.
    """
    picked = []
    tries = 0
    while len(picked) < n_seq and tries < 20 * n_seq:
        tries += 1
        idx = seq_idx % len(sequences)
        entry = sequences[idx]
        # A 3-tuple carries REAL anchors from self-rollout; a 2-tuple means sample them.
        s, pl, cands = entry if len(entry) == 3 else (entry[0], entry[1], None)
        seq_idx += 1
        # anchor_cache is not None => --fixed-anchors: draw once per sequence, then reuse.
        if anchor_cache is not None and idx in anchor_cache:
            a = anchor_cache[idx]
        else:
            a = (sample_from_candidates(cands, A, rng) if cands
                 else sample_anchors(pl, s.shape[0], n_spec, A, rng))
            if anchor_cache is not None and a is not None:
                anchor_cache[idx] = a
        if a is not None:
            picked.append((s, a))
    if len(picked) < n_seq:
        return None, None, None, seq_idx
    L = max(s.shape[0] for s, _ in picked)
    ids = torch.full((len(picked), L), pad_id, dtype=torch.long)
    for i, (s, _) in enumerate(picked):
        ids[i, : s.shape[0]] = s
    anchors = torch.stack([a for _, a in picked])
    return ids.to(device), anchors.to(device), L, seq_idx


@torch.no_grad()
def target_kv(v6, ids, L: int, n_layers: int, device):
    """The frozen target forward -- one per batch, serving every anchor.

    logits_to_keep=1 so the 152k-wide lm_head runs on one position instead of all L; only
    the KV is wanted. Mirrors train_adapter.py (training/sft)::run_step exactly.
    """
    kv = DynamicCache()
    v6(input_ids=ids,
       position_ids=torch.arange(L, device=device).unsqueeze(0).expand(ids.shape[0], -1),
       past_key_values=kv, use_cache=True, logits_to_keep=1)
    keys, values = extract_kv(kv, n_layers)
    assert keys[0].shape[2] == L, (
        f"target KV width {keys[0].shape[2]} != L {L}; the adapter mask's target region is "
        f"built for L columns and would be misaligned")
    return keys, values


def run_train_step(v6, step_mod, optimizer, sequences, seq_idx: int, rng: torch.Generator,
                   sample_gen: torch.Generator, cfg: V6RolloutConfig, args, device,
                   model_dtype, mask_id: int, n_layers: int) -> tuple[dict, int]:
    """One full training step. Mirrors dflash run_train_step's contract and return shape.

    No logging/checkpointing/warmup here -- those are main()'s concerns; this is the piece a
    test exercises directly, without argparse/wandb/file I/O in the way.

    metrics["n_anchors_done"] == 0 means every sequence this step was too short for even one
    window -- the caller skips the optimizer step rather than applying an undefined update.
    """
    optimizer.zero_grad()
    n_spec = cfg.n_spec

    ids, anchors, L, seq_idx = make_batch(
        sequences, seq_idx, args.anchors_per_example, cfg.n_anchors, n_spec,
        args._pad_id, rng, device, anchor_cache=args._anchor_cache)
    # A RANK THAT SKIPS ALONE DEADLOCKS THE JOB. DDP's backward is a collective: if rank 2
    # returns early on a too-short batch while the others go on to call backward, they block
    # in the all-reduce forever and the job hangs with no error. So the skip decision is made
    # GLOBALLY before any model call -- if ANY rank has nothing usable, every rank skips.
    skip = torch.tensor([1.0 if ids is None else 0.0], device=device)
    if args._world > 1:
        dist.all_reduce(skip, op=dist.ReduceOp.MAX)
    if skip.item() > 0:
        return {"loss": 0.0, "n_anchors_done": 0, "L": 0.0}, seq_idx

    # HEAVY REGION, OOM-GUARDED. In a real (sharded) run a rank whose shard draws a long
    # sequence (e.g. a long thinking completion) can OOM here while the other ranks sail
    # through their short batches. If it dies mid-step the survivors block forever in
    # backward's gradient all-reduce until the NCCL timeout. So OOM is caught, memory freed,
    # and turned into a GLOBAL skip via an
    # all-reduce placed BEFORE backward: every rank then forgoes the update together and the
    # collective sequence stays identical on all ranks.
    oom = 0
    try:
        a_ids, a_pos, a_mask, labels, keep = build_multi_anchor_inputs(
            ids, anchors, args.n_mask, mask_id, L, model_dtype)
        keys, values = target_kv(v6, ids, L, n_layers, device)

        # ── rollout: sample G proposals per anchor, score them, no grad ──────────────────
        with torch.no_grad():
            logits = step_mod(a_ids, a_pos, a_mask, keys, values, keep)
            tokens, old_lp = sample_proposals(logits, cfg, gen=sample_gen)
            demo_on = args.use_ground_truth_anchor
            if demo_on:
                # Row 0 becomes the true continuation: guaranteed maximum acceptance under
                # greedy exact-match, so every group has one informative member.
                tokens = splice_demonstration(tokens, labels, slot=0)
                old_lp = proposal_logprob(logits, tokens, cfg)
            _, cum = label_match_acceptance(tokens, labels)
            # acc_len ALWAYS comes from hard greedy exact-match -- it is the reported acceptance
            # (== the decode metric), kept identical across reward arms so tau is comparable.
            # Only the REWARD the policy optimises changes with --reward.
            if args.reward == "hard":
                reward = hard_reward(cum, cfg.gamma)
            else:
                reward = score_target_reward(
                    v6, ids, anchors, tokens, cfg, args.reward,
                    args.reward_topk, args.reward_lambda, cum_hard=cum)
            adv = grpo_advantage(reward, cfg.adv_eps)      # per-anchor baseline, see docstring
            acc_len = acceptance_length(cum)

        # ── policy update forward (this is what allocates the backward graph) ────────────
        new_logits = step_mod(a_ids, a_pos, a_mask, keys, values, keep)
        new_lp = proposal_logprob(new_logits, tokens, cfg)
        loss = ppo_clip_loss(new_lp, old_lp, adv, args.clip_eps)
        ce = torch.zeros((), device=device)
        if args.lambda_ce > 0:
            ce = F.cross_entropy(new_logits.float().reshape(-1, new_logits.shape[-1]),
                                 labels.reshape(-1))
            loss = loss + args.lambda_ce * ce
    except torch.cuda.OutOfMemoryError:
        oom = 1
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    # GLOBAL OOM sync, BEFORE any backward: if ANY rank OOM'd this step, no rank runs the
    # update, so nobody enters backward's all-reduce alone and hangs.
    if args._world > 1:
        oom_t = torch.tensor([float(oom)], device=device)
        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
        oom = int(oom_t.item())
    if oom:
        if args._world <= 1:               # no peers to sync with -- fail loudly instead
            raise torch.cuda.OutOfMemoryError(
                "OOM in run_train_step -- lower --anchors-per-example or --max-seq")
        # a skipped step: the caller's n_anchors_done == 0 guard drops it cleanly
        return {"loss": 0.0, "n_anchors_done": 0, "oom": 1.0, "L": float(L)}, seq_idx

    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [p for p in v6.parameters() if p.requires_grad], args.max_grad_norm)
    optimizer.step()

    B, A = anchors.shape
    out = {
        "loss": float(loss.detach()),
        "n_anchors_done": float(B * A),
        # tau: tokens COMMITTED per iteration (1 + accepted drafts), the benchmark's scale.
        "tau": float(acc_len.mean()),
        # policy-only tau, excluding the spliced demonstration row -- THE number that must
        # rise. The all-rows figure is inflated by a row that is correct by construction.
        "tau_policy": float(acc_len[:, :, 1:].mean()) if demo_on else float(acc_len.mean()),
        "tau_max": float(acc_len.max()),
        "reward": float(reward.mean()),
        "grad_norm": float(grad_norm),
        "ratio": float((new_lp.detach() - old_lp).exp().mean()),
        # fraction of groups with zero reward variance, hence zero gradient. High WITH
        # demonstration augmentation on means something else is wrong.
        "degen": float((reward.std(dim=-1) < 1e-8).float().mean()),
        "ce": float(ce.detach()),
        "L": float(L),
    }
    if args._world > 1:
        # Rank 0's tau is a sample of one shard. Averaging makes the logged curve the job's.
        # n_anchors_done is SUMMED, not averaged -- it is a count.
        keys = sorted(out)
        t = torch.tensor([out[k] for k in keys], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= args._world
        out = dict(zip(keys, t.tolist()))
        out["n_anchors_done"] = int(out["n_anchors_done"] * args._world)
    return out, seq_idx


def save_checkpoint(v6, output_dir: Path, step: int, args) -> None:
    """Adapter-only, in train_adapter.py (training/sft)'s wrapper format, so every existing consumer
    (its own --resume-adapter, and the benchmark configs' adapter_ckpt:) can read it.
    inference/dstreamer/benchmark_speedup.py::load_adapter already unwraps "adapter"."""
    ckpt_dir = output_dir / f"step_{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # The architecture goes into the config too, so consumers that rebuild the adapter from
    # it (training/rlvr, the converters) get the real shapes rather than their defaults.
    config = {k: v for k, v in vars(args).items() if k != "_arch"}
    config.update(getattr(args, "_arch", {}))
    torch.save({"step": step,
                "adapter": {k: v for k, v in v6.state_dict().items() if _is_adapter_key(k)},
                "config": config}, ckpt_dir / "adapter.pt")
    print(f"[ckpt] saved -> {ckpt_dir}", flush=True)


def main() -> None:
    args = parse_args()
    # setup_distributed is a no-op returning (0, 1, 0, cuda:0) when RANK is unset, so the
    # single-GPU command is unchanged -- torchrun is what turns this on.
    rank, world, local_rank, device = setup_distributed()
    args._world = world
    is_main = rank == 0
    # Same seed for parameters (ranks must agree on init) but a DIFFERENT stream per rank for
    # sampling, so G proposals are not the identical draw on all 8 GPUs.
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    if is_main:
        print(json.dumps(vars(args), indent=2), flush=True)
        print(f"[dist] world={world} device={device}", flush=True)

    if args.wandb_project and is_main:
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run, config=vars(args))

    tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    args._pad_id = tokenizer.pad_token_id
    if args.window_size is None:
        args.window_size = args.n_mask
    n_spec_chk = args.n_mask - 1
    assert n_spec_chk <= args.window_size - 1, (
        f"n_mask={args.n_mask} gives {n_spec_chk} speculative slots but K={args.window_size} "
        f"can only verify {args.window_size - 1} of them -- the extra slots would be trained "
        f"and then never checked at inference")

    # THE ADAPTER ARCHITECTURE COMES FROM THE CHECKPOINT, NOT FROM DEFAULTS. v6's
    # from_pretrained defaults (n_adapter_layers=4, adapter_mlp_rank=1024,
    # adapter_q_heads=None) are NOT the SFT script's (8 / 256 / 8), so building with either
    # set of defaults gives an adapter whose shapes have nothing to do with the trained one.
    # save() writes vars(args) under "config" precisely so this never has to be guessed.
    ck = Path(args.sft_ckpt)
    peek = {}
    if (ck / "adapter.pt").exists():
        _b = torch.load(ck / "adapter.pt", map_location="cpu", weights_only=False)
        peek = _b.get("config", {}) if isinstance(_b, dict) else {}
        del _b
    arch = dict(n_adapter_layers=peek.get("n_adapter_layers", 8),
                adapter_mlp_rank=peek.get("adapter_mlp_rank", 256),
                adapter_q_heads=peek.get("adapter_q_heads", 8),
                adapter_depth_map=peek.get("adapter_depth_map", None))
    if is_main:
        print(f"[arch] from {'checkpoint config' if peek else 'SFT defaults'}: {arch}", flush=True)
    args._arch = arch   # carried into every RL checkpoint's config (see save_checkpoint)

    # ONE model, not two: v6 is the frozen target plus the trainable adapter, and
    # freeze_base_model() is what makes dflash's target/draft split true inside it.
    # n_mask is ROLLOUT geometry and is deliberately NOT passed -- from_pretrained would
    # forward it to Qwen3ForCausalLM.__init__ and raise TypeError.
    v6 = DiffSpecQwen3ForCausalLM.from_pretrained(
        args.target_model, torch_dtype=dtype,
        attn_implementation=peek.get("attn_impl", "sdpa"), **arch).to(device)
    v6.freeze_base_model()
    n_layers = v6.config.num_hidden_layers

    n_ad, saved_cfg = load_sft_adapter(v6, ck)
    n_train = sum(p.numel() for p in v6.parameters() if p.requires_grad)
    if is_main:
        print(f"[load] SFT adapter from {ck}: {n_ad} adapter tensors; "
              f"trainable params: {n_train/1e6:.1f}M", flush=True)
    if is_main and saved_cfg.get("n_mask") is not None and saved_cfg["n_mask"] != args.n_mask:
        print(f"[load] WARNING: --n-mask {args.n_mask} but the checkpoint trained with "
              f"n_mask={saved_cfg['n_mask']}. The adapter learned one slot count; a "
              f"different one at RL time is an out-of-distribution input.", flush=True)

    # MASK ID IS DERIVED EXACTLY AS SFT DERIVES IT. tok.mask_token_id is a different id for
    # this tokenizer, and the adapter learned "this id means empty slot" -- a different id at
    # RL time makes every mask token an out-of-distribution input.
    mask_id = tokenizer.convert_tokens_to_ids("[MASK]")
    if mask_id is None or mask_id == tokenizer.unk_token_id:
        mask_id = v6.config.vocab_size - 1

    # THE ADAPTER IS THE ONLY THING DDP WRAPS. Every op touching a trainable parameter lives
    # in V6AdapterTrainStep; the frozen 36-layer target forward stays outside it, so DDP does
    # not traverse it and the ranks only sync the 99.7M adapter gradients. Calling
    # v6.model._run_adapter directly instead would bypass DDP entirely -- each rank would
    # apply its own local gradients and they would silently diverge, with no error.
    step_mod = V6AdapterTrainStep(v6).to(device)
    if world > 1:
        step_mod = torch.nn.parallel.DistributedDataParallel(
            step_mod, device_ids=[local_rank] if device.type == "cuda" else None)

    sequences, n_short = load_completions(args.data, tokenizer, args.max_seq)
    if is_main:
        print(f"Loaded {len(sequences)} self-distilled sequences from {args.data} "
              f"({n_short} skipped as too short)", flush=True)
    if not sequences:
        raise ValueError(f"No usable sequences in {args.data}")
    # --subset-n is applied BEFORE sharding, so every rank trains on the SAME small set --
    # sharding 1 sequence across 8 ranks would leave 7 with nothing.
    if args.subset_n:
        sequences = sequences[: args.subset_n]
        if is_main:
            print(f"[subset] cycling {len(sequences)} sequences -- tau must climb toward "
                  f"n_mask={args.n_mask}. This is the gate; a flat curve here means a real "
                  f"run is not worth launching.", flush=True)
    elif world > 1:
        # Disjoint shards: without this every rank trains on the same sequences in the same
        # order, so 8 GPUs do one GPU's work and the gradient is 8 copies of one batch.
        shard = sequences[rank::world]
        assert shard, (f"rank {rank} got an empty shard of {len(sequences)} sequences; "
                       f"world={world} is too large for this dataset")
        if is_main:
            print(f"[dist] sharded {len(sequences)} sequences -> {len(shard)} per rank",
                  flush=True)
        sequences = shard

    cfg = V6RolloutConfig(n_mask=args.n_mask, n_anchors=args.anchors_per_sequence,
                          group_size=args.group_size, temperature=args.temperature,
                          gamma=args.gamma)

    optimizer = torch.optim.AdamW([p for p in v6.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.95))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # TWO generators on purpose. rng is CPU: it drives anchor sampling and data order, which
    # operate on CPU tensors. sample_gen lives on `device` because torch.multinomial rejects a
    # CPU generator for a CUDA input -- passing rng there raises at the first rollout.
    args._anchor_cache = {} if args.fixed_anchors else None
    if args.fixed_anchors and is_main:
        print("[subset] --fixed-anchors: each sequence's anchors are drawn once and reused "
              "every step, so tau is measured on a FIXED set of windows. This is the only "
              "configuration in which 'tau must climb' is a meaningful claim.", flush=True)

    rng = torch.Generator(device="cpu").manual_seed(args.seed + rank)
    sample_gen = torch.Generator(device=device).manual_seed(args.seed + 1000 * (rank + 1))

    # eval prompts loaded on every rank (cheap, tokenizer-only) but only rank 0 evaluates.
    eval_prompts, eval_stops = None, []
    if args.eval_interval:
        eval_prompts = load_eval_prompts(args.eval_prompts, tokenizer, args.eval_n_prompts,
                                         args.max_seq, enable_thinking=args.eval_thinking)
        assert eval_prompts, "--eval-interval is on but no eval prompts loaded"
        eval_stops = DEFAULT_STOPS if args.eval_stop is None else args.eval_stop
        if is_main:
            print(f"[eval] {len(eval_prompts)} prompts from "
                  f"{args.eval_prompts or 'GSM8K test'}, "
                  f"thinking={args.eval_thinking}, "
                  f"stops={eval_stops or 'NONE (decodes to --eval-max-new-tokens)'}",
                  flush=True)

    # ── on-policy buffer ────────────────────────────────────────────────────────────
    ro_cfg, ro_pool, teacher_seqs = None, None, None
    if args.use_self_rollout:
        # Prompts sharded per rank so the ranks generate DIFFERENT trajectories; each rank
        # keeps its own buffer, which is what makes the gradient cover world x the windows.
        src = args.rollout_prompts or args.data
        # FULL prompt pool, NOT the first N: reusing a fixed N-prompt set every refresh makes
        # RL fits those N -- training reward climbs while HELD-OUT real/acc_len drops.
        # DFlash's self_rollout cycles the whole shuffled dataset; mirror that, so each refresh
        # draws a fresh rotating slice and the adapter learns GENERAL acceptance.
        ro_pool = load_eval_prompts(src, tokenizer, 10 ** 9, args.max_seq,
                                    enable_thinking=args.eval_thinking)
        assert ro_pool, f"--use-self-rollout but no prompts loaded from {src}"
        random.Random(args.seed).shuffle(ro_pool)
        ro_pool = ro_pool[rank::world]            # disjoint shard per rank
        ro_cfg = V6SelfRolloutConfig(max_new_tokens=args.rollout_max_new_tokens,
                                     batch_size=args.rollout_batch_size,
                                     max_total_tokens=args.max_seq)
        teacher_seqs = sequences          # kept only for the fallback below
        if is_main:
            print(f"[rollout] ON-POLICY: pool={len(ro_pool)} prompts/rank from {src}, "
                  f"{args.rollout_buffer_prompts} drawn per refresh (rotating), refresh every "
                  f"{args.rollout_refresh_interval} steps, max_new={args.rollout_max_new_tokens}",
                  flush=True)
            print(f"[rollout] the --data completions are NOT used for training windows now, "
                  f"only as a fallback if a refresh yields an empty buffer", flush=True)

    ro_cursor = 0

    def refresh_buffer(step: int):
        """Regenerate with the CURRENT adapter on a FRESH rotating slice of the prompt pool.

        Falls back to the teacher-forced completions rather than crashing if generation
        produced nothing usable -- which happens when acceptance has collapsed so far that
        no row commits a full window. buf_mean_anchors is logged so that shows up as data
        rather than as a mysteriously flat curve.
        """
        nonlocal ro_cursor
        k = args.rollout_buffer_prompts
        if ro_cursor + k > len(ro_pool):          # wrapped the shard -> reshuffle, start over
            random.Random(args.seed + step).shuffle(ro_pool)
            ro_cursor = 0
        prompts = ro_pool[ro_cursor: ro_cursor + k]
        ro_cursor += k
        buf = collect_rollout_buffer(v6, prompts, tokenizer, mask_id, args.window_size,
                                     args.n_mask, ro_cfg, device, dtype, stops=eval_stops)
        st = buffer_stats(buf)
        if is_main:
            print(f"[rollout] step {step}: {st['buf_seqs']} seqs, {st['buf_anchors']} real "
                  f"anchors ({st['buf_mean_anchors']:.1f}/seq, mean gen "
                  f"{st['buf_mean_gen']:.0f} tok)", flush=True)
            if args.wandb_project:
                import wandb
                wandb.log({f"rollout/{k}": v for k, v in st.items()}, step=max(step, 1))
        if not buf:
            print(f"[rollout] WARNING step {step}: empty buffer -- falling back to the "
                  f"teacher-forced completions for this interval. Those satisfy the "
                  f"label-match reward ONLY if they are this target's greedy output; "
                  f"--verify-shortcut is not re-run here, so treat any metrics from this "
                  f"interval as suspect.", flush=True)
            return teacher_seqs
        return buf

    # ORDER MATTERS. The buffer is filled BEFORE --verify-shortcut so the gate checks the
    # sequences actually trained on. Run the other way round it validates the teacher-forced
    # fallback -- which under --use-self-rollout is data the run never touches -- and either
    # blocks a healthy run or passes a broken one.
    if args.use_self_rollout:
        sequences = refresh_buffer(0)

    if args.verify_shortcut and is_main:
        run_verify_shortcut(v6, step_mod, sequences, cfg, args, device, dtype, mask_id,
                            n_layers, rng, sample_gen)
    if world > 1:
        dist.barrier()   # the gate runs on rank 0; the others must not race into step 1

    t0 = time.perf_counter()
    seq_idx = 0
    n_skipped = 0

    for step in range(1, args.max_steps + 1):
        _apply_warmup(optimizer, step, args.warmup_steps, args.lr)

        if (args.use_self_rollout and step > 1
                and step % args.rollout_refresh_interval == 0):
            sequences = refresh_buffer(step)
            seq_idx = 0                    # new buffer -- cycle from the front
            if args._anchor_cache is not None:
                args._anchor_cache.clear()  # cached anchors index the OLD buffer
            if world > 1:
                dist.barrier()             # ranks generate at different speeds

        metrics, seq_idx = run_train_step(
            v6, step_mod, optimizer, sequences, seq_idx, rng, sample_gen, cfg, args, device,
            dtype, mask_id, n_layers)

        # Per-rank heartbeat: printed by EVERY rank so a stalled rank (OOM hang on a long
        # shard, a dead GPU) shows up as the one that stopped emitting. Before the skip
        # `continue`, so skipped/OOM steps still beat.
        if args.heartbeat_interval and step % args.heartbeat_interval == 0:
            print(f"[hb] rank {rank} step {step} L={int(metrics.get('L', 0))} "
                  f"n={int(metrics['n_anchors_done'])} t={time.perf_counter()-t0:.0f}s",
                  flush=True)

        if metrics["n_anchors_done"] == 0:
            n_skipped += 1
            if metrics.get("oom") and is_main:
                print(f"[skip] step {step}: OOM on >=1 rank -> global skip "
                      f"({n_skipped} skipped total)", flush=True)
            continue   # too-short batch, or an OOM that every rank agreed to skip

        if step % args.log_interval == 0 and is_main:
            elapsed = time.perf_counter() - t0
            print(f"step {step:5d}  loss={metrics['loss']:+.4f}  "
                  f"tau={metrics['tau']:.3f}  tau_pol={metrics['tau_policy']:.3f}  "
                  f"reward={metrics['reward']:.3f}  ratio={metrics['ratio']:.3f}  "
                  f"degen={metrics['degen']:.2f}  gnorm={metrics['grad_norm']:.3f}  "
                  f"L={int(metrics.get('L', 0))}  skipped={n_skipped}  "
                  f"elapsed={elapsed:.0f}s", flush=True)
            if args.wandb_project:
                import wandb
                wandb.log({**{k: v for k, v in metrics.items() if k != "n_anchors_done"},
                            "lr": optimizer.param_groups[0]["lr"],
                            "skipped_total": n_skipped,
                            "tau_headroom": args.n_mask - metrics["tau_policy"]},
                          step=step)

        # ── real-decode acceptance: the number that actually predicts the benchmark ──
        if args.eval_interval and step % args.eval_interval == 0:
            if is_main:
                # THE UNWRAPPED MODEL, never step_mod: the decode loop must not run through
                # the DDP module, or the collectives DDP expects would deadlock against the
                # ranks sitting in the barrier below.
                _, et = real_acceptance_eval(
                    v6, eval_prompts, tokenizer, mask_id, args.window_size, args.n_mask,
                    args.eval_max_new_tokens, device, dtype, amp=False,
                    stops=eval_stops)
                acc = et["mean_accept_len"]
                proj = (1 + acc) / SPEC_AR_COST_RATIO
                # SCALE: mean_accept_len is ACCEPTED DRAFTS (decode_spec.py subtracts 1);
                # tau_policy is COMMITTED tokens. tau_policy - 1 is the comparable figure.
                # Getting this wrong manufactures a gap of exactly 1.0.
                tf = metrics["tau_policy"] - 1.0
                print(f"  [real] step {step:5d}  acc_len {acc:.3f}/{cfg.n_spec}  -> "
                      f"{proj:.2f}x  | windows {et['n_windows']}  "
                      f"tok/s {et['total_tokens']/max(et['total_ms']/1000, 1e-9):.1f}  "
                      f"| teacher-forced said {tf:.3f} (gap {tf - acc:+.3f})", flush=True)
                if args.wandb_project:
                    import wandb
                    wandb.log({"real/acc_len": acc, "real/proj_speedup": proj,
                               "real/windows": et["n_windows"],
                               "real/tok_per_s": et["total_tokens"]
                                                 / max(et["total_ms"] / 1000, 1e-9),
                               # the optimism of the training metric: teacher forcing never
                               # pays for a rejection changing every later window's context
                               "real/tf_gap": tf - acc}, step=step)
            if world > 1:
                dist.barrier()   # rank 0 decodes while the others wait; NCCL timeout is 60min

        if args.save_interval > 0 and step % args.save_interval == 0 and is_main:
            save_checkpoint(v6, output_dir, step, args)

    if is_main:
        save_checkpoint(v6, output_dir, args.max_steps, args)
        print("Done.", flush=True)
    if world > 1:
        dist.barrier()          # rank 0 must finish writing before any rank exits
        dist.destroy_process_group()


def run_verify_shortcut(v6, step_mod, sequences, cfg, args, device, dtype, mask_id,
                        n_layers, rng, sample_gen) -> None:
    """Gate the no-target-verify reward on THIS dataset before training on it.

    A mismatch means the completions are not this target's own greedy output, so the reward
    is training against the wrong acceptance criterion -- the failure mode that produces
    "RL ran, acceptance did not improve". Failing here is the correct outcome, not something
    to skip past.
    """
    print(f"[verify] checking the label-match reward against an explicit target verify on "
          f"{args.verify_shortcut} sequences ...", flush=True)
    n_spec = cfg.n_spec
    total = mism = 0
    example = None
    for i in range(min(args.verify_shortcut, len(sequences))):
        entry = sequences[i]
        # 3-tuple => a self-rollout buffer entry carrying real anchors. Check THOSE: the
        # windows uniform sampling would pick are not the windows training uses.
        s, pl, cands = entry if len(entry) == 3 else (entry[0], entry[1], None)
        a = (sample_from_candidates(cands, cfg.n_anchors, rng) if cands
             else sample_anchors(pl, s.shape[0], n_spec, cfg.n_anchors, rng))
        if a is None:
            continue
        ids = s.unsqueeze(0).to(device)
        anchors = a.unsqueeze(0).to(device)
        L = ids.shape[1]
        a_ids, a_pos, a_mask, labels, keep = build_multi_anchor_inputs(
            ids, anchors, args.n_mask, mask_id, L, dtype)
        keys, values = target_kv(v6, ids, L, n_layers, device)
        with torch.no_grad():
            logits = step_mod(a_ids, a_pos, a_mask, keys, values, keep)
            tokens, _ = sample_proposals(logits, cfg, gen=sample_gen)
        n_check, n_mis, first = verify_acceptance_against_target(
            v6, ids, anchors, tokens, labels, cfg)
        total += n_check
        mism += n_mis
        if first is not None and example is None:
            example = (i, first)
    # RATE, not first-hit: sampled data disagrees systematically (>>tol); bf16 greedy is not
    # bitwise-reproducible across the reward path and the verify path, so correct target-greedy
    # data still shows a few % near-tie flips. Fail only when the rate says "wrong criterion".
    rate = mism / max(total, 1)
    if rate > args.verify_tolerance:
        raise AssertionError(
            f"label-match reward disagrees with an explicit target verify on {mism}/{total} "
            f"pairs ({rate:.1%} > tol {args.verify_tolerance:.1%}); e.g. sequence {example[0]}: "
            f"{example[1]}. The completions are not this target's greedy output, so the reward "
            f"is training the wrong acceptance criterion. Do not train on this data without "
            f"fixing it (see rollout.py's module docstring).")
    print(f"[verify] OK -- {mism}/{total} pairs disagree ({rate:.1%} <= tol "
          f"{args.verify_tolerance:.1%}); residual is bf16 near-tie noise, not sampled data. "
          f"The reward needs no target forward on this data.", flush=True)


if __name__ == "__main__":
    main()
