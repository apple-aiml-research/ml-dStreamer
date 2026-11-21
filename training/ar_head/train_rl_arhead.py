#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""GRPO (reward = speculative acceptance) for the autoregressive GRU draft head.

This is the RL stage on top of a token-feedback SFT base (train_arhead.py --feedback token).
It only makes sense on TOKEN feedback: there the sampled token feeds forward, so the G sampled
paths genuinely branch and GRPO can learn WHICH speculations land. On feature feedback the
recurrence is deterministic and GRPO degenerates to per-slot reweighting (assert guards this).

Per window:
  1. ROLLOUT (no grad): sample G paths per anchor from head.draft(sample=True). Splice the
     ground-truth continuation (= target greedy, our labels) in as group row 0 so every group
     has one max-acceptance member (demonstration-augmented GRPO, dflash --use-ground-truth-anchor).
  2. REWARD: label_match_acceptance(tokens, labels) -> cum -> hard_reward (discounted acceptance,
     the exact acc_len objective). No target forward needed -- labels ARE the target greedy for
     self-generated data.
  3. ADVANTAGE: grpo_advantage (per-anchor baseline over the G group members).
  4. UPDATE (grad): recompute path logprob under the current policy, PPO-clip against the
     detached rollout logprob. Optional CE anchor (--lambda-ce) keeps it near the SFT solution.

Adds NO inference overhead -- it only moves the head's weights; decode is unchanged. Reads the
SFT ckpt's config.json to rebuild the exact arch.

    PYTHONPATH=. torchrun --nproc_per_node 8 --standalone training/ar_head/train_rl_arhead.py \
        --ckpt-dir <path/to/arhead_sft/step_N> \
        --data <path/to/completions.jsonl> --stream --stream-buffer 50000 --train-adapter \
        --group-size 8 --temperature 1.0 --gamma 0.9 --use-ground-truth-anchor \
        --anchors-per-seq 16 --batch-size 2 --lr 2e-6 --steps 3000 \
        --eval-every 200 --eval-prompts <path/to/eval_prompts.jsonl> \
        --save-every 500 --output-dir /tmp/arhead_rl \
        --wandb-project dstreamer-rl --wandb-name arhead-token-grpo
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, DynamicCache

from inference.dstreamer.modeling import DiffSpecQwen3ForCausalLM
from inference.dstreamer.arhead import GRUSpecHead
from training.sft.train_adapter import (
    _FrozenKV, _iter_jsonl_shuffled, build_multi_anchor_inputs, extract_kv,
    format_prompt, load_completions, lr_at, sample_anchors, setup_distributed, AnchorCycler,
)
from training.ar_head.train_arhead import _batch_from_picked, free_running_acc_len, save_head
from training.rl.rollout import (
    acceptance_length, grpo_advantage, hard_reward, label_match_acceptance,
    ppo_clip_loss, splice_demonstration,
)


class ARHeadRLStep(nn.Module):
    """DDP-visible policy forward: recompute slot features (grad per freeze) and score a FIXED
    token path under the current policy -> per-path logprob [N, G]. The rollout (sampling) runs
    outside this, no_grad, on the unwrapped head."""

    def __init__(self, head: GRUSpecHead, n_mask: int, freeze_adapter: bool):
        super().__init__()
        self.head = head
        self.v6 = head.base
        self.n_mask = n_mask
        self.freeze_adapter = freeze_adapter

    def _slot_feats(self, a_ids, a_pos, a_mask, keys, values):
        gctx = torch.no_grad() if self.freeze_adapter else contextlib.nullcontext()
        with gctx:
            h = self.v6.model._run_adapter(a_ids, a_pos, a_mask, _FrozenKV(keys, values))
        B, S = a_ids.shape
        A = S // self.n_mask
        H = h.shape[-1]
        return h.view(B, A, self.n_mask, H)[:, :, 1:, :].reshape(B * A, self.n_mask - 1, H)

    def forward(self, a_ids, a_pos, a_mask, keys, values, anchor_flat, tokens_flat, G):
        slot_feats = self._slot_feats(a_ids, a_pos, a_mask, keys, values)       # [N, n_spec, H]
        N, n_spec, H = slot_feats.shape
        sf_g = slot_feats.unsqueeze(1).expand(N, G, n_spec, H).reshape(N * G, n_spec, H)
        lp = self.head.path_logprob(sf_g, anchor_flat, tokens_flat)             # [N*G, n_spec]
        return lp.sum(-1).view(N, G)                                            # per-path logprob


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-dir", required=True, help="SFT base: config.json + adapter.pt + head.pt")
    p.add_argument("--model", default=None, help="override config.json model")
    p.add_argument("--data", required=True)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--stream-buffer", type=int, default=50000)
    p.add_argument("--attn-impl", default="sdpa")
    # RL
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--adv-eps", type=float, default=1e-8)
    p.add_argument("--lambda-ce", type=float, default=0.0,
                   help="weight on a CE-to-labels anchor added to the PPO loss (keeps the policy "
                        "near the SFT solution; 0 = pure GRPO).")
    p.add_argument("--use-ground-truth-anchor", action="store_true", default=True,
                   help="splice the true continuation as group row 0 (demonstration-augmented).")
    p.add_argument("--no-ground-truth-anchor", dest="use_ground_truth_anchor", action="store_false")
    p.add_argument("--freeze-adapter", action="store_true", help="train only the GRU head")
    p.add_argument("--train-adapter", action="store_true", help="co-train adapter + head")
    # optim / data
    p.add_argument("--anchors-per-seq", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--min-lr-ratio", type=float, default=1.0, help="1.0 = flat LR (RL default)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--assume-thinking", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    # eval / io
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-prompts", default=None)
    p.add_argument("--eval-windows", type=int, default=256)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-name", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    assert args.freeze_adapter ^ args.train_adapter, \
        "pick exactly one of --freeze-adapter / --train-adapter"
    from inference.dstreamer._kv_compat import install_kv_compat
    install_kv_compat()
    rank, world, local, device = setup_distributed()
    is_main = rank == 0

    d = Path(args.ckpt_dir)
    cfg = json.load(open(d / "config.json"))
    model_name = args.model or cfg["model"]
    assert cfg.get("feedback") == "token", (
        f"GRPO needs a TOKEN-feedback base (coherent sampled paths); ckpt feedback="
        f"{cfg.get('feedback')}. Feature feedback makes GRPO degenerate to per-slot reweighting.")
    n_mask = cfg["n_mask"]
    n_spec = n_mask - 1
    G = args.group_size
    model_dtype = torch.bfloat16
    amp = device.type == "cuda"

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    v6 = DiffSpecQwen3ForCausalLM.from_pretrained(
        model_name, n_adapter_layers=cfg["n_adapter_layers"],
        adapter_depth_map=cfg.get("adapter_depth_map"),
        adapter_mlp_rank=cfg["adapter_mlp_rank"], adapter_q_heads=cfg["adapter_q_heads"],
        torch_dtype=model_dtype, attn_implementation=args.attn_impl).to(device)
    v6.freeze_base_model()
    n_layers = v6.config.num_hidden_layers
    mask_id = cfg["mask_id"]

    ad = torch.load(d / "adapter.pt", map_location="cpu")
    _, unexp = v6.load_state_dict(ad.get("adapter", ad), strict=False)
    assert not unexp, f"unexpected adapter keys: {unexp[:5]}"

    for prm in v6.parameters():
        prm.requires_grad = False
    if args.train_adapter:
        for name, prm in v6.named_parameters():
            if ".adapter_layers." in name or name.startswith("model.adapter_norm"):
                prm.requires_grad = True

    head = GRUSpecHead(v6, gru_hidden=cfg["gru_hidden"], feedback="token").to(device)
    hs = torch.load(d / "head.pt", map_location="cpu")
    head.cell.load_state_dict(hs["cell"])
    head.to_logit.load_state_dict(hs["to_logit"])
    if is_main:
        print(f"[rl] loaded SFT base {d} (step {hs.get('step')})  feedback=token "
              f"gru_hidden={cfg['gru_hidden']} window={cfg['window_size']} G={G}", flush=True)

    if amp:
        for prm in list(head.trainable_parameters()) + [p for p in v6.parameters() if p.requires_grad]:
            prm.data = prm.data.float()

    step_mod = ARHeadRLStep(head, n_mask, args.freeze_adapter).to(device)
    if world > 1:
        step_mod = DDP(step_mod, device_ids=[local] if device.type == "cuda" else None,
                       find_unused_parameters=False)
    trainable = [p for p in step_mod.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    if is_main:
        print(f"[rl] trainable {sum(p.numel() for p in trainable)/1e6:.2f}M  "
              f"(freeze_adapter={args.freeze_adapter}) world={world}", flush=True)

    enable_thinking = args.assume_thinking
    train_seqs = cycler = stream_iter = None
    if args.stream:
        stream_iter = _iter_jsonl_shuffled(args.data, args.stream_buffer, random.Random(args.seed + rank))
    else:
        train_seqs, n_short = load_completions(args.data, tok, args.max_seq_len, enable_thinking)
        cycler = AnchorCycler(train_seqs, n_spec, torch.Generator().manual_seed(args.seed))
    eval_seqs = None
    if args.eval_prompts and is_main:
        eval_seqs, _ = load_completions(args.eval_prompts, tok, args.max_seq_len, enable_thinking)

    wb = None
    if args.wandb_project and is_main:
        import wandb
        wb = wandb.init(project=args.wandb_project, name=args.wandb_name, config={**vars(args), **cfg})

    gen = torch.Generator().manual_seed(args.seed + 7 + rank)
    sample_gen = torch.Generator(device=device).manual_seed(args.seed + 99 + rank)

    def make_batch_eager(want):
        picked = []
        while len(picked) < want:
            idx = int(torch.randint(len(train_seqs), (1,), generator=gen).item())
            s, pl = train_seqs[idx]
            a = cycler.take(idx, args.anchors_per_seq)
            if a is not None:
                picked.append((s, a))
        return _batch_from_picked(picked, tok.pad_token_id, device)

    def make_batch_stream(want):
        picked = []
        while len(picked) < want:
            rec = next(stream_iter)
            q = rec.get("prompt") or rec.get("question") or rec.get("text")
            think = rec.get("thinking")
            think = enable_thinking if think is None else bool(think)
            fp = format_prompt(tok, q, think)
            ids = tok.encode(fp + rec.get("completion", ""), add_special_tokens=False)[: args.max_seq_len]
            pl = len(tok.encode(fp, add_special_tokens=False))
            s = torch.tensor(ids, dtype=torch.long)
            a = sample_anchors(pl, s.shape[0], n_spec, args.anchors_per_seq, gen)
            if a is not None:
                picked.append((s, a))
        return _batch_from_picked(picked, tok.pad_token_id, device)

    out_dir = Path(args.output_dir)
    ckpt_config = {**cfg, "rl": True, "group_size": G, "gamma": args.gamma,
                   "temperature": args.temperature, "clip_eps": args.clip_eps,
                   "lambda_ce": args.lambda_ce, "rl_lr": args.lr}

    for step in range(args.steps):
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)

        ids_seq, anchors, L = (make_batch_stream(args.batch_size) if args.stream
                               else make_batch_eager(args.batch_size))
        a_ids, a_pos, a_mask, labels, _ = build_multi_anchor_inputs(
            ids_seq, anchors, n_mask, mask_id, L, model_dtype)
        B, A = anchors.shape
        N = B * A
        anchor_flat = a_ids[:, 0::n_mask].reshape(N)
        anc_g = anchor_flat.unsqueeze(1).expand(N, G).reshape(N * G)
        labels_flat = labels.reshape(N, n_spec)
        labels1 = labels_flat.view(1, N, n_spec)

        with torch.no_grad():
            kv = DynamicCache()
            v6(input_ids=ids_seq,
               position_ids=torch.arange(L, device=device).unsqueeze(0).expand(B, -1),
               past_key_values=kv, use_cache=True, logits_to_keep=1)
            keys, values = extract_kv(kv, n_layers)

        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()

        # ── rollout: sample G coherent paths, splice demo, reward, advantage (all no grad) ──
        with torch.no_grad(), ctx:
            base = step_mod.module if world > 1 else step_mod
            slot_feats = base._slot_feats(a_ids, a_pos, a_mask, keys, values)     # [N, n_spec, H]
            H = slot_feats.shape[-1]
            sf_g = slot_feats.unsqueeze(1).expand(N, G, n_spec, H).reshape(N * G, n_spec, H)
            tokens_flat, _ = head.draft(sf_g, anc_g, sample=True, temperature=args.temperature,
                                        generator=sample_gen, need_logprobs=False)   # [N*G, n_spec]
            tokens = tokens_flat.view(1, N, G, n_spec)
            if args.use_ground_truth_anchor:
                tokens = splice_demonstration(tokens, labels1, slot=0)
                tokens_flat = tokens.view(N * G, n_spec)
            old_lp = head.path_logprob(sf_g, anc_g, tokens_flat).sum(-1).view(1, N, G)
            _, cum = label_match_acceptance(tokens, labels1)
            reward = hard_reward(cum, args.gamma)                                   # [1,N,G]
            adv = grpo_advantage(reward, args.adv_eps)                              # [1,N,G]
            acc_len = acceptance_length(cum).mean()

        # ── policy update ──────────────────────────────────────────────────────────────────
        step_mod.train()
        with ctx:
            new_lp = step_mod(a_ids, a_pos, a_mask, keys, values, anc_g, tokens_flat, G)  # [N,G]
        new_lp = new_lp.view(1, N, G)
        loss = ppo_clip_loss(new_lp, old_lp, adv, args.clip_eps)
        if args.lambda_ce > 0:
            with ctx:
                ce_logits = base.head.forward_train(
                    base._slot_feats(a_ids, a_pos, a_mask, keys, values),
                    _prev_from_labels(a_ids, labels, n_mask))
            ce = F.cross_entropy(ce_logits.float().reshape(N * n_spec, -1), labels.reshape(N * n_spec))
            loss = loss + args.lambda_ce * ce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        opt.step()

        if is_main and step % args.log_every == 0:
            print(f"[rl] step {step} loss {loss.item():.4f} reward {reward.mean().item():.3f} "
                  f"acc_len {acc_len.item():.3f} adv_std {adv.std().item():.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
            if wb:
                wb.log({"loss": loss.item(), "reward": reward.mean().item(),
                        "acc_len_rollout": acc_len.item(), "adv_std": adv.std().item(),
                        "lr": opt.param_groups[0]["lr"]}, step=step)

        if is_main and eval_seqs and args.eval_every and step > 0 and step % args.eval_every == 0:
            head.eval()
            evg = torch.Generator().manual_seed(999)
            n_seq = max(1, args.eval_windows // args.anchors_per_seq)
            picked = []
            for s, pl in eval_seqs[:n_seq]:
                aa = sample_anchors(pl, s.shape[0], n_spec, args.anchors_per_seq, evg)
                if aa is not None:
                    picked.append((s, aa))
            if picked:
                ids_e, anchors_e, Le = _batch_from_picked(picked, tok.pad_token_id, device)
                real = free_running_acc_len(head, v6, ids_e, anchors_e, n_mask, mask_id,
                                            Le, model_dtype, device, 0, amp)
                print(f"[rl-eval] step {step} real_acc_len {real:.3f}", flush=True)
                if wb:
                    wb.log({"real_acc_len": real}, step=step)

        if is_main and args.save_every and step > 0 and step % args.save_every == 0:
            save_head(head, out_dir, step, ckpt_config, opt)
            print(f"[rl-save] -> {out_dir}/step_{step}", flush=True)

    if is_main:
        save_head(head, out_dir, args.steps, ckpt_config, opt)
        print(f"[rl-done] -> {out_dir}/step_{args.steps}", flush=True)
    if world > 1:
        dist.destroy_process_group()


def _prev_from_labels(a_ids, labels, n_mask):
    """prev_tokens [N, n_spec] for the CE anchor (same as SFT's _prev_tokens)."""
    B, A, n_spec = labels.shape
    anchor_tok = a_ids[:, 0::n_mask].unsqueeze(2)
    return torch.cat([anchor_tok, labels[:, :, :-1]], dim=2).reshape(B * A, n_spec)


if __name__ == "__main__":
    main()
