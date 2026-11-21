#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Stage-1 SFT for the autoregressive GRU draft head (GRUSpecHead) on top of a frozen dStreamer adapter.

Reuses train_adapter's window construction VERBATIM (same anchors, same labels), so the only
variable vs the parallel baseline is the AR head -- an apples-to-apples acc_len comparison.

Per window the parallel adapter gives per-slot features h[B,A,n_mask,H]; the MASK slots
(m=1..n_spec) are the draft features. The GRU predicts slot m conditioned on the TRUE token at
m-1 (teacher forcing): prev_tokens = [anchor_tok, label_0, ..., label_{n_spec-2}], labels unchanged.

Two run modes (same script):
  * RUN 1 (isolate the head):  --resume-adapter <w8 ckpt> --freeze-adapter
      adapter frozen; only GRU trains; identity-init means step 0 == the parallel baseline.
  * RUN 2 (smaller adapter):   --n-adapter-layers 4 --train-adapter
      fresh smaller adapter co-trained with the GRU (no resume).

Eval reports the honest free-running acc_len (feeds the head's OWN drafts), plus the teacher-
forced tf_acc_len on train batches (upper bound). Their gap is how much AR error compounds.

    PYTHONPATH=. torchrun --nproc_per_node 8 --standalone training/ar_head/train_arhead.py \
        --model Qwen/Qwen3-4B --data <path/to/completions.jsonl> \
        --resume-adapter <path/to/adapter.pt> --freeze-adapter \
        --n-adapter-layers 8 --adapter-q-heads 8 --adapter-mlp-rank 512 \
        --window-size 8 --n-mask 8 --anchors-per-seq 16 \
        --batch-size 2 --lr 1e-3 --steps 20000 --max-seq-len 4096 \
        --eval-every 500 --eval-prompts <path/to/eval_prompts.jsonl> \
        --save-every 2000 --output-dir arhead_check
"""

from __future__ import annotations

import argparse
import contextlib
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
    AnchorCycler,
    _FrozenKV,
    _iter_jsonl_shuffled,
    build_multi_anchor_inputs,
    extract_kv,
    format_prompt,
    load_completions,
    lr_at,
    sample_anchors,
    setup_distributed,
    window_diagnostics,
)


# ── the DDP-visible compute (every op touching a trainable param lives here) ───────
class ARHeadTrainStep(nn.Module):
    def __init__(self, head: GRUSpecHead, n_mask: int, freeze_adapter: bool, sched_prob: float = 0.0):
        super().__init__()
        self.head = head
        self.v6 = head.base
        self.n_mask = n_mask
        self.freeze_adapter = freeze_adapter
        self.sched_prob = sched_prob

    def forward(self, a_ids, a_pos, a_mask, keys, values, prev_tokens):
        # adapter features: no_grad when frozen (a constant input to the GRU), else co-trained
        gctx = torch.no_grad() if self.freeze_adapter else contextlib.nullcontext()
        with gctx:
            h = self.v6.model._run_adapter(a_ids, a_pos, a_mask, _FrozenKV(keys, values))
        B, S = a_ids.shape
        A = S // self.n_mask
        H = h.shape[-1]
        slot_feats = h.view(B, A, self.n_mask, H)[:, :, 1:, :].reshape(B * A, self.n_mask - 1, H)
        logits = self.head.forward_train(slot_feats, prev_tokens, sched_prob=self.sched_prob)
        return logits.view(B, A * (self.n_mask - 1), -1)


def _prev_tokens(a_ids, labels, n_mask):
    """prev_tokens [B*A, n_spec]: slot 0 conditions on the anchor's real token (a_ids slot 0),
    slot m>0 on the true token at slot m-1 (labels[..., m-1])."""
    B, A, n_spec = labels.shape
    anchor_tok = a_ids[:, 0::n_mask].unsqueeze(2)                        # [B, A, 1]
    prev = torch.cat([anchor_tok, labels[:, :, :-1]], dim=2)            # [B, A, n_spec]
    return prev.reshape(B * A, n_spec)


def _batch_from_picked(picked, pad_id, device):
    L = max(s.shape[0] for s, _ in picked)
    ids_b = torch.full((len(picked), L), pad_id, dtype=torch.long)
    for i, (s, _) in enumerate(picked):
        ids_b[i, :s.shape[0]] = s
    anchors = torch.stack([a for _, a in picked])
    return ids_b.to(device), anchors.to(device), L


@torch.no_grad()
def free_running_acc_len(head, v6, ids_seq, anchors, n_mask, mask_id, L, dtype, device,
                         attn_window, amp):
    """Honest acc_len: let the head draft AR (its own tokens), compare the greedy prefix to the
    true continuation (labels). acc_len = mean number of leading slots that match (cumprod)."""
    a_ids, a_pos, a_mask, labels, _ = build_multi_anchor_inputs(
        ids_seq, anchors, n_mask, mask_id, L, dtype, attn_window=attn_window)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()
    with ctx:
        kv = DynamicCache()
        v6(input_ids=ids_seq,
           position_ids=torch.arange(L, device=device).unsqueeze(0).expand(ids_seq.shape[0], -1),
           past_key_values=kv, use_cache=True, logits_to_keep=1)
        keys, values = extract_kv(kv, len(v6.model.layers))
        h = v6.model._run_adapter(a_ids, a_pos, a_mask, _FrozenKV(keys, values))
        B, S = a_ids.shape
        A = S // n_mask
        H = h.shape[-1]
        slot_feats = h.view(B, A, n_mask, H)[:, :, 1:, :].reshape(B * A, n_mask - 1, H)
        anchor_tok = a_ids[:, 0::n_mask].reshape(B * A)
        drafted, _ = head.draft(slot_feats, anchor_tok, need_logprobs=False)  # [B*A, n_spec]
    match = (drafted == labels.reshape(B * A, n_mask - 1)).long()
    return torch.cumprod(match, dim=1).sum(dim=1).float().mean().item()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--data", required=True)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--stream-buffer", type=int, default=50000)
    # adapter arch (MUST match --resume-adapter if resuming)
    p.add_argument("--n-adapter-layers", type=int, default=8)
    p.add_argument("--adapter-q-heads", type=int, default=8)
    p.add_argument("--adapter-mlp-rank", type=int, default=512)
    p.add_argument("--adapter-depth-map", type=int, nargs="*", default=None)
    p.add_argument("--window-size", type=int, default=8)
    p.add_argument("--n-mask", type=int, default=8)
    p.add_argument("--attn-window", type=int, default=0)
    p.add_argument("--attn-impl", default="sdpa")
    # head
    p.add_argument("--gru-hidden", type=int, default=0, help="0 = hidden_size")
    p.add_argument("--feedback", default="token", choices=["token", "feature"],
                   help="token = feed drafted token's embedding (lm_head per AR step; needs "
                        "scheduled sampling for exposure bias). feature = feed the slot feature "
                        "forward (ONE batched lm_head; deterministic -> no exposure bias, minimal "
                        "overhead). Recommended: feature.")
    p.add_argument("--resume-adapter", default=None, help="trained parallel adapter.pt to resume")
    p.add_argument("--resume-head", default=None, help="GRU head .pt to resume")
    p.add_argument("--freeze-adapter", action="store_true",
                   help="train ONLY the GRU head (adapter frozen). Pairs with --resume-adapter.")
    p.add_argument("--train-adapter", action="store_true",
                   help="co-train the adapter with the head (e.g. a fresh smaller adapter).")
    p.add_argument("--scheduled-sampling", type=float, default=0.0,
                   help="prob of feeding the head's OWN prev-step argmax instead of the true "
                        "token during training (exposure-bias fix for free-running collapse). "
                        "0 = teacher forcing (default); 0.25-0.5 is a reasonable range.")
    # optim
    p.add_argument("--anchors-per-seq", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--slot-weights", type=float, nargs="+", default=None,
                   help="explicit per-slot CE weights (n_spec values). Overrides the decay args.")
    p.add_argument("--loss-decay-gamma", type=float, default=None,
                   help="DFlash loss weighting (paper eq 4): w_k = exp(-(k-1)/gamma) for slot "
                        "k=1..n_spec. Larger gamma = gentler decay. Emphasises early slots, which "
                        "gate acceptance (an early error invalidates all later tokens).")
    p.add_argument("--slot-loss-decay", type=float, default=None,
                   help="geometric equivalent: slot m weight = decay^m (= exp(-(k-1)/gamma) with "
                        "decay=exp(-1/gamma)). Use --loss-decay-gamma to match DFlash directly.")
    p.add_argument("--resume-optim", default=None,
                   help="optim.pt (AdamW state) to restore -- resume WITHOUT this resets Adam "
                        "moments and spikes the loss. Saved next to head.pt/adapter.pt.")
    p.add_argument("--start-step", type=int, default=0,
                   help="continue the LR cosine from this step (set = the resumed ckpt's step and "
                        "--steps = the original total) so LR does NOT re-warm/jump. Also offsets "
                        "logging/saving so step numbers stay continuous.")
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--assume-thinking", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    # eval / io
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-prompts", default=None)
    p.add_argument("--eval-windows", type=int, default=256)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-name", default=None)
    return p.parse_args()


def save_head(head, out_dir: Path, step: int, config: dict, optimizer=None):
    """Save the GRU head, the adapter weights, a config.json, AND the optimizer state side by
    side, so each checkpoint is fully self-describing and cleanly resumable. head.pt (cell +
    to_logit), adapter.pt (adapter_layers + adapter_norm, same format train_adapter uses),
    config.json (arch + settings), optim.pt (AdamW state -- restore via --resume-optim so a
    resume does not reset Adam moments and spike the loss)."""
    out = out_dir / f"step_{step}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"cell": head.cell.state_dict(),
                "to_logit": head.to_logit.state_dict(),
                "gru_hidden": head.gru_hidden, "step": step}, out / "head.pt")
    v6 = head.base
    adapter_sd = {k: v for k, v in v6.state_dict().items()
                  if ".adapter_layers." in k or k.startswith("model.adapter_norm")}
    torch.save({"adapter": adapter_sd, "step": step}, out / "adapter.pt")
    if optimizer is not None:
        torch.save({"optim": optimizer.state_dict(), "step": step}, out / "optim.pt")
    import json as _json
    with open(out / "config.json", "w") as f:
        _json.dump({**config, "step": step}, f, indent=2)


def main():
    args = parse_args()
    assert args.freeze_adapter ^ args.train_adapter, \
        "pick exactly one of --freeze-adapter / --train-adapter"
    rank, world, local, device = setup_distributed()
    is_main = rank == 0
    n_spec = args.n_mask - 1
    model_dtype = torch.bfloat16
    amp = device.type == "cuda"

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

    # mask id MUST match train_adapter / the decode loop (the adapter learned this id)
    mask_id = tok.convert_tokens_to_ids("[MASK]")
    if mask_id is None or mask_id == tok.unk_token_id:
        mask_id = v6.config.vocab_size - 1

    if args.resume_adapter:
        ck = torch.load(args.resume_adapter, map_location="cpu")
        sd = ck.get("adapter", ck)
        loaded = [k for k in sd if ".adapter_layers." in k or k.startswith("model.adapter_norm")]
        assert loaded, f"{args.resume_adapter} holds no adapter keys; got {list(sd)[:3]}"
        _, unexpected = v6.load_state_dict(sd, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        if is_main:
            print(f"[resume-adapter] {len(loaded)} tensors from {args.resume_adapter}", flush=True)

    # freeze policy: everything off, then turn the adapter back on only if co-training
    for prm in v6.parameters():
        prm.requires_grad = False
    if args.train_adapter:
        for name, prm in v6.named_parameters():
            if ".adapter_layers." in name or name.startswith("model.adapter_norm"):
                prm.requires_grad = True

    head = GRUSpecHead(v6, gru_hidden=(args.gru_hidden or None), feedback=args.feedback).to(device)
    if args.resume_head:
        hs = torch.load(args.resume_head, map_location="cpu")
        head.cell.load_state_dict(hs["cell"])
        head.to_logit.load_state_dict(hs["to_logit"])
        if is_main:
            print(f"[resume-head] {args.resume_head} (step {hs.get('step')})", flush=True)

    # fp32 master weights for the trainable stack (autocast casts to bf16 per-op)
    if amp:
        for prm in list(head.trainable_parameters()) + [p for p in v6.parameters() if p.requires_grad]:
            prm.data = prm.data.float()

    step_mod = ARHeadTrainStep(head, args.n_mask, args.freeze_adapter,
                               sched_prob=args.scheduled_sampling).to(device)
    if world > 1:
        step_mod = DDP(step_mod, device_ids=[local] if device.type == "cuda" else None,
                       find_unused_parameters=False)

    trainable = [p for p in step_mod.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.weight_decay)
    if args.resume_optim:
        od = torch.load(args.resume_optim, map_location="cpu")
        opt.load_state_dict(od.get("optim", od))
        if is_main:
            print(f"[resume-optim] restored AdamW state from {args.resume_optim} "
                  f"(step {od.get('step')}) -- no moment reset", flush=True)
    elif args.start_step > 0 and is_main:
        print(f"[warn] resuming at start-step {args.start_step} WITHOUT --resume-optim: Adam "
              f"moments are fresh, expect a small transient. LR continues the schedule so it "
              f"won't re-warm.", flush=True)
    if is_main:
        print(f"[train] trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M  "
              f"(freeze_adapter={args.freeze_adapter})  world={world}  mask_id={mask_id}", flush=True)

    # data
    enable_thinking = args.assume_thinking
    train_seqs = cycler = stream_iter = None
    if args.stream:
        stream_iter = _iter_jsonl_shuffled(args.data, args.stream_buffer,
                                           random.Random(args.seed + rank))
        if is_main:
            print(f"[train] STREAMING from {args.data}", flush=True)
    else:
        train_seqs, n_short = load_completions(args.data, tok, args.max_seq_len, enable_thinking)
        cycler = AnchorCycler(train_seqs, n_spec, torch.Generator().manual_seed(args.seed))
        if is_main:
            print(f"[train] {len(train_seqs)} sequences ({n_short} too short dropped)", flush=True)

    eval_seqs = None
    if args.eval_prompts and is_main:
        eval_seqs, _ = load_completions(args.eval_prompts, tok, args.max_seq_len, enable_thinking)

    wb = None
    if args.wandb_project and is_main:
        import wandb
        wb = wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))

    gen = torch.Generator().manual_seed(args.seed + 7 + rank)

    # per-slot CE weights: explicit list, else DFlash exp(-(k-1)/gamma), else geometric, else uniform
    if args.slot_weights is not None:
        assert len(args.slot_weights) == n_spec, \
            f"--slot-weights needs {n_spec} values, got {len(args.slot_weights)}"
        slot_w = torch.tensor(args.slot_weights, dtype=torch.float32, device=device)
    elif args.loss_decay_gamma is not None:
        # paper eq 4: w_k = exp(-(k-1)/gamma), k=1..n_spec  ->  w[m] = exp(-m/gamma), m=0..n_spec-1
        slot_w = torch.exp(-torch.arange(n_spec, dtype=torch.float32, device=device)
                           / args.loss_decay_gamma)
    elif args.slot_loss_decay is not None:
        slot_w = (args.slot_loss_decay ** torch.arange(n_spec, dtype=torch.float32, device=device))
    else:
        slot_w = None
    if is_main and slot_w is not None:
        print(f"[train] slot loss weights: {[round(x, 4) for x in slot_w.tolist()]}", flush=True)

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
    # self-describing checkpoint config: the exact arch + settings needed to rebuild at inference
    ckpt_config = {
        "model": args.model,
        "n_adapter_layers": args.n_adapter_layers,
        "adapter_q_heads": args.adapter_q_heads,
        "adapter_mlp_rank": args.adapter_mlp_rank,
        "adapter_depth_map": list(v6.model.adapter_depth_map),
        "window_size": args.window_size,
        "n_mask": args.n_mask,
        "attn_window": args.attn_window,
        "gru_hidden": head.gru_hidden,
        "feedback": head.feedback,
        "mask_id": int(mask_id),
        "max_seq_len": args.max_seq_len,
        "trained_adapter": bool(args.train_adapter),
        "scheduled_sampling": args.scheduled_sampling,
        "loss_decay_gamma": args.loss_decay_gamma,
        "slot_loss_decay": args.slot_loss_decay,
        "slot_weights": args.slot_weights,
        "resumed_adapter": args.resume_adapter,
        "lr": args.lr,
        "total_steps": args.steps,
    }
    ema = None
    for local_step in range(args.start_step, args.steps):
        step = local_step   # continuous step number across resumes (start-step offset)
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step, args.steps, args.lr, args.warmup, args.min_lr_ratio)

        ids_seq, anchors, L = (make_batch_stream(args.batch_size) if args.stream
                               else make_batch_eager(args.batch_size))
        a_ids, a_pos, a_mask, labels, _ = build_multi_anchor_inputs(
            ids_seq, anchors, args.n_mask, mask_id, L, model_dtype, attn_window=args.attn_window)
        prev = _prev_tokens(a_ids, labels, args.n_mask)

        with torch.no_grad():
            kv = DynamicCache()
            v6(input_ids=ids_seq,
               position_ids=torch.arange(L, device=device).unsqueeze(0).expand(ids_seq.shape[0], -1),
               past_key_values=kv, use_cache=True, logits_to_keep=1)
            keys, values = extract_kv(kv, n_layers)

        step_mod.train()
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext()
        with ctx:
            logits = step_mod(a_ids, a_pos, a_mask, keys, values, prev)
        B, A = anchors.shape
        if slot_w is None:
            loss = F.cross_entropy(logits.float().reshape(B * A * n_spec, -1),
                                   labels.reshape(B * A * n_spec))
        else:
            per = F.cross_entropy(logits.float().reshape(B * A * n_spec, -1),
                                  labels.reshape(B * A * n_spec),
                                  reduction="none").view(B, A, n_spec)
            loss = (per * slot_w).sum() / (B * A * slot_w.sum())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        opt.step()

        l = loss.item()
        ema = l if ema is None else 0.98 * ema + 0.02 * l
        if is_main and step % args.log_every == 0:
            diag = window_diagnostics(logits.detach(), labels, n_spec)
            tf = diag.get("acc_len", float("nan"))
            print(f"[train] step {step} loss {l:.4f} ema {ema:.4f} tf_acc_len {tf:.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e}", flush=True)
            if wb:
                wb.log({"loss": l, "ema": ema, "tf_acc_len": tf,
                        "lr": opt.param_groups[0]["lr"]}, step=step)

        if is_main and eval_seqs and args.eval_every and step > 0 and step % args.eval_every == 0:
            head.eval()
            evg = torch.Generator().manual_seed(999)
            n_seq = max(1, args.eval_windows // args.anchors_per_seq)
            picked = []
            for s, pl in eval_seqs[:n_seq]:
                a = sample_anchors(pl, s.shape[0], n_spec, args.anchors_per_seq, evg)
                if a is not None:
                    picked.append((s, a))
            if picked:
                ids_e, anchors_e, Le = _batch_from_picked(picked, tok.pad_token_id, device)
                real = free_running_acc_len(head, v6, ids_e, anchors_e, args.n_mask, mask_id,
                                            Le, model_dtype, device, args.attn_window, amp)
                print(f"[eval] step {step} real_acc_len (free-running) {real:.3f}", flush=True)
                if wb:
                    wb.log({"real_acc_len": real}, step=step)

        if is_main and args.save_every and step > 0 and step % args.save_every == 0:
            save_head(head, out_dir, step, ckpt_config, opt)
            print(f"[save] head -> {out_dir}/step_{step}/head.pt", flush=True)

    if is_main:
        save_head(head, out_dir, args.steps, ckpt_config, opt)
        print(f"[done] saved head -> {out_dir}/step_{args.steps}/head.pt", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
