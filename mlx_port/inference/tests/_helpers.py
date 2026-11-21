#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Helpers shared by the MLX tests: prompts, oracle draft functions, a bf16 tiny model, checkpoint and
tokenizer stand-ins, and the bf16 losslessness criterion."""

import json

import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen3 import Model, ModelArgs

from mlx_port.inference import decode as D
from mlx_port.inference.adapter import AdapterConfig, AdapterStack
from mlx_port.inference.benchmark import top2_gap_ulps
from mlx_port.inference.tests import _tiny as T

K = 4
NO_EOS = 10 ** 6
PROMPT = [5, 17, 3, 99, 42, 8, 61, 200]
PROMPTS = [[5, 17, 3, 99, 42, 8, 61, 200], [7, 31, 2], [88, 14, 6, 9, 120, 4], [250]]


# ── oracle draft functions ───────────────────────────────────────────────────
# An oracle proposes the true greedy continuation and corrupts chosen slots on a schedule, which drives
# n_emit through every value in [1, K] deterministically; a random adapter accepts almost nothing.

def oracle(ref, prompt_len, K, n_mask, corrupt, vocab=T.VOCAB):
    """B=1 draft function proposing ref[e+j] for slot j (e = tokens emitted so far); corrupt(call, j)
    flips that slot to a wrong token."""
    calls = {"n": 0}

    def spec_fn(mask_ids, offset, caches):
        e = offset - prompt_len
        logits = np.zeros((1, n_mask, vocab), np.float32)
        for j in range(1, n_mask):
            tok = ref[e + j] if e + j < len(ref) else 0
            if corrupt(calls["n"], j):
                tok = (tok + 1) % vocab
            logits[0, j, tok] = 1.0
        calls["n"] += 1
        return mx.array(logits)
    return spec_fn


def oracle_batch(refs, plens, n_mask, corrupt, vocab=T.VOCAB):
    """Per-row oracle: slot j of row b proposes refs[b][e_b + j], flipped when corrupt(b, call, j)."""
    calls = {"n": 0}

    def spec_fn(mask_ids, state, caches):
        off = np.array(state.offset)
        logits = np.zeros((len(refs), n_mask, vocab), np.float32)
        for b in range(len(refs)):
            e = int(off[b]) - plens[b]
            for j in range(1, n_mask):
                tok = refs[b][e + j] if e + j < len(refs[b]) else 0
                if corrupt(b, calls["n"], j):
                    tok = (tok + 1) % vocab
                logits[b, j, tok] = 1.0
        calls["n"] += 1
        return mx.array(logits)
    return spec_fn


def expected_n_emit(corrupt, K, call):
    """n_emit of the window that consumes the draft built by adapter call `call` (B=1)."""
    for j in range(1, K):
        if corrupt(call, j):
            return j
    return K


def expected_n_emit_row(corrupt, b, call):
    for j in range(1, K):
        if corrupt(b, call, j):
            return j
    return K


SCHEDULES = {
    "all_right":   lambda c, j: False,                      # every window accepts K
    "all_wrong":   lambda c, j: True,                       # every window accepts 1
    "first_right": lambda c, j: j >= 2,                     # accepts 2
    "last_wrong":  lambda c, j: j == 3,                     # accepts 3 (K=4)
    "cycling":     lambda c, j: j == 1 + (c % 3),           # 1,2,3,1,2,3,...
    "random":      lambda c, j: ((c * 7 + j * 13) % 5) < 2,
}

ROW_SCHEDULES = {
    "all_right": lambda b, c, j: False,
    "all_wrong": lambda b, c, j: True,
    "row_dependent": lambda b, c, j: j == 1 + ((b + c) % 3),          # n_emit 1..3 varies by row
    "mixed": lambda b, c, j: ((b * 5 + c * 7 + j * 3) % 4) < 1,
}


def verify_window(target, state, caches, draft, n_live):
    """One verify window by hand: write K draft tokens, commit n_live[b] of them as live."""
    state.ensure_capacity(K)
    state.new_live = None
    target(draft, cache=caches)
    nl = mx.array(n_live, dtype=mx.int32)
    state.commit(mx.arange(K)[None, :] < nl[:, None])
    state.offset = state.offset + nl


# ── bf16 tiny model (256-wide so the Metal kernels are eligible) ─────────────

BF = mx.bfloat16
H, LAYERS, HEADS, KV, HD, INTER, V = 256, 4, 4, 2, 64, 512, 512


def rand_bf16(shape, seed):
    return mx.array(np.random.RandomState(seed).randn(*shape).astype(np.float32)).astype(BF)


def bf16_model(seed=0, tied=False):
    """(target, adapter) in bf16 with random weights."""
    mx.random.seed(seed)
    args = ModelArgs(model_type="qwen3", hidden_size=H, num_hidden_layers=LAYERS,
                     intermediate_size=INTER, num_attention_heads=HEADS, rms_norm_eps=1e-6,
                     vocab_size=V, num_key_value_heads=KV, max_position_embeddings=2048,
                     rope_theta=10000.0, head_dim=HD, tie_word_embeddings=tied)
    m = Model(args)
    m.update(T._randomise(m.parameters(), 0.1))
    m.set_dtype(BF)
    a = AdapterStack(AdapterConfig.from_target(args, n_layers=2, q_heads=HEADS, mlp_rank=256))
    a.update(T._randomise(a.parameters(), 0.1))
    a.set_dtype(BF)
    mx.eval(m.parameters(), a.parameters())
    return m, a


# ── bf16 losslessness ────────────────────────────────────────────────────────

def assert_equal_or_bf16_tie(model, prompts, ds, ar, n, ulps=2):
    """Each row's stream equals AR, or first diverges where AR's top-2 logits are within `ulps` bf16
    ulps: a rounding tie that attention's reduction order may tip. Anything else is a defect."""
    for b in range(len(prompts)):
        verdict, at = D.compare_streams(ds[b][:n], ar[b][:n])
        if verdict == "exact":
            continue
        assert verdict == "diverge", (b, verdict, at)
        _, below_best = top2_gap_ulps(model, prompts[b], ar[b], at, other_tok=ds[b][at])
        assert below_best <= ulps, (f"row {b} diverged at {at}: the dStreamer token is {below_best:.2f} ulp "
                                    f"below AR's best logit, not a rounding tie")


# ── checkpoint, prompt-file and tokenizer stand-ins ──────────────────────────

def write_ckpt(tmp_path, torch_model, torch_head, **over):
    """A train_arhead-format step directory (config.json + adapter.pt + head.pt)."""
    import torch
    d = tmp_path / "step_7"
    d.mkdir()
    adapter = {k: v for k, v in torch_model.state_dict().items()
               if ".adapter_layers." in k or k.startswith("model.adapter_norm")}
    torch.save({"adapter": adapter, "step": 7}, d / "adapter.pt")
    torch.save({"cell": torch_head.cell.state_dict(), "to_logit": torch_head.to_logit.state_dict(),
                "gru_hidden": torch_head.gru_hidden, "step": 7}, d / "head.pt")
    cfg = {"model": "Qwen/Qwen3-4B", "n_adapter_layers": T.N_ADAPTER, "adapter_q_heads": T.ADAPTER_Q_HEADS,
           "adapter_mlp_rank": T.ADAPTER_RANK, "adapter_depth_map": None, "window_size": 4, "n_mask": 4,
           "gru_hidden": torch_head.gru_hidden, "feedback": torch_head.feedback, "step": 7, **over}
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def write_prompts(path, recs):
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n\n")
    return str(path)


class FakeTok:
    """Tokenizer whose chat template makes the thinking mode visible in the ids."""
    unk_token_id = None
    eos_token_ids = {NO_EOS}
    eos_token_id = NO_EOS

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True
        return f"<u>{msgs[0]['content']}</u>" + ("<think>" if enable_thinking else "<empty/>")

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [(ord(c) % 250) + 1 for c in text]

    def convert_tokens_to_ids(self, t):
        return None                                       # no [MASK]: falls back to vocab_size - 1

    def decode(self, ids):
        return " ".join(map(str, ids))
