#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Convert a dStreamer adapter .pt into a directory vLLM can load as a draft model.

    PYTHONPATH=. python scripts/convert_adapter_to_vllm.py \
        --adapter <path/to/dstreamer-qwen3-4b-adapter.pt> \
        --target Qwen/Qwen3-4B \
        --out /tmp/dstreamer-qwen3-4b-draft

    # gpt-oss: --arch is the only extra flag; everything else is derived
    PYTHONPATH=. python scripts/convert_adapter_to_vllm.py --arch gptoss \
        --adapter <path/to/dstreamer-gpt-oss-20b-adapter.pt> \
        --target openai/gpt-oss-20b \
        --out /tmp/dstreamer-gptoss-20b-draft

WHY A CONVERSION STEP EXISTS
vLLM's speculative_config.model must point at something loadable: a directory with a
config.json naming an architecture in the model registry, plus safetensors. The training
side ships a single .pt holding only adapter tensors ("adapter" blob + saved config), which
vLLM has no way to interpret. This writes the HF-shaped equivalent -- the same thing
z-lab/Qwen3-4B-DFlash-b16 is for DFlash.

WHAT GOES IN config.json, and why each field is load-bearing
    architectures        ["DStreamerDraftModel"]  -> registry.py entry, which maps to
                         qwen3_dstreamer.DStreamerQwen3ForCausalLM. gpt-oss uses
                         ["DStreamerGptOssDraftModel"] -> gptoss_dstreamer.
    n_adapter_layers     how many adapter layers to build
    adapter_depth_map    WHICH target layers' KV each adapter layer reads. If this does not
                         match training, every layer cross-attends into the wrong depth's
                         KV -- the model still runs, and only acceptance collapses.
    adapter_q_heads      adapter query heads (equals num_key_value_heads in the shipped
                         adapter, making n_rep == 1)
    adapter_mlp_rank     adapter MLP width
    dstreamer_config     the decode-loop window: window_size (K), n_mask, mask_token_id.
                         num_speculative_tokens must be K-1; the proposer asserts it.
    the target's own     hidden_size / num_attention_heads / num_key_value_heads /
    architecture fields  head_dim / rms_norm_eps / rope / vocab_size, because the adapter's
                         projections and its view of the target's KV are all sized by them.

The adapter checkpoint contains NO embedding and NO lm_head: the drafter borrows both from
the target at load time (DStreamerProposer._share_target_embeddings). So this writer does
not invent them, and their absence from the safetensors is expected, not a defect.

TWO ARCHITECTURES, ONE SCRIPT, because everything except the per-layer tensor layout is
shared -- the depth map, the mask id, the window, the staleness fingerprints, and the
cross-checks against the target. The differences are declared in ARCH below rather than
spread through the code, so "what is different about gpt-oss" is answerable by reading one
table:

  qwen3   10 tensors/layer: q,k,v,o + q_norm,k_norm + 2 layernorms + gate_up + down
          keys are already `adapter_layers.N.<vLLM name>`; rank = gate_up.shape[0] // 2
  gptoss  13 tensors/layer: q,k,v,o WEIGHTS AND BIASES + sinks + norm1 + norm2 + up + down
          keys are `layers.N.<eager name>` and are RENAMED here; rank = up.shape[0]
          (ungated, so halving it would build an adapter of half the trained width)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

# THE PROJECT VENV, OR THIS SCRIPT LIES. AutoConfig needs a transformers that knows
# `gpt_oss`; the system interpreter has an older one, and its error message proposes
# upgrading transformers -- which is wrong, since the right version is already installed in
# the other venv. Re-exec BEFORE importing torch, because the system interpreter may not
# have that either. "transformers" would be the wrong thing to require: the system venv HAS
# transformers, just too old.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from vllm_port.venv import reexec_in_venv  # noqa: E402

reexec_in_venv(require="transformers.models.gpt_oss")

import torch  # noqa: E402  -- after the re-exec, so the venv's torch is the one loaded

EXPECTED_PER_LAYER = 10  # q,k,v,o proj + q,k norm + 2 layernorms + gate_up + down

# The gpt-oss ADAPTER's RMSNorm hardcodes eps=1e-6 and does NOT read the target's
# rms_norm_eps (modeling_gpt_oss.RMSNorm's default, and GptOssSpecAdapterLayer
# constructing it with no eps argument). The Qwen3 adapter DOES read the target's, so the
# served eps cannot simply be copied from the target for both. Written into config.json as
# adapter_rms_norm_eps so the value comes from the trained code.
GPTOSS_ADAPTER_RMS_EPS = 1e-6

# eager checkpoint name -> vLLM parameter name, within one adapter layer. gpt-oss only:
# the Qwen3 trainer already saves vLLM-shaped names, so its map is empty and its tensors
# are written through untouched.
GPTOSS_RENAME = {
    "norm1.weight": "input_layernorm.weight",
    "norm2.weight": "post_attention_layernorm.weight",
    "up.weight": "up_proj.weight",
    "down.weight": "down_proj.weight",
    # q/k/v/o projections, their biases and `sinks` keep their names; load_weights fuses
    # q/k/v into qkv_proj and shards sinks on heads.
}


def detect_arch(sd: dict) -> str:
    """Which adapter architecture this checkpoint holds, from its tensor names.

    Detected rather than defaulted, because the two produce a loadable model from each
    other's flag in some shapes and a confusing shape error in others -- neither of which
    says "wrong --arch". `sinks` exists only on gpt-oss and `q_norm` only on Qwen3, so the
    two are mutually exclusive and the answer is unambiguous.

    Raises:
        SystemExit: if both markers or neither are present.
    """
    has_sinks = any(k.endswith(".sinks") for k in sd)
    has_qnorm = any(k.endswith("q_norm.weight") for k in sd)
    if has_sinks and not has_qnorm:
        return "gptoss"
    if has_qnorm and not has_sinks:
        return "qwen3"
    raise SystemExit(
        f"FATAL: cannot tell which adapter architecture this is.\n"
        f"  per-head `sinks` (gpt-oss): {has_sinks}\n"
        f"  per-head `q_norm`  (Qwen3): {has_qnorm}\n"
        f"  Exactly one is expected. Pass --arch explicitly if this is a new architecture,\n"
        f"  and add it to the table in this file. Keys look like: {sorted(sd)[:4]}"
    )


def rename_gptoss(sd: dict) -> dict:
    """Map the eager gpt-oss checkpoint onto the vLLM model's parameter names.

    The eager adapter is `layers.N.<eager name>` plus a final `norm.weight`
    (GptOssSpecAdapter uses `self.layers` / `self.norm`); the vLLM model mirrors
    qwen3_dstreamer's `adapter_layers.N.<...>` / `adapter_norm.weight`. Renaming here rather
    than naming the vLLM modules after the eager ones keeps the two vLLM draft models
    structurally identical to read, and puts the whole translation in one visible table.

    Both sides are checked: an unmapped source tensor raises here, and any vLLM parameter
    left unwritten raises in load_weights. A rename that is merely WRONG (a real name
    mapped to a different real name) is caught by the CPU parity test, not by either.

    Raises:
        SystemExit: if a tensor does not match any expected pattern.
    """
    out, unmapped = {}, []
    for k, v in sd.items():
        if k == "norm.weight":
            out["adapter_norm.weight"] = v
            continue
        m = re.match(r"^layers\.(\d+)\.(.+)$", k)
        if m is None:
            unmapped.append(k)
            continue
        idx, tail = m.group(1), m.group(2)
        out[f"adapter_layers.{idx}.{GPTOSS_RENAME.get(tail, tail)}"] = v
    if unmapped:
        raise SystemExit(
            f"FATAL: {len(unmapped)} checkpoint tensor(s) match neither 'layers.<n>.<name>' "
            f"nor 'norm.weight' and have no home in the vLLM model: {unmapped[:6]}\n"
            f"  The eager adapter's module layout has changed and this converter is stale."
        )
    if len(out) != len(sd):
        raise SystemExit(
            f"FATAL: renaming collapsed {len(sd)} tensors into {len(out)}; two source names "
            f"map to the same destination. The rename table is wrong."
        )
    return out


def gptoss_default_depth_map(n_adapter: int, full_layers: list[int]) -> list[int]:
    """``n_adapter`` taps over the full-attention layers, ENDPOINT-INCLUSIVE.

    Mirrors ``modeling_gpt_oss.default_depth_map``. Endpoint-inclusive rather than a
    floor-divided stride: on gpt-oss-20b a ``len // 8`` stride would stop at layer 17 and
    drop the three deepest full-attention layers, which carry the most next-token-predictive
    signal. For 24 layers / 8 taps this is ``[1, 5, 7, 11, 13, 17, 19, 23]``.

    This is the copy that MATTERS. The vLLM model has the same rule, but only as a fallback
    that warns -- the converter always writes adapter_depth_map into config.json, so the
    served map comes from here. Pinned by tests/test_gptoss_converter.py.

    Raises:
        ValueError: if more taps are requested than there are full-prefix layers.
    """
    if n_adapter > len(full_layers):
        raise ValueError(
            f"{n_adapter} adapter layers but only {len(full_layers)} full-prefix layers "
            f"{full_layers} to tap; an adapter layer cannot read a cache that does not "
            f"span the prefix"
        )
    if n_adapter <= 0:
        raise ValueError(f"n_adapter must be positive, got {n_adapter}")
    if n_adapter == 1:
        return [full_layers[-1]]
    span = len(full_layers) - 1
    return [full_layers[round(i * span / (n_adapter - 1))] for i in range(n_adapter)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="path to adapter.pt")
    ap.add_argument("--target", default="Qwen/Qwen3-4B", help="target model id/path")
    ap.add_argument("--arch", choices=("auto", "qwen3", "gptoss"), default="auto",
                    help="adapter architecture (default: detect from the tensor names)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--window-size", type=int, default=4, help="K verify tokens")
    ap.add_argument("--n-mask", type=int, default=4, help="adapter MASK slots")
    ap.add_argument("--mask-token-id", type=int, default=None,
                    help="token id fed to MASK slots (default: '[MASK]' if the tokenizer has it, else vocab_size - 1)")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    blob = torch.load(a.adapter, map_location="cpu", weights_only=False)
    sd = blob["adapter"] if isinstance(blob, dict) and "adapter" in blob else blob
    # The two trainers name the saved hyperparameters differently: the Qwen3 side stores a
    # "config" dict, the gpt-oss side stores vars(args) under "args"
    # (train_gpt_oss_adapter.py:826). Reading only "config" would silently find nothing on a
    # gpt-oss checkpoint, turning every cross-check below into a no-op -- the exact
    # failure mode where a converter appears to validate and does not.
    saved_cfg = {}
    if isinstance(blob, dict):
        saved_cfg = blob.get("config") or blob.get("args") or {}
    step = blob.get("step") if isinstance(blob, dict) else None
    if saved_cfg:
        # Print ONLY the load-bearing fields, never the raw training config. A training config
        # can carry output paths and run names that are irrelevant to serving and should not
        # leak into logs; the weights are the authority, and these few fields are cross-checked
        # below. A bare checkpoint (just the state dict, no wrapper) is the normal case now.
        shown = {k: saved_cfg[k] for k in
                 ("n_adapter_layers", "adapter_q_heads", "adapter_mlp_rank",
                  "adapter_depth_map", "window_size", "n_mask") if k in saved_cfg}
        print(f"[in ] {a.adapter}: {len(sd)} tensors, step={step}, config: {shown}")
    else:
        print(f"[in ] {a.adapter}: {len(sd)} tensors, bare checkpoint "
              f"(no training config or step) -- every field derived from the weights and flags")

    arch = detect_arch(sd) if a.arch == "auto" else a.arch
    if a.arch == "auto":
        print(f"[arch] detected {arch!r} from the tensor names")
    else:
        detected = detect_arch(sd)
        if detected != arch:
            raise SystemExit(
                f"FATAL: --arch {arch} but the tensor names say {detected}. The checkpoint "
                f"decides; a forced mismatch builds the wrong model."
            )
        print(f"[arch] {arch!r} (given, and it agrees with the tensor names)")

    if arch == "gptoss":
        sd = rename_gptoss(sd)
        print(f"[arch] renamed {len(sd)} tensors from the eager layout onto vLLM's names")

    # ---- infer the architecture FROM THE CHECKPOINT, not from flags ------------------
    # A flag that disagrees with the weights produces a model that loads and is wrong.
    #
    # KEYS MAY CARRY A MODULE PREFIX. A checkpoint saved from DiffSpecQwen3ForCausalLM has
    # "model.adapter_layers.0.q_proj.weight"; one saved from DiffSpecQwen3Model has
    # "adapter_layers.0.q_proj.weight". Assuming one layout counts 0 tensors per layer on
    # the other, so the prefix is derived from the keys.
    pat = re.compile(r"^(?P<prefix>.*?)adapter_layers\.(?P<idx>\d+)\.")
    prefixes, layer_ids = set(), set()
    for k in sd:
        m = pat.match(k)
        if m:
            prefixes.add(m.group("prefix"))
            layer_ids.add(int(m.group("idx")))
    assert len(prefixes) == 1, (
        f"adapter tensors carry {len(prefixes)} different module prefixes ({prefixes}); "
        f"this checkpoint does not have a single adapter stack."
    )
    prefix = prefixes.pop()
    layer_ids = sorted(layer_ids)
    n_adapter = len(layer_ids)
    assert n_adapter > 0, (
        f"no adapter_layers.<n>. tensors in the checkpoint. Keys look like: "
        f"{sorted(sd)[:3]}"
    )
    assert layer_ids == list(range(n_adapter)), (
        f"adapter layer indices are not contiguous from 0: {layer_ids}"
    )
    print(f"[arch] key prefix {prefix!r}, {n_adapter} adapter layers")

    def key(name: str, layer: int = None) -> str:
        return (f"{prefix}adapter_layers.{layer}.{name}" if layer is not None
                else f"{prefix}{name}")

    n_per_layer = sum(1 for k in sd if k.startswith(f"{prefix}adapter_layers.{layer_ids[0]}."))
    # gpt-oss carries 13: q,k,v,o WEIGHTS AND BIASES, sinks, two norms, up, down. Qwen3
    # carries 10. Asserted per architecture rather than loosened to "either", so a
    # checkpoint that has drifted still fails instead of matching the other arm's count.
    expect_per_layer = 13 if arch == "gptoss" else EXPECTED_PER_LAYER
    assert n_per_layer == expect_per_layer, (
        f"expected {expect_per_layer} tensors per {arch} adapter layer, found "
        f"{n_per_layer}. The adapter architecture has changed and this converter is stale. "
        f"Layer 0 holds: {sorted(k.split('.', 2)[-1] for k in sd if k.startswith(f'{prefix}adapter_layers.{layer_ids[0]}.'))}"
    )

    # THE TARGET'S CONFIG IS LOADED BEFORE THE SHAPE INFERENCE, not after, because gpt-oss
    # needs it to infer head_dim at all: its adapter has no q_norm, and q_proj alone gives
    # only the PRODUCT n_q_heads * head_dim. Qwen3 reads head_dim off q_norm and does not
    # depend on the target here -- which is why it keeps doing so, so that its inference
    # stays independent of the target and the assertions below stay a real cross-check
    # rather than a tautology.
    from transformers import AutoConfig, AutoTokenizer

    tgt = AutoConfig.from_pretrained(a.target)
    tgt_head_dim = getattr(tgt, "head_dim", None) or (
        tgt.hidden_size // tgt.num_attention_heads
    )

    q_w = sd[key("q_proj.weight", layer_ids[0])]
    k_w = sd[key("k_proj.weight", layer_ids[0])]
    hidden_size = q_w.shape[1]
    if arch == "gptoss":
        # UNGATED MLP: the rank IS up.shape[0]. Halving it as for a fused gate_up would
        # build an adapter half the trained width -- which loads, because load_weights
        # would then see a shape mismatch... on the FIRST tensor. That is the good case;
        # the bad case is a rank that happens to divide evenly.
        head_dim = tgt_head_dim
        adapter_mlp_rank = sd[key("up_proj.weight", layer_ids[0])].shape[0]
        sinks = sd[key("sinks", layer_ids[0])]
    else:
        head_dim = sd[key("q_norm.weight", layer_ids[0])].shape[0]
        adapter_mlp_rank = sd[key("gate_up_proj.weight", layer_ids[0])].shape[0] // 2
        sinks = None
    adapter_q_heads = q_w.shape[0] // head_dim
    num_kv_heads = k_w.shape[0] // head_dim
    # The sink is ONE LOGIT PER ADAPTER QUERY HEAD. It is the only tensor in the checkpoint
    # that pins the head COUNT independently of head_dim, so it turns the q_proj division
    # above from an assumption into a checked fact.
    if sinks is not None:
        assert sinks.shape == (adapter_q_heads,), (
            f"sinks has shape {tuple(sinks.shape)} but q_proj implies {adapter_q_heads} "
            f"adapter query heads. One of head_dim={head_dim} (from the target) or the "
            f"checkpoint's head layout is wrong."
        )
    attention_bias = any(k.endswith("q_proj.bias") for k in sd)
    print(
        f"[arch] inferred: n_adapter_layers={n_adapter} hidden={hidden_size} "
        f"head_dim={head_dim} adapter_q_heads={adapter_q_heads} "
        f"num_kv_heads={num_kv_heads} adapter_mlp_rank={adapter_mlp_rank} "
        f"attention_bias={attention_bias}"
        + (f" sinks={tuple(sinks.shape)}" if sinks is not None else "")
    )

    # Cross-check against the training config the checkpoint carries. The WEIGHTS are the
    # authority -- a saved hyperparameter that disagrees with them means the config was
    # edited after training, and silently trusting it would build the wrong model.
    #
    # A None saved value means "the trainer derived it", which is the normal case on the
    # gpt-oss side: adapter_q_heads, adapter_depth_map and mask_token_id are all None in
    # that checkpoint's args, so they must be derived here too rather than read.
    for field, derived in (("n_adapter_layers", n_adapter),
                           ("adapter_q_heads", adapter_q_heads),
                           ("adapter_mlp_rank", adapter_mlp_rank)):
        saved = saved_cfg.get(field)
        if saved is not None and saved != derived:
            raise AssertionError(
                f"the checkpoint's saved config says {field}={saved} but its weights imply "
                f"{derived}. Trust the weights; the config is stale."
            )
    checked = [f for f in ("n_adapter_layers", "adapter_q_heads", "adapter_mlp_rank")
               if saved_cfg.get(f) is not None]
    print(f"[arch] cross-checked against the checkpoint's own training config: "
          f"{checked or 'nothing to check (all derived by the trainer)'}")

    # These must agree or the adapter cannot read the target's KV at all.
    assert hidden_size == tgt.hidden_size, (
        f"adapter hidden_size {hidden_size} != target {tgt.hidden_size}"
    )
    assert head_dim == tgt_head_dim, (
        f"adapter head_dim {head_dim} != target {tgt_head_dim}"
    )
    assert num_kv_heads == tgt.num_key_value_heads, (
        f"adapter k_proj implies {num_kv_heads} kv heads, target has "
        f"{tgt.num_key_value_heads}. The adapter cross-attends into the target's cache, "
        f"so its kv-head layout is fixed by the target."
    )

    # FULL-ATTENTION LAYERS ARE THE ONLY VALID TAPS on a hybrid model. gpt-oss alternates
    # sliding and full attention; a sliding layer holds keys, so nothing raises if one is
    # tapped, but only sliding_window (128) of them -- the adapter would read a window where
    # it trained on the prefix. Derived from config.layer_types, NOT from index parity:
    # vLLM computes the same split as `layer_idx % 2 == 0` (gpt_oss.py:174) and gpt-oss-20b's
    # trained taps do all happen to be odd, but that is a coincidence of this config.
    layer_types = list(getattr(tgt, "layer_types", None) or [])
    full_layers = ([i for i, t in enumerate(layer_types) if t == "full_attention"]
                   if layer_types else list(range(tgt.num_hidden_layers)))
    if layer_types:
        print(f"[arch] {tgt.num_hidden_layers} target layers, "
              f"{len(full_layers)} full-attention: {full_layers}")

    depth_map = saved_cfg.get("adapter_depth_map")
    if depth_map is None:
        if arch == "gptoss":
            # modeling_gpt_oss.default_depth_map: endpoint-INCLUSIVE over the
            # full-attention candidates. See gptoss_default_depth_map.
            depth_map = gptoss_default_depth_map(n_adapter, full_layers)
            print(
                f"[arch] the checkpoint carries no adapter_depth_map (the trainer derived "
                f"it), so it is derived here by the SAME rule -> {depth_map}. This mirrors "
                f"modeling_gpt_oss.default_depth_map exactly; if that function changes, "
                f"this must change with it."
            )
        else:
            stride = max(1, tgt.num_hidden_layers // n_adapter)
            depth_map = [
                min(i * stride, tgt.num_hidden_layers - 1) for i in range(n_adapter)
            ]
            print(
                f"[warn] the checkpoint carries no adapter_depth_map; using the default "
                f"stride -> {depth_map}. If training used a different map, every adapter "
                f"layer will read the WRONG target layer's KV and acceptance will collapse "
                f"with no error."
            )
    else:
        print(f"[arch] adapter_depth_map from checkpoint: {depth_map}")
    assert len(depth_map) == n_adapter
    bad_taps = [d for d in depth_map if d not in full_layers]
    assert not bad_taps, (
        f"adapter_depth_map {list(depth_map)} taps layer(s) {bad_taps} whose KV does not "
        f"span the prefix. Valid taps: {full_layers}. Tapping a sliding layer reads a "
        f"{getattr(tgt, 'sliding_window', None)}-token window instead of the prefix, and "
        f"nothing at serving time would say so."
    )

    window_size = saved_cfg.get("window_size") or a.window_size
    n_mask = saved_cfg.get("n_mask") or a.n_mask
    if saved_cfg.get("window_size") and saved_cfg["window_size"] != a.window_size:
        print(f"[arch] window_size {saved_cfg['window_size']} from the checkpoint overrides "
              f"--window-size {a.window_size}")
    if saved_cfg.get("n_mask") and saved_cfg["n_mask"] != a.n_mask:
        print(f"[arch] n_mask {saved_cfg['n_mask']} from the checkpoint overrides "
              f"--n-mask {a.n_mask}")
    print(f"[arch] window_size={window_size} n_mask={n_mask} "
          f"-> num_speculative_tokens MUST be {window_size - 1}")

    mask_token_id = a.mask_token_id
    if mask_token_id is None:
        # THE MASK TOKEN IS vocab_size - 1, NOT THE PAD TOKEN. Training
        # (training/sft/train_adapter.py) and the eager decode both look up "[MASK]" and
        # fall back to vocab_size - 1 when the tokenizer has no such token, which Qwen3
        # does not.
        #
        # Defaulting to the pad id instead (151643 = <|endoftext|> for Qwen3, vs the
        # correct 151935) feeds the MASK slots a token the adapter never saw in that role.
        # It does not error: the adapter simply emits generic filler -- space, comma,
        # newline -- and acceptance collapses.
        try:
            tok = AutoTokenizer.from_pretrained(a.target)
            mask_token_id = tok.convert_tokens_to_ids("[MASK]")
            if mask_token_id is None or mask_token_id == tok.unk_token_id:
                mask_token_id = None
        except Exception as exc:  # noqa: BLE001 -- config-only target dirs are valid
            print(f"[arch] no tokenizer at {a.target} ({type(exc).__name__}); "
                  f"resolving the mask id from the config alone")
            mask_token_id = None
        if mask_token_id is None:
            mask_token_id = tgt.vocab_size - 1
            print(f"[arch] mask_token_id = vocab_size - 1 = {mask_token_id}  "
                  f"(matches training and the eager harness)")
        else:
            print(f"[arch] mask_token_id from the '[MASK]' token: {mask_token_id}")

    cfg = tgt.to_dict()
    # THE TARGET'S QUANTIZATION CONFIG MUST NOT SURVIVE ONTO THE DRAFT. gpt-oss-20b ships
    # MXFP4, so tgt.to_dict() carries a quantization_config that describes the TARGET's MoE
    # weights -- but this directory holds plain bf16 adapter tensors. Left in place, vLLM
    # would build the drafter through the MXFP4 path and look for scale tensors that do not
    # exist. Popped for every architecture, since a quantized target is not gpt-oss-specific.
    quant = cfg.pop("quantization_config", None)
    if quant is not None:
        print(f"[arch] dropped the target's quantization_config "
              f"({quant.get('quant_method', '?') if isinstance(quant, dict) else quant}) "
              f"from the draft config: the adapter tensors are unquantized "
              f"{next(iter(sd.values())).dtype}. This does NOT change how the TARGET is "
              f"loaded -- the target keeps its own config.")
    cfg.update(
        # architectures is the DISPATCH KEY: vLLM resolves the draft model through
        # _SPECULATIVE_DECODING_MODELS in registry.py, which maps this name to the
        # matching model class.
        architectures=["DStreamerGptOssDraftModel" if arch == "gptoss"
                       else "DStreamerDraftModel"],
        # model_type is DELIBERATELY LEFT AS THE TARGET'S ("qwen3" / "gpt_oss"). Setting it
        # to "dstreamer" makes transformers' AutoConfig refuse the directory outright --
        # "has model type `dstreamer` but Transformers does not recognize this
        # architecture" -- and vLLM parses the draft config through AutoConfig before it
        # ever consults its own registry. The adapter's extra fields below survive as
        # plain attributes on the resulting Qwen3Config, which is what the model reads.
        n_adapter_layers=n_adapter,
        adapter_depth_map=list(depth_map),
        adapter_q_heads=adapter_q_heads,
        adapter_mlp_rank=adapter_mlp_rank,
        # TOP-LEVEL, and not only inside dstreamer_config: the base proposer's
        # _init_parallel_drafting_params reads getattr(hf_config, "mask_token_id") and
        # raises if it finds none of its recognised names, so a nested-only copy is
        # invisible to it (llm_base_proposer.py:360).
        mask_token_id=int(mask_token_id),
        dstreamer_config={
            "window_size": window_size,
            "n_mask": n_mask,
            "mask_token_id": int(mask_token_id),
        },
    )
    if arch == "gptoss":
        # THE ADAPTER'S OWN eps, not the target's. modeling_gpt_oss.RMSNorm defaults to
        # 1e-6 and GptOssSpecAdapterLayer constructs it without passing config.rms_norm_eps,
        # so the trained adapter normalises at 1e-6 whatever the target uses. The Qwen3
        # adapter DOES read the target's value, so this cannot be shared -- and reading
        # rms_norm_eps for both would silently serve the wrong constant here.
        cfg["adapter_rms_norm_eps"] = GPTOSS_ADAPTER_RMS_EPS
        if abs(float(getattr(tgt, "rms_norm_eps", GPTOSS_ADAPTER_RMS_EPS))
               - GPTOSS_ADAPTER_RMS_EPS) > 1e-12:
            print(f"[arch] adapter_rms_norm_eps={GPTOSS_ADAPTER_RMS_EPS} DIFFERS from the "
                  f"target's rms_norm_eps={tgt.rms_norm_eps}. That is correct and "
                  f"deliberate: the eager adapter hardcodes 1e-6.")
        # Derived from the checkpoint, so a future adapter trained without biases converts
        # without an edit here.
        cfg["attention_bias"] = bool(attention_bias)
    cfg.pop("_name_or_path", None)
    # A FINGERPRINT OF THIS SCRIPT, so a cached draft directory cannot outlive a fix to
    # the converter. run_dstreamer_vllm.sh skips conversion when config.json exists; without
    # this, that skip would keep serving a stale draft directory (e.g. a wrong mask_token_id)
    # after a converter fix, with no symptom other than low acceptance.
    cfg["_dstreamer_converter_md5"] = hashlib.md5(
        pathlib.Path(__file__).read_bytes()
    ).hexdigest()
    # AND THE ADAPTER'S OWN IDENTITY. The converter hash alone cannot tell a caller whether
    # this directory holds the checkpoint they asked for: pointing --adapter at a new
    # checkpoint while reusing --draft-dir would otherwise serve the OLD weights. Two
    # checkpoints of the same architecture produce byte-identical config.json, so nothing
    # else distinguishes them.
    cfg["_dstreamer_adapter_md5"] = hashlib.md5(
        pathlib.Path(a.adapter).read_bytes()
    ).hexdigest()
    cfg["_dstreamer_adapter_path"] = str(a.adapter)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    from safetensors.torch import save_file

    save_file(
        {k: v.contiguous() for k, v in sd.items()}, str(out / "model.safetensors")
    )

    n_params = sum(v.numel() for v in sd.values())
    print(f"[out ] {out}")
    print(f"       arch {arch}, architectures={cfg['architectures']}")
    print(f"       config.json + model.safetensors ({len(sd)} tensors, {n_params/1e6:.1f}M)")
    print(f"       num_speculative_tokens MUST be window_size-1 = {window_size - 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
