#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The MASK token id the vLLM draft config carries must equal the one training used.

WHAT THIS GUARDS, AND WHY IT NEEDS A TEST AT ALL
The adapter learns to emit predictions at positions occupied by ONE SPECIFIC token id.
Feed those slots a different id at inference time and nothing raises: the adapter runs,
produces fluent high-frequency filler (space, comma, newline, " the"), and acceptance
collapses. Every other failure mode in the vLLM port is loud; this one is silent, and it
is invisible to every existing test because no test crossed the training/serving line.

The easy mistake is defaulting the id to the TOKENIZER'S PAD ID -- 151643 (<|endoftext|>)
for Qwen3-4B -- while training and the eager harness both use vocab_size - 1 = 151935. The
result is near-zero acceptance beyond the first drafted position, with nothing raised.

WHY THE ASSERTIONS READ SOURCE TEXT
The training and eager scripts import torch and the full model stack, and none of them
imports the converter, so there is no runtime path that connects them. A source-level check
is the only thing that fails when one side moves. It is deliberately narrow: it asserts the
EXPRESSIONS each side uses (look up "[MASK]", fall back to vocab_size - 1), so renaming a
variable is fine and changing the rule is not.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile

import torch

# Two roots: the converter lives in vllm-port/, the training and eager scripts it must agree
# with live in the dStreamer tree.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from vllm_port import dstreamer_root  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
ZS = dstreamer_root()
CONVERTER = REPO / "scripts" / "convert_adapter_to_vllm.py"
# Every place that picks the id the adapter is trained on or drafted with.
MASK_ID_SOURCES = (
    ZS / "training" / "sft" / "train_adapter.py",          # SFT: what the adapter learns
    ZS / "inference" / "dstreamer" / "benchmark_speedup.py",  # eager reference decode
    ZS / "training" / "rlvr" / "train_rlvr.py",              # RLVR rollouts
)
MASK_EXPRS = ('convert_tokens_to_ids("[MASK]")', "vocab_size - 1")


def _fail(msg: str) -> None:
    raise AssertionError(msg)


def test_training_and_eager_resolve_the_same_id() -> None:
    """Training, the eager decode and RLVR look up "[MASK]", then fall back to
    vocab_size - 1. Qwen3's tokenizer has no "[MASK]", so the fallback is what runs."""
    for src_path in MASK_ID_SOURCES:
        src = src_path.read_text()
        for expr in MASK_EXPRS:
            if expr not in src:
                _fail(
                    f"{src_path} no longer contains {expr!r}. The mask id the adapter was "
                    f"trained on is the authority for the converter's default; find where it "
                    f"now comes from and update both this test and the converter. A mismatch "
                    f"does not raise -- it silently destroys acceptance."
                )
        print(f"  {src_path.relative_to(ZS)}: [MASK] lookup, vocab_size - 1 fallback")


def test_converter_resolves_the_same_id() -> None:
    """The converter mirrors both halves of the rule."""
    conv = CONVERTER.read_text()
    for expr in MASK_EXPRS:
        if expr not in conv:
            _fail(
                f"the converter no longer contains {expr!r}, so it cannot resolve the "
                f"mask id the way training does."
            )
    print("  the converter resolves the id identically")


def _write_tokenizer(target: pathlib.Path, vocab_size: int, pad_id: int) -> None:
    """A real loadable tokenizer whose pad id is NOT vocab_size - 1.

    THIS IS THE POINT OF THE FIXTURE. Without a tokenizer the converter takes its
    config-only branch, and a converter that (wrongly) defaults to the pad id would fail
    here by CRASHING rather than by producing the wrong id -- which is not the bug being
    guarded. Qwen3-4B has a perfectly loadable tokenizer whose pad id is 151643 while the
    mask token is 151935, so the fixture has to reproduce that shape: tokenizer present,
    pad id present, and the two ids different.
    """
    # A WordLevel tokenizer.json, written directly: <pad> takes over id pad_id.
    vocab = {f"t{i}": i for i in range(vocab_size) if i != pad_id}
    vocab["<pad>"] = pad_id
    (target / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": None, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"},
    }))
    (target / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "pad_token": "<pad>",
                "unk_token": "t0",
                "model_max_length": 512,
            }
        )
    )


def _fixture(
    tmp: pathlib.Path, vocab_size: int, pad_id: int | None = None
) -> tuple[pathlib.Path, pathlib.Path]:
    """A minimal adapter + target that the converter accepts.

    Built with the `model.` key prefix a real DiffSpecQwen3ForCausalLM checkpoint carries;
    without it the fixture would hide a converter that counts 0 tensors/layer.
    """
    hidden, head_dim, n_kv, q_heads, rank, n_layers = 64, 16, 4, 4, 32, 2
    sd = {}
    for i in range(n_layers):
        p = f"model.adapter_layers.{i}."
        sd[p + "q_proj.weight"] = torch.randn(q_heads * head_dim, hidden)
        sd[p + "k_proj.weight"] = torch.randn(n_kv * head_dim, hidden)
        sd[p + "v_proj.weight"] = torch.randn(n_kv * head_dim, hidden)
        sd[p + "o_proj.weight"] = torch.randn(hidden, q_heads * head_dim)
        sd[p + "q_norm.weight"] = torch.randn(head_dim)
        sd[p + "k_norm.weight"] = torch.randn(head_dim)
        sd[p + "input_layernorm.weight"] = torch.randn(hidden)
        sd[p + "post_attention_layernorm.weight"] = torch.randn(hidden)
        sd[p + "gate_up_proj.weight"] = torch.randn(2 * rank, hidden)
        sd[p + "down_proj.weight"] = torch.randn(hidden, rank)

    adapter = tmp / "adapter.pt"
    torch.save(
        {
            "adapter": sd,
            "step": 6000,
            "config": {
                "n_adapter_layers": n_layers,
                "adapter_q_heads": q_heads,
                "adapter_mlp_rank": rank,
                "adapter_depth_map": [0, 2],
                "window_size": 4,
                "n_mask": 4,
            },
        },
        adapter,
    )

    target = tmp / "target"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": hidden,
                "num_attention_heads": 4,
                "num_key_value_heads": n_kv,
                "head_dim": head_dim,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "vocab_size": vocab_size,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 512,
            }
        )
    )
    if pad_id is not None:
        _write_tokenizer(target, vocab_size, pad_id)
    return adapter, target


def _convert(tmp: pathlib.Path, adapter, target, *extra) -> dict:
    out = tmp / f"draft{len(list(tmp.iterdir()))}"
    proc = subprocess.run(
        [sys.executable, str(CONVERTER), "--adapter", str(adapter),
         "--target", str(target), "--out", str(out), *extra],
        capture_output=True, text=True, cwd=REPO,
        env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin", "HOME": str(tmp),
             "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    if proc.returncode != 0:
        _fail(f"the converter failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads((out / "config.json").read_text())


def test_converted_config_carries_vocab_size_minus_one() -> None:
    """The real-world case: a target WITH a tokenizer whose pad id is not the mask id.

    Qwen3-4B's shape exactly -- pad id 151643, mask id 151935. A converter that defaults
    to the pad id loads this fixture without complaint and writes the wrong number, which
    is the silent failure being guarded. A fixture without a tokenizer cannot catch that:
    it makes the buggy converter CRASH instead, and a crash is not the bug.
    """
    vocab_size, pad_id = 1000, 643
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        adapter, target = _fixture(tmp, vocab_size, pad_id=pad_id)
        cfg = _convert(tmp, adapter, target)
        want = vocab_size - 1

        if cfg["vocab_size"] != vocab_size:
            _fail(f"vocab_size {cfg['vocab_size']} != {vocab_size}")
        if cfg.get("mask_token_id") == pad_id:
            _fail(
                f"mask_token_id is the TOKENIZER'S PAD ID ({pad_id}), not vocab_size - 1 "
                f"({want}). The adapter never saw "
                f"this id in a MASK slot, so it emits generic filler, acceptance collapses "
                f"and nothing raises."
            )
        if cfg.get("mask_token_id") != want:
            _fail(
                f"top-level mask_token_id is {cfg.get('mask_token_id')}, expected "
                f"vocab_size - 1 = {want}. This is the field the BASE proposer reads "
                f"(llm_base_proposer.py:360)."
            )
        if cfg["dstreamer_config"]["mask_token_id"] != want:
            _fail(
                f"dstreamer_config.mask_token_id is "
                f"{cfg['dstreamer_config']['mask_token_id']}, expected {want}. "
                f"DStreamerProposer asserts the two copies agree, so a mismatch here "
                f"would abort the run."
            )
        print(f"  tokenizer present (pad={pad_id}); wrote mask_token_id={want}")


def test_config_only_target_still_converts() -> None:
    """A target directory with a config but no tokenizer is a legitimate input.

    The mask id is derivable from the config alone, so there is nothing to fail on.
    """
    vocab_size = 1000
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        adapter, target = _fixture(tmp, vocab_size)  # no tokenizer
        cfg = _convert(tmp, adapter, target)
        if cfg.get("mask_token_id") != vocab_size - 1:
            _fail(
                f"mask_token_id is {cfg.get('mask_token_id')}, expected "
                f"{vocab_size - 1} resolved from the config alone"
            )
        print(f"  no tokenizer: resolved mask_token_id={vocab_size - 1} from the config")


def test_the_two_config_copies_cannot_disagree() -> None:
    """--mask-token-id must reach BOTH copies.

    The proposer cross-checks the top-level field against the nested one and raises, so a
    converter that wrote only one would turn an override into a hard failure at load.
    """
    override = 4242
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        adapter, target = _fixture(tmp, 1000, pad_id=643)
        cfg = _convert(tmp, adapter, target, "--mask-token-id", str(override))
        if cfg["mask_token_id"] != override:
            _fail(f"--mask-token-id {override} did not reach the top level")
        if cfg["dstreamer_config"]["mask_token_id"] != override:
            _fail(f"--mask-token-id {override} did not reach dstreamer_config")
        print(f"  --mask-token-id {override} reached both copies")


if __name__ == "__main__":
    tests = [
        test_training_and_eager_resolve_the_same_id,
        test_converter_resolves_the_same_id,
        test_converted_config_carries_vocab_size_minus_one,
        test_config_only_target_still_converts,
        test_the_two_config_copies_cannot_disagree,
    ]
    print("=" * 78)
    print("  MASK token id: converter == training == eager decode")
    print("=" * 78)
    failed = 0
    for t in tests:
        print(f"\n{t.__name__}")
        try:
            t()
        except AssertionError as e:
            print(f"  FAIL: {e}")
            failed += 1
    print("\n" + "-" * 78)
    if failed:
        print(f"  {failed}/{len(tests)} FAILED")
        raise SystemExit(1)
    print(f"  all {len(tests)} passed")
    print("=" * 78)
