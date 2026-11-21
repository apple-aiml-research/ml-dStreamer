#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The gpt-oss draft model's wiring, checked against the real vLLM source. CPU only.

Run: python vllm_port/tests/test_gptoss_wiring.py

WHY SOURCE-LEVEL AND NOT AN IMPORT
Importing gptoss_dstreamer pulls in the whole of vLLM, which the CPU test suite deliberately
does not depend on (see run_tests.sh). But the invariants worth guarding are all decidable
from the source, and two of them are the highest-risk lines in the port:

  1. THE SINK IS APPLIED AFTER THE MERGE, NEVER PASSED TO THE PAGED READ. vLLM's
     flash_attn_varlen_func accepts `s_aux=` -- the sink -- so wiring it there RUNS and is
     wrong by ~1.6e-3, an error that reads as an undertrained adapter. The algebra is proven
     in test_gptoss_sink_merge.py; what is checked here is that the shipped code is the form
     that was proven.
  2. THE MLP IS UNGATED. gpt-oss's adapter is down(silu(up(x))), not SwiGLU. A gate_up of
     width 2*rank would load only if the converter also halved the rank, and then every
     adapter layer would be half the trained width.

One behavioural test does run for real: resolve_target_attn_layer_names is pure Python over
strings, so its source is extracted and executed here. It is the function that decides which
target layer each adapter layer reads, and gpt-oss is where the old Qwen3 template breaks --
gpt-oss puts its attention at model.layers.N.attn.attn (gpt_oss.py:440), Qwen3 at
model.layers.N.self_attn.attn. A template that misses resolves to a name that does not
exist; one that hits the WRONG layer costs acceptance and nothing else.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
from collections.abc import Iterable

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]

sys.path.insert(0, str(REPO))
from vllm_port import vllm_root  # noqa: E402

VLLM = vllm_root()   # raises with the full candidate list if the fork is not reachable

GPTOSS = VLLM / "vllm/model_executor/models/gptoss_dstreamer.py"
QWEN3 = VLLM / "vllm/model_executor/models/qwen3_dstreamer.py"
REGISTRY = VLLM / "vllm/model_executor/models/registry.py"
SPEC = VLLM / "vllm/v1/worker/gpu/spec_decode/dstreamer/speculator.py"

fails = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def raises(fn, name: str) -> None:
    try:
        fn()
    except BaseException:  # noqa: BLE001
        check(name, True)
        return
    check(name, False, "did NOT raise")


def code_only(src: str) -> str:
    """Strip comments and docstrings, so a check cannot be satisfied by prose about it.

    Every invariant below is about what the code DOES. This file's own docstring mentions
    `s_aux`, and so does the module under test -- at length, explaining why not to use it.
    Matching on raw text would therefore find it and conclude the opposite of the truth.
    """
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and ast.get_docstring(node):
            node.body = node.body[1:]
    return ast.unparse(tree)


def extract(src: str, names: set[str]) -> dict:
    """Execute just the named top-level defs/assignments from a module's source.

    Lets a pure-Python helper inside a heavy module be tested for BEHAVIOUR without
    importing vLLM. Anything the extracted code needs must be supplied in the namespace, so
    a helper that quietly grew a torch dependency fails here instead of being skipped.
    """
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            keep.append(node)
    got = {getattr(n, "name", None) or n.targets[0].id for n in keep}
    if got != names:
        raise SystemExit(
            f"FATAL: expected to extract {sorted(names)} but found {sorted(got)}. The "
            f"module has been renamed or restructured and this test is stale."
        )
    ns = {"re": re, "Iterable": Iterable, "__builtins__": __builtins__}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<extracted>", "exec"), ns)
    return ns


def main() -> int:
    print(__doc__.strip().splitlines()[0])
    print()

    for p in (GPTOSS, QWEN3, REGISTRY, SPEC):
        if not p.is_file():
            sys.exit(f"FATAL: missing {p}")
    src = GPTOSS.read_text()
    code = code_only(src)

    # --- the sink: applied once, after the merge, never inside the paged read -----------
    check("the sink is applied through a dedicated _apply_sink", "_apply_sink" in code)
    check("s_aux is NOT passed anywhere in the adapter (comments excluded)",
          "s_aux" not in code,
          "the sink must join the COMBINED denominator, not one partial's softmax")
    check("sinks= is NOT handed to the adapter's own Attention",
          not re.search(r"\bsinks\s*=", code.split("def load_weights")[0].replace(
              "self.sinks = ", "")),
          "that is the target's wiring (gpt_oss.py:185); ours merges the sink itself")
    # ORDER, from the source: _merge_lse must be called before _apply_sink inside
    # _attend_split. Reversing them renormalises the sink away and nothing raises.
    body = code[code.index("_attend_split"):]
    body = body[: body.index("def forward")]
    check("_apply_sink is called AFTER _merge_lse inside _attend_split",
          "_merge_lse" in body and "_apply_sink" in body
          and body.index("_merge_lse") < body.index("_apply_sink"))
    check("the combined lse uses logaddexp (exact, and -inf-safe)", "logaddexp" in body)
    check("_apply_sink uses sigmoid(lse - sink), the form proven in float64",
          bool(re.search(r"sigmoid\(\s*lse", code_only(src)))
          or "sigmoid" in code.split("def _apply_sink")[1].split("def ")[0])

    # --- the MLP is UNGATED ------------------------------------------------------------
    check("no SwiGLU: SiluAndMul is not used", "SiluAndMul" not in code)
    check("no fused gate_up projection", "gate_up" not in code)
    check("an ungated up_proj + down_proj pair is built",
          "up_proj" in code and "down_proj" in code)

    # --- no per-head norms, unlike Qwen3 ------------------------------------------------
    check("no q_norm / k_norm (gpt-oss's adapter has neither)",
          "q_norm" not in code and "k_norm" not in code)
    check("Qwen3's adapter DOES have them, so the check above is discriminating",
          "q_norm" in code_only(QWEN3.read_text()))

    # --- taps are validated against layer_types, not index parity ----------------------
    check("taps are validated against layer_types", "layer_types" in code)
    check("...and NOT by index parity, which is a coincidence of this config",
          "% 2" not in code)
    check("full_kv_layer_indices mirrors the eager predicate",
          "full_kv_layer_indices" in code)
    check("the depth map is endpoint-inclusive (round(i * span / (n - 1)))",
          "round(" in code and "span" in code)

    # --- shared, not copied -------------------------------------------------------------
    # The paged read, the local block and the merge are architecture-independent. A second
    # copy would drift from the Qwen3 path it is shared with.
    check("the split-attention helpers are imported from qwen3_dstreamer, not duplicated",
          "from .qwen3_dstreamer import" in src)
    check("the paged-read custom op is reused rather than re-registered",
          "direct_register_custom_op" not in src
          and "dstreamer_paged_attend" in code)

    # --- the adapter's own RMS eps ------------------------------------------------------
    # The eager gpt-oss adapter hardcodes 1e-6 and does NOT read the target's rms_norm_eps,
    # unlike Qwen3's. Copying the target's value would silently normalise differently from
    # training.
    check("the adapter's RMS eps comes from adapter_rms_norm_eps, not rms_norm_eps",
          "adapter_rms_norm_eps" in code and "config.rms_norm_eps" not in code)

    # --- registry and dispatch ----------------------------------------------------------
    reg = REGISTRY.read_text()
    check("registry maps DStreamerGptOssDraftModel -> gptoss_dstreamer",
          '"DStreamerGptOssDraftModel": ("gptoss_dstreamer", '
          '"DStreamerGptOssForCausalLM")' in reg)
    check("the Qwen3 entry is untouched, so nothing regresses",
          '"DStreamerDraftModel": ("qwen3_dstreamer", "DStreamerQwen3ForCausalLM")' in reg)
    check("the model class exposes get_draft_kv_cache_layer_names (zero draft KV)",
          "def get_draft_kv_cache_layer_names" in code)
    check("...returning an empty list, which is the method's whole claim",
          "return []" in code.split("get_draft_kv_cache_layer_names")[1][:200])
    check("set_n_mask is exposed for the proposer", "def set_n_mask" in code)

    # --- sinks are sharded on heads when loading ----------------------------------------
    check("load_weights shards `sinks` on heads like gpt_oss.py does",
          "narrow(0" in code and "get_tensor_model_parallel_rank" in code)

    # --- the layer-name resolver, RUN for real ------------------------------------------
    ns = extract(QWEN3.read_text(),
                 {"resolve_target_attn_layer_names", "_LAYER_IDX_RE"})
    resolve = ns["resolve_target_attn_layer_names"]

    qwen3_names = {f"model.layers.{i}.self_attn.attn" for i in range(36)}
    gptoss_names = {f"model.layers.{i}.attn.attn" for i in range(24)}

    check("resolves Qwen3's self_attn.attn names",
          resolve([0, 4, 8], qwen3_names)
          == ["model.layers.0.self_attn.attn", "model.layers.4.self_attn.attn",
              "model.layers.8.self_attn.attn"])
    check("resolves gpt-oss's attn.attn names -- the case the old template MISSED",
          resolve([1, 5, 23], gptoss_names)
          == ["model.layers.1.attn.attn", "model.layers.5.attn.attn",
              "model.layers.23.attn.attn"])
    check("the trained gpt-oss depth map resolves in full",
          len(resolve([1, 5, 7, 11, 13, 17, 19, 23], gptoss_names)) == 8)
    # The old template, kept for reference, is exactly what would have failed here.
    old = extract(QWEN3.read_text(), {"dstreamer_target_attn_layer_name"})[
        "dstreamer_target_attn_layer_name"]
    check("the OLD template produces a name gpt-oss does not have",
          old(1, "model.layers") not in gptoss_names,
          f"{old(1, 'model.layers')!r}")
    check("...while still being right for Qwen3, so it was never wrong there",
          old(1, "model.layers") in qwen3_names)
    # A nested language model, as a multimodal target has.
    nested = {f"language_model.model.layers.{i}.attn.attn" for i in range(24)}
    check("a nested language model resolves without a prefix argument",
          resolve([3], nested) == ["language_model.model.layers.3.attn.attn"])

    raises(lambda: resolve([99], gptoss_names),
           "a depth with no attention layer raises")
    raises(lambda: resolve([1], gptoss_names | {"model.layers.1.other.attn"}),
           "an AMBIGUOUS depth (two attention modules) raises rather than picking one")
    raises(lambda: resolve([0], {"lm_head", "embed_tokens"}),
           "names with no .layers.<i>. segment raise")

    # --- the speculator uses the resolver ----------------------------------------------
    spec = code_only(SPEC.read_text())
    check("the V2 speculator resolves names instead of templating them",
          "resolve_target_attn_layer_names" in spec
          and "dstreamer_target_attn_layer_name" not in spec)

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL CHECKS PASSED")
    print("""
  Established here (CPU, real vLLM source, no import):
    - the sink is merged ONCE after the two-way merge, and s_aux is never passed
    - the MLP is ungated and there are no per-head norms, matching the trained adapter
    - taps are validated against layer_types rather than index parity
    - the split-attention math is shared with the Qwen3 arm, not copied
    - layer names are RESOLVED from the target, so gpt-oss's attn.attn works and the old
      Qwen3 template is demonstrated to have missed it

  NOT established, and needing a GPU with the checkpoint:
    - numerical parity with modeling_gpt_oss.GptOssSpecAdapterLayer under TRAINED
      weights. Every check here is structural; a correct structure with a swapped
      projection still drafts fluently and accepts at chance.
    - that vLLM's TARGET attention honours gpt-oss's sinks at all. Different failure,
      different detector: it degrades output quality, so it shows up in acc%. If tau comes
      back low, rule that out BEFORE touching the adapter.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
