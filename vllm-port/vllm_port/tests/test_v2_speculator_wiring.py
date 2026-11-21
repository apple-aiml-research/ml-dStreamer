#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""The V2 speculator's wiring, checked without a GPU.

WHAT THIS CAN AND CANNOT ESTABLISH
Acceptance is the only test that separates a correct speculator from a silently broken one:
the verify path is the unmodified target, so a mis-wired drafter proposes valid-but-bad
tokens, the output stays exactly right, and only the speedup disappears. That needs a GPU.

What IS checkable here is everything that would make the port fail loudly or be obviously
wrong; every check below guards one such mistake:

  * both V2 config gates admit dstreamer -- and the dispatch entry exists, because opening
    the gates without it routes every run to `raise NotImplementedError` and breaks the
    working V1 path with no fallback.
  * n_mask vs num_speculative_tokens is enforced, not assumed. Off by one here shifts every
    drafted position and takes acceptance to chance without raising.
  * the sample-row layout skips MASK slot 0, whose logits predict an already-sampled
    position.
  * the speculator asks for FULL-or-nothing capture rather than falling back to PIECEWISE,
    since piecewise is exactly what V1 already gives and would make the port look inert.
  * the memory-profiling path returns BEFORE anything that needs set_attn(). profile_run()
    calls propose() before initialize_kv_cache(), so self.block_tables does not exist yet
    and touching it raises AttributeError.
  * every device input buffer the draft attention reads is written by propose(). The
    speculator's input_buffers are its OWN, so an unfilled one stays at zeros: leaving
    query_start_loc unwritten takes acceptance to zero, and nothing raises.
  * sampling parameters are indexed by global request slot and copied into the
    preallocated buffers, not rebound -- rebinding survives eager and breaks capture.
  * no fabricated APIs. A plausible name that is absent fails at import or at the first
    window, so the referenced surface is pinned against the real base class.

Run: python vllm_port/tests/test_v2_speculator_wiring.py
"""

import ast
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from vllm_port import vllm_root  # noqa: E402

VLLM = vllm_root()

SPEC = VLLM / "vllm/v1/worker/gpu/spec_decode/dstreamer/speculator.py"
DISPATCH = VLLM / "vllm/v1/worker/gpu/spec_decode/__init__.py"
BASE = VLLM / "vllm/v1/worker/gpu/spec_decode/speculator.py"
CONFIG = VLLM / "vllm/config/vllm.py"

fails = []


def code_only(src: str) -> str:
    """Source with comments and string bodies dropped, for negative assertions.

    A "must not contain X" check run over raw text is satisfied by a comment explaining why
    X is wrong -- which is exactly the shape of the documentation in this port.
    """
    import io
    import tokenize

    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        out.append(tok.string)
    return " ".join(out)


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        fails.append(name)


def main():
    print(__doc__.strip().splitlines()[0])
    print()
    check("the speculator file exists", SPEC.is_file(), str(SPEC))
    if not SPEC.is_file():
        return 1
    src = SPEC.read_text()
    base = BASE.read_text()
    cfg = CONFIG.read_text()
    disp = DISPATCH.read_text()

    # --- gates and dispatch, in the order that matters ---------------------------------
    check("dispatch entry exists in init_speculator",
          "DStreamerSpeculator" in disp and '== "dstreamer"' in disp)
    v2_list = cfg[cfg.index("def _get_v2_model_runner_unsupported_features"):]
    allow = v2_list[: v2_list.index("unsupported.append(f\"speculative method")]
    check("V2 method allow-list admits dstreamer", '"dstreamer"' in allow)
    # The paged read uses FlashAttention's kernel and metadata (query_start_loc etc.);
    # auto-selection picks FlashInfer on Blackwell, so the backend must be pinned.
    pin = cfg[cfg.index('self.speculative_config.method == "dstreamer"'):][:900] \
        if 'self.speculative_config.method == "dstreamer"' in cfg else ""
    check("dstreamer pins the FLASH_ATTN attention backend",
          "AttentionBackendEnum.FLASH_ATTN" in pin and "raise ValueError" in pin)
    check("...and the paged read relies on FlashAttention metadata, so the pin is needed",
          "query_start_loc" in (VLLM / "vllm/model_executor/models/qwen3_dstreamer.py").read_text())
    pd = v2_list[v2_list.index("parallel_drafting"):][:400]
    check("parallel-drafting gate admits dstreamer", '"dstreamer"' in pd, )
    # The ordering rule: dispatch must exist if the gates are open, or every run dies at
    # `raise NotImplementedError` with the V1 path unavailable as a fallback.
    gates_open = '"dstreamer"' in allow
    check("gates are open ONLY WITH a dispatch entry present",
          (not gates_open) or "DStreamerSpeculator" in disp)

    # --- the invariant that silently destroys acceptance ------------------------------
    check("n_mask vs num_speculative_tokens is ENFORCED, not assumed",
          "num_speculative_steps != self.n_mask - 1" in src and "raise ValueError" in src)
    check("MASK slot 0 is skipped when sampling",
          "torch.arange(1, self.n_mask" in src)
    check("the MASK id is resolved by the V2 helper, not a V1 proposer field",
          "get_parallel_drafting_token_id(" in src
          and "self.speculative_config.parallel_drafting_token_id" not in code_only(src)
          and 'cfg.get("mask_token_id")' in src)

    # --- KV sharing: the property that keeps context capacity ------------------------
    check("adapter layers alias the target's KV",
          "kv_sharing_target_layer_name" in src and "validate_kv_sharing_target" in src)
    check("no slot mapping is passed for the MASK K/V",
          re.search(r"#\s*NO SLOT MAPPING", src) is not None)
    check("target layer names are snapshotted BEFORE the drafter registers its own",
          src.index("target_attn_layer_names = set(") < src.index("super().load_model("))

    # --- capture policy ---------------------------------------------------------------
    check("capture is FULL-or-nothing, never PIECEWISE",
          "FULL_DECODE_ONLY" in src and "CUDAGraphMode.PIECEWISE" not in src)
    check("draft attention is declared NON-causal", "causal=False" in src)

    # --- no fabricated APIs -----------------------------------------------------------
    # Every self.X we rely on must be set in our own __init__ or exist on the base.
    # FROM THE AST, NOT A REGEX OVER THE TEXT. A regex reads prose, so an explanatory comment
    # naming an attribute would make this check fail on a file that never touches it.
    used = {
        n.attr for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Attribute)
        and isinstance(n.value, ast.Name) and n.value.id == "self"
    }
    ours = set(re.findall(r"self\.([a-zA-Z_][a-zA-Z0-9_]*)\s*[:=]", src)) | {
        m for m in re.findall(r"    def ([a-zA-Z_][a-zA-Z0-9_]*)", src)
    }
    on_base = (
        set(re.findall(r"self\.([a-zA-Z_][a-zA-Z0-9_]*)\s*[:=]", base))
        | set(re.findall(r"    def ([a-zA-Z_][a-zA-Z0-9_]*)", base))
        # tuple unpacking: `self.attn_groups, self.attn_cg_support, _ = init_attn_backend(`
        | set(re.findall(r"self\.([a-zA-Z_][a-zA-Z0-9_]*),", base))
    )
    unknown = sorted(used - ours - on_base - {"model"})
    check("every self.X exists on us or the base", not unknown, f"unknown: {unknown}")

    check("_run_model is defined HERE (the base does not provide it)",
          "def _run_model" in src and "def _run_model" not in base)

    # THE MEMORY-PROFILING PATH. profile_run() calls propose() BEFORE
    # initialize_kv_cache(), and set_attn() -- which is what creates self.block_tables and
    # self.kv_cache_config -- runs inside the latter. So on the profiling call every
    # attention-metadata helper is reaching for attributes that do not exist yet:
    #     AttributeError: 'DStreamerSpeculator' object has no attribute 'block_tables'
    # DFlash carries the same early return. Checked from the AST and by line position,
    # because the bug is not "the guard is missing" so much as "the guard is in the wrong
    # place": a guard placed after the metadata build raises before it is ever reached.
    prop = next((n for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.FunctionDef) and n.name == "propose"), None)
    check("propose() exists", prop is not None)
    guard = None
    if prop is not None:
        for node in ast.walk(prop):
            if not isinstance(node, ast.If):
                continue
            names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            if {"dummy_run", "skip_attn_for_dummy_run"} <= names:
                guard = node
                break
    check("propose() guards the memory-profiling path on "
          "dummy_run and skip_attn_for_dummy_run", guard is not None)
    if guard is not None and prop is not None:
        check("that guard RETURNS rather than falling through",
              any(isinstance(n, ast.Return) for n in ast.walk(guard)))
        # Anything that needs set_attn() must sit strictly after the guard.
        needs_attn = [
            n.lineno for n in ast.walk(prop)
            if (isinstance(n, ast.Attribute)
                and n.attr in ("block_tables", "kv_cache_config",
                               "_build_draft_attn_metadata"))
        ]
        early = sorted(l for l in needs_attn if l < guard.lineno)
        check("nothing needing set_attn() is touched before the guard",
              not early, f"lines before the guard: {early}")
        # NOT VACUOUS. If propose() ever stops referencing those attributes at all, the
        # check above passes for the wrong reason and stops protecting anything.
        check("...and that check is not vacuous (propose does use them)",
              bool(needs_attn), f"{len(needs_attn)} reference(s) found")
        # The forward still has to run, or the probe measures no adapter memory at all and
        # the KV-cache sizing that follows is computed against a too-small footprint.
        calls = {n.func.attr for n in ast.walk(guard)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        check("the guard still runs a forward (so the probe sees adapter memory)",
              "_generate_draft" in calls, f"calls: {sorted(calls)}")

    # EVERY DEVICE INPUT BUFFER THE DRAFT FORWARD READS MUST BE WRITTEN BY propose().
    # The speculator's input_buffers are its OWN, not the target's, so anything it does
    # not fill stays at its zeros from construction. query_start_loc is the easy one to
    # miss: the base's _build_draft_attn_metadata builds only the CPU copy and reads
    # the GPU one straight out of input_buffers (speculator.py:312), while DFlash fills it
    # inside its Triton prepare kernel (dflash/speculator.py:732). All-zeros means every
    # request's queries begin at token 0, so the adapter reads one request's MASK rows
    # against another's context and acceptance drops to zero. Nothing raises, because the
    # drafts are valid token ids that the target just rejects.
    if prop is not None:
        written = set()
        for node in ast.walk(prop):
            # self.input_buffers.X used as an assignment target, or bound to a local that
            # is then indexed/filled -- both are how this file writes them.
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Attribute)
                    and node.value.attr == "input_buffers"):
                written.add(node.attr)
        required = {"input_ids", "positions", "query_start_loc", "seq_lens"}
        missing = sorted(required - written)
        check("propose() writes every input buffer the draft attention reads",
              not missing, f"missing: {missing}" if missing else f"{sorted(written)}")

    # Sampling parameters are indexed by GLOBAL request slot, not by local batch row.
    # DFlash's kernel stores req_state_idx = idx_mapping[req_idx] into sample_idx_mapping
    # (dflash/speculator.py:634) and writes temperature at out_temperature_ptr +
    # req_state_idx (line 647). A local arange there hands every request the wrong
    # temperature and seed the moment the batch is not identity-mapped.
    #
    # FROM THE AST. Written against code_only() these two read as FAILs on correct code:
    # that helper joins tokens with single spaces, so "self.idx_mapping[:num_reqs]" comes
    # out as "self . idx_mapping [ : num_reqs ]" and no source-shaped substring matches.
    if prop is not None:
        called = {n.func.attr for n in ast.walk(prop)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        # Every write to sample_idx_mapping, and whether any of them reads idx_mapping.
        smaps = [n for n in ast.walk(prop)
                 if isinstance(n, ast.Attribute) and n.attr == "sample_idx_mapping"]
        uses_global = any(
            isinstance(n, ast.Attribute) and n.attr == "idx_mapping"
            for stmt in prop.body for n in ast.walk(stmt)
        )
        check("sample_idx_mapping is written in propose(), not left static",
              bool(smaps), f"{len(smaps)} reference(s)")
        check("sample_idx_mapping carries GLOBAL request slots, not local rows",
              uses_global)
        # And they must be COPIED into the preallocated buffers. Rebinding
        # self.temperature = temperature works in eager and breaks FULL capture, since the
        # captured graph holds the original buffer's address.
        rebound = {
            t.attr for n in ast.walk(prop) if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
            and t.value.id == "self" and t.attr in ("temperature", "seeds")
        }
        check("sampling inputs are copied via _copy_request_inputs, not rebound",
              "_copy_request_inputs" in called and not rebound,
              f"rebound: {sorted(rebound)}" if rebound else "")

    # ATTRIBUTE ACCESS ON CONFIG OBJECTS, not just on self. Checking only self.X would pass
    #     self.mask_token_id = int(self.speculative_config.parallel_drafting_token_id)
    # which is a field of the V1 PROPOSER (set by _init_parallel_drafting_params), not of
    # SpeculativeConfig, and raises AttributeError at engine start before any weight loads.
    # Any name we read off a config has to exist on it.
    cfg_src = (VLLM / "vllm/config/speculative.py").read_text()
    dm_src = (VLLM / "vllm/config/model.py").read_text()
    for obj, text, label in (
        ("speculative_config", cfg_src, "SpeculativeConfig"),
        ("draft_model_config", dm_src, "ModelConfig"),
    ):
        attrs = {
            n.attr for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute)
            and n.value.attr == obj
            and isinstance(n.value.value, ast.Name) and n.value.value.id == "self"
        }
        known = (
            set(re.findall(r"^\s{4}([a-zA-Z_][a-zA-Z0-9_]*)\s*:", text, re.M))
            | set(re.findall(r"    def ([a-zA-Z_][a-zA-Z0-9_]*)", text))
            | set(re.findall(r"self\.([a-zA-Z_][a-zA-Z0-9_]*)\s*=", text))
        )
        unknown = sorted(attrs - known)
        check(f"every {obj}.X exists on {label}", not unknown,
              f"used {sorted(attrs)}; unknown {unknown}")

    # THE TWO INDEX SPACES. The runner mixes them and the signature does not say which is
    # which: seq_lens / num_rejected / num_sampled are [num_reqs] LOCAL, while
    # last_sampled and next_prefill_tokens are the persistent per-request-state buffers
    # passed whole (model_runner.py:804-805), indexed by GLOBAL slot. DFlash's kernel
    # loads num_rejected at req_idx but last_sampled at idx_mapping[req_idx].
    #
    # Reading last_sampled at local rows is correct only while the batch is
    # identity-mapped -- i.e. until the first request finishes -- so a smoke test with
    # equal-length prompts can pass and a benchmark cannot, with acceptance quietly depressed.
    if prop is not None:
        globals_ = ("last_sampled", "next_prefill_tokens")
        subscripted_local = []
        gathered = []
        for node in ast.walk(prop):
            if not isinstance(node, ast.Subscript):
                continue
            base = node.value
            # last_sampled[...] directly, or last_sampled[:, 0][...] style chains.
            while isinstance(base, ast.Subscript):
                base = base.value
            if not (isinstance(base, ast.Name) and base.id in globals_):
                continue
            # A slice by num_reqs is the local-row bug; a gather is the fix.
            txt = ast.unparse(node)
            if "num_reqs" in txt and "idx_mapping" not in txt and "slots" not in txt:
                subscripted_local.append(txt)
        for node in ast.walk(prop):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("index_select", "gather")):
                gathered.append(ast.unparse(node))
        check("last_sampled/next_prefill_tokens are NOT sliced by local row count",
              not subscripted_local, f"local slices: {subscripted_local}")
        check("...they are gathered by global slot instead",
              any(g for g in gathered), f"{len(gathered)} gather(s)")

    # Chunked prefill is on by default, so a request mid-prompt has sampled nothing and
    # must anchor on the next PROMPT token. Ignoring num_sampled anchors it on a stale
    # slot and drafts nonsense for the whole prefill.
    if prop is not None:
        used_names = {n.id for n in ast.walk(prop) if isinstance(n, ast.Name)}
        check("num_sampled is consulted (chunked-prefill anchor)",
              "num_sampled" in used_names)
        check("next_prefill_tokens is consulted (chunked-prefill anchor)",
              "next_prefill_tokens" in used_names)

    # THE DRAFT PROFILER MUST EXIST ON THE V2 SPECULATOR TOO. Without it the harness's
    # draft and verify+bk columns read "--" for dStreamer while DFlash's populate, so the
    # draft/verify split could only be inferred. The V2 runner does not go through the V1
    # proposer, so the profiler must live here too.
    check("the V2 speculator emits DS_DRAFT_COST for the harness",
          "DS_DRAFT_COST" in src)
    # Timed the SAME WAY as DFlash's, or the cross-arm comparison is meaningless: both
    # wrap the whole propose() call, both skip dummy_run so capture and memory-profiling
    # warmup stay out of the median, and neither synchronizes -- a synchronize would stall
    # the pipeline being measured, and on V2 an unconditional elapsed_time() would raise.
    df = (VLLM / "vllm/v1/worker/gpu/spec_decode/dflash/speculator.py").read_text()
    for name, text in (("dstreamer", src), ("dflash", df)):
        check(f"{name} draft profiler skips dummy_run windows",
              'kwargs.get("dummy_run")' in text)
        check(f"{name} draft profiler uses query(), never synchronize",
              ".query()" in text and "synchronize()" not in text)

    tree = ast.parse(src)
    bad_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("vllm"):
            mod = VLLM / (node.module.replace(".", "/") + ".py")
            pkg = VLLM / node.module.replace(".", "/") / "__init__.py"
            target = mod if mod.is_file() else pkg
            if not target.is_file():
                bad_imports.append(node.module)
                continue
            text = target.read_text()
            for alias in node.names:
                if not re.search(rf"\b(class|def)\s+{alias.name}\b", text) and \
                   not re.search(rf"^{alias.name}\s*[:=]", text, re.M) and \
                   f"import {alias.name}" not in text and \
                   f"{alias.name}," not in text:
                    bad_imports.append(f"{node.module}.{alias.name}")
    check("every vllm import resolves to a real symbol", not bad_imports,
          f"unresolved: {bad_imports}")

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED: {fails}")
        return 1
    print("ALL WIRING CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
