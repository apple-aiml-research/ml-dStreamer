#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

# Apply the dStreamer patch to a vLLM checkout.
#
#     bash vllm-port/vllm_patches/apply.sh /path/to/vllm         # an existing checkout
#     bash vllm-port/vllm_patches/apply.sh --clone /path/to/dir  # clone vLLM into dir/vllm, then apply
#
# The patch adds ~4100 lines across 15 files of vllm-project/vllm. BASE_COMMIT is the
# upstream commit it was cut against; vLLM's setup.py also picks the precompiled wheel from
# it (VLLM_PRECOMPILED_WHEEL_COMMIT). Applying elsewhere can succeed with silent semantic
# conflicts -- the model-runner gates are line-sensitive -- so the script checks out the base.

set -e
# A checkout copied from another machine is owned by a different uid, and git then refuses
# to read it ("detected dubious ownership"), which breaks vLLM's setup.py version lookup.
# Trust it for THIS script's child processes only, without touching the user's git config.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
PATCH_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_COMMIT="$(cat "$PATCH_DIR/BASE_COMMIT")"

hr()  { printf '%s\n' "------------------------------------------------------------------------------"; }
say() { printf '  %s\n' "$*"; }
die() { hr; say "FAILED: $*"; exit 1; }

CLONE=0
[ "$1" = "--clone" ] && { CLONE=1; shift; }
TARGET="${1:-}"
[ -n "$TARGET" ] || { echo "usage: $0 [--clone] <vllm-checkout | parent-dir-for-clone>"; exit 2; }
# Resolve relative paths against the CALLER's directory, before anything changes directory.
case "$TARGET" in /*) ;; *) TARGET="$PWD/$TARGET" ;; esac

printf '==============================================================================\n'
say "dStreamer -> vLLM"
say "base commit : $BASE_COMMIT"
say "patch       : dstreamer.patch"
printf '==============================================================================\n'

if [ "$CLONE" = 1 ]; then
  mkdir -p "$TARGET"
  DEST="$TARGET/vllm"
  [ -e "$DEST" ] && die "$DEST already exists"
  hr
  say "cloning vllm-project/vllm into $DEST"
  git clone -q https://github.com/vllm-project/vllm.git "$DEST" || die "clone failed"
  TARGET="$DEST"
fi

[ -d "$TARGET/vllm/v1/spec_decode" ] || die "$TARGET does not look like a vLLM checkout"
cd "$TARGET"

hr
say "checking out the base commit"
git cat-file -e "$BASE_COMMIT" 2>/dev/null || git fetch -q origin "$BASE_COMMIT" \
  || die "$BASE_COMMIT is not in this checkout and could not be fetched"
git checkout -q "$BASE_COMMIT" || die "could not check out $BASE_COMMIT (uncommitted changes?)"

hr
say "creating branch dstreamer and applying"
git checkout -q -B dstreamer
git am --3way "$PATCH_DIR/dstreamer.patch" || {
  say ""
  say "git am stopped. Inspect with:  git am --show-current-patch=diff"
  say "Then either resolve and 'git am --continue', or abort with 'git am --abort'."
  die "patch application incomplete"
}

hr
say "verifying the port is present"
for f in vllm/model_executor/models/qwen3_dstreamer.py \
         vllm/model_executor/models/gptoss_dstreamer.py \
         vllm/v1/spec_decode/dstreamer.py \
         vllm/v1/worker/gpu/spec_decode/dstreamer/speculator.py; do
  [ -f "$f" ] || die "missing after apply: $f"
done
# The two gates whose absence made acceptance exactly 0.0 and 0.03 respectively, with no error.
grep -q "DStreamerDraftModel" vllm/model_executor/models/registry.py \
  || die "registry entry missing"
grep -q "vllm::dstreamer_paged_attend" vllm/config/compilation.py \
  || die "dstreamer_paged_attend is not in CompilationConfig._attention_ops -- without it the
       adapter is captured into a cudagraph and replays stale attention metadata"
say "port files, registry entry and splitting-op gate in place"

hr
say "DONE. Install vLLM with its prebuilt kernels (no CUDA toolchain needed):"
say ""
say "  cd $TARGET"
say "  VLLM_USE_PRECOMPILED=1 pip install -e ."
say ""
say "For a copied tree rather than a git clone, setup.py cannot derive the wheel from git;"
say "export these first:"
say "  export VLLM_PRECOMPILED_WHEEL_COMMIT=$BASE_COMMIT"
say "  export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM=0.28.1rc1.dev0+local"
