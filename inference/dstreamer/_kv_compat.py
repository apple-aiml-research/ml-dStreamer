#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Make transformers 5.15's StaticCache expose 4.51.0's key_cache/value_cache.

WHY A SHIM RATHER THAN EDITING THE dStreamer CODE
5.15 renamed the per-layer cache tensors: kv.key_cache[i] -> kv.layers[i].keys. The decode
and training code reads and writes key_cache/value_cache directly. This restores the OLD
names on the NEW version, so every call site works unmodified and results stay
reproducible on 4.51.0.

WHY A PROXY AND NOT JUST A LIST
The obvious shim -- a property returning [l.keys for l in kv.layers] -- silently breaks
ASSIGNMENT. ContiguousKV's whole mechanism is

    kv.key_cache[i] = self.buf[i, 0]

which would write into a throwaway list and leave the real cache untouched: the pack would
then move data nothing reads, with no error anywhere. _KVSlotProxy forwards __setitem__
back to layers[i].keys so that line keeps working.

WHY THIS IS PATCHED ON THE CLASS, NOT A SUBCLASS
Subclassing StaticCache defeats dynamo's special handling and drops the whole model to
eager mode. Patching two
properties onto the existing class is additive (4.51.0 has these names; 5.15 does not), and
every StaticCache instance keeps its exact identity as far as dynamo is concerned.

The adapter reads past_key_values.key_cache inside a torch.compile'd forward. If dynamo
cannot trace through the proxy it graph-breaks there; check before trusting this in a
timing run.

5.x ALSO CHANGED WHERE StaticCache WRITES (it appends instead of honouring the caller's
cache_position), which breaks the speculative decode loop outright. That is a behaviour
fix, not a rename, so it is separate: install_write_position_compat(), or install_all()
for both.

Usage, once, before anything constructs a cache:

    from inference.dstreamer._kv_compat import install_kv_compat
    install_kv_compat()      # no-op on 4.51.0
"""

from __future__ import annotations

import torch


class _KVSlotProxy:
    """List-like view over one slot ("keys" or "values") of every cache layer.

    Reads and writes both go through to kv.layers[i], so this behaves like 4.51.0's
    plain list for the operations the dStreamer code actually performs: indexing, assignment,
    len(), and iteration (pack_kv_slots_ does `for k_t, v_t in zip(key_cache, value_cache)`).
    """

    __slots__ = ("_layers", "_attr")

    def __init__(self, layers, attr: str):
        self._layers = layers
        self._attr = attr

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [getattr(l, self._attr, None) for l in self._layers[i]]
        return getattr(self._layers[i], self._attr, None)

    def __setitem__(self, i, value):
        # The reason this class exists: forward the write to the real cache.
        setattr(self._layers[i], self._attr, value)

    def __len__(self):
        return len(self._layers)

    def __iter__(self):
        return (getattr(l, self._attr, None) for l in self._layers)

    def __repr__(self):
        return f"_KVSlotProxy({self._attr}, n={len(self._layers)})"


def _key_cache(self):
    return _KVSlotProxy(self.layers, "keys")


def _value_cache(self):
    return _KVSlotProxy(self.layers, "values")


def _extract_cache_position(args, kwargs):
    """Find cache_position whether it came as a kwarg or inside a positional dict.

    4.51.0-era callers -- including this package's attention.py -- pass a cache_kwargs DICT
    positionally:  past_key_values.update(k, v, layer_idx, {"sin":..,"cos":..,
    "cache_position":..}).  5.x callers pass cache_position=... as a keyword. Both have to
    work, because the dStreamer code uses the former and stock transformers uses the latter.
    """
    cp = kwargs.get("cache_position")
    if cp is not None:
        return cp
    for a in args:
        if isinstance(a, dict) and a.get("cache_position") is not None:
            return a["cache_position"]
    return None


def _static_update_honouring_cache_position(self, key_states, value_states, *args, **kwargs):
    """StaticLayer.update that writes at the CALLER's cache_position.

    THIS IS THE SEMANTIC BREAK THAT MATTERS, and it is not a renaming. 5.15's own
    StaticLayer.update IGNORES the cache_position it is handed and derives its own:

        cache_position = torch.arange(kv_length, device=...) + self.cumulative_length
        self.cumulative_length.add_(kv_length)

    i.e. it assumes every write is sequential and appends. 4.51.0 wrote wherever the caller
    said. Speculative streaming depends on the 4.51.0 behaviour absolutely: the verify pass
    writes K slots at wp = end.max(), then THE PACK MOVES THEM DOWN to each row's own
    frontier, so the next write position is NOT previous + K. Under 5.15's semantics
    cumulative_length grows by K every window regardless of the pack, drifts past the real
    frontier, and eventually runs off the end of the cache:

        index_copy_(): index out of bounds

    which is the device-side assert it produces in practice. It is a
    CORRECTNESS break, not a performance one -- and it corrupts the cache silently for
    many windows before the index finally goes out of range.

    Falls back to 5.15's sequential behaviour when no cache_position is supplied, so stock
    transformers code paths (plain generate()) are unaffected.
    """
    if not getattr(self, "is_initialized", True):
        self.lazy_initialization(key_states, value_states)

    cp = _extract_cache_position(args, kwargs)
    if cp is None:
        kv_length = key_states.shape[-2]
        cp = torch.arange(kv_length, device=self.device) + self.cumulative_length
        self.cumulative_length.add_(kv_length)
    else:
        # Keep cumulative_length roughly meaningful for anything reading get_seq_length(),
        # but ON DEVICE and WITHOUT a host sync. Do NOT write
        #     self.cumulative_length.fill_(int(cp.max()) + 1)
        # here: int() on a CUDA tensor is a D2H copy -- a graph break inside the compiled
        # forward, which is the precise thing the 2-kernel pack exists to avoid. copy_()
        # from a device tensor stays in the graph, and in-place preserves the static
        # address that mark_static_address tagged.
        self.cumulative_length.copy_((cp.max() + 1).to(self.cumulative_length.dtype))

    self.keys.index_copy_(2, cp, key_states)
    self.values.index_copy_(2, cp, value_states)
    return self.keys, self.values


def install_write_position_compat() -> bool:
    """Restore 4.51.0's "write where the caller says" semantics on 5.x. True if patched.

    Separate from install_kv_compat() because it is a different KIND of fix: that one is a
    rename, this one is a behaviour change, and a caller might reasonably want the names
    without the semantics (e.g. running stock generate()). install_all() does both.
    """
    if not _uses_new_layout():
        return False
    import transformers.cache_utils as cu
    layer = getattr(cu, "StaticLayer", None)
    if layer is None:
        return False
    if getattr(layer.update, "_ss_honours_cache_position", False):
        return False        # idempotent
    _static_update_honouring_cache_position._ss_honours_cache_position = True
    layer.update = _static_update_honouring_cache_position
    return True


def install_all() -> dict:
    """Everything needed to run the dStreamer inference path on transformers 5.x."""
    return {"kv_names": install_kv_compat(),
            "write_position": install_write_position_compat()}


def _uses_new_layout() -> bool:
    """True on transformers 5.x (per-layer CacheLayer objects), False on 4.51.0.

    Discriminated by the presence of cache_utils.CacheLayerMixin/StaticLayer, which 5.x
    introduced and 4.51.0 does not have (verified on both). NOT by hasattr(StaticCache,
    "key_cache"): on 4.51.0 key_cache is an INSTANCE attribute assigned in __init__, so it
    is absent from the class and that check reports the exact opposite of the truth.
    """
    import transformers.cache_utils as cu
    return hasattr(cu, "CacheLayerMixin") or hasattr(cu, "StaticLayer")


def install_kv_compat() -> bool:
    """Add key_cache/value_cache to 5.x cache classes. Returns True if patched.

    No-op on 4.51.0, where the attributes already exist as real per-instance lists -- so
    this is safe to call unconditionally and callers need not branch on the version.

    Patches DynamicCache as well as StaticCache, so code that hands either one to the
    adapter keeps working.
    """
    if not _uses_new_layout():
        return False        # 4.51.0 -- native instance attributes, leave everything alone

    import transformers
    from transformers import DynamicCache, StaticCache

    patched = False
    for cls in (StaticCache, DynamicCache):
        if isinstance(getattr(cls, "key_cache", None), property):
            continue        # already patched (idempotent -- callers may call twice)
        cls.key_cache = property(_key_cache)
        cls.value_cache = property(_value_cache)
        patched = True
    if not patched:
        return False
    # Sanity: the proxies are useless unless .layers is really there.
    if not hasattr(StaticCache, "layers") and not hasattr(DynamicCache, "layers"):
        probe_ok = False
        try:
            from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
            import torch
            c = Qwen3Config(num_hidden_layers=1, num_attention_heads=2,
                            num_key_value_heads=1, hidden_size=16, head_dim=8,
                            vocab_size=16)
            probe_ok = hasattr(StaticCache(config=c, batch_size=1, max_cache_len=2,
                                           device="cpu", dtype=torch.float32), "layers")
        except Exception:
            pass
        if not probe_ok:
            raise RuntimeError(
                f"transformers {transformers.__version__} looks like 5.x but its caches "
                f"expose no .layers -- the layout changed again; inference/dstreamer/_kv_compat.py "
                f"needs updating before the dStreamer code can run here")
    return True
