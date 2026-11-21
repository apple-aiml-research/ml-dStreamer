#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""One contiguous KV buffer, so the pack is 2 kernels instead of 144.

WHY
---
The pack moves only K accepted slots per row, a small amount of data. Its cost is
dominated by launch overhead because the KV cache is 2 x n_layers SEPARATE tensors
(keys/values per layer), each its own allocation, and a kernel works on one tensor. So
the move is n_layers x 2 x (gather + scatter) launches (144 for 36 layers), each carrying
too little data to amortize its own launch overhead.

Fix: allocate ONE [n_layers, 2, B, H, W, D] tensor and hand StaticCache per-layer
VIEWS of it. Views are ordinary tensors at stable addresses, so torch.compile and
cudagraph_trees see nothing unusual -- unlike subclassing StaticCache, which defeats
dynamo's special handling and drops the whole model to eager mode. The pack then runs
as one gather + one scatter over the whole buffer.

WHAT IS STILL NOT FREE
----------------------
torch.gather/scatter_ need one int64 index per OUTPUT element, and int64 is 4x the
bf16 data it addresses, so the index rather than the data sets the floor.
take_along_dim broadcasts its index and may avoid materializing it --
whether it actually does is a question for the benchmark, not for reasoning, which is
why both variants exist here.

VERIFY BEFORE TRUSTING
----------------------
This touches StaticCache's internals (replacing the tensors in its lists), which can
silently disable cudagraphs.
tests/test_decode_spec.py checks that the packers agree bit-exactly with the reference;
on a GPU, also confirm a compiled forward against a view-backed cache is as fast as
against a normal one before trusting a timing run.
"""

from __future__ import annotations

import torch


class ContiguousKV:
    """StaticCache whose per-layer tensors are views of a single allocation.

    Exposes `.kv` (the StaticCache, to hand to the model) and `.buf` (the backing
    tensor, to hand to the fast packer). Memory is identical to a normal
    StaticCache -- this is a layout change, not an extra allocation.
    """

    def __init__(self, config, batch_size: int, width: int, dtype, device):
        from transformers import StaticCache
        kv = StaticCache(config=config, max_batch_size=batch_size,
                         max_cache_len=width, dtype=dtype, device=device)
        n_layers = len(kv.key_cache)
        assert n_layers > 0, "StaticCache exposed no key_cache to re-back"
        H, D = kv.key_cache[0].shape[1], kv.key_cache[0].shape[3]
        # [n_layers, 2, B, H, W, D] -- the 2 is keys/values, adjacent so one
        # gather/scatter covers both.
        self.buf = torch.zeros(n_layers, 2, batch_size, H, width, D,
                               dtype=dtype, device=device)
        # StaticCache.__init__ calls torch._dynamo.mark_static_address() on the
        # buffers IT allocates -- that is what tells cudagraph_trees the addresses are
        # stable, and it is why a normal StaticCache can be mutated in-place inside a
        # captured graph. Replacing its tensors with our views silently drops that
        # marking, so all 72 look like ordinary mutated graph inputs and inductor
        # emits "skipping cudagraphs due to mutated inputs". Re-mark them, or the
        # verify forward loses its cudagraph.
        mark = getattr(torch._dynamo, "mark_static_address", None)
        for i in range(n_layers):
            # buf[i, 0] is a contiguous slice of a contiguous tensor, so the view has
            # exactly the layout StaticCache's own allocation had.
            kv.key_cache[i] = self.buf[i, 0]
            kv.value_cache[i] = self.buf[i, 1]
            if mark is not None:
                mark(kv.key_cache[i])
                mark(kv.value_cache[i])
        self.marked_static = mark is not None
        self.kv = kv
        self.shape = (n_layers, batch_size, H, width, D)
        assert self.marked_static, (
            "torch._dynamo.mark_static_address is unavailable in this torch build, so "
            "the view-backed cache CANNOT keep its cudagraph. Use --packer per-layer.")

    def assert_views_intact(self):
        """The model must not have REPLACED the tensors in the cache's lists.

        StaticCache.update is expected to write in place (index_copy_), which keeps
        the views. If some transformers version assigns a fresh tensor instead, the
        cache silently stops sharing memory with buf and the fast packer would move
        data nothing reads. Cheap enough to call once after the first forward.
        """
        n_layers = self.shape[0]
        for i in range(n_layers):
            assert self.kv.key_cache[i].data_ptr() == self.buf[i, 0].data_ptr(), (
                f"layer {i} keys no longer alias buf -- StaticCache.update replaced the "
                f"tensor instead of writing in place; the contiguous packer is unsafe here")
            assert self.kv.value_cache[i].data_ptr() == self.buf[i, 1].data_ptr(), (
                f"layer {i} values no longer alias buf")


def make_pack_contiguous(buf: torch.Tensor, mode: str = "gather"):
    """A packer with pack_kv_slots_'s signature, backed by `buf`.

    Returned closure ignores key_cache/value_cache (it goes straight to buf, which
    they alias) so it can be dropped into decode_spec as `packer=`.

    mode="gather": explicit expanded int64 index. 2 kernels.
    mode="take":   take_along_dim with a broadcastable index. Same 2 kernels, and
                   MAYBE avoids materializing the index -- benchmark decides.
    """
    n_layers, B, H, W, D = (buf.shape[0], buf.shape[2], buf.shape[3],
                            buf.shape[4], buf.shape[5])

    def pack_gather(key_cache, value_cache, src, dst):
        K = src.shape[1]
        si = src.view(1, 1, B, 1, K, 1).expand(n_layers, 2, B, H, K, D)
        di = dst.view(1, 1, B, 1, K, 1).expand(n_layers, 2, B, H, K, D)
        # ALIASING: dst can overlap src (a row whose end_b is within n_emit of wp).
        # torch.gather returns a NEW tensor, so the read completes before the scatter.
        tmp = torch.gather(buf, 4, si)
        buf.scatter_(4, di, tmp)

    def pack_take(key_cache, value_cache, src, dst):
        K = src.shape[1]
        si = src.view(1, 1, B, 1, K, 1)
        di = dst.view(1, 1, B, 1, K, 1).expand(n_layers, 2, B, H, K, D)
        tmp = torch.take_along_dim(buf, si, dim=4)
        buf.scatter_(4, di, tmp)

    return {"gather": pack_gather, "take": pack_take}[mode]


def pack_reference_(key_cache, value_cache, src, dst, n_emit):
    """Deliberately slow per-row reference: read everything, then write.

    Immune to any aliasing or fusion subtlety by construction, so the fast packers
    can be checked against it rather than against each other.
    """
    B, K = src.shape
    for k_t, v_t in zip(key_cache, value_cache):
        reads = []
        for b in range(B):
            for j in range(int(n_emit[b].item())):
                s = int(src[b, j].item())
                reads.append((b, int(dst[b, j].item()),
                              k_t[b, :, s, :].clone(), v_t[b, :, s, :].clone()))
        for b, d, kk, vv in reads:
            k_t[b, :, d, :] = kk
            v_t[b, :, d, :] = vv
