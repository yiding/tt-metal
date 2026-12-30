# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95's LM head, in chunks of columns that lie in width shards in DRAM.

A card's head [3072, Vc] bf8 (428 MB with two cards) is laid out again at load: chunks of CHUNK columns, each in width shards over the 8 banks. A call with up to 32 rows is

    x -> L1 width shard on 8 cores (once; or the producer of x wrote it: xs) -> for each chunk tt/fused/linears, which writes the chunk's columns of one interleaved lg

lg [1, 1, T, Vc] is fp32 in DRAM, with the bits of ttnn.matmul on the interleaved head, and 0 in the rows from T on. All chunks and all T are one program (note "2026-12-30 - nc95 head in own matmul").

More than 32 rows (tools: the teacher-forced logits) run Ops.linear's interleaved program (mmcfg's pinned config) on an interleaved copy of the whole head, put together from the chunks for the call."""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt import dsmm

DRAM = ttnn.DRAM_MEMORY_CONFIG
CHUNK = 32768  # columns
# 8 cores read from each bank, 16 columns each, as 64 cores with 2 rows of the weight in a block: ttnn's blocks for the interleaved head, so its bits. Measured on our cards: 226 us for a chunk, with 4
# cores for each bank 246, ttnn's matmul and the copy of its shards 248 (note "2026-12-30 - nc95 probes sw2 up and head")
VARIANT = "r8w2"
# Columns of tiles for each chunk, one for each bank, that nothing uses. DRAM is given out at the same address in all banks, and steps are up to 0.7 % longer if the weights behind the head lie elsewhere
# (note "2026-12-30 - nc95 head in own matmul"), so the head takes the room that it had when ttnn's matmul with 3 cores for each bank needed 129 columns in a shard.
UNUSED = 8


def plan(k: int) -> dsmm.Plan:
    """How each chunk lies, and x for it"""
    return dsmm.Plan(k, CHUNK, 8, VARIANT)


def chunk_bounds(shape, i: int, nc: int):
    """ttnn.slice begins / ends of column chunk i (width nc) of a weight of any rank (the model's head is [K, Vc])"""
    shape = [int(d) for d in shape]
    return [0] * len(shape[:-1]) + [i * nc], shape[:-1] + [(i + 1) * nc]


class ChunkedHead:
    """The head from its interleaved tensor w, which is freed. Call as head(x bf16 [1, 1, T, K], dtype=fp32, ck) -> lg [1, 1, T, Vc] DRAM interleaved. xs: x in the plan's activation shard already
    (T <= 32; the caller frees it)"""

    def __init__(self, w):
        self.k, self.vc = (int(s) for s in tuple(w.shape)[-2:])
        assert self.vc % CHUNK == 0, self.vc
        self.plan, self.dtype, self.rank = plan(self.k), w.dtype, len(tuple(w.shape))
        self.chunks, n = [], self.vc // CHUNK
        for i in range(n):
            wi = ttnn.slice(w, *chunk_bounds(tuple(w.shape), i, CHUNK))
            self.chunks.append(ttnn.to_memory_config(wi, self.plan.weight_memory_config()))
            if i == n - 1:  # before wi's room is free, so that it comes behind the last chunk
                self.unused = ttnn.allocate_tensor_on_device(ttnn.Shape([self.k, n * UNUSED * dsmm.TILE]), w.dtype, ttnn.TILE_LAYOUT, w.device(), DRAM)
            ttnn.deallocate(wi)
        ttnn.deallocate(w)

    @classmethod
    def of(cls, chunks, k: int):
        """the head from chunks that lie as the plan says already, for calls with up to 32 rows"""
        head = object.__new__(cls)
        head.k, head.vc, head.plan, head.dtype, head.rank, head.chunks, head.unused = k, len(chunks) * CHUNK, plan(k), chunks[0].dtype, 2, list(chunks), None
        return head

    @property
    def shape(self):
        return ttnn.Shape([1] * (self.rank - 2) + [self.k, self.vc])

    def interleaved(self):
        """the whole head interleaved (transient; the caller deallocates)"""
        parts = [ttnn.to_memory_config(c, DRAM) for c in self.chunks]
        if len(parts) == 1:  # (concat of one tensor returns it)
            return parts[0]
        w = ttnn.concat(parts, dim=-1, memory_config=DRAM)
        for t in parts:
            ttnn.deallocate(t)
        return w

    def __call__(self, x, dtype, ck, xs=None):
        T = int(tuple(x.shape)[-2])
        assert xs is None or T <= 32, T
        if T > 32:
            from models.demos.blackhole.nc95.tt import mmcfg

            w = self.interleaved()
            try:  # Ops.linear's interleaved prefill program (N32: M-invariant pinned in0_block_w)
                return ttnn.matmul(x, w, dtype=dtype, memory_config=DRAM, compute_kernel_config=ck,
                                   program_config=mmcfg.linear_config(x, w))
            finally:
                ttnn.deallocate(w)
        from models.demos.blackhole.nc95.tt.fused import linears

        assert dtype == ttnn.float32, dtype
        lg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, self.vc]), ttnn.float32, ttnn.TILE_LAYOUT, x.device(), DRAM)
        own = dsmm.shard_x(x, self.plan) if xs is None else None
        for i, w in enumerate(self.chunks):
            linears.run(own if xs is None else xs, [w], [self.plan], [ttnn.float32], into=[(lg, i * CHUNK)])
        if own is not None:
            ttnn.deallocate(own)
        return lg


def plan_of(W: dict):
    """the plan whose activation shard W["head"] reads (a producer of its input can write that: Ops.ds_attach), or None"""
    head = W["head"]
    return head.plan if isinstance(head, ChunkedHead) else None
