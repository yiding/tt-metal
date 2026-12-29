# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 column-chunked DRAM-sharded LM head (N31).

The per-card head [3072, Vc] bf8 (428 MB at TP2) streams at ~352 GB/s with the interleaved ttnn.matmul (1.215 ms per
call). A whole-head DRAM-sharded program does not fit L1 (N11), so the head is relaid at load into column chunks,
each DRAM width-sharded over the 8 banks (same bytes up to the per-bank tile rounding), and a call is

    x -> L1 width shard (once; or the producer of x wrote it: xs) -> per chunk: DRAM-sharded matmul (fp32, L1 width-sharded out)
      -> per group of chunks: head_unshard (rows < T into the chunks' column slices of one interleaved lg)

lg is the interleaved head's [1, 1, T, Vc] fp32 DRAM tensor, so every reader (head_argmax, head_sample rows /
residual, host reads) is unchanged. BITWISE with the interleaved program when in0_block_w = 2 (its K blocking; the
simulator, N31): fp32 dest + packer L1 accumulation in the same K order.

T > 32 rows (tools: the teacher-forced logits) run Ops.linear's interleaved program (mmcfg's pinned config) on an
interleaved copy of the whole head rebuilt from the chunks for the call (transient Vc x 3072 bf8 + chunk copies), so
those logits stay those of the interleaved head at the same row count.

NC95_HEAD_DS = "C:cores:variant[:G]" (C chunks at Vc = 131072, scaled with Vc; G chunks per unshard program) or "0"
(the interleaved head).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import dsmm

DEFAULT = "4:48:r3w2:4"  # N31 q1 card bench: 998 us vs 1220 interleaved, rows 1-6; +3.3 MB per-bank padding
SPEC = os.environ.get("NC95_HEAD_DS", DEFAULT)
DRAM = ttnn.DRAM_MEMORY_CONFIG
REF_VC = 131072


def parse(spec: str, vc: int, k: int):
    """(chunks, plan, group) of a spec for a head of vc columns, or None (off)"""
    if not enabled(spec):
        return None
    parts = spec.split(":")
    C, cores, variant = int(parts[0]), int(parts[1]), parts[2]
    G = int(parts[3]) if len(parts) > 3 else 1
    C = max(1, C * vc // REF_VC)
    assert vc % (C * 32) == 0, (vc, C)
    return C, dsmm.Plan(k, vc // C, cores, variant), max(1, min(G, C))


def chunk_bounds(shape, i: int, nc: int):
    """ttnn.slice begins / ends of column chunk i (width nc) of a weight of any rank (the model's head is [K, Vc])"""
    shape = [int(d) for d in shape]
    return [0] * len(shape[:-1]) + [i * nc], shape[:-1] + [(i + 1) * nc]


class ChunkedHead:
    """the relaid head; call as head(x bf16 [1, 1, T, K], dtype=fp32, ck) -> lg [1, 1, T, Vc] DRAM interleaved.
    xs: x in the plan's activation shard already (T <= 32; the caller frees it)"""

    def __init__(self, w, spec: str = SPEC):
        k, vc = (int(s) for s in tuple(w.shape)[-2:])
        p = parse(spec, vc, k)
        assert p is not None, spec
        self.C, self.plan, self.G = p
        self.k, self.vc, self.dtype = k, vc, w.dtype
        self.rank = len(tuple(w.shape))
        self.spec = spec
        nc = self.plan.n
        self.chunks = []
        for i in range(self.C):
            b, e = chunk_bounds(tuple(w.shape), i, nc)
            wi = ttnn.slice(w, b, e)
            self.chunks.append(ttnn.to_memory_config(wi, self.plan.weight_memory_config()))
            ttnn.deallocate(wi)
        ttnn.deallocate(w)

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
        from models.demos.blackhole.nc95.tt.fused import head_unshard

        assert dtype == ttnn.float32, dtype
        mesh = x.device()
        lg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, self.vc]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, DRAM)
        own = dsmm.shard_x(x, self.plan) if xs is None else None
        xs = own if xs is None else xs
        pc = self.plan.program_config()
        nt = self.plan.n // 32
        for g0 in range(0, self.C, self.G):
            ids = range(g0, min(self.C, g0 + self.G))
            ys = [ttnn.matmul(xs, self.chunks[i], program_config=pc, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                              dtype=ttnn.float32, compute_kernel_config=ck) for i in ids]
            if g0 == 0:
                lg.update_tensor_topology(ys[0].tensor_topology())
            head_unshard.run(ys, [i * nt for i in ids], lg)
            for y in ys:
                ttnn.deallocate(y)
        if own is not None:
            ttnn.deallocate(own)
        return lg


def enabled(spec: str = SPEC) -> bool:
    return spec not in ("", "0", "off")


def plan_of(W: dict):
    """the plan whose activation shard W["head"] reads (a producer of its input can write that: Ops.ds_attach), or None"""
    head = W["head"]
    return head.plan if isinstance(head, ChunkedHead) else None


def relayout(W: dict, spec: str = SPEC) -> bool:
    """W["head"] (DRAM interleaved bf8) -> ChunkedHead in place; False when the spec is off"""
    if "head" not in W or parse(spec, int(tuple(W["head"].shape)[-1]), int(tuple(W["head"].shape)[-2])) is None:
        return False
    W["head"] = ChunkedHead(W["head"], spec)
    return True
