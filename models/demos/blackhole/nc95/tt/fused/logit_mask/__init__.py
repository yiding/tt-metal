# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 grammar mask (N53): -inf over the disallowed columns of the LM-head logits, in place, before the argmax and the
sampler. Those kernels are unchanged: a -inf logit is never the maximum and has weight 0, so the maximum, min_p cut,
draw, accept test and residual are all taken over the allowed tokens.

lg   fp32 [1, 1, T, Vc] TILE (T <= 16; Vc the card's columns);
idx  uint32 [1, 1, 1, 32]: word r = the DRAM address of row r's table slot, 0 = row r is not masked (never touched);
slot any one table slot (tt/grammar.MaskTable; all alike): uint32 [1, 1, PAGES, PAGE_WORDS] per card, word g = the 32
     columns of logit tile g, LSB first, 1 = allowed.
One data-movement core per 64 logit tiles; a face row of 16 columns is skipped (all allowed), overwritten (none
allowed) or read, patched and written back.

With `mask` in NC95_SAMPLER_RUST the kernel is kernels/mask.rs (rust.py), with the same logits, and the table is another: all sets in
one tensor, and in idx their numbers (`numbered`).
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust

NAME = "logit_mask"
CORES = 64
MAX_ROWS = 16
PAGE_WORDS = 512  # 2 KB pages: a 131072-column slot is 8 pages, one per DRAM bank
QUEUE = 32  # face rows patched per read batch


def run(lg, idx, slot, numbered=False):
    """numbered: slot is the tensor of all sets, idx has their numbers (tt/grammar.MaskTable with the Rust kernel)"""
    mesh = lg.device()
    T, V = (int(v) for v in tuple(lg.shape)[-2:])
    G = V // 32
    ng = G // CORES
    assert lg.dtype == ttnn.float32 and lg.layout == ttnn.TILE_LAYOUT and T <= MAX_ROWS, (lg.dtype, lg.layout, T)
    # a core's words lie in one page, 64-byte aligned (the DRAM read alignment)
    assert V % 32 == 0 and G % CORES == 0 and ng % 16 == 0 and PAGE_WORDS % ng == 0, (V, G, ng)
    if sampler_rust.select("mask", None if numbered else "a table made without the switch"):
        from models.demos.blackhole.nc95.tt.fused.logit_mask import rust

        F.run([idx, slot, lg], rust.program(lg, idx, slot, CORES))
        return lg
    assert not numbered, f"the table was made with `mask` in {sampler_rust.SWITCH}, which is off now"
    cs = resid.cores_for(mesh, CORES)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    args = [(c, [lg.buffer_address(), idx.buffer_address(), i * ng]) for i, c in enumerate(cs)]
    rd = F.reader(F.kernel_source(NAME, "mask.cpp"), crs, F.accessor_args(lg) + F.accessor_args(idx) + F.accessor_args(slot),
                  args, named={"rows": T, "ng": ng, "page_words": PAGE_WORDS, "queue": QUEUE})
    l1 = 128 + 64 + T * ng * 4 + QUEUE * 64
    F.run([idx, slot, lg], F.program([rd], [F.cb(0, ttnn.uint32, l1, 1, crs)]))
    return lg
