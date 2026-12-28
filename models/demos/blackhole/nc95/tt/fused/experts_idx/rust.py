# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx's program (kernels/experts_idx.rs, safe Rust; its header has the design)."""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "experts_idx.rs")
# What the kernel is written for: experts per row, tiles of a latent, quarters, cores of a quarter that have hidden columns (the first ones),
# hidden tiles of an expert that the card has: all, or half of them of every expert (the other card has the other half).
K, LT, QUARTERS, PAIRS = 10, 24, 4, 16
WHOLE, HALF = 128, 64
PIECE = 32  # w2: hidden tiles that are in one piece in DRAM (xlayout: KS = hidden tiles / PIECE)
MAX_ROWS = 12
TILE, LINES, GATHER = 0, 1, 2  # the kernel's FORM
# Which core has which part (core_args): part i is on worker CORE_ORDER[i], row by row, 11 a row. Row by row, the weight reads of all
# cores meet on a few NoC 0 links; this order loads the busiest one least, and the exchange's (NoC 1) not more than before. By the link
# model (tools/xidx_order_search.py, 100 seeds, 94 taken), the busiest link in us: w1 3.20 against 3.84 per expert, w2 2.56 against 4.05,
# the exchange 17.2 against 18.8 per call. On the cards 0.10 / 0.29 / 0.39 / 0.36 ms per step shorter at 1 / 2 / 3 / 4 streams than an order
# searched for other parts (note "2026-12-27 - nc95 experts_idx hold"). It is for the p150's DRAM places and Tensix columns 7 and 10
# fused off, which both cards have. Any order gives the same bits.
# Whoever changes core_args has to search again; tests/test_xidx_order_no_device.py says so.
# One order per process and WIDE: ttnn's program cache looks at which cores have arguments, not at how many each has or what they say, so
# a second order would get the first one's program and stop ("Runtime args size mismatch"). Compare orders in two processes.
CORE_ORDER = (36, 74, 24, 75, 23, 65, 66, 83, 16, 41, 58, 9, 0, 43, 3, 61, 70, 31, 49, 29, 27, 10, 46, 54,
              81, 59, 18, 38, 22, 13, 20, 17, 11, 91, 28, 51, 34, 71, 64, 72, 2, 32, 69, 26, 57, 52, 15, 30,
              33, 35, 21, 95, 68, 78, 7, 4, 79, 89, 42, 94, 12, 77, 87, 85, 25, 82, 5, 86, 14, 19, 67, 6,
              55, 48, 8, 53, 56, 47, 39, 93, 44, 45, 40, 50, 1, 88, 76, 84, 92, 73, 37, 60, 90, 63, 80, 62)
# The same with half of every expert on each card (100 seeds, 14 taken): w1 1.28 and w2 1.71 per half expert, the exchange 9.1.
HALF_ORDER = (26, 55, 19, 36, 6, 62, 94, 83, 0, 90, 87, 70, 17, 80, 74, 95, 67, 57, 32, 48, 89, 27, 76, 53,
              24, 78, 29, 44, 39, 37, 50, 8, 38, 66, 10, 42, 18, 28, 64, 47, 13, 14, 75, 15, 4, 25, 21, 7,
              1, 22, 46, 68, 54, 40, 84, 73, 11, 5, 33, 88, 9, 41, 85, 65, 81, 79, 51, 31, 3, 93, 20, 30,
              34, 58, 77, 45, 63, 12, 92, 52, 16, 59, 56, 60, 86, 69, 72, 61, 35, 82, 43, 2, 49, 23, 91, 71)
CORE_ORDERS = {WHOLE: CORE_ORDER, HALF: HALF_ORDER}
PROGRAMS = rust_kept.Programs()


def unsupported(*, banked, rows, k, L, H) -> str | None:
    """What of this form the kernel doesn't have, or None: it has banked weights, up to 12 rows and this model's sizes"""
    if not banked:
        return "interleaved weights"
    if not 1 <= rows <= MAX_ROWS:
        return f"{rows} rows"
    if (k, L) != (K, LT * 32) or H not in (WHOLE * 32, HALF * 32):
        return f"k {k}, L {L}, H {H}"
    return None


def ordered(by_row, wide: int = WHOLE) -> list:
    """The cores of parts 0 to 95. by_row: the cores row by row, which it returns if the grid isn't 11 wide"""
    if len(by_row) != len(CORE_ORDER) or max(int(c.x) for c in by_row) != 10:
        return by_row
    return [by_row[w] for w in CORE_ORDERS[wide]]


def core_args(kernel, noc, *, rows: int, wide: int = WHOLE, rank: int = 0, links=()) -> list:
    """The arguments of the 96 cores: core i has column i % LT of the result and quarter i // LT. noc: these cores on the
    NoC. links: the cores that send the rows to the other card, in the gather form."""
    steps = (rows * K + 31) // 32 * (wide // QUARTERS // PAIRS)  # tiles of h that a core sends
    out = []
    for i in range(LT * QUARTERS):
        quarter, column = divmod(i, LT)
        columns = None
        if column < PAIRS:
            # The s-th tile that the core sends goes to tile s * PAIRS + column of h, on all cores of the quarter.
            peers = noc[quarter * LT:][:LT]
            columns = kernel.Columns(pair=quarter * PAIRS + column, to=[(s, 1, s * PAIRS + column, peers) for s in range(steps)])
        if quarter:
            role = kernel.Role.Helper([(0, 1, quarter - 1, [noc[column]])])
        else:
            link = column * len(links) // LT
            gather = kernel.Gather(first_page=link * rows, ready=links[link]) if links else None
            role = kernel.Role.Owner(first_page=rank * rows, gather=gather)
        out.append(kernel.Args(columns=columns, column=column, quarter=quarter, role=role))
    return out


def program(tensors: dict, cs, form: int, clamp: float, *, wide: int = WHOLE, rank: int = 0, links=(), ready_sem=None):
    """The ProgramDescriptor. cs: the cores of parts 0 to 95. rank, links and ready_sem: of the gather form (line_gather)."""
    mesh = tensors["latent"].device()
    rows = int(tuple(tensors["latent"].shape)[-2])
    k = kernel_of(helper(), SOURCE, ROWS=rows, FORM=form, CLAMP=struct.unpack("<I", struct.pack("<f", clamp))[0], WIDE=wide)
    at = [(int(c.x), int(c.y)) for c in cs]
    ends = [(int(c.x), int(c.y)) for c in links]

    def cores():
        noc = resid.noc_coords(mesh)
        return (list(zip(at, core_args(k, [tuple(noc[c][:2]) for c in at], rows=rows, wide=wide, rank=rank, links=[tuple(noc[c][:2]) for c in ends]))),)

    def parts(of=None):
        return [k.part(tensors, of, ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True))]

    key = (SOURCE, *k.constants.values(), rank, *(x for c in at + ends for x in c))
    return PROGRAMS.program(helper(), mesh, key, parts, cores, {ready_sem: at + ends} if ends else {})
