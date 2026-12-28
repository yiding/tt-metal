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
# What the kernel is written for: experts per row, tiles of a latent, quarters, hidden tiles of a quarter (each on a core, the first ones of the
# quarter). So a card has 64 hidden tiles of every expert, and the other card has the other half.
K, LT, QUARTERS, HIDDEN = 10, 24, 4, 16
PIECE = 32  # w2: hidden tiles that are in one piece in DRAM (xlayout: KS = hidden tiles / PIECE)
MAX_ROWS = 12
TILE, LINES, GATHER = 0, 1, 2  # the kernel's FORM
# Which core has which part (core_args): part i is on worker CORE_ORDER[i], row by row, 11 a row. And which hidden column of its quarter
# q the part with column c of the result computes: HIDDEN_OF[q][c]. Any choice gives the same bits, but the weight reads of all cores
# share a few NoC 0 links. With these two tables no link has more readers than one bank does, 8 for w1 and 12 for w2. Without HIDDEN_OF no
# order can do that: banks 0 and 4 are in the same row of the NoC, so bank 0's readers have to be in the left half and bank 4's in the right
# one, and with hidden column c on part c the parts of columns 4 and 12 read from both. (2026-12-28: 4 readers of bank 0 passed bank 4, and w2
# from bank 4 came 6 % later than alone.)
# From tools/xidx_order_search.py (seed 1115). About 650 tables are equally good for its model; of 150 measured on the cards, this
# one was the best over 1 to 4 streams. It is for the p150's DRAM places and Tensix columns 7 and 10 fused off, which both cards have.
# Whoever changes core_args has to search again; tests/test_xidx_order_no_device.py says so.
# One choice per process: ttnn's program cache looks at which cores have arguments, not at how many each has or what they say, so
# a second order would get the first one's program and stop ("Runtime args size mismatch"). Compare in two processes, or with two copies
# of the kernel's file.
CORE_ORDER = (56, 4, 75, 83, 66, 77, 84, 93, 48, 0, 32, 41, 22, 5, 20, 17, 37, 27, 43, 69, 3, 86, 42, 16,
              92, 89, 39, 21, 11, 90, 61, 73, 34, 79, 10, 85, 2, 12, 7, 29, 36, 13, 30, 70, 46, 15, 52, 9,
              44, 88, 19, 8, 33, 58, 6, 50, 1, 47, 40, 76, 54, 67, 72, 64, 25, 80, 59, 87, 14, 45, 91, 63,
              31, 57, 35, 94, 24, 49, 28, 51, 78, 55, 18, 95, 23, 68, 65, 62, 26, 81, 74, 71, 60, 38, 82, 53)
HIDDEN_OF = ((11, 0, 7, 15, 8, 2, 6, 14, 10, 1, 5, 13, 9, 3, 4, 12),
             (13, 3, 12, 14, 9, 2, 15, 7, 8, 1, 11, 6, 10, 0, 4, 5),
             (8, 2, 12, 4, 11, 10, 13, 7, 1, 0, 14, 15, 3, 9, 6, 5),
             (12, 8, 3, 6, 0, 1, 5, 15, 2, 11, 13, 7, 10, 14, 9, 4))
PROGRAMS = rust_kept.Programs()


def unsupported(*, banked, rows, k, L, H) -> str | None:
    """What of this form the kernel doesn't have, or None: it has banked weights, up to 12 rows and this model's sizes"""
    if not banked:
        return "interleaved weights"
    if not 1 <= rows <= MAX_ROWS:
        return f"{rows} rows"
    if (k, L) != (K, LT * 32) or H != HIDDEN * QUARTERS * 32:
        return f"k {k}, L {L}, H {H}"
    return None


def ordered(by_row) -> list:
    """The cores of parts 0 to 95. by_row: the cores row by row, which it returns if the grid isn't 11 wide"""
    if len(by_row) != len(CORE_ORDER) or max(int(c.x) for c in by_row) != 10:
        return by_row
    return [by_row[w] for w in CORE_ORDER]


def core_args(kernel, noc, *, rows: int, rank: int = 0, links=(), hidden_of=HIDDEN_OF) -> list:
    """The arguments of the 96 cores: core i has column i % LT of the result and quarter i // LT. noc: these cores on the
    NoC. links: the cores that send the rows to the other card, in the gather form."""
    steps = (rows * K + 31) // 32  # tiles of h that a core sends
    out = []
    for i in range(LT * QUARTERS):
        quarter, column = divmod(i, LT)
        own = None
        if column < HIDDEN:
            # The s-th tile that the core sends goes to tile s * HIDDEN + `of` of h, on all cores of the quarter.
            peers = noc[quarter * LT:][:LT]
            of = hidden_of[quarter][column]
            own = kernel.HiddenColumn(hidden=quarter * HIDDEN + of, to=[(s, 1, s * HIDDEN + of, peers) for s in range(steps)])
        if quarter:
            role = kernel.Role.Helper([(0, 1, quarter - 1, [noc[column]])])
        else:
            link = column * len(links) // LT
            gather = kernel.Gather(first_page=link * rows, ready=links[link]) if links else None
            role = kernel.Role.Owner(first_page=rank * rows, gather=gather)
        out.append(kernel.Args(own=own, column=column, quarter=quarter, role=role))
    return out


def _part(tensors: dict, form: int, clamp: float):
    """The kernel of this form, and `part(args)` with these tensors"""
    k = kernel_of(helper(), SOURCE, ROWS=int(tuple(tensors["latent"].shape)[-2]), FORM=form, CLAMP=struct.unpack("<I", struct.pack("<f", clamp))[0])
    return k, lambda of=None: k.part(tensors, of, ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True))


def program(tensors: dict, cs, form: int, clamp: float):
    """The ProgramDescriptor of the forms TILE and LINES. cs: the cores of parts 0 to 95."""
    mesh, at = tensors["latent"].device(), [(int(c.x), int(c.y)) for c in cs]
    k, part = _part(tensors, form, clamp)

    def cores():
        noc = resid.noc_coords(mesh)
        return (list(zip(at, core_args(k, [noc[c] for c in at], rows=k.constants["ROWS"]))),)

    return PROGRAMS.program(helper(), mesh, (SOURCE, *k.constants.values(), *(x for c in at for x in c)), lambda of=None: [part(of)], cores)


def gather(tensors: dict, cs, clamp: float, links):
    """For line_gather.launch: the form GATHER as a function of the card, its cores and those of the links. cs as in `program`"""
    noc = resid.noc_coords(tensors["latent"].device())
    at, ends = ([(int(c.x), int(c.y)) for c in cores] for cores in (cs, links))
    k, part = _part(tensors, GATHER, clamp)
    args = lambda card: core_args(k, [noc[c] for c in at], rows=k.constants["ROWS"], rank=card, links=[noc[c] for c in ends])  # noqa: E731
    return lambda card: part(list(zip(at, args(card)))), at, ends
