# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The indexed experts with their kernels in safe Rust (kernels/experts_idx.rs; its header has the design), for
experts_idx.run with NC95_XIDX_RUST=1. The same tensors, cores and bits as the C++ program.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SWITCH = "NC95_XIDX_RUST"
SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "experts_idx.rs")
# What the kernel is written for: experts per row, tiles of a latent, hidden tiles, quarters, hidden columns of a core.
K, LT, HT, QUARTERS, COLUMNS = 10, 24, 128, 4, 2
PAIRS = HT // QUARTERS // COLUMNS  # the cores of a quarter that have hidden columns: the first ones
MAX_ROWS = 12
AHEAD = (4, 2)  # units of w1 and w2 that the buffers hold
TILE, LINES, GATHER = 0, 1, 2  # the kernel's FORM
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernels) or 1")
    return v == "1"


def helper():
    """The module ttnn_rust of the toolchain. Imported only here, so with the switch off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError(f"{SWITCH}=1 needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust kernels (a folder "
                           f"with bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"{SWITCH}=1 needs the toolchain's Python module ttnn_rust: put {root}/python into PYTHONPATH ({e})") from e
    return ttnn_rust


def unsupported(*, banked, rows, k, L, H, quarters, columns, fidelity, dedup, sweep, lat_early, ahead, zones) -> str | None:
    """Why this form takes the C++ path, or None. The kernel has the served forms: banked weights, up to 12 rows, and the
    order of the reads that is the default. The measuring builds and older orders stay with C++."""
    if not banked:
        return "interleaved weights"
    if not 1 <= rows <= MAX_ROWS:
        return f"{rows} rows"
    if (k, L, H) != (K, LT * 32, HT * 32):
        return f"k {k}, L {L}, H {H}"
    if (quarters, columns) != (QUARTERS, COLUMNS):
        return f"{quarters} quarters, {columns} columns"
    if fidelity != "HiFi3":
        return f"fidelity {fidelity}"
    if not dedup:
        return "dedup 0"
    if not sweep:
        return "sweep 0"
    if not lat_early:
        return "lat_early 0"
    if ahead != AHEAD:
        return f"{ahead} units ahead"
    if zones:
        return "NC95_XIDX_ZONES"
    return None


def select(rust: bool | None = None, **form) -> bool:
    """Whether this call runs the Rust kernels; counts it in RAN. rust: instead of the switch, for checks."""
    if not (enabled() if rust is None else rust):
        RAN["cpp"] += 1
        return False
    why = unsupported(**form)
    if why:
        RAN["cpp"] += 1
        RAN["cpp_because"][why] = RAN["cpp_because"].get(why, 0) + 1
        return False
    RAN["rust"] += 1
    return True


def core_args(kernel, noc, *, rows: int, rank: int = 0, links=()) -> list:
    """The arguments of the 96 cores: core i has column i % LT of the result and quarter i // LT. noc: these cores on the
    NoC. links: the cores that send the rows to the other card, in the gather form."""
    tiles = (rows * K + 31) // 32
    out = []
    for i in range(LT * QUARTERS):
        quarter, column = divmod(i, LT)
        columns = None
        if column < PAIRS:
            # The s-th tile that the core sends goes to tile s * PAIRS + column of h, on all cores of the quarter.
            peers = noc[quarter * LT:][:LT]
            columns = kernel.Columns(pair=quarter * PAIRS + column, to=[(s, 1, s * PAIRS + column, peers) for s in range(COLUMNS * tiles)])
        if quarter:
            role = kernel.Role.Helper([(0, 1, quarter - 1, [noc[column]])])
        else:
            link = column * len(links) // LT
            gather = kernel.Gather(first_page=link * rows, ready=links[link]) if links else None
            role = kernel.Role.Owner(first_page=rank * rows, gather=gather)
        out.append(kernel.Args(columns=columns, column=column, quarter=quarter, role=role))
    return out


def program(tensors: dict, cs, form: int, clamp: float, *, rank: int = 0, links=(), ready_sem=None):
    """The ProgramDescriptor. cs: the cores of parts 0 to 95. rank, links and ready_sem: of the gather form (line_gather)."""
    from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

    mesh = tensors["latent"].device()
    rows = int(tuple(tensors["latent"].shape)[-2])
    k = helper().kernel(SOURCE, ROWS=rows, FORM=form, CLAMP=struct.unpack("<I", struct.pack("<f", clamp))[0])
    at = [(int(c.x), int(c.y)) for c in cs]
    ends = [(int(c.x), int(c.y)) for c in links]

    def build():
        noc = resid.noc_coords(mesh)
        args = core_args(k, [tuple(noc[c][:2]) for c in at], rows=rows, rank=rank, links=[tuple(noc[c][:2]) for c in ends])
        compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True)
        return k.program(tensors, list(zip(at, args)), compute, semaphores={ready_sem: at + ends} if ends else {})

    # The library's checks of the tensors, in each call, and all that the program takes from them.
    compile_time, addresses = helper().safe_program.tensor_args(k.KERNEL, tensors)
    key = (SOURCE, *k.constants.values(), rank, *(x for c in at + ends for x in c), *compile_time)
    return planned(build, key, [addresses], mesh)
