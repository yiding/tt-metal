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
# Which core has which part, in place of CORE_ORDER in __init__.py, which was searched for the C++ kernels' parts: there hidden
# pair p is on part p, here on part p // 16 * 24 + p % 16 (core_args). With the C++ table this kernel's w1 reads load the busiest NoC 0
# link as much as cores in plain rows would. Part i is on worker CORE_ORDER[i], row by row, 11 a row; the same 96 cores, so the
# link cores and all else stay, and any order gives the same bits. By the link model (tools/xidx_order_search.py --parts rust, 100
# seeds, 94 taken), the busiest link in us: w1 3.20 against 3.84 per expert, w2 2.56 with both, the exchange 17.2 against 18.8 per call.
# On the cards 4 / 9 / 12 / 11 us shorter per call at 1 / 2 / 3 / 4 streams (note "2026-12-27 - nc95 experts_idx hold").
# Whoever changes core_args has to search again; tests/test_xidx_order_no_device.py says so.
# 1: default since 12-27, this table: 0.10 / 0.29 / 0.39 / 0.36 ms per step shorter at 1 / 2 / 3 / 4 streams, the same tokens, hits and
# misses; 0: the way back, __init__.py's order, as before. C++ calls keep theirs.
# One order per process: ttnn's program cache looks at which cores have arguments, not at how many each has or what they say, so
# a second order would get the first one's program and stop ("Runtime args size mismatch"). So it is read once, at
# import; don't set it while programs exist, and compare orders in two processes.
ORDER_SWITCH = "NC95_XIDX_RUST_ORDER"
if os.environ.get(ORDER_SWITCH, "1") not in ("0", "1"):
    raise ValueError(f"{ORDER_SWITCH}={os.environ[ORDER_SWITCH]!r}: 0 (the order of the C++ kernels' parts) or 1 (default)")
ORDER = int(os.environ.get(ORDER_SWITCH, "1"))
CORE_ORDER = (36, 74, 24, 75, 23, 65, 66, 83, 16, 41, 58, 9, 0, 43, 3, 61, 70, 31, 49, 29, 27, 10, 46, 54,
              81, 59, 18, 38, 22, 13, 20, 17, 11, 91, 28, 51, 34, 71, 64, 72, 2, 32, 69, 26, 57, 52, 15, 30,
              33, 35, 21, 95, 68, 78, 7, 4, 79, 89, 42, 94, 12, 77, 87, 85, 25, 82, 5, 86, 14, 19, 67, 6,
              55, 48, 8, 53, 56, 47, 39, 93, 44, 45, 40, 50, 1, 88, 76, 84, 92, 73, 37, 60, 90, 63, 80, 62)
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


def ordered(by_row, served) -> list:
    """The cores of parts 0 to 95. by_row: the cores row by row; served: in the order that the C++ kernels would have."""
    if not ORDER or len(by_row) != len(CORE_ORDER) or max(int(c.x) for c in by_row) != 10:
        return served
    return [by_row[w] for w in CORE_ORDER]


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
