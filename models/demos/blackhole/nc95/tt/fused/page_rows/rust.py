# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""page_rows.translate in safe Rust, with NC95_PAGE_ROWS_RUST=1 (default 0: the C++ kernel), with the same results.

One program for all calls: the rows are those of the tensors, and the lane, the output's first row and the size of a block are
numbers that all cores share. Only the length of a lane's page table, one in a process, is compiled in. All cores of the grid have it, a
call with few rows leaves most of them without work.

It needs tt-metal's Rust toolchain, f57164a or later: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import rust_kept

SWITCH = "NC95_PAGE_ROWS_RUST"
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "translate.rs")
K = 2048  # kernels/translate.rs: ids of a row
TABLE = 256  # the longest page table of a lane, 524,288 rows: it is in the cores' own memory, 1 KB of about 5
# How many calls each path launched (or recorded into a trace) in this process, and why the C++ path ran with the switch on: a
# job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}
PROGRAMS = rust_kept.Programs()  # one for each length of the page table and number of cores
STATS = PROGRAMS.stats


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernel) or 1")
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


def unsupported(*, k: int, width: int) -> str | None:
    """Why this form takes the C++ path, or None. k: ids of a row, width: blocks in a lane's page table"""
    if k != K:
        return f"rows of {k} ids"
    if width > TABLE:
        return f"{width} blocks"
    return None


def select(**form) -> bool:
    """Whether this call runs the Rust kernel; counts it in RAN."""
    if not enabled():
        RAN["cpp"] += 1
        return False
    why = unsupported(**form)
    if why:
        RAN["cpp"] += 1
        RAN["cpp_because"][why] = RAN["cpp_because"].get(why, 0) + 1
        return False
    RAN["rust"] += 1
    return True


def program(idx, pv, out, out_row0: int, cores: int | None = None):
    """The ProgramDescriptor. cores: fewer than all, for tests"""
    from models.demos.blackhole.nc95.tt import fused as F

    rust, mesh = helper(), idx.device()
    grid = mesh.compute_with_storage_grid_size()
    n = min(cores or int(grid.x) * int(grid.y), int(grid.x) * int(grid.y))
    k = rust.kernel(KERNEL, TABLE=pv.width)
    shared = dict(cores=n, lane=int(pv.lane), shift=int(pv.lbs), first=int(out_row0))
    parts = lambda of=None: [k.part(dict(ids=idx, table=pv.table, out=out), of, shared=shared)]  # noqa: E731
    of_cores = lambda: ([((int(w.core.x), int(w.core.y)), k.Args(core=w.index)) for w in F.grid_cores(mesh, n)],)  # noqa: E731
    return PROGRAMS.program(rust, mesh, (KERNEL, n, *k.constants.values()), parts, of_cores)
