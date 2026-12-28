# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""page_rows.translate's program (kernels/translate.rs, safe Rust).

One program for all calls: the rows are those of the tensors, and the lane, the output's first row and the size of a block are
numbers that all cores share. Only the length of a lane's page table, one in a process, is compiled in. All cores of the grid have it, a
call with few rows leaves most of them without work.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "translate.rs")
K = 2048  # kernels/translate.rs: ids of a row
TABLE = 256  # the longest page table of a lane, 524,288 rows: it is in the cores' own memory, 1 KB of about 5
PROGRAMS = rust_kept.Programs()  # one for each length of the page table and number of cores
STATS = PROGRAMS.stats


def unsupported(*, k: int, width: int) -> str | None:
    """What of this form the kernel doesn't have, or None. k: ids of a row, width: blocks in a lane's page table"""
    if k != K:
        return f"rows of {k} ids"
    if width > TABLE:
        return f"{width} blocks"
    return None


def program(idx, pv, out, out_row0: int, cores: int | None = None):
    """The ProgramDescriptor. cores: fewer than all, for tests"""
    from models.demos.blackhole.nc95.tt import fused as F

    rust, mesh = helper(), idx.device()
    grid = mesh.compute_with_storage_grid_size()
    n = min(cores or int(grid.x) * int(grid.y), int(grid.x) * int(grid.y))
    k = kernel_of(rust, KERNEL, TABLE=pv.width)
    shared = dict(cores=n, lane=int(pv.lane), shift=int(pv.lbs), first=int(out_row0))
    parts = lambda of=None: [k.part(dict(ids=idx, table=pv.table, out=out), of, shared=shared)]  # noqa: E731
    of_cores = lambda: ([((int(w.core.x), int(w.core.y)), k.Args(core=w.index)) for w in F.grid_cores(mesh, n)],)  # noqa: E731
    return PROGRAMS.program(rust, mesh, (KERNEL, n, *k.constants.values()), parts, of_cores)
