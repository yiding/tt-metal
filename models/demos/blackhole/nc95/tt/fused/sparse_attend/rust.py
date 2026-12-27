# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_attend's q_rows and o_rows in safe Rust (kernels/q_rows.rs, o_rows.rs), with `attend` in NC95_SMALL_RUST (small_rust.py): the same
bytes. One program each for one stream and for several, and for any number of rows: those of the calls are run-time arguments.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import small_rust

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
Q_ROWS, O_ROWS = (os.path.join(KERNELS, f"{n}.rs") for n in ("q_rows", "o_rows"))
CALLS = 4  # the kernels' lists


def _calls(tensors, rows):
    if not (1 <= len(tensors) == len(rows) <= CALLS and min(rows) >= 1 and sum(rows) <= 16):
        raise ValueError(f"sparse_attend: calls of {rows} rows with {len(tensors)} tensors")
    rest = CALLS - len(rows)
    return list(tensors) + [None] * rest, [int(r) for r in rows] + [0] * rest


def _args(hq: int):
    return lambda: [((h, 0), {"head": h}) for h in range(hq)]


def q_rows(q, outs, rows, hq: int):
    """The ProgramDescriptor. outs: one query of sparse_sdpa for each call, rows: how many each has, one after the other in q."""
    outs, rows = _calls(outs, rows)
    return small_rust.program(Q_ROWS, {}, dict(q=q, outs=outs), dict(heads=hq, rows=rows), hq, _args(hq), q.device())


def o_rows(os_, out, rows, hq: int):
    """The ProgramDescriptor. os_: the output of each call, rows: how many each has, one after the other in out."""
    os_, rows = _calls(os_, rows)
    return small_rust.program(O_ROWS, {}, dict(os=os_, out=out), dict(rows=rows), hq, _args(hq), out.device())
