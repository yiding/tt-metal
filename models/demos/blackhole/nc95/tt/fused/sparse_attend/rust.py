# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The program of kernels/attend.rs (safe Rust): one for any number of calls and rows, which are run-time arguments."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
ATTEND = os.path.join(KERNELS, "attend.rs")
CALLS = 4  # as in attend.rs, all of them
TEAM, TEAMS, HEADS = 16, 6, 8


def _calls(tensors, rows):
    if not (1 <= len(tensors) == len(rows) <= CALLS and min(rows) >= 1 and sum(rows) <= 16):
        raise ValueError(f"sparse_attend: calls of {rows} rows with {len(tensors)} tensors")
    rest = CALLS - len(rows)
    return list(tensors) + [None] * rest, [int(r) for r in rows] + [0] * rest


def places(cols: int, rows: int):
    """The cores of the teams: [(x, y)], the 16 of the first team first. Spread over the grid, as all read from the same banks, and the same few
    links would be on the ways of neighbours: every 37th core, which comes to each one if the grid has 110."""
    n = cols * rows
    if n < TEAM * TEAMS or n % 37 == 0:
        raise ValueError(f"sparse_attend: no places for {TEAMS} teams of {TEAM} in a grid of {cols} x {rows}")
    return [(i * 37 % n % cols, i * 37 % n // cols) for i in range(n)]


def _jobs(mesh, cols: int, rows: int):
    at = places(cols, rows)
    noc = [(lambda c: (c.x, c.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))) for x, y in at]
    job, out = kernel_of(helper(), ATTEND).Job, []
    for i, core in enumerate(at):
        team, place = divmod(i, TEAM)
        if team >= TEAMS:
            out.append((core, {"job": None}))
            continue
        peers = [noc[team * TEAM + k] for k in range(TEAM) if k != place]
        out.append((core, {"job": job(team=team, query=(place, peers), sums=(place, peers))}))
    return out


def attend(q, idxs, kvp, out, rows, hq: int):
    """The ProgramDescriptor. idxs: the lists of keys of each call, rows: how many each has, one after the other in q and out."""
    idxs, rows = _calls(idxs, rows)
    if hq != HEADS:
        raise ValueError(f"sparse_attend: {hq} heads, the kernel has {HEADS}")
    mesh = q.device()
    g = mesh.compute_with_storage_grid_size()
    grid = int(g.x), int(g.y)
    compute = ttnn.ComputeConfigDescriptor()
    compute.math_fidelity = ttnn.MathFidelity.HiFi4
    compute.fp32_dest_acc_en = True
    compute.dst_full_sync_en = True
    return small_rust.program(ATTEND, {}, dict(q=q, idxs=idxs, kvp=kvp, out=out), dict(rows=rows), grid, lambda: _jobs(mesh, *grid), mesh, compute)
