# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_commit in safe Rust (kernels/commit.rs), with `commit` in NC95_SMALL_RUST (small_rust.py): the same bytes. One program for each number
of states, for both forms, a row that the host knows and one that a tensor has."""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import resid, small_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "commit.rs")
MOST = 36  # states: their addresses and rows are common arguments, of which a program can't have more than about 340
CORES = 2  # of a state, as in the kernel


def program(states, rows, abuf):
    n, mesh = len(states), states[0]["S"].device()
    tensors = dict(snapshots=[s["snap"] for s in states], states=[s["S"] for s in states], histories=[s["hist"] for s in states],
                   windows=[s["win"] for s in states], accepted=abuf)
    args = lambda: [((c.x, c.y), {"state": i // CORES, "half": i % CORES}) for i, c in enumerate(resid.cores_for(mesh, CORES * n))]  # noqa: E731
    form = (n, abuf is not None)  # one program for both, but the library is slower where a tensor comes and goes
    return small_rust.program(KERNEL, dict(STATES=n), tensors, dict(told=abuf is not None, row=[int(a) for a in rows]), form, args, mesh)
