# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""kv_rows' program (kernels/copy_rows.rs, safe Rust): one for all launches. The caches are two lists of PAIRS tensors, and a job has the
numbers of its source and target there."""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "copy_rows.rs")
PAIRS = 24
JOBS = 40


def pairs_of(jobs) -> list:
    """The caches of these jobs, each once"""
    found = {}
    for j in jobs:
        for p in (j.src, j.dst):
            found.setdefault((p.kv.buffer_address(), p.ik.buffer_address()), p)
    return list(found.values())


def unsupported(jobs) -> str | None:
    """What the kernel can't do of these jobs, or None"""
    n = len(pairs_of(jobs))
    return f"{n} caches" if n > PAIRS else None


def program(jobs, cores: int, coords, group: int):
    """coords(cores): where the cores are"""
    refuse("kv_rows", unsupported(jobs))
    pairs = pairs_of(jobs)
    number = {(p.kv.buffer_address(), p.ik.buffer_address()): i for i, p in enumerate(pairs)}
    at = lambda p: number[p.kv.buffer_address(), p.ik.buffer_address()]  # noqa: E731
    words = [[at(j.src) | at(j.dst) << 16, int(j.src_row) // group, int(j.dst_row) // group, int(j.rows) // group] for j in jobs]
    rest = [None] * (PAIRS - len(pairs))
    tensors = dict(packed=[p.kv for p in pairs] + rest, keys=[p.ik for p in pairs] + rest)
    shared = dict(cores=cores, count=len(jobs), jobs=words + [[0] * 4] * (JOBS - len(jobs)))
    constants = dict(WIDTH=int(tuple(pairs[0].kv.shape)[-1]), PAIRS=PAIRS)
    args = lambda: [((c.x, c.y), {"core": i}) for i, c in enumerate(coords(cores))]  # noqa: E731
    return small_rust.program(KERNEL, constants, tensors, shared, cores, args, pairs[0].kv.device())
