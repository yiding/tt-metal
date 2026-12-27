# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""row_pick in safe Rust (kernels/pick.rs), with `pick` in NC95_SMALL_RUST (small_rust.py): the same bytes. As in C++ one program for each
width and format, for any row."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import small_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "pick.rs")


def program(x, out, row: int, work):
    constants = dict(BYTES={ttnn.bfloat16: 2, ttnn.float32: 4}[x.dtype])
    args = lambda: [((w.core.x, w.core.y), {"core": w.index}) for w in work]  # noqa: E731
    return small_rust.program(KERNEL, constants, dict(x=x, out=out), dict(cores=len(work), row=int(row)), len(work), args, x.device())
