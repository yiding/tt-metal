# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The program of xlayout's relayout (kernels/relayout.rs, safe Rust)."""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import small_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "relayout.rs")


def program(w, out, lay, work, per: int, total: int):
    """per: units of a core, total: of all"""
    constants = dict(KT=lay.KT, NT=lay.NT, BW=lay.BW, KS=lay.KS, ORDER=lay.order, WEIGHT_BITS=lay.bits)
    args = lambda: [((c.core.x, c.core.y), {"first": min(c.index * per, total), "end": min((c.index + 1) * per, total)}) for c in work]  # noqa: E731
    return small_rust.program(KERNEL, constants, dict(weights=w, banked=out), None, (len(work), total), args, w.device())
