# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""xlayout's relayout in safe Rust (kernels/relayout.rs), with `layout` in NC95_SMALL_RUST (small_rust.py): the same bytes."""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import small_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "relayout.rs")


def program(w, out, lay, ranges):
    """ranges: [(CoreWork, its first unit, the one behind its last)]"""
    k = small_rust.helper().kernel(KERNEL, KT=lay.KT, NT=lay.NT, BW=lay.BW, KS=lay.KS, ORDER=lay.order)
    return k.program(dict(weights=w, banked=out), [((c.core.x, c.core.y), {"first": a, "end": b}) for c, a, b in ranges])
