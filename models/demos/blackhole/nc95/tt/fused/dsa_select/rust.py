# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The switch of the DSA's selection for all lanes in one program in safe Rust, NC95_DSA_SELECT_RUST: 0 (default) = one
topk_large_indices and one page_rows.translate per lane.

The rows differ from those of the C++ path, but only in which of several equal scores they have and in what order: here
that follows from the positions alone (deal.py), there also from the number of cores."""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused.dsa_select import deal

SWITCH = "NC95_DSA_SELECT_RUST"
# How many selections of a call's lanes each path launched (or recorded into a trace) in this process, and why the C++ path
# ran with the switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the ops) or 1")
    return v == "1"


def unsupported(*, lanes: int, rows: int, width: int, paged: bool, block_rows: int, cores: int) -> str | None:
    """Why this form takes the C++ path, or None. width: positions that the score tensor has room for"""
    if not paged:
        return "no page table"
    if block_rows != deal.K:
        return f"pages of {block_rows} rows"
    if width % deal.K or not deal.K <= width <= 4 * deal.BLOCK * deal.K:
        return f"{width} positions"
    if not 1 <= lanes <= deal.LANES:
        return f"{lanes} lanes"
    if lanes * rows << deal.bits(deal.blocks_of(width // deal.K)) > cores:  # a core for each block of each row
        return f"{lanes} x {rows} rows on {cores} cores"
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
