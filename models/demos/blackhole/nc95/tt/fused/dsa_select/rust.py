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
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
# How many selections of a call's lanes each path launched (or recorded into a trace) in this process, and why the C++ path
# ran with the switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the ops) or 1")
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


def dealer(positions, cores, *, rows: int, chunks: int, mesh):
    """The part of the program in which the last of `cores` reads the lanes' positions (int32 [1] of each one's first row),
    deals out the others, and tells them (kernels/dealer.rs)."""
    rust, n = helper(), len(cores) - 1
    k = rust.kernel(os.path.join(KDIR, "dealer.rs"), LANES=len(positions), ROWS=rows, CORES=n, CHUNKS=chunks)
    to = [(c.x, c.y) for c in map(mesh.worker_core_from_logical_core, cores[:-1])]
    rects = [(*a, *b, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)) for a, b in rust.safe_program.rectangles(to)]
    return k.part(lane_tensors("p", positions), [((cores[-1].x, cores[-1].y), k.Args(to=(to, rects)))])


def lane_tensors(name: str, tensors) -> dict:
    """a kernel's tensors NAME0 to NAME3, None for lanes that aren't there"""
    return {f"{name}{l}": tensors[l] if l < len(tensors) else None for l in range(deal.LANES)}


def unsupported(*, lanes: int, rows: int, width: int, paged: bool, block_rows: int, cores: int) -> str | None:
    """Why this form takes the C++ path, or None. width: positions that the score tensor has room for. cores: all, with the
    dealer"""
    if not paged:
        return "no page table"
    if block_rows != deal.K:
        return f"pages of {block_rows} rows"
    if width % deal.K or not deal.K <= width <= 4 * deal.BLOCK * deal.K:
        return f"{width} positions"
    if not 1 <= lanes <= deal.LANES:
        return f"{lanes} lanes"
    if lanes * rows << deal.bits(deal.blocks_of(width // deal.K)) > cores - 1:  # a core for each block of each row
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
