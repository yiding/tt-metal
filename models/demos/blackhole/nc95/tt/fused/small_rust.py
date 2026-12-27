# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The switch for the small data-movement kernels in safe Rust: NC95_SMALL_RUST, 0 (default, the C++ kernels), 1 (all that there are) or
a list of PARTS. Each part's kernel takes the place of its C++ kernels alone, with the same bytes in the tensors.

It needs tt-metal's Rust toolchain, round 6 of its library or later: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

SWITCH = "NC95_SMALL_RUST"
# attend: sparse_attend's q_rows and o_rows with their _lanes. kv: kv_write's rows and rows_rm, the rows of a step. slots: xcache's
# copies of experts; decided when the copier gets its tensors (SlotCopier.know), so the switch has to stay the same from then on
# prompt: kv_write's chunk_rows, tile_rows and keep_front, the rows of a prompt. pick: row_pick
# commit: gdp_commit. prefix: kv_rows, for the prefix cache. layout: xlayout's relayout, when the experts are loaded
PARTS = ("attend", "kv", "slots", "prompt", "pick", "commit", "prefix", "layout")
# How many calls of each part each path launched (or recorded into a trace) in this process, and why the C++ path ran with the switch
# on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in PARTS}


def wanted() -> tuple:
    v = os.environ.get(SWITCH, "0")
    if v in ("0", "1"):
        return PARTS if v == "1" else ()
    names = tuple(v.split(","))
    if set(names) - set(PARTS):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernels), 1, or a list of {', '.join(PARTS)}")
    return names


def select(part: str, why: str | None = None) -> bool:
    """Whether this call of the part runs the Rust kernel; counts it in RAN. why: what the form has that the kernel doesn't."""
    ran, on = RAN[part], part in wanted()
    if on and not why:
        ran["rust"] += 1
        return True
    ran["cpp"] += 1
    if on:
        ran["cpp_because"][why] = ran["cpp_because"].get(why, 0) + 1
    return False


def helper():
    """The module ttnn_rust of the toolchain. Imported only here, so with the switch off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError(f"{SWITCH} needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust kernels (a folder with "
                           f"bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"{SWITCH} needs the toolchain's Python module ttnn_rust: put {root}/python into PYTHONPATH ({e})") from e
    return ttnn_rust


def program(source, constants: dict, tensors: dict, shared: dict | None, cores, args, mesh):
    """The ProgramDescriptor of one kernel on several cores. args(): [((x, y), the core's arguments)], called only when the program is built;
    cores: all numbers that they follow from, besides the constants. One program is kept for each. The tensors' addresses and numbers of
    pages and `shared` (None if the kernel has none) change from call to call."""
    from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

    rust = helper()
    k = rust.kernel(source, **constants)
    compiled, common = rust.safe_program.tensor_args(k.KERNEL, tensors, shared)  # the library's checks, in each call
    build = lambda: k.program(tensors, args(), shared=shared)  # noqa: E731
    return planned(build, (source, *k.constants.values(), cores, *compiled), [common], mesh)
