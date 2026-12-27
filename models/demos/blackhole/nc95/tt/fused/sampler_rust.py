# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The switch for the sampler's kernels in safe Rust: NC95_SAMPLER_RUST, 0 (default, the C++ kernels), 1 (all that there are) or a
list of PARTS. Each part's kernel takes the place of its C++ kernels alone, with the same bits.

It needs tt-metal's Rust toolchain, f57164a or later: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

SWITCH = "NC95_SAMPLER_RUST"
PARTS = ("argmax",)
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
    ran = RAN[part]
    if part in wanted() and not why:
        ran["rust"] += 1
        return True
    ran["cpp"] += 1
    if part in wanted():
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
