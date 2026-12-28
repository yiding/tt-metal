# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the small data-movement kernels in safe Rust share: one kernel on several cores, one kept program (`program`).

Three of them have a C++ kernel beside them, which is the default, as Rust brought nothing there or isn't decided: PARTS. NC95_SMALL_RUST
is their switch: 0 (default, C++), 1 (all three) or a list of them, with the same bytes in the tensors. All others are in Rust only.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SWITCH = "NC95_SMALL_RUST"
# slots: xcache's copies of experts; decided when the copier gets its tensors (SlotCopier.know), so the switch has to stay the same from
# then on. tile_rows, keep_front: kv_write's, the rows of a prompt
PARTS = ("slots", "tile_rows", "keep_front")

PLANS = fp.MeshCache()  # for each key a list of programs that the library keeps (ttnn_rust.kept)
PLANS_MAX = 256


def wanted() -> tuple:
    v = os.environ.get(SWITCH) or "0"
    if v in ("0", "1"):
        return PARTS if v == "1" else ()
    names = tuple(v.split(","))
    if set(names) - set(PARTS):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernels), 1, or a list of {', '.join(PARTS)}")
    return names


def select(part: str) -> bool:
    """Whether calls of the part run the Rust kernel"""
    if part not in PARTS:
        raise ValueError(f"{part} is not one of {', '.join(PARTS)}, which {SWITCH} is for")
    return part in wanted()


def program(source, constants: dict, tensors: dict, shared: dict | None, cores, args, mesh):
    """The ProgramDescriptor of one kernel on several cores. args(): [((x, y), the core's arguments)], called only when the program is built;
    cores: all numbers that they follow from, besides the constants. One program is kept for each, and for each layout of the tensors. Their
    addresses and numbers of pages and `shared` (None if the kernel has none) change from call to call. Don't keep what this returns after
    the launch: the library changes it for the next one. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off, or check (each call's
    program is compared with a new one)."""
    rust = helper()
    k, mode = rust.kernel(source, **constants), fp.plans_mode()
    part = lambda args: [k.part(tensors, args, shared=shared)]  # noqa: E731
    if mode == "off":
        return rust.fused(part(args()))
    # Which tensors aren't there belongs to the key: the library's short way only takes a call with the same ones as the kept program's first
    there = tuple(t is not None for t in tensors.values())
    key, same, desc = (source, *k.constants.values(), cores, there), dict(cores=cores), None
    plans = PLANS.get(mesh, *key)
    if plans is None:
        if len(PLANS) >= PLANS_MAX:
            PLANS.clear()
        plans = PLANS.put(mesh, [], *key)
    for plan in plans:  # nearly always one: another only if a tensor has another layout, which `renew` refuses
        try:
            desc = plan.renew(part(None), sizes=same)
            break
        except ValueError:
            pass
    if desc is None:
        plans.append(rust.kept(part(args()), sizes=same))
        desc = plans[-1].program
    if mode == "check":
        new = rust.fused(part(args()))
        if (new.custom_program_hash, fp.describe(new)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"the kept program is not the one that a new build gives: {os.path.basename(source)}, {cores}, {shared}")
    return desc
