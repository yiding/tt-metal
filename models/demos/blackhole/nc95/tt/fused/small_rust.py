# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the small data-movement kernels in safe Rust share: one kernel on several cores, one kept program (`program`).

One of them has a C++ kernel beside it, which is the default, as it isn't decided yet: keep_front (kv_write), the first rows of a prompt's
part. NC95_SMALL_RUST is its switch: 0 (default, C++) or 1, with the same bytes in the tensors. All others are in Rust only.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SWITCH = "NC95_SMALL_RUST"

PLANS = fp.MeshCache()  # for each key a list of programs that the library keeps (ttnn_rust.kept)
PLANS_MAX = 256


def keep_front() -> bool:
    """Whether kv_write.keep_front runs the Rust kernel"""
    v = os.environ.get(SWITCH) or "0"
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, keep_front in C++) or 1 (in Rust)")
    return v == "1"


def program(source, constants: dict, tensors: dict, shared: dict | None, cores, args, mesh):
    """The ProgramDescriptor of one kernel on several cores. args(): [((x, y), the core's arguments)], called only when the program is built;
    cores: all numbers that they follow from, besides the constants. One program is kept for each, and for each layout of the tensors. Their
    addresses and numbers of pages and `shared` (None if the kernel has none) change from call to call. Don't keep what this returns after
    the launch: the library changes it for the next one. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off, or check (each call's
    program is compared with a new one)."""
    rust = helper()
    k, mode = kernel_of(rust, source, **constants), fp.plans_mode()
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
