# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The GDP step's kernel in safe Rust (kernels/step.rs), for gdp_step.run with NC95_GDP_STEP_RUST=1.

Same tensors and cores as the C++ kernels. The recurrence is another order of the same sums (kernels/stages.rs), so the
results are not bit-identical; tools/gdp_rust_check.py compares both with float64.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "step.rs")
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}


def enabled() -> bool:
    v = os.environ.get("NC95_GDP_STEP_RUST", "0")
    if v not in ("0", "1"):
        raise ValueError(f"NC95_GDP_STEP_RUST={v!r}: 0 (default, the C++ kernels) or 1")
    return v == "1"


def helper():
    """The module ttnn_rust of the toolchain. Imported only here, so with the switch off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError("NC95_GDP_STEP_RUST=1 needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust "
                           f"kernels (a folder with bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"NC95_GDP_STEP_RUST=1 needs the toolchain's Python module ttnn_rust: put {root}/python into "
                           f"PYTHONPATH ({e})") from e
    return ttnn_rust


def unsupported(*, dvs: int, split: bool, win_pad_zero: bool) -> str | None:
    """Why this form takes the C++ path, or None. The kernel has the served form only: two cores per head that share
    q and k, and none of the C++ kernels' check builds."""
    if dvs != 2:
        return f"dvs {dvs}"
    if not split:
        return "NC95_GDP_QKW=none"
    if not win_pad_zero:
        return "WIN_PAD_ZERO off"
    for name in ("NC95_GDP_SPLIT_MASK", "NC95_GDP_DEBUG", "NC95_GDP_ZONES", "NC95_GDP_READ_ZONES",
                 "NC95_GDP_POISON_GALL", "NC95_GDP_LEAK_TEST"):
        if os.environ.get(name, "0") not in ("", "0"):
            return name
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


def constants(*, rows: int, lanes: int, heads: int, logits: int, verify: bool, fold: bool, shard: bool) -> dict:
    return dict(ROWS=rows, LANES=lanes, HEADS=heads, LOGITS=logits, VERIFY=int(verify), FOLD=int(fold), SHARD=int(shard))


def core_args(kernel, at, *, lanes: int, heads: int, rows: int, words, lane: int) -> list:
    """[(slot, arguments)] of a lane's cores. at(lane, head, half): the core on the NoC. Slots: as gdp_step's cores."""
    out = []
    for h in range(heads):
        both = [at(lane, h, 0), at(lane, h, 1)]
        for d in range(2):
            if lanes == 1:
                role = kernel.Role.Alone()
            elif lane == 0:
                role = kernel.Role.First()
            else:
                role = kernel.Role.Other([(0, 1, lane - 1, [at(0, h, d)])])
            out.append(((lane * heads + h) * 2 + d,
                        kernel.Args(head=h, half=d, row0=lane * rows, lane=words[lane],
                                    halves=[(0, 4, 4 * d, both)], gated=[(0, 1, d, both)], role=role)))
    return out


class Plan:
    """A program that was built once. Only its tensors' addresses and numbers of pages change from call to call, and they
    are only in the common run-time arguments, a pair for each tensor: the same list for a lane's three kernels, which are
    next to each other. What the library checks when it builds a program (links, arguments) depends on nothing else, so
    it doesn't have to be done again."""

    def __init__(self, desc, addresses):
        self.kernels, self.cbs, self.semaphores = list(desc.kernels), desc.cbs, desc.semaphores
        self.hash = desc.custom_program_hash
        assert len(self.kernels) == 3 * len(addresses), (len(self.kernels), len(addresses))
        for i, k in enumerate(self.kernels):
            assert list(k.common_runtime_args) == addresses[i // 3], (i, list(k.common_runtime_args), addresses[i // 3])

    def descriptor(self, addresses):
        for i, k in enumerate(self.kernels):
            k.common_runtime_args = addresses[i // 3]
        # A copy: what generic_op keeps doesn't change with the next call.
        desc = ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=self.cbs)
        desc.custom_program_hash = self.hash
        return desc


PLANS = fp.MeshCache()
PLANS_MAX = 256


def planned(build, key, addresses, mesh):
    """build()'s program for these addresses (one list per lane), from the plan under `key`, which has to hold all else
    that the program depends on. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off, or check (each call's
    program is compared with a new one)."""
    mode = fp.plans_mode()
    if mode == "off":
        return build()
    plan = PLANS.get(mesh, *key)
    if plan is None:
        if len(PLANS) >= PLANS_MAX:
            PLANS.clear()
        plan = PLANS.put(mesh, Plan(build(), addresses), *key)
    desc = plan.descriptor(addresses)
    if mode == "check":
        new = build()
        if (new.custom_program_hash, fp.describe(new)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"gdp_step's planned program is not the one that a new build gives: {key[:3]}")
    return desc


def program(P, db, wins, taps, gc, o_norm, Ss, *, heads: int, rows: int, snaps, hists, out, shard, fold, verify: bool,
            cores, mesh):
    """The ProgramDescriptor: one part per lane, as the lanes have other tensors for their states."""
    rust = helper()
    B = len(wins)
    kernel = rust.kernel(SOURCE, **constants(rows=rows, lanes=B, heads=heads, logits=int(tuple(db.padded_shape)[-1]) // 32,
                                             verify=verify, fold=fold is not None, shard=shard is not None))

    def at(lane, h, d):
        c = mesh.worker_core_from_logical_core(cores[(lane * heads + h) * 2 + d])
        return (c.x, c.y)

    words = [int(w) for w in fold[1]] if fold is not None else [0] * B
    tensors = [dict(projected=P, window=wins[lane], **{f"tap{i}": t for i, t in enumerate(taps)}, logits=db,
                    constants=gc, weight=o_norm, state=Ss[lane], states=snaps[lane], history=hists[lane],
                    accepted=fold[0] if fold is not None else None, out=out, shard=shard if shard is not None else out)
               for lane in range(B)]

    def build():
        return rust.fused([kernel.part(
            tensors[lane],
            [((cores[i].x, cores[i].y), a) for i, a in core_args(kernel, at, lanes=B, heads=heads, rows=rows, words=words, lane=lane)],
            compute=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True),
            defines=[("INP_FLOAT32", "1")]) for lane in range(B)])

    # The library's checks of the tensors, in each call, and all that the program takes from them: the compile-time
    # arguments (page sizes, layouts, places) and the addresses with the numbers of pages. The cores follow from
    # the lanes, the heads and the mesh.
    args = [rust.safe_program.tensor_args(kernel.KERNEL, t) for t in tensors]
    key = (SOURCE, *kernel.constants.values(), *words, *(w for compile_time, _ in args for w in compile_time))
    return planned(build, key, [addresses for _, addresses in args], mesh)

