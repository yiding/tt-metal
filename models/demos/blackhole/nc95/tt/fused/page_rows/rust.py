# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""page_rows.translate in safe Rust, with NC95_PAGE_ROWS_RUST=1 (default 0: the C++ kernel), with the same results.

One program for all calls: the rows are those of the tensors, and the lane, the output's first row and the size of a block are
run-time arguments. Only the length of a lane's page table, one in a process, is compiled in. All cores of the grid have it, a
call with few rows leaves most of them without work.

It needs tt-metal's Rust toolchain, f57164a or later: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SWITCH = "NC95_PAGE_ROWS_RUST"
KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "translate.rs")
K = 2048  # kernels/translate.rs: ids of a row
TABLE = 256  # the longest page table of a lane, 524,288 rows: it is in the cores' own memory, 1 KB of about 5
# How many calls each path launched (or recorded into a trace) in this process, and why the C++ path ran with the switch on: a
# job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}
PLANS = fp.MeshCache()  # one for each length of the page table and number of cores
STATS = {"built": 0, "used_again": 0, "checked": 0}


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernel) or 1")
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


def unsupported(*, k: int, width: int) -> str | None:
    """Why this form takes the C++ path, or None. k: ids of a row, width: blocks in a lane's page table"""
    if k != K:
        return f"rows of {k} ids"
    if width > TABLE:
        return f"{width} blocks"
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


class Plan:
    """A program that was built once. A later call writes its tensors (the common arguments of all kernels) and its numbers (the
    last arguments of each core, the same for all cores)."""

    def __init__(self, desc, common, numbers, cores):
        self.kernels, self.cbs, self.semaphores = list(desc.kernels), desc.cbs, desc.semaphores
        self.hash, self.numbers = desc.custom_program_hash, list(numbers)
        views = [k.runtime_args for k in self.kernels]
        self.words = [view[x][y] for view in views for x, y in cores]
        if len(self.kernels) != 3 or any(list(k.common_runtime_args) != common for k in self.kernels):
            raise RuntimeError("the kernels' common arguments aren't those of tensor_args")
        if any(list(w)[-len(numbers):] != self.numbers for w in self.words):
            raise RuntimeError("the call's numbers aren't the last arguments")

    def descriptor(self, common, numbers):
        for k in self.kernels:
            k.common_runtime_args = common
        changed = [i for i, x in enumerate(numbers) if x != self.numbers[i]]
        for i in changed:
            self.numbers[i] = None  # if a store fails, the words are not known: write them all next time
            for w in self.words:
                w[i - len(numbers)] = numbers[i]
            self.numbers[i] = numbers[i]
        # A copy: what generic_op keeps doesn't change with the next call.
        desc = ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=self.cbs)
        desc.custom_program_hash = self.hash
        return desc


def program(idx, pv, out, out_row0: int, cores: int | None = None):
    """The ProgramDescriptor. cores: fewer than all, for tests. The program is kept, and each call writes all tensors and numbers
    anew, so none of them is part of what it is kept under. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off, or
    check (each call's program is compared with a new one)."""
    from models.demos.blackhole.nc95.tt import fused as F

    rust, mesh, source = helper(), idx.device(), KERNEL
    grid = mesh.compute_with_storage_grid_size()
    at = [(int(w.core.x), int(w.core.y)) for w in F.grid_cores(mesh, cores or int(grid.x) * int(grid.y))]
    k = rust.kernel(source, TABLE=pv.width)
    tensors = dict(ids=idx, table=pv.table, out=out)
    numbers = dict(cores=len(at), lane=int(pv.lane), shift=int(pv.lbs), first=int(out_row0))
    if list(k.KERNEL["args"]) != ["core", *numbers]:
        raise RuntimeError(f"{source} has the arguments {list(k.KERNEL['args'])}")
    build = lambda: rust.fused([k.part(tensors, [(c, k.Args(core=i, **numbers)) for i, c in enumerate(at)])])  # noqa: E731
    mode = fp.plans_mode()
    if mode == "off":
        return build()
    compiled, common = rust.safe_program.tensor_args(k.KERNEL, tensors)  # the library's checks of the tensors, in each call
    key, values = (source, *k.constants.values(), *(x for c in at for x in c), *compiled), list(numbers.values())
    plan = PLANS.get(mesh, *key)
    if plan is None:
        plan = PLANS.put(mesh, Plan(build(), common, values, at), *key)
        STATS["built"] += 1
    else:
        STATS["used_again"] += 1
    desc = plan.descriptor(common, values)
    if mode == "check":
        new = build()
        if (new.custom_program_hash, fp.describe(new)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"the kept program of page_rows is not the one that a new build gives: {numbers}")
        STATS["checked"] += 1
    return desc
