# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's programs in safe Rust, for routed() with NC95_MOE_GROUPED_RUST (default 0, the server's
dispatch,combine). So far the dispatch (kernels/count.rs, expert.rs and map.rs) and combine.rs, with the C++ kernels' pages,
so that each step can be the one or the other.

One program serves all sizes of a prompt (count.rs: one for each width of the ids): rows, chunks, capacity and rounds are run-time arguments, as are the page counts of
the tensors (toolchain 57d67a1 or later; an older one builds a program for each size), and all programs have the same cores.

A program is kept and used again. What it is kept under comes from the toolchain (`tensor_args`), the kernel's constants and
its cores, never from a size; each use writes all common arguments of its kernels and all numbers of the call.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SWITCH = "NC95_MOE_GROUPED_RUST"
STEPS = ("dispatch", "combine")
# How many calls of each step each path launched (or recorded into a trace) in this process, and why the C++ path ran with
# the switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in STEPS}
PLANS, PLANS_MAX = fp.MeshCache(), 256
STATS = {"built": 0, "used_again": 0, "other_numbers": 0, "checked": 0}
# kernels/pages.rs and map.rs
SLOTS, EXPERTS, LIST, CHUNKS, CHUNK, RUNS, JOBS_PAGE, MOST, CAPACITY = 10, 512, 960, 110, 96, 112, 784, 64, 2048
LATENT = 768  # combine.rs
IDS = {ttnn.uint16: 2, ttnn.uint32: 4}  # bytes of an id; the model's router (ttnn.topk) gives uint32


def wanted() -> tuple:
    """The steps that the switch names: 0 (default) none, 1 all, or a list, as the server's `dispatch,combine`"""
    v = os.environ.get(SWITCH, "0")
    if v in ("0", "1"):
        return STEPS if v == "1" else ()
    names = tuple(v.split(","))
    if set(names) - set(STEPS):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernels), 1, or a list of {', '.join(STEPS)} (the server's: both)")
    return names


def select(step: str, why: str | None) -> bool:
    """Whether this call of the step runs the Rust kernels; counts it in RAN. why: what the form has that they don't."""
    ran = RAN[step]
    if step not in wanted():
        ran["cpp"] += 1
        return False
    if why:
        ran["cpp"] += 1
        ran["cpp_because"][why] = ran["cpp_because"].get(why, 0) + 1
        return False
    ran["rust"] += 1
    return True


def helper():
    """The module ttnn_rust of the toolchain. Imported only here, so with the switch off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError(f"{SWITCH} needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust kernels "
                           f"(a folder with bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"{SWITCH} needs the toolchain's Python module ttnn_rust: put {root}/python into "
                           f"PYTHONPATH ({e})") from e
    return ttnn_rust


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
        STATS["other_numbers"] += bool(changed)
        for i in changed:
            self.numbers[i] = None  # if a store fails, the words are not known: write them all next time
            for w in self.words:
                w[i - len(numbers)] = numbers[i]
            self.numbers[i] = numbers[i]
        # A copy: what generic_op keeps doesn't change with the next call.
        desc = ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=self.cbs)
        desc.custom_program_hash = self.hash
        return desc


def program(name: str, tensors: dict, constants: dict, numbers: dict, cores, mesh, compute=None):
    """The ProgramDescriptor of kernels/NAME.rs on these cores: each has its place in the list as argument `core`, then the
    call's numbers. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off, or check (each call's program is compared
    with a new one)."""
    rust, source = helper(), os.path.join(KDIR, f"{name}.rs")
    k = rust.kernel(source, **constants)
    if list(k.KERNEL["args"]) != ["core", *numbers]:
        raise RuntimeError(f"{name}.rs has the arguments {list(k.KERNEL['args'])}, not core, {', '.join(numbers)}")
    build = lambda: rust.fused([k.part(tensors, [(c, k.Args(core=i, **numbers)) for i, c in enumerate(cores)], compute=compute)])  # noqa: E731
    mode = fp.plans_mode()
    if mode == "off":
        return build()
    # The library's checks of the tensors, in each call. All that depends on them: what is compiled, and what isn't.
    compiled, common = rust.safe_program.tensor_args(k.KERNEL, tensors)
    key, values = (source, *k.constants.values(), *(x for c in cores for x in c), *compiled), list(numbers.values())
    plan = PLANS.get(mesh, *key)
    if plan is None:
        if len(PLANS) >= PLANS_MAX:
            PLANS.clear()
        plan = PLANS.put(mesh, Plan(build(), common, values, cores), *key)
        STATS["built"] += 1
    else:
        STATS["used_again"] += 1
    desc = plan.descriptor(common, values)
    if mode == "check":
        new = build()
        if (new.custom_program_hash, fp.describe(new)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"the kept program of {name} is not the one that a new build gives: {numbers}")
        STATS["checked"] += 1
    return desc


def grid(mesh, cores: int | None = None) -> list:
    """The cores of each program: 110, whatever the size of the prompt. cores: fewer, for tests"""
    from models.demos.blackhole.nc95.tt import fused as F

    return [(int(w.core.x), int(w.core.y)) for w in F.grid_cores(mesh, cores or CHUNKS)]


# ---------------------------------------------------------------- dispatch


def unsupported_dispatch(idx, geo, job_tiles: int, sched_words: int, top_k: int, cores: int) -> str | None:
    """Why this form takes the C++ path, or None. cores: of the grid"""
    if idx.layout != ttnn.TILE_LAYOUT or idx.dtype not in IDS:
        return f"ids in {idx.dtype}, {idx.layout}"
    if top_k != SLOTS or sched_words != JOBS_PAGE:
        return f"top {top_k}, {sched_words} numbers for a column"
    if job_tiles not in (1, 2):
        return f"jobs of {job_tiles} tile rows"  # deal.rs: the rest of an expert has to be one tile row
    if geo.local_experts % 16 or not 0 < geo.local_experts <= 256:
        return f"{geo.local_experts} experts"
    if geo.chunk > CHUNK or geo.cores > min(CHUNKS, cores) or geo.rows >= 1 << 16 or geo.cap_tiles >= CAPACITY:
        return f"{geo.rows} rows in chunks of {geo.chunk}, capacity {geo.cap_tiles}"
    if geo.cap_tiles // job_tiles // geo.columns + geo.local_experts // geo.columns + 3 > MOST:
        return f"{geo.columns} columns for {geo.cap_tiles} tile rows"
    return None


def dispatch(idx, owner, geo, job_tiles: int, cores: int | None = None):
    """As moe_grouped.dispatch: (row map, sorted tokens, jobs, rounds), the same pages.
    cores: fewer than all, for tests, at least one for each chunk"""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh, at, E = idx.device(), grid(idx.device(), cores), geo.local_experts
    if len(at) < geo.cores:
        raise ValueError(f"{geo.cores} chunks on {len(at)} cores")
    make = lambda pages, numbers, dtype=ttnn.uint32: F.allocate((1, 1, pages, numbers), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh)  # noqa: E731
    hist = make(geo.cores, E + 16)
    lists = make(geo.cores, LIST, ttnn.uint16)
    d = program("count", dict(ids=idx, owner=owner, hist=hist, lists=lists), dict(LOCAL=E, BYTES=IDS[idx.dtype]),
                dict(chunks=geo.cores, chunk=geo.chunk, rows=geo.rows, real=geo.tokens), at, mesh)
    F.run([idx, owner, hist, lists], d)
    runs = make(E, RUNS)
    F.run([hist, runs], program("expert", dict(hist=hist, runs=runs), dict(LOCAL=E), dict(cores=len(at), chunks=geo.cores), at, mesh))
    out = (make(geo.rows, 16), make(geo.max_passes * geo.cap_tiles, 32),
           make(geo.max_passes * geo.columns, JOBS_PAGE), make(geo.max_passes, 16))
    d = program("map", dict(hist=hist, lists=lists, runs=runs, map=out[0], sorted=out[1], jobs=out[2], rounds=out[3]),
                dict(LOCAL=E, JOB=job_tiles),
                dict(cores=len(at), chunks=geo.cores, chunk=geo.chunk, rows=geo.rows, capacity=geo.cap_tiles, rounds=geo.max_passes, columns=geo.columns), at, mesh)
    F.run([hist, lists, runs, *out], d)
    for t in (hist, lists, runs):
        ttnn.deallocate(t)
    return out


# ---------------------------------------------------------------- combine


def unsupported_combine(tensors, top_k: int, latent: int) -> str | None:
    """Why this form takes the C++ path, or None. tensors: sorted rows and out"""
    if top_k != SLOTS or latent != LATENT:
        return f"top {top_k}, rows of {latent} numbers"
    for t in tensors:
        if t.layout != ttnn.ROW_MAJOR_LAYOUT or t.dtype != ttnn.float32:
            return f"rows in {t.dtype}, {t.layout}"
    return None


def combine(sorted_, row_map, rounds, out, round_: int, cores: int | None = None):
    """As moe_grouped.combine: the rows of this round of out. cores: fewer than all, for tests"""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh, at, rows = out.device(), grid(out.device(), cores), int(out.shape[-2])
    d = program("combine", dict(sorted=sorted_, map=row_map, rounds=rounds, out=out), {},
                dict(cores=len(at), round=round_, rounds=int(rounds.shape[-2]), rows=rows, sorted=int(sorted_.shape[-2])), at, mesh,
                compute=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True))
    F.run([sorted_, row_map, rounds, out], d)
