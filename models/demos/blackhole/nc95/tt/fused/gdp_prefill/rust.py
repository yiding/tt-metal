# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_prefill's own programs in safe Rust (NC95_GDP_PREFILL_RUST=1): pre (kernels/pre.rs), which takes the place of pre2, and
post (kernels/post.rs).

Same tensors as the C++ kernels, so both can be mixed. The rows of tokens that don't count are 0 (the C++ post leaves there
0 times silu(z), which is NaN if z is).

The span's length is an argument, not a constant, so ttnn has one program for all lengths on the same cores. Here one is kept
for each length, as the cores' runs follow from it, and used again: only its tensors' addresses and lengths change, and the
numbers in SHARED, which are the same for all cores and the last arguments of each.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SWITCH = "NC95_GDP_PREFILL_RUST"
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("pre", "post")}
SHARED = ("row0", "real", "front")
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in SOURCES}
PLANS, PLANS_MAX = fp.MeshCache(), 256
STATS = {"built": 0, "used_again": 0, "checked": 0}


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernels) or 1 (the server's)")
    return v == "1"


def helper():
    """The module ttnn_rust of the toolchain. Imported only here, so with the switch off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError(f"{SWITCH}=1 needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust kernels "
                           f"(a folder with bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"{SWITCH}=1 needs the toolchain's Python module ttnn_rust: put {root}/python into "
                           f"PYTHONPATH ({e})") from e
    return ttnn_rust


def unsupported_post(*, dv: int, rows: int, o_rows: int) -> str | None:
    """Why this form takes the C++ path, or None. dv: numbers of a value. rows: tile rows of the span; o_rows: of o"""
    if dv != 64:
        return f"values of {dv} numbers"
    if o_rows != 3 * rows:
        return f"{o_rows} tile rows of o for {rows}"
    return None


def select(name: str, why: str | None) -> bool:
    """Whether this call runs the Rust kernels; counts it in RAN. why: what the form has that they don't."""
    ran = RAN[name]
    if not enabled():
        ran["cpp"] += 1
        return False
    if why:
        ran["cpp"] += 1
        ran["cpp_because"][why] = ran["cpp_because"].get(why, 0) + 1
        return False
    ran["rust"] += 1
    return True


def runs(units: int, cores: int) -> list:
    """units dealt to cores in runs [first, end) whose lengths differ by at most one"""
    n = min(units, cores)
    return [(i * units // n, (i + 1) * units // n) for i in range(n)]


class Plan:
    """A program that was built once. From call to call only the tensors' addresses and numbers of pages change, which are the
    common run-time arguments of its three kernels, and the numbers of SHARED, the last run-time arguments of each core."""

    def __init__(self, desc, addresses, shared, cores):
        self.kernels, self.cbs, self.semaphores = list(desc.kernels), desc.cbs, desc.semaphores
        self.hash, self.shared = desc.custom_program_hash, list(shared)
        views = [k.runtime_args for k in self.kernels]
        self.words = [view[x][y] for view in views for x, y in cores]
        assert len(self.kernels) == 3 and all(list(k.common_runtime_args) == addresses for k in self.kernels)
        assert all(list(w)[-len(shared):] == self.shared for w in self.words), "the shared numbers aren't the last arguments"

    def descriptor(self, addresses, shared):
        for k in self.kernels:
            k.common_runtime_args = addresses
        for i, x in enumerate(shared):
            if x != self.shared[i]:
                self.shared[i] = None  # if a store fails, the words are not known: write them all next time
                for w in self.words:
                    w[i - len(shared)] = x
                self.shared[i] = x
        # A copy: what generic_op keeps doesn't change with the next call.
        desc = ttnn.ProgramDescriptor(kernels=self.kernels, semaphores=self.semaphores, cbs=self.cbs)
        desc.custom_program_hash = self.hash
        return desc


def planned(build, key, addresses, shared, cores, mesh):
    """build()'s program for these addresses and shared numbers, from the plan under `key`, which has to hold all else that
    the program depends on. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off, or check (each call's program is
    compared with a new one)."""
    mode = fp.plans_mode()
    if mode == "off":
        return build()
    plan = PLANS.get(mesh, *key)
    if plan is None:
        if len(PLANS) >= PLANS_MAX:
            PLANS.clear()
        plan = PLANS.put(mesh, Plan(build(), addresses, shared, cores), *key)
        STATS["built"] += 1
    else:
        STATS["used_again"] += 1
    desc = plan.descriptor(addresses, shared)
    if mode == "check":
        new = build()
        if (new.custom_program_hash, fp.describe(new)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"the planned program of {os.path.basename(str(key[0]))} is not the one that a new build gives: {key[1:8]} {shared}")
        STATS["checked"] += 1
    return desc


def program(name: str, tensors: dict, form: dict, *, rows: int, heads: int, shared: dict, mesh, cores: int | None = None, own=None):
    """The ProgramDescriptor of kernels/NAME.rs with the constants `form`, on at most `cores` cores (default: all), for a span
    of `rows` tile rows. own(n): for each of n cores the arguments that it has besides its run of units."""
    from models.demos.blackhole.nc95.tt import fused as F

    rust = helper()
    k = rust.kernel(SOURCES[name], **form)
    units = rows * heads
    at = [(int(w.core.x), int(w.core.y)) for w in F.grid_cores(mesh, min(units, cores or units))]
    numbers = [int(shared[n]) for n in SHARED]

    def build():
        config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
        others = own(len(at)) if own else [{}] * len(at)
        args = [(c, k.Args(first=first, end=end, rows=rows, **o, **shared)) for c, (first, end), o in zip(at, runs(units, len(at)), others)]
        return rust.fused([k.part(tensors, args, compute=config)])

    # The library's checks of the tensors, in each call, and all that the program takes from them: the compile-time
    # arguments (page sizes, layouts, places) and the addresses with the numbers of pages.
    compile_time, addresses = rust.safe_program.tensor_args(k.KERNEL, tensors)
    # rows by name: all arguments of the cores but SHARED follow from it, and no constant has it.
    key = (SOURCES[name], len(at), rows, *k.constants.values(), *compile_time)
    return planned(build, key, addresses, numbers, at, mesh)


def unsupported_pre(*, heads: int, columns: int, width: int, rows: int, q_rows: int) -> str | None:
    """Why this form takes the C++ path, or None. columns: of the convolved channels. width: of the logits. rows: tile rows of
    the span; q_rows: of q"""
    if columns != heads * 704:
        return f"{columns} columns for {heads} heads"
    if heads > 16 or width != 64:
        return f"{heads} heads in {width} columns"
    if q_rows != 3 * rows:
        return f"{q_rows} tile rows of q for {rows}"
    return None


def gate_rows(rows: int, n: int) -> list:
    """The tile row whose g and beta each of n cores makes, spread over them. rows: none"""
    if rows > n:
        raise ValueError(f"{rows} tile rows on {n} cores: each makes g and beta of one")
    of = [rows] * n
    for row in range(rows):
        of[row * n // rows] = row
    return of


def pre(P, db, win, taps, gc, win_out, q, k, v, g, beta, *, heads: int, tb0: int, rows: int, real: int, front: int, cores: int | None = None):
    """As gdp_prefill.pre2. rows: tile rows of the span."""
    tensors = dict(p=P, window=win, **{f"tap{i}": t for i, t in enumerate(taps)}, logits=db, consts=gc, next=win_out, q=q, k=k, v=v, g=g, beta=beta)
    form = dict(HEADS=heads, WIDTH=int(tuple(P.padded_shape)[-1]) // 32)
    d = program("pre", tensors, form, rows=rows, heads=heads, shared=dict(row0=tb0, real=real, front=front), mesh=P.device(), cores=cores,
                own=lambda n: [dict(gate=row) for row in gate_rows(rows, n)])
    fp.run_program([P, db, win, *taps, gc, win_out, q, k, v, g, beta], d)


def post(o, P, o_norm, out, *, heads: int, tb0: int, rows: int, z: int, real: int, front: int, cores: int | None = None):
    """As gdp_prefill.post. rows: tile rows of the span. z: the first tile of z in a row of P. The span's tokens front to
    real - 1 count, and the others' rows of out are 0."""
    form = dict(HEADS=heads, WIDTH=int(tuple(P.padded_shape)[-1]) // 32, Z=z)
    d = program("post", dict(o=o, p=P, weight=o_norm, out=out), form, rows=rows, heads=heads, shared=dict(row0=tb0, real=real, front=front),
                mesh=P.device(), cores=cores)
    fp.run_program([o, P, o_norm, out], d)
