# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_prefill's own programs in safe Rust (NC95_GDP_PREFILL_RUST=1): pre (kernels/pre.rs), which takes the place of pre2, and
post (kernels/post.rs).

Same tensors as the C++ kernels, so both can be mixed. The rows of tokens that don't count are 0 (the C++ post leaves there
0 times silu(z), which is NaN if z is).

The span's length is an argument, not a constant, so ttnn has one program for all lengths on the same cores. Here one is kept
for each length, as the cores' runs follow from it, and used again: only its tensors change, and the numbers in SHARED, which all
cores share.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SWITCH = "NC95_GDP_PREFILL_RUST"
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("pre", "post")}
SHARED = ("row0", "real", "front")
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in SOURCES}
PROGRAMS = rust_kept.Programs()
STATS = PROGRAMS.stats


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


def program(name: str, tensors: dict, form: dict, *, rows: int, heads: int, shared: dict, mesh, cores: int | None = None, own=None):
    """The ProgramDescriptor of kernels/NAME.rs with the constants `form`, on at most `cores` cores (default: all), for a span
    of `rows` tile rows. own(n): for each of n cores the arguments that it has besides its run of units."""
    from models.demos.blackhole.nc95.tt import fused as F

    rust = helper()
    k = rust.kernel(SOURCES[name], **form)
    units = rows * heads
    n = min(units, cores or units)

    def of_cores():
        at = [(int(w.core.x), int(w.core.y)) for w in F.grid_cores(mesh, n)]
        others = own(len(at)) if own else [{}] * len(at)
        return ([(c, k.Args(first=first, end=end, rows=rows, **o)) for c, (first, end), o in zip(at, runs(units, len(at)), others)],)

    def parts(of=None):
        config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
        return [k.part(tensors, of, compute=config, shared={x: int(shared[x]) for x in SHARED})]

    # rows by name: the cores and their arguments follow from it, and no constant has it.
    return PROGRAMS.program(rust, mesh, (SOURCES[name], n, rows, *k.constants.values()), parts, of_cores)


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
