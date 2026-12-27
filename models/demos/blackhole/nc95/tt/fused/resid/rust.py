# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The norms in safe Rust: ln (NC95_LN_RUST=1) and the residual program of a step (NC95_RESID_RUST=1, kernels/step.rs), with
the core that adds the sums of all cores (kernels/summer.rs), and the residual program's prompt form (NC95_RESID_ROWS_RUST=1,
kernels/rows.rs), in which each core has whole rows.

ln and step: same tensors and the same bits as the C++ kernels in the rows that the step has; the other rows of the output are 0 (the
C++ kernels leave there what the input has). The hidden is split over the same number of cores, and one more core adds
their sums, computes the statistic once and gives it back.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("ln", "summer", "step", "rows")}
SWITCHES = {"ln": "NC95_LN_RUST", "step": "NC95_RESID_RUST", "rows": "NC95_RESID_ROWS_RUST"}
MAX_CORES, PAGE, ADDED = 32, 1024, 1  # as in kernels/sums.rs
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in SWITCHES}
_SUMS = fp.MeshCache()
_PLANS, PLANS_MAX = fp.MeshCache(), 2048  # a plan for each residual write of the model and each row count


def enabled(name: str) -> bool:
    v = os.environ.get(SWITCHES[name], "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCHES[name]}={v!r}: 0 (default, the C++ kernels) or 1")
    return v == "1"


def helper(name: str):
    """The module ttnn_rust of the toolchain. Imported only here, so with the switches off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError(f"{SWITCHES[name]}=1 needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust kernels "
                           f"(a folder with bin/tt-rust-kernel), it is {root!r}")
    if name == "step":  # y in row-major parts is read with it
        library = os.path.join(root, "rust", "safe", "data_movement.rs")
        if not (os.path.isfile(library) and "pub fn segments<" in open(library).read()):
            raise RuntimeError(f"{SWITCHES[name]}=1 needs a toolchain with r.segments, {root} has none")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"{SWITCHES[name]}=1 needs the toolchain's Python module ttnn_rust: put {root}/python into "
                           f"PYTHONPATH ({e})") from e
    return ttnn_rust


def unsupported_ln(*, rows: int, bf16: bool, n: int) -> str | None:
    """Why this form takes the C++ path, or None. n: the cores that share the hidden."""
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    if not bf16:
        return "an input that isn't bfloat16"
    if n > MAX_CORES:
        return f"{n} cores"
    return None


def unsupported_step(*, rows: int, n: int, reads: int, parts: int, y_parts: int, fp32: bool) -> str | None:
    """Why this form of a step takes the C++ path, or None. n: the cores that share the hidden. parts: of S. fp32: y is"""
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    if n > MAX_CORES:
        return f"{n} cores"
    if not reads:
        return "no reads"
    if parts > 2 or y_parts > 2:
        return f"{max(parts, y_parts)} parts"
    if not fp32:
        return "y is not float32"
    return None


def unsupported_rows(*, rows: int, padded: int, tiles: int, parts: int, fp32: bool, tile_layout: bool) -> str | None:
    """Why this prompt form takes the C++ path, or None. tiles: of a row. parts: of y (0: no write)"""
    if not 0 <= padded - rows < 32:
        return f"{rows} of {padded} rows"
    if tiles % 12:
        return f"{tiles} tiles in a row"
    if parts > 2:
        return f"{parts} parts of y"
    if parts and not (fp32 and tile_layout):
        return "y is not in tiles of float32"
    return None


def select(name: str, why: str | None) -> bool:
    """Whether this call runs the Rust kernels; counts it in RAN. why: what the form has that they don't."""
    ran = RAN[name]
    if not enabled(name):
        ran["cpp"] += 1
        return False
    if why:
        ran["cpp"] += 1
        ran["cpp_because"][why] = ran["cpp_because"].get(why, 0) + 1
        return False
    ran["rust"] += 1
    return True


def bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def place(s: int, c: int) -> int:
    """kernels/sums.rs, `place`: the first number of core c's sum s in the summer's page"""
    return 256 * (s + 2 * (c % 8 // 4)) + 16 * (4 * (c % 4) + c // 8)


def cores(mesh, n: int):
    """The cores that share the hidden, as resid's default rectangle at the right bottom corner, and the summer next to it."""
    from models.demos.blackhole.nc95.tt.fused import resid

    cs, _ = resid.rect_cores(mesh, n, resid.RECT_AT)
    x, y = int(cs[0].x), int(cs[0].y)
    taken = {(int(c.x), int(c.y)) for c in cs}
    grid = mesh.compute_with_storage_grid_size()
    near = [(x - 1, y + 1), (x - 1, y), (x, y - 1), (int(cs[-1].x) + 1, y), (x, int(cs[-1].y) + 1)]
    summer = next(c for c in near if 0 <= c[0] < grid.x and 0 <= c[1] < grid.y and c not in taken)
    return [(int(c.x), int(c.y)) for c in cs], summer


def sums_page(mesh, summer):
    """The page in the summer's L1 to which the cores write their sums. One per place of the summer, as long as the mesh is
    open: each program overwrites all that it reads there and uses."""
    t = _SUMS.get(mesh, summer)
    if t is None:
        c = ttnn.CoreCoord(*summer)
        spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(c, c)]), [1, PAGE], ttnn.ShardOrientation.ROW_MAJOR)
        config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        t = _SUMS.put(mesh, fp.allocate([1, 1, 1, PAGE], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, config), summer)
    return t


def compute_config(places: int):
    """places: in Dst, for the largest section. 4 of 32 bits are half of it."""
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=places > 4)


def planned(build, key, addresses, mesh):
    """As moe_route's: build()'s program for these addresses, from the plan under `key`, which has to hold all else that
    the program depends on. In a cache of its own, as there are many: the factors of a write differ from block to block."""
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust as plans

    mode = fp.plans_mode()
    if mode == "off":
        return build()
    plan = _PLANS.get(mesh, *key)
    if plan is None:
        if len(_PLANS) >= PLANS_MAX:
            _PLANS.clear()
        plan = _PLANS.put(mesh, plans.Plan(build(), addresses), *key)
    desc = plan.descriptor(addresses)
    if mode == "check":
        new = build()
        if (new.custom_program_hash, fp.describe(new)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"the planned program of {os.path.basename(str(key[0]))} is not the one that a new build gives: {key[1:8]}")
    return desc


def three(f):
    return tuple(float(v) for v in f) + (0.0,) * (3 - len(f))


def program(source: str, tensors: dict, form: dict, *, n: int, count: int, rows: int, numbers: int, eps: float, norm: int, places: int, mesh, factors=None):
    """The ProgramDescriptor: the n cores that share the hidden (kernels/SOURCE.rs with the constants `form` and the
    arguments `factors`), then the summer. count: the sums of each core. numbers: of a row of the hidden. norm: as the
    summer's NORM. places: in Dst, the most that a section uses."""
    rust, factors = helper(source), factors or {}
    at, summer = cores(mesh, n)
    page = sums_page(mesh, summer)
    k = rust.kernel(SOURCES[source], **form)
    s = rust.kernel(SOURCES["summer"], N=n, SUMS=count, ROWS=rows, INV=bits(1.0 / numbers), EPS=bits(eps), NORM=norm)
    parts = ((k, {**tensors, "sums": page}), (s, {"sums": page}))

    def build():
        noc = lambda c: (lambda v: (v.x, v.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)))  # noqa: E731
        to = [noc(c) for c in at]
        rects = [(*a, *b, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)) for a, b in rust.safe_program.rectangles(to)]
        return rust.fused([
            k.part(parts[0][1], [(c, k.Args(core=i, added=noc(summer), **factors)) for i, c in enumerate(at)], compute=compute_config(places)),
            s.part(parts[1][1], [(summer, s.Args(added=n, to=(to, rects)))], compute=compute_config(1))], semaphores={ADDED: [*at, summer]})

    args = [rust.safe_program.tensor_args(x.KERNEL, t) for x, t in parts]
    flat = [v for f in factors.values() for v in (f if isinstance(f, tuple) else (f,))]
    key = (SOURCES[source], n, *k.constants.values(), *s.constants.values(), *(w for compile_time, _ in args for w in compile_time), *flat)
    return planned(build, key, [addresses for _, addresses in args], mesh)


def ln(x, w_rep, b_rep, eps: float, *, n: int, shard=None):
    """As ln.run: (out, shard tensor or None)."""
    mesh = x.device()
    rows, D = (int(v) for v in tuple(x.shape)[-2:])
    out = fp.allocate([1, 1, rows, D], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    sht = None if shard is None else fp.allocate([1, 1, rows, D], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, shard)
    d = program("ln", dict(x=x, w=w_rep, b=b_rep, out=out, shard=sht), dict(K=D // 32 // n, ROWS=rows, SHARD=int(sht is not None)),
                n=n, count=2, rows=rows, numbers=D, eps=eps, norm=1, places=4 if rows <= 12 else 5, mesh=mesh)
    outs = [out] + ([sht] if sht is not None else [])
    fp.run_program([x, w_rep, b_rep, *outs], d)
    for t in outs:
        t.update_tensor_topology(x.tensor_topology())
    return out, sht


def step(S, y, a, z, new, reads, outs, shards, *, ret, wr, by, n: int):
    """The program of resid.run for a step. S: the streams, or the one stream's gathered parts. y, a, z, new: tensors or
    None. reads: [(factors, fp32 norm weight)]. by: z's factor."""
    mesh = S.device()
    NS, D, rows, R = int(tuple(S.shape)[1]), int(tuple(S.shape)[-1]), int(tuple(S.shape)[-2]), len(reads)
    in_lines = lambda t: t is not None and t.layout == ttnn.ROW_MAJOR_LAYOUT  # noqa: E731
    both = lambda name, t: {name: None if in_lines(t) else t, f"{name}_lines": t if in_lines(t) else None}  # noqa: E731
    none, shards = [None] * (2 - R), list(shards)[:R]
    SP, YP = int(tuple(S.shape)[0]), int(tuple(y.shape)[0]) if y is not None else 1
    tensors = dict(**both("s", S), **both("y", y), a=a, z=z, weight=[w for _, w in reads] + none, new=new, out=list(outs) + none, shard=shards + none)
    form = dict(K=D // 32 // n, NS=NS, SP=SP, YP=YP, WRITE=int(y is not None), FOLD=int(a is not None), KEEP=int(a is not None and new is not None),
                Z=int(z is not None), READS=R, ROWS=rows, LINES=int(in_lines(S)) + 2 * int(in_lines(y)),
                SHARD=sum(1 << r for r, t in enumerate(shards) if t is not None), SIZE=D)
    inputs = NS * SP + (YP if y is not None else 0) + int(a is not None) + int(z is not None)
    factors = dict(keep=three(ret or ()), add=three(wr or ()), **{f"mix{i}": three(reads[i][0] if i < R else ()) for i in range(2)}, by=float(by))
    d = program("step", tensors, form, n=n, count=R, rows=rows, numbers=D, eps=1e-5, norm=0, places=max(inputs, NS + R, R + -(-rows // 4), 2 * R + 1),
                mesh=mesh, factors=factors)
    given = [S, y, a, z, *(w for _, w in reads), new, *outs, *shards]
    fp.run_program([t for t in given if t is not None], d)


def rows_program(S, y, new, reads, outs, *, ret, wr, work, mesh):
    """run_rows' ProgramDescriptor. reads: [(factors, bf16 norm weight)], work: the cores."""
    rust = helper("rows")
    NS, Tp, D = (int(v) for v in tuple(S.padded_shape)[1:])
    parts, none, RT = int(tuple(y.shape)[0]) if y is not None else 1, [None] * (2 - len(reads)), Tp // 32
    k = rust.kernel(SOURCES["rows"], NS=NS, WRITE=int(y is not None), YP=parts, READS=len(reads), DT=D // 32, LAST=int(tuple(S.shape)[2]) - (Tp - 32))
    tensors = dict(s=S, y=y, weight=[w for _, w in reads] + none, new=new, out=list(outs) + none)
    factors = dict(keep=three(ret or ()), add=three(wr or ()), **{f"mix{i}": three(reads[i][0] if i < len(reads) else ()) for i in range(2)})

    def build():
        config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
        args = [((int(w.core.x), int(w.core.y)), k.Args(row=w.index, step=len(work), **factors)) for w in work]
        return rust.fused([k.part(tensors, args, compute=config)])

    compile_time, addresses = rust.safe_program.tensor_args(k.KERNEL, tensors)
    # The kernel takes its rows from S's number of pages. RT by name: which rows a core has is made from it.
    key = (SOURCES["rows"], len(work), RT, *k.constants.values(), *compile_time, *(v for f in factors.values() for v in f))
    return planned(build, key, [addresses], mesh)


def run_rows(S, y, new, reads, outs, *, ret, wr, work, mesh):
    d = rows_program(S, y, new, reads, outs, ret=ret, wr=wr, work=work, mesh=mesh)
    fp.run_program([S] + ([y] if y is not None else []) + [w for _, w in reads] + ([new] if new is not None else []) + list(outs), d)
