# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The programs of the norms in safe Rust: ln (kernels/ln.rs) and the residual program of a step (kernels/step.rs), both with a core that
adds the sums of all cores (kernels/summer.rs), and the residual program's prompt form (kernels/rows.rs), in which each core has whole rows.

ln and step: the rows of the output that the step doesn't have are 0. The hidden is split over n cores, and one more core adds their sums,
computes the statistic once and gives it back.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("ln", "summer", "step", "rows", "step_go", "summer_go")}
MAX_CORES, PAGE, ADDED, DONE = 32, 1024, 1, 3  # as in kernels/sums.rs and go.rs
_SUMS = fp.MeshCache()
PROGRAMS = rust_kept.Programs(2048)  # one for each residual write of the model, as their factors differ, and each row count


def unsupported_ln(*, rows: int, bf16: bool, n: int) -> str | None:
    """What of this form the kernel doesn't have, or None. n: the cores that share the hidden."""
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    if not bf16:
        return "an input that isn't bfloat16"
    if n > MAX_CORES:
        return f"{n} cores"
    return None


def unsupported_step(*, rows: int, n: int, reads: int, parts: int, y_parts: int, fp32: bool) -> str | None:
    """What of this form of a step the kernel doesn't have, or None. n: the cores that share the hidden. parts: of S. fp32: y is"""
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
    """What of this prompt form the kernel doesn't have, or None. tiles: of a row. parts: of y (0: no write)"""
    if not 0 <= padded - rows < 32:
        return f"{rows} of {padded} rows"
    if tiles % 12:
        return f"{tiles} tiles in a row"
    if parts > 2:
        return f"{parts} parts of y"
    if parts and not (fp32 and tile_layout):
        return "y is not in tiles of float32"
    return None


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


def fours(rows: int) -> int:
    """Groups of 4 rows: what a kernel has of the row count as a constant (kernels/norm.rs)"""
    return -(-rows // 4)


def three(f):
    return tuple(float(v) for v in f) + (0.0,) * (3 - len(f))


def program(source: str, tensors: dict, form: dict, *, n: int, count: int, rows: int, numbers: int, eps: float, norm: int, places: int, mesh, factors=None, shared=None, joined=None):
    """The ProgramDescriptor: the n cores that share the hidden (kernels/SOURCE.rs with the constants `form` and the
    arguments `factors`), then the summer. rows: an argument of all calls, as those in `shared`, so the program is the same for 1 to 4 rows, 5 to 8 and so on. count: the sums of each core. numbers: of a row of the hidden. norm: as the
    summer's NORM. places: in Dst, the most that a section uses. joined: see resid.run."""
    rust, factors = helper(), factors or {}
    at, summer = cores(mesh, n)
    page = sums_page(mesh, summer)
    k = kernel_of(rust, SOURCES[source], **form)
    s = kernel_of(rust, SOURCES["summer" if joined is None else "summer_go"], N=n, SUMS=count, INV=bits(1.0 / numbers), EPS=bits(eps), NORM=norm)

    def of_cores():
        noc = lambda c: (lambda v: (v.x, v.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)))  # noqa: E731
        to = [noc(c) for c in at]
        rects = lambda cs: [(*a, *b, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)) for a, b in rust.safe_program.rectangles(cs)]  # noqa: E731
        if joined is None:
            return [(c, k.Args(core=i, added=noc(summer), **factors)) for i, c in enumerate(at)], [(summer, s.Args(added=n, to=(to, rects(to))))]
        more = joined.cores(min(y for _, y in [*at, summer]))
        told = [noc(c) for _, c in sorted((-a["work"], c) for one in more for c, a in one)]  # those with work first: they wait for it
        return ([(c, k.Args(core=i, added=noc(summer), done=noc(summer), **factors)) for i, c in enumerate(at)],
                [(summer, s.Args(added=n, to=(to, rects(to)), done=n, linears=(told, rects(told))))], *more)

    def parts(of=None, of_summer=None, *more):
        mine = [k.part({**tensors, "sums": page}, of, compute=compute_config(places), shared=dict(rows=rows, **(shared or {}))), s.part({"sums": page}, of_summer, compute=compute_config(1))]
        return mine if joined is None else mine + joined.parts(*more)

    flat = [v for f in factors.values() for v in (f if isinstance(f, tuple) else (f,))]
    key = (SOURCES[source], n, *k.constants.values(), *s.constants.values(), *flat, *(() if joined is None else joined.key))
    return PROGRAMS.program(rust, mesh, key, parts, of_cores, {n: [*at, summer] for n in ((ADDED,) if joined is None else (ADDED, DONE))})


def ln(x, w_rep, b_rep, eps: float, *, n: int, shard=None):
    """As ln.run: (out, shard tensor or None)."""
    mesh = x.device()
    rows, D = (int(v) for v in tuple(x.shape)[-2:])
    out = fp.allocate([1, 1, rows, D], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    sht = None if shard is None else fp.allocate([1, 1, rows, D], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, shard)
    d = program("ln", dict(x=x, w=w_rep, b=b_rep, out=out, shard=sht), dict(K=D // 32 // n, FOURS=fours(rows), SHARD=int(sht is not None)),
                n=n, count=2, rows=rows, numbers=D, eps=eps, norm=1, places=max(4, fours(rows) + 1), mesh=mesh)
    outs = [out] + ([sht] if sht is not None else [])
    fp.run_program([x, w_rep, b_rep, *outs], d)
    for t in outs:
        t.update_tensor_topology(x.tensor_topology())
    return out, sht


def step(S, y, a, z, new, reads, outs, shards, *, rows: int, D: int, ret, wr, by, n: int, extra=None, joined=None):
    """The program of resid.run for a step. S: the streams, or the one stream's gathered parts. y, a, z, new: tensors or
    None. reads: [(factors, fp32 norm weight)]. by: z's factor. rows, D: of the hidden, which the shape of parts in
    ar_rows.pages doesn't say. Row-major: y and, with a, S in such pages; S without a: a page for each row. extra: only with this
    last form, and like S: its part 0 is added to S's. The program is the same without it."""
    mesh = S.device()
    NS, R = int(tuple(S.shape)[1]), len(reads)
    row_major = lambda t: t is not None and t.layout == ttnn.ROW_MAJOR_LAYOUT  # noqa: E731
    s_in, y_in = "s" if not row_major(S) else "s_lines" if a is None else "s_pages", "y_pages" if row_major(y) else "y"
    none, shards = [None] * (2 - R), list(shards)[:R]
    SP, YP = int(tuple(S.shape)[0]), int(tuple(y.shape)[0]) if y is not None else 1
    tensors = dict(s=None, s_lines=None, s_pages=None, extra=None, y=None, y_pages=None)
    assert extra is None or s_in == "s_lines"
    room = [(S if extra is None else extra)] if s_in == "s_lines" else []  # without extra S stands there, and isn't read as that
    tensors |= {s_in: S, y_in: y} | dict(extra=room[0] if room else None) | dict(a=a, z=z, weight=[w for _, w in reads] + none, new=new, out=list(outs) + none, shard=shards + none)
    form = dict(K=D // 32 // n, NS=NS, SP=SP, YP=YP, WRITE=int(y is not None), FOLD=int(a is not None), KEEP=int(a is not None and new is not None),
                Z=int(z is not None), READS=R, FOURS=fours(rows), LINES={"s_lines": 1, "s_pages": 4}.get(s_in, 0) + 2 * int(y_in == "y_pages"),
                SHARD=sum(1 << r for r, t in enumerate(shards) if t is not None), SIZE=D)
    inputs = NS * SP + (YP if y is not None else 0) + int(a is not None) + len(room) + int(z is not None)
    factors = dict(keep=three(ret or ()), add=three(wr or ()), **{f"mix{i}": three(reads[i][0] if i < R else ()) for i in range(2)}, by=float(by))
    d = program("step" if joined is None else "step_go", tensors, form, n=n, count=R, rows=rows, numbers=D, eps=1e-5, norm=0, places=max(inputs, NS + R, R + fours(rows), 2 * R + 1),
                mesh=mesh, factors=factors, shared=dict(with_extra=int(extra is not None)), joined=joined)
    given = [S, *room, y, a, z, *(w for _, w in reads), new, *outs, *shards, *([] if joined is None else joined.weights + joined.outs)]
    fp.run_program([t for t in given if t is not None], d)


def rows_program(S, y, new, reads, outs, *, ret, wr, work, mesh):
    """run_rows' ProgramDescriptor. reads: [(factors, bf16 norm weight)], work: the cores."""
    rust = helper()
    NS, Tp, D = (int(v) for v in tuple(S.padded_shape)[1:])
    parts, none, RT = int(tuple(y.shape)[0]) if y is not None else 1, [None] * (2 - len(reads)), Tp // 32
    k = kernel_of(rust, SOURCES["rows"], NS=NS, WRITE=int(y is not None), YP=parts, READS=len(reads), DT=D // 32, LAST=int(tuple(S.shape)[2]) - (Tp - 32))
    tensors = dict(s=S, y=y, weight=[w for _, w in reads] + none, new=new, out=list(outs) + none)
    factors = dict(keep=three(ret or ()), add=three(wr or ()), **{f"mix{i}": three(reads[i][0] if i < len(reads) else ()) for i in range(2)})

    def cores():
        return ([((int(w.core.x), int(w.core.y)), k.Args(row=w.index, step=len(work), **factors)) for w in work],)

    def parts(of=None):
        return [k.part(tensors, of, compute=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True))]

    # The kernel takes its rows from S's number of pages. RT by name: which rows a core has is made from it.
    key = (SOURCES["rows"], len(work), RT, *k.constants.values(), *(v for f in factors.values() for v in f))
    return PROGRAMS.program(rust, mesh, key, parts, cores)


def run_rows(S, y, new, reads, outs, *, ret, wr, work, mesh):
    d = rows_program(S, y, new, reads, outs, ret=ret, wr=wr, work=work, mesh=mesh)
    fp.run_program([S] + ([y] if y is not None else []) + [w for _, w in reads] + ([new] if new is not None else []) + list(outs), d)
