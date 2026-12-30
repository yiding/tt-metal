# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's programs (safe Rust): the dispatch (kernels/count.rs, expert.rs and map.rs), gemm.rs and combine.rs.

One program serves all sizes of a prompt (count.rs: one for each width of the ids): rows, chunks and capacity are
run-time arguments, as are the page counts of the tensors, and all programs have the same cores.

A program is kept and used again (the library's `kept`): a call writes its tensors and its numbers, which are arguments that all
cores share. What it is kept under: the kernel, its constants and its cores, never a size.
"""

from __future__ import annotations

import functools
import os

import ttnn

from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
PLANS, PLANS_MAX = fp.MeshCache(), 256
STATS = {"built": 0, "used_again": 0, "checked": 0}
# kernels/pages.rs and map.rs. MOST: jobs of a column. JOB: tile rows of a job. MOST_TILES: the sorted rows have fewer tile rows
SLOTS, EXPERTS, LIST, CHUNKS, CHUNK, RUNS, JOBS_PAGE, MOST, JOB, MOST_TILES = 10, 512, 960, 110, 96, 112, 784, 64, 5, 4096
LATENT = 768  # combine.rs, gemm.rs
LIMIT = 16.0  # relu_square.rs
IDS = {ttnn.uint16: 2, ttnn.uint32: 4}  # bytes of an id; the model's router (ttnn.topk) gives uint32


def program(name: str, tensors: dict, constants: dict, numbers: dict, cores, mesh, compute=None):
    """The ProgramDescriptor of kernels/NAME.rs on these cores: each has its place in the list as argument `core`, and the call's
    numbers are shared arguments, which are written once for all cores. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off,
    or check (each call's program is compared with a new one)."""
    rust, source = helper(), os.path.join(KDIR, f"{name}.rs")
    k, cores = kernel_of(rust, source, **constants), cores if isinstance(cores, Cores) else Cores(cores)
    if [list(k.KERNEL[x]) for x in ("args", "shared")] != [["core"], [*numbers]]:
        raise RuntimeError(f"{name}.rs has the arguments {list(k.KERNEL['args'])}, shared {list(k.KERNEL['shared'])}, not core, shared {', '.join(numbers)}")
    part = lambda args: [k.part(tensors, args, compute=compute, shared=k.Shared(**numbers))]  # noqa: E731
    new = lambda make: make(part([(c, k.Args(core=i)) for i, c in enumerate(cores)]))  # noqa: E731
    mode = fp.plans_mode()
    if mode == "off":
        return new(rust.fused)
    # The cores' only argument follows from the list of the cores, which is in the key: the library may leave them as they are.
    key, same = (source, *k.constants.values(), cores), dict(cores=len(cores))
    plans, desc = PLANS.get(mesh, *key), None
    if plans is None:
        if len(PLANS) >= PLANS_MAX:
            PLANS.clear()
        plans = PLANS.put(mesh, [], *key)
    for plan in plans:  # nearly always one: another only if a tensor has another layout, which `renew` refuses
        try:
            desc = plan.renew(part(None), sizes=same)
            STATS["used_again"] += 1
            break
        except ValueError:
            pass
    if desc is None:
        plans.append(new(lambda parts: rust.kept(parts, sizes=same)))
        STATS["built"] += 1
        desc = plans[-1].program
    if mode == "check":
        other = new(rust.fused)
        if (other.custom_program_hash, fp.describe(other)) != (desc.custom_program_hash, fp.describe(desc)):
            raise RuntimeError(f"the kept program of {name} is not the one that a new build gives: {numbers}")
        STATS["checked"] += 1
    return desc


class Cores(tuple):
    """A list of cores as a part of a key: its hash is computed once, not in each launch"""

    def __new__(cls, cores):
        self = super().__new__(cls, ((int(x), int(y)) for x, y in cores))
        self.hash = tuple.__hash__(self)
        return self

    def __hash__(self):
        return self.hash


@functools.lru_cache(maxsize=None)
def _grid(rows: int, n: int) -> Cores:
    return Cores((i // rows, i % rows) for i in range(n))


def grid(mesh, cores: int | None = None) -> Cores:
    """The cores of each program, as F.grid_cores has them: 110, whatever the size of the prompt. cores: fewer, for tests"""
    g = mesh.compute_with_storage_grid_size()
    return _grid(int(g.y), min(cores or CHUNKS, int(g.x) * int(g.y)))


# ---------------------------------------------------------------- dispatch


def chosen(tiles: int, columns: int) -> int:
    """As map.rs with limit 0: the most tile rows of a job if there are this many tile rows. Up to `columns` each can have a core of its own,
    up to twice as many each two; measured from 32 to 8192 rows (note 2026-12-27 - nc95 moe_grouped in rust)"""
    return min(max(-(-tiles // columns), 1), JOB)


def most_jobs(geo, limit: int) -> int:
    """No column has more jobs than this, whatever the tokens are. limit: as for `dispatch`"""
    ends = {limit: geo.cap_tiles} if limit else {n: geo.cap_tiles if n == JOB else min(n * geo.columns, geo.cap_tiles) for n in range(1, JOB + 1)}
    return max(tiles // n for n, tiles in ends.items()) // geo.columns + EXPERTS // geo.columns + 3


def unsupported_dispatch(idx, geo, limit: int, cores: int) -> str | None:
    """What there is no kernel for, or None. cores: of the grid"""
    if idx.layout != ttnn.TILE_LAYOUT or idx.dtype not in IDS:
        return f"ids in {idx.dtype}, {idx.layout}"
    if not 0 <= limit <= JOB or geo.columns > CHUNKS:
        return f"jobs of {limit} tile rows for {geo.columns} columns"
    if geo.chunk > CHUNK or geo.cores > min(CHUNKS, cores) or geo.rows >= 1 << 16 or geo.cap_tiles >= MOST_TILES:
        return f"{geo.rows} rows in chunks of {geo.chunk}, capacity {geo.cap_tiles}"
    if most_jobs(geo, limit) > MOST:
        return f"{geo.columns} columns for {geo.cap_tiles} tile rows"
    return None


def dispatch(idx, geo, limit: int, cores: int | None = None, cached=None):
    """(row map, sorted tokens, jobs), the tensors of moe_grouped.Dispatch. limit: of a job's tile rows, 0: map.rs chooses.
    cores: fewer than all, for tests, at least one for each chunk. cached: moe_grouped.routed's; only pairs that it has count"""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh, at = idx.device(), grid(idx.device(), cores)
    if len(at) < geo.cores:
        raise ValueError(f"{geo.cores} chunks on {len(at)} cores")
    make = lambda pages, numbers, dtype=ttnn.uint32: F.allocate((1, 1, pages, numbers), dtype, ttnn.ROW_MAJOR_LAYOUT, mesh)  # noqa: E731
    hist = make(geo.cores, EXPERTS)
    lists = make(geo.cores, LIST, ttnn.uint16)
    table, entry, front = (None, 0, 0) if cached is None else (cached.table, cached.entry, cached.front)
    d = program("count", dict(ids=idx, hist=hist, lists=lists, table=table), dict(BYTES=IDS[idx.dtype], CACHE=int(cached is not None)),
                dict(chunks=geo.cores, chunk=geo.chunk, rows=geo.rows, real=geo.tokens, front=front, entry=entry), at, mesh)
    F.run([x for x in (idx, hist, lists, table) if x is not None], d)
    runs = make(EXPERTS, RUNS)
    F.run([hist, runs], program("expert", dict(hist=hist, runs=runs), {}, dict(cores=len(at), chunks=geo.cores), at, mesh))
    out = (make(geo.rows, 16), make(geo.cap_tiles, 32), make(geo.columns, JOBS_PAGE))
    d = program("map", dict(hist=hist, lists=lists, runs=runs, map=out[0], sorted=out[1], jobs=out[2]), {},
                dict(cores=len(at), chunks=geo.cores, chunk=geo.chunk, rows=geo.rows, capacity=geo.cap_tiles, columns=geo.columns, limit=limit), at, mesh)
    F.run([hist, lists, runs, *out], d)
    for t in (hist, lists, runs):
        ttnn.deallocate(t)
    return out


# ---------------------------------------------------------------- the experts' product


def unsupported_gemm(lat_rm, routing, w1, w2, geo, clamp: float) -> str | None:
    """What there is no kernel for, or None. w1, w2: as moe_grouped.gemm has them"""
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    if not (isinstance(w1, XL.Banked) and isinstance(w2, XL.Banked)):
        return "weights that aren't in banks"
    a, b = w1.layout, w2.layout
    # Half of the 128 hidden tiles of an expert, w2 in units of 32
    if (a.BW, a.KS, a.order) != (1, 1, 0) or (b.BW, b.KS, b.order) != (1, 2, 0) or (a.NT, b.KT) != (64, 64):
        return f"weights in the banks as {a}, {b}"
    if a.bits != b.bits:
        return f"w1 of {a.bits} and w2 of {b.bits} bits"
    if (lat_rm.dtype, lat_rm.layout) != (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) or (routing.dtype, routing.layout) != (ttnn.float32, ttnn.TILE_LAYOUT):
        return f"latent rows in {lat_rm.dtype}, routing weights in {routing.dtype}"
    if clamp != LIMIT:
        return f"limit {clamp}"
    if geo.columns > CHUNKS:
        return f"{geo.columns} columns"
    return None


def gemm(lat_rm, d, routing, w1, w2, out_sorted, cached=None):
    """The sorted rows. A core for each column of jobs. cached: w1 and w2 are the cache's slots"""
    from models.demos.blackhole.nc95.tt import fused as F
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    mesh, geo = lat_rm.device(), d.geo
    tensors = dict(latent=lat_rm, jobs=d.schedule, tokens=d.sorted_tokens, routing=routing, w1=w1.t, w2=w2.t, sorted=out_sorted, table=None if cached is None else cached.table)
    p = program("gemm", tensors, dict(WEIGHT_BITS=w1.layout.bits, CACHE=int(cached is not None)),
                dict(columns=geo.columns, rows=geo.rows, capacity=geo.cap_tiles, entry=0 if cached is None else cached.entry), grid(mesh, geo.columns), mesh,
                compute=ttnn.ComputeConfigDescriptor(math_fidelity=XL.FIDELITY[w1.layout.bits], fp32_dest_acc_en=True))
    F.run([x for x in tensors.values() if x is not None], p)


# ---------------------------------------------------------------- combine


def unsupported_combine(tensors) -> str | None:
    """What there is no kernel for, or None. tensors: sorted rows and out"""
    for t in tensors:
        if t.layout != ttnn.ROW_MAJOR_LAYOUT or t.dtype != ttnn.float32 or int(t.shape[-1]) != LATENT:
            return f"rows of {t.shape[-1]} numbers in {t.dtype}, {t.layout}"
    return None


def combine(sorted_, row_map, out, cores: int | None = None, cached=None):
    """The rows of out. cores: fewer than all, for tests. cached: its host's rows are added, of tokens front to real - 1"""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh, at, rows = out.device(), grid(out.device(), cores), int(out.shape[-2])
    host, front, real = (None, 0, rows) if cached is None else (cached.host, cached.front, cached.real)
    d = program("combine", dict(sorted=sorted_, map=row_map, out=out, host=host), dict(HOST=int(host is not None)),
                dict(cores=len(at), rows=rows, sorted=int(sorted_.shape[-2]), front=front, real=real), at, mesh,
                compute=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True))
    F.run([x for x in (sorted_, row_map, out, host) if x is not None], d)
