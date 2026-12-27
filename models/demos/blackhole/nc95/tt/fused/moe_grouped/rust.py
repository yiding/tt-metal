# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped's programs in safe Rust, for routed() with NC95_MOE_GROUPED_RUST (default 0, the server's
dispatch,gemm,combine): the dispatch (kernels/count.rs, expert.rs and map.rs), gemm.rs and combine.rs, with the C++ kernels' pages,
so that each step can be the one or the other. gemm.rs wants the dispatch in Rust too, which knows the best length of a job.

One program serves all sizes of a prompt (count.rs: one for each width of the ids): rows, chunks, capacity and rounds are
run-time arguments, as are the page counts of the tensors, and all programs have the same cores.

A program is kept and used again (the library's `kept`): a call writes its tensors and its numbers, which are arguments that all
cores share. What it is kept under: the kernel, its constants and its cores, never a size.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH. The toolchain f57164a or later (shared arguments).
"""

from __future__ import annotations

import functools
import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SWITCH = "NC95_MOE_GROUPED_RUST"
STEPS = ("dispatch", "gemm", "combine")
# How many calls of each step each path launched (or recorded into a trace) in this process, and why the C++ path ran with
# the switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in STEPS}
PLANS, PLANS_MAX = fp.MeshCache(), 256
STATS = {"built": 0, "used_again": 0, "checked": 0}
# kernels/pages.rs and map.rs
SLOTS, EXPERTS, LIST, CHUNKS, CHUNK, RUNS, JOBS_PAGE, MOST, CAPACITY = 10, 512, 960, 110, 96, 112, 784, 64, 2048
LATENT = 768  # combine.rs, gemm.rs
JOB, LIMIT = 3, 16.0  # gemm.rs: tile rows of a job at most, and relu_square.rs
IDS = {ttnn.uint16: 2, ttnn.uint32: 4}  # bytes of an id; the model's router (ttnn.topk) gives uint32


def wanted() -> tuple:
    """The steps that the switch names: 0 (default) none, 1 all, or a list, as the server's `dispatch,gemm,combine`"""
    v = os.environ.get(SWITCH, "0")
    if v in ("0", "1"):
        return STEPS if v == "1" else ()
    names = tuple(v.split(","))
    if set(names) - set(STEPS):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the C++ kernels), 1, or a list of {', '.join(STEPS)} (the server's: dispatch,gemm,combine)")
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


def program(name: str, tensors: dict, constants: dict, numbers: dict, cores, mesh, compute=None):
    """The ProgramDescriptor of kernels/NAME.rs on these cores: each has its place in the list as argument `core`, and the call's
    numbers are shared arguments, which are written once for all cores. QWEN38_FUSED_PLANS as for q38fn's plans: on (default), off,
    or check (each call's program is compared with a new one)."""
    rust, source = helper(), os.path.join(KDIR, f"{name}.rs")
    k, cores = rust.kernel(source, **constants), cores if isinstance(cores, Cores) else Cores(cores)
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
    """As map.rs with limit 0: the most tile rows of a job in a round with this many tile rows. Up to `columns` each can have a core of its own,
    up to twice as many each two; measured from 32 to 8192 rows (note 2026-12-27 - nc95 moe_grouped in rust)"""
    return 1 + (tiles > columns) + (tiles > 2 * columns)


def most_jobs(geo, limit: int) -> int:
    """No column has more jobs than this, whatever the tokens are. limit: as for `dispatch`"""
    ends = {limit: geo.cap_tiles} if limit else {1: min(geo.columns, geo.cap_tiles), 2: min(2 * geo.columns, geo.cap_tiles), JOB: geo.cap_tiles}
    return max(tiles // job for job, tiles in ends.items()) // geo.columns + geo.local_experts // geo.columns + 3


def unsupported_dispatch(idx, geo, limit: int, sched_words: int, top_k: int, cores: int) -> str | None:
    """Why this form takes the C++ path, or None. cores: of the grid"""
    if idx.layout != ttnn.TILE_LAYOUT or idx.dtype not in IDS:
        return f"ids in {idx.dtype}, {idx.layout}"
    if top_k != SLOTS or sched_words != JOBS_PAGE:
        return f"top {top_k}, {sched_words} numbers for a column"
    if not 0 <= limit <= 4 or geo.columns > CHUNKS:
        return f"jobs of {limit} tile rows for {geo.columns} columns"
    if geo.local_experts % 16 or not 0 < geo.local_experts <= 256:
        return f"{geo.local_experts} experts"
    if geo.chunk > CHUNK or geo.cores > min(CHUNKS, cores) or geo.rows >= 1 << 16 or geo.cap_tiles >= CAPACITY:
        return f"{geo.rows} rows in chunks of {geo.chunk}, capacity {geo.cap_tiles}"
    if most_jobs(geo, limit) > MOST:
        return f"{geo.columns} columns for {geo.cap_tiles} tile rows"
    return None


def dispatch(idx, owner, geo, limit: int, cores: int | None = None):
    """As moe_grouped.dispatch: (row map, sorted tokens, jobs, rounds), the same pages if the limit is the same. limit: of a job's tile rows, 0: map.rs chooses.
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
                dict(LOCAL=E),
                dict(cores=len(at), chunks=geo.cores, chunk=geo.chunk, rows=geo.rows, capacity=geo.cap_tiles, rounds=geo.max_passes, columns=geo.columns, limit=limit), at, mesh)
    F.run([hist, lists, runs, *out], d)
    for t in (hist, lists, runs):
        ttnn.deallocate(t)
    return out


# ---------------------------------------------------------------- the experts' product


def unsupported_gemm(lat_rm, routing, w1, w2, geo, sched_words: int, clamp: float, hifi3: bool) -> str | None:
    """Why this form takes the C++ path, or None. w1, w2: as moe_grouped.gemm has them, in banks or not"""
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    if not (isinstance(w1, XL.Banked) and isinstance(w2, XL.Banked)):
        return "weights that aren't in banks"
    a, b = w1.layout, w2.layout
    if (a.BW, a.KS, a.order) != (1, 1, 0) or (b.BW, b.KS, b.order) != (1, 4, 0):
        return f"weights in the banks as {a}, {b}"
    if (lat_rm.dtype, lat_rm.layout) != (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT) or (routing.dtype, routing.layout) != (ttnn.float32, ttnn.TILE_LAYOUT):
        return f"latent rows in {lat_rm.dtype}, routing weights in {routing.dtype}"
    if clamp != LIMIT or not hifi3 or sched_words != JOBS_PAGE:
        return f"limit {clamp}, {'' if hifi3 else 'not '}HiFi3, {sched_words} numbers for a column"
    if geo.local_experts % 32 or geo.columns > CHUNKS:
        return f"{geo.local_experts} experts, {geo.columns} columns"
    return None


def gemm(lat_rm, d, routing, w1, w2, out_sorted, round_: int):
    """As moe_grouped.gemm: the sorted rows of this round. A core for each column of jobs"""
    from models.demos.blackhole.nc95.tt import fused as F

    mesh, geo = lat_rm.device(), d.geo
    tensors = dict(latent=lat_rm, jobs=d.schedule, tokens=d.sorted_tokens, routing=routing, w1=w1.t, w2=w2.t, sorted=out_sorted)
    p = program("gemm", tensors, dict(LOCAL=geo.local_experts),
                dict(columns=geo.columns, round=round_, rounds=geo.max_passes, rows=geo.rows, capacity=geo.cap_tiles), grid(mesh, geo.columns), mesh,
                compute=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True))
    F.run([*tensors.values()], p)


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
