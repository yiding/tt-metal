# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The switch of the DSA's selection for all lanes in one program in safe Rust, NC95_DSA_SELECT_RUST: 0 (default) = one
topk_large_indices and one page_rows.translate per lane.

The rows differ from those of the C++ path, but only in which of several equal scores they have and in what order: here
that follows from the positions alone (deal.py), there also from the number of cores."""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused.dsa_select import deal

SWITCH = "NC95_DSA_SELECT_RUST"
KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
# How many selections of a call's lanes each path launched (or recorded into a trace) in this process, and why the C++ path
# ran with the switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}


def enabled() -> bool:
    v = os.environ.get(SWITCH, "0")
    if v not in ("0", "1"):
        raise ValueError(f"{SWITCH}={v!r}: 0 (default, the ops) or 1")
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


def dealer(positions, cores, *, rows: int, chunks: int, mesh):
    """The part of the program in which the last of `cores` reads the lanes' positions (int32 [1] of each one's first row),
    deals out the others, and tells them (kernels/dealer.rs)."""
    rust, n = helper(), len(cores) - 1
    k = rust.kernel(os.path.join(KDIR, "dealer.rs"), LANES=len(positions), ROWS=rows, CORES=n, CHUNKS=chunks)
    to = [(c.x, c.y) for c in map(mesh.worker_core_from_logical_core, cores[:-1])]
    rects = [(*a, *b, (b[0] - a[0] + 1) * (b[1] - a[1] + 1)) for a, b in rust.safe_program.rectangles(to)]
    return k.part({"positions": lane_list(positions)}, [((cores[-1].x, cores[-1].y), k.Args(to=(to, rects)))])


def lane_list(tensors) -> list:
    """a kernel's list of tensors, one per lane: None for lanes that aren't there"""
    return [*tensors, *[None] * (deal.LANES - len(tensors))]


def lane_tensors(name: str, tensors) -> dict:
    """a kernel's tensors NAME0 to NAME3, None for lanes that aren't there"""
    return {f"{name}{l}": tensors[l] if l < len(tensors) else None for l in range(deal.LANES)}


def core_args(kernel, noc, *, pages, first) -> list:
    """The arguments of the cores that select. noc: these cores on the NoC. A core's partners are the same in both trees and
    at all positions (deal.peers); which of them send in a step follows from the positions. pages: each lane's page of the
    page table, first: that of its first row in its output."""
    fill = lambda x: [*x, *[0] * (deal.LANES - len(x))]  # noqa: E731
    out = []
    for i in range(len(noc)):
        senders, to = deal.peers(i, len(noc))
        to = None if to is None else (noc[to[0]], to[1])
        senders = [noc[c] for c in senders]
        out.append(kernel.Args(core=i, pages=fill(pages), first=fill(first), runs=senders, blocks=senders, run=to, block=to))
    return out


def program(lanes, *, mesh, cores=None, defines=()):
    """The ProgramDescriptor. lanes: (scores bf16 row-major [1, 1, rows, width], positions int32 [1] of the lane's first row,
    PageView, output uint32 row-major [1, 1, n, 2048], the output's row for its first one) of each. All have the same shapes
    and one page table. defines: `unsorted` for the simulator, which can't sort."""
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid
    from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

    rust = helper()
    scores, positions, views, outs, first = (list(x) for x in zip(*lanes))
    rows, width = (int(x) for x in tuple(scores[0].shape)[-2:])
    assert all(tuple(s.shape) == tuple(scores[0].shape) for s in scores), [tuple(s.shape) for s in scores]
    assert all(v.table is views[0].table for v in views), "the lanes have different page tables"
    pages = [v.lane for v in views]
    form = dict(LANES=len(lanes), ROWS=rows, CHUNKS=width // deal.K)
    k = rust.kernel(os.path.join(KDIR, "select.rs"), **form, WIDTH=width, TABLE=views[0].width)
    tensors = {"scores": lane_list(scores), "table": views[0].table, **lane_tensors("o", outs)}
    told = {"positions": lane_list(positions)}
    if cores is None:
        cores = resid.cores_for(mesh, cores_of(mesh))

    def build():
        noc = [(c.x, c.y) for c in map(mesh.worker_core_from_logical_core, cores[:-1])]
        # Runs need all of Dst, and 32 bits for a score with its place.
        compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
        at = [(c.x, c.y) for c in cores[:-1]]
        return rust.fused([k.part(tensors, list(zip(at, core_args(k, noc, pages=pages, first=first))), compute=compute, defines=list(defines)),
                           dealer(positions, cores, rows=rows, chunks=width // deal.K, mesh=mesh)])

    d = rust.kernel(os.path.join(KDIR, "dealer.rs"), LANES=len(lanes), ROWS=rows, CORES=len(cores) - 1, CHUNKS=width // deal.K)
    args = [rust.safe_program.tensor_args(x.KERNEL, t) for x, t in ((k, tensors), (d, told))]
    key = (os.path.join(KDIR, "select.rs"), len(cores), *k.constants.values(), *pages, *first, *defines, *(w for compile_time, _ in args for w in compile_time))
    return planned(build, key, [addresses for _, addresses in args], mesh)


def run(lanes, *, mesh, cores=None, defines=()):
    """Selects for all lanes (as for `program`) into their outputs."""
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    io, seen = [], set()
    for t in (x for s, p, v, o, _ in lanes for x in (s, p, v.table)):
        if id(t) not in seen:
            seen.add(id(t))
            io.append(t)
    outs = []
    for _, _, _, o, _ in lanes:
        if id(o) not in seen:
            seen.add(id(o))
            outs.append(o)
    topology = lanes[0][0].tensor_topology()
    fp.run_program(io + outs, program(lanes, mesh=mesh, cores=cores, defines=defines))
    for o in outs:
        o.update_tensor_topology(topology)


def pool_rows(scores, positions, views, calls):
    """Each call's pool rows (uint32 row-major [1, 1, rows, 2048]) for sparse_attend, or None: then the ops have to do it.
    scores, positions, views: of each lane, as for `program`, but the positions as DevPos.i32, a tensor for each row, and the
    view None if the lane has no pages. calls: call_plan's. With the switch off nothing is looked at."""
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    import ttnn

    if not enabled():
        RAN["cpp"] += 1
        return None
    mesh = scores[0].device()
    rows, width = (int(x) for x in tuple(scores[0].shape)[-2:])
    paged = all(v is not None for v in views)
    if not select(lanes=len(scores), rows=rows, width=width, paged=paged, block_rows=views[0].bs if paged else 0, cores=cores_of(mesh),
                  alike=all(tuple(s.shape) == tuple(scores[0].shape) for s in scores) and len({id(v and v.table) for v in views}) == 1):
        return None
    outs = [fp.allocate([1, 1, n, deal.K], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh) for _, n, _ in calls]
    run([(scores[l], positions[l][0], views[l], o, l * rows - row0) for o, (row0, _, lanes) in zip(outs, calls) for l in lanes], mesh=mesh)
    return outs


def unsupported(*, lanes: int, rows: int, width: int, paged: bool, block_rows: int, cores: int, alike: bool = True) -> str | None:
    """Why this form takes the C++ path, or None. width: positions that the score tensor has room for. cores: all, with the
    dealer. alike: the lanes' scores have one shape, and one page table"""
    if not alike:
        return "lanes of different shapes"
    if not paged:
        return "no page table"
    if block_rows != deal.K:
        return f"pages of {block_rows} rows"
    if width % deal.K or not deal.K <= width <= 4 * deal.BLOCK * deal.K:
        return f"{width} positions"
    if not 1 <= lanes <= deal.LANES:
        return f"{lanes} lanes"
    if lanes * rows << deal.bits(deal.blocks_of(width // deal.K)) > cores - 1:  # a core for each block of each row
        return f"{lanes} x {rows} rows on {cores} cores"
    return None


def cores_of(mesh) -> int:
    g = mesh.compute_with_storage_grid_size()
    return g.x * g.y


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
