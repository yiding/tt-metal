# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The router tail's kernels in safe Rust (kernels/tiles.rs and rows.rs), for moe_route.run with NC95_ROUTE_RUST=1.

Same tensors as the C++ kernels, on other cores: two for each of the 16 tiles of experts, which share the rows and sort
the tile's experts, then one core per row that merges the row's lists: 32 + rows cores, 16 + rows for one or two rows. The experts are the same, ties included. The weights are not bit-identical: score / sum of the
ten * scale is rounded in another way, and where more than ten experts tie at the tenth place the C++ kernels divide by
the sum of all of them, this one by that of the ten, as the reference does. tools/route_rust_check.py compares both with
float64.

It needs tt-metal's Rust toolchain: TT_METAL_RUST_TOOLCHAIN=DIR and DIR/python in PYTHONPATH.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("tiles", "rows")}
TOP, TILES, EXPERTS = 10, 16, 512
# How many programs each path launched (or recorded into a trace) in this process, and why the C++ path ran with the
# switch on: a job reads it to prove which kernel its numbers belong to.
RAN = {"rust": 0, "cpp": 0, "cpp_because": {}}


def enabled() -> bool:
    v = os.environ.get("NC95_ROUTE_RUST", "0")
    if v not in ("0", "1"):
        raise ValueError(f"NC95_ROUTE_RUST={v!r}: 0 (default, the C++ kernels) or 1")
    return v == "1"


def helper():
    """The module ttnn_rust of the toolchain. Imported only here, so with the switch off nothing needs it."""
    root = os.environ.get("TT_METAL_RUST_TOOLCHAIN")
    if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
        raise RuntimeError("NC95_ROUTE_RUST=1 needs TT_METAL_RUST_TOOLCHAIN to be tt-metal's toolchain for Rust "
                           f"kernels (a folder with bin/tt-rust-kernel), it is {root!r}")
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"NC95_ROUTE_RUST=1 needs the toolchain's Python module ttnn_rust: put {root}/python into "
                           f"PYTHONPATH ({e})") from e
    return ttnn_rust


def unsupported(*, k: int, experts: int, rows: int, dense: bool, no_lat: bool, zones: bool, cores) -> str | None:
    """Why this form takes the C++ path, or None. The kernels have the served forms: the ten best of 512 experts, only
    the slots' weights, with and without the expert cache's remap; and none of the C++ kernels' check builds. A caller
    that asks for a number of C++ cores gets them."""
    if k != TOP or experts != EXPERTS:
        return f"the {k} best of {experts}"
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    if dense:
        return "dense weights"
    if no_lat:
        return "NC95_ROUTE_REMAP_NO_LAT"
    if zones:
        return "NC95_ROUTE_ZONES"
    if cores is not None:
        return f"cores={cores}"
    return None


def select(**form) -> bool:
    """Whether this call runs the Rust kernels; counts it in RAN."""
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


def shares(rows: int) -> list:
    """Who sends which rows to their cores: for each of a tile's two cores (the reader's rows, the writer's rows). Row r
    is processor r % 4's, so each has at most ceil(rows / 4). One or two rows need no second core."""
    of = [list(range(i, rows, 4)) for i in range(4)]
    return [(of[0], of[1]), (of[2], of[3])][: 1 if rows <= 2 else 2]


def tile_args(kernel, noc, *, rows: int) -> list:
    """The arguments of the cores with tiles, tile after tile. noc: the cores of the rows on the NoC."""
    bits = lambda which: sum(1 << r for r in which)  # noqa: E731
    return [kernel.Args(tile=tile, by_reader=bits(a), to=[(i, 1, tile, [noc[r]]) for i, r in enumerate(a)],
                        by_writer=bits(b), to2=[(i, 1, tile, [noc[r]]) for i, r in enumerate(b)])
            for tile in range(TILES) for a, b in shares(rows)]


def row_args(kernel, *, rows: int, entry: int) -> list:
    """The arguments of the rows' cores."""
    return [kernel.Args(row=r, entry=entry, from_=(kernel.From.Writers if r % 2 else kernel.From.Readers)()) for r in range(rows)]


class Plan:
    """A program that was built once. Only its tensors' addresses and numbers of pages change from call to call, and they
    are only in the common run-time arguments, a pair for each tensor: the same list for the three kernels of a part, which
    are next to each other. What the library checks when it builds a program (links, arguments) depends on nothing else, so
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
    """build()'s program for these addresses (one list per part), from the plan under `key`, which has to hold all else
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
            raise RuntimeError(f"moe_route's planned program is not the one that a new build gives: {key[:3]}")
    return desc


def program(logits, bias_rep, card_off, ids, ws, *, e_local: int, scale: float, remap, mesh):
    """The ProgramDescriptor: the cores with tiles, then those of the rows."""
    from models.demos.blackhole.nc95.tt.fused import resid

    rust = helper()
    T = int(tuple(logits.shape)[-2])
    lat, record, table = (remap.lat, remap.record, remap.table) if remap is not None else (None, None, None)
    width = lambda t: int(tuple(t.shape)[-1])  # noqa: E731
    tiles = rust.kernel(SOURCES["tiles"], ROWS=T, LINES=-(-T // 4))
    # Without the remap its constants only say how large buffers are that nothing uses.
    rows = rust.kernel(SOURCES["rows"], ROWS=T, LOCAL=e_local, SCALE=struct.unpack("<I", struct.pack("<f", scale))[0],
                       REMAP=int(remap is not None), LAT=width(lat) // 32 if remap is not None else 1,
                       RECORD=width(record) if remap is not None else 8, TABLE=width(table) if remap is not None else 32)
    entry = remap.row if remap is not None else 0
    tensors = [dict(logits=logits, bias=bias_rep),
               dict(first=card_off if remap is None else None, table=table, lat=lat, ids=ids, weights=ws, record=record)]
    n = TILES * len(shares(T))

    def build():
        cores = resid.cores_for(mesh, n + T)
        noc = [mesh.worker_core_from_logical_core(c) for c in cores[n:]]
        noc = [(c.x, c.y) for c in noc]
        at = [(c.x, c.y) for c in cores]
        compute = lambda: ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)  # noqa: E731
        return rust.fused([
            tiles.part(tensors[0], list(zip(at[:n], tile_args(tiles, noc, rows=T))), compute=compute()),
            rows.part(tensors[1], list(zip(at[n:], row_args(rows, rows=T, entry=entry))), compute=compute())])

    # The library's checks of the tensors, in each call, and all that the program takes from them: the compile-time
    # arguments (page sizes, layouts, places) and the addresses with the numbers of pages. The cores follow from
    # the rows and the mesh.
    args = [rust.safe_program.tensor_args(k.KERNEL, t) for k, t in zip((tiles, rows), tensors)]
    key = (SOURCES["rows"], entry, *rows.constants.values(), *(w for compile_time, _ in args for w in compile_time))
    return planned(build, key, [addresses for _, addresses in args], mesh)


def run(logits, bias_rep, card_off, *, e_local: int, scale: float, remap):
    """As moe_route.run_mc with dense=False: (None, ids, ws)."""
    mesh = logits.device()
    T = int(tuple(logits.shape)[-2])
    ids = fp.allocate([1, 1, 1, T * TOP], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    ws = fp.allocate([1, 1, T * TOP, 1], ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    io = [logits, bias_rep, card_off, ids, ws] + ([remap.table, remap.lat, remap.record] if remap is not None else [])
    fp.run_program(io, program(logits, bias_rep, card_off, ids, ws, e_local=e_local, scale=scale, remap=remap, mesh=mesh))
    for t in (ids, ws):
        t.update_tensor_topology(logits.tensor_topology())
    return None, ids, ws
