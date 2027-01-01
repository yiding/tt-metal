# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The router tail's program (kernels/tiles.rs and rows.rs, safe Rust).

Two cores for each of the 16 tiles of experts, which share the rows and sort the tile's experts, then one core per row that merges the
row's lists: 32 + rows cores, 16 + rows for one or two rows. Where more than ten experts tie at the tenth place the weights are divided by
the sum of the ten, as the reference does. tools/route_rust_check.py compares experts and weights with float64.
"""

from __future__ import annotations

import os
import struct

import ttnn

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
SOURCES = {n: os.path.join(KDIR, f"{n}.rs") for n in ("tiles", "rows")}
TOP, TILES, EXPERTS = 10, 16, 512
PROGRAMS = rust_kept.Programs()


def unsupported(*, k: int, experts: int, rows: int) -> str | None:
    """What of this form the kernels don't have, or None: they have the ten best of 512 experts, with and without the expert cache's remap"""
    if k != TOP or experts != EXPERTS:
        return f"the {k} best of {experts}"
    if not 1 <= rows <= 16:
        return f"{rows} rows"
    return None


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


def row_args(kernel, *, rows: int, entry: int, host=None) -> list:
    """The arguments of the rows' cores. host: where a row's place is in the host's memory, or None on a card that doesn't send."""
    return [kernel.Args(row=r, entry=entry, host=host(r) if host is not None else None, from_=(kernel.From.Writers if r % 2 else kernel.From.Readers)()) for r in range(rows)]


def program(logits, bias_rep, ids, ws, *, scale: float, remap, mesh, host=None):
    """The ProgramDescriptor: the cores with tiles, then those of the rows. host: `row_args`', for a remap that sends to the host."""
    from models.demos.blackhole.nc95.tt.fused import resid

    rust = helper()
    T = int(tuple(logits.shape)[-2])
    lat, record, table = (remap.lat, remap.record, remap.table) if remap is not None else (None, None, None)
    form = 0 if remap is None else 1 if remap.host is None else 2
    width = lambda t: int(tuple(t.shape)[-1])  # noqa: E731
    tiles = kernel_of(rust, SOURCES["tiles"], ROWS=T, LINES=-(-T // 4))
    # Without the remap its constants only say how large buffers are that nothing uses.
    rows = kernel_of(rust, SOURCES["rows"], ROWS=T, SCALE=struct.unpack("<I", struct.pack("<f", scale))[0],
                       REMAP=form, LAT=width(lat) // 32 if remap is not None else 1,
                       RECORD=width(record) if record is not None else 8, TABLE=width(table) if remap is not None else 32)
    entry = remap.row if remap is not None else 0
    tensors = [dict(logits=logits, bias=bias_rep),
               dict(table=table, lat=lat, ids=ids, weights=ws, record=record)]
    n = TILES * len(shares(T))

    def cores():
        at = resid.cores_for(mesh, n + T)
        noc = [mesh.worker_core_from_logical_core(c) for c in at[n:]]
        noc = [(c.x, c.y) for c in noc]
        at = [(c.x, c.y) for c in at]
        return list(zip(at[:n], tile_args(tiles, noc, rows=T))), list(zip(at[n:], row_args(rows, rows=T, entry=entry, host=host)))

    def parts(of_tiles=None, of_rows=None):
        compute = lambda: ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)  # noqa: E731
        # Only card 0 sends, and the library wants to know that this program is for it.
        return [tiles.part(tensors[0], of_tiles, compute=compute()), rows.part(tensors[1], of_rows, compute=compute(), card=0 if host is not None else None)]

    # The cores follow from the rows and the mesh.
    return PROGRAMS.program(rust, mesh, (SOURCES["rows"], entry, *([host(0) if host is not None else None] if form == 2 else []), *rows.constants.values()), parts, cores)


def run(logits, bias_rep, *, scale: float, remap):
    mesh = logits.device()
    T = int(tuple(logits.shape)[-2])
    ids = fp.allocate([1, 1, 1, T * TOP], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    ws = fp.allocate([1, 1, T * TOP, 1], ttnn.float32, ttnn.TILE_LAYOUT, mesh)
    io = [logits, bias_rep, ids, ws] + ([remap.table, remap.lat] + [remap.record] * (remap.record is not None) if remap is not None else [])
    one = lambda host=None: program(logits, bias_rep, ids, ws, scale=scale, remap=remap, mesh=mesh, host=host)  # noqa: E731
    if remap is None or remap.host is None:
        todo = one()
    else:  # only card 0 sends, so each card has its own arguments
        todo = ttnn.MeshProgramDescriptor()
        for card in range(int(tuple(mesh.shape)[1])):
            at = ttnn.MeshCoordinate(0, card)
            todo[ttnn.MeshCoordinateRange(at, at)] = one(remap.host if card == 0 else None)
    fp.run_program(io, todo)
    for t in (ids, ws):
        t.update_tensor_topology(logits.tensor_topology())
    return ids, ws
