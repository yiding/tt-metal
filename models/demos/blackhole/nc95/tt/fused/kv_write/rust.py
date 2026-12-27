# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""kv_write in safe Rust, with `kv` (the rows of a step, kernels/rows.rs) and `chunk_rows`, `tile_rows`, `keep_front` (the rows of
a prompt) in NC95_SMALL_RUST (small_rust.py): the same bytes in the caches.

A step's rows: one program for each number of lanes, for any number of rows, with all lanes in it. C++ needs a program for each number of
rows, and two of them for four lanes. A prompt's: one program for each tensor width and each number of cores, as in C++.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, small_rust

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
KERNEL, CHUNK_ROWS, TILE_ROWS, KEEP_FRONT = (os.path.join(KERNELS, f"{n}.rs") for n in ("rows", "chunk_rows", "tile_rows", "keep_front"))
LANES, INPUTS, NONE = 4, 3, 0xFFFFFFFF  # those of the kernel


def form(lanes, rows: int):
    """What `program` needs of kv_write.run_lanes' arguments, or why the kernel can't do it."""
    if len(lanes) > LANES:
        return f"{len(lanes)} lanes"
    inputs, column, first = [], [], []
    caches, limit, paged, packed, views = [], [], 0, [], []
    for l, (pairs, _, row0) in enumerate(lanes):
        first.append(int(row0))
        tiles, col, pack, pack_pv = [None] * INPUTS, [NONE] * INPUTS, None, None
        for x, cache, *more in pairs:
            col0, pv = (*more, None, None)[:2]
            i = next((i for i, y in enumerate(inputs) if y is x), None)
            if i is None:
                i = len(inputs)
                if l or i == INPUTS:
                    return "other inputs"
                inputs.append(x)
            if int(tuple(x.shape)[-2]) > 32 or not 1 <= rows <= int(tuple(x.shape)[-2]) - row0:
                raise ValueError(f"kv_write: rows {row0} to {row0 + rows - 1} of {tuple(x.shape)}")
            if col0 is None:
                if tiles[i] is not None or int(tuple(cache.shape)[-1]) != int(tuple(x.shape)[-1]):
                    return "two caches for an input"
                tiles[i] = (cache, int(tuple(cache.shape)[-2]) if pv is None else int(pv.rows))
                paged |= (pv is not None) << (l * INPUTS + i)
            else:
                if col[i] != NONE or (pack is not None and pack is not cache):
                    return "two packed caches for an input"
                pack, pack_pv, col[i] = cache, pv, int(col0) // 2
            if pv is not None:
                views.append((l, pv))
        if any(t is None for t in tiles[: len(inputs)]):
            return "an input without a cache"
        if l and (col != column or (pack is None) != (packed[0] is None) or (pack_pv is None) != (not pack_paged)):
            return "lanes of different forms"
        column, pack_paged = col, pack_pv is not None
        caches += [None if t is None else t[0] for t in tiles]
        limit += [0 if t is None else t[1] for t in tiles]
        packed.append(pack)
    table, entry, shift = None, [0] * LANES, 0
    for l, pv in views:
        if table is not None and (pv.table is not table or int(pv.lbs) != shift):
            return "two page tables"
        table, shift, entry[l] = pv.table, int(pv.lbs), int(pv.lane)
    rest = LANES - len(lanes)
    tensors = dict(inputs=inputs + [None] * (INPUTS - len(inputs)), position=[pos for _, pos, _ in lanes] + [None] * rest,
                   caches=caches + [None] * (rest * INPUTS), packed=packed + [None] * rest, table=table)
    shared = dict(inputs=len(inputs), lanes=len(lanes), rows=int(rows), first=first + [0] * rest, column=column,
                  limit=limit + [0] * (rest * INPUTS), paged=paged, pages=pack_paged, entry=entry, shift=shift)
    return tensors, shared


def program(form):
    """(all tensors with a cache at the end, the ProgramDescriptor)"""
    tensors, shared = form
    mesh, table = tensors["inputs"][0].device(), tensors["table"]
    tiles = sum(int(tuple(x.shape)[-1]) // 32 for x in tensors["inputs"] if x is not None) * shared["lanes"]
    cores = -(-tiles // 2)
    args = lambda: [((c.x, c.y), {"core": i}) for i, c in enumerate(resid.cores_for(mesh, cores))]  # noqa: E731
    constants = dict(TABLE=16 if table is None else int(tuple(table.shape)[-1]))
    made = small_rust.program(KERNEL, constants, tensors, shared, cores, args, mesh)
    # As in C++ the last one is the last cache of the last lane: generic_op gives it the topology of the first one
    order = [*tensors["inputs"], *tensors["position"], table, *tensors["caches"], *tensors["packed"]]
    return [t for i, t in enumerate(order) if t is not None and all(t is not x for x in order[:i])], made


def _through(pv):
    """(constants, the page table, shared arguments) for a cache that is a lane's own (None) or its view of a pool"""
    if pv is None:
        return dict(TABLE=16), None, dict(paged=False, entry=0, shift=0)
    return dict(TABLE=int(pv.width)), pv.table, dict(paged=True, entry=int(pv.lane), shift=int(pv.lbs))


def _run(source, name: str, cores: int, tensors: dict, shared: dict, pv, target):
    from models.demos.blackhole.nc95.tt import fused as F

    constants, table, places = _through(pv)
    mesh = target.device()
    args = lambda: [((w.core.x, w.core.y), {name: w.index}) for w in F.grid_cores(mesh, cores)]  # noqa: E731
    made = small_rust.program(source, constants, {**tensors, "table": table}, {**shared, **places}, cores, args, mesh)
    return F.run([t for t in (*tensors.values(), table) if t is not None and t is not target] + [target], made)


def chunk_rows(k, v, kvp, pos: int, T: int, lo: int, pv, cores: int):
    return _run(CHUNK_ROWS, "core", cores, dict(v=v, k=k, packed=kvp), dict(cores=cores, start=int(pos), lo=int(lo), end=int(T)), pv, kvp)


def tile_rows(x, cache, pos: int, rows: int, pv, cores: int):
    shared = dict(cores=cores, columns=int(tuple(x.padded_shape)[-1]) // 32, rows=rows // 32, start=pos // 32)
    return _run(TILE_ROWS, "core", cores, dict(x=x, cache=cache), shared, pv, cache)


def keep_front(x, cache, pos: int, front: int, pv):
    columns = int(tuple(x.padded_shape)[-1]) // 32
    return _run(KEEP_FRONT, "column", columns, dict(x=x, cache=cache), dict(columns=columns, start=pos // 32, rows=int(front)), pv, cache)
