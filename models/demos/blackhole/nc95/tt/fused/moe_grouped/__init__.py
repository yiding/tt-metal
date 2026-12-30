# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 moe_grouped (N7 #2): the prefill routed experts of a row group as a grouped GEMM over the expert-sorted rows.

    out = routed(lat, idx, rl, w1, w2)      # fp32 TILE [1, 1, T, 768], this card's part of the sum

Each card has one half of the hidden columns of all 512 experts, so both do the same with other weights, and their results add up.

1. dispatch (kernels/count.rs, expert.rs, map.rs): the (token, slot) pairs sorted by expert (token order
   inside an expert, each expert from a row tile on), the (token, slot) -> sorted row map, and per GEMM core a job list
   (expert, first row tile, rows; longest jobs dealt first to the least loaded core). A job has at most 5 row tiles,
   fewer when there are few, so that a hot expert's rows spread over the cores. The sorted rows have room for all of a
   prompt piece's pairs, however they are spread;
2. GEMM (gemm.rs): one core per job at a time. Gate: x @ w1 (bf16 x bfp4_b, fp32 Dest, K ascending) -> bf16
   -> relu(c tanh(h / c))^2 in fp32 on the SFPU -> bf16 (round to nearest even); down:
   h @ w2 in one fp32 Dest accumulation (K ascending), times the row's routing weight (fp32, SFPU) -> fp32 sorted rows.
   The weights are in the banks as tt/fused/xlayout puts them, the tensors that decode's experts_idx reads;
3. combine (combine.rs): per token the top-k slots' weighted rows summed in slot
   order in fp32 on the SFPU -> ROW_MAJOR fp32 rows -> TILE.

With `cached` (tt/short_pass.py) the weights are an expert cache's slots: only pairs whose expert is in the cache are sorted and computed, and the combine
adds a row for each token that the host has computed from the others. Each of the three kernels that differ has a constant for it, so a program of its own.

There is no host sync on the top-k ids and no intermediate DRAM round trip for h.

A form that the kernels don't have is an error that names it (rust.py's unsupported_*). A prompt comes in pieces of 8192 (tt/model.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

NAME = "moe_grouped"
TOP_K, EXPERTS, LATENT = rust.SLOTS, rust.EXPERTS, rust.LATENT
HIDDEN = 2048  # of the 4096 hidden columns, on each card


# dispatch geometry (q38fn moe_grouped.geometry)
@dataclass(frozen=True)
class Geometry:
    rows: int  # row group, whole row tiles
    tokens: int  # real tokens (<= rows)
    columns: int  # GEMM cores (one job list each)
    chunk: int
    cores: int
    cap_tiles: int  # of the sorted rows

    @property
    def cap_rows(self) -> int:
        return self.cap_tiles * 32


def geometry(tokens: int, *, columns: int, cores: int = rust.CHUNKS, rows: int | None = None) -> Geometry:
    """rows (N32): the row group's rows (a fixed row form; default tokens tile-padded). Only the first `tokens` rows
    are routed (a run-time argument of the dispatch): pad rows cost no expert GEMM and combine to 0."""
    rows = -(-tokens // 32) * 32 if rows is None else -(-rows // 32) * 32
    assert tokens <= rows
    chunk = 32 * -(-rows // (32 * cores))
    # Room for all slots of all tokens: each expert's last tile row can have 31 rows without a token
    return Geometry(rows, tokens, columns, chunk, -(-rows // chunk), (TOP_K * rows + 31 * min(EXPERTS, TOP_K * rows)) // 32)


@dataclass
class Dispatch:
    geo: Geometry
    row_map: object  # uint32 [1, 1, rows, 16]
    sorted_tokens: object  # uint32 [1, 1, cap_tiles, 32]
    schedule: object  # uint32 [1, 1, columns, rust.JOBS_PAGE]


def _with(cached) -> dict:
    return {} if cached is None else dict(cached=cached)


def dispatch(idx, geo: Geometry, cached=None) -> Dispatch:
    """``idx``: the router's top-k ids, TILE ``[1, 1, T, 10]`` uint16 / uint32 (read in place)"""
    limit = 0  # map.rs chooses a job's row tiles by how many there are
    refuse(NAME, rust.unsupported_dispatch(idx, geo, limit, len(F.grid_cores(idx.device()))))
    return Dispatch(geo, *rust.dispatch(idx, geo, limit, **_with(cached)))


def gemm(lat_rm, d: Dispatch, rl, w1, w2, out_sorted, *, clamp: float, cached=None):
    """The experts' rows into ``out_sorted`` (ROW_MAJOR fp32 [cap_rows, 768], weighted). ``w1`` / ``w2``: xlayout.Banked"""
    refuse(NAME, rust.unsupported_gemm(lat_rm, rl, w1, w2, d.geo, clamp))
    rust.gemm(lat_rm, d, rl, w1, w2, out_sorted, **_with(cached))


def combine(out_sorted, d: Dispatch, out, cached=None):
    """The rows of ``out`` (ROW_MAJOR fp32 [rows, 768]) from ``out_sorted``"""
    refuse(NAME, rust.unsupported_combine((out_sorted, out, *([] if cached is None else [cached.host]))))
    rust.combine(out_sorted, d.row_map, out, **_with(cached))


# ---------------------------------------------------------------- the routed partial


def routed(lat, idx, rl, w1, w2, *, clamp: float, columns: int | None = None, keep=None,
           real: int | None = None, cached=None):
    """This card's part of the routed experts' sum. ``lat`` bf16 TILE ``[1, 1, T, 768]``; ``idx`` the router's top-k ids TILE
    ``[1, 1, T, 10]``; ``rl`` the routing weights fp32 TILE ``[1, 1, T, 512]`` (zeros off the top-k);
    ``w1`` / ``w2`` bfp4_b ``[1, 512, 768, 2048]`` / ``[1, 512, 2048, 768]``, this card's hidden columns, in the banks (xlayout.Banked). Returns fp32 TILE ``[1, 1, T, 768]``. ``keep`` (debug): a dict that receives the
    dispatch and the sorted rows instead of their deallocation. ``real`` (N32): only rows < real are routed (a fixed row
    form's real rows; the rest return 0). ``cached``: w1 / w2 are the slots of an expert cache. It has ``table`` and ``entry``, the row of the table that says
    where an expert is, ``host``, ROW_MAJOR fp32 ``[tp, 1, T, 768]``, ``front`` and ``real``: the other rows return 0; ``start(idx, rl, latent rows)``, called when these are on
    their way, and ``finish()``, called when the product is, after which ``host`` is written or on its way."""
    mesh = lat.device()
    T = int(tuple(lat.shape)[-2])
    have = EXPERTS if cached is None else int(tuple(w1.shape)[-3])
    assert tuple(w1.shape)[-3:] == (have, LATENT, HIDDEN) and tuple(w2.shape)[-3:] == (have, HIDDEN, LATENT), (tuple(w1.shape), tuple(w2.shape))
    assert int(tuple(rl.shape)[-1]) == EXPERTS and int(tuple(idx.shape)[-1]) == TOP_K  # the sorted rows have room for so many of a token
    g = mesh.compute_with_storage_grid_size()
    geo = geometry(T if real is None else real, columns=columns or g.x * g.y, rows=T)
    lat_rm = ttnn.to_layout(lat, ttnn.ROW_MAJOR_LAYOUT)
    if cached is not None:
        assert cached.real == geo.tokens and 0 <= cached.front < geo.tokens and int(tuple(cached.host.shape)[-2]) == geo.rows == T, (cached.front, cached.real, geo)
        cached.start(idx, rl, lat_rm)
    d = dispatch(idx, geo, **_with(cached))
    out_sorted = F.allocate((1, 1, geo.cap_rows, LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    out = F.allocate((1, 1, geo.rows, LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    gemm(lat_rm, d, rl, w1, w2, out_sorted, clamp=clamp, **_with(cached))
    if cached is not None:
        cached.finish()
    combine(out_sorted, d, out, **_with(cached))
    ttnn.deallocate(lat_rm)
    if keep is not None:
        keep.update(dispatch=d, sorted=out_sorted)
    else:
        for t in (out_sorted, d.row_map, d.sorted_tokens, d.schedule):
            ttnn.deallocate(t)
    o = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    ttnn.deallocate(out)
    if geo.rows != T:
        o = ttnn.slice(o, [0, 0, 0, 0], [1, 1, T, LATENT])
    return o
