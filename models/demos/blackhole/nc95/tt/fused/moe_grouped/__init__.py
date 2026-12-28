# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 moe_grouped (N7 #2): the prefill routed experts of a row group as a grouped GEMM over the expert-sorted rows.

    out = routed(lat, idx, rl, owner, w1, w2)      # fp32 TILE [1, 1, T, 768], this card's experts

1. dispatch (kernels/count.rs, expert.rs, map.rs): the card's (token, slot) pairs sorted by local expert (token order
   inside an expert, each expert from a row tile on), the (token, slot) -> sorted row map, per GEMM core a job list
   (expert, first row tile, rows; longest jobs dealt first to the least loaded core) and the pass table (capacity
   passes; one pass in practice). A job has at most 3 row tiles, 1 or 2 when there are few, so that a hot expert's
   rows spread over the cores;
2. GEMM (gemm.rs): one core per job at a time. Gate: x @ w1 (bf16 x bfp4_b, fp32 Dest, K ascending) -> bf16 (the
   composed path's matmul output) -> relu(c tanh(h / c))^2 in fp32 on the SFPU -> bf16 (round to nearest even); down:
   h @ w2 in one fp32 Dest accumulation (K ascending), times the row's routing weight (fp32, SFPU) -> fp32 sorted rows.
   The weights are in the banks as tt/fused/xlayout puts them, the tensors that decode's experts_idx reads;
3. combine (combine.rs): per token the top-k slots' weighted rows (zeros for the other card's slots) summed in slot
   order in fp32 on the SFPU -> ROW_MAJOR fp32 rows -> TILE.

The composed reference is ``MoELayer.experts_grouped`` (host bucket plan + embedding gathers + two sparse_matmuls +
relu^2 + hi/lo gathers + weighted sum). Here: no host sync on the top-k ids, no intermediate DRAM round trips for h,
and the fp32 rows are not split into bf16 halves (the composed gather keeps ~16 mantissa bits of each expert row).

A form that the kernels don't have is an error that names it (rust.py's unsupported_*). The largest pass has about 9,500
rows; a prompt comes in pieces of 8192 (tt/model.py).

A card has either some of the experts, or of all of them the same half of the hidden columns: then w1 is [512, 768, 2048], w2 [512, 2048, 768],
`rl` the routing weights of all experts, and the result this half's part of the sum. The sorted rows then have room for all
of a token's slots, so there is one pass.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

NAME = "moe_grouped"
TOP_K, LATENT = rust.SLOTS, rust.LATENT
HIDDEN = 4096
CAPACITY_FACTOR = float(os.environ.get("NC95_MG_CAP", "6"))  # sorted-rows capacity ~ this x rows (tests: small -> passes)


# dispatch geometry (q38fn moe_grouped.geometry)
@dataclass(frozen=True)
class Geometry:
    rows: int  # row group, whole row tiles
    tokens: int  # real tokens (<= rows)
    local_experts: int
    columns: int  # GEMM cores (one job list each)
    chunk: int
    cores: int
    cap_tiles: int
    max_passes: int

    @property
    def cap_rows(self) -> int:
        return self.cap_tiles * 32


def geometry(tokens: int, *, local_experts: int, columns: int, cores: int = rust.CHUNKS,
             rows: int | None = None) -> Geometry:
    """rows (N32): the row group's rows (a fixed row form; default tokens tile-padded). Only the first `tokens` rows
    are routed (a run-time argument of the dispatch): pad rows cost no expert GEMM and combine to 0."""
    rows = -(-tokens // 32) * 32 if rows is None else -(-rows // 32) * 32
    assert tokens <= rows
    chunk = 32 * -(-rows // (32 * cores))
    n = -(-rows // chunk)
    if local_experts == rust.EXPERTS:
        # All slots of all tokens are here: each expert's last tile row can have 31 rows without a token
        return Geometry(rows, tokens, local_experts, columns, chunk, n, (TOP_K * rows + 31 * min(local_experts, TOP_K * rows)) // 32, 1)
    # about CAPACITY_FACTOR x rows (at least one chunk's top_k pairs), plus one pad row tile per expert
    cap_tiles = max(int(-(-CAPACITY_FACTOR * rows // 32)), TOP_K * chunk // 32) + local_experts
    m = (cap_tiles - local_experts) * 32 // (TOP_K * chunk)
    if m < 1:
        raise ValueError(f"capacity {cap_tiles} row tiles cannot hold one {chunk}-token chunk")
    return Geometry(rows, tokens, local_experts, columns, chunk, n, cap_tiles, -(-n // m))


@dataclass
class Dispatch:
    geo: Geometry
    row_map: object  # uint32 [1, 1, rows, 16]
    sorted_tokens: object  # uint32 [1, 1, max_passes * cap_tiles, 32]
    schedule: object  # uint32 [1, 1, max_passes * columns, rust.JOBS_PAGE]
    passes: object  # uint32 [1, 1, max_passes, 16]


def dispatch(idx, owner, geo: Geometry) -> Dispatch:
    """``idx``: the router's top-k ids, TILE ``[1, 1, T, 10]`` uint16 / uint32 (read in place); ``owner`` uint16
    ROW_MAJOR ``[1, 512]`` (nonzero: this card's experts, ascending = local 0..)."""
    limit = 0  # map.rs chooses a job's row tiles by how many there are
    refuse(NAME, rust.unsupported_dispatch(idx, geo, limit, len(F.grid_cores(idx.device()))))
    return Dispatch(geo, *rust.dispatch(idx, owner, geo, limit))


def gemm(lat_rm, d: Dispatch, rl, w1, w2, out_sorted, *, pass_index: int, clamp: float):
    """Pass ``pass_index``'s expert rows into ``out_sorted`` (ROW_MAJOR fp32 [cap_rows, 768], weighted). ``w1`` / ``w2``: xlayout.Banked"""
    refuse(NAME, rust.unsupported_gemm(lat_rm, rl, w1, w2, d.geo, clamp))
    rust.gemm(lat_rm, d, rl, w1, w2, out_sorted, pass_index)


def combine(out_sorted, d: Dispatch, out, *, pass_index: int):
    """The rows of round `pass_index` of ``out`` (ROW_MAJOR fp32 [rows, 768]) from ``out_sorted``"""
    refuse(NAME, rust.unsupported_combine((out_sorted, out)))
    rust.combine(out_sorted, d.row_map, d.passes, out, pass_index)


# ---------------------------------------------------------------- the routed partial


def routed(lat, idx, rl, owner, w1, w2, *, clamp: float, columns: int | None = None, keep=None,
           real: int | None = None):
    """This card's routed expert sum. ``lat`` bf16 TILE ``[1, 1, T, 768]``; ``idx`` the router's top-k ids TILE
    ``[1, 1, T, 10]``; ``rl`` this card's routing weights fp32 TILE ``[1, 1, T, E_local]`` (zeros off the top-k);
    ``owner`` uint16 ROW_MAJOR ``[1, 512]``; ``w1`` / ``w2`` bfp4_b ``[1, E_local, 768, 4096]`` /
    ``[1, E_local, 4096, 768]`` in the banks (xlayout.Banked), or halves of all 512. Returns fp32 TILE ``[1, 1, T, 768]``. ``keep`` (debug): a dict that receives the
    dispatch and the sorted rows instead of their deallocation. ``real`` (N32): only rows < real are routed (a fixed row
    form's real rows; the rest return 0)."""
    mesh = lat.device()
    T = int(tuple(lat.shape)[-2])
    E = int(tuple(w1.shape)[1])
    hidden = int(tuple(w1.shape)[-1])
    assert tuple(w1.shape)[-2:] == (LATENT, hidden) and tuple(w2.shape)[-2:] == (hidden, LATENT)
    assert hidden == HIDDEN // 2 or hidden == HIDDEN and E < rust.EXPERTS
    assert int(tuple(rl.shape)[-1]) == E and int(tuple(idx.shape)[-1]) == TOP_K  # the sorted rows have room for so many of a token
    g = mesh.compute_with_storage_grid_size()
    geo = geometry(T if real is None else real, local_experts=E, columns=columns or g.x * g.y, rows=T)
    lat_rm = ttnn.to_layout(lat, ttnn.ROW_MAJOR_LAYOUT)
    d = dispatch(idx, owner, geo)
    out_sorted = F.allocate((1, 1, geo.cap_rows, LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    out = F.allocate((1, 1, geo.rows, LATENT), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    for k in range(geo.max_passes):
        gemm(lat_rm, d, rl, w1, w2, out_sorted, pass_index=k, clamp=clamp)
        combine(out_sorted, d, out, pass_index=k)
    ttnn.deallocate(lat_rm)
    if keep is not None:
        keep.update(dispatch=d, sorted=out_sorted)
    else:
        for t in (out_sorted, d.row_map, d.sorted_tokens, d.schedule, d.passes):
            ttnn.deallocate(t)
    o = ttnn.to_layout(out, ttnn.TILE_LAYOUT)
    ttnn.deallocate(out)
    if geo.rows != T:
        o = ttnn.slice(o, [0, 0, 0, 0], [1, 1, T, LATENT])
    return o
