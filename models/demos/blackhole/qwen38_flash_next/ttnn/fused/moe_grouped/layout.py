# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Where the grouped GEMM's cores find their expert weights in moe_compute's BF4 ring layout (no device).

One expert is ``RING`` bank runs per tensor (``bf4_pack``): W0/W1 400 tiles and W2 200 tiles per run on the 8-bank
Blackhole layout. The packer's own tile map (``bf4.expert_tile_luts``) gives every stored tile's (matrix, k tile, n
tile); from it this module reads back the stored groups:

* gate/up groups: a full group stores gate j, up j, gate j + 1, up j + 1 per K row (k 0..79 ascending), a half group
  gate j, up j; either may continue in the next bank (one read run per bank piece);
* down groups: 4 (or 2) consecutive output tiles of one bank, one K row per intermediate column in the bank's stored
  order (``korder``: moe_compute's ring rotation, which the compute must keep for bitwise sums).

``core_plan`` deals the groups over the ``G = 10`` cores of one grid column: every core gets 4 gate/up tiles per K row
(one full group, or two half groups) and 8 down output tiles (two full groups, or four half groups), so every core
holds 320 + 160 weight tiles of the column's current expert.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

HIDDEN_TILES = 80
INTER_TILES = 20
RING = 8
COLUMN_CORES = 10
W01_RUN_TILES = 400
W2_RUN_TILES = 200
GATE, UP, DOWN = 0, 1, 2


@dataclass(frozen=True)
class Run:
    """``count`` stored tiles from tile ``start`` of ring position ``pos``'s run of an expert."""

    pos: int
    start: int
    count: int


@dataclass(frozen=True)
class GateUpGroup:
    columns: tuple[int, ...]  # intermediate columns (activated tiles), 2 for a full group, 1 for a half
    runs: tuple[Run, ...]  # the group's tiles in [k][gate c, up c, ...] order

    @property
    def width(self) -> int:
        return 2 * len(self.columns)


@dataclass(frozen=True)
class DownGroup:
    first_out_tile: int  # output column tiles [first, first + width)
    width: int
    korder: tuple[int, ...]  # the intermediate column of each stored K row, in stored (= summation) order
    runs: tuple[Run, ...]  # the group's tiles in [K row][output tile] order


@dataclass(frozen=True)
class CorePlan:
    gate_up: tuple[GateUpGroup, ...]
    down: tuple[DownGroup, ...]

    @property
    def activated_columns(self) -> tuple[int, ...]:
        return tuple(c for g in self.gate_up for c in g.columns)


def _runs(flat: list[int], run_tiles: int) -> tuple[Run, ...]:
    """Consecutive stored indices as read runs, cut at ring-position (bank run) boundaries."""

    runs: list[Run] = []
    for index in flat:
        pos, start = divmod(index, run_tiles)
        last = runs[-1] if runs else None
        if last is not None and last.pos == pos and last.start + last.count == start:
            runs[-1] = Run(pos, last.start, last.count + 1)
        else:
            runs.append(Run(pos, start, 1))
    return tuple(runs)


@lru_cache(maxsize=None)
def stored_groups(ring: int = RING) -> tuple[tuple[GateUpGroup, ...], tuple[DownGroup, ...]]:
    from models.demos.blackhole.qwen38_flash_next.ttnn import bf4

    luts = bf4.expert_tile_luts(ring)
    w01, w2 = luts["w0_w1"], luts["w2"]
    if len(w01) != ring * W01_RUN_TILES or len(w2) != ring * W2_RUN_TILES or (w01[:, 0] < 0).any():
        raise ValueError(f"unexpected BF4 ring layout for ring {ring}: {len(w01)} / {len(w2)} tiles")
    where = {(int(m), int(k), int(n)): i for i, (m, k, n) in enumerate(w01)}

    gate_up: list[GateUpGroup] = []
    column = 0
    while column < INTER_TILES:
        i = where[(GATE, 0, column)]
        full = (
            column + 1 < INTER_TILES
            and i + 3 < len(w01)
            and tuple(w01[i + 1]) == (UP, 0, column)
            and tuple(w01[i + 2]) == (GATE, 0, column + 1)
            and tuple(w01[i + 3]) == (UP, 0, column + 1)
        )
        columns = (column, column + 1) if full else (column,)
        flat = [where[(m, k, c)] for k in range(HIDDEN_TILES) for c in columns for m in (GATE, UP)]
        gate_up.append(GateUpGroup(columns, _runs(flat, W01_RUN_TILES)))
        column += len(columns)

    down: list[DownGroup] = []
    for pos in range(ring):
        base = pos * W2_RUN_TILES
        offset = 0
        while offset < W2_RUN_TILES:
            first = base + offset
            it0 = int(w2[first][1])
            width = 1
            while first + width < len(w2) and int(w2[first + width][1]) == it0 and width < 4:
                width += 1
            first_out = int(w2[first][2])
            korder = []
            for row in range(INTER_TILES):
                entries = w2[first + row * width : first + (row + 1) * width]
                if [int(e[2]) for e in entries] != list(range(first_out, first_out + width)) or any(
                    int(e[0]) != DOWN or int(e[1]) != int(entries[0][1]) for e in entries
                ):
                    raise ValueError(f"W2 group at bank run {pos} tile {offset} is not [K row][output tile]")
                korder.append(int(entries[0][1]))
            if sorted(korder) != list(range(INTER_TILES)):
                raise ValueError(f"W2 group at bank run {pos} tile {offset} misses intermediate columns")
            down.append(
                DownGroup(first_out, width, tuple(korder), (Run(pos, offset, width * INTER_TILES),))
            )
            offset += width * INTER_TILES
    return tuple(gate_up), tuple(down)


@lru_cache(maxsize=None)
def core_plan(ring: int = RING) -> tuple[CorePlan, ...]:
    """The ``COLUMN_CORES`` cores of a grid column: core c < 8 a full gate/up group and two full down groups, cores 8
    and 9 two half gate/up groups and four half down groups each."""

    gate_up, down = stored_groups(ring)
    full_gu = [g for g in gate_up if g.width == 4]
    half_gu = [g for g in gate_up if g.width == 2]
    full_dn = [g for g in down if g.width == 4]
    half_dn = [g for g in down if g.width == 2]
    if (len(full_gu), len(half_gu), len(full_dn), len(half_dn)) != (8, 4, 16, 8):
        raise ValueError(
            f"unexpected group counts {len(full_gu)}/{len(half_gu)} gate/up, {len(full_dn)}/{len(half_dn)} down"
        )
    plans = [CorePlan((full_gu[c],), tuple(full_dn[2 * c : 2 * c + 2])) for c in range(8)]
    plans.append(CorePlan(tuple(half_gu[0:2]), tuple(half_dn[0:4])))
    plans.append(CorePlan(tuple(half_gu[2:4]), tuple(half_dn[4:8])))
    for c, plan in enumerate(plans):
        if sum(g.width for g in plan.gate_up) != 4 or sum(g.width for g in plan.down) != 8:
            raise AssertionError(f"core {c} is unbalanced")
    columns = sorted(c for p in plans for c in p.activated_columns)
    outs = sorted(t for p in plans for g in p.down for t in range(g.first_out_tile, g.first_out_tile + g.width))
    if columns != list(range(INTER_TILES)) or outs != list(range(HIDDEN_TILES)):
        raise AssertionError("the column plan does not cover every column / output tile once")
    return tuple(plans)
