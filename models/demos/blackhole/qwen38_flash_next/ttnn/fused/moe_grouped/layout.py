# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Where the grouped GEMM's cores find their expert weights in moe_compute's BF4 ring layout (no device).

One expert is ``RING`` bank runs per tensor (``bf4_pack`` / moe_compute's packer): at the first model W0/W1 400 tiles
and W2 200 tiles per run on the 8-bank Blackhole layout; at the second (hidden 2048, intermediate 512, the padding-free
16-tile layout of ``model_experts.layout_tiles_per_txn``) 256 and 128 tiles. Runs of a padded layout end in zero pad
tiles (moe_compute's K padding) that no group reads. The packer's own tile map
(``bf4.expert_tile_luts`` at the first model, the same walk at the model's expert shape otherwise) gives every stored
tile's (matrix, k tile, n tile); from it this module reads back the stored groups:

* gate/up groups: a full group stores gate j, up j, gate j + 1, up j + 1 per K row (k ascending), a half group
  gate j, up j; either may continue in the next bank (one read run per bank piece);
* down groups: 4 (or 2) consecutive output tiles of one bank, one K row per intermediate column in the bank's stored
  order (``korder``: moe_compute's ring rotation, which the compute must keep for bitwise sums).

``core_plan`` deals the groups over the ``COLUMN_CORES`` cores of one grid column (2 x intermediate tiles / 4: 10 at
the first model, 8 at the second): every core gets 4 gate/up tiles per K row (one full group, or two half groups) and
8 down output tiles (two full groups, or four half groups), so every core holds 4 x hidden + 8 x intermediate weight
tiles of the column's current expert (320 + 160 at the first model, 256 + 128 at the second).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from models.demos.blackhole.qwen38_flash_next.config import DIMS

TILE = 32
HIDDEN_TILES = DIMS.hidden_size // TILE  # 80 at the first model
INTER_TILES = DIMS.expert_intermediate_size // TILE  # 20
RING = 8
GATE_UP_CORE_WIDTH = 4  # gate/up tiles per K row per core
DOWN_CORE_WIDTH = 8  # down output tiles per core
COLUMN_CORES = 2 * INTER_TILES // GATE_UP_CORE_WIDTH  # 10 at the first model
GATE, UP, DOWN = 0, 1, 2
PAD = -1


def _packed_luts(ring: int) -> dict:
    """Per tensor, ``[n_tiles, 3]`` (matrix, k tile, n tile) of one expert's tiles in file order, ``PAD`` rows for the
    packer's zero tiles: ``bf4.expert_tile_luts`` at the first model (its pinned converter), the same packer walk on
    tile-coded matrices at this model's expert shape otherwise."""

    if DIMS.manifest.reference_dims:
        from models.demos.blackhole.qwen38_flash_next.ttnn import bf4

        return bf4.expert_tile_luts(ring)
    import torch

    from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack
    from models.demos.blackhole.qwen38_flash_next.ttnn.model_experts import (
        EXPERT_DTYPES,
        layout_tiles_per_txn,
        prepare_w0_w1_tensor_for_moe_compute,
        prepare_w2_tensor_for_moe_compute,
    )

    hidden, inter = DIMS.hidden_size, DIMS.expert_intermediate_size
    w01_map, w2_map = bf4_pack.ring_shard_maps(hidden, inter, ring)
    # the BF4 cache's layout (model_experts.layout_tiles_per_txn: padding-free 16-tile transactions at 2048 / 512)
    txn = layout_tiles_per_txn(EXPERT_DTYPES["bf4"], ring, hidden_size=hidden, intermediate_size=inter)

    def coded(rows: int, cols: int, matrix: int):
        kt = torch.arange(rows // TILE).repeat_interleave(TILE).view(rows, 1)
        nt = torch.arange(cols // TILE).repeat_interleave(TILE).view(1, cols)
        return (matrix * 1_000_000 + kt * 1000 + nt + 1).to(torch.int64).view(1, 1, rows, cols)

    packed = {
        "w0_w1": prepare_w0_w1_tensor_for_moe_compute(
            coded(hidden, inter, GATE), coded(hidden, inter, UP), 1, 1, hidden, inter, w01_map, tiles_per_txn=txn
        ),
        "w2": prepare_w2_tensor_for_moe_compute(
            coded(inter, hidden, DOWN), 1, 1, inter, hidden, w2_map, w01_map, tiles_per_txn=txn
        ),
    }
    luts = {}
    for name, tensor in packed.items():
        first = tensor.reshape(-1, tensor.shape[-1])[::TILE, ::TILE].reshape(-1)
        rest = (first - 1) % 1_000_000
        luts[name] = torch.stack(
            [torch.where(first == 0, PAD, (first - 1) // 1_000_000), rest // 1000, rest % 1000], dim=1
        ).numpy()
    return luts


@lru_cache(maxsize=None)
def run_tiles(ring: int = RING) -> tuple[int, int]:
    """(W0/W1, W2) stored tiles per bank run of one expert, pad tiles included (400 / 200 at the first model)."""

    luts = _packed_luts(ring)
    return len(luts["w0_w1"]) // ring, len(luts["w2"]) // ring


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
    luts = _packed_luts(ring)
    w01, w2 = luts["w0_w1"], luts["w2"]
    w01_run, w2_run = run_tiles(ring)
    if len(w01) != ring * w01_run or len(w2) != ring * w2_run:
        raise ValueError(f"unexpected BF4 ring layout for ring {ring}: {len(w01)} / {len(w2)} tiles")
    real01 = w01[w01[:, 0] != PAD]
    if len(real01) != 2 * HIDDEN_TILES * INTER_TILES or int((w2[:, 0] != PAD).sum()) != HIDDEN_TILES * INTER_TILES:
        raise ValueError(f"BF4 ring layout for ring {ring} does not hold one {HIDDEN_TILES}x{INTER_TILES}-tile expert")
    where = {(int(m), int(k), int(n)): i for i, (m, k, n) in enumerate(w01) if m != PAD}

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
        gate_up.append(GateUpGroup(columns, _runs(flat, w01_run)))
        column += len(columns)

    down: list[DownGroup] = []
    for pos in range(ring):
        base = pos * w2_run
        offset = 0
        while offset < w2_run:
            first = base + offset
            if int(w2[first][0]) == PAD:  # moe_compute's K padding: no group reads it
                offset += 1
                continue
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
    """The ``COLUMN_CORES`` cores of a grid column: core c < (full gate/up groups) a full gate/up group and two full
    down groups, then the half groups two gate/up and four down per core (first model: cores 0-7 full, 8 and 9 half;
    second model: cores 0-7 full, no half groups)."""

    gate_up, down = stored_groups(ring)
    full_gu = [g for g in gate_up if g.width == 4]
    half_gu = [g for g in gate_up if g.width == 2]
    full_dn = [g for g in down if g.width == 4]
    half_dn = [g for g in down if g.width == 2]
    nf, nh = len(full_gu), len(half_gu)
    if len(full_dn) != 2 * nf or len(half_dn) != 2 * nh or nh % 2 or nf + nh // 2 != COLUMN_CORES:
        raise ValueError(
            f"unexpected group counts {len(full_gu)}/{len(half_gu)} gate/up, {len(full_dn)}/{len(half_dn)} down"
        )
    plans = [CorePlan((full_gu[c],), tuple(full_dn[2 * c : 2 * c + 2])) for c in range(nf)]
    for h in range(nh // 2):
        plans.append(CorePlan(tuple(half_gu[2 * h : 2 * h + 2]), tuple(half_dn[4 * h : 4 * h + 4])))
    for c, plan in enumerate(plans):
        widths = (sum(g.width for g in plan.gate_up), sum(g.width for g in plan.down))
        if widths != (GATE_UP_CORE_WIDTH, DOWN_CORE_WIDTH):
            raise AssertionError(f"core {c} is unbalanced")
    columns = sorted(c for p in plans for c in p.activated_columns)
    outs = sorted(t for p in plans for g in p.down for t in range(g.first_out_tile, g.first_out_tile + g.width))
    if columns != list(range(INTER_TILES)) or outs != list(range(HIDDEN_TILES)):
        raise AssertionError("the column plan does not cover every column / output tile once")
    return tuple(plans)
