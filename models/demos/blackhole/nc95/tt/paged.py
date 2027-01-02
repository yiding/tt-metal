# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N54: paged KV pools (design: notes "2026-12-25 - nc95 n54 paged pool and four streams").

One pool per DSA state (8 trunk layers + the MTP layer) per card, all indexed by the same block ids:
- `kvp` pool: bf16 ROW_MAJOR [1, 1, NB * bs, 512] (packed [V | K], one 1 KB page per row);
- `ik` pool: bf16 TILE [1, 1, NB * bs, 128] (tile order identical to indexer_score_dsa's pool [NB, 1, bs, 128]).
Block 0 is the null block: never handed to a lane; unused table entries point at it.

Lane l's logical row g lives at pool row table[l][g // bs] * bs + g % bs. The table is one int32 ROW_MAJOR device
tensor [1, 1, 32, W] at a fixed address (a trace input), rewritten in place by a host write only when a lane's ids
change. Readers and writers take a `PageView` (table, lane row, rows); in the kernels: tt/fused/kv_write/kernels/places.rs.

Switch: NC95_KV_PAGED (nc95-internal, default 0 = today's flat caches, programs and memory). Host-only parts
(`BlockPool`, `runs`) import no ttnn, so the no-device tests can drive them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

PAGED = os.environ.get("NC95_KV_PAGED", "0") == "1"
BLOCK_ROWS = 2048  # rows per block (power of two, multiple of 32)
TABLE_ROWS = 32  # table rows (lanes); every row a page of the table tensor
NULL = 0


def table_width(blocks_per_lane: int) -> int:
    """Entries per table row: the lane's blocks rounded up to 16 (64-byte rows)."""
    return max(16, -(-blocks_per_lane // 16) * 16)


def lbs_of(bs: int) -> int:
    lbs = bs.bit_length() - 1
    if bs < 32 or (1 << lbs) != bs:
        raise ValueError(f"nc95 paged: block rows {bs} must be a power of two >= 32")
    return lbs


@dataclass
class BlockPool:
    """Host block allocator (N54 S1: chain-owned, fixed blocks per lane).

    nblocks: pool blocks including the null block 0. order: "reversed" (default: lane 0 takes the highest ids, so the
    translation is never the identity, as q38fn's chain-owned pools) or an int seed (a random permutation, lanes'
    blocks interleaved: the tests' layout)."""

    nblocks: int
    bs: int = BLOCK_ROWS
    order: Any = "reversed"
    free: list = field(default_factory=list)
    lanes: dict = field(default_factory=dict)

    def __post_init__(self):
        lbs_of(self.bs)
        ids = list(range(1, self.nblocks))
        if self.order == "reversed":
            ids = ids[::-1]
        elif self.order != "ascending":
            import random

            random.Random(int(self.order)).shuffle(ids)
        self.free = ids

    def assign(self, lane: int, rows: int) -> list[int]:
        """Give `lane` the blocks for `rows` logical rows (S1: once, at state creation)."""
        if lane in self.lanes:
            raise ValueError(f"nc95 paged: lane {lane} already holds blocks")
        n = -(-rows // self.bs)
        if n > len(self.free):
            raise ValueError(f"nc95 paged: lane {lane} needs {n} blocks, {len(self.free)} free")
        self.lanes[lane], self.free = self.free[:n], self.free[n:]
        return self.lanes[lane]

    def row(self, lane: int, g: int) -> int:
        ids = self.lanes[lane]
        return ids[g // self.bs] * self.bs + g % self.bs

    def runs(self, lane: int, g0: int, n: int) -> list[tuple[int, int, int]]:
        """Logical rows [g0, g0 + n) of `lane` as (logical start, pool start, rows) runs, split where the pool rows stop
        being consecutive (contiguous blocks merge)."""
        out = []
        g, end = g0, g0 + n
        while g < end:
            take = min(end, (g // self.bs + 1) * self.bs) - g
            p = self.row(lane, g)
            if out and out[-1][1] + out[-1][2] == p:
                out[-1] = (out[-1][0], out[-1][1], out[-1][2] + take)
            else:
                out.append((g, p, take))
            g += take
        return out

    def table_rows(self, width: int) -> list[list[int]]:
        """TABLE_ROWS rows of `width` entries (lanes without blocks and unused entries: the null block)."""
        rows = []
        for l in range(TABLE_ROWS):
            ids = self.lanes.get(l, [])
            if len(ids) > width:
                raise ValueError(f"nc95 paged: lane {l} holds {len(ids)} blocks, table width {width}")
            rows.append(list(ids) + [NULL] * (width - len(ids)))
        return rows


@dataclass
class PageView:
    """One lane's view of the pools: what a paged kernel needs (the table tensor, the lane's row, rows per block) and
    the lane's logical rows."""

    table: Any  # ttnn int32 ROW_MAJOR [1, 1, TABLE_ROWS, width]
    lane: int
    bs: int
    rows: int  # the lane's logical rows (its max context)
    width: int
    pool: BlockPool | None = None

    @property
    def lbs(self) -> int:
        return lbs_of(self.bs)


class Pools:
    """The device side: the per-state kvp / ik pools, the table tensor and its host mirror."""

    def __init__(self, mesh, nstates: int, hd2: int, ihd: int, pool: BlockPool, lane_rows: int):
        import torch
        import ttnn

        self.mesh, self.pool, self.bs, self.lane_rows = mesh, pool, pool.bs, lane_rows
        self.width = table_width(-(-lane_rows // pool.bs))
        S = pool.nblocks * pool.bs
        dram = ttnn.DRAM_MEMORY_CONFIG
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.kvp, self.ik = [], []
        # Every state's zeros are written from the same two host tensors. bf16 rows are borrowed from torch as they are: no conversion.
        # The index keys' zeros stay fp32: from_torch tilizes and converts them on the cards, and with other programs there the addresses of
        # all that is allocated later would move.
        kv_zeros = ttnn.from_torch(torch.zeros(1, 1, S, hd2, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   mesh_mapper=rep)
        ik_zeros = torch.zeros(1, 1, S, ihd)
        for _ in range(nstates):
            # allocated in place, then zeroed by a host write (N30: no staging hole under the pool)
            kvp = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, S, hd2]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
            ttnn.copy_host_to_device_tensor(kv_zeros, kvp)
            ik = ttnn.from_torch(ik_zeros, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=dram)
            self.kvp.append(kvp)
            self.ik.append(ik)
        self.table = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, TABLE_ROWS, self.width]), ttnn.int32,
                                                    ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
        from models.demos.blackhole.nc95.tt.paged_pool import TableMirror

        self.mirror = TableMirror(self.width, self._upload)
        self.sync()

    def view(self, lane: int) -> PageView:
        return PageView(self.table, lane, self.bs, self.lane_rows, self.width, self.pool)

    def sync(self) -> bool:
        """Write the table if the host mirror changed (before any replay that reads it). Returns True if written.
        N54 S2: through paged_pool.TableMirror (one upload per change; a live lane's blocks never move)."""
        return self.mirror.flush(self.pool)

    def _upload(self, rows):
        import torch
        import ttnn

        t = torch.tensor(rows, dtype=torch.int32).view(1, 1, TABLE_ROWS, self.width)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)), self.table)

    def ik_blocks(self, i: int):
        """State i's ik pool as indexer_score_dsa's block pool [NB, 1, bs, 128] (a view: same tiles)."""
        import ttnn

        return ttnn.reshape(self.ik[i], (self.pool.nblocks, 1, self.bs, int(tuple(self.ik[i].shape)[-1])))
