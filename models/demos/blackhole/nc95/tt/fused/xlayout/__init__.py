# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N16 banked expert layout (kernels/xlayout.h): expert matrices relaid on the device at load so that each read
unit of the expert kernels is one contiguous run in one DRAM bank (the interleaved layout puts every 576 B tile page in
the next bank, so a kernel issues one NoC read per tile).

A [1, E, K, N] bfp4_b matrix = E x (KT x NT) tiles is cut into units: column block j (BW columns) x k part p (KT / KS
tiles), u = j * KS + p, U = (NT / BW) * KS per expert, unit tiles in order [kt][c] (ORDER 0) or [c][kt] (ORDER 1).
Global unit g = e * U + u sits in bank g % 8 at offset (g // 8) * unit_tiles * 576 from the bank buffer's address
(a DRAM WIDTH_SHARDED tensor, one shard per bank). The weight cache keeps the interleaved tensors (no conversion
change); the relayout is a tile copy, bitwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust

BANKS = 8
TB = 576  # bfp4_b tile bytes


@dataclass(frozen=True)
class Layout:
    E: int
    KT: int
    NT: int
    BW: int
    KS: int
    order: int = 0

    @property
    def U(self) -> int:
        return (self.NT // self.BW) * self.KS

    @property
    def unit_tiles(self) -> int:
        return self.BW * self.KT // self.KS

    @property
    def bank_units(self) -> int:
        return -(-self.E * self.U // BANKS)

    def named(self) -> dict:
        return {"kt": self.KT, "nt": self.NT, "bw": self.BW, "ks": self.KS, "order": self.order, "tile_bytes": TB}

    def unit(self, e: int, j: int, p: int) -> tuple[int, int]:
        """(bank, byte offset) of unit (e, j, p)."""
        g = e * self.U + j * self.KS + p
        return g % BANKS, (g // BANKS) * self.unit_tiles * TB

    def tile(self, e: int, kt: int, n: int) -> tuple[int, int]:
        """(bank, byte offset) of tile (e, kt, n)."""
        kp = self.KT // self.KS
        j, c, p, k = n // self.BW, n % self.BW, kt // kp, kt % kp
        bank, off = self.unit(e, j, p)
        local = k * self.BW + c if self.order == 0 else c * kp + k
        return bank, off + local * TB


@dataclass
class Banked:
    """A relaid expert matrix: the bank buffer tensor and its Layout (shape [1, E, KT*32, NT*32] of the source)."""

    t: object
    layout: Layout

    @property
    def shape(self):
        return (1, self.layout.E, self.layout.KT * 32, self.layout.NT * 32)

    def buffer_address(self):
        return self.t.buffer_address()

    def device(self):
        return self.t.device()


def bank_buffer(layout: Layout, mesh):
    """DRAM WIDTH_SHARDED bfp4_b tensor with bank_units * unit_tiles tiles per bank (one 32-row shard per bank)."""
    per_bank = layout.bank_units * layout.unit_tiles
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))])
    spec = ttnn.ShardSpec(grid, (32, 32 * per_bank), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32 * per_bank * BANKS]), ttnn.bfloat4_b,
                                          ttnn.TILE_LAYOUT, mesh, mc)


def relayout(w, bw: int, ks: int = 1, order: int = 0, cores: int = 64):
    """Banked copy of an interleaved bfp4_b [1, E, K, N] expert tensor: (bank buffer tensor, Layout)."""
    mesh = w.device()
    _, E, K, N = (int(v) for v in tuple(w.shape))
    lay = Layout(E, K // 32, N // 32, bw, ks, order)
    assert lay.NT % bw == 0 and lay.KT % ks == 0, lay
    out = bank_buffer(lay, mesh)
    total = E * lay.U
    work = F.grid_cores(mesh, cores)
    per = -(-total // len(work))
    crs = F.core_ranges(work, mesh)
    rt = [(c.core, [w.buffer_address(), out.buffer_address(), min(c.index * per, total), min((c.index + 1) * per, total)])
          for c in work]
    if small_rust.select("layout"):
        from models.demos.blackhole.nc95.tt.fused.xlayout import rust

        F.run([w, out], rust.program(w, out, lay, [(c, min(c.index * per, total), min((c.index + 1) * per, total)) for c in work]))
        return out, lay
    k = F.reader(F.kernel_source("xlayout", "relayout.cpp"), crs, F.accessor_args(w), rt, named=lay.named())
    F.run([w, out], F.program([k], [F.cb(0, ttnn.bfloat4_b, TB, 2 * lay.unit_tiles, crs)]))
    return out, lay
