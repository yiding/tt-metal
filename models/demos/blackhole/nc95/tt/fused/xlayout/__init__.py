# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N16 banked expert layout (kernels/relayout.rs): expert matrices relaid on the device at load so that each read
unit of the expert kernels is one contiguous run in one DRAM bank (the interleaved layout puts every tile's page in
the next bank, so a kernel issues one NoC read per tile).

A [1, E, K, N] matrix of bfloat4_b (tiles of 576 bytes) or bfloat8_b (1088) = E x (KT x NT) tiles is cut into units: column block j (BW columns) x k part p (KT / KS
tiles), u = j * KS + p, U = (NT / BW) * KS per expert, unit tiles in order [kt][c] (ORDER 0) or [c][kt] (ORDER 1).
Global unit g = e * U + u sits in bank g % 8 at offset (g // 8) * unit_tiles * tile_bytes from the bank buffer's address
(a DRAM WIDTH_SHARDED tensor, one shard per bank). The weight cache keeps the interleaved tensors (no conversion
change); the relayout is a tile copy, bitwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import ttnn

from models.demos.blackhole.nc95.config import tile_bytes
from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused.xlayout import rust

BANKS = 8
BITS = {ttnn.bfloat4_b: 4, ttnn.bfloat8_b: 8}
DTYPE = {bits: dtype for dtype, bits in BITS.items()}
# What a product of bf16 (in SrcB) and these weights (in SrcA) needs to lose nothing (tt-isa-documentation, SrcASrcB.md "Fidelity
# phases"). Phases 0 and 2 multiply the weight's first 5 bits, with SrcB's first 7 and its last one; phases 1 and 3 do the same with
# the weight's last 3 bits. bf4 has only 3 bits and needs phases 0 and 2, so up to HiFi3; bf8 has all 8 and needs all four phases
FIDELITY = {4: ttnn.MathFidelity.HiFi3, 8: ttnn.MathFidelity.HiFi4}


@dataclass(frozen=True)
class Layout:
    E: int
    KT: int
    NT: int
    BW: int
    KS: int
    order: int = 0
    bits: int = 4  # of the weights' format: 4 (bfloat4_b) or 8 (bfloat8_b)

    @property
    def tile_bytes(self) -> int:
        return tile_bytes(self.bits)

    @property
    def U(self) -> int:
        return (self.NT // self.BW) * self.KS

    @property
    def unit_tiles(self) -> int:
        return self.BW * self.KT // self.KS

    @property
    def bank_units(self) -> int:
        return -(-self.E * self.U // BANKS)

    def unit(self, e: int, j: int, p: int) -> tuple[int, int]:
        """(bank, byte offset) of unit (e, j, p)."""
        g = e * self.U + j * self.KS + p
        return g % BANKS, (g // BANKS) * self.unit_tiles * self.tile_bytes

    def tile(self, e: int, kt: int, n: int) -> tuple[int, int]:
        """(bank, byte offset) of tile (e, kt, n)."""
        kp = self.KT // self.KS
        j, c, p, k = n // self.BW, n % self.BW, kt // kp, kt % kp
        bank, off = self.unit(e, j, p)
        local = k * self.BW + c if self.order == 0 else c * kp + k
        return bank, off + local * self.tile_bytes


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
    """DRAM WIDTH_SHARDED tensor of the layout's format with bank_units * unit_tiles tiles per bank (one 32-row shard per bank)."""
    per_bank = layout.bank_units * layout.unit_tiles
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))])
    spec = ttnn.ShardSpec(grid, (32, 32 * per_bank), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32 * per_bank * BANKS]), DTYPE[layout.bits],
                                          ttnn.TILE_LAYOUT, mesh, mc)


def relayout(w, bw: int, ks: int = 1, order: int = 0, cores: int = 64):
    """Banked copy of an interleaved [1, E, K, N] expert tensor, bfloat4_b or bfloat8_b: (bank buffer tensor, Layout)."""
    mesh = w.device()
    _, E, K, N = (int(v) for v in tuple(w.shape))
    lay = Layout(E, K // 32, N // 32, bw, ks, order, BITS[w.dtype])
    assert lay.NT % bw == 0 and lay.KT % ks == 0, lay
    out = bank_buffer(lay, mesh)
    total = E * lay.U
    work = F.grid_cores(mesh, cores)
    per = -(-total // len(work))
    F.run([w, out], rust.program(w, out, lay, work, per, total))
    return out, lay
