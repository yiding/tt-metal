# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A host fake of what tt/residency.py reads from the mesh (N52's decode trace residency), so no-device tests run
with NC95_TRACE_RESIDENT=1 behaviour instead of switching residency off:

- FakeMesh: per buffer type an allocator block table (get_memory_view: block_table, num_banks,
  total_bytes_allocated_per_bank, total_bytes_per_bank, largest_contiguous_bytes_free_per_bank), a trace region of
  `region_mb`, DRAM tensors that take a block (allocate_tensor_on_device / deallocate / get_device_tensors with a
  buffer_address offset from the table address, as on the device: residency.table_offset finds it), and trace
  captures that take region space (capture / release).
- install(monkeypatch, mesh): residency's `ttnn` is the fake (only residency's: serving / model keep their own fakes)
  and residency is on (RESIDENT True, the per-mesh table offset cache cleared).
- capture_unit(m, d, key, mb): what a decoder's capture site (_exec under residency) leaves behind: the key in
  d.traces, the region space, residency's capture count. Fake decoders call it on a unit's second run while
  residency is active (the first run is the eager one), as decode.SpecDecoder / lanes._Traced do.
"""

from __future__ import annotations

from types import SimpleNamespace

BANKS = 8
TABLE_OFFSET = 1 << 20  # buffer_address - table address (the allocator's bank start offset)


class _View:
    def __init__(self, blocks, per_bank, used):
        self.block_table = [{"address": a, "size": s, "allocated": "yes"} for a, s in sorted(blocks)]
        self.num_banks = BANKS
        self.total_bytes_per_bank = per_bank
        self.total_bytes_allocated_per_bank = used
        self.largest_contiguous_bytes_free_per_bank = per_bank - used


class _Dev:
    def __init__(self, t):
        self.t = t

    def buffer_address(self):
        return self.t.addr + TABLE_OFFSET


class FakeTensor:
    def __init__(self, addr, size):
        self.addr, self.size = addr, size


class FakeMesh:
    """the mesh as residency sees it (also usable as the model's mesh: set_program_cache_misses_allowed is a no-op)"""

    BufferType = SimpleNamespace(DRAM="DRAM", L1="L1", L1_SMALL="L1_SMALL", TRACE="TRACE")
    bfloat16, TILE_LAYOUT, DRAM_MEMORY_CONFIG = "bf16", "tile", "dram"

    def __init__(self, region_mb: float = 192.0):
        self.blocks = {"DRAM": [(0, 4096), (8192, 65536)], "L1": [(0, 1024)], "L1_SMALL": [(0, 512)], "TRACE": []}
        self.region = int(region_mb * 1e6) // BANKS
        self.next = {"DRAM": 1 << 24, "TRACE": 0}
        self.misses_allowed = True
        self.traces = {}

    # ---- mesh methods
    def set_program_cache_misses_allowed(self, b):
        self.misses_allowed = bool(b)

    # ---- the ttnn surface residency uses (installed as residency.ttnn)
    def Shape(self, s):
        return tuple(s)

    def get_memory_view(self, mesh, bt):
        if bt == "TRACE":
            used = sum(s for _, s in self.blocks["TRACE"]) // BANKS
            return _View(self.blocks["TRACE"], self.region, used)
        return _View(self.blocks[bt], 1 << 30, sum(s for _, s in self.blocks[bt]) // BANKS)

    def allocate_tensor_on_device(self, shape, dtype, layout, mesh, mc=None):
        n = 2
        for d in shape:
            n *= int(d)
        a = self.next["DRAM"]
        self.next["DRAM"] += max(n, 2048)
        self.blocks["DRAM"].append((a, n))
        return FakeTensor(a, n)

    def deallocate(self, t, *a, **k):
        if isinstance(t, FakeTensor) and (t.addr, t.size) in self.blocks["DRAM"]:
            self.blocks["DRAM"].remove((t.addr, t.size))

    def get_device_tensors(self, t):
        return [_Dev(t)]

    def synchronize_device(self, *a, **k):
        pass

    # ---- traces
    def capture(self, mb: float) -> int:
        size = int(mb * 1e6)
        used = sum(s for _, s in self.blocks["TRACE"])
        if used + size > self.region * BANKS:
            raise RuntimeError(f"fake trace region full: {used + size} > {self.region * BANKS}")
        a = self.next["TRACE"]
        self.next["TRACE"] += size
        self.blocks["TRACE"].append((a, size))
        tid = len(self.traces) + 1
        self.traces[tid] = (a, size)
        return tid

    def release(self, tid):
        blk = self.traces.pop(tid, None)
        if blk is not None:
            self.blocks["TRACE"].remove(blk)

    def region_used_mb(self) -> float:
        return sum(s for _, s in self.blocks["TRACE"]) / 1e6


def install(monkeypatch, mesh: FakeMesh | None = None) -> FakeMesh:
    """residency on, reading the fake mesh"""
    from models.demos.blackhole.nc95.tt import residency as RS

    mesh = mesh or FakeMesh()
    monkeypatch.setattr(RS, "ttnn", mesh)
    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(RS, "_OFFSET", {})
    return mesh


def capture_unit(m, d, key, mb: float = 18.0):
    """a capture site's effect (residency active): the key's trace in the region, counted"""
    from models.demos.blackhole.nc95.tt import residency as RS

    if key in d.traces:
        return
    d.traces[key] = m.mesh.capture(mb)
    RS.state(m).stats["captures"] += 1


class UnitRuns:
    """per (decoder, unit): runs while residency is active; the second run captures (the first is eager)"""

    def __init__(self, m):
        self.m, self.n = m, {}

    def __call__(self, d, key):
        from models.demos.blackhole.nc95.tt import residency as RS

        if not (RS.active(self.m) and d.use_trace):
            return
        k = (id(d), key)
        self.n[k] = self.n.get(k, 0) + 1
        if self.n[k] >= 2:
            capture_unit(self.m, d, key)
