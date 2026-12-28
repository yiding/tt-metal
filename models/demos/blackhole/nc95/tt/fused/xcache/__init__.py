# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38 expert cache device helpers: banked slot tensors, their host twins and the slot copy program.

Port of q38fn ``ttnn/fused/expert_cache`` (``SlotCopier``: a fixed program reading its items from a device work list)
to the N16 banked layout (tt/fused/xlayout): an expert of a banked matrix with ``U % 8 == 0`` (nc95 w1 U = 128, w2
U = 96) is one contiguous run in each of the 8 DRAM banks at the same bank offset, ``e * run`` from the buffer's bank
address (``run`` = 221,184 B for both nc95 matrices). So a copy item is ``(bank, source address, destination
address)`` in plain bank addresses and one program serves every banked tensor pair of the same run size (staging
position -> slot, and slot -> staging for the assert-mode read-back). q38fn's remap kernel has no counterpart: the
remap is in the fused ``moe_route`` (ROUTE_REMAP).

ttnn has no partial DRAM write, so an upload is a whole-tensor write of a one-expert staging tensor (``BankedTwin``)
followed by the copy into the slot.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch
import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused import xlayout as XL

BANKS = XL.BANKS
CORES = 16  # copy cores (column-major prefix of the grid)
CHUNK = 27648  # L1 chunk bytes (48 bf4 tiles; 221,184 = 8 chunks), two per core
KERNEL = "slot_copy.cpp"


def expert_run(lay) -> int:
    """Bytes of one expert per bank of a banked matrix of layout ``lay`` (``xlayout.Layout``)."""
    if lay.U % BANKS:
        raise ValueError(f"{lay}: U = {lay.U} is not a multiple of {BANKS}: an expert is not one run per bank")
    return lay.U // BANKS * lay.unit_tiles * XL.TB


def _writable(host, d: int) -> np.ndarray:
    """uint8 view of card ``d``'s shard of a mesh host tensor (writable: ttnn's HostBuffer owns its memory)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        arr = np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d)))
    return torch.from_numpy(arr).view(torch.uint8).reshape(-1).numpy()


@dataclass
class BankedTwin:
    """A banked matrix on the mesh (``banked``: ``xlayout.Banked``) and a host tensor of its spec whose per-card bytes
    (``views[d]``: uint8 ``[8 * bank_bytes]``, bank-major: banked_host's image order) are written with :meth:`write`
    (a whole-tensor copy on ``cq_id``)."""

    banked: XL.Banked
    host: object
    views: list

    @property
    def layout(self):
        return self.banked.layout

    def write(self, cq_id: int = 0) -> None:
        ttnn.copy_host_to_device_tensor(self.host, self.banked.t, cq_id=cq_id)

    def deallocate(self) -> None:
        ttnn.deallocate(self.banked.t)


def banked_twin(mesh, tp: int, lay) -> BankedTwin:
    """A zeroed host twin and an (unwritten) bank buffer of layout ``lay`` on ``mesh``."""
    per_bank = lay.bank_units * lay.unit_tiles
    shape = (1, 1, 32, 32 * per_bank * BANKS)
    shards = [ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
              for _ in range(tp)]
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, tp)) if tp > 1 else shards[0]
    views = [_writable(host, d) for d in range(tp)]
    want = BANKS * per_bank * XL.TB
    if any(v.size != want for v in views):
        raise RuntimeError(f"banked twin {lay}: host bytes {[v.size for v in views]} != {want}")
    t = XL.bank_buffer(lay, mesh)
    return BankedTwin(XL.Banked(t, lay), host, views)


class SlotCopier:
    """Per-bank run copies between banked tensors of one run size, one fixed program (work list on the device: a
    ``[CORES, row_words]`` uint32 row-major list per card, row ``i`` = core ``i``'s items). Per copy the host writes the
    list (one mesh write on queue 0) and runs the cached program on queue 0; the program and its runtime args never
    change. ``capacity``: experts per card per copy (each is 8 bank items)."""

    rust = None  # the program in Rust (rust.Program), which has numbers of tensors instead of addresses in the list

    def __init__(self, mesh, tp: int, run_bytes: int, capacity: int, *, cores: int = CORES) -> None:
        self.mesh, self.tp, self.run = mesh, int(tp), int(run_bytes)
        self.capacity = int(capacity)
        self.cores = int(cores)
        per = -(-self.capacity * BANKS // self.cores)
        self.row_words = 1 + 3 * per
        self.row_words += (-self.row_words) % 16  # 64-byte rows
        self.per = per
        host = torch.zeros(self.tp * self.cores, self.row_words, dtype=torch.int32)
        self.list = ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if self.tp > 1 else None,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.list_host = ttnn.from_device(self.list)
        self.views = [_writable(self.list_host, d).view(np.uint32).reshape(self.cores, self.row_words)
                      for d in range(self.tp)]
        work = F.grid_cores(mesh, self.cores)
        crs = F.core_ranges(work, mesh)
        ct = [self.run, CHUNK, self.row_words * 4] + F.accessor_args(self.list)
        rt = [(w.core, [self.list.buffer_address(), w.index]) for w in work]
        k = F.reader(F.kernel_source("xcache", KERNEL), crs, ct, rt)
        self.descriptor = F.program([k], [F.cb(0, ttnn.uint32, self.row_words * 4 + 2 * CHUNK, 1, crs)])
        self.copies = 0

    def know(self, staging, slots) -> None:
        """All tensors that copies will have as source or target, before the first copy: for the kernel in Rust."""
        if small_rust.select("slots"):
            from models.demos.blackhole.nc95.tt.fused.xcache import rust

            self.rust = rust.Program(self, staging, slots, CHUNK)

    def words(self, items):
        """Per-bank items ``(bank, src, dst)`` of copies ``(src Banked, src expert, dst Banked, dst expert)``."""
        out = []
        for src, e, dst, s in items:
            for t, x in ((src, e), (dst, s)):
                if expert_run(t.layout) != self.run:
                    raise ValueError(f"xcache: run {expert_run(t.layout)} of {t.layout} != the copier's {self.run}")
                if not 0 <= x < t.layout.E:
                    raise ValueError(f"xcache: expert {x} outside [0, {t.layout.E}) of {t.layout}")
            if self.rust is not None:
                a, b = self.rust.place(src, e), self.rust.place(dst, s)
            else:
                a, b = src.buffer_address() + e * self.run, dst.buffer_address() + s * self.run
            out += [(bank, a, b) for bank in range(BANKS)]
        return out

    def copy(self, per_card) -> int:
        """``per_card[d]``: card ``d``'s copies ``(src Banked, src expert, dst Banked, dst expert)`` (at most
        ``capacity``); one list write and one program on queue 0. Returns the copies made (0: nothing enqueued)."""
        if len(per_card) != self.tp:
            raise ValueError(f"xcache: {len(per_card)} item lists for {self.tp} cards")
        total = 0
        for d, items in enumerate(per_card):
            if len(items) > self.capacity:
                raise ValueError(f"xcache: {len(items)} copies on card {d} exceed the capacity {self.capacity}")
            dsts = [(dst.buffer_address(), s) for _src, _e, dst, s in items]
            if len(set(dsts)) != len(dsts):
                raise ValueError(f"xcache: a destination expert is written twice on card {d}")
            words = self.words(items)
            view = self.views[d]
            view[:] = 0
            q, r = divmod(len(words), self.cores)
            at = 0
            for i in range(self.cores):
                n = q + (1 if i < r else 0)
                view[i, 0] = n
                for j, item in enumerate(words[at : at + n]):
                    view[i, 1 + 3 * j : 4 + 3 * j] = item
                at += n
            total += len(items)
        if not total:
            return 0
        if small_rust.select("slots") and self.rust is None:
            raise ValueError("xcache: the copier in Rust doesn't know its tensors (know)")
        ttnn.copy_host_to_device_tensor(self.list_host, self.list, cq_id=0)
        # generic_op: at least an input and an output
        F.run([self.list, self.list], self.descriptor if self.rust is None else self.rust.descriptor)
        self.copies += 1
        return total

    def close(self) -> None:
        ttnn.deallocate(self.list)
