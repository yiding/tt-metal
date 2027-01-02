# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38 expert cache device helpers: banked slot tensors, their host twins and the slot copy program.

Port of q38fn ``ttnn/fused/expert_cache`` (``SlotCopier``: a fixed program reading its items from a device work list)
to the N16 banked layout (tt/fused/xlayout): a half expert of a banked matrix with ``U % 8 == 0`` (nc95 w1 U = 64, w2
U = 48) is one contiguous run in each of the 8 DRAM banks at the same bank offset, ``e * run`` from the buffer's bank
address (``run`` = 110,592 B for both nc95 matrices with bf4, 208,896 B with bf8). So a copy item is ``(bank, source, destination)``, each a tensor's
number in the program and an expert in it (rust.py), and one program serves all tensors of the same run size (staging
position -> slot, and slot -> staging for the assert-mode read-back). q38fn's remap kernel has no counterpart: the
remap is in the fused ``moe_route`` (ROUTE_REMAP).

ttnn has no partial DRAM write, so an upload is a whole-tensor write of a small staging tensor (``BankedTwin``)
followed by the copy into the slot. All cards make the same copies, each of its half of the experts.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch
import ttnn

from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import xlayout as XL
from models.demos.blackhole.nc95.tt.fused.xcache import rust

BANKS = XL.BANKS
CORES = 16  # copy cores (column-major prefix of the grid)
CHUNK = 27648  # bytes; a core copies in quarters of it, in whole tiles (12 of bf4, 6 of bf8), see rust.py


def expert_run(lay) -> int:
    """Bytes of one expert per bank of a banked matrix of layout ``lay`` (``xlayout.Layout``)."""
    if lay.U % BANKS:
        raise ValueError(f"{lay}: U = {lay.U} is not a multiple of {BANKS}: an expert is not one run per bank")
    return lay.U // BANKS * lay.unit_tiles * lay.tile_bytes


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


def host_image(tp: int, lay, zeros: dict | None = None):
    """A zeroed host tensor of the spec of ``lay``'s bank buffer, and its writable uint8 view per card (bank after bank). zeros: a dict that
    a caller of several images passes to all of them: it keeps the torch zeros that they are made from (making those takes longer than
    the image)."""
    per_bank = lay.bank_units * lay.unit_tiles
    shape = (1, 1, 32, 32 * per_bank * BANKS)
    zeros = {} if zeros is None else zeros
    if shape not in zeros:
        zeros[shape] = torch.zeros(shape, dtype=torch.bfloat16)
    shards = [ttnn.from_torch(zeros[shape], dtype=XL.DTYPE[lay.bits], layout=ttnn.TILE_LAYOUT) for _ in range(tp)]
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, tp)) if tp > 1 else shards[0]
    views = [_writable(host, d) for d in range(tp)]
    want = BANKS * per_bank * lay.tile_bytes
    if any(v.size != want for v in views):
        raise RuntimeError(f"banked image {lay}: host bytes {[v.size for v in views]} != {want}")
    return host, views


def banked_twin(mesh, tp: int, lay) -> BankedTwin:
    """A zeroed host twin and an (unwritten) bank buffer of layout ``lay`` on ``mesh``."""
    host, views = host_image(tp, lay)
    return BankedTwin(XL.Banked(XL.bank_buffer(lay, mesh), lay), host, views)


class SlotCopier:
    """Per-bank run copies between banked tensors of one run size, one fixed program (work list on the device: a
    ``[CORES, row_words]`` uint32 row-major list, the same for all cards, row ``i`` = core ``i``'s items). Per copy the host writes the
    list (one mesh write on queue 0) and runs the cached program on queue 0; the program and its runtime args never
    change. ``capacity``: experts per copy (each is 8 bank items). Before the first copy :meth:`know` names all tensors."""

    rust = None  # rust.Program: the program, and the numbers of its tensors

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
        self.copies = 0

    def know(self, staging, slots) -> None:
        """All tensors that copies will have as source or target, before the first copy."""
        self.rust = rust.Program(self, staging, slots, CHUNK)

    def words(self, items):
        """Per-bank items ``(bank, src, dst)`` of copies ``(src Banked, src expert, dst Banked, dst expert)``."""
        out = []
        if items and self.rust is None:
            raise ValueError("xcache: the copier doesn't know its tensors yet (know)")
        for src, e, dst, s in items:
            for t, x in ((src, e), (dst, s)):
                if expert_run(t.layout) != self.run:
                    raise ValueError(f"xcache: run {expert_run(t.layout)} of {t.layout} != the copier's {self.run}")
                if not 0 <= x < t.layout.E:
                    raise ValueError(f"xcache: expert {x} outside [0, {t.layout.E}) of {t.layout}")
            a, b = self.rust.place(src, e), self.rust.place(dst, s)
            out += [(bank, a, b) for bank in range(BANKS)]
        return out

    def copy(self, items) -> int:
        """``items``: every card's copies ``(src Banked, src expert, dst Banked, dst expert)`` (at most ``capacity``); one
        list write and one program on queue 0. Returns the copies made (0: nothing enqueued)."""
        if len(items) > self.capacity:
            raise ValueError(f"xcache: {len(items)} copies exceed the capacity {self.capacity}")
        dsts = [(dst.buffer_address(), s) for _src, _e, dst, s in items]
        if len(set(dsts)) != len(dsts):
            raise ValueError("xcache: a destination expert is written twice")
        words = self.words(items)
        if not words:
            return 0
        rows = np.zeros((self.cores, self.row_words), np.uint32)
        q, r = divmod(len(words), self.cores)
        at = 0
        for i in range(self.cores):
            n = q + (1 if i < r else 0)
            rows[i, 0] = n
            rows[i, 1 : 1 + 3 * n] = [x for item in words[at : at + n] for x in item]
            at += n
        for view in self.views:
            view[:] = rows
        ttnn.copy_host_to_device_tensor(self.list_host, self.list, cq_id=0)
        # generic_op: at least an input and an output
        F.run([self.list, self.list], self.rust.descriptor)
        self.copies += 1
        return len(items)

    def close(self) -> None:
        ttnn.deallocate(self.list)
