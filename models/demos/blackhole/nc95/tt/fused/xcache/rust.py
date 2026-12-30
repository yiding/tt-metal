# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The expert cache's copies in safe Rust (kernels/slot_copy.rs).

A kernel in safe Rust can't use an address from the device's list, so an item of it has numbers of tensors instead, and the program has
all tensors: the staging places and the slots of all cached layers. They are allocated once, before the first copy, and stay where
they are until the manager closes, and no copy is recorded into a trace; so the program is made once. A tensor at an address
that the program doesn't have is refused.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.config import tile_bytes
from models.demos.blackhole.nc95.tt import fused as F
from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import kernel_of

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "slot_copy.rs")


class Program:
    """The program for these tensors, and their numbers in it. copier: the SlotCopier; staging, slots: ``xlayout.Banked``"""

    def __init__(self, copier, staging, slots, chunk_bytes: int):
        self.number = {t.buffer_address(): i for i, t in enumerate([*staging, *slots])}
        if len(self.number) != len(staging) + len(slots) or len(self.number) > 1 << 16:
            raise ValueError(f"xcache: {len(staging)} staging tensors and {len(slots)} slot tensors at {len(self.number)} addresses")
        # Two data movement cores copy, each every second chunk, with three in L1: 41 KB of L1 in all.
        # With chunks of twice the size a copy took 5 to 17 us longer
        formats = {b.layout.bits for b in (*staging, *slots)}
        if len(formats) != 1:
            raise ValueError(f"xcache: tensors of {len(formats)} formats ({sorted(formats)} bits), a program copies one")
        (bits,) = formats
        run, chunk = copier.run // tile_bytes(bits), chunk_bytes // tile_bytes(bits) // 4
        if run % (2 * chunk):
            raise ValueError(f"xcache: {run} tiles of an expert in a bank are not a whole number of pairs of {chunk} tiles")
        k = kernel_of(small_rust.helper(), KERNEL, STAGING=len(staging), SLOTS=len(slots), RUN=run, CHUNK=chunk, WORDS=copier.row_words, WEIGHT_BITS=bits)
        tensors = dict(list=copier.list, staging=[b.t for b in staging], slots=[b.t for b in slots])
        self.descriptor = k.program(tensors, [((w.core.x, w.core.y), {"row": w.index}) for w in F.grid_cores(copier.mesh, copier.cores)])

    def place(self, banked, expert: int) -> int:
        """An item's word for this expert of this tensor"""
        at = self.number.get(banked.buffer_address())
        if at is None:
            raise ValueError(f"xcache: the tensor at {banked.buffer_address()} is not one that the copy program has")
        return at << 16 | expert
