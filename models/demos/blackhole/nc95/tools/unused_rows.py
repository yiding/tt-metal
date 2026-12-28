# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rubbish in rows that nobody reads, for checks in the whole model (tools/pad_poison_gate.py --unused). The gate's own fills are before a pass
or a step, and the programs in between write over them, so these two places never had its numbers when their kernel ran:

  sorted   moe_grouped's sorted rows in DRAM: all of the tensor gets the number just before the product writes the experts' rows, so exactly
           the rows behind the last expert's keep it
  buffers  experts_idx's circular buffers: L1 from their start on, of all cores, just before each launch. So the rows from LIVE on of
           `weights` and `ranked` hold it, and `partial` and `out` get it from there

The programs are launched before the model's, also in its recordings, so `install` has to come before the open. leak=True plants a read of
each: rows_leak.rs takes the last sorted page for a real token's sum, and experts_idx.rust.REST gets 4, both only if that isn't finite. So
without rubbish they change nothing, and with it the run has to be different. rest: the REST of both kernels, which writes 0 there."""

from __future__ import annotations

import os
import struct

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
L1_BYTES = 640 << 10  # more than all buffers of experts_idx (checked at each program that is built)
PLACES = ("sorted", "buffers")


def word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


class UnusedRows:
    def __init__(self, value: float | None, places=PLACES, leak: bool = False, rest: tuple[int, int] = (0, 0)):
        """value: None for no rubbish. rest: moe_grouped's and experts_idx's REST"""
        self.value, self.places, self.leak, self.rest = value, tuple(places), leak, rest
        self.stats, self.undo = {"sorted fills": 0, "sorted leaks": 0, "buffer fills": 0, "largest buffers": 0}, []

    def launch(self, name, tensors, constants, shared, cores):
        from models.demos.blackhole.nc95.tt import fused as F
        from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

        rust = helper()
        k = kernel_of(rust, os.path.join(KERNELS, f"{name}.rs"), **constants)
        args = [(c, k.Args(core=i) if "core" in k.KERNEL["args"] else k.Args()) for i, c in enumerate(cores)]
        F.run([*tensors.values()] * (2 if len(tensors) == 1 else 1), rust.fused([k.part(tensors, args, shared=k.Shared(**shared))], {}))

    def fill(self, sorted_):
        from models.demos.blackhole.nc95.tt.fused.moe_grouped import rust

        cores = rust.grid(sorted_.device())
        self.launch("rows_fill", dict(to=sorted_), dict(WORD=word(self.value)), dict(cores=len(cores), pages=int(sorted_.shape[-2])), cores)
        self.stats["sorted fills"] += 1

    def patch(self, module, name, new):
        self.undo.append((module, name, getattr(module, name)))
        setattr(module, name, new)

    def install(self):
        from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, l1_fill, moe_grouped as MG

        gemm, combine, run, program = MG.gemm, MG.combine, XI.run, XI.rust.program
        on = {p: p in self.places for p in PLACES}

        def gemm_(lat, d, rl, w1, w2, out_sorted, *, pass_index, clamp):
            if on["sorted"] and self.value is not None and pass_index == 0:
                self.fill(out_sorted)
            return gemm(lat, d, rl, w1, w2, out_sorted, pass_index=pass_index, clamp=clamp)

        def combine_(out_sorted, d, out, *, pass_index):
            combine(out_sorted, d, out, pass_index=pass_index)
            if on["sorted"] and self.leak and pass_index == d.geo.max_passes - 1:
                self.launch("rows_leak", dict(sorted=out_sorted, out=out), {}, {"page": d.geo.cap_rows - 1, "row": d.geo.tokens - 1}, [(0, 0)])
                self.stats["sorted leaks"] += 1

        def run_(lat, *a, **kw):
            if on["buffers"] and self.value is not None:
                l1_fill.fill(lat.device(), L1_BYTES, pattern=word(self.value))
                self.stats["buffer fills"] += 1
            return run(lat, *a, **kw)

        def program_(*a, **kw):
            d = program(*a, **kw)
            size = sum(int(c.total_size) for c in d.cbs)
            self.stats["largest buffers"] = max(self.stats["largest buffers"], size)
            if size > L1_BYTES:
                raise RuntimeError(f"experts_idx has {size} bytes of buffers, unused_rows fills only {L1_BYTES}")
            return d

        for m, name, new in ((MG, "gemm", gemm_), (MG, "combine", combine_), (XI, "run", run_), (XI.rust, "program", program_),
                             (MG.rust, "REST", self.rest[0]), (XI.rust, "REST", self.rest[1] | 4 * (self.leak and on["buffers"]))):
            self.patch(m, name, new)
        return self

    def remove(self):
        while self.undo:
            setattr(*self.undo.pop())
