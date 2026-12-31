# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Linears of a decode step in one program with the residual that makes their x (kernels/linear_go.rs with resid/kernels/step_go.rs and summer_go.rs):

    joined = Joined(weights, plans, read=0)
    streams, reads = resid.run(S, .., shards=.., joined=joined)
    joined.outs

The linears' cores read their weights from the program's start on, as far as their buffers have room, and take x, the shard of read `read`, when all cores of the residual have written it. So they have other
cores than the residual: those in the rows of the grid above it, less the ones with x. The outputs have the bits of linears.run."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import linears
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of, refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SOURCE = os.path.join(os.path.dirname(linears.SOURCE), "linear_go.rs")
# Blocks of a weight in a core's buffer, and requests under way at the same time. The residual reads from the same banks at its start: with more requests, or fewer blocks, a step is longer (note "2026-12-31 - nc95 weights read ahead")
HOLD, AHEAD = 8, 1


def form(plan, dtype, out=ttnn.bfloat16) -> linears.Form:
    f = linears.form(plan, dtype, out)
    return f._replace(constants=f.constants | dict(HOLD=min(HOLD, f.k // f.constants["ROWS"]), AHEAD=AHEAD))


class Joined:
    """The linears of one launch. weights, plans, dtypes: as for linears.run. read: which of the residual's reads is x"""

    def __init__(self, weights, plans, dtypes=None, *, read: int = 0):
        self.weights, self.plans, self.dtypes, self.read = list(weights), list(plans), dtypes or [ttnn.bfloat16] * len(plans), read
        self.x, self.outs = None, []

    def take(self, shards):
        """The shards of the residual's reads: from here on the linears have their x and their outputs"""
        x = shards[self.read] if self.read < len(shards) else None
        refuse("linears.joined", "the read has no shard" if x is None else linears.unsupported(x, self.weights, self.plans, self.dtypes, [(p and p.n,) for p in self.plans]))
        self.forms = [form(p, w.dtype, d) for p, w, d in zip(self.plans, self.weights, self.dtypes)]
        if any(f.constants["SPREAD"] or f.constants["WHOLE"] for f in self.forms):
            refuse("linears.joined", "interleaved weights, or cores that hold all of x")
        self.x, rows = x, int(tuple(x.shape)[-2])
        self.outs = [fp.allocate([1, 1, rows, p.n], d, ttnn.TILE_LAYOUT, x.device()) for p, d in zip(self.plans, self.dtypes)]
        self.owners = tuple((int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(x.memory_config().shard_spec.grid))
        self.key = (SOURCE, self.owners, self.read, *((f.n, f.bank_tiles, f.readers, *f.constants.values()) for f in self.forms))

    def cores(self, height: int) -> list:
        """For each weight [(logical core, arguments)], in the grid's first `height` rows"""
        return linears.cores(helper(), self.x.device(), self.forms, set(self.owners), [(p.n,) for p in self.plans], height)

    def parts(self, *of) -> list:
        """The kernels' parts of the program. of: their cores"""
        kernels = [kernel_of(helper(), SOURCE, **f.constants) for f in self.forms]
        return [k.part(dict(x=self.x, weights=w, outs=[out]), of[i] if of else None, compute=linears.compute_config(f), shared=dict(rows=int(tuple(self.x.shape)[-2]), start=0))
                for i, (k, f, w, out) in enumerate(zip(kernels, self.forms, self.weights, self.outs))]
