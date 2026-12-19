# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 device-side speculative accept (N22): the host decisions of a speculative step between the verify and the
draft as one-core programs, so they run inside the step's traces.

  accept(ctl, pair)   after the verify head: target tokens, accepted rows a_l, one-hot tiles, chain positions;
  pick(ctl, pair)     after a draft / chain head: the lane's draft token into the device draft list (and the chain
                      positions advance by one when bump).

Device buffers (`Ctl`, allocated once per decoder, before any capture):
  drafts uint32 [1, 32]: lane l's draft j at word l*k + j (the accept's input; picks write them), word 31 = pick count;
  abuf   uint32 [1, 32]: a_l at word l (gdp_commit's device row);
  rec    uint32 [1, 64]: tgt at words l*R + r, a_l at 32 + l, picked drafts at 48 + l*k + n (the host's one read).
Exact: the pick is NC95Device.pick_top1 (larger maximum, lower card on ties, -0 == +0).
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.nc95.tt.ops import DRAM
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/spec_ctl/kernels"
CTL = f"{KDIR}/ctl.cpp"
REC_WORDS = 64


def _u32(mesh, n):
    return ttnn.from_torch(torch.zeros(1, 1, 1, n, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM)


class Ctl:
    """Per-decoder device control buffers. lanes: B; R rows per lane; k drafts per lane.
    p_i[l]: lane l's verify row-0 int32 position tensor; onehot[l]: lane l's one-hot fp32 tile tensor;
    cpos_f[l] / cpos_i[l]: lane l's chain position tensors (fp32 tile [1, 1, 1, 1], int32 [1])."""

    def __init__(self, mesh, lanes, R, k, p_i, onehot, cpos_f, cpos_i):
        assert lanes * R <= 32 and lanes * k <= 16 and lanes <= 2, (lanes, R, k)
        self.mesh, self.B, self.R, self.k = mesh, lanes, R, k
        self.drafts, self.abuf, self.rec = _u32(mesh, 32), _u32(mesh, 32), _u32(mesh, REC_WORDS)
        self.p_i, self.onehot, self.cpos_f, self.cpos_i = list(p_i), list(onehot), list(cpos_f), list(cpos_i)
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        self.core = resid.cores_for(mesh, 1)[0]

    def set_drafts(self, drafts):
        """drafts[l]: lane l's k drafts (host -> device; the pick counter reset)."""
        v = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        for l, d in enumerate(drafts):
            for j, t in enumerate(d):
                v[0, 0, 0, l * self.k + j] = int(t)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=self._rep), self.drafts)

    def read(self):
        """the record (host torch int64 [64]): one device read."""
        return ttnn.to_torch(ttnn.get_device_tensors(self.rec)[0]).reshape(-1).long()

    def tgt(self, rec):
        return [rec[l * self.R : (l + 1) * self.R].tolist() for l in range(self.B)]

    def acc(self, rec):
        return [int(rec[32 + l]) for l in range(self.B)]

    def picked(self, rec, n):
        """lane l's picks 0..n-1"""
        return [rec[48 + l * self.k : 48 + l * self.k + n].tolist() for l in range(self.B)]

    def _run(self, mode, pair, bump=0):
        tp = int(tuple(pair.shape)[0])
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        rt = [mode, pair.buffer_address(), self.drafts.buffer_address(), self.abuf.buffer_address(),
              self.rec.buffer_address(), bump]
        for l in range(self.B):
            rt += [self.p_i[l].buffer_address(), self.onehot[l].buffer_address(), self.cpos_f[l].buffer_address(),
                   self.cpos_i[l].buffer_address()]
        k = fp.reader_kernel(CTL, crs, [self.B, self.R, self.k, tp], [(self.core, rt)])
        cbs = [fp.cb_descriptor(0, ttnn.float32, 8192, 1, crs)]
        io = [pair, *self.p_i, self.drafts, self.rec, self.abuf, *self.onehot, *self.cpos_f, *self.cpos_i]
        fp.run_program(io, fp.program_descriptor([k], cbs))

    def accept(self, pair):
        """pair: the all-gathered verify head pairs fp32 [tp, 1, B*R, 2]."""
        assert int(tuple(pair.shape)[-2]) == self.B * self.R, pair.shape
        self._run(0, pair)

    def pick(self, pair, bump: bool):
        """pair: the draft / chain head pairs fp32 [tp, 1, B, 2]."""
        assert int(tuple(pair.shape)[-2]) == self.B, pair.shape
        self._run(1, pair, int(bump))
