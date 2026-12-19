# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 sampled speculative control (N23): the sampled lanes' accept / pick / final as one-core programs that run right
after N22's spec_ctl programs (which do the greedy work for every lane) and override the sampled lanes' outputs, so a
greedy lane in a sampled step and every greedy step are exactly N22's.

Buffers (`SampCtl`, per decoder, allocated before any capture):
  sp     uint32 [64]: per lane 16 words, sampling.SamplingParams.words (mode 0 = greedy lane);
  qbuf   uint32 [64]: draft-law slots l*K + j: [valid, Sq lo, Sq hi, Wq(d), row max bits] (written by pick; invalid =
         point-mass accept for drafts the host wrote);
  qcache fp32 [1, 1, 32, V] sharded like the head: the drafts' logit rows (row l*K + j), for the residual draw.
The per-step sequence of a sampled verify unit: verify head -> pair (gathered) -> head_sample.rows (gathered stats) ->
spec_ctl.accept -> accept() -> head_sample.residual (gathered) -> final(); draft / chain units: head -> pair ->
head_sample.rows(draft, qcache) -> spec_ctl.pick -> pick().
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.nc95.tt.ops import DRAM
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/samp_ctl/kernels"
CTL = f"{KDIR}/ctl.cpp"


def _u32(mesh, n):
    return ttnn.from_torch(torch.zeros(1, 1, 1, n, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM)


def words_tensor(words, n):
    v = [0] * n
    for i, x in enumerate(words):
        v[i] = ((int(x) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
    return torch.tensor(v, dtype=torch.int32).view(1, 1, 1, n)


class SampCtl:
    """ctl: the decoder's N22 spec_ctl.Ctl (lanes, R, k, positions, one-hots, idx buffers). vocab: full V; tp cards."""

    def __init__(self, ctl, vocab: int, tp: int):
        self.ctl, self.mesh = ctl, ctl.mesh
        self.B, self.R, self.k, self.tp = ctl.B, ctl.R, ctl.k, tp
        mesh = self.mesh
        self.sp, self.qbuf = _u32(mesh, 64), _u32(mesh, 64)
        mapper = ttnn.ShardTensorToMesh(mesh, dim=3) if tp > 1 else ttnn.ReplicateTensorToMesh(mesh)
        self.qcache = ttnn.from_torch(torch.zeros(1, 1, 32, vocab), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, mesh_mapper=mapper, memory_config=DRAM)
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        self.core = resid.cores_for(mesh, 1)[0]
        self.params = [None] * self.B

    # ------------------------------------------------------------------------------------------- host writes
    def set_params(self, params):
        """params[l]: lane l's sampling.SamplingParams (GREEDY for a greedy lane); written only on change"""
        params = list(params)
        if params == self.params:
            return
        words = []
        for p in params:
            words += p.words()
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(words_tensor(words, 64), dtype=ttnn.uint32,
                                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.sp)
        self.params = params

    @property
    def sampled(self) -> bool:
        return any(p is not None and not p.greedy for p in self.params)

    def invalidate(self):
        """drafts written by the host: point-mass accept for the next step"""
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(words_tensor([], 64), dtype=ttnn.uint32,
                                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.qbuf)

    def read_qbuf(self):
        return ttnn.to_torch(ttnn.get_device_tensors(self.qbuf)[0]).reshape(-1).long() & 0xFFFFFFFF

    # ------------------------------------------------------------------------------------------- programs
    def _run(self, mode, stats, pair=None, res=None):
        c = self.ctl
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        rt = [mode, stats.buffer_address(), (pair if pair is not None else stats).buffer_address(),
              (res if res is not None else stats).buffer_address(), self.sp.buffer_address(),
              self.qbuf.buffer_address(), c.drafts.buffer_address(), c.abuf.buffer_address(), c.rec.buffer_address()]
        for l in range(self.B):
            rt += [c.p_i[l].buffer_address(), c.onehot[l].buffer_address(), c.cpos_f[l].buffer_address(),
                   c.cpos_i[l].buffer_address()]
        io = [stats, self.sp, self.qbuf, c.drafts, c.abuf, c.rec, *c.p_i, *c.onehot, *c.cpos_f, *c.cpos_i]
        for t in (pair, res):
            if t is not None:
                io.append(t)
        if c.emb:
            rt += [c.idx_d.buffer_address(), c.idx_c.buffer_address(), c.idx_v.buffer_address()]
            io += [c.idx_d, c.idx_c, c.idx_v]
        k = fp.reader_kernel(CTL, crs, [self.B, self.R, self.k, self.tp, int(c.emb)], [(self.core, rt)])
        cbs = [fp.cb_descriptor(0, ttnn.float32, 8192 + 3 * self.tp * 1024, 1, crs)]
        fp.run_program(io, fp.program_descriptor([k], cbs))

    def accept(self, stats):
        """after spec_ctl.accept: stats = the verify's gathered head_sample rows [tp, 1, B*R, 16]"""
        self._run(0, stats)

    def pick(self, stats, pair):
        """after spec_ctl.pick: stats / pair = the draft head's gathered head_sample rows / greedy pairs [tp, 1, B, *]"""
        self._run(1, stats, pair=pair)

    def final(self, stats, res):
        """after head_sample.residual: res = its gathered rows [tp, 1, B, 16]"""
        self._run(2, stats, res=res)
