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

N45b (q38fn parity: draft laws survive a decoder switch, as q38fn's q-row moves between batch families): a
`SharedLaws` (one per tt/lanes.LaneDriver) holds lane-major qbuf / qcache used by the two-lane decoder (lanes 0..B-1 at
slots l*K + j) and by each lane's B=1 decoder (`SampCtl(..., laws=shared, lane=L)`: its lane 0 is global lane L, slot
base `qbase` = L * K, passed to head_sample / samp_ctl as a runtime arg). The host records per global lane which
drafts the slots hold laws for (`note`: the drafts, their params and the verify position they are for); a decoder
taking over a lane (`fresh`) keeps the laws when they match exactly (`keep`), else clears that lane's slots only
(`invalidate(lanes)`: point-mass accept, as before). Without `laws` a SampCtl owns its buffers at qbase 0 (unchanged).

With `ctl` in NC95_SAMPLER_RUST the kernel is kernels/ctl.rs (rust.py), with the same numbers in all tensors.
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust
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


def _qcache(mesh, vocab, tp):
    mapper = ttnn.ShardTensorToMesh(mesh, dim=3) if tp > 1 else ttnn.ReplicateTensorToMesh(mesh)
    return ttnn.from_torch(torch.zeros(1, 1, 32, vocab), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=mapper, memory_config=DRAM)


class SharedLaws:
    """N45b: the lane-major draft-law buffers of one LaneDriver (lanes x depth k slots) and the host's record of whose
    laws they hold (`own[lane]` = (drafts, params, verify position) or None)."""

    def __init__(self, mesh, vocab: int, tp: int, lanes: int, k: int):
        assert lanes * k <= 8, (lanes, k)  # qbuf: 8 slots of 8 words
        self.lanes, self.k = lanes, k
        self.qbuf, self.qcache = _u32(mesh, 64), _qcache(mesh, vocab, tp)
        self.own = [None] * lanes
        self.writer = [None] * lanes  # id of the decoder whose sampled step last wrote the lane's slots

    def drop(self, lane: int):
        """N34: lane `lane`'s state was rewritten outside its decoders (prefix-cache restore / rollback / reset /
        prefill): its record is dropped, so laws noted for another history are never kept on an identical (drafts,
        params, position); its next sampled step takes the drafts as point masses (as after start()). The device slots
        are left as they are (no valid record points at them); the other lanes' records stay."""
        self.own[lane] = None
        self.writer[lane] = None


class SampCtl:
    """ctl: the decoder's N22 spec_ctl.Ctl (lanes, R, k, positions, one-hots, idx buffers). vocab: full V; tp cards.
    laws / lane (N45b): share `laws` (a SharedLaws), this decoder's lane 0 being global lane `lane`."""

    def __init__(self, ctl, vocab: int, tp: int, laws: SharedLaws | None = None, lane: int = 0):
        self.ctl, self.mesh = ctl, ctl.mesh
        self.B, self.R, self.k, self.tp = ctl.B, ctl.R, ctl.k, tp
        mesh = self.mesh
        self.sp = _u32(mesh, 64)
        self.laws, self.lane0 = laws, lane
        if laws is None:
            self.qbuf, self.qcache, self.qbase = _u32(mesh, 64), _qcache(mesh, vocab, tp), 0
        else:
            assert laws.k == self.k and lane + self.B <= laws.lanes, (laws.k, self.k, lane, self.B, laws.lanes)
            self.qbuf, self.qcache, self.qbase = laws.qbuf, laws.qcache, lane * self.k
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

    def invalidate(self, lanes=None):
        """drafts written by the host: point-mass accept for the next step (lanes: this decoder's lanes to clear; None
        = all). Shared laws: only those lanes' slots are cleared (read-modify-write; the other lanes' laws stay)."""
        if lanes is not None and not list(lanes):
            return
        if self.laws is None:  # own buffers: the whole store (pre-N45b)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(words_tensor([], 64), dtype=ttnn.uint32,
                                                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep),
                                            self.qbuf)
            return
        lanes = range(self.B) if lanes is None else list(lanes)
        v = self.read_qbuf().tolist()
        for l in lanes:
            s0 = (self.qbase + l * self.k) * 8
            v[s0 : s0 + self.k * 8] = [0] * (self.k * 8)
            self.laws.own[self.lane0 + l] = None
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(words_tensor(v, 64), dtype=ttnn.uint32,
                                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._rep), self.qbuf)

    # ------------------------------------------------------------------------------------------- N45b law tracking
    def owner_is(self, l, dec) -> bool:
        """whether decoder `dec` wrote lane l's slots last (unshared: always)"""
        return self.laws is None or self.laws.writer[self.lane0 + l] == id(dec)

    def keep(self, l, drafts, params, p) -> bool:
        """whether lane l's slots hold exactly the laws of `drafts` (drawn under params for the verify at p)"""
        return self.laws is not None and self.laws.own[self.lane0 + l] == (tuple(int(d) for d in drafts), params, int(p))

    def note(self, l, dec, drafts, params, p):
        """after a sampled step of decoder `dec`: lane l's slots hold the laws of `drafts` (None: no valid laws)"""
        if self.laws is not None:
            g = self.lane0 + l
            self.laws.own[g] = None if drafts is None else (tuple(int(d) for d in drafts), params, int(p))
            self.laws.writer[g] = id(dec)

    def forget(self, l=0):
        """a new sequence on lane l (start(): host drafts)"""
        if self.laws is not None:
            self.laws.own[self.lane0 + l] = None
            self.laws.writer[self.lane0 + l] = None

    def read_qbuf(self):
        return ttnn.to_torch(ttnn.get_device_tensors(self.qbuf)[0]).reshape(-1).long() & 0xFFFFFFFF

    # ------------------------------------------------------------------------------------------- programs
    def _run(self, mode, stats, pair=None, res=None):
        c = self.ctl
        if sampler_rust.select("ctl"):
            from models.demos.blackhole.nc95.tt.fused.samp_ctl import rust

            fp.run_program(*rust.program(self, mode, stats, pair if pair is not None else res))
            return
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
        rt.append(self.qbase)  # N45b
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
