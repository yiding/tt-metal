# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 device-side speculative accept (N22): the host decisions of a speculative step between the verify and the
draft as one-core programs, so they run inside the step's traces.

  accept(ctl, pair)   after the verify head: target tokens, accepted rows a_l, one-hot tiles, chain positions;
  pick(ctl, pair)     after a draft / chain head: the lane's draft token into the device draft list (and the chain
                      positions advance by one when bump).

Device buffers (`Ctl`, allocated once per decoder, before any capture):
  drafts uint32 [1, 32]: lane l's draft j at word l*k + j (the accept's input; picks write them), word 31 = pick count;
  abuf   uint32 [1, 32]: a_l at word l (gdp_commit's device row; N29: the next verify's folded commit, R - 1 = none);
  rec    uint32 [1, 64]: tgt at words l*R + r, a_l at 32 + l, picked drafts at 48 + l*k + n (the host's one read).
Exact: the pick is NC95Device.pick_top1 (larger maximum, lower card on ties, -0 == +0).

Stage 2 (emb: the device embedding, `DevEmbedding`): the programs also write the token ids of the step's embedding
lookups (idx_d: the draft rows = tgt; idx_c: the next chain row; idx_v: the next verify rows [tgt[a], d1..dk]) and
advance() writes the next verify positions, so a whole speculative step is one trace and the next step's inputs are
already on the device.

With `ctl` in NC95_SAMPLER_RUST the kernel is kernels/ctl.rs (rust.py), with the same numbers in all tensors.
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust
from models.demos.blackhole.nc95.tt.ops import DRAM
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/spec_ctl/kernels"
CTL = f"{KDIR}/ctl.cpp"
REC_WORDS = 64


def _u32(mesh, n):
    return ttnn.from_torch(torch.zeros(1, 1, 1, n, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM)


def fits(lanes: int, R: int, k: int) -> bool:
    """N54 S3b: the kernel's (kernels/ctl.cpp) real limits, not a lane count: the pair rows and the one-hot row of
    every lane in face 0 of their tiles (lanes * R <= 16), idx_d / idx_v one 64-byte page (lanes * R <= 16), the
    record's picks at words 48 + l*k + n (lanes * k <= 16) and the drafts below the pick counter in word 31. Holds for
    4 lanes at depth 2 (12 rows, 8 picks); 2 lanes at depth 3 (8, 6) as before; not 4 lanes at depth 4 (20 rows)."""
    return 1 <= lanes and lanes * R <= 16 and lanes * k <= 16 and R == k + 1


class Ctl:
    """Per-decoder device control buffers. lanes: B; R rows per lane; k drafts per lane.
    p_i[l]: lane l's verify row-0 int32 position tensor; onehot[l]: lane l's one-hot fp32 tile tensor;
    cpos_f[l] / cpos_i[l]: lane l's chain position tensors (fp32 tile [1, 1, 1, 1], int32 [1])."""

    def __init__(self, mesh, lanes, R, k, p_i, onehot, cpos_f, cpos_i, vpos_f=None, vpos_i=None):
        """vpos_f[l] / vpos_i[l] (stage 2): lane l's verify position tensors (fp32 tile [*, R, 1], R int32 [1]);
        given = the embedding mode (idx buffers, advance())."""
        assert fits(lanes, R, k), (lanes, R, k)
        self.mesh, self.B, self.R, self.k = mesh, lanes, R, k
        self.drafts, self.abuf, self.rec = _u32(mesh, 32), _u32(mesh, 32), _u32(mesh, REC_WORDS)
        self.fold_pend = {}  # N29 (tt/gdp.py): the states whose commit (row a in abuf) a later verify folds in
        self.p_i, self.onehot, self.cpos_f, self.cpos_i = list(p_i), list(onehot), list(cpos_f), list(cpos_i)
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        self.core = resid.cores_for(mesh, 1)[0]
        self.reset_abuf()  # N29: nothing pending before the first accept (the folding verify reads it)
        self.emb = vpos_f is not None
        if self.emb:
            self.vpos_f, self.vpos_i = list(vpos_f), [list(v) for v in vpos_i]
            assert all(len(v) == R for v in self.vpos_i)
            self.idx_d, self.idx_c, self.idx_v = _u32(mesh, lanes * R), _u32(mesh, lanes), _u32(mesh, lanes * R)

    def reset_abuf(self):
        """N29: every abuf word <- R - 1 (all rows accepted: no commit pending; host -> device)"""
        v = torch.full((1, 1, 1, 32), self.R - 1, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(v, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=self._rep), self.abuf)

    def set_drafts(self, drafts):
        """drafts[l]: lane l's k drafts (host -> device; the pick counter reset). An id may be tt/grammar.NO_TOKEN
        (0xFFFFFFFF: every kernel compares ids as uint32, so it is no column and no target)."""
        from models.demos.blackhole.nc95.tt.fused.samp_ctl import words_tensor

        w = [0] * 32
        for l, d in enumerate(drafts):
            w[l * self.k : l * self.k + len(d)] = [int(t) for t in d]
        v = words_tensor(w, 32)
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
        if sampler_rust.select("ctl"):
            from models.demos.blackhole.nc95.tt.fused.spec_ctl import rust

            fp.run_program(*rust.program(self, mode, pair, bump))
            return
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(self.core, self.core)])
        rt = [mode, pair.buffer_address(), self.drafts.buffer_address(), self.abuf.buffer_address(),
              self.rec.buffer_address(), bump]
        for l in range(self.B):
            rt += [self.p_i[l].buffer_address(), self.onehot[l].buffer_address(), self.cpos_f[l].buffer_address(),
                   self.cpos_i[l].buffer_address()]
        io = [pair, *self.p_i, self.drafts, self.rec, self.abuf, *self.onehot, *self.cpos_f, *self.cpos_i]
        if self.emb:
            rt += [self.idx_d.buffer_address(), self.idx_c.buffer_address(), self.idx_v.buffer_address()]
            for l in range(self.B):
                rt += [self.vpos_f[l].buffer_address()] + [t.buffer_address() for t in self.vpos_i[l]]
            io += [self.idx_d, self.idx_c, self.idx_v, *self.vpos_f, *[t for v in self.vpos_i for t in v]]
        k = fp.reader_kernel(CTL, crs, [self.B, self.R, self.k, tp, int(self.emb)], [(self.core, rt)])
        cbs = [fp.cb_descriptor(0, ttnn.float32, 8192, 1, crs)]
        fp.run_program(io, fp.program_descriptor([k], cbs))

    def advance(self, pair):
        """(stage 2) the next verify positions p_l + a_l + 1 + r. pair: any [tp, 1, *, 2] tensor (not read; keeps
        the program's io / tp the same as accept's)."""
        assert self.emb
        self._run(2, pair)

    def accept(self, pair):
        """pair: the all-gathered verify head pairs fp32 [tp, 1, B*R, 2]."""
        assert int(tuple(pair.shape)[-2]) == self.B * self.R, pair.shape
        self._run(0, pair)

    def pick(self, pair, bump: bool):
        """pair: the draft / chain head pairs fp32 [tp, 1, B, 2]."""
        assert int(tuple(pair.shape)[-2]) == self.B, pair.shape
        self._run(1, pair, int(bump))


class DevEmbedding:
    """(stage 2, NC95_SPEC_EMB) tok_embeddings on the device: bf16 ROW_MAJOR [V, D / tp] per card (the D columns
    split over the cards, 0.8 GB / card at tp 2); lookup(idx, x) writes the fp32 embedded rows of the uint32 ids idx
    [1, 1, 1, n] into x fp32 [1, 1, n, D] (embedding, typecast, all-gather on D: exact, bf16 -> fp32)."""

    def __init__(self, m):
        self.m, mesh = m, m.mesh
        self.tp = m.tp
        V, D = tuple(m.emb.shape)
        self.V, self.D = V, D
        mapper = ttnn.ShardTensorToMesh(mesh, dim=1) if self.tp > 1 else ttnn.ReplicateTensorToMesh(mesh)
        # N33: the host copy (per-card shards) is kept for release / upload; the first copy pins it (> 32 MB writes)
        self.host = ttnn.from_torch(m.emb.to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        self.w = None
        self.released_addr = None  # the address the table had at its last release (None: not released since)
        self.moved = False  # the last upload landed elsewhere than the last release's address
        self.upload()

    @property
    def resident(self) -> bool:
        return self.w is not None

    def upload(self):
        """(re)allocate the table and copy it from the pinned host copy (bitwise the same table; N32 open_serving
        places it after the warm-up, N33 evicts it during long prefills). Sets `moved` when it lands at another
        address than at the last release: every trace captured against the old address is then stale."""
        if self.w is None:
            w = ttnn.allocate_tensor_on_device(ttnn.Shape([self.V, self.D // self.tp]), ttnn.bfloat16,
                                               ttnn.ROW_MAJOR_LAYOUT, self.m.mesh, DRAM)
            ttnn.copy_host_to_device_tensor(self.host, w)
            self.w = w
            self.moved = self.released_addr is not None and w.buffer_address() != self.released_addr
            self.released_addr = None
        return self.w

    def release(self):
        """free the table's DRAM (no trace using it may run until upload()); keeps the address for `moved`"""
        if self.w is not None:
            self.released_addr = self.w.buffer_address()
            ttnn.deallocate(self.w)
            self.w = None

    def lookup(self, idx, x):
        n = int(tuple(idx.shape)[-1])
        e = ttnn.embedding(ttnn.reshape(idx, [1, n]), self.w, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           memory_config=DRAM)
        e = ttnn.typecast(ttnn.reshape(e, [1, 1, n, self.D // self.tp]), ttnn.float32)
        if self.tp > 1:
            e = self.m.ops.cc.all_gather(e, dim=3, memory_config=DRAM)
        ttnn.copy(e, x)
        ttnn.deallocate(e)
