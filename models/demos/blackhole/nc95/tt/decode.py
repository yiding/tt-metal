# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 traced decode (N4): one trace per DSA key bucket replays a whole target step.

Per step the host writes the embedded input rows and the row positions into persistent device buffers
(`copy_host_to_device_tensor`), replays the trace of the step's key bucket, and reads back the greedy pair
[max logit, argmax] per card (`NC95Device.head_top1`). Everything position dependent is computed on the device from
those buffers: the causal mask (arange <= position), the KV write rows (`paged_update_cache` with int32 indices);
GDP states are updated in place. Rows (`rows`) is a parameter: 1 for plain decode, k+1 for a speculative verify.

Trace safety: every buffer a trace reads or writes across replays (model state, inputs, constants) is allocated
before the first capture, and a trace's own outputs are consumed before another trace runs. A program's first run
allocates its cached resources (e.g. the all-gather's global semaphores); if that happens while a captured trace is
alive, they can land in the trace's freed intermediates and its next replay corrupts them (card hangs, N4). So no
eager work runs while a trace that will replay again is alive: prefill releases all traces
(`NC95Device.release_traces`), and a new key bucket releases all traces, runs its first step eagerly (the real step,
compiling the bucket's programs) and captures afterwards. Only the current bucket's traces are ever resident.
"""

from __future__ import annotations

import os
import time

import torch
import ttnn

from models.demos.blackhole.nc95.tt import dsa as _dsa
from models.demos.blackhole.nc95.tt import grammar
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt.dsa import DevPos, ceil32
from models.demos.blackhole.nc95.tt.ops import DRAM
from models.demos.blackhole.nc95.tt.runtime import trace_mb

MIN_BUCKET = int(os.environ.get("NC95_MIN_BUCKET", "256"))
DEBUG = os.environ.get("NC95_DEBUG") == "1"
# N11: the commit of all GDP states as one fused program (tt/fused/gdp_commit; exact)
COMMIT_FUSED = os.environ.get("NC95_COMMIT_FUSED", "1") != "0"
# N11: speculative draft depth (verify rows = depth + 1). Default 2 (N11 bench: +5.1% geomean steady-state tok/s vs 3,
# -0.9..+12.7% per prompt); revisit as the per-row verify cost falls (depth 3 wins once a verify row is cheap).
SPEC_DEPTH = int(os.environ.get("NC95_SPEC_DEPTH", "2"))
# N22: device-side accept. The verify trace also picks the target tokens, counts the accepted drafts, commits the GDP
# states from that device row and writes the draft one-hot and the chain positions (tt/fused/spec_ctl); the draft and
# chain traces record their tokens on the device. The host reads one record per unit and writes only embedded rows.
# "0" = the host accept (one-hot / position writes, commit trace per accepted row).
SPEC_DEV = os.environ.get("NC95_SPEC_DEV", "1") != "0"
# N22 stage 2 (default on, user 2026-12-19; +0.8 GB / card): tok_embeddings on the device
# (tt/fused/spec_ctl.DevEmbedding), so a whole speculative step (verify, accept, commit, draft, chain, next verify
# inputs) is ONE trace and one record read. "0" = the stage-1 units (host embeds the draft / chain rows).
SPEC_EMB = os.environ.get("NC95_SPEC_EMB", "1") != "0"


def dev_embedding(m):
    """the model's device embedding table (allocated once, before any capture)"""
    if getattr(m, "emb_dev", None) is None:
        from models.demos.blackhole.nc95.tt.fused.spec_ctl import DevEmbedding

        m.emb_dev = DevEmbedding(m)
    return m.emb_dev


def _samp_buffers(m):
    """N23 per-decoder sampling inputs of the plain decoders: lane params sp (uint32 [64]) and an unused draft list"""
    rep = ttnn.ReplicateTensorToMesh(m.mesh)

    def u32(n):
        return ttnn.from_torch(torch.zeros(1, 1, 1, n, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               device=m.mesh, mesh_mapper=rep, memory_config=DRAM)

    return {"sp": u32(64), "dr": u32(32), "params": None, "mesh": m.mesh}


def _set_params(samp, params):
    """write the lane params (a list per lane, or one) to samp["sp"] when they changed"""
    from models.demos.blackhole.nc95.tt.fused.samp_ctl import words_tensor
    from models.demos.blackhole.nc95.tt.sampling import GREEDY

    ps = list(params) if isinstance(params, (list, tuple)) else [params]
    ps = [GREEDY if p is None else p for p in ps]
    if samp["params"] == ps:
        return
    words = []
    for p in ps:
        words += p.words()
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(words_tensor(words, 64), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                    mesh_mapper=ttnn.ReplicateTensorToMesh(samp["mesh"])), samp["sp"])
    samp["params"] = ps


def bucket(nkeys: int, smax: int) -> int:
    b = MIN_BUCKET
    while b < nkeys:
        b *= 2
    return min(b, smax)


def step_bucket(nkeys: int, smax: int) -> int:
    """N52: a decoder's key bucket class (its trace key and DevPos.Sp): bucket() with NC95_DSA_RT_WIDTH 0; with 1
    every bucket past the top-k (the select path) -> smax (one class: the score kernel reads the step's bucket from
    DevPos.rt at run time); with 2 every bucket -> smax (the select path at every length)."""
    b = bucket(nkeys, smax)
    topk = _dsa_select_topk()
    if smax <= topk or not _dsa.SELECT:
        return b
    if _dsa.RT_WIDTH >= 2 or (_dsa.RT_WIDTH == 1 and b > topk):
        return smax
    return b


def _dsa_select_topk() -> int:
    from models.demos.blackhole.nc95.tt.fused.dsa_select import TOPK

    return TOPK



def commit_gdp(states, a, full=False, forbidden=False):
    """N35: the host-row commit of ONE sequence's GDP states (`states`, settled) to their last verify's row a (state S
    <- snapshot a, conv window <- history rows a+1..a+3), shared by SpecDecoder._commit_all, LaneSpecDecoder._commit (per
    lane) and tt/prefix_cache.DeviceOps.rollback so they cannot drift apart. Fused states with COMMIT_FUSED: the
    gdp_commit program (host-row form, one program; a and the addresses are runtime args, outside the program hash);
    a = R - 1 without `full` is a no-op (the verify already left that state). Otherwise GDPLayer.commit per state, which
    runs eager slices / copies: never warmed at the serving open, so refused while program-cache misses are forbidden
    (`forbidden`). Returns "program" / "eager" / "none"."""
    states = list(states)
    if not states:
        return "none"
    if COMMIT_FUSED and all(s.get("fused") for s in states):
        R = int(tuple(states[0]["snap"].shape)[0])
        if a < R - 1 or full:
            from models.demos.blackhole.nc95.tt.fused import gdp_commit

            gdp_commit.run(states, a)
            return "program"
        return "none"
    if forbidden:
        raise RuntimeError("N35: eager GDP commit (GDPLayer.commit: slices / copies) while program-cache misses are "
                           "forbidden; the serving paths commit through the gdp_commit program (NC95_COMMIT_FUSED=1, "
                           "fused GDP states)")
    from models.demos.blackhole.nc95.tt.gdp import GDPLayer

    for s in states:
        GDPLayer.commit(s, a, full)
    return "eager"


def _commit_fold():
    from models.demos.blackhole.nc95.tt import gdp

    return gdp.COMMIT_FOLD


def gdp_states(m, st):
    """the fused GDP layer states of model state st"""
    return [st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "gdp" and st["layers"][bi].get("fused")]


# N41: DevPos.mask (the 0 / -inf causal mask over the key bucket: a slice + le + where of the whole bucket per unit) is
# read only by the dense attention, DSALayer.attend: decode / verify rows take attend_selected when NC95_DSA_SELECT is on
# and the bucket is wider than the indexer's top-k (2048). Above that the mask was built and never read (DP12: 26 us
# plain / 85 us spec per step at 8k, ~0.3-0.5 ms per call at 262k). "auto" builds it only when attend reads it;
# "always" = the previous behaviour (every bucket).
DEVPOS_MASK = os.environ.get("NC95_DEVPOS_MASK", "auto")
assert DEVPOS_MASK in ("auto", "always"), DEVPOS_MASK


def mask_needed(topk: int, Sp: int) -> bool:
    """does a decode / verify DSA call over key bucket Sp read DevPos.mask (DSALayer.__call__ / lanes_attend's dense
    branch: not SELECT, or Sp <= topk; DevPos.pos_f is always set here)"""
    return DEVPOS_MASK == "always" or not _dsa.SELECT or Sp <= topk


def causal_mask(key_ar, pos_f, Sp: int):
    """the 0 / -inf mask [1, 1, rows, Sp] of rows at pos_f over keys 0..Sp-1 (key <= the row's position)"""
    ar = key_ar if Sp == int(tuple(key_ar.shape)[-1]) else ttnn.slice(key_ar, [0, 0, 0, 0], [1, 1, 1, Sp])
    return ttnn.where(ttnn.le(ar, pos_f), 0.0, float("-inf"))


class StepInputs:
    """Persistent device inputs of a `rows`-row step: embedded rows x fp32 [1, 1, rows, D], row positions
    pos_f fp32 [1, 1, rows, 1] and pos_i (rows x int32 [1])."""

    def __init__(self, m, rows: int):
        mesh, rep = m.mesh, ttnn.ReplicateTensorToMesh(m.mesh)
        self.m, self.rows = m, rows
        self.x = ttnn.from_torch(torch.zeros(1, 1, rows, m.d.dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=rep, memory_config=DRAM)
        self.pos_f = ttnn.from_torch(torch.zeros(1, 1, rows, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                     device=mesh, mesh_mapper=rep, memory_config=DRAM)
        self.pos_i = [ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=mesh, mesh_mapper=rep)
                      for _ in range(rows)]
        self._rep = rep

    def set(self, x_rows: torch.Tensor | None, pos0: int | None):
        """x_rows: torch [rows, D] (fp32 embedded rows) or None (x written on the device); positions pos0.. (None:
        positions unchanged)"""
        rep = self._rep
        if x_rows is not None:
            self.set_x(x_rows)
        if pos0 is None:
            return
        p = torch.arange(pos0, pos0 + self.rows, dtype=torch.float32).view(1, 1, self.rows, 1)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(p, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep), self.pos_f)
        for r in range(self.rows):
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([pos0 + r], dtype=torch.int32), dtype=ttnn.int32,
                                                            mesh_mapper=rep), self.pos_i[r])

    def set_x(self, x_rows: torch.Tensor):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x_rows.float().reshape(1, 1, self.rows, -1).contiguous(),
                                                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                                        self.x)

    def share_pos(self, other: "StepInputs"):
        """use `other`'s position tensors (the draft rows sit at the verify's positions)"""
        assert other.rows == self.rows
        self.pos_f, self.pos_i = other.pos_f, other.pos_i

    def devpos(self, key_ar, Sp: int, mask: bool | None = None, base=None) -> DevPos:
        """mask: build DevPos.mask (None = only when the DSA calls read it, `mask_needed`; else None in the DevPos).
        base (N52 RT_WIDTH): (position tile, add) whose row 0 + add gives the step's bucket on the device; None = these
        rows (pos_f, rows): bucket(pos0 + rows), as the host's."""
        rt = None
        if _dsa.RT_WIDTH:
            smax = int(tuple(key_ar.shape)[-1])
            rt = (*(base or (self.pos_f, self.rows)), smax)
        if mask is None:
            mask = mask_needed(self.m.d.idx_topk, Sp) and not (rt is not None and _dsa.selects(
                DevPos(None, None, Sp, self.pos_f, rt), self.m.d.idx_topk))
        return DevPos(self.pos_i, causal_mask(key_ar, self.pos_f, Sp) if mask else None, Sp, self.pos_f, rt)


class Decoder:
    """Greedy target decode for one sequence state `st` (B=1; per-sequence state + inputs, so B lanes would be
    separate StepInputs/states). use_trace=False runs the same ops eagerly (reference for the traced path)."""

    def __init__(self, m, st, rows: int = 1, use_trace: bool = True):
        self.m, self.st, self.rows, self.use_trace = m, st, rows, use_trace
        self.smax = _dsa.DSALayer.smax(next(iter(_dsa_states(m, st))))
        self.inp = StepInputs(m, rows)
        self.key_ar = m.key_arange(self.smax)
        self.vocab_ar = m.vocab_ar
        self.traces = {}  # Sp (greedy) or (Sp, "s" sampled / "h" host-sampled logits) -> (trace id, out)
        self.capture_s = {}
        m.decoders.append(self)
        self.trace_mb = {}  # trace region in use after each capture (MB per card)
        self.samp = _samp_buffers(m) if rows == 1 else None  # N23 (allocated before any capture)
        self.lg_h = None  # N32 serving: persistent host-draw logits tile (host_logits_buf); None: a fresh output

    def host_logits_buf(self):
        """N32: allocate the host-draw ("h") logits output fp32 [1, 1, rows, V/tp] once (open_serving, before the warm):
        the "h" trace then copies its logits into it instead of keeping a fresh 16.7 MB output alive while the trace
        lives (which moved the largest free DRAM block with the sampling mode). Values unchanged (an exact copy)."""
        m = self.m
        if self.lg_h is None:
            self.lg_h = ttnn.from_torch(
                torch.zeros(1, 1, self.rows, m.d.vocab), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(m.mesh, dim=3) if m.tp > 1 else None, memory_config=DRAM)
        return self.lg_h

    def _run(self, Sp, kind="g"):
        dp = self.inp.devpos(self.key_ar, Sp)
        h = self.m.forward_x(self.inp.x, self.st, dp)
        if kind == "s":  # N23 device draw: the gathered head_sample rows
            lg, _, st = self.m.sample_rows(h, self.samp["sp"], self.samp["dr"], [self.inp.pos_i[0]], 1, 1, 1)
            ttnn.deallocate(lg)
            return st, h
        if kind == "h":  # N23 host fallback (top_p < 1 / top_k): the logits
            lg = self.m.ops.linear(h, self.m.W["head"], dtype=ttnn.float32)
            if self.lg_h is None:
                return lg, h
            ttnn.copy(lg, self.lg_h)  # N32 serving: into the persistent tile
            ttnn.deallocate(lg)
            return self.lg_h, h
        return self.m.head_top1(h, self.vocab_ar), h

    def _token(self, out, kind, params, pos0):
        from models.demos.blackhole.nc95.tt import sampling as SM

        if kind == "g":
            return self.m.pick_top1(ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float())
        if kind == "s":
            t = SM.host_pick(ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float(), 0, params.seed, pos0 + 1, SM.DOM_TGT)
        else:
            from models.demos.blackhole.nc95.tt import runtime as R

            t = SM.host_sample(R.to_host(out, self.m.mesh, dim=-1).reshape(-1), params, pos0 + 1)
        return torch.tensor([t])

    def step(self, tokens, pos0: int, params=None):
        """Run the target on `rows` tokens at positions pos0..; returns the greedy token ids (torch [rows]), or (N23,
        rows 1, params a sampling.SamplingParams not greedy) the sampled next token (torch [1]).
        The state's KV rows pos0.. and GDP states advance (callers own st['pos'])."""
        from models.demos.blackhole.nc95.tt import gdp

        gdp.settle(gdp_states(self.m, self.st))  # N29: a speculative decoder's pending commit first
        m = self.m
        kind = "g" if params is None or params.greedy else ("s" if params.device_ok else "h")
        if kind == "s":
            assert self.samp is not None, "sampled decode needs rows == 1"
            _set_params(self.samp, params)
        self.inp.set(m.emb[torch.as_tensor(tokens, dtype=torch.long).reshape(-1)].float(), pos0)
        Sp = step_bucket(pos0 + self.rows, self.smax)
        key = Sp if kind == "g" else (Sp, kind)
        if not self.use_trace:
            pair, h = self._run(Sp, kind)
        elif key in self.traces:
            tid, pair = self.traces[key]
            RS.replayed(self, key)
            ttnn.execute_trace(m.mesh, tid, cq_id=0, blocking=False)
        else:
            m.release_traces()  # before any eager run (module docstring; skipped when resident, N52)
            pair, h = self._run(Sp, kind)  # the real step, eager (compiles the bucket's programs)
            out = self._token(pair, kind, params, pos0)
            t0 = time.time()
            with RS.capturing(self, key) as cap:
                cap.tid = tid = ttnn.begin_trace_capture(m.mesh, cq_id=0)
                tpair, _ = self._run(Sp, kind)
                ttnn.end_trace_capture(m.mesh, tid, cq_id=0)
                self.traces[key] = (tid, tpair)
            self.capture_s[key] = time.time() - t0
            self.trace_mb[key] = trace_mb(m.mesh)
            return out
        return self._token(pair, kind, params, pos0)

    def release(self):
        for tid, _ in self.traces.values():
            ttnn.release_trace(self.m.mesh, tid)
        self.traces.clear()
        RS.forget(self)

    def release_key(self, key):
        """N52 residency: release one key's trace (the region budget's LRU)"""
        tid, _ = self.traces.pop(key)
        ttnn.release_trace(self.m.mesh, tid)
        RS.forget(self, key)


def _dsa_states(m, st):
    for bi, L in m.layers.items():
        if L["kind"] == "dsa":
            yield st["layers"][bi]


class SpecDecoder:
    """Greedy speculative decode with the MTP drafter (depth k): every step is a handful of trace replays.

    Step at position p with the last emitted token t0 and drafts d1..dk (all traced, per key bucket):
      verify   target rows [t0, d1..dk] at p..p+k (GDP snapshots per row), greedy pairs -> host: accepted a;
      commit   (a < k) GDP state <- snapshot a, conv window <- inputs of rows a-2..a (one trace per a);
      draft    drafter rows (target argmax r, target hidden r) at p..p+k (permanent drafter KV rows up to p+a),
               output row a (one-hot from the host) -> draft 1 and the chain hidden;
      chain    k-1 single-row drafter passes at p+a+1.. (rows overwritten by the next step).
    Emits a+1 tokens per step. The target KV rows past p+a are stale until the next verify overwrites them (masked).
    """

    def __init__(self, m, st, depth: int | None = None, use_trace: bool = True, laws=None, lane: int = 0):
        """laws / lane (N45b): a tt/fused/samp_ctl.SharedLaws shared with a two-lane decoder, this state being its lane
        `lane` (draft laws then survive a switch between the two decoders); None = own buffers."""
        from models.demos.blackhole.nc95.tt.gdp import GDPLayer

        depth = SPEC_DEPTH if depth is None else depth
        self.m, self.st, self.k, self.use_trace = m, st, depth, use_trace
        R = depth + 1
        self.R = R
        self.gdp = [st["layers"][bi] for bi, L in m.layers.items() if L["kind"] == "gdp"]
        for bi, L in m.layers.items():
            if L["kind"] == "gdp":
                L["mixer"].alloc_verify(st["layers"][bi], R)
        self._commit = GDPLayer.commit
        self.smax = _dsa.DSALayer.smax(st["mtp"])
        self.vin, self.din, self.cin = StepInputs(m, R), StepInputs(m, R), StepInputs(m, 1)
        rep = ttnn.ReplicateTensorToMesh(m.mesh)

        def z(shape, dt):
            return ttnn.from_torch(torch.zeros(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=m.mesh, mesh_mapper=rep,
                                   memory_config=DRAM)

        D = m.d.dim
        self.Hv = z((1, 1, R, D), ttnn.bfloat16)
        self.Hc = z((1, 1, 1, D), ttnn.bfloat16)
        self.onehot = z((1, 1, R, 1), ttnn.float32)
        self._rep = rep
        self.key_ar = m.key_arange(self.smax)
        self.dev = SPEC_DEV and COMMIT_FUSED and all(s.get("fused") for s in self.gdp)
        self.fold = self.dev and _commit_fold()  # N29: the commit folded into the next verify (tt/gdp.py)
        self.ctl, self._dev_next, self.emb = None, None, None
        self._dev_kind = "g"  # N23: which kind of step left the device inputs ("g" greedy / "s" sampled)
        if self.dev:  # N22 device accept (module SPEC_DEV)
            from models.demos.blackhole.nc95.tt.fused.spec_ctl import Ctl

            self.din.share_pos(self.vin)
            self.emb = dev_embedding(m) if SPEC_EMB else None
            vp = dict(vpos_f=[self.vin.pos_f], vpos_i=[self.vin.pos_i]) if SPEC_EMB else {}
            self.ctl = Ctl(m.mesh, 1, R, depth, [self.vin.pos_i[0]], [self.onehot], [self.cin.pos_f], [self.cin.pos_i[0]],
                           **vp)
            from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl

            self.sctl = SampCtl(self.ctl, m.d.vocab, m.tp, laws=laws, lane=lane)  # N23 (allocated before any capture)
        self.traces = {}
        self.capture_s = {}
        self.trace_mb = {}
        self.warm = False  # False: this step runs eagerly (new bucket / after a release); captures start next step
        self.cur = None  # the key bucket the resident traces belong to
        self._s_ran = False  # N23: the sampled units have run (eagerly) since the last release
        m.decoders.append(self)  # no capture before every unit kind has run eagerly once (see _exec)
        self.stats = {"steps": 0, "accepted": [], "verify_ms": [], "commit_ms": [], "draft_ms": [], "chain_ms": []}

    # ------------------------------------------------------------------------------------------- traced units
    def _fold(self):
        """N29: the folding context of this decoder's verify (device accept + COMMIT_FOLD), or a no-op"""
        import contextlib

        from models.demos.blackhole.nc95.tt import gdp

        return gdp.folding(self.ctl, [self.gdp]) if self.fold else contextlib.nullcontext()

    def _verify(self, Sp):
        with self._fold():
            h = self.m.forward_x(self.vin.x, self.st, self.vin.devpos(self.key_ar, Sp))
        ttnn.copy(h, self.Hv)
        return self.m.head_top1(h, self.m.vocab_ar)

    def _draft(self, Sp):
        g = self.m.mtp_x(self.din.x, self.Hv, self.st, self.din.devpos(self.key_ar, Sp))  # [1, 1, R, D] bf16
        sel = ttnn.sum(ttnn.multiply(ttnn.typecast(g, ttnn.float32), self.onehot), dim=2, keepdim=True)  # row a (one nonzero term: exact)
        sel = ttnn.typecast(sel, ttnn.bfloat16)
        ttnn.copy(sel, self.Hc)
        return self.m.head_top1(sel, self.m.vocab_ar)

    def _chain(self, Sp):
        g = self.m.mtp_x(self.cin.x, self.Hc, self.st, self.cin.devpos(self.key_ar, Sp, base=(self.vin.pos_f, self.R)))
        ttnn.copy(g, self.Hc)
        return self.m.head_top1(g, self.m.vocab_ar)

    # N22 device-accept units: no output tensor; the host reads ctl.rec
    def _verify_dev(self, Sp):
        from models.demos.blackhole.nc95.tt.fused import gdp_commit

        self.ctl.accept(self._verify(Sp))
        if not self.fold:  # N29: else the next verify folds it in
            gdp_commit.run(self.gdp, [0] * len(self.gdp), abuf=self.ctl.abuf)

    def _draft_dev(self, Sp):
        self.ctl.pick(self._draft(Sp), bump=False)

    def _chain_dev(self, Sp):
        self.ctl.pick(self._chain(Sp), bump=True)

    def _step_units(self, Sp):
        """(stage 2) the whole step as one unit: verify + accept + commit, draft, chain, next verify inputs"""
        ctl, emb = self.ctl, self.emb
        self._verify_dev(Sp)
        emb.lookup(ctl.idx_d, self.din.x)
        pair = self._draft(Sp)
        ctl.pick(pair, bump=False)
        for _ in range(self.k - 1):
            emb.lookup(ctl.idx_c, self.cin.x)
            ctl.pick(self._chain(Sp), bump=True)
        emb.lookup(ctl.idx_v, self.vin.x)
        ctl.advance(pair)

    # N23 sampled units (device accept only): the draw, the rejection accept and the drafts' laws on the device
    def _verify_s(self, Sp, masked=False):
        from models.demos.blackhole.nc95.tt.fused import gdp_commit, head_sample

        m, ctl, sc = self.m, self.ctl, self.sctl
        with self._fold():
            h = m.forward_x(self.vin.x, self.st, self.vin.devpos(self.key_ar, Sp))
        ttnn.copy(h, self.Hv)
        pos = [self.vin.pos_i[0]]
        lg, pair, st = m.sample_rows(h, sc.sp, ctl.drafts, pos, 1, self.R, self.k, probe=True, qbase=sc.qbase,
                                     masked=masked)
        ctl.accept(pair)
        sc.accept(st)
        res = head_sample.residual(lg, pair, sc.sp, ctl.drafts, m.vocab_ar, pos, B=1, R=self.R, K=self.k, qc=sc.qcache,
                                   abuf=ctl.abuf, qbuf=sc.qbuf, stats=st, qbase=sc.qbase)
        sc.final(st, m.gather0(res))
        ttnn.deallocate(lg)
        if not self.fold:
            gdp_commit.run(self.gdp, [0] * len(self.gdp), abuf=ctl.abuf)
        return pair

    def _pick_s(self, hrow, bump):
        m, ctl, sc = self.m, self.ctl, self.sctl
        lg, pair, st = m.sample_rows(hrow, sc.sp, ctl.drafts, [self.cin.pos_i[0]], 1, 1, self.k, draft=True, qc=sc.qcache,
                                     qbase=sc.qbase)
        ttnn.deallocate(lg)
        ctl.pick(pair, bump=bump)
        sc.pick(st, pair)
        return pair

    def _draft_s(self, Sp):
        g = self.m.mtp_x(self.din.x, self.Hv, self.st, self.din.devpos(self.key_ar, Sp))
        sel = ttnn.sum(ttnn.multiply(ttnn.typecast(g, ttnn.float32), self.onehot), dim=2, keepdim=True)
        sel = ttnn.typecast(sel, ttnn.bfloat16)
        ttnn.copy(sel, self.Hc)
        return self._pick_s(sel, False)

    def _chain_s(self, Sp):
        g = self.m.mtp_x(self.cin.x, self.Hc, self.st, self.cin.devpos(self.key_ar, Sp, base=(self.vin.pos_f, self.R)))
        ttnn.copy(g, self.Hc)
        return self._pick_s(g, True)

    def _step_units_s(self, Sp, masked=False):
        ctl, emb = self.ctl, self.emb
        self._verify_s(Sp, masked)
        emb.lookup(ctl.idx_d, self.din.x)
        pair = self._draft_s(Sp)
        for _ in range(self.k - 1):
            emb.lookup(ctl.idx_c, self.cin.x)
            self._chain_s(Sp)
        emb.lookup(ctl.idx_v, self.vin.x)
        ctl.advance(pair)

    def _step_sampled(self, t0, drafts, p, params, masks=None):
        """step() under sampling params (N23): device accept path, sampled units; one record read per unit (stage 1)
        or per step (stage 2, NC95_SPEC_EMB)."""
        self._wrapped()
        m, k, R, ctl, sc = self.m, self.k, self.R, self.ctl, self.sctl
        ts = time.time()
        sc.set_params([params])
        drafts = [int(d) for d in drafts]
        emb = self.emb is not None
        nxt_key = (int(t0), tuple(drafts), int(p)) if emb else (int(t0), tuple(drafts))
        # N45b: another decoder sharing the laws ran this lane since: fresh too (its device inputs are not ours)
        fresh = self._dev_next != nxt_key or self._dev_kind != "s" or not sc.owner_is(0, self)
        if emb:
            if fresh:
                self.vin.set(m.emb[torch.tensor([t0] + drafts)].float(), p)
        else:
            self.vin.set(m.emb[torch.tensor([t0] + drafts)].float(), p)
        cmp = drafts if masks is None else grammar.cap(drafts, masks)
        if cmp != drafts:  # N53: a row whose allowed set is unknown must not be reached
            ctl.set_drafts([cmp])
            sc.invalidate()
        elif fresh:  # the device's drafts are not this step's draws
            ctl.set_drafts([drafts])
            if not sc.keep(0, drafts, params, p):  # N45b: unless the shared slots hold exactly their laws
                sc.invalidate()  # point-mass accept for them
        Sp = step_bucket(p + R, self.smax)
        kind, masked = "step_s" if emb else "verify_s", grammar.step_mask(self, masks, R)
        if self.use_trace and not self._s_ran and (kind, Sp) not in self.traces:
            m.release_traces()  # new sampled units: their first (eager) runs happen with no trace alive (once: the
            # release clears warm, so releasing on every uncaptured step would keep the units eager forever)
        self._enter(Sp)
        if emb:
            self._exec((kind, Sp), lambda: self._step_units_s(Sp, masked))
            rec = ctl.read()
            tgt, a = ctl.tgt(rec)[0], ctl.acc(rec)[0]
            nxt = [int(t) for t in ctl.picked(rec, k)[0]]
            t1 = t2 = t3 = time.time()
            self._dev_next = (int(tgt[a]), tuple(nxt), int(p) + a + 1)
        else:
            self._exec((kind, Sp), lambda: self._verify_s(Sp, masked))
            rec = ctl.read()
            tgt, a = ctl.tgt(rec)[0], ctl.acc(rec)[0]
            t1 = time.time()
            self.din.set_x(m.emb[torch.tensor(tgt)].float())
            self._exec(("draft_s", Sp), lambda: self._draft_s(Sp))
            tok = int(ctl.picked(ctl.read(), 1)[0][0])
            nxt = [tok]
            t2 = time.time()
            for j in range(k - 1):
                self.cin.set_x(m.emb[torch.tensor([tok])].float())
                self._exec(("chain_s", Sp), lambda: self._chain_s(Sp))
                tok = int(ctl.picked(ctl.read(), j + 2)[0][j + 1])
                nxt.append(tok)
            t3 = time.time()
            self._dev_next = (int(tgt[a]), tuple(nxt))
        self._dev_kind = "s"
        sc.note(0, self, nxt, params, int(p) + a + 1)  # N45b: the slots hold the laws of the next drafts
        self.warm = True
        self._s_ran = True
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(a)
        s["verify_ms"].append(1e3 * (t1 - ts))
        s["commit_ms"].append(0.0)
        s["draft_ms"].append(1e3 * (t2 - t1))
        s["chain_ms"].append(1e3 * (t3 - t2))
        return tgt[: a + 1], nxt

    def _commit_all(self, a, full=False):
        commit_gdp(self.gdp, a, full)  # (all rows accepted, not full: the verify already left that state)
        return None

    def _exec(self, key, fn):
        """Run unit `fn` (traced per key after its first, eager, run); returns its output pair (device) or None."""
        if not self.use_trace or not self.warm:
            if DEBUG:
                print("spec eager", key, flush=True)
            return fn()
        assert key[0] == "commit" or key[1] == self.cur, (key, self.cur)
        if key in self.traces:
            tid, out = self.traces[key]
            RS.replayed(self, key)
            ttnn.execute_trace(self.m.mesh, tid, cq_id=0, blocking=False)
            return out
        if DEBUG:
            print("spec eager+capture", key, flush=True)
        out = fn()  # the real run, eager
        if out is not None:
            out_host = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        t0 = time.time()
        with RS.capturing(self, key) as cap:
            cap.tid = tid = ttnn.begin_trace_capture(self.m.mesh, cq_id=0)
            tout = fn()
            ttnn.end_trace_capture(self.m.mesh, tid, cq_id=0)
            self.traces[key] = (tid, tout)
        self.capture_s[str(key)] = time.time() - t0
        self.trace_mb[str(key)] = trace_mb(self.m.mesh)
        if DEBUG:
            print("spec trace region MB", key, self.trace_mb[str(key)], flush=True)
        return _Host(out_host) if out is not None else None

    def _tokens(self, out):
        h = out.t if isinstance(out, _Host) else ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        return self.m.pick_top1(h)

    # ------------------------------------------------------------------------------------------- host loop
    def _enter(self, Sp):
        """Every unit of a step uses the step's key bucket Sp = bucket(p + k + 1). A new bucket releases all traces
        and runs the step eagerly (warm-up); captures start with the next step."""
        if Sp != self.cur:
            self.m.release_traces()
            self.cur = Sp

    def start(self, g_last, P):
        """After `NC95Device.prefill(..., mtp=True)` of P tokens: g_last = the drafter output of row P-1. Returns
        the first drafts (draft 1 from g_last, then the chain at P, P+1..)."""
        m = self.m
        self._dev_next = None
        if self.ctl is not None:
            self.sctl.forget(0)  # N45b: host drafts (point mass), whatever the shared slots hold
        self._enter(step_bucket(P + self.R, self.smax))
        if _dsa.RT_WIDTH:  # N52: the chain's run-time bucket reads the verify base (the first step rewrites it)
            self.vin.set(None, P)
        ttnn.copy(g_last, self.Hc)
        if RS.active(m):  # N52: nothing the prefill made outlives its section (Hc holds the copy)
            d = [int(m.pick_top1(ttnn.to_torch(ttnn.get_device_tensors(m.head_top1(self.Hc, m.vocab_ar))[0]).float())[0])]
            ttnn.deallocate(g_last)
            return d + self._chain_from(P, d[0])
        d = [int(m.pick_top1(ttnn.to_torch(ttnn.get_device_tensors(m.head_top1(g_last, m.vocab_ar))[0]).float())[0])]
        return d + self._chain_from(P, d[0])

    def _chain_from(self, p0, d1):
        """k-1 chain passes at p0, p0+1.. from draft d1 (Hc holds the hidden of the row before)."""
        m, out, tok = self.m, [], d1
        for j in range(self.k - 1):
            self.cin.set(m.emb[torch.tensor([tok])].float(), p0 + j)
            Sp = self.cur
            key = ("chain_h" if self.dev else "chain", Sp)  # (start(); the device-accept chain unit is "chain")
            tok = int(self._tokens(self._exec(key, lambda: self._chain(Sp)))[0])
            out.append(tok)
        return out

    def step(self, t0, drafts, p, params=None, masks=None):
        """N29: the GDP states settled (pending commits of other decoders materialized) around _step"""
        from models.demos.blackhole.nc95.tt import gdp

        gdp.settle(self.gdp, keep=self.ctl if self.fold else None)
        self._in_step = True
        try:
            out = self._step(t0, drafts, p, params, masks)
        finally:
            self._in_step = False
        if self.fold:
            gdp.mark_pending(self.ctl, [self.gdp])
        return out

    def _wrapped(self):
        """N52: a folding decoder's step outside step() leaves its commit row unmarked (no settle / mark_pending): the
        next state user folds a stale row (gs 12-25, n52_greedy_steps called _step_sampled directly)"""
        if self.fold and not getattr(self, "_in_step", False):
            raise RuntimeError("nc95: a folding SpecDecoder step must run through step() (N29 settle / mark_pending)")

    def _step(self, t0, drafts, p, params=None, masks=None):
        """One speculative step; returns (emitted tokens, next drafts). params (N23): sampling.SamplingParams; not
        greedy -> the sampled step (rejection sampling on the device; device accept path and device params only).
        masks (N53): the allowed sets of the k + 1 verify rows (tt/grammar row values), greedy or sampled: the sampled
        step with the mask program."""
        self._wrapped()
        if masks is not None:
            from models.demos.blackhole.nc95.tt.sampling import GREEDY

            params = GREEDY if params is None else params
            assert self.dev and (params.greedy or params.device_ok), ("masked decode needs NC95_SPEC_DEV", params)
            return self._step_sampled(t0, drafts, p, params, masks)
        if params is not None and not params.greedy:
            assert self.dev and params.device_ok, ("sampled speculative decode needs NC95_SPEC_DEV and device params", params)
            return self._step_sampled(t0, drafts, p, params)
        if self.dev and self._dev_kind == "s":  # the device's drafts are a sampled step's: rewrite them
            self._dev_next, self._dev_kind = None, "g"
            if self.use_trace and self.traces:  # the sampled traces stay alive: no greedy first (eager) run under them
                self.m.release_traces()
        if self.dev:
            return self._step_emb(t0, drafts, p) if self.emb is not None else self._step_dev(t0, drafts, p)
        m, k = self.m, self.k
        ts = time.time()
        rows = [t0] + list(drafts)
        self.vin.set(m.emb[torch.tensor(rows)].float(), p)
        Sp = step_bucket(p + self.R, self.smax)
        self._enter(Sp)
        tgt = self._tokens(self._exec(("verify", Sp), lambda: self._verify(Sp))).tolist()
        a = 0
        while a < k and drafts[a] == tgt[a]:
            a += 1
        t1 = time.time()
        if not self.warm and self.use_trace:
            # warm-up step (eager): run every commit variant once, then the real one (full: also for a == k), so
            # no program of any unit first runs (allocating its cached resources) after a trace was captured
            for b in range(k):
                self._commit_all(b, full=True)
            self._commit_all(a, full=True)
        elif a < k:
            self._exec(("commit", a), lambda: self._commit_all(a))
        t2 = time.time()
        oh = torch.zeros(1, 1, self.R, 1)
        oh[0, 0, a, 0] = 1.0
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(oh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep), self.onehot)
        self.din.set(m.emb[torch.tensor(tgt)].float(), p)
        d1 = int(self._tokens(self._exec(("draft", Sp), lambda: self._draft(Sp)))[0])
        t3 = time.time()
        nxt = [d1] + self._chain_from(p + a + 1, d1)
        t4 = time.time()
        self.warm = True
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(a)
        s["verify_ms"].append(1e3 * (t1 - ts))
        s["commit_ms"].append(1e3 * (t2 - t1))
        s["draft_ms"].append(1e3 * (t3 - t2))
        s["chain_ms"].append(1e3 * (t4 - t3))
        return tgt[: a + 1], nxt

    def _step_emb(self, t0, drafts, p):
        """(stage 2) step() as one trace replay and one record read; the host writes inputs only when the device's
        next-step inputs are not this step's (start, another decoder on the state)."""
        m, k, R, ctl = self.m, self.k, self.R, self.ctl
        ts = time.time()
        drafts = [int(d) for d in drafts]
        if self._dev_next != (int(t0), tuple(drafts), int(p)):
            self.vin.set(m.emb[torch.tensor([t0] + drafts)].float(), p)
            ctl.set_drafts([drafts])
        Sp = step_bucket(p + R, self.smax)
        self._enter(Sp)
        self._exec(("step", Sp), lambda: self._step_units(Sp))
        rec = ctl.read()
        tgt, a = ctl.tgt(rec)[0], ctl.acc(rec)[0]
        nxt = [int(t) for t in ctl.picked(rec, k)[0]]
        ah = 0
        while ah < k and drafts[ah] == tgt[ah]:
            ah += 1
        assert a == ah, ("spec_ctl accept", a, ah, tgt, drafts)
        t1 = time.time()
        self.warm = True
        self._dev_next = (int(tgt[a]), tuple(nxt), int(p) + a + 1)
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(a)
        s["verify_ms"].append(1e3 * (t1 - ts))
        for key in ("commit_ms", "draft_ms", "chain_ms"):
            s[key].append(0.0)
        return tgt[: a + 1], nxt

    def _step_dev(self, t0, drafts, p):
        """step() with the device accept (N22): verify (+ accept + commit), draft and chain units; one record read
        after each, the host writes only the embedded rows."""
        m, k, R, ctl = self.m, self.k, self.R, self.ctl
        ts = time.time()
        drafts = [int(d) for d in drafts]
        self.vin.set(m.emb[torch.tensor([t0] + drafts)].float(), p)
        if self._dev_next != (int(t0), tuple(drafts)):  # the device's drafts are not this step's (start / other decoder)
            ctl.set_drafts([drafts])
        Sp = step_bucket(p + R, self.smax)
        self._enter(Sp)
        self._exec(("verify", Sp), lambda: self._verify_dev(Sp))
        rec = ctl.read()
        tgt, a = ctl.tgt(rec)[0], ctl.acc(rec)[0]
        ah = 0
        while ah < k and drafts[ah] == tgt[ah]:
            ah += 1
        assert a == ah, ("spec_ctl accept", a, ah, tgt, drafts)
        t1 = time.time()
        self.din.set_x(m.emb[torch.tensor(tgt)].float())
        self._exec(("draft", Sp), lambda: self._draft_dev(Sp))
        tok = int(ctl.picked(ctl.read(), 1)[0][0])
        nxt = [tok]
        t2 = time.time()
        for j in range(k - 1):
            self.cin.set_x(m.emb[torch.tensor([tok])].float())
            self._exec(("chain", Sp), lambda: self._chain_dev(Sp))
            tok = int(ctl.picked(ctl.read(), j + 2)[0][j + 1])
            nxt.append(tok)
        t3 = time.time()
        self.warm = True
        self._dev_next = (int(tgt[a]), tuple(nxt))
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(a)
        s["verify_ms"].append(1e3 * (t1 - ts))
        s["commit_ms"].append(0.0)
        s["draft_ms"].append(1e3 * (t2 - t1))
        s["chain_ms"].append(1e3 * (t3 - t2))
        return tgt[: a + 1], nxt

    def release(self):
        for tid, _ in self.traces.values():
            ttnn.release_trace(self.m.mesh, tid)
        self.traces.clear()
        self.warm = False
        self.cur = None
        self._s_ran = False  # N23: the sampled units have run (eagerly) since the last release
        RS.forget(self)

    def release_key(self, key):
        """N52 residency: release one key's trace (the region budget's LRU); warm / cur / _s_ran stay"""
        tid, _ = self.traces.pop(key)
        ttnn.release_trace(self.m.mesh, tid)
        RS.forget(self, key)


class _Host:
    def __init__(self, t):
        self.t = t
