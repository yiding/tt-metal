# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 B=2 (N13): two concurrent sequences ("lanes") decoded together, plain and speculative, plus a minimal host
driver for two sequences.

Layout. A lanes step runs B lanes x R rows as one forward on [1, 1, B*R, D], lane-major (lane l = rows l*R..). Every
row-wise op (linears, norms, residual, MoE, head) runs once on all rows; the mixers run per lane against the lane's
own state: GDP through the fused step's lanes mode (one program, each lane's heads on their own cores), DSA with one
projection, one kv_write program for every lane and the attention per lane on its row slice (tt/dsa.lanes_attend).
Per-lane state = one `NC95Device.new_state()` dict per lane (DSA K / V / IK caches, GDP S / window / snapshots /
history, MTP KV), so a lane holds exactly what a B=1 sequence holds and the B=1 code runs on it unchanged.

Key buckets: per lane. Lane l's attention uses Sp_l = bucket(p_l + R) exactly as a B=1 step at that position would,
so the lane computes its B=1 rows (the DSA selection's fixed top-k width depends on the bucket, N6b). Traces are keyed
by the tuple of lane buckets; a change in any lane's bucket releases all traces and the step runs eagerly, then
captures (the B=1 rule, tt/decode.py). Lanes cross buckets independently, so B=2 recaptures up to twice as often.

Scheduling policy (LaneDriver): a lane is idle, decoding or finished. A new request takes an idle lane and is
prefilled at once while the other lane's decode pauses (prefill is serialized and never batched with decode). Steps
with every lane decoding run the B-lane units; a step with a single decoding lane runs that lane's B=1 decoder (the
5de2561e code on the lane's state), so B=1 work never pays for an idle lane. Only one decoder's traces are resident.

Spec step per lane: as SpecDecoder (verify R rows, accept a_l, commit, draft, chain), every unit one B-lane replay:
verify B*R rows; commit one gdp_commit program over the GDP states of the lanes with a_l < k (keyed by the tuple of
a_l); draft B*R rows with each lane's accepted row picked by its own one-hot; chain B rows (one per lane).
"""

from __future__ import annotations

import os
import time

import torch
import ttnn

from models.demos.blackhole.nc95.tt import grammar
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt.decode import (
    COMMIT_FUSED,
    _commit_fold,
    commit_gdp,
    DEBUG,
    SPEC_DEPTH,
    SPEC_DEV,
    SPEC_EMB,
    Decoder,
    _samp_buffers,
    _set_params,
    SpecDecoder,
    _Host,
    bucket,
    causal_mask,
    dev_embedding,
    mask_needed,
    step_bucket,
)
from models.demos.blackhole.nc95.tt.dsa import DevPos, DSALayer, LanePos
from models.demos.blackhole.nc95.tt.ops import DRAM
from models.demos.blackhole.nc95.tt.runtime import trace_mb

EOS = 2
# N45b: LaneDriver's spec decoders share one lane-major draft-law store (tt/fused/samp_ctl.SharedLaws), so a request's
# draft laws survive a switch between the lanes decoder and its lane's B=1 decoder (q38fn parity). 0 = per-decoder
# stores (pre-N45b: point-mass accept for one step after every switch).
SHARED_LAWS = os.environ.get("NC95_SHARED_LAWS", "1") != "0"


class LaneInputs:
    """Persistent device inputs of a B-lane step of R rows per lane: x fp32 [1, 1, B*R, D] (lane-major), and per lane
    pos_f fp32 [1, 1, R, 1] and R int32 [1] positions (lane l at its own position)."""

    def __init__(self, m, lanes: int, rows: int):
        mesh, rep = m.mesh, ttnn.ReplicateTensorToMesh(m.mesh)
        self.m, self.B, self.rows = m, lanes, rows
        self.x = ttnn.from_torch(torch.zeros(1, 1, lanes * rows, m.d.dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                 device=mesh, mesh_mapper=rep, memory_config=DRAM)
        self.pos_f = [ttnn.from_torch(torch.zeros(1, 1, rows, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                      mesh_mapper=rep, memory_config=DRAM) for _ in range(lanes)]
        self.pos_i = [[ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=mesh, mesh_mapper=rep)
                       for _ in range(rows)] for _ in range(lanes)]
        self._rep = rep

    def set(self, x_rows: torch.Tensor | None, pos0s):
        """x_rows: torch [B*R, D] fp32 embedded rows (lane-major) or None; pos0s: lane l's rows at pos0s[l].."""
        rep, R = self._rep, self.rows
        if x_rows is not None:
            self.set_x(x_rows)
        for l, p0 in enumerate(pos0s):
            p = torch.arange(p0, p0 + R, dtype=torch.float32).view(1, 1, R, 1)
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(p, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep),
                                            self.pos_f[l])
            for r in range(R):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([p0 + r], dtype=torch.int32), dtype=ttnn.int32,
                                                                mesh_mapper=rep), self.pos_i[l][r])

    def set_x(self, x_rows: torch.Tensor):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x_rows.float().reshape(1, 1, self.B * self.rows, -1).contiguous(),
                                                        dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=self._rep),
                                        self.x)

    def lanepos(self, key_ar, Sps, mask: bool | None = None, base=None) -> LanePos:
        """each lane's DevPos; its mask [1, 1, R, Sp] only when that lane's DSA calls read it (decode.mask_needed, N41).
        base (N52 RT_WIDTH): (LaneInputs, add) whose lane-l row 0 + add is lane l's bucket on the device; None = these
        rows (pos_f[l], rows)."""
        from models.demos.blackhole.nc95.tt import dsa as _dsa

        dps = []
        smax = int(tuple(key_ar.shape)[-1]) if _dsa.RT_WIDTH else None
        for l, Sp in enumerate(Sps):
            rt = None
            if _dsa.RT_WIDTH:
                rt = (base[0].pos_f[l], base[1], smax) if base is not None else (self.pos_f[l], self.rows, smax)
            need = mask_needed(self.m.d.idx_topk, Sp) if mask is None else mask
            if mask is None and rt is not None and _dsa.selects(DevPos(None, None, Sp, self.pos_f[l], rt), self.m.d.idx_topk):
                need = False
            dps.append(DevPos(self.pos_i[l], causal_mask(key_ar, self.pos_f[l], Sp) if need else None, Sp, self.pos_f[l], rt))
        return LanePos(dps, self.rows)


def _smax(st):
    for v in st["layers"].values():
        if "ik" in v:
            return DSALayer.smax(v)
    return DSALayer.smax(st["mtp"])


class _Traced:
    """Trace bookkeeping shared by the lane decoders: units keyed by (kind, key); a unit's first run is eager."""

    def _setup(self, m):
        self.traces, self.capture_s, self.trace_mb = {}, {}, {}
        self.warm, self.cur = False, None
        self._s_ran = False
        m.decoders.append(self)

    def _enter(self, key):
        if key != self.cur:
            self.m.release_traces()
            self.cur = key

    def _exec(self, key, fn):
        if not self.use_trace or not self.warm:
            if DEBUG:
                print("lanes eager", key, flush=True)
            return fn()
        if key in self.traces:
            tid, out = self.traces[key]
            RS.replayed(self, key)
            ttnn.execute_trace(self.m.mesh, tid, cq_id=0, blocking=False)
            return out
        if DEBUG:
            print("lanes eager+capture", key, flush=True)
        out = fn()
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
        return _Host(out_host) if out is not None else None

    def _tokens(self, out):
        h = out.t if isinstance(out, _Host) else ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        return self.m.pick_top1(h)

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


class LaneDecoder(_Traced):
    """Greedy plain decode of B lanes, one row each, per step (one trace replay per step, per lane-bucket tuple)."""

    def __init__(self, m, states, use_trace: bool = True):
        self.m, self.states, self.B, self.use_trace = m, list(states), len(states), use_trace
        self.smax = _smax(states[0])
        self.inp = LaneInputs(m, self.B, 1)
        self.key_ar = m.key_arange(self.smax)
        self.samp = _samp_buffers(m)  # N23 (allocated before any capture)
        self._setup(m)

    def _run(self, Sps):
        h = self.m.forward_x(self.inp.x, self.states, self.inp.lanepos(self.key_ar, Sps))
        return self.m.head_top1(h, self.m.vocab_ar)

    def _run_s(self, Sps):
        """N23: both outputs: the greedy pairs (greedy lanes) and the gathered head_sample rows (sampled lanes)"""
        h = self.m.forward_x(self.inp.x, self.states, self.inp.lanepos(self.key_ar, Sps))
        lg, pair, st = self.m.sample_rows(h, self.samp["sp"], self.samp["dr"], [self.inp.pos_i[l][0] for l in range(self.B)],
                                          self.B, 1, 1)
        ttnn.deallocate(lg)
        return ttnn.concat([ttnn.pad(pair, [(0, 0), (0, 0), (0, 0), (0, 14)], 0.0), st], dim=0)

    def step(self, tokens, pos, params=None):
        """tokens[l] at position pos[l] for every lane; returns the B next tokens (list): greedy, or (N23) sampled for
        the lanes whose params[l] is a non-greedy sampling.SamplingParams (device params only)."""
        from models.demos.blackhole.nc95.tt import gdp
        from models.demos.blackhole.nc95.tt.decode import gdp_states

        gdp.settle([s for st in self.states for s in gdp_states(self.m, st)])  # N29: pending commits first
        m = self.m
        sampled = params is not None and any(p is not None and not p.greedy for p in params)
        self.inp.set(m.emb[torch.as_tensor(tokens, dtype=torch.long).reshape(-1)].float(), pos)
        Sps = tuple(step_bucket(p + 1, self.smax) for p in pos)
        if not sampled:
            if self.use_trace and self._s_ran and ("step", Sps) not in self.traces:
                self.m.release_traces()  # sampled traces alive: no greedy first (eager) run under them
            self._enter(Sps)
            out = self._exec(("step", Sps), lambda: self._run(Sps))
            self.warm = True
            return self._tokens(out).tolist()
        from models.demos.blackhole.nc95.tt import sampling as SM

        assert all(p is None or p.greedy or p.device_ok for p in params), params
        _set_params(self.samp, params)
        if self.use_trace and not self._s_ran and ("step_s", Sps) not in self.traces:
            self.m.release_traces()  # once (release clears warm; see decode.SpecDecoder._step_sampled)
        self._enter(Sps)
        out = self._exec(("step_s", Sps), lambda: self._run_s(Sps))
        self.warm = True
        self._s_ran = True
        h = out.t if isinstance(out, _Host) else ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
        tp = h.shape[0] // 2
        h = h.reshape(2 * tp, 1, -1, 16)
        greedy = self.m.pick_top1(h[:tp, :, :, :2]).tolist()
        return [greedy[l] if (params[l] is None or params[l].greedy) else
                SM.host_pick(h[tp:], l, params[l].seed, pos[l] + 1, SM.DOM_TGT, krow=0) for l in range(self.B)]  # N45: no lane


class LaneSpecDecoder(_Traced):
    """Greedy speculative decode of B lanes with the MTP drafter (depth k, the SpecDecoder step per lane)."""

    def __init__(self, m, states, depth: int | None = None, use_trace: bool = True, laws=None):
        """laws (N45b): a tt/fused/samp_ctl.SharedLaws shared with the lanes' B=1 SpecDecoders (LaneDriver)."""
        depth = SPEC_DEPTH if depth is None else depth
        self.m, self.states, self.B, self.k, self.use_trace = m, list(states), len(states), depth, use_trace
        R = self.R = depth + 1
        B = self.B
        self.gdp_bi = [bi for bi, L in m.layers.items() if L["kind"] == "gdp"]
        for s in self.states:  # snapshot buffers (shared with the lane's B=1 SpecDecoder when it made them first)
            for bi in self.gdp_bi:
                ls = s["layers"][bi]
                if "snap" not in ls or int(tuple(ls["snap"].shape)[0]) != R:
                    m.layers[bi]["mixer"].alloc_verify(ls, R)
        self.gdp = [[s["layers"][bi] for bi in self.gdp_bi] for s in self.states]  # per lane
        self.smax = DSALayer.smax(states[0]["mtp"])
        self.vin, self.din, self.cin = LaneInputs(m, B, R), LaneInputs(m, B, R), LaneInputs(m, B, 1)
        rep = ttnn.ReplicateTensorToMesh(m.mesh)

        def z(shape, dt):
            return ttnn.from_torch(torch.zeros(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=m.mesh, mesh_mapper=rep,
                                   memory_config=DRAM)

        D = m.d.dim
        self.Hv = z((1, 1, B * R, D), ttnn.bfloat16)
        self.Hc = z((1, 1, B, D), ttnn.bfloat16)
        self.onehot = [z((1, 1, B * R, 1), ttnn.float32) for _ in range(B)]  # lane l: 1 at row l*R + a_l
        self._rep = rep
        self.key_ar = m.key_arange(self.smax)
        self.dev = SPEC_DEV and COMMIT_FUSED and all(s.get("fused") for g in self.gdp for s in g)
        self.fold = self.dev and _commit_fold()  # N29: the commit folded into the next verify (tt/gdp.py)
        self.ctl, self._dev_next, self.emb = None, None, None
        if self.dev:  # N22 device accept (tt/decode.SPEC_DEV)
            from models.demos.blackhole.nc95.tt.fused.spec_ctl import Ctl

            self.din.pos_f, self.din.pos_i = self.vin.pos_f, self.vin.pos_i  # draft rows at the verify positions
            self.emb = dev_embedding(m) if SPEC_EMB else None
            vp = dict(vpos_f=self.vin.pos_f, vpos_i=self.vin.pos_i) if SPEC_EMB else {}
            self.ctl = Ctl(m.mesh, B, R, depth, [self.vin.pos_i[l][0] for l in range(B)], self.onehot, self.cin.pos_f,
                           [self.cin.pos_i[l][0] for l in range(B)], **vp)
            from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl

            self.sctl = SampCtl(self.ctl, m.d.vocab, m.tp, laws=laws)  # N23 (allocated before any capture)
        self._dev_kind = "g"
        self._setup(m)
        self.stats = {"steps": 0, "accepted": [], "verify_ms": [], "commit_ms": [], "draft_ms": [], "chain_ms": []}

    # ------------------------------------------------------------------------------------------- traced units
    def _verify_dev(self, Sps):
        from models.demos.blackhole.nc95.tt.fused import gdp_commit

        self.ctl.accept(self._verify(Sps))
        for l in range(self.B if not self.fold else 0):  # one program per lane (a lane's states fill most of the grid)
            gdp_commit.run(self.gdp[l], [l] * len(self.gdp[l]), abuf=self.ctl.abuf)

    def _draft_dev(self, Sps):
        self.ctl.pick(self._draft(Sps), bump=False)

    def _chain_dev(self, Sps):
        self.ctl.pick(self._chain(Sps), bump=True)

    def _step_units(self, Sps):
        """(stage 2) the whole step as one unit (tt/decode.SpecDecoder._step_units per lane)"""
        ctl, emb = self.ctl, self.emb
        self._verify_dev(Sps)
        emb.lookup(ctl.idx_d, self.din.x)
        pair = self._draft(Sps)
        ctl.pick(pair, bump=False)
        for _ in range(self.k - 1):
            emb.lookup(ctl.idx_c, self.cin.x)
            ctl.pick(self._chain(Sps), bump=True)
        emb.lookup(ctl.idx_v, self.vin.x)
        ctl.advance(pair)

    def _step_emb(self, t0s, drafts, ps):
        """(stage 2) step() as one trace replay and one record read (tt/decode.SpecDecoder._step_emb per lane)."""
        m, k, B, R, ctl = self.m, self.k, self.B, self.R, self.ctl
        ts = time.time()
        drafts = [[int(d) for d in dl] for dl in drafts]
        key = (tuple(int(t) for t in t0s), tuple(tuple(d) for d in drafts), tuple(int(p) for p in ps))
        if self._dev_next != key:
            rows = []
            for l in range(B):
                rows += [int(t0s[l])] + drafts[l]
            self.vin.set(m.emb[torch.tensor(rows)].float(), ps)
            ctl.set_drafts(drafts)
        Sps = tuple(step_bucket(p + R, self.smax) for p in ps)
        self._enter(Sps)
        self._exec(("step", Sps), lambda: self._step_units(Sps))
        rec = ctl.read()
        tg, acc, nxt = ctl.tgt(rec), ctl.acc(rec), ctl.picked(rec, k)
        for l in range(B):
            ah = 0
            while ah < k and drafts[l][ah] == tg[l][ah]:
                ah += 1
            assert acc[l] == ah, ("spec_ctl accept", l, acc, ah, tg, drafts)
        t1 = time.time()
        self.warm = True
        self._dev_next = (tuple(int(tg[l][acc[l]]) for l in range(B)), tuple(tuple(int(t) for t in d) for d in nxt),
                          tuple(int(ps[l]) + acc[l] + 1 for l in range(B)))
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(acc)
        s["verify_ms"].append(1e3 * (t1 - ts))
        for kk in ("commit_ms", "draft_ms", "chain_ms"):
            s[kk].append(0.0)
        return [tg[l][: acc[l] + 1] for l in range(B)], [[int(t) for t in d] for d in nxt]

    # N23 sampled units (tt/decode.SpecDecoder's, per lane)
    def _verify_s(self, Sps, masked=False):
        from models.demos.blackhole.nc95.tt.fused import gdp_commit, head_sample

        m, ctl, sc, B = self.m, self.ctl, self.sctl, self.B
        with self._fold():
            h = m.forward_x(self.vin.x, self.states, self.vin.lanepos(self.key_ar, Sps))
        ttnn.copy(h, self.Hv)
        pos = [self.vin.pos_i[l][0] for l in range(B)]
        lg, pair, st = m.sample_rows(h, sc.sp, ctl.drafts, pos, B, self.R, self.k, probe=True, qbase=sc.qbase,
                                     masked=masked)
        ctl.accept(pair)
        sc.accept(st)
        res = head_sample.residual(lg, pair, sc.sp, ctl.drafts, m.vocab_ar, pos, B=B, R=self.R, K=self.k, qc=sc.qcache,
                                   abuf=ctl.abuf, qbuf=sc.qbuf, stats=st, qbase=sc.qbase)
        sc.final(st, m.gather0(res))
        ttnn.deallocate(lg)
        for l in range(B if not self.fold else 0):  # N29 fold: the next verify folds it in
            gdp_commit.run(self.gdp[l], [l] * len(self.gdp[l]), abuf=ctl.abuf)
        return pair

    def _pick_s(self, hrows, bump):
        m, ctl, sc = self.m, self.ctl, self.sctl
        lg, pair, st = m.sample_rows(hrows, sc.sp, ctl.drafts, [self.cin.pos_i[l][0] for l in range(self.B)], self.B, 1,
                                     self.k, draft=True, qc=sc.qcache, qbase=sc.qbase)
        ttnn.deallocate(lg)
        ctl.pick(pair, bump=bump)
        sc.pick(st, pair)
        return pair

    def _draft_s(self, Sps):
        g = self.m.mtp_x(self.din.x, self.Hv, self.states, self.din.lanepos(self.key_ar, Sps))
        g32 = ttnn.typecast(g, ttnn.float32)
        sels = [ttnn.sum(ttnn.multiply(g32, oh), dim=2, keepdim=True) for oh in self.onehot]
        sel = ttnn.typecast(sels[0] if self.B == 1 else ttnn.concat(sels, dim=2), ttnn.bfloat16)
        ttnn.copy(sel, self.Hc)
        return self._pick_s(sel, False)

    def _chain_s(self, Sps):
        g = self.m.mtp_x(self.cin.x, self.Hc, self.states, self.cin.lanepos(self.key_ar, Sps, base=(self.vin, self.R)))
        ttnn.copy(g, self.Hc)
        return self._pick_s(g, True)

    def _step_units_s(self, Sps, masked=False):
        ctl, emb = self.ctl, self.emb
        self._verify_s(Sps, masked)
        emb.lookup(ctl.idx_d, self.din.x)
        pair = self._draft_s(Sps)
        for _ in range(self.k - 1):
            emb.lookup(ctl.idx_c, self.cin.x)
            self._chain_s(Sps)
        emb.lookup(ctl.idx_v, self.vin.x)
        ctl.advance(pair)

    def _step_sampled(self, t0s, drafts, ps, params, masks=None):
        self._wrapped()
        m, k, B, R, ctl, sc = self.m, self.k, self.B, self.R, self.ctl, self.sctl
        ts = time.time()
        sc.set_params(params)
        drafts = [[int(d) for d in dl] for dl in drafts]
        emb = self.emb is not None
        key = (tuple(int(t) for t in t0s), tuple(tuple(d) for d in drafts))
        if emb:
            key = key + (tuple(int(p) for p in ps),)
        # N45b: a lane's B=1 decoder ran since (shared laws): fresh too
        fresh = self._dev_next != key or self._dev_kind != "s" or not all(sc.owner_is(l, self) for l in range(B))
        rows = []
        for l in range(B):
            rows += [int(t0s[l])] + drafts[l]
        if fresh or not emb:
            self.vin.set(m.emb[torch.tensor(rows)].float(), ps)
        # N53: a structured lane's row whose allowed set is unknown must not be reached (grammar.cap)
        cmp = drafts if masks is None else [d if mk is None else grammar.cap(d, mk) for d, mk in zip(drafts, masks)]
        capped = [l for l in range(B) if cmp[l] != drafts[l]]
        if fresh or capped:
            ctl.set_drafts(cmp)
            # N45b: keep the lanes whose shared slots hold exactly these drafts' laws; point mass for the others
            sc.invalidate([l for l in range(B) if l in capped or
                           (fresh and not sc.keep(l, drafts[l], params[l], ps[l]))])
        Sps = tuple(step_bucket(p + R, self.smax) for p in ps)
        rows = None if masks is None else [r for mk in masks for r in (mk if mk is not None else [None] * R)]
        kind, masked = "step_s" if emb else "verify_s", grammar.step_mask(self, rows, B * R)
        if self.use_trace and not self._s_ran and (kind, Sps) not in self.traces:
            m.release_traces()  # once (release clears warm; see decode.SpecDecoder._step_sampled)
        self._enter(Sps)
        if emb:
            self._exec((kind, Sps), lambda: self._step_units_s(Sps, masked))
            rec = ctl.read()
            tg, acc, nxt = ctl.tgt(rec), ctl.acc(rec), ctl.picked(rec, k)
            t1 = t2 = t3 = time.time()
        else:
            self._exec((kind, Sps), lambda: self._verify_s(Sps, masked))
            rec = ctl.read()
            tg, acc = ctl.tgt(rec), ctl.acc(rec)
            t1 = time.time()
            self.din.set_x(m.emb[torch.tensor([t for l in range(B) for t in tg[l]])].float())
            self._exec(("draft_s", Sps), lambda: self._draft_s(Sps))
            nxt = ctl.picked(ctl.read(), 1)
            t2 = time.time()
            for j in range(k - 1):
                self.cin.set_x(m.emb[torch.tensor([nxt[l][-1] for l in range(B)])].float())
                self._exec(("chain_s", Sps), lambda: self._chain_s(Sps))
                pk = ctl.picked(ctl.read(), j + 2)
                for l in range(B):
                    nxt[l].append(pk[l][j + 1])
            t3 = time.time()
        nxt = [[int(t) for t in d] for d in nxt]
        self._dev_next = (tuple(int(tg[l][acc[l]]) for l in range(B)), tuple(tuple(d) for d in nxt))
        if emb:
            self._dev_next = self._dev_next + (tuple(int(ps[l]) + acc[l] + 1 for l in range(B)),)
        self._dev_kind = "s"
        for l in range(B):  # N45b: sampled lanes' slots hold the laws of their next drafts (greedy lanes: none)
            sampled = params[l] is not None and not params[l].greedy
            sc.note(l, self, nxt[l] if sampled else None, params[l], int(ps[l]) + acc[l] + 1)
        self.warm = True
        self._s_ran = True
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(acc)
        s["verify_ms"].append(1e3 * (t1 - ts))
        s["commit_ms"].append(0.0)
        s["draft_ms"].append(1e3 * (t2 - t1))
        s["chain_ms"].append(1e3 * (t3 - t2))
        return [tg[l][: acc[l] + 1] for l in range(B)], nxt

    def _fold(self):
        """N29: the folding context of this decoder's verify (device accept + COMMIT_FOLD), or a no-op"""
        import contextlib

        from models.demos.blackhole.nc95.tt import gdp

        return gdp.folding(self.ctl, self.gdp) if self.fold else contextlib.nullcontext()

    def _verify(self, Sps):
        with self._fold():
            h = self.m.forward_x(self.vin.x, self.states, self.vin.lanepos(self.key_ar, Sps))
        ttnn.copy(h, self.Hv)
        return self.m.head_top1(h, self.m.vocab_ar)

    def _draft(self, Sps):
        g = self.m.mtp_x(self.din.x, self.Hv, self.states, self.din.lanepos(self.key_ar, Sps))  # [1, 1, B*R, D] bf16
        g32 = ttnn.typecast(g, ttnn.float32)
        sels = [ttnn.sum(ttnn.multiply(g32, oh), dim=2, keepdim=True) for oh in self.onehot]  # row a_l of lane l (exact)
        sel = ttnn.typecast(sels[0] if self.B == 1 else ttnn.concat(sels, dim=2), ttnn.bfloat16)  # [1, 1, B, D]
        ttnn.copy(sel, self.Hc)
        return self.m.head_top1(sel, self.m.vocab_ar)

    def _chain(self, Sps):
        g = self.m.mtp_x(self.cin.x, self.Hc, self.states, self.cin.lanepos(self.key_ar, Sps, base=(self.vin, self.R)))
        ttnn.copy(g, self.Hc)
        return self.m.head_top1(g, self.m.vocab_ar)

    def _commit(self, acc):
        """acc[l]: lane l's accepted row, or None: the lane keeps the verify's state (all rows accepted)."""
        lanes = [l for l in range(self.B) if acc[l] is not None]
        if not lanes:
            return None
        for l in lanes:  # one program per lane (a lane's 32 GDP states fill most of the grid); tt/decode.commit_gdp
            commit_gdp(self.gdp[l], acc[l], full=True)
        return None

    # ------------------------------------------------------------------------------------------- host loop
    def _chain_from(self, p0s, d1s):
        """k-1 chain passes: lane l at p0s[l], p0s[l]+1.. from draft d1s[l] (Hc holds every lane's previous hidden)."""
        m, outs, toks = self.m, [[] for _ in range(self.B)], list(d1s)
        Sps = self.cur
        for j in range(self.k - 1):
            self.cin.set(m.emb[torch.tensor(toks)].float(), [p + j for p in p0s])
            toks = self._tokens(self._exec(("chain", Sps), lambda: self._chain(Sps))).tolist()
            for l in range(self.B):
                outs[l].append(toks[l])
        return outs

    def _step_dev(self, t0s, drafts, ps):
        """step() with the device accept (N22, as SpecDecoder._step_dev per lane)."""
        m, k, B, R, ctl = self.m, self.k, self.B, self.R, self.ctl
        ts = time.time()
        drafts = [[int(d) for d in dl] for dl in drafts]
        rows = []
        for l in range(B):
            rows += [int(t0s[l])] + drafts[l]
        self.vin.set(m.emb[torch.tensor(rows)].float(), ps)
        if self._dev_next != (tuple(int(t) for t in t0s), tuple(tuple(d) for d in drafts)):
            ctl.set_drafts(drafts)
        Sps = tuple(step_bucket(p + R, self.smax) for p in ps)
        self._enter(Sps)
        self._exec(("verify", Sps), lambda: self._verify_dev(Sps))
        rec = ctl.read()
        tg, acc = ctl.tgt(rec), ctl.acc(rec)
        for l in range(B):
            ah = 0
            while ah < k and drafts[l][ah] == tg[l][ah]:
                ah += 1
            assert acc[l] == ah, ("spec_ctl accept", l, acc, ah, tg, drafts)
        t1 = time.time()
        self.din.set_x(m.emb[torch.tensor([t for l in range(B) for t in tg[l]])].float())
        self._exec(("draft", Sps), lambda: self._draft_dev(Sps))
        nxt = ctl.picked(ctl.read(), 1)
        t2 = time.time()
        for j in range(k - 1):
            self.cin.set_x(m.emb[torch.tensor([nxt[l][-1] for l in range(B)])].float())
            self._exec(("chain", Sps), lambda: self._chain_dev(Sps))
            pk = ctl.picked(ctl.read(), j + 2)
            for l in range(B):
                nxt[l].append(pk[l][j + 1])
        t3 = time.time()
        self.warm = True
        self._dev_next = (tuple(int(tg[l][acc[l]]) for l in range(B)), tuple(tuple(d) for d in nxt))
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(acc)
        s["verify_ms"].append(1e3 * (t1 - ts))
        s["commit_ms"].append(0.0)
        s["draft_ms"].append(1e3 * (t2 - t1))
        s["chain_ms"].append(1e3 * (t3 - t2))
        return [tg[l][: acc[l] + 1] for l in range(B)], nxt

    def step(self, t0s, drafts, ps, params=None, masks=None):
        """N29: the GDP states settled (pending commits of other decoders materialized) around _step"""
        from models.demos.blackhole.nc95.tt import gdp

        gdp.settle([s for g in self.gdp for s in g], keep=self.ctl if self.fold else None)
        self._in_step = True
        try:
            out = self._step(t0s, drafts, ps, params, masks)
        finally:
            self._in_step = False
        if self.fold:
            gdp.mark_pending(self.ctl, self.gdp)
        return out

    def _wrapped(self):
        """N52: see decode.SpecDecoder._wrapped"""
        if self.fold and not getattr(self, "_in_step", False):
            raise RuntimeError("nc95: a folding LaneSpecDecoder step must run through step() (N29 settle / mark_pending)")

    def _step(self, t0s, drafts, ps, params=None, masks=None):
        """One speculative step of every lane: t0s[l] the last emitted token, drafts[l] its k drafts, ps[l] its
        position. Returns (emitted tokens per lane, next drafts per lane). params (N23): per-lane
        sampling.SamplingParams (None / greedy for a greedy lane); any sampled lane -> the sampled step.
        masks (N53): per lane None (not constrained) or its R rows' allowed sets (tt/grammar row values)."""
        self._wrapped()
        if masks is not None and any(mk is not None for mk in masks):  # N53: the sampled step with the mask program
            from models.demos.blackhole.nc95.tt.sampling import GREEDY

            params = [GREEDY if p is None else p for p in (params or [None] * self.B)]
            assert self.dev and all(p.greedy or p.device_ok for p in params), params
            return self._step_sampled(t0s, drafts, ps, params, masks)
        if params is not None and any(p is not None and not p.greedy for p in params):
            assert self.dev and all(p is None or p.greedy or p.device_ok for p in params), params
            from models.demos.blackhole.nc95.tt.sampling import GREEDY

            return self._step_sampled(t0s, drafts, ps, [GREEDY if p is None else p for p in params])
        if self.dev and self._dev_kind == "s":
            self._dev_next, self._dev_kind = None, "g"
            if self.use_trace and self.traces:  # the sampled traces stay alive: no greedy first (eager) run under them
                self.m.release_traces()
        if self.dev:
            return self._step_emb(t0s, drafts, ps) if self.emb is not None else self._step_dev(t0s, drafts, ps)
        m, k, B, R = self.m, self.k, self.B, self.R
        ts = time.time()
        rows = []
        for l in range(B):
            rows += [t0s[l]] + list(drafts[l])
        self.vin.set(m.emb[torch.tensor(rows)].float(), ps)
        Sps = tuple(step_bucket(p + R, self.smax) for p in ps)
        self._enter(Sps)
        tgt = self._tokens(self._exec(("verify", Sps), lambda: self._verify(Sps))).tolist()
        tg = [tgt[l * R : (l + 1) * R] for l in range(B)]
        acc = []
        for l in range(B):
            a = 0
            while a < k and drafts[l][a] == tg[l][a]:
                a += 1
            acc.append(a)
        t1 = time.time()
        if not self.warm and self.use_trace:
            # warm-up (eager): run every commit program shape once (each lane subset, every row), then the real one with
            # every lane restored (a_l == k: snapshot k = the verify's state), as SpecDecoder's warm-up
            for b in range(k):
                self._commit([b] * B)
                for l in range(B):
                    self._commit([b if i == l else None for i in range(B)])
            self._commit(acc)
        else:
            key = tuple(a if a < k else None for a in acc)
            if any(a is not None for a in key):
                self._exec(("commit", key), lambda: self._commit(acc))
        t2 = time.time()
        for l in range(B):
            oh = torch.zeros(1, 1, B * R, 1)
            oh[0, 0, l * R + acc[l], 0] = 1.0
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(oh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                                            mesh_mapper=self._rep), self.onehot[l])
        self.din.set(m.emb[torch.tensor([t for l in range(B) for t in tg[l]])].float(), ps)
        d1 = self._tokens(self._exec(("draft", Sps), lambda: self._draft(Sps))).tolist()
        t3 = time.time()
        chain = self._chain_from([ps[l] + acc[l] + 1 for l in range(B)], d1)
        t4 = time.time()
        self.warm = True
        s = self.stats
        s["steps"] += 1
        s["accepted"].append(acc)
        s["verify_ms"].append(1e3 * (t1 - ts))
        s["commit_ms"].append(1e3 * (t2 - t1))
        s["draft_ms"].append(1e3 * (t3 - t2))
        s["chain_ms"].append(1e3 * (t4 - t3))
        return [tg[l][: acc[l] + 1] for l in range(B)], [[d1[l]] + chain[l] for l in range(B)]


class LaneDriver:
    """Minimal host scheduler for B lanes (module docstring: prefill serialized, a lone decoding lane runs B=1).

    drv = LaneDriver(m, spec=True); results = drv.run([{"id", "tokens", "max_new"}, ...])
    Each result: id, lane, gen (first token from the prefill, then the decode tokens, EOS included), prefill_s, and
    the per-step log (mode "B" / "1", lanes in the step, emitted per lane, wall ms)."""

    def __init__(self, m, spec: bool = True, depth: int | None = None, use_trace: bool = True, seg: int | None = None,
                 states=None, prefix_cache=None):
        """states: the lane states to use (e.g. shared by a plain and a spec driver; allocated before any capture).
        prefix_cache (N34): a tt/prefix_cache.PrefixCache over these states (DeviceOps); prefills then start from the
        longest cached prefix and each finished generation is handed back (end_turn)."""
        self.m, self.spec, self.seg, self.use_trace = m, spec, seg, use_trace
        B = self.B = m.lanes
        assert B >= 2, "LaneDriver: NC95Device(lanes >= 2)"
        self.states = list(states) if states is not None else [m.new_state(mtp=spec) for _ in range(B)]
        assert len(self.states) == B
        self.laws = None
        if spec:
            if SHARED_LAWS:  # N45b: one lane-major draft-law store for the lanes decoder and the lanes' B=1 decoders
                from models.demos.blackhole.nc95.tt.fused.samp_ctl import SharedLaws

                self.laws = SharedLaws(m.mesh, m.d.vocab, m.tp, B, SPEC_DEPTH if depth is None else depth)
            self.one = [SpecDecoder(m, st, depth=depth, use_trace=use_trace, laws=self.laws, lane=l)
                        for l, st in enumerate(self.states)]
            self.multi = LaneSpecDecoder(m, self.states, depth=depth, use_trace=use_trace, laws=self.laws)
        else:
            self.one = [Decoder(m, st, use_trace=use_trace) for st in self.states]
            self.multi = LaneDecoder(m, self.states, use_trace=use_trace)
        self.smax = _smax(self.states[0])
        self.log = []
        self.cache = prefix_cache
        if prefix_cache is not None and getattr(prefix_cache.ops, "on_change", 1) is None:
            prefix_cache.ops.on_change = self._state_changed

    def _state_changed(self, lane):
        """a lane's state was rewritten outside the decoders (N34 prefix cache: restore, rollback, reset, prefill): their
        device-side next-step inputs are stale, and so are the lane's shared draft laws (N45b): laws noted for another
        history must never be kept (`keep` matches drafts / params / position only), so the lane's record is dropped
        and its next sampled step takes the drafts as point masses (as after start())."""
        for d in (self.multi, self.one[lane]):
            if getattr(d, "_dev_next", None) is not None:
                d._dev_next = None
        laws = getattr(self, "laws", None)
        if laws is not None:
            laws.drop(lane)

    def _admit(self, lane, req):
        m, st = self.m, self.states[lane]
        toks = [int(t) for t in req["tokens"]]
        P = len(toks)
        assert P + req["max_new"] + 8 <= self.smax, (P, req["max_new"], self.smax)
        if self.cache is None:
            m.reset_state(st)
        if getattr(self.multi, "_dev_next", None) is not None:
            self.multi._dev_next = None  # a new sequence on a lane: the lanes decoder's device inputs are stale
        tb = time.time()
        params = req.get("params")  # N23: sampling.SamplingParams (None = greedy)
        dec = None
        if self.cache is None:
            t0, g_last = m.prefill(toks, st, seg=self.seg, mtp=self.spec, params=params)
        else:
            t0, g_last, dec = self.cache.prefill(lane, toks, mtp=self.spec, params=params)
        seq = {"id": req["id"], "lane": lane, "P": P, "gen": [t0], "max_new": req["max_new"], "drafts": None,
               "prefill_s": time.time() - tb, "steps": [], "params": params, "raw": [t0], "verify": None,
               "prefix": None if dec is None else {"mode": dec.mode, "start": dec.start, "drafter": dec.drafter}}
        if self.spec:
            seq["drafts"] = self.one[lane].start(g_last, P)
        return seq

    @staticmethod
    def _done(seq):
        return len(seq["gen"]) >= seq["max_new"] or seq["gen"][-1] == EOS

    def _emit(self, seq, toks, p=None):
        if "raw" in seq:  # N34: what the state holds (spec steps may overshoot EOS / max_new)
            seq["raw"].extend(int(t) for t in toks)
            if p is not None:
                seq["verify"] = (p, len(toks) - 1)
        for t in toks:
            if self._done(seq):
                break
            seq["gen"].append(int(t))

    def run(self, requests):
        queue, lanes, results = list(requests), [None] * self.B, []
        while queue or any(s is not None for s in lanes):
            for l in range(self.B):  # admit (prefill, serialized; decode pauses)
                if lanes[l] is None and queue:
                    lanes[l] = self._admit(l, queue.pop(0))
            act = [l for l in range(self.B) if lanes[l] is not None and not self._done(lanes[l])]
            decs = [self.multi] if len(act) == self.B else [self.one[l] for l in act]
            pre = [(getattr(d, "warm", True), set(d.traces)) for d in decs]
            ts = time.time()
            if len(act) == self.B:
                seqs = [lanes[l] for l in act]
                ps = [s["P"] + len(s["gen"]) - 1 for s in seqs]
                pv = [s.get("params") for s in seqs]
                pv = pv if any(p is not None for p in pv) else None
                if self.spec:
                    em, nd = self.multi.step([s["gen"][-1] for s in seqs], [s["drafts"] for s in seqs], ps, params=pv)
                    for s, e, d, p in zip(seqs, em, nd, ps):
                        s["drafts"] = d
                        self._emit(s, e, p)
                else:
                    em = self.multi.step([s["gen"][-1] for s in seqs], ps, params=pv)
                    for s, t in zip(seqs, em):
                        self._emit(s, [t])
                    em = [[t] for t in em]
                rec = {"mode": "B", "lanes": act, "ms": 1e3 * (time.time() - ts)}
            elif act:
                l = act[0]
                s = lanes[l]
                p = s["P"] + len(s["gen"]) - 1
                if self.spec:
                    e, s["drafts"] = self.one[l].step(s["gen"][-1], s["drafts"], p, params=s.get("params"))
                    self._emit(s, e, p)
                else:
                    e = [int(self.one[l].step([s["gen"][-1]], p, params=s.get("params"))[0])]
                    self._emit(s, e)
                em = [e]
                rec = {"mode": "1", "lanes": act, "ms": 1e3 * (time.time() - ts)}
            else:
                rec = None
            if rec is not None:
                rec["emitted"] = [len(e) for e in em]
                # eager: some unit ran eagerly (a new bucket's warm-up or a capture), not a steady-state step
                rec["eager"] = any((not w) or bool(set(d.traces) - k) for d, (w, k) in zip(decs, pre))
                for l, n in zip(act, rec["emitted"]):
                    lanes[l]["steps"].append({"mode": rec["mode"], "emitted": n, "ms": rec["ms"], "eager": rec["eager"]})
                self.log.append(rec)
            for l in range(self.B):  # retire finished lanes
                if lanes[l] is not None and self._done(lanes[l]):
                    if self.cache is not None:
                        s = lanes[l]
                        self.cache.end_turn(l, s["gen"], s["raw"], s["verify"])
                    results.append(lanes[l])
                    lanes[l] = None
        return results

    def release(self):
        self.m.release_traces(force=True)
