# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GDP mixer (gated delta product, 3 householders) as a composed ttnn chain; card c owns heads 12c..12c+11.

Projections and the causal conv run over all T rows at once; the recurrence runs token by token on the fp32 state
[1, H, 64, 128] (v rows, k columns) with multiply + sum only (fp32 exact; fp32 matmul would be TF32-limited):
    S *= exp(g_t);  for i in 0..2: u = beta_ti (v_ti - S k_ti);  S += u k_ti^T;   o_t = S q_t
Per-token operands are laid out so one leading-dim slice yields each of them: q [T, H, 1, 128], k [3T, H, 1, 128]
(row 3t+i), v [3T, H, 64, 1], beta [3T, H, 1, 1], eg [T, H, 1, 1].
"""

from __future__ import annotations

import os

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused import gdp_prefill, gdp_step, linears
from models.demos.blackhole.nc95.tt.fused.linears.joined import Joined
from models.demos.blackhole.nc95.tt.ops import DRAM, Ops

PREFILL_CHUNKED = os.environ.get("NC95_GDP_CHUNKED", "1") == "1"  # prefill through chunk_gated_delta_rule (N4 step 3)
PREFILL_SPAN = int(os.environ.get("NC95_GDP_SPAN", "2048"))  # tokens per chunk-op call (6144 interleaved rows)
# N7 #3: fused-state prefill through the pre / post row programs around the chunk op (tt/fused/gdp_prefill); default on
# since N7 (0 = the composed fused-state prefill)
PREFILL_FUSED = os.environ.get("NC95_GDP_PREFILL_FUSED", "1") == "1"
# N5a: decode / verify rows (1..8) through the fused GDP step program (tt/fused/gdp_step), default on since N5c;
# NC95_GDP_FUSED=0 = the composed chain.
# The fused state layout is S^T [1, H, 128, 64] and a bf16 conv window [1, 1, 3, C]; prefill keeps the composed ops
# on that layout.
FUSED = os.environ.get("NC95_GDP_FUSED", "1") != "0"
# N29: the device-accept speculative decoders fold the GDP commit (state <- snapshot a, window <- history rows) into the
# next verify's fused step (tt/fused/gdp_step fold=) instead of a gdp_commit program per step. A state whose commit is
# still pending carries st["pend"] = the decoder's spec_ctl.Ctl; every other user of the state settles it first
# (settle(): the gdp_commit program, then the Ctl's row buffer reset to "nothing pending"). "0" = the commit program.
COMMIT_FOLD = os.environ.get("NC95_COMMIT_FOLD", "1") != "0"
_FOLDING = {}  # id(state) -> (abuf, word) while a decoder runs (or captures) its verify
_INSIDE = [0]  # > 0: GDP-internal code (mix, commit, reset, settle) may touch a pending state's S / win


class _inside:
    def __enter__(self):
        _INSIDE[0] += 1

    def __exit__(self, *exc):
        _INSIDE[0] -= 1


class GDPState(dict):
    """A fused or composed GDP layer state (GDPLayer.new_state). N29 guard: while a folded commit is pending
    (st["pend"] set by a device-accept speculative decoder), S and the window hold the verify's last-row state, not the
    committed one, and the next folding verify will overwrite them from the snapshot. Reading or writing them outside
    the GDP code (st["S"], st["win"], st.get(...)) raises then: call settle(states) first."""

    def _check(self, k):
        if k in ("S", "win", "conv") and not _INSIDE[0] and dict.get(self, "pend") is not None:
            raise RuntimeError(f"GDP state {k!r} accessed with a pending folded commit (N29): call "
                               "models.demos.blackhole.nc95.tt.gdp.settle(states) first")

    def __getitem__(self, k):
        self._check(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self._check(k)
        return dict.get(self, k, default)


class folding:
    """with folding(ctl, lanes): the fused verify steps of lane l's GDP states (lanes[l]: a list of states) read the
    pending commit of word l of ctl.abuf."""

    def __init__(self, ctl, lanes):
        self.items = {id(s): (ctl.abuf, l) for l, sts in enumerate(lanes) for s in sts}

    def __enter__(self):
        assert not _FOLDING, "nested folding"
        _FOLDING.update(self.items)

    def __exit__(self, *exc):
        _FOLDING.clear()


_MARKS = [0]  # how often any state's "pend" was set or cleared: only mark_pending and settle do


def marked(ctl, lanes) -> bool:
    """whether mark_pending(ctl, lanes) was the last change of any mark: these states' commits are pending in `ctl`, each
    with its lane's word, and settle(them, keep=ctl) has nothing to do. lanes: the decoder's own lists, always the same"""
    count, sts = getattr(ctl, "marks", (None, ()))
    return count == _MARKS[0] and len(sts) == len(lanes) and all(a is b for a, b in zip(sts, lanes))


def mark_pending(ctl, lanes):
    """after a device-accept verify of ctl: lane l's states hold their uncommitted verify result (row a in abuf)"""
    if marked(ctl, lanes):
        return
    _MARKS[0] += 1
    ctl.marks = _MARKS[0], list(lanes)
    pend = ctl.__dict__.setdefault("fold_pend", {})
    for l, sts in enumerate(lanes):
        for s in sts:
            s["pend"] = ctl
            pend[id(s)] = (s, l)


def settle(states, keep=None):
    """materialize the pending folded commits of `states` (except those of Ctl `keep`): per Ctl, the gdp_commit
    program over all its pending states (per word), then its row buffer reset to "nothing pending" (R - 1)."""
    ctls = {}
    for s in states:
        c = dict.get(s, "pend")
        if c is not None and c is not keep:
            ctls[id(c)] = c
    if ctls:
        _MARKS[0] += 1
    for c in ctls.values():
        from models.demos.blackhole.nc95.tt.fused import gdp_commit

        pend = c.__dict__.get("fold_pend", {})
        words = sorted({w for _, w in pend.values()})
        for w in words:  # one program per lane (a lane's states fill most of the grid)
            sts = [s for s, ww in pend.values() if ww == w]
            with _inside():
                gdp_commit.run(sts, [w] * len(sts), abuf=c.abuf)
        c.reset_abuf()
        for s, _ in pend.values():
            s["pend"] = None
        pend.clear()


def _fold_of(states):
    """the fold= argument of a fused verify over `states` (lanes), or None"""
    f = [_FOLDING.get(id(s)) for s in states]
    if f[0] is None:
        assert all(x is None for x in f), "folding: some lanes only"
        return None
    assert all(x is not None and x[0] is f[0][0] for x in f), "folding: one abuf"
    return f[0][0], [x[1] for x in f]


class GDPLayer:
    """Gated delta-product mixer.

    State rule (N29, the folded commit): after a device-accept speculative step (tt/decode.SpecDecoder,
    tt/lanes.LaneSpecDecoder with NC95_COMMIT_FOLD) a fused state's commit is pending: st["pend"] is the decoder's
    spec_ctl.Ctl, S / win hold the verify's last-row result, and the decoder's next verify takes the state from
    snapshot a and the window from history rows a+1..a+3 (a = the Ctl's abuf word). Anything else that reads or writes
    S / win (another decoder, a plain step, a reset, a save / restore or copy of the state, prefill into it) must call
    settle(states) first. Decoder steps and reset_state do; GDPState raises on direct S / win access while pending."""

    def __init__(self, ops: Ops, W: dict, name: str, ck, prefix: str, d):
        """W: device matrices (wqkvz, wdb, wo); ck: Checkpoint for the vectors; prefix 'layers.<i>.attention.'."""
        self.ops, self.d = ops, d
        tp = ops.tp
        self.H = d.gdp_heads // tp
        H, dk, dv, nh = self.H, d.gdp_dk, d.gdp_dv, d.householders
        self.dk, self.dv, self.nh = dk, dv, nh
        self.nq, self.nk, self.nv = H * dk, H * nh * dk, H * nh * dv
        self.C = self.nq + self.nk + self.nv
        self.wqkvz, self.wdb, self.wo = W[name + ".wqkvz"], W[name + ".wdb"], W[name + ".wo"]
        mesh = ops.mesh

        def per_card(fn):
            return torch.stack([fn(c) for c in range(tp)])  # [tp, ...] sharded on dim 0

        def sh(x):
            return ttnn.from_torch(
                x.float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None, memory_config=DRAM,
            )

        conv = torch.cat([ck.f32(prefix + "q_conv1d.weight"), ck.f32(prefix + "k_conv1d.weight"), ck.f32(prefix + "v_conv1d.weight")])
        nq, nk, nv = d.gdp_heads * dk, d.gdp_heads * nh * dk, d.gdp_heads * nh * dv

        def conv_card(c):
            q = conv[c * self.nq : (c + 1) * self.nq]
            k = conv[nq + c * self.nk : nq + (c + 1) * self.nk]
            v = conv[nq + nk + c * self.nv : nq + nk + (c + 1) * self.nv]
            return torch.cat([q, k, v]).t().reshape(4, 1, 1, self.C)  # tap j: [1, 1, C]

        taps = per_card(conv_card)  # [tp, 4, 1, 1, C]
        self.taps = [sh(taps[:, j].reshape(tp, 1, 1, self.C)) for j in range(4)]  # each [1, 1, 1, C] per card
        A = torch.exp(ck.f32(prefix + "decay.A_log"))
        dt = ck.f32(prefix + "decay.dt_bias")
        self.negA = sh(per_card(lambda c: -A[c * H : (c + 1) * H]).reshape(tp, 1, 1, H))
        self.dt_bias = sh(per_card(lambda c: dt[c * H : (c + 1) * H]).reshape(tp, 1, 1, H))
        onw = ck.f32(prefix + "o_norm.weight")
        self.o_norm = sh(per_card(lambda c: onw[c * H * dv : (c + 1) * H * dv]).reshape(tp, 1, 1, H * dv))
        self.fused = FUSED
        self._fused_consts = None
        self._step_taps = None
        self._taps_host = taps  # [tp, 4, 1, 1, C] fp32 (bf16-exact), for the fused constants
        self._gc_host = (-A, dt)

    def fused_consts(self):
        """bf16 taps (4 x [1, 1, 1, C]) and the gate constants tile pair [1, 1, 32, 64] fp32 (dt_bias | -A at the
        decay columns, rows replicated), built on first use."""
        if self._fused_consts is None:
            mesh, tp, H = self.ops.mesh, self.ops.tp, self.H
            negA, dt = self._gc_host

            def sh(x, dtype):
                return ttnn.from_torch(
                    x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None, memory_config=DRAM,
                )

            taps = [sh(self._taps_host[:, j].reshape(tp, 1, 1, self.C).to(torch.bfloat16), ttnn.bfloat16) for j in range(4)]
            gc = torch.zeros(tp, 1, 32, 64)
            for c in range(tp):
                gc[c, 0, :, :H] = dt[c * H : (c + 1) * H]
                gc[c, 0, :, 32 : 32 + H] = negA[c * H : (c + 1) * H]
            self._fused_consts = (taps, sh(gc, ttnn.float32))
        return self._fused_consts

    def step_taps(self):
        """the taps in the order of gdp_step's cores, made once: by NC95Device.make_constants when a server opens, in tools on first use"""
        if self._step_taps is None:
            tp = self.ops.tp
            x = gdp_step.own_taps(self._taps_host.reshape(tp, 4, self.C).to(torch.bfloat16), self.H)
            tiles = ttnn.from_torch(x.reshape(tp, 1, 32, -1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    mesh_mapper=ttnn.ShardTensorToMesh(self.ops.mesh, dim=0) if tp > 1 else None)
            self._step_taps = ttnn.to_device(tiles, self.ops.mesh, memory_config=DRAM)  # tiles made on the host: on the cards it takes a program
        return self._step_taps

    # ------------------------------------------------------------------------------------------------ state
    def _zeros(self, shape, dtype=ttnn.float32):
        return ttnn.from_torch(
            torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.ops.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.ops.mesh), memory_config=DRAM,
        )

    def new_state(self, fused=None):
        fused = self.fused if fused is None else fused
        if fused:  # S^T and the bf16 conv window (tt/fused/gdp_step)
            return GDPState(fused=True, S=self._zeros((1, self.H, self.dk, self.dv)),
                            win=self._zeros((1, 1, 3, self.C), ttnn.bfloat16))
        return GDPState(S=self._zeros((1, self.H, self.dv, self.dk)), conv=[self._zeros((1, 1, 1, self.C)) for _ in range(3)])

    @staticmethod
    def reset_state(st):
        """Zero the persistent state buffers in place (their addresses stay valid for captured traces)."""
        settle([st])  # N29: a pending folded commit is materialized first (its Ctl's other states keep theirs)
        for t in [st["S"]] + (st["conv"] if "conv" in st else [st["win"]]):
            ttnn.multiply(t, 0.0, output_tensor=t)

    # ------------------------------------------------------------------------------------------------ forward
    def alloc_verify(self, st, rows):
        """Snapshot buffers for a `rows`-row speculative verify: S after each row and the conv input history."""
        if st.get("fused"):
            st["snap"] = self._zeros((rows, self.H, self.dk, self.dv))
            st["hist"] = self._zeros((1, 1, rows + 3, self.C), ttnn.bfloat16)
            return
        st["snap"] = [self._zeros((1, self.H, self.dv, self.dk)) for _ in range(rows)]
        st["hist"] = self._zeros((1, 1, rows + 3, self.C))

    @staticmethod
    def commit(st, a, full=False):
        """After a verify with a+1 accepted rows: state = snapshot a, conv window = inputs of rows a-2..a.
        All rows accepted leaves the verify's state as is, unless `full` (then it is restored like any other a)."""
        assert dict.get(st, "pend") is None, "N29: host commit of a state with a pending folded commit"
        with _inside():
            GDPLayer._commit(st, a, full)

    @staticmethod
    def _commit(st, a, full):
        fused = st.get("fused", False)
        rows = int(tuple(st["snap"].shape)[0]) if fused else len(st["snap"])
        if a == rows - 1 and not full:
            return  # the verify already left the all-accepted state
        C = int(tuple(st["hist"].shape)[-1])
        if fused:
            sh = list(tuple(st["S"].shape))
            ttnn.copy(ttnn.slice(st["snap"], [a, 0, 0, 0], [a + 1] + sh[1:]), st["S"])
            ttnn.copy(ttnn.slice(st["hist"], [0, 0, a + 1, 0], [1, 1, a + 4, C]), st["win"])
            return
        ttnn.copy(st["snap"][a], st["S"])
        for j in range(3):
            ttnn.copy(ttnn.slice(st["hist"], [0, 0, a + 1 + j, 0], [1, 1, a + 2 + j, C]), st["conv"][j])

    def joined(self):
        """The two linears of the input for the program of the residual that makes it as its first read (`joined` of resid.run), or None: weights that aren't DRAM-sharded"""
        weights = [self.wqkvz, self.wdb]
        plans = [self.ops.ds.plan(w) for w in weights]
        return None if any(p is None for p in plans) else Joined(weights, plans)

    def __call__(self, x, st, verify=False, chunked=True, parts=False, real=None, front=0):
        """x: bf16 [1, 1, T, 3072] (normed mixer read). Returns the fp32 all-reduced output [1, 1, T, 3072].
        st: the layer's state, or (N13 lanes) the list of every lane's state (x rows lane-major).
        real (N32): prefill rows of a fixed row form, only the first `real` are tokens (the rest: identity state
        updates, see gdp_prefill.run). front (N34): rows before the first token of a continuation off the tile grid
        (history: identity updates; `real` counts them)."""
        ops = self.ops
        T = int(tuple(x.shape)[-2])
        xs = ops.ds_shard(x, self.wqkvz, self.wdb)  # one activation shard for both DRAM-sharded linears (or None)
        # P bf16 [1, 1, T, C + H*dv], db bf16 [1, 1, T, 64]: decay(H) | beta(3H) | pad
        if xs is None:  # more than 32 rows, or weights that aren't DRAM-sharded
            P, db = ops.linear(x, self.wqkvz), ops.linear(x, self.wdb)
        else:
            P, db = ops.outs_take(x) or linears.run(xs, [self.wqkvz, self.wdb], [ops.ds.plan(w) for w in (self.wqkvz, self.wdb)])
            ttnn.deallocate(xs)
        on = self.mix(P, db, st, verify, chunked, real=real, wo_shard=True, front=front)
        out = ops.linear_ar(on, self.wo, parts=parts)
        ttnn.deallocate(on)
        return ops.all_reduce(out, parts=parts)

    def mix(self, P, db, st, verify=False, chunked=True, real=None, wo_shard=False, front=0):
        """The mixer between the projections and wo: P bf16 [1, 1, T, C + H*dv], db bf16 [1, 1, T, 64] -> the gated
        RMS norm [1, 1, T, H*dv] (fp32 composed, bf16 fused; wo's input is cast to bf16 either way). Consumes P, db."""
        with _inside():
            return self._mix(P, db, st, verify, chunked, wo_shard, real, front)

    def _mix(self, P, db, st, verify, chunked, wo_shard, real=None, front=0):
        ops = self.ops
        T = int(tuple(P.shape)[-2])
        H, dk, dv, nh, C = self.H, self.dk, self.dv, self.nh, self.C
        for s in st if isinstance(st, list) else [st]:  # N29: an unsettled pending commit is only a folding verify's
            assert dict.get(s, "pend") is None or (verify and _FOLDING.get(id(s), (None,))[0] is s["pend"].abuf), \
                "N29: GDP state with a pending folded commit used without settle()"
        if isinstance(st, list):  # N13 lanes: B lane states, rows lane-major (B x T/B), the fused step's lanes mode
            assert all(s.get("fused") for s in st) and T % len(st) == 0, "GDP lanes: fused states only"
            _, gc = self.fused_consts()
            on = gdp_step.run(P, db, [s["win"] for s in st], self.step_taps(), gc, self.o_norm, [s["S"] for s in st], heads=H,
                              rows=T // len(st), snap=[s["snap"] for s in st] if verify else None,
                              hist=[s["hist"] for s in st] if verify else None, shard=ops.ds_cfg(self.wo, T) if wo_shard else None,
                              fold=_fold_of(st) if verify else None)
            ttnn.deallocate(P)
            ttnn.deallocate(db)
            return ops.ds_out(on, self.wo)
        fused = st.get("fused", False)
        if fused and (T == 1 or (not chunked and T <= gdp_step.MAX_ROWS)):
            _, gc = self.fused_consts()
            on = gdp_step.run(P, db, st["win"], self.step_taps(), gc, self.o_norm, st["S"], heads=H, rows=T,
                              snap=st["snap"] if verify else None, hist=st["hist"] if verify else None,
                              shard=ops.ds_cfg(self.wo, T) if wo_shard else None, fold=_fold_of([st]) if verify else None)
            ttnn.deallocate(P)
            ttnn.deallocate(db)
            return ops.ds_out(on, self.wo)
        assert id(st) not in _FOLDING, "N29 fold: a folding verify off the fused step"
        if (fused and PREFILL_FUSED and PREFILL_CHUNKED and chunked and not verify and PREFILL_SPAN % 32 == 0
                and gdp_prefill.supported(H, db)):
            taps, gc = self.fused_consts()
            on = gdp_prefill.run(P, db, st["win"], taps, gc, self.o_norm, st["S"], heads=H, span=PREFILL_SPAN, real=real,
                                 front=front)
            ttnn.deallocate(P)
            ttnn.deallocate(db)
            return on
        assert (real is None or real == T) and not front, "N32 fixed row forms need the fused GDP prefill (NC95_GDP_PREFILL_FUSED=1)"
        db = ops.f32(db)
        qkv = ops.f32(ttnn.slice(P, [0, 0, 0, 0], [1, 1, T, C]))
        z = ops.f32(ttnn.slice(P, [0, 0, 0, C], [1, 1, T, C + H * dv]))
        ttnn.deallocate(P)

        # causal depthwise conv (k=4) with the carried last-3 inputs, then silu
        # state buffers are persistent (trace-safe): new values are copied into them
        if fused:  # composed prefill on the fused layout: bf16 window in, bf16 window out
            assert not verify
            xc = ttnn.concat([ops.f32(st["win"]), qkv], dim=2)  # [1, 1, 3 + T, C]
            y = None
            for j in range(4):
                term = ttnn.multiply(ttnn.slice(xc, [0, 0, j, 0], [1, 1, j + T, C]), self.taps[j])
                y = term if y is None else ttnn.add(y, term)
            ttnn.copy(ops.bf16(ttnn.slice(xc, [0, 0, T, 0], [1, 1, T + 3, C])), st["win"])
            ttnn.deallocate(xc)
        elif T == 1:
            s0, s1, s2 = st["conv"]
            y = ttnn.multiply(s0, self.taps[0])
            y = ttnn.add(y, ttnn.multiply(s1, self.taps[1]))
            y = ttnn.add(y, ttnn.multiply(s2, self.taps[2]))
            y = ttnn.add(y, ttnn.multiply(qkv, self.taps[3]))
            ttnn.copy(s1, s0)
            ttnn.copy(s2, s1)
            ttnn.copy(qkv, s2)
        else:
            s0, s1, s2 = st["conv"]
            xc = ttnn.concat([s0, s1, s2, qkv], dim=2)  # [1, 1, 3 + T, C]
            if verify:
                ttnn.copy(xc, st["hist"])
            y = None
            for j in range(4):
                term = ttnn.multiply(ttnn.slice(xc, [0, 0, j, 0], [1, 1, j + T, C]), self.taps[j])
                y = term if y is None else ttnn.add(y, term)
            for j in range(3):
                ttnn.copy(ttnn.slice(xc, [0, 0, T + j, 0], [1, 1, T + j + 1, C]), st["conv"][j])
            ttnn.deallocate(xc)
        y = ttnn.silu(y)

        # gates over all rows: eg = exp(-A softplus(decay + dt_bias)), beta = sigmoid(beta logit)
        eg_all = ttnn.exp(ttnn.multiply(ttnn.softplus(ttnn.add(ttnn.slice(db, [0, 0, 0, 0], [1, 1, T, H]), self.dt_bias)), self.negA))
        beta_all = ttnn.sigmoid(ttnn.slice(db, [0, 0, 0, H], [1, 1, T, H + H * nh]))  # (t, h, i)
        S = st["S"]
        outs = []
        if T > 1 and PREFILL_CHUNKED and chunked and not verify:
            logg_all = ttnn.multiply(ttnn.softplus(ttnn.add(ttnn.slice(db, [0, 0, 0, 0], [1, 1, T, H]), self.dt_bias)), self.negA)
            Sk = S if fused else ttnn.permute(S, (0, 1, 3, 2))  # [1, H, dk, dv]: the op's [B, HV, K, V]
            for c0 in range(0, T, PREFILL_SPAN):
                c1 = min(T, c0 + PREFILL_SPAN)
                Sk, o = self._chunked(Sk, y, logg_all, beta_all, c0, c1)
                outs.append(o)
            S = Sk if fused else ttnn.permute(Sk, (0, 1, 3, 2))
        else:
            if fused:
                S = ttnn.permute(S, (0, 1, 3, 2))
            for c0 in range(0, T, self.CHUNK):
                c1 = min(T, c0 + self.CHUNK)
                S, o = self._recur(S, y, eg_all, beta_all, c0, c1, st["snap"] if verify else None)
                outs.append(o)
            if fused:
                S = ttnn.permute(S, (0, 1, 3, 2))
        ttnn.copy(S, st["S"])
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)  # [1, 1, T*H, dv]

        # RMSNormGated (group dv, silu gate, norm after gating), then wo (row parallel) + all-reduce
        gz = ttnn.multiply(o, ttnn.silu(ttnn.reshape(z, (1, 1, T * H, dv))))
        on = ttnn.reshape(ops.rms(gz, None), (1, 1, T, H * dv))
        return ttnn.multiply(on, self.o_norm)

    CHUNK = 128  # tokens per per-token-layout chunk (the [3c, H, 1, 128] tile-padded layouts are 32x their data)

    def _chunked(self, Sk, y, logg_all, beta_all, c0, c1):
        """Tokens c0..c1-1 through `ttnn.transformer.chunk_gated_delta_rule` on the interleaved sequence of 3n
        householder steps: row 3t+i has key k_ti, value v_ti, beta_ti, log-gate log(eg_t) at i = 0 and 0 otherwise,
        query q_t at i = 2 and 0 otherwise; the output of row 3t+2 is o_t. The op casts q/k/v to bf16 and runs its
        chunk algebra in fp32 accumulation (the per-token recurrence keeps them fp32): not bitwise to the recurrence.
        Sk: state [1, H, dk, dv] fp32. Returns (Sk, o [1, 1, n*H, dv] fp32)."""
        ops = self.ops
        H, dk, dv, nh, C = self.H, self.dk, self.dv, self.nh, self.C
        n = c1 - c0
        q = ops.l2norm(ttnn.reshape(ttnn.slice(y, [0, 0, c0, 0], [1, 1, c1, self.nq]), (1, 1, n * H, dk)))
        q = ttnn.reshape(ttnn.multiply(q, dk**-0.5), (n, 1, H, dk))
        z = ttnn.multiply(q, 0.0)
        q = ttnn.reshape(ttnn.concat([z, z, q], dim=1), (1, nh * n, H, dk))
        k = ops.l2norm(ttnn.reshape(ttnn.slice(y, [0, 0, c0, self.nq], [1, 1, c1, self.nq + self.nk]), (1, 1, n * H * nh, dk)))
        k = ttnn.reshape(ttnn.permute(ttnn.reshape(k, (n, H, nh, dk)), (0, 2, 1, 3)), (1, nh * n, H, dk))
        v = ttnn.slice(y, [0, 0, c0, self.nq + self.nk], [1, 1, c1, C])
        v = ttnn.reshape(ttnn.permute(ttnn.reshape(v, (n, H, nh, dv)), (0, 2, 1, 3)), (1, nh * n, H, dv))
        g = ttnn.reshape(ttnn.slice(logg_all, [0, 0, c0, 0], [1, 1, c1, H]), (1, n, 1, H))
        gz = ttnn.multiply(g, 0.0)
        g = ttnn.reshape(ttnn.concat([g, gz, gz], dim=2), (1, nh * n, H))
        beta = ttnn.reshape(ttnn.slice(beta_all, [0, 0, c0, 0], [1, 1, c1, H * nh]), (1, n, H, nh))
        beta = ttnn.reshape(ttnn.permute(beta, (0, 1, 3, 2)), (1, nh * n, H))
        o, Sk = ttnn.transformer.chunk_gated_delta_rule(
            q, k, v, g, beta, scale=1.0, initial_state=Sk, output_final_state=True, chunk_size=32)
        # o: [1, 3n, H, dv] fp32 row-major; keep rows 3t+2
        o = ttnn.reshape(o, (n, nh, H * dv))
        o = ttnn.slice(o, [0, nh - 1, 0], [n, nh, H * dv])
        o = ttnn.to_layout(ttnn.reshape(o, (1, 1, n * H, dv)), ttnn.TILE_LAYOUT)
        return Sk, ops.f32(o)

    def _recur(self, S, y, eg_all, beta_all, c0, c1, snap=None):
        """Recurrence over tokens c0..c1-1 of the conv output y [1, 1, T, C]. Returns (S, o [1, 1, n*H, dv])."""
        ops = self.ops
        H, dk, dv, nh, C = self.H, self.dk, self.dv, self.nh, self.C
        n = c1 - c0
        q = ops.l2norm(ttnn.reshape(ttnn.slice(y, [0, 0, c0, 0], [1, 1, c1, self.nq]), (1, 1, n * H, dk)))
        q = ttnn.reshape(ttnn.multiply(q, dk**-0.5), (n, H, 1, dk))
        k = ops.l2norm(ttnn.reshape(ttnn.slice(y, [0, 0, c0, self.nq], [1, 1, c1, self.nq + self.nk]), (1, 1, n * H * nh, dk)))
        k = ttnn.reshape(ttnn.permute(ttnn.reshape(k, (n, H, nh, dk)), (0, 2, 1, 3)), (n * nh, H, 1, dk))
        v = ttnn.slice(y, [0, 0, c0, self.nq + self.nk], [1, 1, c1, C])
        v = ttnn.reshape(ttnn.permute(ttnn.reshape(v, (n, H, nh, dv)), (0, 2, 1, 3)), (n * nh, H, dv, 1))
        eg = ttnn.reshape(ttnn.slice(eg_all, [0, 0, c0, 0], [1, 1, c1, H]), (n, H, 1, 1))
        beta = ttnn.slice(beta_all, [0, 0, c0, 0], [1, 1, c1, H * nh])
        beta = ttnn.reshape(ttnn.permute(ttnn.reshape(beta, (n, H, nh, 1)), (0, 2, 1, 3)), (n * nh, H, 1, 1))
        outs = []
        for t in range(n):
            if n == 1:
                qt, et = q, eg
            else:
                qt = ttnn.slice(q, [t, 0, 0, 0], [t + 1, H, 1, dk])
                et = ttnn.slice(eg, [t, 0, 0, 0], [t + 1, H, 1, 1])
            S = ttnn.multiply(S, et)
            for i in range(nh):
                r = t * nh + i
                if n == 1 and nh == 1:
                    kt, vt, bt = k, v, beta
                else:
                    kt = ttnn.slice(k, [r, 0, 0, 0], [r + 1, H, 1, dk])
                    vt = ttnn.slice(v, [r, 0, 0, 0], [r + 1, H, dv, 1])
                    bt = ttnn.slice(beta, [r, 0, 0, 0], [r + 1, H, 1, 1])
                sk = ops.sum_last(ttnn.multiply(S, kt))  # [1, H, dv, 1]
                u = ttnn.multiply(ttnn.subtract(vt, sk), bt)
                S = ttnn.add(S, ttnn.multiply(u, kt))
            outs.append(ops.sum_last(ttnn.multiply(S, qt)))  # [1, H, dv, 1]
            if snap is not None:
                ttnn.copy(S, snap[c0 + t])
        o = outs[0] if n == 1 else _concat0(outs)  # [n, H, dv, 1]
        return S, ttnn.reshape(o, (1, 1, n * H, dv))


def _concat0(xs, group=64):
    """Concatenate many [1, ...] tensors along dim 0 in groups (bounded op arity)."""
    while len(xs) > 1:
        xs = [ttnn.concat(xs[i : i + group], dim=0) if len(xs[i : i + group]) > 1 else xs[i] for i in range(0, len(xs), group)]
    return xs[0]
