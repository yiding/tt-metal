# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks that nothing reads a lane's rows past the blocks it holds on N54 S2's shared pool (S2 run 3:
prefix_store.lane_rows gathered all max_ctx rows of a lane that held only the blocks it had grown to; IndexError
paged.py:80 at the ops check's first replica check).

  - lane_rows / state_runs / need_rows: the held rows only; a read past them is refused with a clear message (never a
    shorter compare); NC95_PREFIX_VERIFY's source compare refuses a chunk past the gathered source rows.
  - The real tt/prefix_store.Transfers row path (save_kv / restore_kv, NC95_PREFIX_VERIFY on, shared chunks) on one
    real SharedBlockPool, its device tensors a host fake on two cards (kv_rows copies, D2H / H2D are host copies). The
    lanes' token histories come from the prefix cache's host fake (test_n54_idle_lanes_no_device.PooledOps: the real
    PrefixCache, its blocks from the pool); every row a prefill / step / restore writes is mirrored into the pool's
    rows through the lane's table, and every save's image and every restore's rows are checked against the history.
    Driven through:
      * the N35 ops check's whole step sequence (n35_ops_check --lanes 2 --replicas: prefill, spec steps,
        save / restore GDP and KV, hidden, reset, mtp_row, own continuations, rollbacks after two steps, end_turn,
        retry cold, plain steps, the shared-prefix arms), its replica / rows_hash reads after each step as the tool
        does them (lane_rows with the rows it reads);
      * the S2 served sequence (s2_queue.sh step 4, scaled to 64-row blocks): A idle, C's decode takes A's blocks
        (A to the host during a decode step), B cold takes idle C, A again from the host, its own follow-up, B again.
Imports no ttnn (a fake module stands in for the calls the row path makes)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tests.test_n54_idle_lanes_no_device import PooledOps
from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import SEG, _toks
from models.demos.blackhole.nc95.tt import paged as P
from models.demos.blackhole.nc95.tt import paged_pool as S
from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt import prefix_store as PS

BS, W, C, CARDS = 64, 4, 128, 2  # block rows, packed width, staging chunk rows, cards
K = 2


# ---------------------------------------------------------------------------------- lane_rows / state_runs


def _pv(pool, lane, rows):
    return P.PageView(None, lane, pool.bs, rows, P.table_width(-(-rows // pool.bs)), pool)


def test_lane_rows_gathers_only_the_held_rows_and_refuses_more():
    pool = S.SharedBlockPool(9, 32, 256)
    pool.admit(0)
    pool.ensure(0, 70)  # 3 blocks = rows [0, 96)
    pool.admit(1)
    pool.ensure(1, 10)
    s = {"pv": _pv(pool, 0, 256)}
    x = torch.arange(9 * 32).view(1, 1, 9 * 32, 1)
    assert PS.held_rows(s) == 96 and PS.held_rows({}) is None
    got = PS.lane_rows(s, x)
    assert got.shape[-2] == 96 and got.view(-1).tolist() == [pool.row(0, g) for g in range(96)]
    assert PS.lane_rows(s, x, 70).view(-1).tolist() == [pool.row(0, g) for g in range(70)]
    with pytest.raises(ValueError, match=r"replica X reads rows \[0, 97\) of lane 0, which holds 3 blocks of 32"):
        PS.lane_rows(s, x, 97, "replica X")
    with pytest.raises(ValueError, match="a row copy reads rows"):
        PS.state_runs(s, 64, 64)
    assert PS.state_runs(s, 64, 32) == [(64, pool.row(0, 64), 32)]
    pool.finish(0)  # no stream: nothing held
    assert PS.held_rows(s) == 0 and PS.lane_rows(s, x).shape[-2] == 0
    with pytest.raises(ValueError, match="holds 0 blocks"):
        PS.lane_rows(s, x, 1)
    assert PS.lane_rows({}, x) is x and PS.lane_rows({}, x, 5).shape[-2] == 5  # flat caches: as before


def test_the_held_rows_stop_at_the_lane_rows():
    pool = S.SharedBlockPool(9, 32, 80)  # a lane's table: 3 blocks, 80 logical rows
    pool.admit(0)
    pool.ensure(0, 80)
    assert PS.held_rows({"pv": _pv(pool, 0, 80)}) == 80


# ---------------------------------------------------------------------------------- the row path on host fakes


class FT:
    """a replicated device tensor: one torch tensor per card"""

    def __init__(self, cards):
        self.cards = cards
        self.shape = tuple(cards[0].shape)

    def volume(self):
        return self.cards[0].numel()

    def element_size(self):
        return 2

    def device(self):
        return SimpleNamespace(get_num_devices=lambda: len(self.cards))


def _ft(rows, w):
    return FT([torch.full((1, 1, rows, w), -7, dtype=torch.int32) for _ in range(CARDS)])


@pytest.fixture
def fakes(monkeypatch):
    """ttnn and kv_rows for the row path: host copies on every card"""
    tt = ModuleType("ttnn")
    tt.get_device_tensors = lambda t: t.cards
    tt.to_torch = lambda x: x
    tt.synchronize_device = lambda mesh: None
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    kr = ModuleType("kv_rows")
    from dataclasses import dataclass
    from typing import Any

    @dataclass(frozen=True)
    class Pair:
        kv: Any
        ik: Any

    @dataclass(frozen=True)
    class Job:
        src: Any
        src_row: int
        dst: Any
        dst_row: int
        rows: int

    def run(jobs):
        for j in jobs:
            for a, b in ((j.src.kv, j.dst.kv), (j.src.ik, j.dst.ik)):
                for c in range(CARDS):
                    b.cards[c][..., j.dst_row: j.dst_row + j.rows, :] = a.cards[c][..., j.src_row: j.src_row + j.rows, :]

    kr.Pair, kr.Job, kr.run, kr.IK_WIDTH = Pair, Job, run, W
    import models.demos.blackhole.nc95.tt.fused as F

    monkeypatch.setitem(sys.modules, "models.demos.blackhole.nc95.tt.fused.kv_rows", kr)
    monkeypatch.setattr(F, "kv_rows", kr, raising=False)
    monkeypatch.setattr(PS, "VERIFY", True)
    monkeypatch.setattr(PS, "KV_ROWS", True)
    return kr


def _transfers(kr, nstates=2):
    staging = SimpleNamespace(chunk=C, n=nstates, width=W, nbytes_device=lambda: 0,
                              pairs=[kr.Pair(_ft(nstates * C, W), _ft(nstates * C, W)) for _ in range(2)])
    T = PS.Transfers(SimpleNamespace(get_num_devices=lambda: CARDS), staging=staging)
    T._d2h_dev0 = lambda t: t.cards[0].clone()

    def h2d(h, t):
        for x in t.cards:
            x.copy_(h)

    T._h2d_all = h2d
    return T


def test_verify_refuses_a_chunk_past_the_gathered_source(fakes):
    """NC95_PREFIX_VERIFY's source compare: a source shorter than the chunk's rows is an error, never a shorter
    compare (the src slices of a save)"""
    T = _transfers(fakes, 1)
    pair = T.staging.pairs[0]
    src = {nm: [[torch.zeros(1, 1, 64, W, dtype=torch.int32)] * CARDS] for nm in ("kv", "ik")}
    for x in (pair.kv, pair.ik):
        for c in x.cards:
            c.zero_()
    T._verify("save", pair, 64, 0, src=src)  # rows [0, 64): held
    with pytest.raises(ValueError, match=r"save chunk rows \[0, 65\) past the source rows the lane holds"):
        T._verify("save", pair, 65, 0, src=src)


class StrictOps(PooledOps):
    """PooledOps (the prefix cache's host fake on one SharedBlockPool) whose DSA / MTP rows also live in a fake device
    pool read and written through the lane's table: every save / restore runs the real Transfers row path
    (NC95_PREFIX_VERIFY on) and is checked against the lane's token history; replica / rows_hash read as the ops
    check does."""

    def __init__(self, kr, lanes, nblocks, room):
        super().__init__(lanes, nblocks, bs=BS, room=room)
        self.kr, self.T = kr, _transfers(kr)
        rows = nblocks * BS
        self.kvp = [_ft(rows, W), _ft(rows, W)]  # state 0: a DSA layer (KV rows = tokens), 1: the drafter (dr rows)
        self.ik = [_ft(rows, W), _ft(rows, W)]
        self.small = [[_ft(32, W), _ft(32, W)] for _ in range(2)]
        self.states = [[{"pv": _pv(self.pool, lane, room), "kvp": self.kvp[j], "ik": self.ik[j],
                         "k": self.small[j][0], "v": self.small[j][1]} for j in range(2)] for lane in range(lanes)]
        self.real = {}  # id(fake image) -> (fake image, real image)
        self.reads = []

    # ---- the device rows
    def _write(self, lane, lo, hi):
        s = self.st[lane]
        for j, seq in enumerate((s["kv"], s["dr"])):
            n = min(hi, len(seq))
            if n <= lo:
                continue
            idx = torch.tensor([self.pool.row(lane, g) for g in range(lo, n)], dtype=torch.long)
            val = torch.tensor([-1 if t is None else int(t) for t in seq[lo:n]], dtype=torch.int32)
            for t in (self.kvp[j], self.ik[j]):
                for x in t.cards:
                    x[0, 0, idx, :] = val[:, None]

    def rows_of(self, lane, rows, what):
        """the ops check's replica / rows_hash read: lane_rows(rows) of every card of both states, equal on every
        card; returns the KV state's rows (card 0)"""
        out = []
        for s in self.states[lane]:
            for key in ("kvp", "ik"):
                xs = [PS.lane_rows(s, d, rows, what) for d in s[key].cards]
                assert all(torch.equal(xs[0], x) for x in xs[1:]) and xs[0].shape[-2] == rows
                out.append(xs[0])
        self.reads.append((what, lane, rows))
        return out[0][0, 0, :, 0].tolist()

    # ---- PrefixCache ops
    def prefill(self, lane, tokens, mtp, params, hook):
        lo = self.st[lane]["pos"]
        r = super().prefill(lane, tokens, mtp, params, hook)
        self._write(lane, max(0, lo - 1), self.st[lane]["pos"])
        return r

    def decode(self, lane, e, mtp=True):
        lo = self.st[lane]["pos"]
        r = super().decode(lane, e, mtp)
        self._write(lane, lo, self.st[lane]["pos"])
        return r

    def mtp_row(self, lane, j, token, hidden):
        super().mtp_row(lane, j, token, hidden)
        self._write(lane, j, j + 1)

    def save_kv(self, lane, rows, base=None):
        img = super().save_kv(lane, rows, base)
        rb = None
        if base is not None:
            rb = (self.real[id(base[0])][1], base[1])
        real = self.T.save_kv(self.states[lane], rows, base=rb)
        kv, dr = self.st[lane]["kv"], self.st[lane]["dr"]
        for hk, hi, lo, n in real.tensors.chunks:  # the image holds the lane's history rows below `rows`
            v = min(n, rows - lo)
            for j, seq in enumerate((kv, dr)):
                want = [-1 if t is None else int(t) for t in seq[lo: lo + v]]
                assert hk[0, 0, j * C: j * C + len(want), 0].tolist() == want, ("saved rows", lane, lo, j)
        self.real[id(img)] = (img, real)
        return img

    def restore_kv(self, lane, image):
        self.finish(lane)
        self.grow(lane, image.rows)
        real = self.real[id(image)][1]
        self.T.restore_kv(real, self.states[lane])
        want = [int(t) for t in image.tensors[0][: image.rows]]
        got = self.rows_of(lane, image.rows, "restore check")  # the restored rows through the new table
        assert got[: len(want)] == want  # (rows past the history: whatever the saved rows held)
        PooledOps.__mro__[1].restore_kv(self, lane, image)  # FakeOps: the token lists


def _strict(fakes, lanes=2, nblocks=1 + 64, room=4096):
    ops = StrictOps(fakes, lanes, nblocks, room)
    cache = PC.PrefixCache(ops, lanes, SEG, budget=1 << 40)
    ops.cache = cache
    return ops, cache


def _live(ops, lane):
    return ops.st[lane]["pos"]


def _replica(ops, lane, rows, tag):
    got = ops.rows_of(lane, rows, f"replica {tag}")
    assert got == [int(t) for t in ops.st[lane]["kv"][:rows]][: len(got)] or rows > len(ops.st[lane]["kv"])


def _step(ops, lane, n=K + 1):
    p = ops.st[lane]["pos"]
    e = [6000 + (p + i) % 900 for i in range(n)]
    return ops.decode(lane, e)


def test_the_ops_check_sequence_reads_only_held_rows(fakes):
    """n35_ops_check --lanes 2 --replicas, step by step (scaled: 64-row blocks, 4,096-row lanes; the pool of the
    queue's shared arm: lanes x lane rows, S1's memory; its lanes are busy throughout, so nothing is released)"""
    ops, cache = _strict(fakes, nblocks=1 + 2 * 64)
    toks = _toks(4000, 77)
    Pn = 300
    prompts = [toks[i * 1000: i * 1000 + Pn] for i in range(2)]
    for l in range(2):
        cache.prefill(l, prompts[l], mtp=True)
        _replica(ops, l, Pn, "prefill cold")
    for l in range(2):
        _step(ops, l)
        _replica(ops, l, _live(ops, l), "spec step")
        hg, _ = ops.save_gdp(l)
        ops.restore_gdp(l, hg)
        img = ops.save_kv(l, Pn + 8)
        ops.restore_kv(l, img)
        _replica(ops, l, Pn + 8, "restore_kv")
        t, _ = ops.hidden(l)
        cache.forget(l)  # (the tool's be.prefill after a reset: the backend's state-changed path drops the lane)
        ops.reset(l)
        cache.prefill(l, prompts[l], mtp=True)
        ops.set_pos(l, Pn)
        ops.mtp_row(l, Pn - 1, ops.st[l]["kv"][Pn - 1], ops.hidden(l)[0])
        cache.forget(l)
        cache.prefill(l, prompts[l] + toks[1500:1540], mtp=True)
    for i, (base, pn) in enumerate([(32, 600), (33, 600), (300, 900), (500, 1100), (1000, 1300), (1100, 1500)]):
        for l in range(2):
            o = 40 * (i + 1) + 20 * l
            cache.prefill(l, toks[o: o + base], mtp=True)
            _, _, d = cache.prefill(l, toks[o: o + pn], mtp=True)
            assert d.mode == "own"
            _replica(ops, l, pn, f"cont {base}->{pn}")
    for a_ in range(K + 1):
        for l in range(2):
            cache.prefill(l, prompts[l], mtp=True)
        for _ in range(2):
            for l in range(2):
                _step(ops, l)
        ops.rollback(0, a_)
        _replica(ops, 0, _live(ops, 0) - (K - a_), f"rollback a={a_}")
    # end_turn with a rollback, the next turn's own continuation
    _, _, _ = cache.prefill(0, prompts[0], mtp=True)
    gen = [ops.st[0]["pending"]]
    v = None
    for _ in range(2):
        e = [6000 + i for i in range(K + 1)]
        v = ops.decode(0, e)
        gen += e
    em = gen[:-1]
    cache.end_turn(0, em, gen, v)
    ops.pool.set_idle(0)
    ops.pool.set_busy(0)
    _, _, d = cache.prefill(0, prompts[0] + em + toks[1600:1630], mtp=True)
    assert d.mode == "own"
    _step(ops, 0)
    # retry cold: every lane forgotten and reset, prefilled again
    for l in range(2):
        cache.forget(l)
        ops.reset(l)
    for l in range(2):
        cache.prefill(l, toks[2000 + 300 * l: 2300 + 300 * l], mtp=True)
    cache.forget(0)
    ops.reset(0)
    cache.prefill(0, toks[2000:2300] + toks[2900:2960], mtp=True)
    for _ in range(3):
        for l in range(2):
            _step(ops, l)
    # plain decode rows: one token per step
    for l in range(2):
        cache.forget(l)
        ops.reset(l)
        cache.prefill(l, toks[3000 + 100 * l: 3000 + 100 * l + Pn], mtp=True)
        p_ = _live(ops, l)
        for _ in range(4):
            _step(ops, l, 1)
        _replica(ops, l, p_ + 4, "plain decode")
        cache.forget(l)
        ops.reset(l)
    # the shared-prefix arms on each lane: A, B, C sharing a grid segment, each released; A2 from the host
    stream = _toks(1000, 78)  # (the tool: a grid point at seg = 8,192 past every earlier prompt; here fresh tokens)
    for sl in range(2):
        o0 = 50 * sl
        Xs = stream[o0: o0 + SEG + 108]
        conv = {k: Xs + toks[o0 + a0: o0 + a1] for k, (a0, a1) in
                {"A": (100, 160), "B": (200, 400), "C": (500, 540)}.items()}
        A2 = conv["A"] + toks[o0 + 700: o0 + 730]
        images = {}
        for arm, order in (("ref", ["A"]), ("switch", ["A", "B", "C"])):
            cache.forget(sl)
            ops.reset(sl)
            modes = []
            for k in order:
                if sl in ops.pool.lanes:
                    ops.pool.set_busy(sl)
                _, _, d = cache.prefill(sl, conv[k], mtp=True)
                modes.append(d.mode)
                gen = [ops.st[sl]["pending"]]
                v = ops.decode(sl, [7000 + i for i in range(K + 1)])
                gen += [7000 + i for i in range(K + 1)]
                cache.end_turn(sl, gen, gen, v)
                ops.pool.set_idle(sl)
            if sl in ops.pool.lanes:
                ops.pool.set_busy(sl)
            _, _, d = cache.prefill(sl, A2, mtp=True)
            modes.append(d.mode)
            _replica(ops, sl, len(A2), f"shared L{sl} {arm} A2 ({d.mode})")
            for _ in range(3):
                _step(ops, sl)
            images[arm] = ops.rows_of(sl, _live(ops, sl), "rows_hash")
            if arm == "switch":
                assert modes[1:3] == ["lane", "lane"] and modes[-1] == "host", modes
        assert images["ref"] == images["switch"]
    assert ops.pool.stats["dry"] == 0 and ops.T.verify and all(r["ok"] for r in ops.T.verify)
    assert {r["what"] for r in ops.T.verify} >= {"save", "restore", "small"}
    ops.pool.check()


def test_the_served_sequence_reads_only_held_rows(fakes):
    """s2_queue.sh step 4 scaled (262,144-row pool of 2,048-row blocks -> 4,096 rows of 64): idleA (200k) on lane 0;
    growC (59k + 3,000 decoded, ignore_eos) on lane 1 takes A's blocks during a decode step (A to the host); idleB
    (200k) cold on lane 0 takes idle C; A again on lane 1 from the host (takes idle B), its own follow-up; B again
    from the host. VERIFY on every save / restore."""
    ops, cache = _strict(fakes, nblocks=1 + 64, room=4096)
    toks = _toks(9000, 91)
    A, Cp, B = toks[:3125], toks[3200:4120], toks[4200:4210] + toks[5000:8100]

    def turn(lane, prompt, n_new, step=K + 1):
        if lane in ops.pool.lanes:
            ops.pool.set_busy(lane)
        _, _, d = cache.prefill(lane, prompt, mtp=True)
        gen, v = [ops.st[lane]["pending"]], None
        while len(gen) < n_new:
            e = [5000 + (len(prompt) + len(gen) + i) % 900 for i in range(step)]
            v = ops.decode(lane, e)
            gen += e
        cache.end_turn(lane, gen, gen, v)
        ops.pool.set_idle(lane)
        return gen, d

    em_a, d = turn(0, A, 4)
    assert d.mode == "cold"
    _, d = turn(1, Cp, 47 * 3)  # its decode grows into A's blocks
    assert d.mode == "cold" and ops.released and ops.released[0][0] == 0
    em_b, d = turn(0, B, 4)  # cold: idle C goes
    assert d.mode == "cold" and [l for l, _ in ops.released][:2] == [0, 1]
    em_a2, d = turn(1, A + em_a + toks[8500:8520], 4)
    assert d.mode == "host"
    _, d = turn(1, A + em_a + toks[8500:8520] + em_a2 + toks[8600:8610], 4)
    assert d.mode == "own"
    _, d = turn(0, B + em_b + toks[8700:8710], 4)
    assert d.mode == "host"
    assert ops.pool.stats["idle_release"] >= 3 and ops.pool.stats["dry"] == 0
    assert all(r["ok"] for r in ops.T.verify) and {r["what"] for r in ops.T.verify} >= {"save", "restore"}
    ops.pool.check()


# ---------------------------------------------------------------------------------- 3 and 4 streams (S3)


@pytest.mark.parametrize("lanes", [3, 4])
def test_streams_decoding_together_take_an_idle_lane_and_read_only_held_rows(fakes, lanes):
    """S3 (3-4 streams on one pool, scaled): lane 0 ends a long chat (idle); the other lanes prefill and then decode
    together, one spec step each in turn, until their growth takes lane 0's blocks during a decode step (A to the
    host, VERIFY on). A ends while the others still decode; A's follow-up restores from the host on lane 0 (taking
    another idle lane's blocks), then continues its own lane. Every save / restore checked against the history,
    every live lane's rows read back (replica) after each round."""
    room = 2048
    ops, cache = _strict(fakes, lanes=lanes, nblocks=1 + 64, room=room)  # 4,096 rows for all streams
    toks = _toks(12000, 93 + lanes)
    A = toks[:1500]
    cache.prefill(0, A, mtp=True)
    ga = [ops.st[0]["pending"]]
    v = ops.decode(0, [5000, 5001, 5002])
    ga += [5000, 5001, 5002]
    cache.end_turn(0, ga, ga, v)
    ops.pool.set_idle(0)
    em_a = ga
    others = list(range(1, lanes))
    gens = {}
    for l in others:
        cache.prefill(l, toks[2000 * l: 2000 * l + 700], mtp=True)
        gens[l] = [ops.st[l]["pending"]]
    rounds = 0
    while not ops.released:
        for l in others:
            p = ops.st[l]["pos"]
            v = ops.decode(l, [6000 + (p + i) % 900 for i in range(K + 1)])
            gens[l] += [6000 + (p + i) % 900 for i in range(K + 1)]
            gens[l + 100] = v
        for l in others:
            _replica(ops, l, _live(ops, l), f"round {rounds}")
        rounds += 1
        assert rounds < 400
    assert ops.released[0][0] == 0 and cache.lanes[0] is None and 0 not in ops.pool.lanes
    assert all(l not in ops.pool.idle for l in others)  # the decoding lanes are never taken
    for l in others[1:]:  # all but one stream end: their lanes go idle (history kept)
        cache.end_turn(l, gens[l], gens[l], gens[l + 100])
        ops.pool.set_idle(l)
    a2 = A + em_a + toks[11000:11030]
    _, _, d = cache.prefill(0, a2, mtp=True)
    assert (d.mode, d.start) == ("host", len(A) + len(em_a) - 1)
    _replica(ops, 0, _live(ops, 0), "A2 from the host")
    g2 = [ops.st[0]["pending"]]
    v = ops.decode(0, [7000, 7001, 7002])
    g2 += [7000, 7001, 7002]
    cache.end_turn(0, g2, g2, v)
    ops.pool.set_idle(0)
    ops.pool.set_busy(0)
    _, _, d = cache.prefill(0, a2 + g2 + toks[11100:11110], mtp=True)
    assert d.mode == "own"
    l = others[0]  # the stream still decoding kept its rows throughout
    _replica(ops, l, _live(ops, l), "still decoding")
    assert ops.pool.stats["dry"] == 0 and all(r["ok"] for r in ops.T.verify)
    assert {r["what"] for r in ops.T.verify} >= {"save", "restore"}
    ops.pool.check()


@pytest.mark.parametrize("lanes", [3, 4])
def test_a_lane_moved_to_a_free_slot_reads_and_saves_its_rows_through_the_new_row(fakes, lanes):
    """S3 packed slots at the pool and row-path level: the stream in the last slot moves to the slot a finished stream
    left (SharedBlockPool.move); its rows are read and saved (VERIFY on) through the new table row, the old row holds
    nothing, and a read through the old row is refused. (The prefix cache's lane records do not move yet: the S3b
    host part relabels them; a cache-level move test comes with it.)"""
    ops, cache = _strict(fakes, lanes=lanes, nblocks=1 + 64, room=2048)
    toks = _toks(9000, 31 + lanes)
    for l in range(lanes):
        cache.prefill(l, toks[1000 * l: 1000 * l + 300 + 50 * l], mtp=True)
        _step(ops, l)
    src, dst = lanes - 1, 1
    hist = list(ops.st[src]["kv"])
    live = _live(ops, src)
    cache.forget(dst)
    ops.reset(dst)  # the stream in slot 1 ended (its blocks back)
    assert dst not in ops.pool.lanes
    ops.pool.move(src, dst)
    ops.st[dst], ops.st[src] = ops.st[src], ops.st[dst]
    assert ops.rows_of(dst, live, "moved")[: len(hist[:live])] == [int(t) for t in hist[:live]]
    with pytest.raises(ValueError, match=f"lane {src}, which holds 0 blocks"):
        ops.rows_of(src, 1, "old row")
    img = ops.T.save_kv(ops.states[dst], live)  # the spill path through the new row, VERIFY on
    assert all(r["ok"] for r in ops.T.verify)
    assert img.tensors.chunks[0][0][0, 0, :min(C, live), 0].tolist() == [int(t) for t in hist[:min(C, live)]]
    ops.grow(dst, live + S.spec_rows_ahead(K))  # the moved stream goes on growing in its new slot
    ops.pool.check()
