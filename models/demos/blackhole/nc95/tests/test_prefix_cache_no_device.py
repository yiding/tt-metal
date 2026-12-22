# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N34 B2 prefix cache (tt/prefix_cache.PrefixCache) on a host fake of the device side.

The fake keeps, per lane, what each device structure holds as token lists: the GDP state (the tokens it covers and the
passes that produced it), the DSA KV rows, the drafter KV rows (row j: the token j+1 it was written with), the spec
verify snapshots. Its prefill asserts the state holds exactly tokens[:start] (KV rows, GDP, drafter rows but the
start-1 one) and runs the real continuation plan (model.plan_continue), so every decision the cache takes is checked
for correctness, not only counted:

  - own continuation, overshoot rollback at end_turn (the emitted tokens kept), the turn / prompt points;
  - eviction: a lane taking another history spills its points (one KV image) and a later prompt restores them
    (host mode) on any lane; lane points past a rewritten row are dropped;
  - strict_cold: only grid points, and the executed passes of every prefill are exactly the cold plan's (bitwise);
  - the drafter row start-1: kept (token matches), rewritten from the kept hidden (prompt points), stale (grid);
  - a random multi-lane chat workload under a small host budget (LRU evictions, pins) keeps every invariant.
"""

import random

import pytest

from models.demos.blackhole.nc95.tt import prefix_cache as PC
from models.demos.blackhole.nc95.tt.model import plan_continue
from models.demos.blackhole.nc95.tt.prefix_store import KVImage

SEG, ROOM = 128, 4096
EOS = 2


def _t0(tokens):
    return 3 + (sum((i + 1) * t for i, t in enumerate(tokens)) % 997)


class FakeOps:
    def __init__(self, lanes, seg=SEG, room=ROOM):
        self.seg, self.room = seg, room
        self.st = [self._fresh() for _ in range(lanes)]
        self.calls = []

    @staticmethod
    def _fresh():
        return {"gdp": ((), ()), "kv": [], "dr": [], "pos": 0, "snaps": None, "pending": None}

    # ---- PrefixCache ops
    def save_gdp(self, lane):
        self.calls.append(("save_gdp", lane))
        return self.st[lane]["gdp"], 1000

    def restore_gdp(self, lane, host):
        self.calls.append(("restore_gdp", lane))
        self.st[lane]["gdp"] = host
        self.st[lane]["snaps"] = None

    def save_kv(self, lane, rows):
        self.calls.append(("save_kv", lane, rows))
        s = self.st[lane]
        return KVImage((list(s["kv"]), list(s["dr"])), rows, 10_000)

    def restore_kv(self, lane, image):
        self.calls.append(("restore_kv", lane))
        assert image.tensors is not None
        self.st[lane]["kv"], self.st[lane]["dr"] = list(image.tensors[0]), list(image.tensors[1])

    def reset(self, lane):
        self.calls.append(("reset", lane))
        self.st[lane] = self._fresh()

    def set_pos(self, lane, pos):
        self.st[lane]["pos"] = pos

    def hidden(self, lane):
        s = self.st[lane]
        return ("hidden", s["pos"] - 1, s["gdp"][0]), 64

    def mtp_row(self, lane, j, token, hidden):
        self.calls.append(("mtp_row", lane, j))
        assert hidden[1] == j and list(hidden[2][: j + 1]) == list(self.st[lane]["kv"][: j + 1])
        dr = self.st[lane]["dr"]
        dr[j] = token
        del dr[j + 1 :]

    def rollback(self, lane, a):
        self.calls.append(("rollback", lane, a))
        s = self.st[lane]
        s["gdp"] = s["snaps"][a]

    def prefill(self, lane, tokens, mtp, params, hook):
        s = self.st[lane]
        start, P = s["pos"], len(tokens)
        self.calls.append(("prefill", lane, start, P))
        assert 0 <= start < P
        assert list(s["gdp"][0]) == tokens[:start], "GDP state is not the prompt's prefix"
        assert s["kv"][:start] == tokens[:start], "KV rows are not the prompt's prefix"
        if mtp:  # drafter rows < start-1 hold tokens[j+1] or None (a stale row: acceptance only); row start-1 may be stale
            assert all(x is None or x == t for x, t in zip(s["dr"][: max(0, start - 1)], tokens[1:start])), "drafter rows"
            assert len(s["dr"]) >= start - 1
            self.stale = start > 0 and (len(s["dr"]) < start or s["dr"][start - 1] != tokens[start])
            if self.stale:
                del s["dr"][start - 1 :]
                s["dr"].append(None)
        passes = list(s["gdp"][1])
        t0 = _t0(tokens)
        for a, f, n, F in plan_continue(P, start, self.seg, self.room):
            b = a + f + n
            del s["kv"][a + f :]
            s["kv"] += tokens[a + f : b]
            if mtp:
                del s["dr"][a + f :]
                s["dr"] += tokens[a + f + 1 : b + 1] if b < P else tokens[a + f + 1 : P] + [t0]
            passes.append((a, f, n, F))
            s["gdp"] = (tuple(tokens[:b]), tuple(passes))
            s["pos"] = b
            if hook is not None and b < P:
                hook(b)
        s["pending"], s["snaps"] = t0, None
        return t0, "g"

    # ---- a fake spec decoder on the lane: emits `e` (accepted target tokens), returns (p, a)
    def decode(self, lane, e, mtp=True):
        s = self.st[lane]
        p = s["pos"]
        rows = [s["pending"]] + list(e[:-1])
        toks, passes = list(s["gdp"][0]), s["gdp"][1]
        snaps = []
        for j, t in enumerate(rows):
            toks.append(t)
            snaps.append((tuple(toks), passes + (("verify", p, j),)))
        del s["kv"][p:]
        s["kv"] += rows
        if mtp:
            del s["dr"][p:]
            s["dr"] += list(e)  # drafter row j: token j+1
        s["gdp"], s["snaps"], s["pending"] = snaps[-1], snaps, e[-1]
        s["pos"] = p + len(e)
        return p, len(e) - 1


def _cache(lanes=2, **kw):
    ops = FakeOps(lanes)
    return ops, PC.PrefixCache(ops, lanes, SEG, budget=kw.pop("budget", 1 << 40), **kw)


def _toks(n, salt):
    return [100 + (i * 7919 + salt * 104729) % 30000 for i in range(n)]


def _turn(ops, cache, lane, prompt, n_new, overshoot=0, mtp=True, steps=3):
    """prefill + a generation of n_new emitted tokens (t0 included) in `steps` spec steps with `overshoot` extra
    accepted tokens in the last one; returns (emitted, Decision)"""
    t0, _, d = cache.prefill(lane, prompt, mtp=mtp)
    gen = [t0] + [5000 + (len(prompt) + i) % 900 for i in range(n_new - 1 + overshoot)]
    em, i, v = gen[:n_new], 1, None
    per = max(1, -(-(len(gen) - 1) // steps))
    while i < len(gen):
        v = ops.decode(lane, gen[i : i + per], mtp)
        i += per
    cache.end_turn(lane, em, gen, v)
    return em, d


def test_own_continuation_and_overshoot_rollback():
    ops, c = _cache()
    p1 = _toks(300, 1)
    em, d = _turn(ops, c, 0, p1, 20, overshoot=3)
    assert d.mode == "cold"
    assert ("rollback", 0, ops.calls[[x[0] for x in ops.calls].index("rollback")][2]) in ops.calls
    L = c.lanes[0]
    assert L.pos == 320 and L.tokens == p1 + em
    p2 = p1 + em + _toks(50, 2)
    _, _, d2 = c.prefill(0, p2, mtp=True)
    assert (d2.mode, d2.start) == ("own", 320) and d2.drafter == "stale"  # no pending token after the rollback
    assert c.stats["reused"] == 320


def test_no_overshoot_keeps_the_pending_token():
    ops, c = _cache()
    p1 = _toks(200, 3)
    em, _ = _turn(ops, c, 0, p1, 10)
    assert c.lanes[0].pos == 209 and c.lanes[0].tokens == p1 + em
    _, _, d = c.prefill(0, p1 + em + _toks(5, 4), mtp=True)
    assert (d.mode, d.start, d.drafter) == ("own", 209, "ok")  # the pending token's drafter row is the right one


def test_eviction_spills_and_host_restore():
    ops, c = _cache()
    a1 = _toks(700, 5)
    em, _ = _turn(ops, c, 0, a1, 12)
    pts = {(e.point.kind, e.point.h) for e in c.store.entries.values()}
    assert pts == {("grid", 128), ("grid", 256), ("grid", 384), ("grid", 512), ("grid", 640), ("prompt", 700),
                   ("turn", 711)}
    _turn(ops, c, 0, _toks(400, 6), 5)  # lane 0 takes another history: A spilled
    assert c.stats["spills"] == 1 and sum(x[0] == "save_kv" for x in ops.calls) == 1
    assert all(e.point.where == "host" for e in c.store.entries.values() if e.point.h in (711, 700, 640))
    a2 = a1 + em + _toks(40, 7)
    _, _, d = c.prefill(1, a2, mtp=True)  # A's follow-up on the other lane: the turn point from the host
    assert (d.mode, d.start, d.entry.point.kind) == ("host", 711, "turn")
    _, _, d = c.prefill(0, a1[:650] + _toks(10, 8), mtp=True)  # a prompt sharing 650 tokens: the grid point 640
    assert (d.mode, d.start, d.drafter) == ("host", 640, "ok")


def test_lane_points_past_a_rewritten_row_are_dropped():
    ops, c = _cache()
    a = _toks(600, 9)
    _turn(ops, c, 0, a, 4)
    b = a[:300] + _toks(500, 10)  # shares 300 tokens: lane grid point 256, then rows >= 256 rewritten
    _, _, d = c.prefill(0, b, mtp=True)
    assert (d.mode, d.start) == ("lane", 256)
    kb = PC.ChainKeys(b, SEG)
    assert all(e.point.key == kb.key(e.point.h) for e in c.store.entries.values()
               if e.point.where == "lane:0" and e.point.h > 256), "a point of A past row 256 survived"
    _, _, d = c.prefill(0, a + _toks(3, 11), mtp=True)  # A's rows past 256 are gone: back to grid 256
    assert (d.mode, d.start) == ("lane", 256)


def test_drafter_row_rewrite_from_prompt_point():
    ops, c = _cache(turn_points=False)
    a = _toks(250, 12)
    c.prefill(0, a, mtp=True)
    _turn(ops, c, 0, _toks(90, 13), 2)  # spill A (prompt point 250 keeps its hidden)
    b = a + [77777] + _toks(30, 14)  # token 250 differs from the t0 the drafter row 249 holds
    _, _, d = c.prefill(1, b, mtp=True)
    assert (d.mode, d.start, d.drafter) == ("host", 250, "rewrite") and ("mtp_row", 1, 249) in ops.calls
    assert not ops.stale


@pytest.mark.parametrize("seed", range(4))
def test_strict_cold_runs_exactly_the_cold_passes(seed):
    rng = random.Random(seed)
    ops, c = _cache(strict_cold=True)
    bases = [_toks(rng.randrange(200, 2000), 20 + seed * 10 + i) for i in range(3)]
    hits = 0
    for _ in range(25):
        lane = rng.randrange(2)
        base = rng.choice(bases)
        cut = rng.randrange(1, len(base))
        prompt = base[:cut] + _toks(rng.randrange(1, 300), rng.randrange(10**6))
        _, _, d = c.prefill(lane, prompt, mtp=True)
        assert d.mode in ("cold", "lane", "host") and d.start % SEG == 0
        hits += d.start > 0
        assert ops.st[lane]["gdp"][1] == tuple(plan_continue(len(prompt), 0, SEG, ROOM)), "not the cold passes"
        assert ops.st[lane]["dr"] == prompt[1:] + [_t0(prompt)]  # the drafter rows too (no stale row)
    assert hits > 0


@pytest.mark.parametrize("seed", range(6))
def test_random_chat_workload_keeps_invariants(seed):
    rng = random.Random(100 + seed)
    ops, c = _cache(lanes=2, budget=rng.choice([20_000, 60_000, 1 << 40]))
    convs = []
    for step in range(40):
        lane = rng.randrange(2)
        if convs and rng.random() < 0.7:
            i = rng.randrange(len(convs))
            hist = convs[i] + _toks(rng.randrange(1, 200), 1000 * seed + step)
        else:
            sys_p = _toks(rng.choice([130, 300, 520]), 7 + seed % 2)  # shared system prompts
            hist, i = sys_p + _toks(rng.randrange(1, 300), 2000 * seed + step), None
        em, d = _turn(ops, c, lane, hist, rng.randrange(1, 30), overshoot=rng.choice([0, 0, 2]),
                      steps=rng.randrange(1, 4))
        assert c.store.used <= c.store.budget
        assert all(e.pins == 0 for e in c.store.entries.values())
        for e in c.store.entries.values():  # lane points only for what the lane holds
            if e.point.where.startswith("lane:"):
                l = int(e.point.where[5:])
                assert c.lanes[l] is not None or e.point.h <= ops.st[l]["pos"]
                assert e.point.h <= len(ops.st[l]["kv"])
        if d.mode != "cold" and d.drafter == "stale":
            assert ops.stale
        assert all(e.point.kind != "grid" or None not in ops.st[lane]["dr"][: e.point.h - 1]
                   for e in c.store.entries.values() if e.point.where == f"lane:{lane}"), "a grid point over a stale row"
        conv = hist + em
        if i is None:
            convs.append(conv)
        else:
            convs[i] = conv
    s = c.stats
    assert s["prefills"] == 40 and s["reused"] > 0, s


def test_state_change_drops_the_lanes_shared_draft_laws():
    """N45b x N34: a restore / rollback / reset / prefill through the cache rewrites a lane's state, so the lane's shared
    draft laws (noted for the old history's drafts at a verify position) must not survive: an identical (drafts,
    params, position) on the new history would otherwise `keep` another history's laws. LaneDriver._state_changed (the
    DeviceOps change hook) drops the lane's record; the other lane's stays."""
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver

    params = object()
    laws = SimpleNamespace(own=[((5, 6), params, 900), ((7, 8), params, 1200)], writer=[11, 22])
    drv = LaneDriver.__new__(LaneDriver)
    drv.laws = laws
    drv.multi = SimpleNamespace(_dev_next=(1, (7, 8), 1200))
    drv.one = [SimpleNamespace(_dev_next=None), SimpleNamespace(_dev_next=(1, (7, 8), 1200))]
    sc = SampCtl.__new__(SampCtl)
    sc.laws, sc.lane0 = laws, 1
    assert sc.keep(0, [7, 8], params, 1200)
    drv._state_changed(1)
    assert not sc.keep(0, [7, 8], params, 1200) and laws.writer[1] is None
    assert laws.own[0] == ((5, 6), params, 900) and laws.writer[0] == 11
    assert drv.multi._dev_next is None and drv.one[1]._dev_next is None
    ops = PC.DeviceOps.__new__(PC.DeviceOps)  # the hook LaneDriver installs runs on every state change
    ops.on_change = drv._state_changed
    laws.own[1] = ((7, 8), params, 1200)
    ops._changed(1)
    assert laws.own[1] is None
