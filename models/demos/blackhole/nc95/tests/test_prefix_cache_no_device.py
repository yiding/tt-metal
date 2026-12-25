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

    def save_kv(self, lane, rows, base=None):
        self.calls.append(("save_kv", lane, rows))
        s = self.st[lane]
        if base is not None:  # N48 step 2: the lane's rows below the mark must still be the base image's (KV and MTP)
            img, valid = base
            assert img.tensors is not None and 0 < valid <= img.rows
            assert s["kv"][:valid] == img.tensors[0][:valid], ("KV rows changed below the mark", valid)
            assert s["dr"][:valid] == img.tensors[1][:valid], ("MTP rows changed below the mark", valid)
            self.calls.append(("save_kv_base", lane, valid))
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
    # N35: A's points past 256 were spilled to the host with one KV image of A's rows before B rewrote them (before:
    # dropped, and A came back from grid 256); FakeOps.prefill checks the restored rows are A's
    assert sorted(e.point.h for e in c.store.entries.values() if e.point.where == "host") == [384, 512, 600, 603]  # + the turn point
    _, _, d = c.prefill(0, a + _toks(3, 11), mtp=True)
    assert (d.mode, d.start) == ("host", 600)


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
        assert d.mode in ("cold", "lane", "host", "copy") and d.start % SEG == 0  # copy: N38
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



@pytest.mark.parametrize("strict", [False, True])
def test_two_conversations_sharing_a_prefix_on_one_lane_keep_their_deeper_points(strict):
    """N35 (post3 O1 chat, strict, ctx8k + ctx32k on lane 0 sharing > 8192 tokens): a lane-mode prefill rewrites the
    rows past the shared grid point. The other conversation's points there are spilled (one KV image), not dropped,
    so its next turn restores its deepest point instead of re-prefilling from the shared one."""
    ops, c = _cache(lanes=1, strict_cold=strict)
    x = _toks(300, 40)  # the shared prefix (system prompt + document head): grid points 128, 256
    A = x + _toks(40, 41)
    B = x + _toks(1000, 42)
    emA, _ = _turn(ops, c, 0, A, 4)
    emB, dB = _turn(ops, c, 0, B, 4)
    assert (dB.mode, dB.start) == ("lane", 256)
    A1 = A + emA + _toks(30, 43)
    _, dA = _turn(ops, c, 0, A1, 4)
    assert dA.start >= 256
    B1 = B + emB + _toks(30, 44)
    _, dB1 = _turn(ops, c, 0, B1, 4)
    want = 1280  # B's deepest grid point (strict: grid only); B's prompt end (1300) and turn point with cache 1
    assert dB1.mode == "host" and dB1.start >= want, (dB1.mode, dB1.start)
    A2 = A1 + _toks(20, 45)
    _, dA2 = _turn(ops, c, 0, A2, 4)
    assert dA2.start >= (256 if strict else len(A1)), (dA2.mode, dA2.start)


def test_lane_mode_spill_does_not_evict_the_shared_point():
    """N35: the lane-mode spill adds a KV image and may evict to fit the budget; the point the prefill starts from
    (the prefix both histories share) is pinned like a host restore's. Budget 13000 (FakeOps: image 10000, points
    1000): unpinned, the image fits by evicting that point; pinned, the image is refused and the point stays."""
    ops, c = _cache(lanes=1, budget=13000)
    x = _toks(300, 40)
    A, B = x + _toks(40, 41), x + _toks(1000, 42)
    _turn(ops, c, 0, A, 4)
    d = c.decide(0, B, True)
    assert (d.mode, d.start) == ("lane", 256)
    shared = d.entry
    _, dB = _turn(ops, c, 0, B, 4)
    assert (dB.mode, dB.start) == ("lane", 256)
    assert any(e is shared for e in c.store.entries.values()), "the shared point was evicted by the spill"
    assert c.store.used <= c.store.budget
