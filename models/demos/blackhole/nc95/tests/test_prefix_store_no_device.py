# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N34 B1 host store (tt/prefix_store.py) and the chained prefix keys (tt/prefix.ChainKeys):

  - keys: chained per grid block, incremental == fresh, any earlier token changes every later key;
  - lookup: the longest matching point, kinds filter, KV reachability (host image, or the asking lane's own rows);
  - LRU under the byte budget: oldest first, lookups touch, pinned entries survive, too-big puts are rejected;
  - KV images: shared by a history's points, counted once, freed with the last point; lane spill / drop;
  - tt/prefix.choose with the store as its index;
  - N29: GDP snapshot / restore settle a pending folded commit first, and refuse a state that stays pending.
The device transfers themselves are checked on the simulator by tools/n34_store_roundtrip.py. Opens no device.
"""

import random

import pytest

from models.demos.blackhole.nc95.tt import prefix as X
from models.demos.blackhole.nc95.tt import prefix_store as PS

SEG = 8192


def _tok(n, salt=0):
    return [1000 + (i * 7919 + salt * 31) % 50000 for i in range(n)]


def _kv(rows=1 << 20):
    """a zero-byte KV image (the budget tests count only the points' own bytes)"""
    return PS.KVImage(None, rows=rows, nbytes=0)


def _pt(tokens, h, kind="grid", where="host", seg=SEG):
    return X.Point(X.prefix_key(tokens, h, seg), h, kind, where, drafter_token=tokens[h] if h < len(tokens) else None)


# ------------------------------------------------------------------------------------------------------ keys


def test_chain_keys():
    seg = 64
    t = _tok(1000)
    ck = X.ChainKeys(t, seg)
    fresh = [X.prefix_key(t, h, seg) for h in range(0, 1001, 7)]
    assert [ck.key(h) for h in range(0, 1001, 7)] == fresh
    assert ck.key(0) == b"" and len(set(fresh)) == len(fresh)
    # grid key h = chain of the block keys
    k = b""
    for g in range(seg, 1000, seg):
        k = X.chain_hash(t, g, k, g - seg)
        assert ck.grid(g) == k == ck.key(g)
    # a change at position i changes every key past i, none at or below i
    for i in (0, 63, 64, 500, 999):
        u = list(t)
        u[i] += 1
        cu = X.ChainKeys(u, seg)
        for h in (1, 63, 64, 65, 500, 501, 1000):
            assert (cu.key(h) == ck.key(h)) == (h <= i), (i, h)


# ------------------------------------------------------------------------------------------------------ lookup


def test_lookup_longest_kinds_and_reach():
    t = _tok(20000)
    st = PS.HostStore(SEG, budget=1 << 40)
    img = PS.KVImage(None, rows=20000, nbytes=100)
    assert st.put(_pt(t, 8192), None, 10, kv=img)
    assert st.put(_pt(t, 16384), None, 10, kv=img)
    assert st.put(_pt(t, 17000, "prompt", "lane:1"), None, 10)  # lane-resident: no host KV
    q = t[:18000] + _tok(100, 1)
    assert st.lookup(q).h == 16384  # the lane point needs lane 1's own rows
    assert st.lookup(q, lane=0).h == 16384
    assert st.lookup(q, lane=1).h == 17000
    assert st.lookup(q, lane=1, kinds=("grid",)).h == 16384
    assert st.lookup(q, max_h=16000).h == 8192
    assert st.lookup(t[:16384]).h == 8192  # at least one token left to prefill
    assert st.lookup(_tok(9000, 2)) is None
    assert img.refs == 2 and st.used == 3 * 10 + 100


# ------------------------------------------------------------------------------------------------------ budget


def test_lru_budget_pins_and_rejects():
    ts = [_tok(9000, s) for s in range(6)]
    st = PS.HostStore(SEG, budget=1000)
    for t in ts[:4]:
        assert st.put(_pt(t, 8192), None, 250, kv=_kv())
    assert st.used == 1000
    st.lookup(ts[0])  # touch 0: 1 is now the oldest
    assert st.put(_pt(ts[4], 8192), None, 250, kv=_kv())
    assert st.lookup(ts[1]) is None and st.lookup(ts[0]) is not None and st.stats.evicted == 1
    with st.pinned(st.lookup_entry(ts[2])), st.pinned(st.lookup_entry(ts[3])):
        assert st.put(_pt(ts[5], 8192), None, 400, kv=_kv())  # evicts 0 and 4 (the oldest unpinned), never 2 or 3
        assert st.lookup(ts[2]) is not None and st.lookup(ts[3]) is not None
        assert st.lookup(ts[0]) is None and st.lookup(ts[4]) is None
        # all that is left is pinned or too new: a 700-byte put cannot fit next to the pinned 500
        with st.pinned(st.lookup_entry(ts[5])):
            assert not st.put(_pt(ts[0], 8192), None, 700, kv=_kv())
    assert st.stats.rejected == 1 and st.used == 900
    assert not st.put(_pt(ts[1], 8192), None, 2000, kv=_kv())  # over the whole budget
    assert st.used <= st.budget


def test_replace_same_point():
    t = _tok(9000)
    st = PS.HostStore(SEG, budget=1000)
    assert st.put(_pt(t, 8192), None, 300, kv=_kv())
    assert st.put(_pt(t, 8192), "new", 200, kv=_kv())
    assert len(st.entries) == 1 and st.used == 200 and st.lookup_entry(t).gdp == "new"


def test_random_ops_keep_accounting():
    """random puts / lookups / spills: used == the sum of entry bytes + stored image bytes, always <= budget"""
    r = random.Random(5)
    st = PS.HostStore(64, budget=5000)
    hist = [_tok(400, s) for s in range(5)]
    imgs = {}
    for _ in range(3000):
        op = r.random()
        s = r.randrange(5)
        if op < 0.5:
            h = r.randrange(1, 400)
            where = r.choice(["host", f"lane:{s % 2}"])
            kv = None
            if where == "host":
                kv = imgs.get(s)
                if kv is None or not kv.stored:  # a fresh image (the last one was freed or never stored)
                    kv = imgs[s] = PS.KVImage([s], rows=400, nbytes=r.randrange(100, 2000))
            st.put(_pt(hist[s], h, r.choice(["grid", "prompt", "turn"]), where, seg=64), None, r.randrange(1, 300),
                   kv=kv)
        elif op < 0.8:
            st.lookup(hist[s] + [7], lane=r.choice([None, 0, 1]))
        elif op < 0.9:
            img = PS.KVImage([s], rows=r.randrange(1, 401), nbytes=r.randrange(100, 2000))
            st.spill_lane(s % 2, img)
        else:
            st.drop_lane(s % 2)
        images = {id(e.kv): e.kv for e in st.entries.values() if e.kv is not None}
        assert st.used == sum(e.nbytes for e in st.entries.values()) + sum(i.nbytes for i in images.values())
        assert st.used <= st.budget
        for i in images.values():
            assert i.stored and i.refs == sum(1 for e in st.entries.values() if e.kv is i)
            assert all(e.point.h <= i.rows for e in st.entries.values() if e.kv is i)


# ------------------------------------------------------------------------------------------------------ images, lanes


def test_images_shared_and_freed():
    t = _tok(30000)
    st = PS.HostStore(SEG, budget=10_000)
    img = PS.KVImage(["kv"], rows=30000, nbytes=4000)
    for h in (8192, 16384, 24576):
        assert st.put(_pt(t, h), None, 100, kv=img)
    assert st.used == 4300 and img.refs == 3
    # a big unrelated put evicts the oldest points; the image goes with its last point
    u = _tok(9000, 1)
    assert st.put(_pt(u, 8192), None, 5800)
    assert img.refs == 2 and img.tensors is not None and st.used == 4200 + 5800
    assert st.put(_pt(_tok(9000, 2), 8192), None, 4000)
    assert img.refs == 0 and img.tensors is None and not img.stored and st.stats.images_freed == 1
    assert st.used == 9800


def test_spill_and_drop_lane():
    t = _tok(20000)
    st = PS.HostStore(SEG, budget=10_000)
    for h, kind in ((8192, "grid"), (16384, "grid"), (19000, "prompt")):
        assert st.put(_pt(t, h, kind, "lane:0"), None, 100)
    assert st.put(_pt(_tok(9000, 1), 8192, "grid", "lane:1"), None, 100)
    q = t + [5]
    assert st.lookup(q) is None and st.lookup(q, lane=0).h == 19000
    # lane 0 takes another sequence; its caches hold rows [0, 17000) of t (say, after a rollback): 19000 is lost
    img = PS.KVImage(["kv0"], rows=17000, nbytes=3000)
    assert st.spill_lane(0, img) == 2
    assert st.lookup(q).h == 16384 and st.lookup_entry(q).kv is img and img.refs == 2
    assert st.used == 2 * 100 + 3000 + 100
    st.drop_lane(1)
    assert st.lookup(_tok(9000, 1) + [5], lane=1) is None and st.used == 3200
    # an image that does not fit: the lane's points are dropped
    assert st.put(_pt(t, 8192, "grid", "lane:1"), None, 100)
    assert st.spill_lane(1, PS.KVImage(["kv1"], rows=20000, nbytes=20_000)) == 0
    assert not st.lane_points(1) and st.stats.rejected == 1


def test_choose_with_the_store():
    t1 = _tok(20000)
    st = PS.HostStore(SEG)
    img = PS.KVImage(["kv"], rows=20000, nbytes=1)
    for h in X.grid_points(len(t1), SEG, 262144):
        st.put(_pt(t1, h), None, 1, kv=img)
    d = X.choose(t1[:17000] + _tok(3000, 1), None, st)
    assert (d.mode, d.start, d.rewrite_drafter_row) == ("restore", 16384, False)
    d = X.choose(t1[:16384] + _tok(500, 2), None, st)
    assert (d.mode, d.start, d.rewrite_drafter_row) == ("restore", 16384, True)
    st.put(X.Point(X.prefix_key(t1, 20000, SEG), 20000, "prompt", "host", drafter_token=t1[0]), None, 1, kv=img)
    t5 = t1 + _tok(40, 5)
    assert (X.choose(t5, None, st).start, X.choose(t5, None, st, strict_cold=True).start) == (20000, 16384)


# ------------------------------------------------------------------------------------------------------ N29 settle


class GuardedState(dict):
    """tt/gdp.GDPState's N29 semantics (q38fn/nc95-n29 32e57deb): S / win / conv raise while st["pend"] is set"""

    def _check(self, k):
        if k in ("S", "win", "conv") and dict.get(self, "pend") is not None:
            raise RuntimeError("pending folded commit")

    def __getitem__(self, k):
        self._check(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self._check(k)
        return dict.get(self, k, default)


class FakeTransfers(PS.Transfers):
    def __init__(self):
        super().__init__(mesh=None)
        self.moved = []

    @staticmethod
    def nbytes(tensors):
        return len(tensors)

    def to_host(self, tensors, host=None, what="d2h"):
        self.moved.append((what, list(tensors)))
        return list(tensors)

    def to_device(self, host, tensors, what="h2d"):
        self.moved.append((what, list(tensors)))


def _states():
    return [GuardedState(fused=True, S=f"S{i}", win=f"w{i}", pend="ctl") for i in range(3)] + \
        [GuardedState(S="Sc", conv=["c0", "c1", "c2"])]


def test_gdp_snapshot_settles_first(monkeypatch):
    from models.demos.blackhole.nc95.tt import gdp

    states = _states()
    with pytest.raises(RuntimeError):
        states[0]["S"]
    calls = []

    def settle(sts, keep=None):
        calls.append(len(sts))
        for s in sts:
            s["pend"] = None

    monkeypatch.setattr(gdp, "settle", settle, raising=False)
    tr = FakeTransfers()
    host, _ = tr.save_gdp(states)
    assert calls == [4]
    assert host == ["S0", "w0", "S1", "w1", "S2", "w2", "Sc", "c0", "c1", "c2"]
    states[1]["pend"] = "ctl"
    tr.restore_gdp(host, states)
    assert calls == [4, 4] and tr.moved[-1][0] == "gdp_h2d"


def test_gdp_snapshot_refuses_pending_without_settle(monkeypatch):
    from models.demos.blackhole.nc95.tt import gdp

    monkeypatch.delattr(gdp, "settle", raising=False)
    states = _states()
    with pytest.raises(RuntimeError, match="N29"):
        FakeTransfers().save_gdp(states)
    for s in states:
        s["pend"] = None
    assert len(FakeTransfers().save_gdp(states)[0]) == 10


def test_state_lists():
    from types import SimpleNamespace

    kinds = {0: "gdp", 1: "gdp", 2: "dsa", 3: "gdp", 4: "dsa"}
    m = SimpleNamespace(layers={bi: {"kind": k} for bi, k in kinds.items()})
    st = {"layers": {bi: {"id": bi} for bi in kinds}, "mtp": {"id": "mtp"}}
    assert [s["id"] for s in PS.gdp_states(m, st)] == [0, 1, 3]
    assert [s["id"] for s in PS.dsa_states(m, st)] == [2, 4, "mtp"]


def test_kv_image_includes_the_packed_cache():
    """N30 KVP (default on): the packed [V|K] cache holds the rows decode / select read; K / V are then only the small
    dense-prefill copy. A KV image without it restored a lane with another history's packed rows (N34 B2 sim)."""
    plain = {"k": "K", "v": "V", "ik": "IK"}
    assert PS.dsa_tensors(plain) == ["K", "V", "IK"]
    assert PS.dsa_tensors({**plain, "kvp": "KVP"}) == ["K", "V", "IK", "KVP"]
