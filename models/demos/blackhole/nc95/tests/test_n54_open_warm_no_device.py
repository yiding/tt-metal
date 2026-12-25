# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device check of the serving open (tt/serving.open_serving) on N54 S2's shared pool: the warm calls the DSA
layer, the drafter, keep_front and every decoder at host positions deep into the context; every row a pass or step
touches must have a block (dsa.py's `pv.pool.row(lane, kv_end - 1)`, the IndexError of S2's first card open), also
when the pool holds fewer rows than lanes x max_ctx, and the pool must be empty and in its initial order (free list,
counters, table) when serving starts. The device is NC95Device over the host pool fake of
test_n54_shared_wiring_no_device; every layer / decoder is a fake that grows as the real one and checks coverage."""

import copy
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tests import test_n54_shared_wiring_no_device as W
from models.demos.blackhole.nc95.tt import paged as P
from models.demos.blackhole.nc95.tt import paged_pool as S

MAX_CTX, SEG, TOPK = 512, 256, 256


class Cover:
    """records every (lane, end) a fake touched and fails on a row with no block, as the real paths do"""

    def __init__(self, m):
        self.m, self.seen = m, []

    def __call__(self, st, end, what):
        lane = st["lane"]
        pool = self.m._pools.pool
        pool.row(lane, int(end) - 1)  # dsa.py:479 (IndexError on S2 before the fix)
        assert pool.covers(lane, 0, int(end)), (what, lane, end)
        self.seen.append((what, lane, int(end)))


class Layer:
    """the DSA layer (and the drafter's): grows nothing itself (the warm calls it directly), reads its rows"""

    hd, ihd, topk = 256, 128, TOPK

    def __init__(self, cover, key):
        self.cover, self.key = cover, key

    def smax(self, s):
        return MAX_CTX

    def __call__(self, x, s, pos, masks, parts=None):
        self.cover(s["st"], int(pos) + int(x.shape[-2]), self.key)
        return None


def _model(monkeypatch, blocks):
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import serving as SV

    m = W.device(monkeypatch, blocks=blocks, lanes=2, max_ctx=MAX_CTX)
    cover = Cover(m)
    m.layers = {1: {"kind": "dsa", "mixer": Layer(cover, "dsa")}}
    m.mtp = {"dsa": Layer(cover, "mtp_dsa")}
    m.mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda b: None)
    m.d = SimpleNamespace(dim=8)
    m.masks, m.emb_dev, m.mask_table, m.vocab_ar = {}, None, None, None
    for name in ("release_traces", "samp_host", "head_top1", "sample_first"):
        setattr(m, name, lambda *a, **k: None)
    m.row_mask = lambda *a, **k: "mask"
    m.make_constants = lambda: {}
    m.pass_pos = lambda a, n, F, seg: a
    m.embed = lambda toks: SimpleNamespace(shape=(1, 1, len(toks), 8))

    def fwd(x, st, pos, own_x=False):  # model.forward_x / warm_forward: kv_grow, then the blocks read the rows
        m.kv_grow(st, int(pos) + x.shape[-2])
        cover(st, int(pos) + x.shape[-2], "forward")
        return x

    def mtp_x(e, h, st, pos, own_e=False):
        m.kv_grow(st, int(pos) + e.shape[-2])
        cover(st, int(pos) + e.shape[-2], "mtp_x")
        return e

    m.forward_x = m.warm_forward = fwd
    m.mtp_x = mtp_x
    fake_ttnn = SimpleNamespace(deallocate=lambda *a, **k: None, synchronize_device=lambda *a: None,
                                from_torch=lambda t, **k: SimpleNamespace(shape=tuple(t.shape)),
                                bfloat16=None, TILE_LAYOUT=None, ReplicateTensorToMesh=lambda mesh: None)
    monkeypatch.setattr(SV, "ttnn", fake_ttnn)
    monkeypatch.setattr(SV, "snap", lambda mesh: {"entries": 0, "dram_bytes": 0, "l1_small_bytes": 0})
    monkeypatch.setattr(SV, "ring_record", lambda mesh: {})
    monkeypatch.setattr(SV.R, "dram_view", lambda mesh: {"free_gb": 1.0, "largest_free_gb": 1.0})
    monkeypatch.setattr(SV.R, "card_tensors", lambda *a, **k: None)
    from models.demos.blackhole.nc95.tt.fused import kv_write, row_pick

    monkeypatch.setattr(row_pick, "run", lambda h, n: h)

    def keep_front(x, cache, pos, front, pv=None):
        if pv is not None:
            cover({"lane": pv.lane}, int(pos) + front, "keep_front")

    monkeypatch.setattr(kv_write, "keep_front", keep_front)
    monkeypatch.setattr(M, "prefill_need_mb", lambda seg, max_ctx=0: 1.0)
    # the pool coverage of the warm is checked here; N52's record at open (NC95_TRACE_RESIDENT=1 at import: the suite's
    # switches-on run) reads the mesh's trace region and is checked by test_n52_residency_no_device
    from models.demos.blackhole.nc95.tt import residency as RS

    monkeypatch.setattr(RS, "RESIDENT", False)
    return m, cover


def _states(m):
    out = []
    for st in W.states(m):
        pv = m._pools.view(st["lane"])
        st["layers"] = {1: {"pv": pv, "ik": SimpleNamespace(padded_shape=(1, 1, 32, 128))}}
        st["mtp"] = {"pv": pv, "ik": SimpleNamespace(padded_shape=(1, 1, 32, 128))}
        for s in (st["layers"][1], st["mtp"]):
            s["st"] = st
        out.append(st)
    return out


def _decoders(m, cover, sts):
    """the backend's decoders (one SpecDecoder per lane + the LaneSpecDecoder), steps growing as decode.py / lanes.py"""
    from models.demos.blackhole.nc95.tt.decode import SpecDecoder
    from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

    k = 2
    ahead = S.spec_rows_ahead(k)
    out = []
    for st in sts:
        d = object.__new__(SpecDecoder)
        d.smax, d.R, d.k, d.dev, d.use_trace = MAX_CTX, k + 1, k, True, True

        def start(g0, p, st=st):
            m.kv_grow(st, int(p) + k)
            cover(st, int(p) + k, "start")
            return [0] * k

        def step(tok, drafts, p, params=None, st=st):
            m.kv_grow(st, int(p) + ahead)  # (decode.py:665: at the deepest bucket past lane_rows by k - 1)
            cover(st, min(int(p) + ahead, MAX_CTX), "spec_step")
            return None, drafts

        d.start, d.step = start, step
        out.append(d)
    d = object.__new__(LaneSpecDecoder)
    d.smax, d.R, d.k, d.B, d.dev, d.use_trace = MAX_CTX, k + 1, k, len(sts), True, True

    def lstep(toks, drafts, ps, params=None):
        for st, p in zip(sts, ps):
            m.kv_grow(st, int(p) + ahead)
            cover(st, min(int(p) + ahead, MAX_CTX), "lanes_step")
        return None, drafts

    d.step = lstep
    out.append(d)
    return out


@pytest.mark.parametrize("blocks", [10, 16])  # 640 rows < 2 lanes x 512 (the target's kind of pool); 1024 = both lanes
@pytest.mark.parametrize("select", [1, 2])
def test_open_warm_covers_every_pass_and_leaves_the_pool_clean(monkeypatch, blocks, select):
    from models.demos.blackhole.nc95.tt import serving as SV

    monkeypatch.setattr(SV, "PREFILL_SELECT", select)
    monkeypatch.setattr(SV, "CONTINUE", True)
    m, cover = _model(monkeypatch, blocks)
    sts = _states(m)
    pool = m._pools.pool
    before = {k: copy.deepcopy(v) for k, v in vars(pool).items() if not callable(v)}
    assert pool.width_blocks * pool.bs == MAX_CTX and (pool.nblocks - 1) * pool.bs >= MAX_CTX
    info = SV.open_serving(m, sts, _decoders(m, cover, sts), seg=SEG, sampled=True, forbid=True)
    kinds = {w for w, _, _ in cover.seen}
    assert {"forward", "mtp_x", "dsa", "mtp_dsa", "keep_front", "start", "spec_step", "lanes_step"} <= kinds, kinds
    deepest = max(e for w, _, e in cover.seen if w == "dsa")
    assert deepest > SEG if select == 1 else deepest >= SEG  # DSA combos past the forms' rows (SELECT=1: at depth)
    assert {lane for w, lane, _ in cover.seen if w == "lanes_step"} == {0, 1}
    assert max(e for w, _, e in cover.seen if w == "lanes_step") >= MAX_CTX - 32  # every lane at the deepest bucket
    # the pool as it was: no lane, the initial free order, its counters, an all-null table on the device
    assert pool.lanes == {} and pool.points == {} and pool.free == list(range(1, pool.nblocks))
    after = {k: v for k, v in vars(pool).items() if not callable(v)}
    assert {k: v for k, v in after.items() if k != "dirty"} == {k: v for k, v in before.items() if k != "dirty"}
    assert not pool.dirty  # (flushed: the device table matches)
    assert m._pools.mirror.rows == pool.table_rows(m._pools.width)
    assert all(b == P.NULL for row in m._pools.mirror.rows for b in row)
    pool.check()
    assert not m._kv_warm and info["warm_blocks"]["lanes"] == [0, 1]
    # serving then hands blocks out from the start of the free list as before the open
    m.kv_grow(sts[0], 100)
    assert pool.lanes[0] == [1, 2]


def _open(SV, m, cover, sts):
    return SV.open_serving(m, sts, _decoders(m, cover, sts), seg=SEG, sampled=True, forbid=True)


def test_a_second_open_on_used_states_releases_their_lanes(monkeypatch):
    """n23_bench: one open per arm on the same states (S2 s2b bench_b1: the second open refused lane 0's blocks).
    open_serving resets the states it opens, so their lanes' streams end at the warm's start: no point, no idle mark,
    nothing left on the pool"""
    from models.demos.blackhole.nc95.tt import serving as SV

    m, cover = _model(monkeypatch, 16)
    sts = _states(m)
    pool = m._pools.pool
    _open(SV, m, cover, sts)
    m.kv_grow(sts[0], 300)  # the first arm's prefill + steps
    m.kv_grow(sts[1], 40)
    m.kv_idle(sts[1])  # (an ended request: idle history)
    info = _open(SV, m, cover, sts)
    assert info["warm_blocks"]["released"] == [0, 1]
    assert pool.lanes == {} and pool.points == {} and pool.idle == {} and pool.base == {} and not pool.copies
    assert sorted(pool.free) == list(range(1, pool.nblocks)) and not m._kv_warm
    assert all(b == P.NULL for row in m._pools.mirror.rows for b in row)
    pool.check()
    m.kv_grow(sts[0], 100)  # serving goes on from the open's pool
    assert len(pool.lanes[0]) == 2


def test_a_second_open_refuses_history_it_cannot_reset(monkeypatch):
    from models.demos.blackhole.nc95.tt import serving as SV

    m, cover = _model(monkeypatch, 16)
    sts = _states(m)
    pool = m._pools.pool
    m.kv_grow(sts[0], 300)
    with pytest.raises(S.PoolError, match=r"only the opened states' lanes \[1\] may hold blocks"):
        _open(SV, m, cover, sts[1:])  # lane 0 is not being opened (reset): its rows stay someone's
    m.kv_idle_release = lambda lane: 0  # a prefix cache attached: its lane records would still name the rows
    with pytest.raises(S.PoolError, match="with a prefix cache attached"):
        _open(SV, m, cover, sts)
    m.kv_idle_release = None
    m.kv_finish(sts[0], 200)  # a pool point (history a prefix cache refers to)
    with pytest.raises(S.PoolError, match="points 1"):
        _open(SV, m, cover, sts)
    assert len(pool.points) == 1 and not m._kv_warm
