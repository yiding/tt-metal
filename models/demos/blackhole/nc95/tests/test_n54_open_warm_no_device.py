# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device check of the serving open (tt/serving.open_serving) on N54 S2's shared pool: the warm calls the DSA
layer, the drafter, keep_front and every decoder at host positions deep into the context; every row a pass or step
touches must have a block (dsa.py's `pv.pool.row(lane, kv_end - 1)`, the IndexError of S2's first card open), also
when the pool holds fewer rows than lanes x max_ctx, and the pool must be empty and in its initial order (free list,
counters, table) when serving starts. The device is NC95Device over the host pool fake of
test_n54_shared_wiring_no_device; every layer / decoder is a fake that grows as the real one and checks coverage.

Residency is on (N52: NC95_TRACE_RESIDENT=1, as the target configuration serves): the mesh is tests/n54_fake_residency's
fake (block tables, a trace region, captures), so the open's record step runs; the fake decoders capture a unit on its
second run while residency is active, as the real capture sites do. With NC95_DSA_RT_WIDTH 2 and a context above the
DSA top-k (one key class) the record step drives every decoder at its deepest position: T1 (12-25) found it asked the
pool for a row past the lane (record_resident outside warm_blocks, at smax - R); with 4 lanes on a pool of 2 x lane
rows it would also run the pool dry."""

import copy
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tests import n54_fake_residency as FR
from models.demos.blackhole.nc95.tests import test_n54_shared_wiring_no_device as W
from models.demos.blackhole.nc95.tt import paged as P
from models.demos.blackhole.nc95.tt import paged_pool as S
from models.demos.blackhole.nc95.tt.decode import Decoder as REAL_DECODER
from models.demos.blackhole.nc95.tt.decode import SpecDecoder as REAL_SPEC
from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder as REAL_LANES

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

    def __init__(self, cover, key, max_ctx=MAX_CTX):
        self.cover, self.key, self.max_ctx = cover, key, max_ctx

    def smax(self, s):
        return self.max_ctx

    def __call__(self, x, s, pos, masks, parts=None):
        self.cover(s["st"], int(pos) + int(x.shape[-2]), self.key)
        return None

    def select_programs(self, s, pos, T):
        return ((self.key, int(pos), T),)


def _model(monkeypatch, blocks, lanes=2, max_ctx=MAX_CTX, rt_width=0):
    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import serving as SV

    m = W.device(monkeypatch, blocks=blocks, lanes=lanes, max_ctx=max_ctx)
    cover = Cover(m)
    m.layers = {1: {"kind": "dsa", "mixer": Layer(cover, "dsa", max_ctx)}}
    m.mtp = {"dsa": Layer(cover, "mtp_dsa", max_ctx)}
    m.mesh = FR.install(monkeypatch)  # residency on, its reads on the fake mesh (module docstring)
    monkeypatch.setattr(DSA, "RT_WIDTH", rt_width)
    monkeypatch.setattr(DSA, "SELECT", True)
    m.d = SimpleNamespace(dim=8)
    m.draft_head = "placed"  # no weights here (tests/test_draft_head_no_device.py)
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
    return m, cover


def _states(m):
    out = []
    for st in W.states(m, m.lanes):
        pv = m._pools.view(st["lane"])
        st["layers"] = {1: {"pv": pv, "ik": SimpleNamespace(padded_shape=(1, 1, 32, 128))}}
        st["mtp"] = {"pv": pv, "ik": SimpleNamespace(padded_shape=(1, 1, 32, 128))}
        for s in (st["layers"][1], st["mtp"]):
            s["st"] = st
        out.append(st)
    return out


def spec_decoder(m, cover, st, runs, k=2):
    """a SpecDecoder fake: start / step grow as decode.py's and capture as its _exec sites under residency"""
    ahead = S.spec_rows_ahead(k)
    d = object.__new__(REAL_SPEC)
    d.smax, d.R, d.k, d.dev, d.use_trace, d.traces = m.max_ctx, k + 1, k, True, True, {}

    def start(g0, p):
        m.kv_grow(st, int(p) + k)
        cover(st, int(p) + k, "start")
        runs(d, "chain_h")
        return [0] * k

    def step(tok, drafts, p, params=None):
        m.kv_grow(st, int(p) + ahead)  # (decode.py:665: at the deepest bucket past lane_rows by k - 1)
        cover(st, min(int(p) + ahead, m.max_ctx), "spec_step")
        if params is not None:
            runs(d, "step_s")
        return None, drafts

    d.start, d.step = start, step
    return d


def lanes_decoder(m, cover, sts, runs, k=2):
    """a LaneSpecDecoder fake on states `sts` (lanes 0..n-1)"""
    ahead = S.spec_rows_ahead(k)
    d = object.__new__(REAL_LANES)
    d.smax, d.R, d.k, d.B, d.dev, d.use_trace, d.traces = m.max_ctx, k + 1, k, len(sts), True, True, {}

    def lstep(toks, drafts, ps, params=None):
        for st, p in zip(sts, ps):
            m.kv_grow(st, int(p) + ahead)
            cover(st, min(int(p) + ahead, m.max_ctx), "lanes_step")
        if params is not None:
            runs(d, ("step_s", len(sts)))
        return None, drafts

    d.step = lstep
    return d


def _decoders(m, cover, sts):
    """the backend's decoders (one SpecDecoder per lane + the LaneSpecDecoder), steps growing as decode.py / lanes.py"""
    runs = FR.UnitRuns(m)
    return [spec_decoder(m, cover, st, runs) for st in sts] + [lanes_decoder(m, cover, sts, runs)]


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


# ------------------------------------------------------------------------------- N52's record at open on the shared pool
DEEP = 4096  # above the DSA top-k (2048): with NC95_DSA_RT_WIDTH=2 one key class per decoder, recorded at the open


def _pool_ok(m, pool):
    assert pool.lanes == {} and pool.points == {} and pool.free == list(range(1, pool.nblocks)) and not pool.dirty
    assert all(b == P.NULL for row in m._pools.mirror.rows for b in row) and not m._kv_warm
    pool.check()


@pytest.mark.parametrize("rt_width", [0, 2])
def test_the_record_at_open_stays_inside_each_lane(monkeypatch, rt_width):
    """2 lanes on a pool of 1.5 lanes: RT_WIDTH 2 records every SpecDecoder's chain_h + step_s and the lanes decoder's
    step_s at the deepest position without asking for a row past the lane (T1: 'lane 0 rows 262145 past its 262144');
    RT_WIDTH 0 skips the record (several key classes). The pool is as before the open either way."""
    from models.demos.blackhole.nc95.tt import serving as SV

    m, cover = _model(monkeypatch, 3 * DEEP // W.BS // 2, lanes=2, max_ctx=DEEP, rt_width=rt_width)
    sts = _states(m)
    info = _open(SV, m, cover, sts)
    rec = info["record"]
    if rt_width == 2:
        assert {k: len(v["keys"]) for k, v in rec.items()} == {"0:SpecDecoder": 2, "1:SpecDecoder": 2,
                                                               "2:LaneSpecDecoder": 1}
        assert info["record_trace_mb"] > 0
    else:
        assert all(v["keys"] == [] and "skipped" in v for v in rec.values()) and len(rec) == 3
    assert max(e for w, _, e in cover.seen) <= DEEP
    _pool_ok(m, m._pools.pool)


def test_four_lanes_record_the_packed_key_plan_on_a_pool_of_two_lanes(monkeypatch):
    """the S3b backend's open at 4 lanes (NC95DeviceBackend: one B=1 decoder per lane, lanes decoders of 2 / 3 / 4
    live lanes, N52's packed key plan: lane 0's step_s + chain_h, lanes 1-3's chain_h, each lanes decoder's step_s),
    residency on, RT_WIDTH 2, on a pool of 2 x lane rows: 8 keys recorded at the deepest position, no lane past its
    rows, the pool never dry, clean after; the swap programs warmed once"""
    from models.demos.blackhole.nc95.tools import nc95_vllm as NV
    from models.demos.blackhole.nc95.tt import decode as Dc
    from models.demos.blackhole.nc95.tt import lanes as LN
    from models.demos.blackhole.nc95.tt.fused import samp_ctl

    m, cover = _model(monkeypatch, 2 * DEEP // W.BS, lanes=4, max_ctx=DEEP, rt_width=2)
    sts = iter(_states(m))
    m.new_state = lambda mtp=True: next(sts)
    swaps = []
    m.swap_lane_states = lambda a, b, one_way=False: swaps.append((a["lane"], b["lane"], one_way)) or 1
    m.lane_tensors = lambda st: [None] * 82
    m.prefill_seg_info, m.tp, m.d.vocab = None, 2, 1024
    runs = FR.UnitRuns(m)

    def plain(m_, st):
        d = object.__new__(REAL_DECODER)
        d.smax, d.rows, d.samp, d.use_trace, d.traces = m.max_ctx, 1, None, True, {}

        def step(toks, p, params=None):
            m.kv_grow(st, int(p) + len(toks))
            cover(st, int(p) + len(toks), "plain_step")
            return [0]

        d.step = step
        return d

    monkeypatch.setattr(Dc, "SpecDecoder", lambda m_, st, depth=2, laws=None, lane=0, **k: spec_decoder(m, cover, st, runs))
    monkeypatch.setattr(Dc, "Decoder", plain)
    monkeypatch.setattr(LN, "LaneSpecDecoder", lambda m_, states, depth=2, laws=None, **k: lanes_decoder(m, cover, states, runs))
    monkeypatch.setattr(samp_ctl, "SharedLaws", lambda *a, **k: SimpleNamespace(drop=lambda lane: None))
    # the prefix cache on, as the server opens: the cache object attached and m.kv_idle_release set where the backend
    # sets it (after the open). STUBBED: the cache's device programs at the open, i.e. the row-range staging pair
    # (open_kv_staging) and the overshoot rollback warm (warm_rollback); they need device fakes this harness lacks and
    # T1 covers them on the cards. The stubs record that they ran once and that no idle-release hook was attached yet.
    from models.demos.blackhole.nc95.tt import prefix_cache as PC
    from models.demos.blackhole.nc95.tt import serving as SV

    monkeypatch.delenv(NV.PREFIX_CACHE_ENV, raising=False)
    stubbed = []
    monkeypatch.setattr(SV, "open_kv_staging",
                        lambda m_, states: stubbed.append(("staging", m_.kv_idle_release)) or {"stub": True})
    monkeypatch.setattr(SV, "warm_rollback",
                        lambda m_, states: stubbed.append(("rollback", m_.kv_idle_release)) or 0)
    m.kv_idle_release = None
    be = NV.NC95DeviceBackend(m, 4, 2, True, seg=SEG)
    assert be.cache_mode == "on" and isinstance(be.cache, PC.PrefixCache) and len(be.cache.lanes) == 4
    assert m.kv_idle_release == be._release_idle
    assert stubbed == [("staging", None), ("rollback", None)], stubbed
    info = be.serving
    assert info["kv_staging"] == {"stub": True} and info["rollback_warm"] == 0
    rec = info["record"]
    assert be.packed and sorted(be.multi_n) == [2, 3, 4]
    assert {k: len(v["keys"]) for k, v in rec.items()} == {
        "0:SpecDecoder": 2, "1:SpecDecoder:chain": 1, "2:SpecDecoder:chain": 1, "3:SpecDecoder:chain": 1,
        "4:LaneSpecDecoder": 1, "5:LaneSpecDecoder": 1, "6:LaneSpecDecoder": 1}, rec
    assert sum(len(v["keys"]) for v in rec.values()) == 8 and not any("skipped" in v for v in rec.values())
    assert info["swap_warm"]["copies"] == 2 and swaps == [(0, 1, False), (0, 1, True)]
    assert max(e for w, _, e in cover.seen) <= DEEP and m._pools.pool.stats.get("dry", 0) == 0
    _pool_ok(m, m._pools.pool)
