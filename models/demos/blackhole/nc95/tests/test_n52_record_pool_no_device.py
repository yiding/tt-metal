# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device check of N52's record at open (serving.record_resident, NC95_TRACE_RESIDENT=1) on N54 S2's shared pool,
at the target shapes: 4 lanes x 262,144 rows on a 524,288-row pool and 2 lanes x 131,072 on 131,072 rows (T1, 12-25:
"PoolError: nc95 paged: lane 0 rows 262145 past its 262144" from open_serving -> record_resident -> SpecDecoder.step ->
kv_grow). Two faults, both covered here:

1. position: the warm and the record stepped a speculative decoder at p = Sp - R, but a step writes
   spec_rows_ahead(k) = max(k + 1, 2k) rows past p (k = 2: 4 > R = 3): one row past the lane at Sp = smax;
2. hand-out: the record ran outside warm_blocks, so each lane at its deepest class took a full lane of real blocks
   until the reset: 4 lanes x 262,144 on 524,288 rows run dry at the third lane.

The model is NC95Device over the real SharedBlockPool (the host pool of test_n54_shared_wiring_no_device, rows per
block 2048 as served); layers and decoders are fakes that grow and read rows as the real ones do (decode.py / lanes.py)
and fail on a row with no block or past the lane, also during the warm (every lane then maps one lane of blocks)."""

import copy
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tests import test_n54_shared_wiring_no_device as W
from models.demos.blackhole.nc95.tt import paged as P
from models.demos.blackhole.nc95.tt import paged_pool as S

BS, SEG, K = 2048, 8192, 2


class Cover:
    """every (what, lane, end) a fake touched; a row with no block or past the lane fails as the real paths do"""

    def __init__(self, m):
        self.m, self.seen = m, []

    def __call__(self, st, end, what):
        lane, pool = st["lane"], self.m._pools.pool
        assert int(end) <= pool.lane_rows, (what, lane, end, pool.lane_rows)  # (a row past the table's width)
        pool.row(lane, int(end) - 1)
        assert pool.covers(lane, 0, int(end)), (what, lane, end)
        self.seen.append((what, lane, int(end)))


class Layer:
    hd, ihd, topk = 256, 128, 256

    def __init__(self, cover, key, smax):
        self.cover, self.key, self._smax = cover, key, smax

    def smax(self, s):
        return self._smax

    def __call__(self, x, s, pos, masks, parts=None):
        self.cover(s["st"], int(pos) + int(x.shape[-2]), self.key)

    def project(self, x):  # (warm_dsa_widths' targeted widths: projections once, then the select per width)
        self._rows = int(x.shape[-2])
        return (None,) * 6

    def select_programs(self, s, pos, T):  # no two alike: nothing is left out
        return ((self.key, int(pos), T),)

    def prefill_select(self, q, qi, wts, s, pos, blocks=None, warm_rb=None):
        self.cover(s["st"], int(pos) + self._rows, self.key + "_select")


class FakeRS:
    """residency.state(m).stats["captures"]: the fake decoders count their captures here"""

    def __init__(self):
        self.stats = {"captures": 0}


def _model(monkeypatch, lanes, max_ctx, pool_rows, rt_width):
    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import serving as SV

    monkeypatch.setattr(S, "ENABLED_LANES", max(S.ENABLED_LANES, lanes))  # (4 lanes: N54 S3's target; 2 before it)
    m = W.device(monkeypatch, blocks=pool_rows // BS, lanes=lanes, max_ctx=max_ctx)
    monkeypatch.setattr(M.NC95Device, "paged_bs", BS)
    cover = Cover(m)
    m.layers = {1: {"kind": "dsa", "mixer": Layer(cover, "dsa", max_ctx)}}
    m.mtp = {"dsa": Layer(cover, "mtp_dsa", max_ctx)}
    m.mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda b: None)
    m.d = SimpleNamespace(dim=8)
    m.draft_head = "placed"  # no weights here (tests/test_draft_head_no_device.py)
    m.masks, m.emb_dev, m.mask_table, m.vocab_ar, m.serving = {}, None, None, None, None
    for name in ("release_traces", "samp_host", "head_top1", "sample_first"):
        setattr(m, name, lambda *a, **k: None)
    m.row_mask = lambda *a, **k: "mask"
    m.make_constants = lambda: {}
    m.pass_pos = lambda a, n, F, seg: a
    m.embed = lambda toks: SimpleNamespace(shape=(1, 1, len(toks), 8))

    def fwd(x, st, pos, own_x=False):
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
    monkeypatch.setattr(SV, "prefill_margin", lambda *a, **k: None)
    monkeypatch.setattr(SV.R, "dram_view", lambda mesh: {"free_gb": 1.0, "largest_free_gb": 1.0})
    monkeypatch.setattr(SV.R, "card_tensors", lambda *a, **k: None)
    from models.demos.blackhole.nc95.tt.fused import kv_write, row_pick

    monkeypatch.setattr(row_pick, "run", lambda h, n: h)

    def keep_front(x, cache, pos, front, pv=None):
        if pv is not None:
            cover({"lane": pv.lane}, int(pos) + front, "keep_front")

    monkeypatch.setattr(kv_write, "keep_front", keep_front)
    monkeypatch.setattr(M, "prefill_need_mb", lambda seg, max_ctx=0: 1.0)
    # residency on (the open records), the device side of residency faked
    rs = FakeRS()
    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(RS, "state", lambda m: rs)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (0.0, 0.0))
    monkeypatch.setattr(RS, "table_offset", lambda mesh: 0)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: {})
    monkeypatch.setattr(D, "SELECT", 2)
    monkeypatch.setattr(D, "RT_WIDTH", rt_width)
    monkeypatch.setattr(SV, "PREFILL_SELECT", 2)
    return m, cover, rs


def _states(m, n):
    out = []
    for st in W.states(m, n):
        pv = m._pools.view(st["lane"])
        st["layers"] = {1: {"pv": pv, "ik": SimpleNamespace(padded_shape=(1, 1, 32, 128))}}
        st["mtp"] = {"pv": pv, "ik": SimpleNamespace(padded_shape=(1, 1, 32, 128))}
        for s in (st["layers"][1], st["mtp"]):
            s["st"] = st
        out.append(st)
    return out


def _decoders(m, cover, rs, sts, smax):
    """one SpecDecoder per lane + the LaneSpecDecoder; start / step grow and read the rows decode.py / lanes.py do
    (start: P + k; step: p + spec_rows_ahead(k)), the trace key step_bucket(p + R), a capture on a key's second run
    while the open records (m.serving set), as the _exec sites do"""
    from models.demos.blackhole.nc95.tt.decode import SpecDecoder, step_bucket
    from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

    ahead = S.spec_rows_ahead(K)

    def run(d, key):
        n = d.runs[key] = d.runs.get(key, 0) + 1
        if m.serving is not None and n >= 2 and key not in d.traces:
            d.traces[key] = True
            rs.stats["captures"] += 1

    out = []
    for st in sts:
        d = object.__new__(SpecDecoder)
        d.smax, d.R, d.k, d.dev, d.use_trace, d.traces, d.runs, d.keys = smax, K + 1, K, True, True, {}, {}, []

        def start(g0, p, st=st, d=d):
            m.kv_grow(st, int(p) + K)
            cover(st, int(p) + K, "start")
            run(d, ("chain_h", step_bucket(int(p) + d.R, smax)))
            return [0] * K

        def step(tok, drafts, p, params=None, st=st, d=d):
            m.kv_grow(st, int(p) + ahead)
            cover(st, int(p) + ahead, "spec_step")
            key = ("step_s", step_bucket(int(p) + d.R, smax))
            d.keys.append(key)
            run(d, key)
            return None, drafts

        d.start, d.step = start, step
        out.append(d)
    d = object.__new__(LaneSpecDecoder)
    d.smax, d.R, d.k, d.B, d.dev, d.use_trace, d.traces, d.runs, d.keys = smax, K + 1, K, len(sts), True, True, {}, {}, []

    def lstep(toks, drafts, ps, params=None, d=d):
        for st, p in zip(sts, ps):
            m.kv_grow(st, int(p) + ahead)
            cover(st, int(p) + ahead, "lanes_step")
        key = ("step_s", tuple(step_bucket(int(p) + d.R, smax) for p in ps))
        d.keys.append(key)
        run(d, key)
        return None, drafts

    d.step = lstep
    out.append(d)
    return out


# T1's target shape (4 lanes x 262,144 on 524,288 rows) and r3b's kind (2 lanes x 131,072 on 131,072 rows)
SHAPES = [(4, 262144, 524288), (2, 131072, 131072)]


@pytest.mark.parametrize("rt_width", [2, 0])
@pytest.mark.parametrize("lanes,max_ctx,pool_rows", SHAPES)
def test_open_records_inside_each_lane_and_leaves_the_pool_clean(monkeypatch, lanes, max_ctx, pool_rows, rt_width):
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.decode import step_bucket

    m, cover, rs = _model(monkeypatch, lanes, max_ctx, pool_rows, rt_width)
    sts = _states(m, lanes)
    pool = m._pools.pool
    assert pool.lane_rows == max_ctx and (pool.nblocks - 1) * BS == pool_rows < lanes * max_ctx + 1
    before = {k: copy.deepcopy(v) for k, v in vars(pool).items() if not callable(v)}
    decs = _decoders(m, cover, rs, sts, max_ctx)
    info = SV.open_serving(m, sts, decs, seg=SEG, sampled=True, forbid=True)

    deepest = max(e for w, _, e in cover.seen if w in ("spec_step", "lanes_step"))
    assert deepest == max_ctx  # the deepest class's step ends at the lane's last row, not past it
    rec = info["record"]
    if rt_width == 2:  # one key class: every spec decoder records its step (and chain) at open
        assert len(rec) == lanes + 1 and all(v["keys"] and v["captures"] >= 1 for v in rec.values()), rec
        assert rs.stats["captures"] == 2 * lanes + 1  # step_s + chain_h per lane, step_s for all lanes
        assert info["record_blocks"]["lanes"] == list(range(lanes))  # recorded on the warm's one block set
        assert {e for w, _, e in cover.seen if w == "lanes_step"} == {max_ctx}
    else:  # several classes: nothing recorded; the warm's position per class keeps the old key class (Sp - R)
        assert all(v.get("skipped") for v in rec.values()) and rs.stats["captures"] == 0
        classes = SV.buckets(max_ctx, K + 1)
        assert len(classes) > 1
        for d in decs:
            got = {k[1] if isinstance(k[1], int) else k[1][0] for k in d.keys}
            assert got == set(classes) == {step_bucket(Sp, max_ctx) for Sp in classes}, (got, classes)
    # the pool as before the open: no lane, the initial free order, its counters, an all-null table
    assert pool.lanes == {} and pool.points == {} and pool.free == list(range(1, pool.nblocks))
    after = {k: v for k, v in vars(pool).items() if not callable(v)}
    assert {k: v for k, v in after.items() if k != "dirty"} == {k: v for k, v in before.items() if k != "dirty"}
    assert not pool.dirty and not m._kv_warm
    assert all(b == P.NULL for row in m._pools.mirror.rows for b in row)
    pool.check()
    for st in sts:  # serving then fills every lane to its whole context on this pool (lanes x max_ctx >= pool: in turn)
        m.kv_grow(st, max_ctx)
        m.reset_state(st)
    pool.check()


@pytest.mark.parametrize("rt_width", [0, 1, 2])
@pytest.mark.parametrize("smax", [262144, 131072, 98304, 4096, 2048])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_spec_warm_pos_keeps_every_class_and_ends_inside_it(monkeypatch, smax, k, rt_width):
    """spec_warm_pos(d, Sp): the step's rows end at Sp (inside the lane at smax) and the key class is the old warm's
    (Sp - R) for every bucket, in every RT_WIDTH mode"""
    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.decode import step_bucket

    monkeypatch.setattr(D, "SELECT", 2)
    monkeypatch.setattr(D, "RT_WIDTH", rt_width)
    d = SimpleNamespace(smax=smax, R=k + 1, k=k)
    for Sp in SV.buckets(smax, d.R):
        p = SV.spec_warm_pos(d, Sp)
        assert p + S.spec_rows_ahead(k) <= Sp <= smax
        assert step_bucket(p + d.R, smax) == step_bucket(Sp - d.R + d.R, smax)
