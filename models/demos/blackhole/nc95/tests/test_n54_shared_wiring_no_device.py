# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 stage 2's model wiring: NC95Device on one shared pool (paged_shared_blocks), its hand-out
hooks (kv_grow before every host-position pass and before every decoder step, kv_finish at reset / release, fresh
blocks under a host restore), the lane limit, and packed-slot moves. The device pools are a host fake."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tt import paged as P
from models.demos.blackhole.nc95.tt import paged_pool as S

BS = 64


class _Pools:
    """paged.Pools' host side: the pool, a TableMirror whose uploads are recorded, views"""

    def __init__(self, mesh, nstates, hd2, ihd, pool, lane_rows):
        self.pool, self.args, self.uploads = pool, (nstates, hd2, ihd, lane_rows), []
        self.width = P.table_width(-(-lane_rows // pool.bs))
        self.mirror = S.TableMirror(self.width, self.uploads.append)

    def sync(self):
        return self.mirror.flush(self.pool)

    def view(self, lane):
        return P.PageView(None, lane, self.pool.bs, self.args[3], self.width, self.pool)


class _L:
    hd, ihd = 256, 128


def device(monkeypatch, blocks=12, lanes=2, max_ctx=512):
    from models.demos.blackhole.nc95.tt import model as M

    monkeypatch.setattr(P, "Pools", _Pools)
    m = M.NC95Device.__new__(M.NC95Device)
    m.max_ctx, m.lanes, m.mesh, m.mtp = max_ctx, lanes, None, {"dsa": _L()}
    m.layers = {1: {"kind": "dsa", "mixer": _L()}}  # (no GDP layer: reset_state touches only the pool)
    m._pools = None
    monkeypatch.setattr(M.NC95Device, "paged_bs", BS)
    monkeypatch.setattr(M.NC95Device, "paged_shared_blocks", blocks)
    return m


def states(m, n=2):
    return [{"lane": m._paged_lane(None).lane, "pos": 0, "layers": {}} for _ in range(n)]


def test_states_hold_a_table_row_and_no_blocks_until_a_pass(monkeypatch):
    m = device(monkeypatch)
    a, b = states(m)
    pool = m._pools.pool
    assert isinstance(pool, S.SharedBlockPool) and pool.nblocks == 13 and pool.lane_rows == 512
    assert (a["lane"], b["lane"]) == (0, 1) and pool.lanes == {} and len(pool.free) == 12
    with pytest.raises(ValueError, match="every one of the 2 lanes"):
        m._paged_lane(None)
    m.kv_grow(a, 100)  # a pass at rows < 100: the lane's stream starts cold
    assert len(pool.lanes[0]) == 2 and len(m._pools.uploads) == 1
    m.kv_grow(a, 120)  # covered: no change, no upload
    assert len(m._pools.uploads) == 1
    m.kv_grow(b, 1)
    m.kv_grow(a, 200)
    assert len(pool.lanes[0]) == 4 and len(pool.lanes[1]) == 1 and len(m._pools.uploads) == 3
    assert set(pool.lanes[0]).isdisjoint(pool.lanes[1])
    m.reset_state(a)  # a new sequence on the lane: its blocks go back
    assert 0 not in pool.lanes and m._pools.mirror.rows[0] == [P.NULL] * m._pools.width
    m.release_state(b)
    assert pool.lanes == {} and len(pool.free) == 12
    assert m._paged_lane(None).lane == 1
    pool.check()


def test_more_lanes_than_enabled_are_refused(monkeypatch):
    # N54 S3b: 4 lanes enabled (packed lanes); one more is refused
    m = device(monkeypatch, lanes=5)
    with pytest.raises(ValueError, match="5 lanes on one shared pool"):
        m._paged_lane(None)


@pytest.mark.parametrize("lanes", [3, 4])
def test_three_and_four_lanes_open_one_shared_pool(monkeypatch, lanes):
    m = device(monkeypatch, lanes=lanes)
    views = [m._paged_lane(None) for _ in range(lanes)]
    assert [v.lane for v in views] == list(range(lanes)) and m._pools.pool.max_lanes == lanes


def test_s1_and_flat_states_ignore_the_hooks(monkeypatch):
    from models.demos.blackhole.nc95.tt import model as M

    m = device(monkeypatch)
    monkeypatch.setattr(M.NC95Device, "paged_shared_blocks", None)
    st = {"lane": 0, "pos": 0, "layers": {}}
    m.kv_grow(st, 10_000)  # no pool at all: nothing happens
    assert m.kv_finish(st) is None and m._pools is None


def test_copies_on_write_are_not_built_for_the_cards_yet(monkeypatch):
    m = device(monkeypatch)
    a, b = states(m)
    m.kv_grow(a, 100)
    pt = m.kv_finish(a, 100)
    m._pools.pool.admit(0, (pt, 70))  # another holder covers rows past 70 in its block: a copy
    with pytest.raises(NotImplementedError, match="copy_blocks"):
        m.kv_grow(a, 100)


class _Stop(Exception):
    pass


def _recorder():
    calls = []

    def kv_grow(st, end):
        calls.append((st["lane"], end))

    return calls, kv_grow


def test_every_decoder_step_grows_its_lanes_before_any_work(monkeypatch):
    from models.demos.blackhole.nc95.tt import decode as D
    from models.demos.blackhole.nc95.tt import gdp
    from models.demos.blackhole.nc95.tt import lanes as LN

    calls, kv_grow = _recorder()
    m = SimpleNamespace(kv_grow=kv_grow)
    monkeypatch.setattr(gdp, "settle", lambda *a, **k: (_ for _ in ()).throw(_Stop()))
    monkeypatch.setattr(D, "gdp_states", lambda m, st: [])
    st0, st1 = {"lane": 0}, {"lane": 1}
    k = 2
    cases = []
    d = D.Decoder.__new__(D.Decoder)
    d.m, d.st = m, st0
    cases.append((lambda: d.step([5], 40), [(0, 41)]))
    sd = D.SpecDecoder.__new__(D.SpecDecoder)
    sd.m, sd.st, sd.k, sd.gdp, sd.fold, sd.ctl = m, st0, k, [], False, None
    cases.append((lambda: sd.step(5, [6, 7], 40), [(0, 40 + 2 * k)]))
    ld = LN.LaneDecoder.__new__(LN.LaneDecoder)
    ld.m, ld.states = m, [st0, st1]
    cases.append((lambda: ld.step([5, 6], [40, 90]), [(0, 41), (1, 91)]))
    ls = LN.LaneSpecDecoder.__new__(LN.LaneSpecDecoder)
    ls.m, ls.states, ls.k, ls.gdp, ls.fold, ls.ctl = m, [st0, st1], k, [[], []], False, None
    cases.append((lambda: ls.step([5, 6], [[1, 2], [3, 4]], [40, 90]), [(0, 40 + 2 * k), (1, 90 + 2 * k)]))
    for run, want in cases:
        calls.clear()
        with pytest.raises(_Stop):
            run()
        assert calls == want
    # start(): the chain rows P..P+k-2 after a prefill
    calls.clear()

    def stop_forget(_):
        raise _Stop()

    sd.ctl, sd.sctl = object(), SimpleNamespace(forget=stop_forget)
    with pytest.raises(_Stop):
        sd.start(None, 100)
    assert calls == [(0, 100 + k)]


def test_host_position_passes_grow_before_the_forward(monkeypatch):
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.dsa import PrefillPos

    calls, kv_grow = _recorder()
    m = M.NC95Device.__new__(M.NC95Device)
    monkeypatch.setattr(M.NC95Device, "paged_shared_blocks", 4)

    def grow(st, end):
        kv_grow(st, end)
        raise _Stop()

    m.kv_grow = grow
    x = SimpleNamespace(shape=(1, 1, 256, 8))
    st = {"lane": 1}
    m.ops, m.mtp = None, None
    for fn in (lambda pos: m.forward_x(x, st, pos), lambda pos: m.warm_forward(x, st, pos),
               lambda pos: m.mtp_x(x, None, st, pos)):
        calls.clear()
        with pytest.raises(_Stop):
            fn(PrefillPos(512, 200, 8192))
        assert calls == [(1, 512 + 256)]
    calls.clear()
    with pytest.raises(Exception) as e:  # a device position (traced decode rows): the step hook covered it
        m.forward_x(x, st, SimpleNamespace())
    assert not isinstance(e.value, _Stop) and calls == []


def test_a_host_restore_takes_fresh_blocks_for_its_rows(monkeypatch):
    from models.demos.blackhole.nc95.tt import prefix_cache as PC

    log = []
    m = SimpleNamespace(paged_shared_blocks=8, kv_finish=lambda st: log.append(("finish", st["lane"])),
                        kv_grow=lambda st, end: log.append(("grow", st["lane"], end)))
    monkeypatch.setattr(PC, "dsa_states", lambda m, st: [st])
    T = SimpleNamespace(restore_kv=lambda image, sts: log.append(("restore", image.rows)))
    ops = PC.DeviceOps(m, [{"lane": 0}, {"lane": 1}], 64, transfers=T)
    ops.restore_kv(1, SimpleNamespace(rows=300))
    assert log == [("finish", 1), ("grow", 1, 300), ("restore", 300)]


def test_packed_slot_move_keeps_the_blocks_and_flushes_once():
    pool = S.SharedBlockPool(20, BS, 1024, lanes=S.MAX_LANES)
    uploads = []
    mirror = S.TableMirror(16, uploads.append)
    for lane, rows in ((0, 100), (1, 200), (2, 70)):
        pool.admit(lane)
        pool.ensure(lane, rows)
    mirror.flush(pool)
    ids2 = list(pool.lanes[2])
    pool.finish(1)  # slot 1 leaves; the last live slot (2) moves into its place
    pool.move(2, 1)
    assert pool.lanes[1] == ids2 and 2 not in pool.lanes
    assert mirror.flush(pool) and len(uploads) == 2  # one upload, no "moved" refusal (new generations)
    assert mirror.rows[1][: len(ids2)] == ids2 and mirror.rows[2] == [P.NULL] * 16
    with pytest.raises(S.PoolError, match="move of lane 0 to 1"):
        pool.move(0, 1)
    pool.check()
