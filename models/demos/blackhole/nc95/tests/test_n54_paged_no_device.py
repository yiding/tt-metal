# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N54 host block pool (tt/paged.py): permuted, interleaved lane blocks, row mapping, runs
split at block ends (and merged across consecutive blocks), table rows, refusals. Imports no ttnn."""

import pytest

from models.demos.blackhole.nc95.tt import paged as P


def test_switch_defaults_off():
    import os

    assert P.PAGED == (os.environ.get("NC95_KV_PAGED") == "1")


def test_block_rows_power_of_two_multiple_of_32():
    for bs in (16, 96, 100):
        with pytest.raises(ValueError):
            P.BlockPool(5, bs)
    assert P.lbs_of(2048) == 11


def test_reversed_default_is_never_identity():
    pool = P.BlockPool(9, 64)
    ids = pool.assign(0, 256)
    assert ids == [8, 7, 6, 5]
    assert [pool.row(0, g) for g in (0, 63, 64, 255)] == [8 * 64, 8 * 64 + 63, 7 * 64, 5 * 64 + 63]


def test_seeded_lanes_interleave_and_never_hold_null():
    pool = P.BlockPool(17, 64, order=54)
    a, b = pool.assign(0, 512), pool.assign(1, 512)
    assert P.NULL not in a + b and len(set(a + b)) == 16
    assert a != sorted(a) and b != sorted(b)
    lo, hi = min(a + b), max(a + b)
    assert any(lo < x < hi for x in a) and any(lo < x < hi for x in b)


def test_rows_are_a_bijection_onto_the_lane_blocks():
    pool = P.BlockPool(17, 32, order=3)
    pool.assign(0, 256)
    pool.assign(1, 256)
    rows = [pool.row(l, g) for l in (0, 1) for g in range(256)]
    assert len(set(rows)) == 512
    assert all(r >= 32 for r in rows)  # never the null block


def test_runs_split_at_block_ends_and_merge_consecutive():
    pool = P.BlockPool(9, 64, order="ascending")
    pool.assign(0, 256)  # blocks 1, 2, 3, 4: consecutive -> one run
    assert pool.runs(0, 10, 200) == [(10, 64 + 10, 200)]
    pool = P.BlockPool(9, 64)  # reversed: 8, 7, 6, 5 -> a run per block
    pool.assign(0, 256)
    r = pool.runs(0, 60, 70)
    assert r == [(60, 8 * 64 + 60, 4), (64, 7 * 64, 64), (128, 6 * 64, 2)]
    assert sum(n for _, _, n in r) == 70


def test_runs_cover_every_row_once():
    pool = P.BlockPool(33, 32, order=7)
    pool.assign(0, 512)
    for g0, n in ((0, 512), (31, 2), (33, 400), (511, 1)):
        rows = [p + i for _, p, k in pool.runs(0, g0, n) for i in range(k)]
        assert rows == [pool.row(0, g) for g in range(g0, g0 + n)]


def test_table_rows_null_padded():
    pool = P.BlockPool(9, 64)
    pool.assign(1, 100)
    t = pool.table_rows(16)
    assert len(t) == P.TABLE_ROWS and all(len(r) == 16 for r in t)
    assert t[0] == [0] * 16 and t[1][:2] == [8, 7] and t[1][2:] == [0] * 14
    with pytest.raises(ValueError):
        pool.table_rows(1)


def test_assign_refusals():
    pool = P.BlockPool(5, 64)
    pool.assign(0, 128)
    with pytest.raises(ValueError):
        pool.assign(0, 64)
    with pytest.raises(ValueError):
        pool.assign(1, 3 * 64)


def test_table_width_rounds_to_16():
    assert P.table_width(1) == 16 and P.table_width(16) == 16 and P.table_width(17) == 32
    assert P.table_width(524288 // 2048) == 256


# ---------------------------------------------------------------------------------------- model-side wiring (no device)
class _PV:
    """a PageView stand-in over a host BlockPool"""

    def __init__(self, pool, lane, rows):
        self.pool, self.lane, self.rows = pool, lane, rows


def test_smax_of_a_paged_state_is_the_lane_rows():
    from models.demos.blackhole.nc95.tt.dsa import DSALayer

    pool = P.BlockPool(9, 64, order=3)
    pool.assign(1, 256)

    class _T:
        shape = (1, 1, 9 * 64, 128)

    assert DSALayer.smax({"ik": _T(), "pv": _PV(pool, 1, 256)}) == 256
    assert DSALayer.smax({"ik": _T()}) == 9 * 64


def test_prefix_store_runs_split_a_range_at_block_ends():
    from models.demos.blackhole.nc95.tt import prefix_store as PS

    pool = P.BlockPool(17, 32, order=11)
    pool.assign(0, 256)
    pool.assign(1, 256)
    s = {"pv": _PV(pool, 1, 256)}
    runs = PS.state_runs(s, 64, 128)  # a 128-row chunk over 4 blocks of 32
    assert sum(n for _, _, n in runs) == 128 and len(runs) >= 2
    assert [g for g, _, _ in runs][0] == 64
    for g, r, n in runs:
        assert all(pool.row(1, g + i) == r + i for i in range(n))  # each run consecutive in the pool
    assert PS.state_runs({"k": None}, 64, 128) == [(64, 64, 128)]  # flat: one run


def test_prefix_store_jobs_land_in_the_staging_slot_by_logical_offset():
    """every logical row of a chunk goes to staging row j * chunk + (g - lo), whatever the pool order"""
    from models.demos.blackhole.nc95.tt import prefix_store as PS

    pool = P.BlockPool(17, 32, order=5)
    pool.assign(0, 256)
    pool.assign(1, 256)
    states = [{"pv": _PV(pool, 1, 256)}, {"k": None}]
    lo, n, chunk = 128, 96, 128
    seen = {}
    for j, s in enumerate(states):
        for g, r, k in PS.state_runs(s, lo, n):
            for i in range(k):
                seen[(j, j * chunk + g - lo + i)] = r + i
    assert sorted(seen) == [(j, j * chunk + i) for j in range(2) for i in range(n)]
    assert all(seen[(0, i)] == pool.row(1, lo + i) for i in range(n))
    assert all(seen[(1, chunk + i)] == lo + i for i in range(n))


def test_lane_rows_gathers_the_logical_order():
    import torch

    from models.demos.blackhole.nc95.tt import prefix_store as PS

    pool = P.BlockPool(5, 32, order=2)
    pool.assign(0, 64)
    pool.assign(1, 64)
    x = torch.arange(5 * 32).view(1, 1, 5 * 32, 1)
    got = PS.lane_rows({"pv": _PV(pool, 0, 64)}, x)
    assert got.view(-1).tolist() == [pool.row(0, g) for g in range(64)]
    assert PS.lane_rows({}, x) is x


def test_keep_front_warm_takes_the_paged_form_for_the_pool(monkeypatch):
    """N54: a paged state's ik is warmed with its page view (the PAGED program), the flat widths as before"""
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.fused import kv_write

    calls = []
    monkeypatch.setattr(kv_write, "keep_front", lambda x, c, pos, front, **kw: calls.append((c.w, kw.get("pv"))))
    monkeypatch.setattr(SV.ttnn, "from_torch", lambda t, **kw: ("x", tuple(t.shape)))
    monkeypatch.setattr(SV.ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(SV.ttnn, "synchronize_device", lambda m: None)
    monkeypatch.setattr(SV.ttnn, "ReplicateTensorToMesh", lambda m: None)
    monkeypatch.setattr(SV, "CONTINUE", True)

    class _C:
        def __init__(self, w):
            self.w, self.padded_shape = w, (1, 1, 2048, w)

    class M_:
        mesh = None
        layers = {1: {"kind": "dsa", "mixer": object()}}

    pv = object()
    st = {"layers": {1: {"k": _C(256), "v": _C(256), "ik": _C(128), "kvp": _C(512), "pv": pv}},
          "mtp": {"k": _C(256), "v": _C(256), "ik": _C(128), "kvp": _C(512), "pv": pv}}
    assert SV.warm_keep_front(M_(), st, True) == [256, "128p"]
    assert calls == [(256, None), (128, pv)]


def test_paged_lanes_are_handed_out_once_and_given_back(monkeypatch):
    from models.demos.blackhole.nc95.tt import model as M

    made = []

    class _Pools:
        def __init__(self, mesh, nstates, hd2, ihd, pool, lane_rows):
            self.pool, self.args = pool, (nstates, hd2, ihd, lane_rows)
            self.syncs = 0
            made.append(self)

        def sync(self):
            self.syncs += 1

        def view(self, lane):
            return _PV(self.pool, lane, self.args[3])

    monkeypatch.setattr(P, "Pools", _Pools)

    class _L:
        hd, ihd = 256, 128

    m = M.NC95Device.__new__(M.NC95Device)
    m.max_ctx, m.lanes, m.mesh, m.mtp = 512, 2, None, {"dsa": _L()}
    m.layers = {0: {"kind": "gdp", "mixer": object()}, 1: {"kind": "dsa", "mixer": _L()}, 2: {"kind": "dsa", "mixer": _L()}}
    m._pools = None
    monkeypatch.setattr(M.NC95Device, "paged_bs", 64)
    monkeypatch.setattr(M.NC95Device, "paged_order", 9)
    a, b = m._paged_lane(None), m._paged_lane(None)
    assert (a.lane, b.lane) == (0, 1) and len(made) == 1
    assert made[0].args == (3, 512, 128, 512)  # two trunk DSA states + the drafter's
    assert made[0].pool.nblocks == 1 + 2 * (512 // 64)
    with pytest.raises(ValueError, match="every one of the 2 lanes"):
        m._paged_lane(None)
    m.release_state({"lane": 0})
    assert m._paged_lane(None).lane == 0
    assert set(made[0].pool.lanes) == {0, 1} and 0 not in made[0].pool.free


@pytest.mark.parametrize("paged", [False, True])
def test_flat_and_paged_states_carry_the_residency_buffer(monkeypatch, paged):
    """N52 x N54: with residency on, a state of either layout gets h_last_buf when it is made (before any capture)"""
    from models.demos.blackhole.nc95.tt import model as M

    class _L:
        def new_state(self, **kw):
            return kw

    m = M.NC95Device.__new__(M.NC95Device)
    gdp, dsa, mtp = _L(), _L(), _L()
    m.layers, m.mtp = {0: {"kind": "gdp", "mixer": gdp}, 1: {"kind": "dsa", "mixer": dsa}}, {"dsa": mtp}
    m.d, m.mesh, m._pools, m._dsa_slot = type("D", (), {"dim": 64}), None, "pools", {id(dsa): 0, id(mtp): 1}
    m._paged_lane = lambda lane: _PV(None, 1, 512)
    monkeypatch.setattr(P, "PAGED", paged)
    monkeypatch.setattr(M.ttnn, "allocate_tensor_on_device", lambda *a: "buf")
    for resident in (False, True):
        monkeypatch.setattr(M.RS, "RESIDENT", resident)
        st = m.new_state()
        assert st.get("h_last_buf") == ("buf" if resident else None) and ("lane" in st) == paged
        assert ("paged" in st["mtp"]) == paged and st["layers"][0] == {}
