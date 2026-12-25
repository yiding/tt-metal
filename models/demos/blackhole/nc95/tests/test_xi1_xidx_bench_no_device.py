# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""XI1: the experts_idx zone build (NC95_XIDX_ZONES) only adds the XIDX_ZONES define to the three kernels (off: the
build's arguments are unchanged), and tools/xi1_xidx_bench: the routing calls built from dump-shaped records (card
split, cached hit sets, miss weight 0) and the zone table (roles, warm call dropped, the "waiting for both inputs"
split of the B cores' h wait, the marker / pairing checks)."""

from __future__ import annotations

import csv
import json
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

import torch  # noqa: E402

from models.demos.blackhole.nc95.tools import xi1_xidx_bench as XB  # noqa: E402

# ------------------------------------------------------------------------------------------------ zone build


def _xidx_fakes(monkeypatch, got):
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI
    from models.demos.blackhole.nc95.tt.fused import resid

    class T_:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

        def device(self):
            return "mesh"

        def buffer_address(self):
            return sum(map(ord, self.name)) % 1000

        def tensor_topology(self):
            return None

        def update_tensor_topology(self, t):
            pass

    fp = XI.fp
    monkeypatch.setattr(fp, "allocate", lambda shape, dt, lay, mesh: T_("out", shape))
    monkeypatch.setattr(fp, "accessor_args", lambda t: [f"acc:{t.name}"])
    monkeypatch.setattr(fp, "reader_kernel", lambda src, crs, cta, rta, **kw: ("reader", src, cta, kw))
    monkeypatch.setattr(fp, "writer_kernel", lambda src, crs, cta, rta, defines=(): ("writer", src, cta, rta, defines))
    monkeypatch.setattr(fp, "compute_kernel", lambda src, crs, cta, rta, **kw: ("compute", src, cta, rta, kw))
    monkeypatch.setattr(fp, "cb_descriptor", lambda i, dt, pb, n, crs: (i, pb, n))
    monkeypatch.setattr(fp, "semaphore_descriptor", lambda i, crs: ("sem", i))
    monkeypatch.setattr(fp, "program_descriptor", lambda ks, cbs, sems=None: (ks, cbs, sems))
    monkeypatch.setattr(fp, "run_program", lambda io, desc: got.update(io=[t.name for t in io], desc=desc))
    monkeypatch.setattr(XI.ttnn, "CoreCoord", lambda x, y: SimpleNamespace(x=x, y=y))
    monkeypatch.setattr(XI.ttnn, "CoreRange", lambda a, b: (a.x, a.y))
    monkeypatch.setattr(XI.ttnn, "CoreRangeSet", lambda rs: tuple(rs))
    monkeypatch.setattr(resid, "cores_for", lambda mesh, n: [SimpleNamespace(x=i % 12, y=i // 12) for i in range(n)])
    monkeypatch.setattr(resid, "noc_coords",
                        lambda mesh: {(x, y): (x, y, 20 - x, 20 - y) for x in range(12) for y in range(12)})
    return XI, T_


@pytest.mark.parametrize("rows_out", [False, True])
@pytest.mark.parametrize("zones", [False, True])
def test_zone_build_only_adds_the_define(monkeypatch, zones, rows_out):
    got = {}
    XI, T_ = _xidx_fakes(monkeypatch, got)
    T = 6
    args = (T_("lat", (1, 1, T, 768)), T_("ids", (1, 1, 1, 10 * T)), T_("ws", (1, 1, 10 * T, 1)),
            T_("w1", (1, 4, 768, 4096)), T_("w2", (1, 4, 4096, 768)), 10, 16.0)
    monkeypatch.setattr(XI, "ZONES", False)
    monkeypatch.setattr(XI, "SWEEP", 0)
    monkeypatch.setattr(XI, "LAT_EARLY", 0)
    XI.run(*args, rows_out=rows_out)
    (r0, w0, c0), cbs0, sems0 = got["desc"]
    io0 = got["io"]
    monkeypatch.setattr(XI, "ZONES", zones)
    XI.run(*args, rows_out=rows_out)
    (r, w, c), cbs, sems = got["desc"]
    assert cbs == cbs0 and sems == sems0 and got["io"] == io0
    assert r[:3] == r0[:3] and w[:4] == w0[:4] and c[:4] == c0[:4]
    z = [("XIDX_ZONES", "1")] if zones else []
    base = [("XIDX_OUT_RM", "1")] if rows_out else []
    assert list(w[4]) == base + z and list(w0[4]) == base
    assert "defines" not in r0[3] and "defines" not in c0[4]  # off: the reader / compute calls are as before
    assert r[3].get("defines", []) == z and c[4].get("defines", []) == z


def test_zone_markers_compile_out_and_gather_carries_the_define():
    """The zone macros are empty unless XIDX_ZONES (and never in the PACK TRISC); the gather form appends the define."""
    from pathlib import Path

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    kd = Path(XI.__file__).parent / "kernels"
    h = (kd / "xidx_zone.h").read_text()
    assert "#if defined(XIDX_ZONES) && !defined(UCK_CHLKC_PACK)" in h
    for f in ("reader.cpp", "writer.cpp", "compute.cpp"):
        s = (kd / f).read_text()
        assert '#include "xidx_zone.h"' in s and "DeviceZoneScopedN" not in s, f
        for n, line in enumerate(s.splitlines(), 1):  # one line per invocation: a split one loses its zone (hash vs name)
            if any(m in line for m in ("XZONE(", "XZB(", "XZ_IF(", "XZ_IF_END(")):
                assert line.count("(") == line.count(")"), (f, n, line)
    src = Path(XI.__file__).read_text()
    assert '("XIDX_GATHER_READY_SEM", str(LG.READY_SEM))] + xd' in src


# ------------------------------------------------------------------------------------------------ routing calls


def _dumps(n_items=3, steps=5, layers=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_items):
        ids = torch.randint(0, 2 * XB.LOCAL, (steps, 3, layers, XB.K), generator=g)
        w = torch.rand(steps, 3, layers, XB.K, generator=g) + 0.01
        out.append((ids, w))
    return out


def test_hit_sets_are_the_most_routed_local_experts():
    ids = torch.zeros(4, 3, 1, XB.K, dtype=torch.long)
    ids[..., :5] = 7  # local 7 on card 0: most routed
    ids[..., 5:] = XB.LOCAL + torch.arange(5)  # card 1's locals 0..4
    d = [(ids, torch.ones(4, 3, 1, XB.K))]
    s0, s1 = XB.hit_sets(d, 0)[0], XB.hit_sets(d, 1)[0]
    assert s0[7] == 0 and int((s0 >= 0).sum()) == XB.SLOTS and sorted(s0[s0 >= 0].tolist()) == list(range(XB.SLOTS))
    assert all(int(s1[i]) >= 0 for i in range(5))


@pytest.mark.parametrize("arm", XB.ARMS)
@pytest.mark.parametrize("streams", [1, 4])
def test_calls_follow_card_and_cache(arm, streams):
    d = _dumps(n_items=5)
    sets = XB.hit_sets(d, 1)
    calls = XB.calls_for(arm, streams, d, 6, 1, random.Random(0), sets)
    assert len(calls) == 6
    for loc, w, layer in calls:
        assert loc.shape == (3 * streams * XB.K,) and w.shape == loc.shape
        assert int(loc.min()) >= 0 and int(loc.max()) < (XB.SLOTS if arm == "cached" else XB.LOCAL)
        assert XB.groups(loc, w) == len(set(loc[w != 0].tolist()))
    # replay the first call by hand: off-card slots and (cached) misses carry weight 0, hits read their slot
    rng = random.Random(0)
    layer = rng.randrange(2)
    items = rng.sample(range(5), streams)
    ids, ws = [], []
    for it in items:
        s = rng.randrange(5)
        ids.append(d[it][0][s, :, layer])
        ws.append(d[it][1][s, :, layer])
    ids, ws = torch.cat(ids).reshape(-1), torch.cat(ws).reshape(-1)
    loc, w, lay = calls[0]
    assert lay == layer
    on = (ids // XB.LOCAL) == 1
    for j in range(ids.numel()):
        if not on[j]:
            assert w[j] == 0
            continue
        e = int(ids[j]) - XB.LOCAL
        if arm == "resident":
            assert int(loc[j]) == e and w[j] == ws[j]
        elif int(sets[layer][e]) >= 0:
            assert int(loc[j]) == int(sets[layer][e]) and w[j] == ws[j]
        else:
            assert w[j] == 0


# ------------------------------------------------------------------------------------------------ zone table

US = XB.MHZ  # cycles per us


def _ev(rows, x, y, risc, name, t0, t1):
    rows.append([0, x, y, risc, 0, int(t0), 0, 0, 0, 0, name, "ZONE_START"])
    rows.append([0, x, y, risc, 0, int(t1), 0, 0, 0, 0, name, "ZONE_END"])


def _write_csv(path, blocks, drop_end=None, drop_unit=False):
    """Per call (nu = the plan's groups): 2 A cores (x 1..2) each reading 2 w1 columns (x-rd-w1c; column 0's nu units
    zoned) then nu w2 units and exchanging h; 2 B cores (x 3..4) reading nu w2 units; owners x 1 and x 3. Times in us
    from the call start t (calls 1 ms apart), warm calls 2x slower."""
    rows = []
    t = 1000 * US
    for b in blocks:
        for i in range(b["calls"]):
            f = 2.0 if i == 0 else 1.0
            nu = b["nu"][i]
            for x in (1, 2, 3, 4):
                a, own = x <= 2, x in (1, 3)
                T = lambda us: t + us * f * US  # noqa: E731
                # reader
                rd = []
                _ev(rd, x, 1, "NCRISC", "x-rd-ids", T(0.1), T(0.5))
                if a:
                    _ev(rd, x, 1, "NCRISC", "x-rd-w1c", T(0.9), T(5 * nu + 0.1))
                    for v in range(nu):
                        _ev(rd, x, 1, "NCRISC", "x-rd-w1", T(1 + 5 * v), T(5 + 5 * v))
                    _ev(rd, x, 1, "NCRISC", "x-rd-w1c", T(5 * nu + 0.2), T(5 * nu + 1))
                w2_0 = 5 * nu + 2 if a else 2
                for v in range(nu):
                    _ev(rd, x, 1, "NCRISC", "x-rd-w2", T(w2_0 + 4.5 * v), T(w2_0 + 4 + 4.5 * v))
                rows += [[0, x, 1, "NCRISC", 0, int(T(0)), 0, 0, 0, 0, "x-rd-all", "ZONE_START"]] + rd
                rows.append([0, x, 1, "NCRISC", 0, int(T(40)), 0, 0, 0, 0, "x-rd-all", "ZONE_END"])
                # writer
                wr = []
                if a:
                    _ev(wr, x, 1, "BRISC", "x-wr-xchg", T(18), T(20 + x))  # last exchange ends at 22
                _ev(wr, x, 1, "BRISC", "x-wr-hw", T(1), T(23))
                if own:
                    _ev(wr, x, 1, "BRISC", "x-wr-out", T(35), T(38))
                rows += [[0, x, 1, "BRISC", 0, int(T(0)), 0, 0, 0, 0, "x-wr-all", "ZONE_START"]] + wr
                rows.append([0, x, 1, "BRISC", 0, int(T(39)), 0, 0, 0, 0, "x-wr-all", "ZONE_END"])
                # compute (TRISC_0): the h wait from 3 to 24 (both inputs until the core's first w2 unit lands)
                cp = []
                _ev(cp, x, 1, "TRISC_0", "x-cp-hw", T(3), T(24))
                rows += [[0, x, 1, "TRISC_0", 0, int(T(0.5)), 0, 0, 0, 0, "x-cp-all", "ZONE_START"]] + cp
                rows.append([0, x, 1, "TRISC_0", 0, int(T(42)), 0, 0, 0, 0, "x-cp-all", "ZONE_END"])
            t += 1000 * US
    if drop_unit:  # a full profiler buffer: the last w2 unit's zone (both markers) never written on one core
        idx = [j for j, r in enumerate(rows) if r[10] == "x-rd-w2" and r[1] == 3]
        del rows[idx[-1]], rows[idx[-2]]
    if drop_end is not None:  # the simulator's tied END / START markers: one END lost
        idx = [j for j, r in enumerate(rows) if r[10] == drop_end and r[11] == "ZONE_END"]
        del rows[idx[len(idx) // 2]]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([["ARCH"], ["hdr"]] + rows)


def test_zone_table_roles_and_derived(tmp_path):
    plan = {"blocks": [{"arm": "cached", "streams": 1, "card": 0, "calls": 3, "nu": [2, 2, 2], "nv": [20] * 3},
                       {"arm": "cached", "streams": 4, "card": 0, "calls": 2, "nu": [3, 3], "nv": [80] * 2}]}
    p = tmp_path / "z.csv"
    _write_csv(p, plan["blocks"])
    out = XB.xi1_zones(str(p), plan)
    assert out["blocks_ok"] and out["unpaired"] == 0 and out["calls_per_risc"] == [5] and out["cores"] == 4
    assert out["roles"] == {"Ao": 1, "A": 1, "Bo": 1, "B": 1}
    z = out["zones"]["cached/1/0"]
    assert z["A/NCRISC"]["x-rd-w1"]["med"] == pytest.approx(8.0, abs=1e-3)  # warm call (2x) dropped
    assert z["A/NCRISC"]["x-rd-w1"]["per_call"] == 2 and "x-rd-w1" not in z["B/NCRISC"]
    d = out["derived"]["cached/1/0"]
    assert d["wall_us"] == pytest.approx(42.0, abs=1e-3)
    assert d["w1_start_us"] == pytest.approx(0.9, abs=1e-3) and d["w1_end_us"] == pytest.approx(11.0, abs=1e-3)
    assert d["w1_gbs"] == pytest.approx(2 * 2 * 2 * XB.W1_UNIT / (10.1 * 1e3), rel=1e-3)  # cores x columns x nu
    assert d["w2_start_us"] == pytest.approx(2.0, abs=1e-3) and d["w2_end_us"] == pytest.approx(20.5, abs=1e-3)
    assert d["h_ready_us"] == pytest.approx(22.0, abs=1e-3)
    assert d["b_hwait_end_us"] == pytest.approx(24.0, abs=1e-3) and d["tail_us"] == pytest.approx(18.0, abs=1e-3)
    # A cores: first w2 lands at 16 -> both 3..16 (13), h only 16..24 (8); B cores: lands at 6 -> 3, 18: median 8 / 13
    assert d["b_wait_both_us"] == pytest.approx(8.0, abs=1e-3) and d["b_wait_h_only_us"] == pytest.approx(13.0, abs=1e-3)
    assert d["rd_w1_gaps_us"] == pytest.approx(1.0, abs=1e-3)
    assert d["groups"] == 2 and out["derived"]["cached/4/0"]["groups"] == 3
    assert out["derived"]["cached/4/0"]["rd_w1_gaps_us"] == pytest.approx(2.0, abs=1e-3) and not out["incomplete_calls"]


def test_zone_table_flags_a_lost_end_and_a_missing_call(tmp_path):
    plan = {"blocks": [{"arm": "cached", "streams": 1, "card": 0, "calls": 3, "nu": [2] * 3, "nv": [20] * 3}]}
    p = tmp_path / "z.csv"
    _write_csv(p, plan["blocks"], drop_end="x-rd-w1")
    out = XB.xi1_zones(str(p), plan)
    assert out["unpaired"] > 0 and not out["blocks_ok"]
    _write_csv(p, [dict(plan["blocks"][0], calls=2, nu=[2] * 2)])
    assert not XB.xi1_zones(str(p), plan)["blocks_ok"]


def test_zone_table_flags_a_dropped_unit(tmp_path):
    """A full profiler buffer drops whole zones: pairing and the marker count stay clean, the unit count does not."""
    plan = {"blocks": [{"arm": "cached", "streams": 1, "card": 0, "calls": 2, "nu": [2] * 2, "nv": [20] * 2}]}
    p = tmp_path / "z.csv"
    _write_csv(p, plan["blocks"], drop_unit=True)
    out = XB.xi1_zones(str(p), plan)
    assert out["unpaired"] == 0 and out["incomplete_calls"] == ["cached/1/0#1"] and not out["blocks_ok"]


def test_zone_table_flags_the_marker_limit(tmp_path, monkeypatch):
    plan = {"blocks": [{"arm": "cached", "streams": 1, "card": 0, "calls": 2, "nu": [2] * 2, "nv": [20] * 2}]}
    p = tmp_path / "z.csv"
    _write_csv(p, plan["blocks"])
    out = XB.xi1_zones(str(p), plan)
    assert out["blocks_ok"] and out["max_markers_per_risc_call"] == 16  # A reader: all, ids, 2 w1c, 2 w1, 2 w2: 2 each
    monkeypatch.setattr(XB, "MARKERS_PER_RISC", 15)
    assert not XB.xi1_zones(str(p), plan)["blocks_ok"]


def test_parse_cli(tmp_path):
    plan = {"blocks": [{"arm": "resident", "streams": 2, "card": 1, "calls": 2, "nu": [4, 4], "nv": [9, 9]}]}
    p, pl, o = tmp_path / "z.csv", tmp_path / "plan.json", tmp_path / "o.json"
    _write_csv(p, plan["blocks"])
    pl.write_text(json.dumps(plan))
    assert XB.main(["--parse", str(p), "--plan", str(pl), "--out", str(o)]) == 0
    assert json.loads(o.read_text())["blocks_ok"]


# ------------------------------------------------------------------------------------------------ step 4a: column order


@pytest.mark.parametrize("how", ["env", "arg"])
def test_sweep_build_only_adds_the_define_to_reader_and_writer(monkeypatch, how):
    got = {}
    XI, T_ = _xidx_fakes(monkeypatch, got)
    args = (T_("lat", (1, 1, 6, 768)), T_("ids", (1, 1, 1, 60)), T_("ws", (1, 1, 60, 1)),
            T_("w1", (1, 4, 768, 4096)), T_("w2", (1, 4, 4096, 768)), 10, 16.0)
    monkeypatch.setattr(XI, "ZONES", False)
    monkeypatch.setattr(XI, "SWEEP", 0)
    monkeypatch.setattr(XI, "LAT_EARLY", 0)
    XI.run(*args, rows_out=True)
    (r0, w0, c0), cbs0, sems0 = got["desc"]
    if how == "env":
        monkeypatch.setattr(XI, "SWEEP", 1)
        XI.run(*args, rows_out=True)
    else:
        XI.run(*args, rows_out=True, sweep=1)
    (r, w, c), cbs, sems = got["desc"]
    assert cbs == cbs0 and sems == sems0 and r[:3] == r0[:3] and w[:4] == w0[:4] and c == c0  # compute unchanged
    assert "defines" not in r0[3] and list(w0[4]) == [("XIDX_OUT_RM", "1")]
    assert r[3]["defines"] == [("XIDX_SWEEP", "1")] and list(w[4]) == [("XIDX_OUT_RM", "1"), ("XIDX_SWEEP", "1")]
    monkeypatch.setattr(XI, "SWEEP", 1)
    XI.run(*args, rows_out=True, sweep=0)  # the argument wins over the env
    assert list(got["desc"][0]) == [r0, w0, c0]


def test_kernel_column_order_is_the_tools_and_the_same_in_reader_and_writer():
    from pathlib import Path

    from models.demos.blackhole.nc95.tools import xi1_bank_sweep as BS
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    kd = Path(XI.__file__).parent / "kernels"
    line = "const uint32_t n = n0 + (c + ((n0 / nA) >> 2)) % nA;"
    for f in ("reader.cpp", "writer.cpp"):
        src = (kd / f).read_text()
        assert src.count(line) == 1 and src.count("#if defined(XIDX_SWEEP)") == 1, f
        assert "#else\n            const uint32_t n = n0 + c;\n#endif" in src, f  # off: today's line
    nA = XI.NA_COLS
    for i in range(BS.NA):
        n0 = i * nA
        assert [n0 + (c + ((n0 // nA) >> 2)) % nA for c in range(nA)] == BS.columns("quad", i)
        assert sorted(BS.columns("quad", i)) == BS.columns("old", i)  # a permutation of the core's own columns


@pytest.mark.parametrize("nu", [1, 9, 34, 58])
def test_quad_order_puts_8_a_cores_on_every_bank_in_every_slot(nu):
    from models.demos.blackhole.nc95.tools import xi1_bank_sweep as BS

    new, old = BS.lockstep("quad", nu), BS.lockstep("old", nu)
    assert all(s["w1"] == [8] * 8 for s in new["slots"])
    assert all(sorted(s["w1"]) == [0] * 4 + [16] * 4 for s in old["slots"])
    assert all(sorted(s["w1"]) == [0] * 4 + [16] * 4 for s in BS.lockstep("par", nu)["slots"])  # rejected order
    assert new["w2_all"] == [12] * 8
    assert BS.noc("quad")["col_step0"]["endpoint_flows"] == [8] * 8


def test_noc1_route_goes_up_then_left_with_wrap():
    from models.demos.blackhole.nc95.tools import xi1_bank_sweep as BS

    r = BS.route_noc1((9, 4), (6, 2))
    assert r[0] == ((9, 4), (9, 3)) and r[1] == ((9, 3), (9, 2)) and r[-1] == ((7, 2), (6, 2)) and len(r) == 5
    w = BS.route_noc1((0, 1), (15, 3))  # wraps on both axes
    assert w[0] == ((0, 1), (0, 0)) and w[1] == ((0, 0), (0, 11)) and ((0, 3), (16, 3)) in w


def test_fluid_model_orders():
    from models.demos.blackhole.nc95.tools import xi1_bank_sweep as BS

    old, new = BS.fluid("old", 9, bank_gbs=56.0), BS.fluid("quad", 9, bank_gbs=56.0)
    assert new["end_us"] < old["end_us"] and new["w1_end_us"] <= old["w1_end_us"]


def test_sweep_default_is_on(monkeypatch):
    """XI1: the balanced column order is the default (q2 12-25); NC95_XIDX_SWEEP=0 gives the old order back"""
    import importlib

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    try:
        monkeypatch.delenv("NC95_XIDX_SWEEP", raising=False)
        assert importlib.reload(XI).SWEEP == 1
        monkeypatch.setenv("NC95_XIDX_SWEEP", "0")
        assert importlib.reload(XI).SWEEP == 0
    finally:
        monkeypatch.delenv("NC95_XIDX_SWEEP", raising=False)
        importlib.reload(XI)


_SWITCHES = ("XIDX_LAT_EARLY",)


def _code(src: str, defs) -> str:
    """the source without // comments, the #if [!]defined(<switch>) / #else / #endif blocks of the XI1 switches resolved
    for the defined set defs"""
    out, stack = [], []  # stack: [switch block?, keep]
    for line in src.splitlines():
        s = line.strip()
        m = next((x for x in _SWITCHES if s in (f"#if defined({x})", f"#if !defined({x})")), None)
        if m:
            stack.append([True, (m in defs) == s.startswith("#if defined")])
            continue
        if s.startswith("#if"):
            stack.append([False, True])
        elif s == "#else" and stack and stack[-1][0]:
            stack[-1][1] = not stack[-1][1]
            continue
        elif s == "#endif" and stack:
            if stack.pop()[0]:
                continue
        if all(k for _, k in stack):
            out.append(line.split("//")[0])
    return "\n".join(out)



def test_lat_early_reads_the_latent_rows_behind_the_route_and_pushes_them_with_the_first_w1_unit():
    """XI1 latent overlap (XIDX_LAT_EARLY): an A core issues the latent reads right after the route reads on their own
    transaction id, waits for the route reads only (their trid), and pushes cb_lat after the first w1 unit's (global)
    barrier, or alone when the card has no group; off: the old reader. The W_j fill stays in the reader either way."""
    from pathlib import Path

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    kd = Path(XI.__file__).parent / "kernels"
    src = (kd / "reader.cpp").read_text()
    assert "XIDX_LAT_EARLY" not in (kd / "writer.cpp").read_text() + (kd / "compute.cpp").read_text()
    lat_read = "noc_async_read(LAT.get_noc_addr(k, f * 512), l1 + k * bf16_tile_bytes + f * 512, lat_face_bytes);"
    for wf in (set(),):
        off, on = _code(src, wf), _code(src, wf | {"XIDX_LAT_EARLY"})
        for code in (off, on):
            assert code.count(lat_read) == 1 and code.count("CircularBuffer(cb_lat).reserve_back(LT);") == 1
        assert "trid" not in off and off.count("CircularBuffer(cb_lat).push_back(LT);") == 1
        i_ws = on.index("noc_async_read(WS.get_noc_addr(i)")
        i_lat, i_rb = on.index(lat_read), on.index("noc_async_read_barrier_with_trid(trid_route);")
        assert on.index("noc_async_read_set_trid(trid_route);") < i_ws < on.index("noc_async_read_set_trid(trid_lat);") \
            < i_lat < on.index("noc_async_read_set_trid(0);") < i_rb
        assert "trid_lat = 1, trid_route = 2" in on
        assert on.index("if (is_a) {") < i_lat  # A cores only
        assert on[:i_rb].count("noc_async_read_barrier();") == 0  # nothing waits for the latent rows before the route
        assert i_rb < on.index("CircularBuffer(cb_ctl).push_back(1);")
        w1 = on.index("CircularBuffer(cb_w1).reserve_back(LT);")
        first_push = on.index("CircularBuffer(cb_lat).push_back(LT);")
        assert on.count("CircularBuffer(cb_lat).push_back(LT);") == 2  # first w1 unit, or no group (nu = 0)
        assert w1 < on.index("noc_async_read_barrier();", w1) < first_push < on.index("CircularBuffer(cb_w1).push_back(LT);",
                                                                                     w1)
        tail = on[on.rindex("if (lat_pending)"):]
        assert tail.index("noc_async_read_barrier();") < tail.index("CircularBuffer(cb_lat).push_back(LT);")


@pytest.mark.parametrize("lat_early", [False, True])
def test_zone_blocks_keep_every_variable_used_after_them(lat_early):
    """the zone build (XIDX_ZONES) turns XZB / XZE into { ... }: a variable declared inside a zone block and used after
    it compiles only without zones (the LAT_EARLY lat_pending flag in the x-rd-ids zone did, 9890a66f; caught by the
    simulator before q6). Per kernel: a scalar declared inside an XZB .. XZE block may
    appear after it only as a new declaration."""
    import re
    from pathlib import Path

    kd = Path(__file__).resolve().parents[1] / "tt/fused/experts_idx/kernels"
    defs = {"XIDX_LAT_EARLY"} if lat_early else set()
    for name in ("reader.cpp", "writer.cpp", "compute.cpp"):
        zone_blocks = []
        src = _code((kd / name).read_text(), defs)
        for m in re.finditer(r'XZB\("[^"]*"\)', src):
            # the matching XZE: count nested XZB / XZE after this one
            k, n = m.end(), 1
            while n:
                nb, ne = src.find("XZB(", k), src.find("XZE", k)
                assert ne >= 0, (name, m.group(0))
                if 0 <= nb < ne:
                    n, k = n + 1, nb + 4
                else:
                    n, k = n - 1, ne + 3
            zone_blocks.append((m.end(), k - 3))
        bare = re.sub(r'"[^"]*"', lambda q: '"' + " " * (len(q.group()) - 2) + '"', src)  # strings blanked, same offsets
        for b0, b1 in zone_blocks:
            body = bare[b0:b1]
            for d in re.finditer(r"^\s*(?:const\s+|constexpr\s+)?(?:bool|u?int\d+_t|uint32_t|auto)\s+(\w+)\s*[=;(]",
                                 body, re.M):
                use = re.search(rf"\b{d.group(1)}\b", bare[b1 + 3:])  # first later mention: must be a new declaration
                if use:
                    line = bare[b1 + 3:][:use.start()].rsplit("\n", 1)[-1]
                    assert re.search(r"(bool|u?int\d+_t|auto)\s*$", line), (name, lat_early, d.group(1))


@pytest.mark.parametrize("how", ["env", "arg"])
def test_lat_early_build_only_adds_the_define_to_the_reader(monkeypatch, how):
    got = {}
    XI, T_ = _xidx_fakes(monkeypatch, got)
    args = (T_("lat", (1, 1, 6, 768)), T_("ids", (1, 1, 1, 60)), T_("ws", (1, 1, 60, 1)),
            T_("w1", (1, 4, 768, 4096)), T_("w2", (1, 4, 4096, 768)), 10, 16.0)
    for k, v in (("ZONES", False), ("SWEEP", 0), ("LAT_EARLY", 0)):
        monkeypatch.setattr(XI, k, v)
    XI.run(*args, rows_out=True)
    (r0, w0, c0), cbs0, sems0 = got["desc"]
    if how == "env":
        monkeypatch.setattr(XI, "LAT_EARLY", 1)
        XI.run(*args, rows_out=True)
    else:
        XI.run(*args, rows_out=True, lat_early=1)
    (r, w, c), cbs, sems = got["desc"]
    assert cbs == cbs0 and sems == sems0 and r[:3] == r0[:3] and list(w) == list(w0) and c == c0
    assert "defines" not in r0[3] and r[3]["defines"] == [("XIDX_LAT_EARLY", "1")]
    monkeypatch.setattr(XI, "LAT_EARLY", 1)
    XI.run(*args, rows_out=True, lat_early=0)  # the argument wins over the env
    assert list(got["desc"][0]) == [r0, w0, c0]


def test_lat_early_default_is_on(monkeypatch):
    """XI1: the latent overlap is the default (q3 stage 1, 12-25); NC95_XIDX_LAT_EARLY=0 gives the old reader back"""
    import importlib

    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    try:
        monkeypatch.delenv("NC95_XIDX_LAT_EARLY", raising=False)
        assert importlib.reload(XI).LAT_EARLY == 1
        monkeypatch.setenv("NC95_XIDX_LAT_EARLY", "0")
        assert importlib.reload(XI).LAT_EARLY == 0
    finally:
        monkeypatch.delenv("NC95_XIDX_LAT_EARLY", raising=False)
        importlib.reload(XI)
