# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""rb1 resid bundle (NC95_RESID_T1 / C3, default on; T2 dropped) and the gdp_step read-group measurement build
(NC95_GDP_READ_ZONES): each switch only adds its define (C3 also its rectangle cores, five writer args and the
source semaphore); C3's rectangle check; the C3 writer uses no path-reserving multicast; the reader fills the 1.0 tile
after the inputs' push under T1; the read-group macros compile out; nx1_zones' read-group decode and table."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_nx1_zones_no_device import _T, _resid_fakes  # noqa: E402
from models.demos.blackhole.nc95.tools import nx1_zones as NZ  # noqa: E402

KD = Path(NZ.__file__).resolve().parents[1] / "tt" / "fused"
RECT_CORES = [SimpleNamespace(x=x, y=y) for y in range(4) for x in range(8)]


def _call(RS, form, rows=3):
    D = 3072
    if form == "n1":
        return RS.run(_T("S", (1, 1, rows, D)), reads=[((1.0,), _T("nw", (1, 1, 32, D)))])
    return RS.run(_T("S", (1, 3, rows, D)), y=_T("y", (1, 1, rows, D)), ret=[1.0] * 3, wr=[1.0] * 3,
                  reads=[([0.1] * 3, _T("n0", (1, 1, 32, D))), ([0.2] * 3, _T("n1", (1, 1, 32, D)))])


def _fakes(monkeypatch, got):
    RS = _resid_fakes(monkeypatch, got)
    monkeypatch.setattr(RS.fp, "semaphore_descriptor", lambda i, crs, initial=0: ("sem", i, initial))
    monkeypatch.setattr(RS, "rect_cores", lambda mesh, n, at=(0, 0): (RECT_CORES[:n], (1, 2, 9, 5)))
    monkeypatch.setattr(RS, "RECT", False)
    monkeypatch.setattr(RS, "RECT_AT", (0, 0))
    for k in ("ZONES", "T1", "C3"):
        monkeypatch.setattr(RS, k, False)
    return RS


def test_switches_default_on_and_t2_gone():
    import os

    from models.demos.blackhole.nc95.tt.fused import resid as RS

    for k in ("T1", "C3"):
        assert getattr(RS, k) is True or os.environ.get(f"NC95_RESID_{k}") == "0"
    assert not hasattr(RS, "T2")
    assert RS.RECT_AT == (-1, -1) or os.environ.get("NC95_RESID_RECT_AT")
    src = (KD / "resid" / "kernels" / "reader.cpp").read_text() + (KD / "resid" / "__init__.py").read_text()
    assert "ROWS_FAST" not in src and "read_rows_part" not in src


@pytest.mark.parametrize("form", ["w2", "n1"])
@pytest.mark.parametrize("sw,define", [("T1", "RESID_ONES_LATE"), ("C3", "RESID_XC")])
def test_each_switch_only_adds_its_define(monkeypatch, form, sw, define):
    got = {}
    RS = _fakes(monkeypatch, got)
    _call(RS, form)
    (r0, w0, c0), cbs0, sems0 = got["desc"]
    io0 = got["io"]
    monkeypatch.setattr(RS, sw, True)
    _call(RS, form)
    (r, w, c), cbs, sems = got["desc"]
    d = (define, "1")
    assert cbs == cbs0 and got["io"] == io0 and r[2] == r0[2] and c[2] == c0[2] and w[2] == w0[2]
    assert list(r[4]["defines"]) == list(r0[4]["defines"]) + [d] and list(c[4]) == list(c0[4]) + [d]
    if sw != "C3":
        assert r[3] == r0[3] and w == w0 and sems == sems0
        return
    assert w[4]["defines"] == [d] and "defines" not in w0[4]
    assert sems == list(sems0) + [("sem", 2, 1)]
    # rectangle cores in row-major order, me = index; the five trailing writer args
    assert [c_ for c_, _ in w[3]] == RECT_CORES[: len(w[3])]
    for (c_, a), (_, a0) in zip(w[3], w0[3]):
        assert a[4] == a0[4] and a[-5:] == [1, 2, 9, 5, 2] and len(a) == len(a0) + 5


class _Mesh:
    def __init__(self, gx, gy):
        self.g = SimpleNamespace(x=gx, y=gy)

    def compute_with_storage_grid_size(self):
        return self.g


def _noc(gx, gy, gap_after=7, same=True):
    out = {}
    for x in range(gx):
        for y in range(gy):
            nx = x + 1 + (2 if x >= gap_after else 0)  # two non-Tensix columns in between (BH DRAM columns)
            out[(x, y)] = (nx, y + 2, nx, y + 2) if same else (nx, y + 2, 20 - nx, 20 - y)
    return out


def test_rect_cores_widest_rectangle_and_checks(monkeypatch):
    from models.demos.blackhole.nc95.tt.fused import resid as RS

    mesh = _Mesh(13, 10)
    monkeypatch.setattr(RS, "noc_coords", lambda m: _noc(13, 10))
    cs, rect = RS.rect_cores(mesh, 32)
    assert [(c.x, c.y) for c in cs] == [(x, y) for y in range(4) for x in range(8)]
    assert rect == (1, 2, 10, 5)  # spans the gap: allowed (masked non-Tensix columns), no other core inside
    cs, rect = RS.rect_cores(mesh, 24)
    assert [(c.x, c.y) for c in cs] == [(x, y) for y in range(2) for x in range(12)]
    monkeypatch.setattr(RS, "noc_coords", lambda m: _noc(13, 10, same=False))
    with pytest.raises(AssertionError, match="NoC 0 and NoC 1"):
        RS.rect_cores(mesh, 32)
    bad = _noc(13, 10)
    bad[(12, 9)] = (3, 3, 3, 3)  # a foreign core inside the NoC rectangle
    monkeypatch.setattr(RS, "noc_coords", lambda m: bad)
    with pytest.raises(AssertionError, match="holds other cores"):
        RS.rect_cores(mesh, 32)


def test_rect_cores_origin(monkeypatch):
    from models.demos.blackhole.nc95.tt.fused import resid as RS

    mesh = _Mesh(13, 10)
    monkeypatch.setattr(RS, "noc_coords", lambda m: _noc(13, 10, gap_after=20))
    for at, (x0, y0) in (((0, 0), (0, 0)), ((-1, 0), (5, 0)), ((0, -1), (0, 6)), ((-1, -1), (5, 6)), ((2, 3), (2, 3))):
        cs, rect = RS.rect_cores(mesh, 32, at)
        assert [(c.x, c.y) for c in cs] == [(x0 + x, y0 + y) for y in range(4) for x in range(8)], at
        assert rect == (x0 + 1, y0 + 2, x0 + 8, y0 + 5)
    with pytest.raises(AssertionError, match="leaves the"):
        RS.rect_cores(mesh, 32, (6, 0))


def test_rect_without_c3_moves_only_the_cores(monkeypatch):
    got = {}
    RS = _fakes(monkeypatch, got)
    _call(RS, "w2")
    (r0, w0, c0), cbs0, sems0 = got["desc"]
    monkeypatch.setattr(RS, "RECT", True)
    _call(RS, "w2")
    (r, w, c), cbs, sems = got["desc"]
    assert [c_ for c_, _ in w[3]] == RECT_CORES[: len(w[3])] and w[4] == w0[4] and sems == sems0 and cbs == cbs0
    assert [a for _, a in w[3]][0][:7] == [a for _, a in w0[3]][0][:7] and len(w[3][0][1]) == len(w0[3][0][1])


def test_c3_writer_uses_no_path_reserving_multicast():
    w = (KD / "resid" / "kernels" / "writer.cpp").read_text()
    code = "\n".join(l.split("//")[0] for l in w.splitlines())
    for api in ("noc_async_write_multicast", "noc_semaphore_set_multicast", "noc_semaphore_inc_multicast",
                "noc_async_write_multicast_loopback_src"):
        assert api not in code, api
    i = w.index("inline void bcast(")
    body = w[i: w.index("}", i)]
    assert "false /*path reserve*/" in body and "true /*mcast*/" in body and "false /*posted*/" in body
    # the flag broadcast only after the data broadcast's acknowledgements; the senders' increment after theirs
    j = w.index("bcast(gat_base")
    assert w.index("noc_async_write_barrier();", j) < w.index("bcast(get_semaphore(one_sem)", j)
    k = w.index('QZONE("rs-wr-send")  // this core\'s partials to the root')
    assert w.index("noc_async_write_barrier();", k) < w.index("noc_semaphore_inc(get_noc_addr(rx, ry", k)
    # the root issues no DRAM write before its broadcasts: S' (cb_sn) comes after the flag broadcast in the C3 block,
    # and no barrier sits between the gather wait and the data broadcast
    xc = w[w.index("if constexpr (xc) {"): w.index("for (uint32_t r = 0; r < (xc ? 0 : reads); ++r)")]
    assert xc.index("bcast(get_semaphore(one_sem)") < xc.index("CircularBuffer(cb_sn).wait_front")
    assert xc.count("CircularBuffer(cb_sn).wait_front") == 1
    gw = xc.index("noc_semaphore_wait(g, N - 1);")
    assert "noc_async_write_barrier" not in xc[gw: xc.index("bcast(gat_base", gw)]


def test_t1_fills_the_ones_tile_after_the_inputs_push():
    r = (KD / "resid" / "kernels" / "reader.cpp").read_text()
    i = r.index("if constexpr (ones_late && reads > 0)")
    assert r.index("CircularBuffer(cb_nw).push_back(reads * K);") < i
    assert "if constexpr (!ones_late)" in r


def test_gdp_read_groups_compile_out_and_are_only_added_on_request(monkeypatch):
    h = (KD / "kernels" / "gdp_zone.h").read_text()
    i = h.index("#if defined(GDP_READ_ZONES) && defined(GDP_ZONES) && !defined(UCK_CHLKC_PACK)")
    block = h[i: h.index("#endif", i)]
    for m in ("RZ_TRID(t)", "RZ_WAIT(name, t)", "RZ_INFO(name, v)"):
        assert f"#define {m}\n" in block
    src = (KD / "gdp_step" / "kernels" / "reader.cpp").read_text()
    lines = [l for l in src.splitlines() if "RZ_" in l and not l.lstrip().startswith("//")]
    assert len(lines) == 10 and all(re.match(r"\s*RZ_(?:TRID|WAIT|INFO)\(.*\)\s*$", l) for l in lines)
    g = (KD / "gdp_step" / "__init__.py").read_text()
    assert 'os.environ.get("NC95_GDP_READ_ZONES") == "1"' in g and '("GDP_READ_ZONES", "1")' in g


def test_decode_info_round_trip():
    v = 7 | (1 << 8) | (6 << 12) | (57 << 20) | (4 << 32) | (0 << 40) | (1234 << 44)
    d = NZ.decode_info(v)
    assert (d["head"], d["d"], d["row0"], d["state_page0"], d["state_tiles"], d["noc"], d["conv_page0"]) == \
        (7, 1, 6, 57, 4, 0, 1234)
    assert d["state_banks"] == [1, 3, 5, 7] and d["conv_bank0"] == 1234 % 8


def test_gdp_reads_table():
    M = NZ.MHZ
    rows = []

    def z(x, rid, name, t0, t1):
        rows.append({"point": 0, "step": 0, "chip": 0, "x": x, "y": 2, "risc": "NCRISC", "time": t0, "runid": rid,
                     "name": name, "type": "ZONE_START", "data": ""})
        rows.append({"point": 0, "step": 0, "chip": 0, "x": x, "y": 2, "risc": "NCRISC", "time": t1, "runid": rid,
                     "name": name, "type": "ZONE_END", "data": ""})

    for x, late in ((1, 30), (2, 5)):
        base = 1000
        z(x, 5 << 10, "g-rd-all", base, base + 100 * M)
        for i, g in enumerate(NZ.READ_GROUPS):
            z(x, 5 << 10, g, base + 2 * M, base + (3 + i + (late if g == "g-rd-t3" else 0)) * M)
        rows.append({"point": 0, "step": 0, "chip": 0, "x": x, "y": 2, "risc": "NCRISC", "time": base + M,
                     "runid": 5 << 10, "name": "g-rd-info", "type": "TS_DATA", "data": str(x | (4 << 32))})
    t = NZ.gdp_reads(rows)["0"]
    assert [r["x"] for r in t] == [1, 2] and t[0]["state"] == 36.0 and t[1]["state"] == 11.0
    assert t[0]["gates"] == 3.0 and t[0]["head"] == 1 and t[0]["state_tiles"] == 4


def _us(off, **st):
    keys = ["w1pr_r3", "w1pr_r12", "w1z_r12", "f1_r12", "w2pr_r12"]
    return {k: {"off": {"median": off}, **{s: {"median": off + d[i]} for s, d in st.items()}} for i, k in enumerate(keys)}


def test_rb1_place_choice():
    from models.demos.blackhole.nc95.tools.rb1_place import choose

    # (0,0) misses w2pr; the right edge passes clearly
    p, lines = choose(_us(30, c3_00=[-4.5, -2.2, -2.1, -2.2, 0.4], c3_r0=[-4.6, -3.8, -3.6, -3.9, -1.5]))
    assert p == "-1,0" and lines[-1].startswith("choice: c3_r0")
    # both pass, the other place by less than the margin: keep (0,0)
    p, _ = choose(_us(30, c3_00=[-4.5, -2.5, -2.5, -2.5, -0.5], c3_0b=[-4.5, -2.9, -2.9, -2.9, -0.9]))
    assert p == "0,0"
    # none passes
    p, lines = choose(_us(30, c3_00=[-3.0, -2.5, -2.5, -2.5, -0.5]))
    assert p == "none" and "no C3 place passes" in lines[-1]


def _card_noc():
    """the cards' 11 x 10 logical grid in NoC 0 numbers (XI1 per-core table, checked against the NX1 zone CSV)"""
    xs = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15]
    return {(x, y): (xs[x], y + 2, xs[x], y + 2) for x in range(11) for y in range(10)}


@pytest.mark.parametrize("n,w", [(32, 8), (24, 8), (16, 8), (12, 6), (8, 8), (48, 8)])
def test_default_place_bottom_right_on_the_card_grid(monkeypatch, n, w):
    from models.demos.blackhole.nc95.tt.fused import resid as RS

    monkeypatch.setattr(RS, "noc_coords", lambda m: _card_noc())
    mesh = _Mesh(11, 10)
    h = n // w
    cs, rect = RS.rect_cores(mesh, n, RS.RECT_AT if RS.RECT_AT == (-1, -1) else (-1, -1))
    assert [(c.x, c.y) for c in cs] == [(11 - w + x, 10 - h + y) for y in range(h) for x in range(w)]
    assert (rect[2], rect[3]) == (15, 11)  # flush with the far corner
    # the default equals the gated env setting NC95_RESID_RECT_AT=-1,-1
    assert RS.rect_cores(mesh, n, (-1, -1)) == (cs, rect)
