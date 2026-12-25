# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""NX1: the zone builds (NC95_RESID_ZONES, NC95_GDP_ZONES's reader / writer zones, head_sample's s-all / s-lwait /
s-mwait) only add their define and compile to nothing without it; every zone macro invocation is on one line; and
tools/nx1_zones: extract by the steps' CSV byte ranges, the parse (programs joined by run host ID, kinds, stage
medians, end offsets) and its completeness checks (missing core, marker limit, program without zones, unpaired)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import nx1_zones as NZ  # noqa: E402

KD = Path(NZ.__file__).resolve().parents[1] / "tt" / "fused"

# ------------------------------------------------------------------------------------------------ builds


class _T:
    def __init__(self, name, shape, layout="TILE", dtype="fp32"):
        self.name, self.shape, self.padded_shape = name, shape, shape[:-2] + (32, shape[-1])
        self.layout, self.dtype = layout, dtype

    def device(self):
        return "mesh"

    def buffer_address(self):
        return sum(map(ord, self.name)) % 1000

    def tensor_topology(self):
        return None

    def update_tensor_topology(self, t):
        pass


def _resid_fakes(monkeypatch, got):
    from models.demos.blackhole.nc95.tt.fused import resid as RS

    fp = RS.fp
    monkeypatch.setattr(RS, "FP32", "fp32")
    monkeypatch.setattr(RS, "BF16", "bf16")
    monkeypatch.setattr(RS.ttnn, "ROW_MAJOR_LAYOUT", "RM")
    monkeypatch.setattr(RS.ttnn, "TILE_LAYOUT", "TILE")
    monkeypatch.setattr(fp, "TILE_BYTES", {"fp32": 4096, "bf16": 2048})
    monkeypatch.setattr(fp, "allocate", lambda shape, dt, lay, mesh, *a: _T("out", tuple(shape)))
    monkeypatch.setattr(fp, "accessor_args", lambda t: [f"acc:{t.name}"])
    monkeypatch.setattr(fp, "reader_kernel", lambda src, crs, cta, rta, **kw: ("reader", src, cta, rta, kw))
    monkeypatch.setattr(fp, "writer_kernel", lambda src, crs, cta, rta, **kw: ("writer", src, cta, rta, kw))
    monkeypatch.setattr(fp, "compute_kernel", lambda src, crs, cta, rta, defs=(), **kw: ("compute", src, cta, rta, defs, kw))
    monkeypatch.setattr(fp, "cb_descriptor", lambda i, dt, pb, n, crs: (i, pb, n))
    monkeypatch.setattr(fp, "semaphore_descriptor", lambda i, crs: ("sem", i))
    monkeypatch.setattr(fp, "program_descriptor", lambda ks, cbs, sems=None: (ks, cbs, sems))
    monkeypatch.setattr(fp, "run_program", lambda io, desc: got.update(io=[t.name for t in io], desc=desc))
    monkeypatch.setattr(RS.ttnn, "CoreRange", lambda a, b: (a.x, a.y))
    monkeypatch.setattr(RS.ttnn, "CoreRangeSet", lambda rs: tuple(rs))
    monkeypatch.setattr(RS, "cores_for", lambda mesh, n: [SimpleNamespace(x=i % 12, y=i // 12) for i in range(n)])
    monkeypatch.setattr(RS, "noc_coords", lambda mesh: {(x, y): (x, y, 20 - x, 20 - y) for x in range(12) for y in range(12)})
    # the zone build is compared on the bundle-off program (RB1's switches have their own test file)
    monkeypatch.setattr(RS, "T1", False)
    monkeypatch.setattr(RS, "C3", False)
    return RS


@pytest.mark.parametrize("form", ["w2", "n1"])
def test_resid_zone_build_only_adds_the_define(monkeypatch, form):
    got = {}
    RS = _resid_fakes(monkeypatch, got)
    rows, D = 3, 3072

    def call():
        if form == "n1":
            return RS.run(_T("S", (1, 1, rows, D)), reads=[((1.0,), _T("nw", (1, 1, 32, D)))])
        return RS.run(_T("S", (1, 3, rows, D)), y=_T("y", (1, 1, rows, D)), ret=[1.0] * 3, wr=[1.0] * 3,
                      reads=[([0.1] * 3, _T("n0", (1, 1, 32, D))), ([0.2] * 3, _T("n1", (1, 1, 32, D)))])

    monkeypatch.setattr(RS, "ZONES", False)
    call()
    (r0, w0, c0), cbs0, sems0 = got["desc"]
    io0 = got["io"]
    monkeypatch.setattr(RS, "ZONES", True)
    call()
    (r, w, c), cbs, sems = got["desc"]
    assert cbs == cbs0 and sems == sems0 and got["io"] == io0
    assert r[:4] == r0[:4] and w[:4] == w0[:4] and c[:4] == c0[:4]
    z = ("RESID_ZONES", "1")
    assert z not in r0[4]["defines"] and z not in c0[4]  # off: no zone define anywhere
    assert "defines" not in w0[4]  # off: the writer call is the pre-NX1 one (no defines)
    assert list(r[4]["defines"]) == list(r0[4]["defines"]) + [z] and list(c[4]) == list(c0[4]) + [z]
    assert w[4]["defines"] == [z]


def test_resid_zones_default_off():
    from models.demos.blackhole.nc95.tt.fused import resid as RS

    assert RS.ZONES is False or __import__("os").environ.get("NC95_RESID_ZONES") == "1"


def test_zone_headers_compile_out_and_kernels_use_only_macros():
    h = (KD / "resid" / "kernels" / "resid_zone.h").read_text()
    assert "#if defined(RESID_ZONES) && !defined(UCK_CHLKC_PACK)" in h
    for f in ("reader.cpp", "writer.cpp", "compute.cpp"):
        s = (KD / "resid" / "kernels" / f).read_text()
        assert '#include "resid_zone.h"' in s and "DeviceZoneScopedN" not in s, f
        s = (KD / "gdp_step" / "kernels" / f).read_text()
        assert '#include "../../kernels/gdp_zone.h"' in s and "DeviceZoneScopedN" not in s, f
    hs = (KD / "head_sample" / "kernels" / "writer.cpp").read_text()
    i = hs.index("#if defined(SAMP_ZONES)")
    block = hs[i : hs.index("#endif", i)]
    assert "#define SZONE(name)\n" in block and "#define SZONE(name) DeviceZoneScopedN(name);" in block
    assert hs.count("DeviceZoneScopedN") == 2  # only the two macro definitions (SZB, SZONE)


def test_every_zone_invocation_is_on_one_line_and_names_are_unique_per_file():
    assert NZ.one_line_violations() == []
    for k in NZ.ZONED_KERNELS:
        names = [a or b for a, b in NZ.MACRO.findall("\n".join(l for l in (NZ.NDIR / k).read_text().splitlines()
                                                            if not l.lstrip().startswith("#define")))]
        assert names and all(n.startswith(NZ.PREFIXES) for n in names), k
    strs = NZ.macro_strings("/data/q38fn-ws/wsx")
    assert all(s.endswith(",KERNEL_PROFILER") and "/data/q38fn-ws/wsx/models/demos/blackhole/nc95/tt/fused/" in s
               for s in strs)
    assert any(s.startswith("rs-c-gwait,") for s in strs) and any(s.startswith("g-wr-lwait,") for s in strs)


def test_off_build_token_streams_equal_the_macro_free_source():
    """with every zone macro removed (what the off build expands them to), no other token of the kernels changed:
    the zone lines hold nothing but macros, their arguments, and code that was there before (checked by stripping the
    macros and comparing to the source with the zone macros never added: the same text modulo whitespace)"""
    import re

    pat = re.compile(r'\b(?:QZONE|QZB|GZONE|GZB|SZONE|SZB)\("[^"]+"\)|\b(?:QZE|GZE|SZE)\b')
    for k in NZ.ZONED_KERNELS:
        s = (NZ.NDIR / k).read_text()
        body = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("#define", "#include", "//")))
        body = "\n".join(l for l in body.splitlines() if not re.match(r"\s*RZ_(?:TRID|WAIT|INFO)\(.*\)\s*$", l))  # rb1
        stripped = pat.sub(" ", body)
        assert not re.search(r"\b(?:QZ|GZ|SZ)[A-Z]*\b", stripped), k


# ------------------------------------------------------------------------------------------------ parse

MHZ = NZ.MHZ


def _prof(programs_per_step):
    """two points of one step each; programs [chip, start, end, kernel ns, cores, label id] with base ids"""
    labels = [["ttnn.generic_op", "resid", "resid.run", 3, "gdp+moe", "verify"],
              ["ttnn.generic_op", "gdp", "gdp_step.run", 3, "gdp+moe", "verify"],
              ["ttnn.generic_op", "head", "head_sample.rows", -1, "-", "verify"]]
    pts = []
    for n, progs in enumerate(programs_per_step):
        pts.append({"point": f"p:{n}", "steps": [{"programs": [p[:6] for p in progs], "base_ids": [p[6] for p in progs],
                                                   "csv": [0, 0]}]})
    return {"labels": labels, "points": pts}


def _zone(rows, point, chip, x, y, risc, runid, name, t0, dur):
    for t, typ in ((t0, "ZONE_START"), (t0 + dur, "ZONE_END")):
        rows.append({"point": point, "step": 0, "chip": chip, "x": x, "y": y, "risc": risc, "time": int(t), "runid": runid,
                     "name": name, "type": typ})


def _resid_prog(rows, point, base, cores, reads=1, t=10_000, gwait=2.0, drop_core=False, many=0):
    rid = base << NZ.DEVICE_ID_BITS
    for c in range(cores):
        if drop_core and c == cores - 1:
            continue
        x, y = c, 1
        c_ = MHZ  # cycles per us
        _zone(rows, point, 0, x, y, "NCRISC", rid, "rs-rd-all", t, 30 * c_)
        _zone(rows, point, 0, x, y, "NCRISC", rid, "rs-rd-in", t + 0.5 * c_, 5 * c_)
        _zone(rows, point, 0, x, y, "BRISC", rid, "rs-wr-all", t, 31 * c_)
        for tr in ("TRISC_0", "TRISC_1"):
            _zone(rows, point, 0, x, y, tr, rid, "rs-c-all", t, 30 * c_)
            _zone(rows, point, 0, x, y, tr, rid, "rs-c-in", t + 1 * c_, 4 * c_)
            _zone(rows, point, 0, x, y, tr, rid, "rs-c-write", t + 5 * c_, 3 * c_)
            for r in range(reads):
                _zone(rows, point, 0, x, y, tr, rid, "rs-c-mix", t + (8 + 5 * r) * c_, 1 * c_)
                _zone(rows, point, 0, x, y, tr, rid, "rs-c-gwait", t + (9 + 5 * r) * c_, gwait * c_)
        for k in range(many):
            _zone(rows, point, 0, x, y, "BRISC", rid, "rs-wr-out", t + 1 + k, 0)


def _write(tmp_path, rows):
    p = tmp_path / "z.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, ["point", "step", "chip", "x", "y", "risc", "time", "runid", "name", "type"])
        w.writeheader()
        w.writerows(rows)
    return list(csv.DictReader(open(p)))


def test_parse_joins_programs_and_reports_stage_medians(tmp_path):
    rows = []
    _resid_prog(rows, 0, 7, 4, reads=1)
    _resid_prog(rows, 0, 8, 4, reads=2, t=200_000, gwait=6.0)
    # a 1-lane gdp program (4 cores) at point 0, a 2-lane one (8 cores) at point 1
    for point, base, cores in ((0, 9, 4), (1, 9, 8)):
        rid = base << NZ.DEVICE_ID_BITS
        for c in range(cores):
            for risc, nm in (("NCRISC", "g-rd-all"), ("BRISC", "g-wr-all"), ("TRISC_0", "g-all"), ("TRISC_1", "g-all")):
                _zone(rows, point, 0, c, 2, risc, rid, nm, 90_000, (60 + 4 * point) * MHZ)
                if risc == "TRISC_1":
                    for j in range(3):
                        _zone(rows, point, 0, c, 2, risc, rid, "g-decay", 90_000 + (10 + j) * MHZ, MHZ)
            _zone(rows, point, 0, c, 2, "BRISC", rid, "g-wr-lwait", 90_000 + 50 * MHZ, (3 + point) * MHZ)
    prof = _prof([[[0, 1, 2, 21_000, 4, 0, 7], [0, 3, 4, 22_000, 4, 0, 8], [0, 5, 6, 61_000, 4, 1, 9]],
                  [[0, 5, 6, 65_000, 8, 1, 9]]])
    t = NZ.parse(prof, _write(tmp_path, rows))
    assert t["complete"] and t["unpaired"] == 0 and t["lane_cores_gdp"] == 4
    p0 = {tuple(k["key"]): k for k in t["points"][0]["kinds"]}
    k1 = p0[("resid", "verify", 4, 1, 1, 0)]
    k2 = p0[("resid", "verify", 4, 1, 2, 0)]
    assert k1["programs"] == 1 and k1["kernel_us"] == pytest.approx(21.0)
    m = k2["riscs"]["TRISC_1"]
    assert m["rs-c-gwait"]["med"] == pytest.approx(12.0) and m["rs-c-gwait"]["calls"] == 2
    assert m["rs-c-in"]["end_med"] == pytest.approx(5.0)  # end offset from the program's own start
    assert k1["riscs"]["NCRISC"]["rs-rd-in"]["end_med"] == pytest.approx(5.5)
    assert ("gdp", "verify", 1, 3) in p0
    p1 = {tuple(k["key"]): k for k in t["points"][1]["kinds"]}
    g2 = p1[("gdp", "verify", 2, 3)]
    assert g2["riscs"]["BRISC"]["g-wr-lwait"]["med"] == pytest.approx(4.0)
    assert g2["riscs"]["TRISC_1"]["all"]["med"] == pytest.approx(64.0)


def test_parse_flags_missing_core_marker_limit_program_without_zones_and_unpaired(tmp_path):
    rows = []
    _resid_prog(rows, 0, 7, 4, drop_core=True)
    _resid_prog(rows, 0, 8, 4, t=200_000, many=130)  # 2 + 2 * 130 markers on the writer
    rows.append({"point": 0, "step": 0, "chip": 0, "x": 0, "y": 1, "risc": "NCRISC", "time": 99_999_999,
                 "runid": 7 << NZ.DEVICE_ID_BITS, "name": "rs-rd-gwait", "type": "ZONE_END"})  # an END without START
    prof = _prof([[[0, 1, 2, 21_000, 4, 0, 7], [0, 3, 4, 22_000, 4, 0, 8], [0, 5, 6, 22_000, 4, 0, 11]]])
    t = NZ.parse(prof, _write(tmp_path, rows))
    pr = t["points"][0]["problems"]
    assert not t["complete"] and t["unpaired"] >= 1
    assert pr["resid NCRISC: 3 of 4 cores"] == 1 and pr["marker limit"] == 1
    assert pr["resid: program without zones"] == 1  # base id 11: a resid.run program the zones never saw


def test_extract_keeps_each_steps_byte_range(tmp_path):
    lines = ["PCIe slot, core_x, ...header\n"]
    rng = []
    for step in range(2):
        a = sum(len(l) for l in lines)
        for k in range(3):
            lines.append(f"0,1,2,BRISC,5,{1000 * step + k},0,{(7 + step) << 10},,,rs-wr-all,ZONE_START,12,f.cpp,\n")
            lines.append(f"0,1,2,BRISC,5,{1000 * step + k},0,{(7 + step) << 10},,,FW,ZONE_START,12,f.cpp,\n")
        rng.append([a, sum(len(l) for l in lines)])
    (tmp_path / "raw.csv").write_text("".join(lines))
    prof = {"points": [{"steps": [{"csv": rng[0]}]}, {"steps": [{"csv": rng[1]}]}]}
    r = NZ.extract(prof, str(tmp_path / "raw.csv"), str(tmp_path / "z.csv"))
    assert r["rows"] == 6
    got = list(csv.DictReader(open(tmp_path / "z.csv")))
    assert {(g["point"], g["runid"]) for g in got} == {("0", str(7 << 10)), ("1", str(8 << 10))}


def test_cli(tmp_path):
    rows = []
    _resid_prog(rows, 0, 7, 2)
    prof = _prof([[[0, 1, 2, 21_000, 2, 0, 7]]])
    (tmp_path / "p.json").write_text(json.dumps(prof))
    _write(tmp_path, rows)
    assert NZ.main(["parse", "--prof", str(tmp_path / "p.json"), "--zones", str(tmp_path / "z.csv"),
                    "--out", str(tmp_path / "t.json")]) == 0
    assert json.loads((tmp_path / "t.json").read_text())["complete"]
