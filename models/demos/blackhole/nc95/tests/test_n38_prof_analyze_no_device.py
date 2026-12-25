# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tools/n38_prof_analyze: per-layer spans, idle and the op listing's gaps."""

import json
import sys

from models.demos.blackhole.nc95.tools import n38_prof_analyze as A


def _arm(path, cached_gap):
    labels = [["ttnn.a", "c", "s", 0, "k", "-"], ["ttnn.b", "c", "s", 1, "k", "-"], ["ttnn.c", "c", "s", 2, "k", "-"]]
    progs = [[0, 0, 100, 100, 1, 0], [0, 100, 200, 100, 1, 1], [0, 200 + cached_gap, 300 + cached_gap, 100, 1, 1],
             [0, 300 + cached_gap, 400 + cached_gap, 100, 1, 2], [1, 0, 5, 5, 1, 0]]
    d = {"labels": labels, "prof": {b: {"steps": [{"programs": progs}]} for b in ("rows1", "rows3")},
         "cached_blocks": [1] if cached_gap else None}
    json.dump(d, open(path, "w"))


def test_layer_spans_idle_and_gaps(tmp_path, monkeypatch, capsys):
    _arm(tmp_path / "off.json", 0)
    _arm(tmp_path / "on.json", 50000)
    monkeypatch.setattr(sys, "argv", ["x", "--off", str(tmp_path / "off.json"), "--on", str(tmp_path / "on.json"),
                                      "--json", str(tmp_path / "r.json")])
    A.main()
    r = json.load(open(tmp_path / "r.json"))
    L1 = r["rows1"]["layers"]["1"]
    assert L1["off"][0] == 0.2 and abs(L1["on"][0] - 50.2) < 1e-9 and abs(L1["on"][3] - 50.0) < 1e-9
    assert r["rows1"]["step"]["on"]["idle_us"] == 50.0 and r["rows1"]["step"]["off"]["idle_us"] == 0.0
    gaps = [x["gap_us"] for x in r["listing"]["rows1"]["on"]]
    assert gaps == [0.0, 50.0] and r["cached_blocks"] == [1]
