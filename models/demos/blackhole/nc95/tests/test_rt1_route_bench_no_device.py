# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""RT1: the moe_route zone build (NC95_ROUTE_ZONES) only adds the ROUTE_ZONES define to the three multi-core kernels
(off: the build is unchanged, test_segments' pinned arguments), and tools/rt1_route_bench's zone table: calls split
per core in time order into the plan's blocks, the merge core found by r-wr-merge, the warm call dropped."""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_segments_no_device import _route_fakes  # noqa: E402
from models.demos.blackhole.nc95.tools import rt1_route_bench as RB  # noqa: E402


@pytest.mark.parametrize("zones", [False, True])
def test_zone_build_only_adds_the_define(monkeypatch, zones):
    from models.demos.blackhole.nc95.tt.fused import moe_route as MR

    got = {}
    T_ = _route_fakes(monkeypatch, got)
    lg, bias, off = T_("lg", (1, 1, 3, 512)), T_("bias", (1, 1, 32, 512)), T_("off", (1, 1, 1, 8))
    monkeypatch.setattr(MR, "ZONES", False)
    MR.run(lg, bias, off, k=10, e_local=256, scale=3.16, cores=16, dense=False)
    base = got["desc"]
    monkeypatch.setattr(MR, "ZONES", zones)
    MR.run(lg, bias, off, k=10, e_local=256, scale=3.16, cores=16, dense=False)
    (r, w, c), cbs, sems = got["desc"]
    (r0, w0, c0), cbs0, sems0 = base
    assert cbs == cbs0 and sems == sems0 and w[:3] == w0[:3] and c[:3] == c0[:3] and r[:2] == r0[:2]
    z = [("ROUTE_ZONES", "1")] if zones else []
    assert list(w[3]) == list(w0[3]) + z and r[2] == (z or None) and r0[2] is None


def _write_csv(path, blocks, cores=16, merge=(1, 1)):
    rows, t = [], 1000
    for b in blocks:
        for i in range(b["calls"]):
            for k in range(cores):
                x, y = 1 + k % 8, 1 + k // 8
                is_merge = (x, y) == merge
                for risc, zs in (("BRISC", ["r-wr-all", "r-wr-scan"] + (["r-wr-merge"] if is_merge else [])),
                                 ("TRISC_0", ["r-cp-all", "r-cp-keys"])):
                    s = t
                    rows.append([0, x, y, risc, 0, s, 0, 0, 0, 0, zs[0], "ZONE_START"])
                    for n, z in enumerate(zs[1:]):
                        d = 135 * (n + 1) * b["rows"] * (2 if i == 0 else 1)  # warm call slower
                        rows.append([0, x, y, risc, 0, s + 10, 0, 0, 0, 0, z, "ZONE_START"])
                        rows.append([0, x, y, risc, 0, s + 10 + d, 0, 0, 0, 0, z, "ZONE_END"])
                        s += 10 + d
                    rows.append([0, x, y, risc, 0, s + 5, 0, 0, 0, 0, zs[0], "ZONE_END"])
            t += 100000
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def test_zone_table_splits_blocks_and_roles(tmp_path):
    plan = {"blocks": [{"arm": "plain", "rows": 3, "calls": 3}, {"arm": "remap", "rows": 12, "calls": 3}]}
    p = tmp_path / "z.csv"
    _write_csv(p, plan["blocks"])
    out = RB.rt1_route_zones(str(p), plan)
    assert out["blocks_ok"] and out["cores"] == 16 and out["calls_per_core"] == [6] and out["unpaired"] == 0
    m3 = out["zones"]["plain/3"]["merge/BRISC"]
    assert m3["r-wr-scan"]["med"] == pytest.approx(135 * 3 / RB.MHZ, abs=1e-3)  # the warm call (2x) dropped
    assert m3["r-wr-merge"]["n"] == 2 and "r-wr-merge" not in out["zones"]["plain/3"]["worker/BRISC"]
    assert out["zones"]["remap/12"]["worker/BRISC"]["r-wr-scan"]["n"] == 15 * 2
    assert out["zones"]["remap/12"]["merge/TRISC_0"]["r-cp-keys"]["med"] == pytest.approx(135 * 12 / RB.MHZ, abs=1e-3)


def test_zone_table_flags_a_missing_call(tmp_path):
    plan = {"blocks": [{"arm": "plain", "rows": 3, "calls": 3}]}
    p = tmp_path / "z.csv"
    _write_csv(p, [{"arm": "plain", "rows": 3, "calls": 2}])
    assert not RB.rt1_route_zones(str(p), plan)["blocks_ok"]


def test_parse_cli(tmp_path):
    plan = {"blocks": [{"arm": "plain", "rows": 3, "calls": 2}]}
    p, pl, o = tmp_path / "z.csv", tmp_path / "plan.json", tmp_path / "o.json"
    _write_csv(p, plan["blocks"])
    pl.write_text(json.dumps(plan))
    assert RB.main(["--parse", str(p), "--plan", str(pl), "--out", str(o)]) == 0
    assert json.loads(o.read_text())["blocks_ok"]
