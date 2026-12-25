# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 S3b's device op limits for 3 and 4 packed spec lanes (K = 2, R = 3 verify rows per lane:
9 and 12 rows): gdp_step's core layout, kv_write's lane groups, spec_ctl's limits and experts_idx's 12 rows. The
kernels themselves run on the simulator (tools/n54_lane_ops_check.py)."""

import re
from pathlib import Path

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import runtime as RT  # noqa: E402

FUSED = Path(RT.__file__).resolve().parent / "fused"
GRID = ttnn.CoreCoord(11, 10)  # the p150 compute grid (110 cores)
H, R, K = 12, 3, 2  # gdp heads per card, verify rows and drafts per lane


# --- 1. gdp_step: B * H * dvs cores, over the full grid width when 8 wide runs off the grid -----------------------


def _xy(cores):
    return [(int(c.x), int(c.y)) for c in cores]


@pytest.mark.parametrize("B", [1, 2, 3])
@pytest.mark.parametrize("dvs", [1, 2])
def test_gdp_cores_unchanged_to_three_lanes(B, dvs):
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    n = B * H * dvs
    assert _xy(gdp_step.cores_for(n, GRID)) == [(h % 8, h // 8) for h in range(n)]  # the N13 layout
    assert _xy(gdp_step.cores_for(n)) == [(h % 8, h // 8) for h in range(n)]


def test_gdp_cores_four_lanes_full_width():
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    n = 4 * H * 2
    xy = _xy(gdp_step.cores_for(n, GRID))
    assert len(set(xy)) == n == 96
    assert all(0 <= x < 11 and 0 <= y < 10 for x, y in xy)
    assert xy == [(h % 11, h // 11) for h in range(n)]
    assert max(y for _, y in xy) == 8  # 9 rows: the bottom grid row stays free


def test_gdp_cores_grid_assert():
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    gdp_step.cores_for(110, GRID)
    with pytest.raises(AssertionError, match="grid"):
        gdp_step.cores_for(111, GRID)


# --- 2. kv_write.run_lanes: consecutive lane groups that fit the grid ------------------------------------------------


UNITS = 36  # one DSA lane's column tiles (S3b inventory, note 10.13 A): every kv_write pair's x width / 32


class _X:
    def __init__(self, w):
        self.shape = (1, 1, 32, w)


def test_kv_units_count_column_tiles():
    from models.demos.blackhole.nc95.tt.fused import kv_write

    pairs = [(_X(512), None), (_X(256), None), (_X(128), None, 0), (_X(256), None, 0)]
    assert kv_write._units(pairs) == 16 + 8 + 4 + 8


@pytest.mark.parametrize("lanes,groups", [(1, [[0]]), (2, [[0, 1]]), (3, [[0, 1, 2]]), (4, [[0, 1, 2], [3]])])
def test_kv_lane_groups(lanes, groups):
    from models.demos.blackhole.nc95.tt.fused import kv_write

    assert kv_write.lane_groups([UNITS] * lanes, 110) == groups


def test_kv_lane_groups_keep_order_and_refuse_a_lane_over_the_grid():
    from models.demos.blackhole.nc95.tt.fused import kv_write

    g = kv_write.lane_groups([50, 50, 20, 70, 40], 110)
    assert g == [[0, 1], [2, 3], [4]] and sum(g, []) == list(range(5))
    with pytest.raises(AssertionError, match="one lane"):
        kv_write.lane_groups([36, 111], 110)


def test_kv_run_lanes_one_program_while_it_fits(monkeypatch):
    """run_lanes calls the unchanged N13 body once with every lane while they fit, else once per group, in order"""
    from models.demos.blackhole.nc95.tt.fused import kv_write

    class Dev:
        def compute_with_storage_grid_size(self):
            return GRID

    class X(_X):
        def device(self):
            return Dev()

    calls = []
    monkeypatch.setattr(kv_write, "_run_group", lambda lanes, rows: calls.append(([l[2] for l in lanes], rows)) or len(calls))
    pairs = [(X(32 * UNITS), None)]
    for n, want in ((3, [([0, 3, 6], 3)]), (4, [([0, 3, 6], 3), ([9], 3)])):
        calls.clear()
        out = kv_write.run_lanes([(pairs, None, l * R) for l in range(n)], R)
        assert calls == want and out == len(want)


# --- 3. spec_ctl: the kernel's real limits ---------------------------------------------------------------------------


@pytest.mark.parametrize("lanes,k,ok", [(1, 2, True), (2, 2, True), (3, 2, True), (4, 2, True), (2, 3, True),
                                        (4, 3, True), (5, 3, False), (5, 2, True), (6, 2, False), (4, 4, False), (8, 1, True),
                                        (0, 2, False)])
def test_spec_ctl_fits(lanes, k, ok):
    from models.demos.blackhole.nc95.tt.fused import spec_ctl

    assert spec_ctl.fits(lanes, k + 1, k) is ok
    assert not spec_ctl.fits(lanes, k + 2, k)  # R = k + 1 only


def test_spec_ctl_kernel_layout_matches_fits():
    """the kernel's words: drafts l*K + n below the pick counter (word 31), a_l at record word 32 + l below the picks
    at 48 + l*K + n inside the 64-word record, one-hot / pair rows l*R + r in face 0 (16 rows), idx pages 16 words"""
    src = (FUSED / "spec_ctl" / "kernels" / "ctl.cpp").read_text()
    for pat in (r"dr\[31\]", r"rc\[32 \+ l\]", r"rc\[48 \+ l \* K \+ n\]", r"o_rec = o_drafts \+ 128;\s+// 256 bytes",
                r"oh\[\(l \* R \+ a\) \* 16\]", r"small = 64"):
        assert re.search(pat, src), pat
    from models.demos.blackhole.nc95.tt.fused import spec_ctl

    assert spec_ctl.REC_WORDS == 64
    for lanes in range(1, 9):
        for k in range(1, 8):
            if spec_ctl.fits(lanes, k + 1, k):
                assert lanes * k <= 31 and 32 + lanes <= 48 and 48 + lanes * k <= 64  # words
                assert lanes * (k + 1) <= 16  # face-0 rows, idx page words


# --- 4. experts_idx: 12 rows in one program, 13..16 in 8-row pieces --------------------------------------------------


def test_experts_idx_rows_and_kernel_limits():
    from models.demos.blackhole.nc95.tt.fused import experts_idx, line_gather

    assert experts_idx.MAX_ROWS == 12 and line_gather.MAX_ROWS >= 12
    kd = FUSED / "experts_idx" / "kernels"
    reader, writer, cbs = ((kd / n).read_text() for n in ("reader.cpp", "writer.cpp", "cbs.h"))
    max_slots = int(re.search(r"max_slots = (\d+);", cbs).group(1))
    map_offset = int(re.search(r"map_offset = (\d+);", reader).group(1))
    assert "T <= 16" in reader and "T <= 16" in writer
    for k in (6, 8, 10):  # nc95 routes 10 experts per row (S = 120 at 12 rows)
        T = experts_idx.MAX_ROWS
        S = T * k
        assert S <= max_slots and (2 * S + 63) // 64 * 64 <= map_offset, (T, k)


def test_moe_runs_twelve_rows_in_one_program(monkeypatch):
    """moe.experts_slots: <= 12 rows -> one experts_idx program (with rows / gather as at <= 8); 13..16 -> 8-row
    pieces as before"""
    from models.demos.blackhole.nc95.tt import moe
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    calls = []
    monkeypatch.setattr(experts_idx, "run", lambda lat, ids, w, *a, **kw: calls.append((lat.rows, kw)) or "out")
    monkeypatch.setattr(moe, "_sparse_cfg", lambda *a, **kw: None)
    monkeypatch.setattr(moe.ttnn, "slice", lambda t, a, b: _T(b[2] - a[2]) if hasattr(t, "rows") else t)
    monkeypatch.setattr(moe.ttnn, "deallocate", lambda t: None)
    monkeypatch.setattr(moe.ttnn, "concat", lambda ts, dim: "cat")

    class _T:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (1, 1, rows, 3072)

    class D:
        expert_hidden, latent, relu2_clamp = 1024, 3072, 16.0

    class Ops:
        tp = 2

    m = object.__new__(moe.MoELayer)
    m.ops, m.d, m.k, m.cfg, m.banked, m.w1, m.w2 = Ops(), D(), 10, {}, True, None, None
    for c in (1, 8, 9, 12):
        calls.clear()
        assert m.experts_slots(_T(c), None, None, rows=True) == "out"
        assert [r for r, _ in calls] == [c] and calls[0][1]["rows_out"] is True
    for c, pieces in ((13, [8, 5]), (16, [8, 8])):
        calls.clear()
        assert m.experts_slots(_T(c), None, None) == "cat"
        assert [r for r, _ in calls] == pieces
