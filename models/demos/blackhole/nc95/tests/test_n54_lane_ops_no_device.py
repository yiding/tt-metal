# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 S3b's device op limits for 3 and 4 packed spec lanes (K = 2, R = 3 verify rows per lane:
9 and 12 rows): gdp_step's core layout, spec_ctl's limits and experts_idx's 12 rows (kv_write takes four lanes in one
program: test_small_rust_no_device.py). The kernels themselves run on the simulator (tools/small_rust_check.py)."""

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


def test_gdp_cores_four_lanes_are_four_rectangles():
    """96 cores don't fit 8 wide in 10 rows. A lane's program has kernels of its own, so what is sent is one set of kernels per rectangle of a lane."""
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    n = 4 * H * 2
    xy = _xy(gdp_step.cores_for(n, GRID))
    assert len(set(xy)) == n == 96
    assert all(0 <= x < 11 and 0 <= y < 10 for x, y in xy)
    boxes = [(0, 1, 8, 3), (0, 4, 8, 3), (0, 7, 8, 3), (8, 1, 3, 8)]  # x, y, width, height
    for lane, (x, y, w, h) in enumerate(boxes):
        assert xy[24 * lane : 24 * lane + 24] == [(x + i, y + j) for i in range(w) for j in range(h)]
    # the cores of line_gather's links and its staging, the last two of the bottom row, stay free
    assert not {(9, 9), (10, 9)} & set(xy)


def test_gdp_cores_other_numbers_full_width():
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    assert _xy(gdp_step.cores_for(100, GRID)) == [(h % 11, h // 11) for h in range(100)]


def test_gdp_cores_grid_assert():
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    gdp_step.cores_for(110, GRID)
    with pytest.raises(AssertionError, match="grid"):
        gdp_step.cores_for(111, GRID)


# --- 2. spec_ctl: the kernel's real limits ---------------------------------------------------------------------------


@pytest.mark.parametrize("lanes,k,ok", [(1, 2, True), (2, 2, True), (3, 2, True), (4, 2, True), (2, 3, True),
                                        (4, 3, True), (5, 3, False), (5, 2, True), (6, 2, False), (4, 4, False), (8, 1, True),
                                        (0, 2, False)])
def test_spec_ctl_fits(lanes, k, ok):
    from models.demos.blackhole.nc95.tt.fused import spec_ctl

    assert spec_ctl.fits(lanes, k + 1, k) is ok
    assert not spec_ctl.fits(lanes, k + 2, k)  # R = k + 1 only


def test_spec_ctl_kernel_layout_matches_fits():
    """the kernel's words: lane l's drafts from l * K below the pick counter (word 31), its accepted count at record word 32 + l below the
    picks from 48 + l * K inside the record of 64, one-hot rows l * R + r in the first 16 rows of a tile, pages of ids with room for 16"""
    src = (FUSED / "spec_ctl" / "kernels" / "ctl.rs").read_text()
    for line in ("const PICKED: u32 = 31;", "const ACCEPTED: u32 = 32;", "const PICKS: u32 = 48;", "const PAGE: u32 = 16;", "Record    = 3, Line<U32, 64>",
                 "assert!(LANES > 0 && ROWS > 1 && ALL <= 16 && LANES * DRAFTS <= 16)"):
        assert line in src, line
    from models.demos.blackhole.nc95.tt.fused import spec_ctl

    assert spec_ctl.REC_WORDS == 64
    for lanes in range(1, 9):
        for k in range(1, 8):
            if spec_ctl.fits(lanes, k + 1, k):
                assert lanes * k <= 31 and 32 + lanes <= 48 and 48 + lanes * k <= 64  # words
                assert lanes * (k + 1) <= 16  # face-0 rows, idx page words


# --- 3. experts_idx: 12 rows in one program, 13..16 in 8-row pieces --------------------------------------------------


def test_experts_idx_rows_and_kernel_limits():
    from models.demos.blackhole.nc95.tt.fused import experts_idx, line_gather

    assert experts_idx.MAX_ROWS == 12 and line_gather.MAX_ROWS >= 12
    # the kernel's lists follow from its number of rows; a slot's group is a byte with 255 for "none"
    src = (FUSED / "experts_idx" / "kernels" / "experts_idx.rs").read_text()
    assert "const K: u32 = 10;" in src and "const SLOTS: u32 = ROWS * K;" in src and "const NONE: u8 = 255;" in src
    assert experts_idx.MAX_ROWS * 10 < 255


def test_moe_runs_twelve_rows_in_one_program(monkeypatch):
    """moe.experts_slots: <= 12 rows -> one experts_idx program (with rows / gather as at <= 8); 13..16 -> 8-row
    pieces as before"""
    from models.demos.blackhole.nc95.tt import moe
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    calls = []
    monkeypatch.setattr(experts_idx, "run", lambda lat, ids, w, *a, **kw: calls.append((lat.rows, kw)) or "out")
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
    m.ops, m.d, m.k, m.w1, m.w2 = Ops(), D(), 10, None, None
    for c in (1, 8, 9, 12):
        calls.clear()
        assert m.experts_slots(_T(c), None, None, rows=True) == "out"
        assert [r for r, _ in calls] == [c] and calls[0][1]["rows_out"] is True
    for c, pieces in ((13, [8, 5]), (16, [8, 8])):
        calls.clear()
        assert m.experts_slots(_T(c), None, None) == "cat"
        assert [r for r, _ in calls] == pieces
