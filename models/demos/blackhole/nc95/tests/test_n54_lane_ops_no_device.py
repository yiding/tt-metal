# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 S3b's device op limits for 3 and 4 packed spec lanes (K = 2, R = 3 verify rows per lane:
9 and 12 rows): gdp_step's core layout, kv_write's lane groups, spec_ctl's limits and experts_idx's 12 rows. The
kernels themselves run on the simulator (tools/n54_lane_ops_check.py)."""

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
