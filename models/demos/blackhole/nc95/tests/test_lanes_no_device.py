# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N13 lanes plumbing: the per-lane context cap, the default lane count, the per-lane bucket
policy and the driver's emit / done rules (imports ttnn; opens no device)."""

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt.decode import bucket  # noqa: E402
from models.demos.blackhole.nc95.tt.lanes import LaneDriver  # noqa: E402


def test_default_one_lane():
    assert M.LANES == 1 or __import__("os").environ.get("NC95_LANES")


def test_lane_ctx_cap_refused_before_load():
    with pytest.raises(ValueError):
        M.NC95Device(None, max_ctx=M.LANE_MAX_CTX + 32, lanes=2)


def test_lane_buckets_are_b1_buckets():
    # each lane keys its attention by its own B=1 bucket (lanes.py docstring)
    smax = 131072
    ps, R = [300, 5000], 3
    assert tuple(bucket(p + R, smax) for p in ps) == (512, 8192)


def test_emit_and_done():
    seq = {"gen": [5], "max_new": 3}
    LaneDriver._emit(LaneDriver, seq, [7, 8, 9])
    assert seq["gen"] == [5, 7, 8] and LaneDriver._done(seq)
    seq = {"gen": [5], "max_new": 10}
    LaneDriver._emit(LaneDriver, seq, [2, 4])
    assert seq["gen"] == [5, 2] and LaneDriver._done(seq)  # EOS ends the sequence
