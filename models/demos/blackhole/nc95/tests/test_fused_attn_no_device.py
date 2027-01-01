# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode's sparse attention (tt/fused/sparse_attend) without a device: the rows that it takes, and its teams of cores."""

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt.decode import SPEC_DEPTH  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA  # noqa: E402



def test_every_core_has_one_place():
    at = SA.rust.places(11, 10)  # p150's grid
    assert sorted(at) == [(x, y) for x in range(11) for y in range(10)]
    for cols, rows in ((11, 8), (37, 3)):  # too few cores, and a grid where steps of 37 don't come to all
        with pytest.raises(ValueError, match="no places"):
            SA.rust.places(cols, rows)


def test_constants_are_the_kernels():
    text = open(SA.rust.ATTEND).read()
    for line in (f"const TEAM: usize = {SA.rust.TEAM};", f"const TEAMS: u32 = {SA.rust.TEAMS};", f"const CALLS: usize = {SA.rust.CALLS};", f"const HEADS: u32 = {SA.rust.HEADS};",
                 f"const KEYS: u32 = {SA.TOPK};"):
        assert line in text, line


def test_decoder_rows_covered():
    # plain 1, chain 1, verify / draft depth + 1
    for depth in range(0, max(SPEC_DEPTH, 3) + 1):
        assert depth + 1 <= SA.ROWS_MAX
