# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx's core order (NC95_XIDX_ORDER): on by default with 2 w2 units ahead and merged ranges, the same 96 cores, no other grid touched."""

import os
from types import SimpleNamespace

import pytest


def _cells(n, width):
    return [SimpleNamespace(x=i % width, y=i // width) for i in range(n)]


def test_order_is_a_permutation_of_the_served_cores():
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    if "NC95_XIDX_ORDER" not in os.environ:
        assert XI.ORDER == 1
    if "NC95_XIDX_W2_SLOTS" not in os.environ:
        assert XI.W2_SLOTS == 2
    if "NC95_XIDX_RECTS" not in os.environ:
        assert XI.RECTS == 1
    cs = _cells(96, 11)
    out = XI.ordered(cs)
    assert sorted(XI.CORE_ORDER) == list(range(96))
    assert {(c.x, c.y) for c in out} == {(c.x, c.y) for c in cs} and [(c.x, c.y) for c in out] != [(c.x, c.y) for c in cs]


@pytest.mark.parametrize("n,width", [(96, 12), (96, 8), (64, 11)])
def test_other_shapes_stay(n, width):
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    cs = _cells(n, width)
    assert XI.ordered(cs) is cs


def test_link_cores_do_not_depend_on_the_order():
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI
    from models.demos.blackhole.nc95.tt.fused import line_gather as LG

    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    cs = _cells(96, 11)
    at = lambda c: [(int(t.x), int(t.y)) for t in LG.transport_cores(mesh, exclude=c)]  # noqa: E731
    assert at(cs) == at(XI.ordered(cs)) == [(10, 9), (9, 9)]
