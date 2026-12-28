# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx's core order (rust.CORE_ORDER): the cores of the grid's first rows, no other grid touched, and the best that the search finds."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import xidx_order_search as S
from models.demos.blackhole.nc95.tt.fused import line_gather as LG
from models.demos.blackhole.nc95.tt.fused.experts_idx import rust


def _cells(n, width):
    return [SimpleNamespace(x=i % width, y=i // width) for i in range(n)]


WIDE = pytest.mark.parametrize("wide", [rust.WHOLE, rust.HALF])


@WIDE
def test_order_is_a_permutation_of_the_same_cores(wide):
    cs = _cells(96, 11)
    out = rust.ordered(cs, wide)
    assert sorted(rust.CORE_ORDERS[wide]) == list(range(96)) and out == [cs[w] for w in rust.CORE_ORDERS[wide]] and out != cs


@pytest.mark.parametrize("n,width", [(96, 12), (96, 8), (64, 11)])
def test_other_shapes_stay(n, width):
    cs = _cells(n, width)
    assert rust.ordered(cs) is cs


def test_link_cores_do_not_depend_on_the_order():
    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    cs = _cells(96, 11)
    at = lambda c: [(int(t.x), int(t.y)) for t in LG.transport_cores(mesh, exclude=c)]  # noqa: E731
    assert at(cs) == at(rust.ordered(cs)) == [(10, 9), (9, 9)]


def test_the_parts_of_the_search():
    """what the search counts is what core_args gives out"""
    parts = S.served_parts()
    units = [r for reads in parts.reads for r in reads]
    assert [sum(1 for p, b, _ in units if (p, b) == (q, bank)) for q in (0, 1) for bank in range(8)] == [16] * 8 + [12] * 8
    # h goes to the 24 cores of the quarter, of which the sender is one
    assert sum(n for *_, n in parts.sends) == (64 * 24 - 64) * 8 * 2048 + 72 * 4096
    assert [i for i, reads in enumerate(parts.reads) if len(reads) == 3] == [i for i in range(96) if i % 24 < 16]


def test_the_parts_of_the_search_with_half_experts():
    parts = S.served_parts(rust.HALF)
    units = [r for reads in parts.reads for r in reads]
    assert [sum(1 for p, b, _ in units if (p, b) == (q, bank)) for q in (0, 1) for bank in range(8)] == [8] * 8 + [12] * 8
    # half of the bytes that a whole expert has, and h goes once around in place of twice
    assert 2 * sum(n for *_, n in units) == sum(n for reads in S.served_parts().reads for *_, n in reads)
    assert sum(n for *_, n in parts.sends) == (64 * 24 - 64) * 4 * 2048 + 72 * 4096


@WIDE
def test_the_table_is_searched_for_the_parts_as_they_are(wide):
    """If this fails after a change of what a part does: search again (tools/xidx_order_search.py), then measure on the cards. The kernel
    once had a table that was made for other parts, and nobody noticed."""
    parts = S.served_parts(wide)
    found = [S.busiest(parts, S.find(parts, seed)) for seed in range(2)]
    w1, w2, _ = S.busiest(parts, rust.CORE_ORDERS[wide])
    assert w1 + w2 <= min(a + b for a, b, _ in found) + 1e-9, ((w1, w2), found)


def test_the_test_above_would_have_seen_it():
    parts = S.served_parts()
    (a1, a2, _), (b1, b2, _) = S.busiest(parts, range(96)), S.busiest(parts, rust.CORE_ORDER)
    assert a1 + a2 > b1 + b2 + 0.5
