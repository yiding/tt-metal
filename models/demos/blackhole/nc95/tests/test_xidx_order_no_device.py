# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx's core order (NC95_XIDX_ORDER): on by default with 2 w2 units ahead and merged ranges, the same 96 cores, no other grid touched."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import xidx_order_search as S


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


@pytest.fixture
def rust(monkeypatch):
    from models.demos.blackhole.nc95.tt.fused.experts_idx import rust

    monkeypatch.setattr(rust, "ORDER", 1)
    return rust


def test_the_rust_order_is_the_same_cores_and_0_is_the_way_back(rust, monkeypatch):
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI
    from models.demos.blackhole.nc95.tt.fused import line_gather as LG

    cs = _cells(96, 11)
    served, mesh = XI.ordered(cs), SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    out = rust.ordered(cs, served)
    assert sorted(rust.CORE_ORDER) == list(range(96)) and out == [cs[w] for w in rust.CORE_ORDER] and out != served
    assert [(int(t.x), int(t.y)) for t in LG.transport_cores(mesh, exclude=out)] == [(10, 9), (9, 9)]
    for n, width in ((96, 12), (96, 8), (64, 11)):  # other shapes keep what they have
        other = _cells(n, width)
        assert rust.ordered(other, other) is other
    monkeypatch.setattr(rust, "ORDER", 0)
    assert rust.ordered(cs, served) is served


@pytest.mark.parametrize("value,ok", [(None, "1"), ("0", "0"), ("1", "1"), ("2", None), ("", None)])
def test_the_rust_order_is_read_once_at_import(value, ok):
    env = {k: v for k, v in os.environ.items() if k != "NC95_XIDX_RUST_ORDER"} | ({} if value is None else {"NC95_XIDX_RUST_ORDER": value})
    p = subprocess.run([sys.executable, "-c", "from models.demos.blackhole.nc95.tt.fused.experts_idx import rust; print('ORDER', rust.ORDER)"],
                       env=env, capture_output=True, text=True)
    assert f"ORDER {ok}" in p.stdout if ok else p.returncode and "NC95_XIDX_RUST_ORDER" in p.stderr


def test_the_parts_of_the_search():
    """rust.core_args and experts_idx.run give out the same work, but not to the same parts"""
    for parts in (S.rust_parts(), S.cpp_parts()):
        units = [r for reads in parts.reads for r in reads]
        assert [sum(1 for p, b, _ in units if (p, b) == (q, bank)) for q in (0, 1) for bank in range(8)] == [16] * 8 + [12] * 8
    # h goes to the 24 cores of the quarter, of which the sender is one: always in Rust, in C++ for 24 of the 64
    assert [sum(n for *_, n in x.sends) for x in (S.rust_parts(), S.cpp_parts())] == [(64 * 24 - own) * 8 * 2048 + 72 * 4096 for own in (64, 24)]
    with_columns = lambda parts: [i for i, reads in enumerate(parts.reads) if len(reads) == 3]  # noqa: E731
    assert with_columns(S.cpp_parts()) == list(range(64)) and with_columns(S.rust_parts()) == [i for i in range(96) if i % 24 < 16]


@pytest.mark.parametrize("kind", ["rust", "cpp"])
def test_the_tables_are_searched_for_the_parts_as_they_are(kind):
    """If this fails after a change of what a part does: search again (tools/xidx_order_search.py --parts KIND), then measure on the
    cards. The Rust port kept the C++ table, for other parts, and nobody noticed."""
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    parts = S.PARTS[kind]()
    found = [S.busiest(parts, S.find(parts, seed)) for seed in range(2)]
    w1, w2, _ = S.busiest(parts, XI.XR.CORE_ORDER if kind == "rust" else XI.CORE_ORDER)
    assert w1 + w2 <= min(a + b for a, b, _ in found) + 1e-9, ((w1, w2), found)


def test_the_test_above_would_have_seen_it():
    from models.demos.blackhole.nc95.tt.fused import experts_idx as XI

    parts = S.rust_parts()
    (a1, a2, _), (b1, b2, _) = S.busiest(parts, XI.CORE_ORDER), S.busiest(parts, XI.XR.CORE_ORDER)
    assert a1 + a2 > b1 + b2 + 0.5
