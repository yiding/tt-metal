# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx without a device: which calls the kernel is for, and each core's arguments: together they are the whole result
(tools/rs_xidx_check.py checks the numbers)."""

import collections
import importlib.util
import itertools
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import rs_run
from models.demos.blackhole.nc95.tt.fused import experts_idx
from models.demos.blackhole.nc95.tt.fused.experts_idx import rust as XR

SERVED = dict(banked=True, rows=12, k=10, L=768, H=4096)
ROWS = range(1, 13)


def test_forms():
    assert experts_idx.MAX_ROWS == 12 and all(XR.unsupported(**{**SERVED, "rows": rows}) is None for rows in ROWS)
    for change in (dict(banked=False), dict(rows=0), dict(rows=13), dict(k=8), dict(L=512), dict(H=1024)):
        assert XR.unsupported(**{**SERVED, **change}), change
    assert XR.unsupported(**{**SERVED, "H": 2048}) is None  # half of every expert


def test_weights_that_are_not_banked_are_refused():
    t = lambda *s: SimpleNamespace(shape=s, device=lambda: None)  # noqa: E731
    with pytest.raises(ValueError, match="experts_idx: there is no kernel for this form: interleaved weights"):
        experts_idx.run(t(1, 1, 3, 768), None, None, t(1, 256, 768, 4096), t(1, 256, 4096, 768), 10, 16.0)


class Record(SimpleNamespace):
    pass


KERNEL = SimpleNamespace(Columns=lambda **k: Record(**k), Gather=lambda **k: Record(**k), Args=lambda **k: Record(**k),
                         Role=SimpleNamespace(Owner=lambda **k: Record(owner=True, **k), Helper=lambda to: Record(owner=False, to=to)))
NOC = [(i % 11 + 1, i // 11 + 2) for i in range(96)]
LINKS = [(11, 11), (10, 11)]


def test_the_columns_order():
    """a pair is a core with hidden columns, 2i and 2i + 1, and every other four of the cores begin with the second one: as `place` here"""
    assert "if COLUMNS == 1 { pair } else { 2 * pair + (turn ^ pair >> 2 & 1) }" in open(XR.SOURCE).read()
    assert [[2 * pair + (turn ^ pair >> 2 & 1) for turn in range(2)] for pair in (0, 3, 4, 7, 8)] == [[0, 1], [6, 7], [9, 8], [15, 14], [16, 17]]


def column(pair, turn, columns):
    return pair if columns == 1 else 2 * pair + (turn ^ pair >> 2 & 1)


def place(of, tile, tiles, columns):
    pair = of // columns
    turn = 0 if of == column(pair, 0, columns) else 1
    return (turn * tiles + tile) * 16 + pair


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("rank,links", [(0, ()), (0, LINKS), (1, LINKS)])
@pytest.mark.parametrize("wide", [XR.WHOLE, XR.HALF])
def test_each_part_is_done_once(rows, rank, links, wide):
    args = XR.core_args(KERNEL, NOC, rows=rows, wide=wide, rank=rank, links=links)
    columns, hidden = wide // 64, wide // 4  # of a core, of a quarter
    room = (rows * 10 + 31) // 32
    assert len(args) == 96 and sorted((a.column, a.quarter) for a in args) == [(m, q) for m in range(24) for q in range(4)]
    assert [a.columns.pair for a in args if a.columns] == list(range(64))
    assert all(a.columns.pair // 16 == a.quarter for a in args if a.columns)
    # h: every core gets each place of its room once, and only from its quarter
    got = collections.defaultdict(list)
    for a in args:
        for step, (first, n, at, to) in enumerate(a.columns.to if a.columns else ()):
            assert (first, n) == (step, 1) and to == NOC[24 * a.quarter: 24 * a.quarter + 24]
            for core in to:
                got[core].append(at)
    assert {c: sorted(p) for c, p in got.items()} == {c: list(range(hidden * room)) for c in NOC}
    # whatever the number of slots: the step in which a column's tile is sent has the place where the receivers look
    for a in args[:16]:
        for tiles in range(room + 1):
            sent = [column(a.columns.pair, turn, columns) for turn in range(columns)]
            for step, (turn, tile) in enumerate(itertools.product(range(columns), range(tiles))):
                assert a.columns.to[step][2] == place(sent[turn] % hidden, tile, tiles, columns)
    # the partial sums go to the owner of the column, in the quarters' order
    parts = collections.defaultdict(list)
    for a in args:
        assert a.role.owner == (a.quarter == 0)
        if not a.role.owner:
            ((first, n, at, (core,)),) = a.role.to
            assert (first, n, at, core) == (0, 1, a.quarter - 1, NOC[a.column])
            parts[core].append(at)
    assert {c: sorted(p) for c, p in parts.items()} == {c: [0, 1, 2] for c in NOC[:24]}
    # the output rows, and half of the columns' rows to each transport core
    for a in args:
        if a.role.owner:
            assert a.role.first_page == rank * rows
            link = a.column // 12
            assert a.role.gather is None if not links else (a.role.gather.first_page, a.role.gather.ready) == (link * rows, LINKS[link])


@pytest.mark.skipif(importlib.util.find_spec("ttnn_rust") is None, reason="no Rust toolchain on PYTHONPATH")
@pytest.mark.parametrize("form", [XR.TILE, XR.LINES, XR.GATHER])
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("wide", [XR.WHOLE, XR.HALF])
def test_the_kernel_declares_what_the_host_gives(rows, form, wide):
    import ttnn_rust

    k = ttnn_rust.kernel(XR.SOURCE, ROWS=rows, FORM=form, CLAMP=0x41800000, WIDE=wide)
    assert list(k.KERNEL["tensors"]) == ["latent", "w1", "w2", "ids", "weights", "staging", "out"]
    l1 = sum(b["depth"] * b["page_size"] for b in k.KERNEL["buffers"].values() if "shares" not in b)
    assert l1 <= 600 * 1024, l1


def test_a_kernel_of_another_tree_stops_the_run(monkeypatch, tmp_path):
    here = "models/demos/blackhole/nc95/tt/fused/ar_rows/kernels/unshard.cpp"
    monkeypatch.setattr(rs_run, "SEEN", set())
    monkeypatch.chdir(rs_run.ROOT)
    rs_run.check(here)
    other = tmp_path / here
    other.parent.mkdir(parents=True)
    other.write_text("")
    monkeypatch.setattr(rs_run, "SEEN", set())
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="not a file of"):
        rs_run.check(here)
    with pytest.raises(SystemExit):
        rs_run.install()
