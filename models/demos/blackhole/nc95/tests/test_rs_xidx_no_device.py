# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx without a device: which calls the kernel is for, and each core's arguments: together they are the whole result
(tools/rs_xidx_check.py checks the numbers)."""

import collections
import importlib.util
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import rs_run
from models.demos.blackhole.nc95.tt.fused import experts_idx
from models.demos.blackhole.nc95.tt.fused.experts_idx import rust as XR

SERVED = dict(banked=True, rows=12, k=10, L=768, H=2048)
ROWS = range(1, 13)


def test_forms():
    assert experts_idx.MAX_ROWS == 12 and all(XR.unsupported(**{**SERVED, "rows": rows}) is None for rows in ROWS)
    for change in (dict(banked=False), dict(rows=0), dict(rows=13), dict(k=8), dict(L=512), dict(H=1024), dict(H=4096)):
        assert XR.unsupported(**{**SERVED, **change}), change


def test_weights_that_are_not_banked_are_refused():
    t = lambda *s: SimpleNamespace(shape=s, device=lambda: None)  # noqa: E731
    with pytest.raises(ValueError, match="experts_idx: there is no kernel for this form: interleaved weights"):
        experts_idx.run(t(1, 1, 3, 768), None, None, t(1, 512, 768, 2048), t(1, 512, 2048, 768), 10, 16.0)


class Record(SimpleNamespace):
    pass


KERNEL = SimpleNamespace(HiddenColumn=lambda **k: Record(**k), Gather=lambda **k: Record(**k), Args=lambda **k: Record(**k),
                         Role=SimpleNamespace(Owner=lambda **k: Record(owner=True, **k), Helper=lambda to: Record(owner=False, to=to)))
NOC = [(i % 11 + 1, i // 11 + 2) for i in range(96)]
LINKS = [(11, 11), (10, 11)]


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("rank,links", [(0, ()), (0, LINKS), (1, LINKS)])
def test_each_part_is_done_once(rows, rank, links):
    args = XR.core_args(KERNEL, NOC, rows=rows, rank=rank, links=links)
    room = (rows * 10 + 31) // 32
    assert len(args) == 96 and sorted((a.column, a.quarter) for a in args) == [(m, q) for m in range(24) for q in range(4)]
    assert sorted(a.own.hidden for a in args if a.own) == list(range(64)) and all((a.own is not None) == (a.column < 16) for a in args)
    assert all(a.own.hidden // 16 == a.quarter for a in args if a.own)
    # h: every core gets each place of its room once, and only from its quarter
    got = collections.defaultdict(list)
    for a in args:
        for step, (first, n, at, to) in enumerate(a.own.to if a.own else ()):
            assert (first, n) == (step, 1) and to == NOC[24 * a.quarter: 24 * a.quarter + 24]
            for core in to:
                got[core].append(at)
    assert {c: sorted(p) for c, p in got.items()} == {c: list(range(16 * room)) for c in NOC}
    # tile n of a column is sent in step n, to the place where the receivers look (`place`)
    assert "const fn place(of: u32, tile: u32) -> u32 { tile * HIDDEN + of }" in open(XR.SOURCE).read()
    assert all(at == tile * 16 + a.own.hidden % 16 for a in args if a.own for tile, (_, _, at, _) in enumerate(a.own.to))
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
def test_the_kernel_declares_what_the_host_gives(rows, form):
    import ttnn_rust

    k = ttnn_rust.kernel(XR.SOURCE, ROWS=rows, FORM=form, CLAMP=0x41800000, WEIGHT_BITS=4)
    assert list(k.KERNEL["tensors"]) == ["latent", "w1", "w2", "ids", "weights", "staging", "out"]
    l1 = sum(b["depth"] * b["page_size"] for b in k.KERNEL["buffers"].values() if "shares" not in b)
    assert l1 <= 600 * 1024, l1


def test_a_kernel_of_another_tree_stops_the_run(monkeypatch, tmp_path):
    here = "models/demos/blackhole/nc95/tt/fused/line_gather/kernels/send_rows.rs"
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
