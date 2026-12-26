# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""experts_idx's Rust form without a device: which calls take it, the clear error without the toolchain, and each core's
arguments: together they are what the C++ program computes (tools/rs_xidx_check.py compares the bits)."""

import collections
import importlib
import importlib.util
import itertools
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import rs_run
from models.demos.blackhole.nc95.tt.fused.experts_idx import rust as XR
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

SERVED = dict(banked=True, rows=12, k=10, L=768, H=4096, quarters=4, columns=2, fidelity="HiFi3", dedup=1, sweep=1,
              lat_early=1, ahead=(4, 2), zones=False)
ROWS = range(1, 13)


@pytest.fixture(autouse=True)
def counts(monkeypatch):
    monkeypatch.setattr(XR, "RAN", {"rust": 0, "cpp": 0, "cpp_because": {}})


@pytest.mark.parametrize("rows", ROWS)
def test_the_served_forms_take_it(monkeypatch, rows):
    monkeypatch.setenv(XR.SWITCH, "1")
    assert XR.select(**{**SERVED, "rows": rows}) and XR.RAN == {"rust": 1, "cpp": 0, "cpp_because": {}}


def test_the_defaults_are_what_it_is_written_for():
    x = importlib.import_module(XR.__name__.rpartition(".")[0])
    assert (x.W1_SLOTS, x.W2_SLOTS) == XR.AHEAD and x.MAX_ROWS == XR.MAX_ROWS
    assert (x.Q, x.NA_COLS, x.FIDELITY, x.DEDUP, x.SWEEP, x.LAT_EARLY, x.ZONES) == (4, 2, "HiFi3", 1, 1, 1, False)


@pytest.mark.parametrize("change", [dict(banked=False), dict(rows=0), dict(rows=13), dict(k=8), dict(L=512), dict(H=2048),
                                    dict(quarters=2), dict(columns=1), dict(fidelity="HiFi4"), dict(dedup=0), dict(sweep=0),
                                    dict(lat_early=0), dict(ahead=(4, 6)), dict(zones=True)])
def test_the_others_stay_with_cpp_and_are_counted(monkeypatch, change):
    monkeypatch.setenv(XR.SWITCH, "1")
    assert not XR.select(**{**SERVED, **change})
    assert XR.RAN["cpp"] == 1 and sum(XR.RAN["cpp_because"].values()) == 1


def test_the_switch(monkeypatch):
    monkeypatch.delenv(XR.SWITCH, raising=False)
    assert not XR.select(**SERVED) and XR.RAN == {"rust": 0, "cpp": 1, "cpp_because": {}}
    assert XR.select(rust=True, **SERVED)  # a check's own choice
    monkeypatch.setenv(XR.SWITCH, "1")
    assert XR.enabled() and not XR.select(rust=False, **SERVED)
    monkeypatch.setenv(XR.SWITCH, "yes")
    with pytest.raises(ValueError, match="NC95_XIDX_RUST"):
        XR.enabled()


def test_without_the_toolchain(monkeypatch, tmp_path):
    monkeypatch.delenv("TT_METAL_RUST_TOOLCHAIN", raising=False)
    with pytest.raises(RuntimeError, match="TT_METAL_RUST_TOOLCHAIN"):
        XR.helper()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", str(tmp_path))
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        XR.helper()


def test_nothing_is_imported_with_the_switch_off():
    env = {n: v for n, v in os.environ.items() if n != XR.SWITCH}
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused import experts_idx as x; "
            "print('SWITCH', x.XR.enabled(), 'ttnn_rust' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=fp.REPO_ROOT, capture_output=True, text=True).stdout
    assert "SWITCH False False" in out


class Record(SimpleNamespace):
    pass


KERNEL = SimpleNamespace(Columns=lambda **k: Record(**k), Gather=lambda **k: Record(**k), Args=lambda **k: Record(**k),
                         Role=SimpleNamespace(Owner=lambda **k: Record(owner=True, **k), Helper=lambda to: Record(owner=False, to=to)))
NOC = [(i % 11 + 1, i // 11 + 2) for i in range(96)]
LINKS = [(11, 11), (10, 11)]


def test_the_columns_order_is_the_cpp_one():
    """kernels/experts_idx.rs `column` against reader.cpp's XIDX_SWEEP: a pair is an A core, its columns are 2i and 2i + 1"""
    text = open(XR.SOURCE).read()
    assert "2 * pair + (turn ^ pair >> 2 & 1)" in text  # `column` and `place`, as here
    cpp = open(os.path.join(os.path.dirname(XR.SOURCE), "reader.cpp")).read()
    assert "n0 + (c + ((n0 / nA) >> 2)) % nA" in cpp
    for pair, turn in itertools.product(range(64), range(2)):
        assert 2 * pair + (turn ^ pair >> 2 & 1) == 2 * pair + (turn + (pair >> 2)) % 2


def place(of, tile, tiles):
    pair = of // 2
    turn = 0 if of == 2 * pair + (pair >> 2 & 1) else 1
    return (turn * tiles + tile) * 16 + pair


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("rank,links", [(0, ()), (0, LINKS), (1, LINKS)])
def test_each_part_is_done_once(rows, rank, links):
    args = XR.core_args(KERNEL, NOC, rows=rows, rank=rank, links=links)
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
    assert {c: sorted(p) for c, p in got.items()} == {c: list(range(32 * room)) for c in NOC}
    # whatever the number of slots: the step in which a column's tile is sent has the place where the receivers look
    for a in args[:16]:
        for tiles in range(room + 1):
            sent = [2 * a.columns.pair + (turn ^ a.columns.pair >> 2 & 1) for turn in range(2)]
            for step, (turn, tile) in enumerate(itertools.product(range(2), range(tiles))):
                assert a.columns.to[step][2] == place(sent[turn] % 32, tile, tiles)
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

    k = ttnn_rust.kernel(XR.SOURCE, ROWS=rows, FORM=form, CLAMP=0x41800000)
    assert list(k.KERNEL["tensors"]) == ["latent", "w1", "w2", "ids", "weights", "staging", "out"]
    l1 = sum(b["depth"] * b["page_size"] for b in k.KERNEL["buffers"].values() if "shares" not in b)
    assert l1 <= 600 * 1024, l1
    text = open(XR.SOURCE).read()
    assert "#![forbid(unsafe_code)]" in text and "unsafe {" not in text


def test_a_kernel_of_another_tree_stops_the_run(monkeypatch, tmp_path):
    here = "models/demos/blackhole/nc95/tt/fused/experts_idx/kernels/reader.cpp"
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
