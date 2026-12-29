# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tt/fused/linears: which core works on which columns, that a program serves all numbers of rows, and the forms that are refused. The kernel
itself: tools/linears_rust_check.py, on the simulator or a card."""

from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import library  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import dsmm, gdp  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import linears, rust_kept  # noqa: E402

GRID = [(x, y) for x in range(11) for y in range(10)]
PORTS = [(0, 0), (0, 2), (0, 5), (0, 9), (7, 1), (7, 3), (7, 6), (7, 8)]
OWNERS = {(x, 0) for x in range(8)}
QKVZ, DB = dsmm.Plan(3072, 9216, 8, "r3w6"), dsmm.Plan(3072, 64, 8, "r1w12")
BF8, BF16 = ttnn.bfloat8_b, ttnn.bfloat16

MESH = SimpleNamespace(id=lambda: 0, compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10), get_optimal_dram_bank_to_logical_worker_assignment=lambda noc: [ttnn.CoreCoord(*c) for c in PORTS])


class Tensor(SimpleNamespace):
    def buffer_address(self):
        return self.address

    def device(self):
        return MESH

    def memory_config(self):
        return QKVZ.activation_memory_config()

    def tensor_topology(self):
        return "of x"

    def update_tensor_topology(self, x):
        self.topology = x


def x_of(rows, address=1, **more):
    return Tensor(**dict(shape=(1, 1, rows, 3072), dtype=BF16, layout=ttnn.TILE_LAYOUT, address=address) | more)


WEIGHTS = [Tensor(dtype=BF8, address=2), Tensor(dtype=BF16, address=3)]


@pytest.fixture
def calls(library, monkeypatch):  # noqa: F811
    monkeypatch.setattr(linears, "helper", lambda: library)
    library.safe_program = SimpleNamespace(channels=lambda readers: [bank & 3 for _, bank in readers])
    monkeypatch.setattr(linears, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(linears.fp, "allocate", lambda shape, *a: Tensor(shape=tuple(shape), address=100 + shape[-1]))
    return library


def test_forms():
    f = linears.form(QKVZ, BF8)
    assert f.constants == dict(ROWS=6, GROUP=2, COLUMNS=6, WIDTH=3, WEIGHT_BITS=8) and (f.bank_tiles, f.readers, f.banks) == (36, 6, 8)
    f = linears.form(DB, BF16)
    assert f.constants == dict(ROWS=12, GROUP=6, COLUMNS=1, WIDTH=1, WEIGHT_BITS=16) and (f.bank_tiles, f.readers, f.banks) == (1, 1, 2)
    f = linears.form(dsmm.Plan(3072, 2688, 8, "r3w12"), BF8)  # as ttnn's plan says
    assert f.readers == 3 and f.constants["COLUMNS"] * 3 == f.bank_tiles


@pytest.mark.parametrize("plans", [(QKVZ, DB), (dsmm.Plan(3072, 2688, 8, "r3w12"),), (dsmm.Plan(3072, 768, 8, "r3w12"), dsmm.Plan(3072, 512, 8, "r2w12"))])
def test_every_column_has_one_core(plans):
    forms = [linears.form(p, BF8) for p in plans]
    placed = linears.place(PORTS, forms, (11, 10), OWNERS)
    used = [c for at in placed for c, _, _ in at]
    assert len(set(used)) == len(used) and not set(used) & OWNERS and set(used) <= set(GRID)
    for f, at in zip(forms, placed):
        pages = [bank * f.bank_tiles + reader * f.constants["COLUMNS"] + i for _, bank, reader in at for i in range(f.constants["COLUMNS"])]
        assert len(set(pages)) == len(pages) and set(range(f.n)) <= set(pages)
        assert all(reader * f.constants["COLUMNS"] + f.constants["COLUMNS"] <= f.bank_tiles for _, _, reader in at)


def test_the_ports_go_to_the_weight_with_more_work():
    placed = linears.place(PORTS, [linears.form(DB, BF16), linears.form(QKVZ, BF8)], (11, 10), OWNERS)
    ports = {c: b for b, c in enumerate(PORTS)}
    assert {ports[c]: r for c, _, r in placed[1] if c in ports} == {b: 0 for b in range(1, 8)}  # (0, 0) has x
    assert not {c for c, _, _ in placed[0]} & set(PORTS)


def test_one_program_for_all_rows(calls):
    for rows in (3, 12, 1, 32):
        outs = linears.run(x_of(rows, address=rows), WEIGHTS, [QKVZ, DB])
        assert [t.shape for t in outs] == [(1, 1, rows, 9216), (1, 1, rows, 64)] and all(t.topology == "of x" for t in outs)
    ((big, small),) = calls.built
    assert big.source == small.source == linears.SOURCE and (len(big.cores), len(small.cores)) == (48, 2)
    assert {a["page"] for _, a in small.cores} == {0, 1} and {a["page"] for _, a in big.cores} == set(range(0, 288, 6))
    assert {a["channel"] for _, a in big.cores} == {0, 1, 2, 3}
    assert [g[1]["rows"] for g in calls.given] == [3, 12, 1, 32]
    assert calls.ran[1][1] == [12, 2, 100 + 9216, 12]  # x, the weight, the output; the rows


def test_the_gdp_layer_has_no_other_way_for_a_step(monkeypatch):
    done, x = [], lambda rows: SimpleNamespace(shape=(1, 1, rows, 3072))
    ops = SimpleNamespace(ds=SimpleNamespace(plan=lambda w: f"plan of {w}"), ds_shard=lambda x, *w: "shard" if x.shape[-2] <= 32 else None, linear=lambda x, w: done.append(("ttnn", w)) or w,
                          linear_ar=lambda *a, **k: "out", all_reduce=lambda out, parts: out)
    layer = SimpleNamespace(ops=ops, wqkvz="qkvz", wdb="db", wo="wo", mix=lambda *a, **k: "on")
    monkeypatch.setattr(gdp, "linears", SimpleNamespace(run=lambda *a: done.append(a) or ["P", "db"]))
    monkeypatch.setattr(gdp.ttnn, "deallocate", lambda t: done.append(("freed", t)))
    for rows, want in ((3, [("shard", ["qkvz", "db"], ["plan of qkvz", "plan of db"]), ("freed", "shard")]), (64, [("ttnn", "qkvz"), ("ttnn", "db")])):
        done.clear()
        assert gdp.GDPLayer.__call__(layer, x(rows), None) == "out" and done == [*want, ("freed", "on")]


def test_forms_without_a_kernel(calls):
    ok = [QKVZ, DB]
    for x, weights, plans in ((x_of(33), WEIGHTS, ok), (x_of(3, dtype=ttnn.float32), WEIGHTS, ok), (x_of(3, layout=ttnn.ROW_MAJOR_LAYOUT), WEIGHTS, ok), (x_of(3), WEIGHTS, ok[:1]), (x_of(3), [], []),
                              (x_of(3), WEIGHTS, [QKVZ, None]), (x_of(3), WEIGHTS[:1], [dsmm.Plan(3072, 2048, 8, "p3k4")]), (x_of(3), WEIGHTS[:1], [dsmm.Plan(768, 3072, 8, "r3w12")]),
                              (x_of(3), WEIGHTS[1:], [dsmm.Plan(3072, 32, 8, "r1w12")]), (x_of(3), [Tensor(dtype=ttnn.float32, address=2)], [QKVZ])):
        with pytest.raises(ValueError, match="linears: there is no kernel for this form"):
            linears.run(x, weights, plans)
