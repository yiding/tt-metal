# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tt/fused/linears/joined.py: no core has both the residual and a linear, one program for all numbers of rows, who tells whom that x is complete, what is refused, and before which
layers the model joins them. The kernels: tools/joined_rust_check.py, on the simulator or a card."""

import re
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_linears_rust_no_device import (  # noqa: E402,F401
    BF8, BF16, CARD_PORTS, DB, DOWN, IWP, MESH, OWNERS, PORTS, QKVZ, WEIGHTS, Tensor, calls, library, rectangles, x_of)
from models.demos.blackhole.nc95.tt import model  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import linears, rust_kept  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.linears import joined  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.resid import rust  # noqa: E402

RESIDUAL, SUMMER = [(x, y) for y in range(6, 10) for x in range(3, 11)], (2, 7)
FORM = dict(K=3, NS=3, SP=1, YP=2, WRITE=1, FOLD=0, KEEP=0, Z=1, READS=1, FOURS=1, LINES=2, SHARD=1, SIZE=3072)
FACTORS = dict(keep=(1.0, 1.0, 1.0), add=(1.0, 1.0, 1.0), mix0=(1.0, 1.0, 1.0), mix1=(0.0, 0.0, 0.0), by=0.0)


@pytest.fixture
def residual(calls, monkeypatch):  # noqa: F811
    """runs the residual's program with the linears of a Joined; its launches are in calls.built and calls.given"""
    monkeypatch.setattr(joined, "helper", lambda: calls)
    monkeypatch.setattr(rust, "helper", lambda: calls)
    monkeypatch.setattr(rust, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(rust, "cores", lambda mesh, n: (RESIDUAL, SUMMER))
    monkeypatch.setattr(rust, "sums_page", lambda mesh, summer: Tensor(address=7))
    calls.safe_program.rectangles = lambda cores: [(min(cores), max(cores))]
    mesh = SimpleNamespace(**vars(MESH), worker_core_from_logical_core=lambda c: c)
    monkeypatch.setattr(Tensor, "device", lambda self: mesh)
    seen = {}
    real = rust.PROGRAMS.program
    monkeypatch.setattr(rust.PROGRAMS, "program", lambda rust_, mesh_, key, parts, cores, semaphores: seen.update(key=key, semaphores=semaphores) or real(rust_, mesh_, key, parts, cores, semaphores))

    def run(rows, j, shards=None):
        if j is not None:
            j.take(shards or [x_of(rows)])
        return rust.program("step" if j is None else "step_go", dict(shard=shards or [x_of(rows)]), FORM, n=32, count=1, rows=rows, numbers=3072, eps=1e-5, norm=0, places=6, mesh=mesh, factors=FACTORS, shared=dict(with_extra=0), joined=j)

    run.seen = seen
    return run


@pytest.mark.parametrize("ports", [PORTS, CARD_PORTS])
def test_no_core_of_the_residual(ports):
    placed = linears.place(ports, [joined.form(QKVZ, BF8), joined.form(DB, BF16)], (11, min(y for _, y in [*RESIDUAL, SUMMER])), OWNERS)
    used = [c for at in placed for c, _, _ in at]
    assert len(set(used)) == len(used) and not set(used) & {*RESIDUAL, SUMMER, *OWNERS}
    assert [rectangles(at) for at in placed] == [[(0, 1, 10, 5)], [(8, 0, 9, 0)]] and [sum(b is not None for _, b, _ in at) for at in placed] == [48, 2]


def test_buffers():
    """8 blocks of each weight, which is all of the narrow one, and the forms of linears.run are as before"""
    assert [joined.form(p, d).constants for p, d in ((QKVZ, BF8), (DB, BF16))] == [linears.form(p, d).constants | dict(HOLD=8, AHEAD=1) for p, d in ((QKVZ, BF8), (DB, BF16))]
    assert linears.form(QKVZ, BF8).constants["HOLD"] == 3


def test_programs(residual, calls):  # noqa: F811
    for rows in (3, 1, 4):
        j = joined.Joined(WEIGHTS, [QKVZ, DB])
        residual(rows, j)
        assert [t.shape for t in j.outs] == [(1, 1, rows, 9216), (1, 1, rows, 64)]
    (parts,) = calls.built  # one program: the rows are an argument
    step, summer, big, small = parts
    assert [p.source for p in parts] == [rust.SOURCES["step_go"], rust.SOURCES["summer_go"], joined.SOURCE, joined.SOURCE]
    assert residual.seen["semaphores"] == {rust.ADDED: [*RESIDUAL, SUMMER], rust.DONE: [*RESIDUAL, SUMMER]}
    # Each core of the residual tells the summer, and it tells every core of the linears, those with work first
    where = lambda c: (int(c[0]), int(c[1]))  # noqa: E731
    assert all(where(a["done"]) == SUMMER for _, a in step.cores)
    ((core, a),) = summer.cores
    told, cores = [where(c) for c in a["linears"][0]], [(c, one["work"]) for p in (big, small) for c, one in p.cores]
    assert core == SUMMER and a["done"] == a["added"] == 32 and len(told) == 57 and set(told) == {c for c, _ in cores} and set(told[:50]) == {c for c, work in cores if work}
    assert {where(c) for c in a["to"][0]} == set(RESIDUAL)
    residual(3, None)
    assert [p.source for p in calls.built[1]] == [rust.SOURCES["step"], rust.SOURCES["summer"]] and residual.seen["semaphores"] == {rust.ADDED: [*RESIDUAL, SUMMER]}


def test_refusals(residual):
    for weights, plans, shards, why in ((WEIGHTS, [QKVZ, DB], [None], "no shard"), (WEIGHTS[1:], [IWP], None, "interleaved"), (WEIGHTS[:1], [DOWN], None, "all of x"), (WEIGHTS, [QKVZ, None], None, "the plan None")):
        with pytest.raises(ValueError, match="linears.joined: there is no kernel for this form.*" + why):
            residual(3, joined.Joined(weights, plans), shards)
    with pytest.raises(ValueError, match="no shard"):
        residual(3, joined.Joined(WEIGHTS, [QKVZ, DB], read=1))


def test_the_semaphore_is_that_of_the_kernels():
    text = open(rust.SOURCES["step_go"].replace("step_go", "go")).read()
    assert int(re.search(r"pub const DONE: u32 = (\d+);", text)[1]) == rust.DONE


def layer(kind, ffn, cached=False, weights=True):
    return dict(kind=kind, ffn=ffn, mixer=SimpleNamespace(joined=lambda: SimpleNamespace(outs="P, db") if weights else None), ffn_mod=SimpleNamespace(cached_call=lambda rows: cached and rows <= 16))


def test_where_the_model_joins(monkeypatch):
    """Before a GDP mixer that runs directly after the residual: not if a cached MoE layer's route comes first, not for prompts, not for DSA mixers or the readout"""
    ran, attached = [], []
    monkeypatch.setattr(model.resid, "run", lambda S, joined=None, **kw: ran.append(joined) or ("S", ["x", "x2"]))
    layers = [layer("gdp", "none"), layer("gdp", "dense"), layer("gdp", "moe"), layer("gdp", "moe", cached=True), layer("dsa", "moe"), layer("gdp", "none", weights=False)]
    m = SimpleNamespace(layers=layers, _reads_of=lambda bi: [], _ds_sh=lambda xcfg, bi: None, _ds_att=lambda outs: outs, ops=SimpleNamespace(outs_attach=lambda x, outs: attached.append((x, outs))))
    m._cut_first = lambda L, x: model.NC95Device._cut_first(m, L, x)
    S = SimpleNamespace(shape=(1, 3, 12, 3072))
    for bi in (*range(6), None):
        assert model.NC95Device._start(m, "a shard", bi, S) == ("S", ["x", "x2"])
    assert [j is not None for j in ran] == [True, True, True, False, False, False, False] and attached == [("x", "P, db")] * 3
    ran.clear()
    model.NC95Device._start(m, None, 0, S)
    assert ran == [None]


def test_outputs_go_to_their_x_only(monkeypatch):
    from models.demos.blackhole.nc95.tt import ops

    freed = []
    monkeypatch.setattr(ops.ttnn, "deallocate", freed.append)
    o = SimpleNamespace(_outs_att={}, _ds_att={})
    x, y = Tensor(address=1), Tensor(address=2)
    ops.Ops.outs_attach(o, x, ["P", "db"])
    assert ops.Ops.outs_take(o, y) is None and ops.Ops.outs_take(o, x) == ["P", "db"] and ops.Ops.outs_take(o, x) is None
    ops.Ops.outs_attach(o, x, ["P", "db"])
    ops.Ops.ds_drop(o)
    assert freed == ["P", "db"] and not o._outs_att
