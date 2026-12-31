# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tt/fused/linears: which core works on which columns, that a program serves all numbers of rows, and the forms that are refused. The kernel
itself: tools/linears_rust_check.py, on the simulator or a card."""

from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import library  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import dsa, dsmm, gdp, mmcfg  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import linears, rust_kept  # noqa: E402

GRID = [(x, y) for x in range(11) for y in range(10)]
PORTS = [(0, 0), (0, 2), (0, 5), (0, 9), (7, 1), (7, 3), (7, 6), (7, 8)]
CARD_PORTS = [(0, 9), (0, 1), (0, 7), (0, 3), (6, 9), (6, 1), (6, 6), (6, 4)]  # what our cards say for NoC 0
OWNERS = {(x, 0) for x in range(8)}
QKVZ, DB = dsmm.Plan(3072, 9216, 8, "r3w6"), dsmm.Plan(3072, 64, 8, "r1w12")
BF8, BF16, FP32 = ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32
DOWN, GATE = dsmm.Plan(3072, 768, 8, "r3w12"), dsmm.Plan(3072, 512, 8, "r2w12")
PARTS = dict(AHEAD=3, HOLD=3, WHOLE=0, SPREAD=0, OUTS=1, FIDELITY=4)
QKV, IWP = dsmm.Plan(3072, 2688, 8, "r3w12"), dsmm.Plan(3072, 32, 8, "r1w12", spread=True)
PARTS_OF_QKV = (2048, 256, 256, 128)
HEAD = dsmm.Plan(3072, 32768, 8, "r8w2")  # a chunk of the LM head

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
    assert f.constants == dict(ROWS=6, GROUP=2, COLUMNS=6, WIDTH=3, WEIGHT_BITS=8, OUT_BITS=16, **PARTS) and (f.bank_tiles, f.readers, f.banks) == (36, 6, 8)
    f = linears.form(DB, BF16)
    assert f.constants == dict(ROWS=12, GROUP=6, COLUMNS=1, WIDTH=1, WEIGHT_BITS=16, OUT_BITS=16, **PARTS) and (f.bank_tiles, f.readers, f.banks) == (1, 1, 2)
    whole = dict(AHEAD=3, HOLD=8, WHOLE=1, FIDELITY=4)
    f = linears.form(QKV, BF8, outs=4)
    assert f.constants == dict(ROWS=12, GROUP=4, COLUMNS=2, WIDTH=2, WEIGHT_BITS=8, OUT_BITS=16, **whole, SPREAD=0, OUTS=4) and (f.bank_tiles, f.readers, f.banks) == (12, 6, 7)
    f = linears.form(IWP, BF16)
    assert f.constants == dict(ROWS=12, GROUP=6, COLUMNS=1, WIDTH=1, WEIGHT_BITS=16, OUT_BITS=16, **whole, SPREAD=1, OUTS=1) and (f.bank_tiles, f.readers, f.banks) == (1, 1, 1)
    f = linears.form(dsmm.Plan(3072, 6144, 8, "r3w6"), BF8)  # as ttnn's plan says
    assert f.readers == 3 and f.constants["COLUMNS"] * 3 == f.bank_tiles
    f = linears.form(GATE, BF16, FP32)
    assert f.constants == dict(ROWS=12, GROUP=6, COLUMNS=1, WIDTH=1, WEIGHT_BITS=16, OUT_BITS=32, **whole, SPREAD=0, OUTS=1) and (f.bank_tiles, f.readers, f.banks) == (2, 2, 8)


@pytest.mark.parametrize("plans", [(QKVZ, DB), (QKV,), (QKV, IWP), (DOWN, GATE), (DOWN,), (QKVZ, GATE), (HEAD,)])
def test_every_column_has_one_core(plans):
    forms = [linears.form(p, BF8) for p in plans]
    placed = linears.place(PORTS, forms, (11, 10), OWNERS)
    used = [c for at in placed for c, _, _ in at]
    placed = [[p for p in at if p[1] is not None] for at in placed]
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


def rectangles(at):
    """How tt-metal cuts the cores of a kernel into rectangles, with its own merge: the kernels are sent to each of them, one after the other"""
    one = [ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c, *_ in at]
    return [(r.start.x, r.start.y, r.end.x, r.end.y) for r in ttnn.CoreRangeSet([]).merge(ttnn.CoreRangeSet(one)).ranges()]


@pytest.mark.parametrize("ports", [PORTS, CARD_PORTS])
def test_the_kernels_of_a_step_are_sent_to_two_rectangles(ports):
    """With only the cores that have work it were 15 on our cards, and the first launch in a recording took 16 us more (note "2026-12-28 - nc95 own matmul in rust")"""
    forms = [linears.form(QKVZ, BF8), linears.form(DB, BF16)]
    placed = linears.place(ports, forms, (11, 10), OWNERS)
    assert [rectangles(at) for at in placed] == [[(0, 1, 10, 9)], [(8, 0, 9, 0)]]
    assert sum(len(rectangles([p for p in at if p[1] is not None])) for at in placed) > 8
    assert [sum(b is not None for _, b, _ in at) for at in placed] == [48, 2]
    # The cores with work are where they are without the rectangle
    assert [p for p in placed[0] if p[1] is not None] == linears._nearest(ports, forms[:1], set(GRID) - OWNERS)[0]


@pytest.mark.parametrize("ports", [PORTS, CARD_PORTS])
def test_down_and_gate_have_two_rectangles_each(ports):
    placed = linears.place(ports, [linears.form(DOWN, BF8), linears.form(GATE, BF16, FP32)], (11, 10), OWNERS)
    assert [rectangles(at) for at in placed] == [[(0, 1, 1, 9), (6, 1, 7, 9)], [(2, 1, 3, 9), (8, 1, 9, 9)]]
    assert [sum(b is not None for _, b, _ in at) for at in placed] == [24, 16]


def test_neighbours_begin_with_different_blocks_of_x(library):  # noqa: F811
    """All owners of x are busy from the start, and each has as many cores at a time (a core that asks all owners at once, or all cores in the same order, takes twice as long for x)"""
    seen = []
    rust = SimpleNamespace(safe_program=SimpleNamespace(channels=lambda readers: seen.append(readers) or [bank & 3 for _, bank in readers]))
    parts = linears.cores(rust, MESH, [linears.form(DOWN, BF8), linears.form(GATE, BF16, FP32)], OWNERS, [(768,), (512,)])
    busy = [a for at in parts for _, a in at if a["work"]]
    assert sorted(a["turn"] for a in busy) == sorted(list(range(8)) * 5) and all(a["x_channel"] == a["turn"] % 4 for a in busy)
    assert [len(readers) for readers in seen] == [40]  # one table of channels: both weights are read in the same rows
    parts = linears.cores(rust, MESH, [linears.form(QKVZ, BF8), linears.form(DB, BF16)], OWNERS, [(9216,), (64,)])
    assert [len(readers) for readers in seen[1:]] == [48, 2] and {a["turn"] for at in parts for _, a in at} == {0}


def test_outputs_in_fp32(calls, monkeypatch):
    made = []
    monkeypatch.setattr(linears.fp, "allocate", lambda shape, dtype, *a: made.append(dtype) or Tensor(shape=tuple(shape), address=100 + shape[-1]))
    linears.run(x_of(3), WEIGHTS, [DOWN, GATE], [BF16, FP32])
    ((down, gate),) = calls.built
    assert made == [BF16, FP32] and (len(down.cores), len(gate.cores)) == (36, 36)
    for dtypes in ([BF16], [BF16, BF8]):
        with pytest.raises(ValueError, match="linears: there is no kernel for this form"):
            linears.run(x_of(3), WEIGHTS, [DOWN, GATE], dtypes)


def test_without_room_beside_x_each_weight_has_only_the_cores_it_needs():
    forms = [linears.form(QKVZ, BF8), linears.form(DB, BF16)]
    placed = linears.place(PORTS, forms, (11, 10), {(x, 0) for x in range(10)})
    assert [len(at) for at in placed] == [48, 2] and all(b is not None for at in placed for _, b, _ in at)


def test_one_program_for_all_rows(calls):
    for rows in (3, 12, 1, 32):
        outs = linears.run(x_of(rows, address=rows), WEIGHTS, [QKVZ, DB])
        assert [t.shape for t in outs] == [(1, 1, rows, 9216), (1, 1, rows, 64)] and all(t.topology == "of x" for t in outs)
    ((big, small),) = calls.built
    assert big.source == small.source == linears.SOURCE and (len(big.cores), len(small.cores)) == (99, 2)
    idle = [a for _, a in big.cores if not a["work"]]
    assert len(idle) == 51 and all(set(a.values()) == {0} for a in idle) and all(a["work"] == 1 for _, a in small.cores)
    assert {a["page"] for _, a in small.cores} == {0, 1} and sorted(a["page"] for _, a in big.cores if a["work"]) == list(range(0, 288, 6))
    assert {a["channel"] for _, a in big.cores} == {0, 1, 2, 3}
    assert [g[1]["rows"] for g in calls.given] == [3, 12, 1, 32]
    assert calls.ran[1][1] == [12, 2, 100 + 9216, 12, 0]  # x, the weight, the output; the rows, the output's first page


@pytest.mark.parametrize("ports", [PORTS, CARD_PORTS])
def test_qkv_and_iwp_have_one_rectangle_each(ports):
    placed = linears.place(ports, [linears.form(QKV, BF8, outs=4), linears.form(IWP, BF16)], (11, 10), OWNERS)
    assert [rectangles(at) for at in placed] == [[(0, 1, 10, 9)], [(8, 0, 8, 0)]] and [sum(b is not None for _, b, _ in at) for at in placed] == [42, 1]


@pytest.mark.parametrize("ports", [PORTS, CARD_PORTS])
def test_the_head_has_one_rectangle(ports):
    (at,) = linears.place(ports, [linears.form(HEAD, BF8, FP32)], (11, 10), OWNERS)
    assert rectangles(at) == [(0, 1, 10, 9)] and sum(b is not None for _, b, _ in at) == 64


def test_several_weights_in_one_output(calls):
    """The chunks of the head and all numbers of rows: one program. The output's first page for a weight is a number at run time"""
    for rows in (3, 12):
        lg = Tensor(shape=(1, 1, rows, 131072), dtype=FP32, address=50)
        for i in range(4):
            assert linears.run(x_of(rows), WEIGHTS[:1], [HEAD], [FP32], into=[(lg, i * 32768)]) == [lg]
    ((_, _, _, cores, _),) = calls.built
    assert [(g[1]["rows"], g[1]["start"]) for g in calls.given] == [(rows, 1024 * i) for rows in (3, 12) for i in range(4)] and lg.topology == "of x"
    assert calls.ran[1] == ([x_of(3), *WEIGHTS[:1], Tensor(shape=(1, 1, 3, 131072), dtype=FP32, address=50, topology="of x")], [1, 2, 50, 3, 1024])
    assert sorted(a["page"] for _, a in cores if a["work"]) == list(range(0, 1024, 16))
    linears.run(x_of(3), WEIGHTS[:1], [HEAD], [FP32])
    assert calls.given[-1][1]["start"] == 0  # an output of its own


def test_an_output_that_the_columns_do_not_fit_into(calls):
    lg = lambda **more: Tensor(**dict(shape=(1, 1, 3, 131072), dtype=FP32, address=50) | more)  # noqa: E731
    for to, split in (((lg(), 131072 - 32768 + 32), None), ((lg(), 16), None), ((lg(dtype=BF16), 0), None), ((lg(shape=(1, 1, 4, 131072)), 0), None), ((lg(), 0), (16384, 16384))):
        with pytest.raises(ValueError, match="linears: there is no kernel for this form"):
            linears.run(x_of(3), WEIGHTS[:1], [HEAD], [FP32], splits=[split], into=[to])
    assert not calls.ran


def test_columns_of_a_weight_in_several_outputs(calls):
    q, w = linears.run(x_of(3), WEIGHTS, [QKV, IWP], splits=[PARTS_OF_QKV, None])
    assert [t.shape for t in q] == [(1, 1, 3, n) for n in PARTS_OF_QKV] and w.shape == (1, 1, 3, 32) and all(t.topology == "of x" for t in (*q, w))
    ((big, small),) = calls.built
    busy = [a for _, a in big.cores if a["work"]]
    assert sorted((a["output"], a["page"]) for a in busy) == [(i, page) for i, n in enumerate(PARTS_OF_QKV) for page in range(0, n // 32, 2)]
    first = [0, 64, 72, 80]  # each core's columns of the weight are those of its output
    assert all(first[a["output"]] + a["page"] == a["bank"] * 12 + a["column"] for a in busy)
    assert {a["turn"] for a in busy} == set(range(8)) and [a["output"] for _, a in small.cores] == [0]
    linears.run(x_of(3), WEIGHTS, [QKV, IWP], splits=[(2048, 640), None])
    assert len(calls.built) == 2  # other outputs, another program
    for splits in ([PARTS_OF_QKV], [(2048, 256, 256), None], [(2048 + 32, 256 - 32, 256, 128), None]):
        with pytest.raises(ValueError, match="linears: there is no kernel for this form"):
            linears.run(x_of(3), WEIGHTS, [QKV, IWP], splits=splits)


def test_a_spread_weight_has_columns_for_one_bank_only(calls):
    """The kernel reads an interleaved weight from the core's first column on, which is counted within its bank: the cores of a second bank would read the first one's columns"""
    linears.run(x_of(3), WEIGHTS, [QKV, IWP])  # iwp, one tile wide
    assert [a["bank"] for _, a in calls.built[0][1].cores if a["work"]] == [0]
    run = lambda plan: linears.run(x_of(3), WEIGHTS, [QKV, plan])  # noqa: E731
    run(dsmm.Plan(3072, 96, 8, "r3w12", spread=True))  # three cores of the first bank
    assert [(a["bank"], a["column"]) for _, a in calls.built[1][1].cores if a["work"]] == [(0, 0), (0, 1), (0, 2)]
    for n, variant in ((64, "r1w12"), (33, "r1w12"), (128, "r3w12"), (512, "r2w12")):
        with pytest.raises(ValueError, match=r"an interleaved weight \(spread\) whose columns are for more than one bank"):
            run(dsmm.Plan(3072, n, 8, variant, spread=True))
        run(dsmm.Plan(3072, n, 8, variant))  # in width shards


def test_a_spread_weight_takes_as_much_of_each_bank_as_its_width_shards(monkeypatch):
    monkeypatch.setattr(dsmm.ttnn, "pad", lambda w, by, value: (by, value))
    by, value = dsmm.spread("w", IWP)
    assert value == 0.0 and len(by) == 2 and by[1] == (0, 0) and by[0][0] == 0  # two dimensions, as the model's weights have
    pages = (3072 + by[0][1]) // 32
    assert pages % 8 == 0 and pages // 8 == 3072 // 32 * IWP.bank_tiles


class Torch:
    """The operations of ttnn that tt/dsmm.py calls for a weight, on torch tensors"""

    DRAM_MEMORY_CONFIG = "dram"

    def __init__(self):
        self.freed, self.multiplied = [], []

    def pad(self, w, by, value):
        return torch.nn.functional.pad(w, [n for before_after in by[::-1] for n in before_after], value=value)

    def slice(self, w, begin, end, memory_config):
        return w[tuple(slice(b, e) for b, e in zip(begin, end, strict=True))].clone()

    def to_memory_config(self, w, config):
        return w.clone()

    def deallocate(self, w):
        self.freed.append(id(w))

    def matmul(self, x, w, **how):
        self.multiplied.append(w)
        return x @ w


def test_prompts_never_read_the_rows_behind_a_spread_weight(monkeypatch):
    """The prompts' matmul gets the weight's own 3072 rows. NaN in all rows behind them doesn't get into a result"""
    fake = Torch()
    monkeypatch.setattr(dsmm, "ttnn", fake)
    monkeypatch.setattr(dsmm, "dtype_tag", lambda dtype: "bf16")
    monkeypatch.setattr(mmcfg, "linear_config", lambda x, w: None)
    own, g = torch.randn(3072, 32), dsmm.Registry()
    W = {"iwp": own.clone()}
    assert g.relayout(W, ["iwp"]) == ["iwp"] and g.plan(W["iwp"]) == IWP == dsmm.PLANS[(3072, 32, "bf16")]
    w = W["iwp"]
    assert w.shape == (24576, 32) and torch.equal(w[:3072], own) and not w[3072:].any()
    w[3072:] = float("nan")
    fake.freed.clear()
    for rows in (64, 8192):
        x = torch.randn(1, 1, rows, 3072)
        y = dsmm.prefill_linear(x, w, dtype=None, ck=None)
        assert torch.equal(y, x @ own) and fake.multiplied[-1].shape == own.shape
    assert fake.freed == [id(t) for t in fake.multiplied] and id(w) not in fake.freed  # the copies, not the weight
    assert torch.isnan(x @ torch.cat([w[1:3072], w[3072:3073]])).any()  # one row too far would show
    with pytest.raises(AssertionError, match="only tt/fused/linears reads this weight for a step"):
        dsmm.linear(None, w, g.plan(w), dtype=None, ck=None, xs="shard")


def test_the_dsa_layer_has_no_other_way_for_a_step(monkeypatch):
    done, x = [], lambda rows: SimpleNamespace(shape=(1, 1, rows, 3072), dtype=BF16)
    out = lambda name: SimpleNamespace(name=name, dtype=BF16)  # noqa: E731
    ops = SimpleNamespace(ds=SimpleNamespace(plan=lambda w: f"plan of {w}"), ds_shard=lambda x, *w: "shard" if x.shape[-2] <= 32 else None, linear=lambda x, w, **k: done.append(("ttnn", w)) or out(w),
                          layer_norm=lambda t, *a: t, bf16=lambda t: t, f32=lambda t: t)
    layer = SimpleNamespace(ops=ops, wqkv="wqkv", iwp="iwp", iwq="iwq", Hq=8, hd=256, ihd=128, ih=4, idx_eps=0, w_scale=1.0, iq_w=0, iq_b=0, ik_w=0, ik_b=0)
    monkeypatch.setattr(dsa, "LN_FUSED", False)
    monkeypatch.setattr(dsa, "linears", SimpleNamespace(run=lambda x, w, p, splits: done.append((x, w, p, splits)) or ([out(n) for n in ("q", "k", "v", "ik")], out("w"))))
    monkeypatch.setattr(dsa, "ttnn", SimpleNamespace(slice=lambda t, b, e: out(f"{t.name}[{b[-1]}:{e[-1]}]"), deallocate=lambda t: done.append(("freed", getattr(t, "name", t))), multiply=lambda t, by: t))
    names = lambda ts: [t.name for t in ts]  # noqa: E731
    assert names(dsa.DSALayer.project(layer, x(3))) == ["q", "k", "v", "iwq", "ik", "w[0:4]"]
    assert done == [("shard", ["wqkv", "iwp"], ["plan of wqkv", "plan of iwp"], [PARTS_OF_QKV, None]), ("freed", "shard"), ("ttnn", "iwq")]
    done.clear()
    assert names(dsa.DSALayer.project(layer, x(64))) == ["wqkv[0:2048]", "wqkv[2048:2304]", "wqkv[2304:2560]", "iwq", "wqkv[2560:2688]", "iwp[0:4]"]
    assert done == [("ttnn", "wqkv"), ("freed", "wqkv"), ("ttnn", "iwq"), ("ttnn", "iwp")]


def test_the_gdp_layer_has_no_other_way_for_a_step(monkeypatch):
    done, x = [], lambda rows: SimpleNamespace(shape=(1, 1, rows, 3072))
    ops = SimpleNamespace(ds=SimpleNamespace(plan=lambda w: f"plan of {w}"), ds_shard=lambda x, *w: "shard" if x.shape[-2] <= 32 else None, linear=lambda x, w: done.append(("ttnn", w)) or w,
                          linear_ar=lambda *a, **k: "out", all_reduce=lambda out, parts: out, outs_take=lambda x: getattr(x, "outs", None))
    layer = SimpleNamespace(ops=ops, wqkvz="qkvz", wdb="db", wo="wo", mix=lambda *a, **k: "on")
    monkeypatch.setattr(gdp, "linears", SimpleNamespace(run=lambda *a: done.append(a) or ["P", "db"]))
    monkeypatch.setattr(gdp.ttnn, "deallocate", lambda t: done.append(("freed", t)))
    for rows, want in ((3, [("shard", ["qkvz", "db"], ["plan of qkvz", "plan of db"]), ("freed", "shard")]), (64, [("ttnn", "qkvz"), ("ttnn", "db")])):
        done.clear()
        assert gdp.GDPLayer.__call__(layer, x(rows), None) == "out" and done == [*want, ("freed", "on")]
    done.clear()  # the residual's program has run them (linears/joined.py): only the shard is left to free
    assert gdp.GDPLayer.__call__(layer, SimpleNamespace(shape=(1, 1, 3, 3072), outs=["P", "db"]), None) == "out" and done == [("freed", "shard"), ("freed", "on")]


def test_forms_without_a_kernel(calls):
    ok = [QKVZ, DB]
    for x, weights, plans in ((x_of(33), WEIGHTS, ok), (x_of(3, dtype=ttnn.float32), WEIGHTS, ok), (x_of(3, layout=ttnn.ROW_MAJOR_LAYOUT), WEIGHTS, ok), (x_of(3), WEIGHTS, ok[:1]), (x_of(3), [], []),
                              (x_of(3), WEIGHTS, [QKVZ, None]), (x_of(3), WEIGHTS[:1], [dsmm.Plan(3072, 2048, 8, "p3k4")]), (x_of(3), WEIGHTS[:1], [dsmm.Plan(768, 3072, 8, "r3w12")]),
                              (x_of(3), WEIGHTS[1:], [dsmm.Plan(3072, 32, 8, "r1w12")]), (x_of(3), [Tensor(dtype=ttnn.float32, address=2)], [QKVZ])):
        with pytest.raises(ValueError, match="linears: there is no kernel for this form"):
            linears.run(x, weights, plans)
