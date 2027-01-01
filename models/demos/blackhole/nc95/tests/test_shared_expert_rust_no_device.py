# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of tt/fused/shared_expert: which core works on which columns, that the multicasts don't meet, one program for all numbers of rows, the forms that are refused, and when the
model takes it. The kernel itself: tools/shared_expert_check.py on a card."""

from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import library  # noqa: E402,F401
from models.demos.blackhole.nc95.tools import shared_expert_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt import dsmm, moe  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import linears, rust_kept, shared_expert  # noqa: E402

PORTS = [(0, 9), (0, 1), (0, 7), (0, 3), (6, 9), (6, 1), (6, 6), (6, 4)]  # what our cards say for NoC 0
BF8, BF16 = ttnn.bfloat8_b, ttnn.bfloat16
PLANS = [dsmm.PLANS[3072, 2048, "bf8"], dsmm.PLANS[2048, 3072, "bf8"]]
# A core's number on the NoC leaves out the columns without cores, so neighbours can have numbers that aren't
MESH = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10), get_optimal_dram_bank_to_logical_worker_assignment=lambda noc: [ttnn.CoreCoord(*c) for c in PORTS],
                       worker_core_from_logical_core=lambda c: ttnn.CoreCoord(c.x + (c.x > 6), c.y + 2))


class Tensor(SimpleNamespace):
    def buffer_address(self):
        return self.address

    def device(self):
        return MESH

    def memory_config(self):
        return self.config

    def tensor_topology(self):
        return "of x"

    def update_tensor_topology(self, x):
        self.topology = x


def x_of(rows, **more):
    return Tensor(**dict(shape=(1, 1, rows, 3072), dtype=BF16, layout=ttnn.TILE_LAYOUT, address=1, config=dsmm.act_config(3072, 8)) | more)


WEIGHTS = [Tensor(dtype=BF8, address=2 + i, config=p.weight_memory_config()) for i, p in enumerate(PLANS)]


@pytest.fixture
def calls(library, monkeypatch):  # noqa: F811
    monkeypatch.setattr(shared_expert, "helper", lambda: library)
    library.classes["Job"] = lambda **kw: kw
    monkeypatch.setattr(shared_expert, "PROGRAMS", rust_kept.Programs())
    made = []
    monkeypatch.setattr(shared_expert.fp, "allocate", lambda shape, dtype, layout, mesh, config: made.append(Tensor(shape=tuple(shape), dtype=dtype, config=config, address=100 + len(made))) or made[-1])
    monkeypatch.setattr(shared_expert.ttnn, "deallocate", lambda t: setattr(t, "freed", True))
    library.made = made
    return library


def test_one_program_for_all_rows(calls):
    for rows in range(1, 17):
        out = shared_expert.run(x_of(rows), WEIGHTS, PLANS, 16.0)
        assert out.shape == (1, 1, rows, 3072) and out.dtype == ttnn.float32 and out.config == dsmm.act_config(3072, 8) and out.topology == "of x" and not hasattr(out, "freed")
    assert len(calls.built) == 1 and [g[1] for g in calls.given] == [dict(rows=n) for n in range(1, 17)]
    middle = [t for t in calls.made if t.dtype == BF16]
    assert len(middle) == 16 and all(t.freed and t.shape == (1, 1, 96, 2048) for t in middle)


def placed():
    kernel = SimpleNamespace(Job=lambda **kw: kw)
    return shared_expert.cores(MESH, kernel, None)


@pytest.fixture
def at(calls):
    return placed()


def test_every_column_has_one_core(at):
    jobs = [(c, a["job"]) for c, a in at[0] if a["job"]]
    assert len(jobs) == 32 and len(at[0]) == 36 and {c for c, _ in at[0]} == {(x, y) for x in shared_expert.COLUMNS for y in range(1, 10)}
    # Columns in the whole weight: a bank has 8 of sw1's and 12 of sw2's
    for first, mine, width, per_bank, all_ in (("first", "column1", 2, 8, 64), ("page", "column2", 3, 12, 96)):
        assert PLANS[all_ == 96].bank_tiles == per_bank
        assert all(j["bank"] * per_bank + j[mine] == j[first] for _, j in jobs)
        assert sorted(j[first] + i for _, j in jobs for i in range(width)) == list(range(all_))
    assert sorted((j["bank"], j["channel"]) for _, j in jobs) == [(b, c) for b in range(8) for c in range(4)]


def links(a, rectangle, noc=linears.NOC):
    """The links of a multicast on NoC 1 from core a to a rectangle, both in places on the NoC: to the left and up, round its edges. Blackhole: first along y or x, here all that either way can use"""
    (ax, ay), (x0, y0, x1, y1) = a, rectangle
    left = lambda f, t: {(f - i) % noc[0] for i in range((f - t) % noc[0])}  # noqa: E731
    up = lambda f, t: {(f - i) % noc[1] for i in range((f - t) % noc[1])}  # noqa: E731
    out = {("x", x, ay) for x in left(ax, x0)} | {("y", x, y) for x in range(x0, x1 + 1) for y in up(ay, y0)}
    return out | {("y", ax, y) for y in up(ay, y0)} | {("x", x, y) for y in range(y0, y1 + 1) for x in left(ax, x0)}


def test_the_multicasts_do_not_meet(at):
    """Two multicasts that reserve their ways at the same time and meet can stop each other on Blackhole. And each core gets the middle result once"""
    place = lambda c: (linears.PLACES[c[0]], c[1] + 2)  # noqa: E731
    working = [c for c, _ in at[0]]
    used, reached = [], []
    for (c, a), columns in zip(at[1], [shared_expert.SENDERS[c] for c in shared_expert.sender_cores()]):
        to = [w for w in working if w[0] in columns]
        ((_, rectangle),) = [a["to"]] if isinstance(a["to"], tuple) else a["to"]
        assert rectangle[0][4] == len(to) and c not in working
        p = [place(w) for w in to]
        used.append(links(place(c), (min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p))))
        reached += to
    assert sorted(reached) == sorted(working)
    assert all(not a & b for i, a in enumerate(used) for b in used[:i])


def test_forms_without_a_kernel(calls):
    other = dsmm.Plan(3072, 2048, 8, "r2w12")
    for x, weights, plans, clamp in ((x_of(3), WEIGHTS, PLANS, 8.0), (x_of(17), WEIGHTS, PLANS, 16.0), (x_of(3, dtype=ttnn.float32), WEIGHTS, PLANS, 16.0), (x_of(3, layout=ttnn.ROW_MAJOR_LAYOUT), WEIGHTS, PLANS, 16.0),
                                     (x_of(3, shape=(2, 1, 3, 3072)), WEIGHTS, PLANS, 16.0), (x_of(3, shape=(1, 1, 3, 2048)), WEIGHTS, PLANS, 16.0), (x_of(3, config=ttnn.DRAM_MEMORY_CONFIG), WEIGHTS, PLANS, 16.0),
                                     (x_of(3), WEIGHTS[::-1], PLANS[::-1], 16.0), (x_of(3), WEIGHTS, [None, PLANS[1]], 16.0), (x_of(3), [WEIGHTS[0], Tensor(dtype=BF16, address=3, config=WEIGHTS[1].config)], PLANS, 16.0),
                                     (x_of(3), [Tensor(dtype=BF8, address=3, config=ttnn.DRAM_MEMORY_CONFIG), WEIGHTS[1]], PLANS, 16.0)):
        with pytest.raises(ValueError, match="shared_expert: there is no kernel for this form"):
            shared_expert.run(x, weights, plans, clamp)
    assert not calls.built and not calls.made
    shared_expert.run(x_of(3), WEIGHTS, [other, PLANS[1]], 16.0)  # where the numbers are is what counts, not how ttnn's matmul would read them


@pytest.mark.parametrize("rows,parts,gathered", [(1, True, True), (16, True, True), (3, False, False)])
def test_the_model_takes_it_for_steps(monkeypatch, rows, parts, gathered):
    log = []
    layer = moe.MoELayer.__new__(moe.MoELayer)
    layer.sw1, layer.sw2, layer.d = "sw1", "sw2", SimpleNamespace(relu2_clamp=16.0, dim=3072)
    layer.ops = SimpleNamespace(tp=2, ds=SimpleNamespace(plan=lambda w: f"plan {w}"), ds_shard=lambda x, w: log.append(("shard", w)) or "x")
    monkeypatch.setattr(moe.shared_expert, "run", lambda *a: log.append(a) or "y")
    monkeypatch.setattr(moe.ttnn, "deallocate", lambda t: log.append(("free", t)))
    monkeypatch.setattr(moe.dsmm, "to_dram", lambda y, n, rows: log.append((y, n, rows)) or "out")
    assert layer._shared(SimpleNamespace(shape=(1, 1, rows, 3072)), parts) == "out"
    assert log == [("shard", "sw1"), ("x", ["sw1", "sw2"], ["plan sw1", "plan sw2"], 16.0), ("free", "x"), ("y", 3072, gathered)]


def test_more_rows_go_the_prompts_way(monkeypatch):
    layer = moe.MoELayer.__new__(moe.MoELayer)
    layer.sw1, layer.sw2, layer.d = "sw1", "sw2", SimpleNamespace(relu2_clamp=16.0)
    layer.ops = SimpleNamespace(linear=lambda x, w: f"{w} of x", linear_ar=lambda h, w, parts: (h, w, parts))
    monkeypatch.setattr(moe, "_relu2_bf16", lambda ops, x, clamp, w: f"relu2 of {x}")
    monkeypatch.setattr(moe.shared_expert, "run", None)
    assert layer._shared(SimpleNamespace(shape=(1, 1, 17, 3072)), False) == ("relu2 of sw1 of x", "sw2", False)


def test_the_check_tool_sees_small_errors():
    x, w1, w2 = check.made_up()
    want = check.exact(x, w1, w2)
    noise = torch.randn(want.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * want.norm(dim=-1, keepdim=True) / want.shape[-1] ** 0.5
    assert check.judge(want + 2.7e-3 * noise, want)[2]
    bad = want.clone()
    bad[5, :32] = 0  # one tile of one row
    assert not any(check.judge(v, want)[2] for v in (want + 5e-3 * noise, want * 1.002, bad, want * float("nan")))
    h = x.double() @ w1.double()
    assert h.abs().max() > 40 and h[h.abs().amax(-1).argmin()].abs().max() < 8  # where the tanh is flat, and where it is a line
