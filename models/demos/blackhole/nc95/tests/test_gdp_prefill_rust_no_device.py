# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of gdp_prefill in Rust (tt/fused/gdp_prefill/rust.py): the forms that they have, how units are
dealt, the kept programs, and that tools/gdp_prefill_rust_check.py notices what
it has to. The kernels themselves: that tool, on the simulator or a card."""

import re
from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.rust_library import Library  # noqa: E402
from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH, Tensor  # noqa: E402
from models.demos.blackhole.nc95.tools import gdp_prefill_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import gdp_prefill, rust_kept  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust  # noqa: E402


def test_forms():
    assert rust.unsupported_post(dv=64, rows=2, o_rows=6) is None
    assert rust.unsupported_post(dv=32, rows=2, o_rows=6) and rust.unsupported_post(dv=64, rows=2, o_rows=5)

    ok = dict(heads=12, columns=8448, width=64, rows=2, q_rows=6)
    assert rust.unsupported_pre(**ok) is None
    for other in (dict(columns=8447), dict(heads=17, columns=17 * 704), dict(width=96), dict(q_rows=5)):
        assert rust.unsupported_pre(**ok | other)


def test_g_and_beta_are_made_once():
    for rows in (1, 2, 4, 8, 16, 24, 32, 48, 64):
        for n in {min(12 * rows, 110), rows}:
            of = rust.gate_rows(rows, n)
            assert len(of) == n and sorted(x for x in of if x < rows) == list(range(rows)) and max(of) <= rows
    with pytest.raises(ValueError):
        rust.gate_rows(3, 2)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16, 24, 32, 48, 64])
def test_each_unit_once(rows):
    for units in (12 * rows, 2 * rows):
        for cores in (1, 5, 110):
            r = rust.runs(units, cores)
            assert [u for a, b in r for u in range(a, b)] == list(range(units)) and len(r) == min(units, cores)
            sizes = {b - a for a, b in r}
            assert max(sizes) - min(sizes) <= 1 and min(sizes) > 0
    assert max(b - a for a, b in rust.runs(12 * 64, 110)) == 7


@pytest.mark.parametrize("name", list(rust.SOURCES))
def test_a_kept_program_gets_the_numbers_of_each_call(monkeypatch, name):
    """the numbers of a call are shared ones, written once; the cores' own follow from the span's length and the heads"""
    lib = Library()
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(rust_kept.fp, "plans_mode", lambda: "on")
    own = (lambda n: [dict(gate=row) for row in rust.gate_rows(8, n)]) if name == "pre" else None

    def call(at, row0, real, front, rows=8, heads=12):
        tensors = {n: Tensor((1, 1, 32 * rows, 64), at + 8 * i) for i, n in enumerate("abc")}
        d = rust.program(name, tensors, dict(HEADS=heads), rows=rows, heads=heads, shared=dict(real=real, front=front, row0=row0), mesh=MESH, own=own)
        assert lib.words(d) == [at, at + 8, at + 16, row0, real, front]
        cores = list(lib.own(d).values())
        assert [u for a in cores for u in range(a["first"], a["end"])] == list(range(rows * heads)) and all(a["rows"] == rows and a.keys() <= {"first", "end", "rows", "gate"} for a in cores)
        return len(lib.built)

    assert [call(0, 0, 256, 0), call(100, 64, 7, 0), call(100, 0, 256, 31), call(200, 0, 0, 0)] == [1] * 4
    assert call(0, 0, 100, 0, rows=4) == 2 and call(0, 0, 256, 0, heads=6) == 3 and call(0, 8, 250, 0) == 3


def test_the_kernels_shared_numbers():
    for n, source in rust.SOURCES.items():
        found = re.search(r"\n    shared \{([^}]*)\}", open(source).read())[1]
        assert tuple(re.findall(r"(\w+): u32", found)) == rust.SHARED, n


def test_run(monkeypatch):
    """gdp_prefill.run gives post the tokens that count, as pre, for each span; the chunk op gets two cores per head and the constants, which stay"""
    seen, F, calls, freed = [], gdp_prefill.F, [], []
    t = lambda *s: SimpleNamespace(shape=s, device=lambda: None, tensor_topology=lambda: None, update_tensor_topology=lambda x: None)  # noqa: E731
    monkeypatch.setattr(F, "allocate", lambda shape, *a: t(*shape))
    monkeypatch.setattr(gdp_prefill, "pre", lambda *a, real, front, tb0, n, **kw: seen.append(("pre", n, tb0, real, front)))
    monkeypatch.setattr(gdp_prefill, "post", lambda *a, real, front, tb0, n, **kw: seen.append(("post", n, tb0, real, front)))
    monkeypatch.setattr(gdp_prefill, "ttnn", SimpleNamespace(
        copy=lambda *a: None, deallocate=freed.append, TILE_LAYOUT=None, ChunkGdnFusedProgramConfig=ttnn.ChunkGdnFusedProgramConfig,
        transformer=SimpleNamespace(chunk_gated_delta_rule=lambda *a, **kw: (calls.append(kw), (t(1), t(1)))[1])))
    const = {n: t(1) for n in ("eye", "tril", "ones", "masks")}
    gdp_prefill.run(t(1, 1, 256, 9), None, None, [], None, None, t(1), heads=2, span=96, real=100, front=3, const=const)
    assert len(calls) == 3 and all(kw["program_config"].num_receivers == 2 and kw["program_config"].num_producers is None and all(kw[n] is x for n, x in const.items()) for kw in calls)
    assert freed and not any(x is y for x in freed for y in const.values())
    want = [(96, 0, 96, 3), (96, 3, 4, 0), (64, 6, 0, 0)]
    assert seen == [(n, *w) for w in want for n in ("pre", "post")]
    seen.clear()
    gdp_prefill.run(t(1, 1, 40, 9), None, None, [], None, None, t(1), heads=2, span=96)
    assert seen == [("pre", 40, 0, None, 0), ("post", 40, 0, None, 0)] and "eye" not in calls[-1]


def test_the_chunk_ops_constants(monkeypatch):
    """as chunk_gated_delta_rule.cpp makes them (build_const_tiles), number by number"""
    monkeypatch.setattr(ttnn, "from_torch", lambda x, dtype, layout, mesh_mapper: x)  # without a device: no program for it
    monkeypatch.setattr(ttnn, "to_device", lambda x, mesh, **kw: x)
    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    x = gdp_prefill.constants(None)
    assert {n: tuple(t.shape) for n, t in x.items()} == dict(eye=(1, 1, 32, 32), tril=(1, 1, 32, 32), ones=(1, 1, 32, 32), masks=(1, 1, 32, 96)) and all(t.dtype == torch.float32 for t in x.values())
    for i in range(32):
        for j in range(32):
            assert (x["eye"][0, 0, i, j], x["tril"][0, 0, i, j], x["ones"][0, 0, i, j]) == (i == j, j <= i, 1)
            assert [x["masks"][0, 0, i, 32 * m + j] for m in range(3)] == [i < 16 and j < 16, i >= 16 and j >= 16, i >= 16 and j < 16]


def test_two_cores_per_head_fit_at_each_size():
    """ttnn finds a place for them, in one program, for the heads of a card with two cards (12) and with one (24)"""
    of = ttnn._ttnn.operations.transformer.chunk_gdn_fused_geometry
    for heads in (12, 24):
        for n in (32, 64, 128, 256, 512, 768, 1024, 1536, 2048):
            assert of(11, 10, heads, 3 * n // 32, Vt=2, fixed_nv=gdp_prefill.STATE_CORES)[0] == 2, (heads, n)


def test_a_full_span_comes_before_each_smaller_one():
    for n in (32, 64, 2048):
        cases = check.spans(n, wide=True)
        assert all(cases[i - 1] == (n, 0, 0) for i, (real, front, _) in enumerate(cases) if real < n - 5 and not front)
        assert all(front < real or not front for real, front, _ in cases)


def test_the_check_notices():
    y = torch.randn(64, 128).double()
    live = (torch.arange(64) < 40).view(-1, 1).expand(y.shape)
    x = torch.where(live, y, 0.0).float().bfloat16()
    want = {"out": ("error", y, live)}

    def bad(z, elsewhere=0, want=want, recorded=lambda card: True):
        return check.judge(([{"out": z}], elsewhere), want, recorded)[0]

    assert not bad(x.clone()) and bad(x, recorded=lambda card: False) == {"card 0: other bits than recorded": True}
    big = int(torch.where(live[:, 7], x[:, 7].abs().float(), 0.0).argmax())
    for row, by, what in ((big, 1 << 12, "error"), (40, 1, "padding")):
        z = x.clone()
        check.bits(z)[row, 7] ^= by
        assert any(what in k for k in bad(z)), what
    z = x.clone()
    z[50, 9] = -0.0  # is no 0 either
    assert bad(z) and bad(x, elsewhere=3)
    z[0, 0] = float("nan")
    assert any("error" in k for k in bad(z))
    z = x.clone()
    check.bits(z)[3, 3] ^= 1
    assert bad(z, want={"out": ("exact", x.double(), live)}) and not bad(z)  # which only the recorded bits notice


def pre(n, heads=2):
    b = SimpleNamespace(g=torch.Generator(), seed=1, ttnn=SimpleNamespace(bfloat16="bf16", float32="fp32"), OLD=7.0)
    return check.Pre(b, n, heads)


def test_the_controls(monkeypatch):
    """each planted wrong number is noticed, and the control says so if one isn't"""
    k = pre(32)
    want = k.want((20, 0, 0))
    got = {n: torch.where(on, x, 0.0).float() if n in ("g", "beta") else torch.where(on, x, 0.0).float().bfloat16() for n, (_, x, on) in want.items()}
    r = check.controls((([got, got], 0), want, k.label))
    assert r["ok"] and r["tried"] == 13, r
    monkeypatch.setitem(check.LIMITS, "q", (float("inf"),) * 2)
    assert check.controls((([got, got], 0), want, k.label))["bad"] == {"q, a live number": "not noticed"}


@pytest.mark.parametrize("case", [(64, 0, 0), (40, 0, 2), (33, 31, 0), (1, 0, 0), (0, 0, 0)])
def test_what_pre_has_to_give(case):
    """against a slow form: token by token from the tensors of a call, whose other numbers are rubbish"""
    k = pre(64)
    (real, front, row0), H = case, 2
    P, db, win, *taps, gc = [x[0, 0].double() for x, _ in k.inputs(case, True)]
    want = k.want(case)
    history = [*win[:3]]
    for t in range(64):
        rows = {n: (y[3 * t : 3 * t + 3], on[3 * t : 3 * t + 3]) for n, (_, y, on) in want.items() if n != "window"}
        if not front <= t < real:
            assert not any(on.any() for _, on in rows.values())
            continue
        history.append(P[32 * row0 + t, : H * 704])
        y = sum(taps[i][0] * history[i - 4] for i in range(4))
        y = (y * torch.sigmoid(y)).float().bfloat16().double()
        assert torch.equal(rows["q"][0][2], y[: H * 128]) and rows["q"][1].sum(1).tolist() == [0, 0, H * 128]
        for h in range(H):
            for i in range(3):
                at = H * 128 + (3 * h + i) * 128
                assert torch.equal(rows["k"][0][i, h * 128 : h * 128 + 128], y[at : at + 128])
                at = H * 512 + (3 * h + i) * 64
                assert torch.equal(rows["v"][0][i, h * 64 : h * 64 + 64], y[at : at + 64])
                assert abs(rows["beta"][0][i, h] - torch.sigmoid(db[32 * row0 + t, H + 3 * h + i])) < 1e-12
            assert abs(rows["g"][0][0, h] - gc[0, 32 + h] * torch.log1p(torch.exp(db[32 * row0 + t, h] + gc[0, h]))) < 1e-9
        assert rows["g"][1].sum(1).tolist() == [H, 0, 0] and rows["beta"][1].sum(1).tolist() == [H] * 3
    assert ("window" in want) == (real > 0)
    if real:
        assert torch.equal(want["window"][1][:3], torch.stack(history[-3:])) and not want["window"][2][3:].any()


def test_what_the_planted_errors_do():
    k = pre(32)
    assert k.planted((32, 0, 0)) == {"k: error", "v: error", "q: error"}
    assert k.planted((1, 0, 0)) == {"q: error", "q: padding not 0", "k: padding not 0", "v: padding not 0"}
    assert k.planted((32, 30, 0)) == {"k: error", "v: error"} and not k.planted((0, 0, 0))
