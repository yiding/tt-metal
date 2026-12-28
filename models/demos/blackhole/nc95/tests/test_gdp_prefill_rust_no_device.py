# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of gdp_prefill in Rust (tt/fused/gdp_prefill/rust.py): the switch, the forms that take the C++ path,
errors without the toolchain, how units are dealt, the kept programs, and that tools/gdp_prefill_rust_check.py notices what
it has to. The kernels themselves: that tool, on the simulator or a card."""

import os
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.rust_library import Library  # noqa: E402
from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH, Tensor  # noqa: E402
from models.demos.blackhole.nc95.tools import gdp_prefill_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tools import gdp_prefill_rust_model as model  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import gdp_prefill, rust_kept  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in rust.SOURCES})
    monkeypatch.delenv(rust.SWITCH, raising=False)


def test_switch(monkeypatch):
    assert not rust.enabled() and not rust.select("post", None)
    monkeypatch.setenv(rust.SWITCH, "1")
    assert rust.select("post", None) and not rust.select("post", "another form")
    assert rust.RAN["post"] == {"rust": 1, "cpp": 2, "cpp_because": {"another form": 1}}
    monkeypatch.setenv(rust.SWITCH, "yes")
    with pytest.raises(ValueError):
        rust.enabled()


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


def test_missing_toolchain(monkeypatch, tmp_path):
    for root in (None, str(tmp_path)):
        monkeypatch.delenv("TT_METAL_RUST_TOOLCHAIN", raising=False)
        if root:
            monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", root)
        with pytest.raises(RuntimeError, match="TT_METAL_RUST_TOOLCHAIN"):
            rust.helper()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)  # as if it can't be imported
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        rust.helper()


def test_switch_off_needs_no_toolchain():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust\n"
            "assert not rust.select('post', None) and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", rust.SWITCH)}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "rust" not in p and "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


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


def test_run_says_which_tokens_count(monkeypatch):
    """gdp_prefill.run gives post the tokens that count, as pre2, for each span"""
    seen, F = [], gdp_prefill.F
    t = lambda *s: SimpleNamespace(shape=s, device=lambda: None, tensor_topology=lambda: None, update_tensor_topology=lambda x: None)  # noqa: E731
    monkeypatch.setattr(F, "allocate", lambda shape, *a: t(*shape))
    monkeypatch.setattr(gdp_prefill, "PRE_V2", True)
    monkeypatch.setattr(gdp_prefill, "pre2", lambda *a, real, front, tb0, n, **kw: seen.append(("pre", n, tb0, real, front)))
    monkeypatch.setattr(gdp_prefill, "post", lambda *a, real, front, tb0, n, **kw: seen.append(("post", n, tb0, real, front)))
    monkeypatch.setattr(gdp_prefill, "ttnn", SimpleNamespace(
        copy=lambda *a: None, deallocate=lambda *a: None, TILE_LAYOUT=None,
        transformer=SimpleNamespace(chunk_gated_delta_rule=lambda *a, **kw: (t(1), t(1)))))
    gdp_prefill.run(t(1, 1, 256, 9), None, None, [], None, None, t(1), heads=2, span=96, real=100, front=3)
    want = [(96, 0, 96, 3), (96, 3, 4, 0), (64, 6, 0, 0)]
    assert seen == [(n, *w) for w in want for n in ("pre", "post")]
    seen.clear()
    gdp_prefill.run(t(1, 1, 40, 9), None, None, [], None, None, t(1), heads=2, span=96)
    assert seen == [("pre", 40, 0, None, 0), ("post", 40, 0, None, 0)]


@pytest.mark.parametrize("source", list(rust.SOURCES))
def test_kernels_are_safe(source):
    text = open(rust.SOURCES[source]).read()
    assert "unsafe {" not in text and "unsafe fn" not in text and "#![forbid(unsafe_code)]" in text


def test_a_full_span_comes_before_each_smaller_one():
    for n in (32, 64, 2048):
        cases = check.spans(n, wide=True)
        assert all(cases[i - 1] == (n, 0, 0) for i, (real, front, _) in enumerate(cases) if real < n - 5 and not front)
        assert all(front < real or not front for real, front, _ in cases)


def test_the_check_notices():
    y = torch.randn(64, 128).double()
    live = (torch.arange(64) < 40).view(-1, 1).expand(y.shape)
    x = torch.where(live, y, 0.0).float().bfloat16()
    want, cpp = {"out": ("error", y, live)}, ([{"out": x}], 0)

    def bad(z, same_bits=False, elsewhere=0, want=want):
        return check.judge(cpp, ([{"out": z}], elsewhere), want, same_bits)[0]

    assert not bad(x.clone(), True)
    for row, by, same_bits, what in ((39, 1, True, "other bits"), (39, 1 << 14, False, "error"), (40, 1, False, "padding")):
        z = x.clone()
        check.bits(z)[row, 7] ^= by
        assert any(what in k for k in bad(z, same_bits)), what
    z = x.clone()
    z[50, 9] = -0.0  # is no 0 either
    assert bad(z) and bad(x, elsewhere=3)
    z[0, 0] = float("nan")
    assert any("error" in k for k in bad(z))
    z = x.clone()
    check.bits(z)[3, 3] ^= 1
    assert bad(z, want={"out": ("exact", x.double(), live)})


def pre(n, heads=2):
    b = SimpleNamespace(g=torch.Generator().manual_seed(1), ttnn=SimpleNamespace(bfloat16="bf16", float32="fp32"), OLD=7.0)
    return check.Pre(b, n, heads)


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


def layer(noise=0.0, H=2, N=40):
    """a record as tools/gdp_prefill_rust_model.py keeps it; noise: the relative error put into the Rust results, on top of 1e-5"""
    g = torch.Generator().manual_seed(1)
    rnd = lambda *s: torch.randn(2, *s, generator=g)  # noqa: E731
    C = H * 704
    r = {"P": rnd(N, C + 64 * H), "db": rnd(N, 64), "gc": rnd(32, 64), "onw": rnd(64 * H), "taps": rnd(4, C),
         "before": {"win": rnd(3, C), "S": rnd(H, 128, 64)}, "the model's bits": True}
    r["gc"][:, :, 32:] = -r["gc"][:, :, 32:].abs()
    want = [model.reference(r["P"][c], r["db"][c], r["before"]["win"][c], r["taps"][c], r["gc"][c], r["onw"][c], r["before"]["S"][c]) for c in range(2)]
    for arm, e in (("cpp", 1e-5), ("rust", 1e-5 * (1 + noise))):
        r[arm] = {n: torch.stack([(w[i] * (1 + e)).float() for w in want]) for i, n in enumerate(("out", "S"))} | {"win": r["before"]["win"]}
    return r


def test_reference_is_the_steps_one():
    from models.demos.blackhole.nc95.tools.n5a_step_check import reference

    r = layer()
    a = [r[n][0] for n in ("P", "db")]
    H, gc = 2, r["gc"][0]
    out, S = model.reference(*a, r["before"]["win"][0], r["taps"][0], gc, r["onw"][0], r["before"]["S"][0])
    ref = reference(*a, r["before"]["win"][0], r["taps"][0], gc[0, :H], gc[0, 32 : 32 + H], r["onw"][0], r["before"]["S"][0], H, 40)
    assert torch.allclose(out.float(), ref[0], rtol=1e-6) and torch.allclose(S.float(), ref[1], rtol=1e-6)


def record(tmp_path, noises=(0.0, 0.0), kl=1.0, cut=1.0):
    file = str(tmp_path / "x.pt")
    torch.save([layer(n) for n in noises], file)
    runs = {"first of the oracle": [1, 2]} | {f"{arm} {s}": {"kl": [0.1 * f, 0.2 * f], "first": [1, 3]} for arm, f in (("cpp", 1.0), ("rust", kl)) for s in (0, 1)}
    d = {"done": True, "layers": {"x": {"file": file, "layers": len(noises), "not the model's bits": []}}, "kl": {"x": runs},
         "fronts": [{"cpp": {"S": 0.01, "win": 0.0}, "rust": {"S": 0.01 * cut, "win": 0.0}}]}
    return d, {"x": [model.layer_errors((file, n, c)) for n in range(len(noises)) for c in range(2)]}


def test_model_rules(tmp_path):
    d, e = record(tmp_path)
    v = model.judge(d, e)
    assert v["ok"] and v["kl pooled"]["ratio"] == 1 and v["kl"]["x"]["as the oracle"] == [1, 1], v
    assert not model.judge(d | {"done": False}, e)["ok"]
    d["layers"]["x"]["not the model's bits"] = [1]
    assert model.judge(d, e)["bad"] == ["x: the replay with C++ isn't the model"]


@pytest.mark.parametrize("change", [dict(noises=(0.03, 0.03)), dict(noises=(0.12, -0.12)), dict(kl=1.03), dict(cut=1.2)])
def test_model_rules_notice(tmp_path, change):
    assert not model.judge(*record(tmp_path, **change))["ok"]


def test_model_rules_notice_a_window(tmp_path):
    d, e = record(tmp_path)
    d["fronts"][0]["rust"]["win"] = 1e-9
    e["x"][3]["window"] = False
    assert model.judge(d, e)["bad"] == ["x: another window", "cut prompts: win"]


def test_cuts():
    c = model.cuts()
    assert sum(x[2] % 32 == 1 for x in c) == 32 and len(c) == 96 and {x[2] % 32 for x in c} == set(range(1, 32)) and c == model.cuts()
    assert all(300 <= P <= 1500 and 32 < cut <= P - 32 and at + P <= 3500 for _, at, cut, P in c)


def test_more_cuts():
    sizes = [6665 + 60 * i for i in range(24)]
    c = model.more_cuts([{"tokens": [0] * n} for n in sizes])
    assert len(c) == 96 and c == model.more_cuts([{"tokens": [0] * n} for n in sizes])
    assert all(cut % 32 == 1 and 33 <= cut <= tokens - 32 and 300 <= tokens <= 1500 for _, _, cut, tokens in c)
    for text, n in enumerate(sizes):  # four places in the text, none on another
        at = sorted((a, a + tokens) for t, a, _, tokens in c if t == text)
        assert len(at) == 4 and at[-1][1] <= n and all(x[1] <= y[0] for x, y in zip(at, at[1:]))


@pytest.mark.parametrize("one, others, spread, verdicts", [
    (1.0, 1.0, 0.6, ("passes", "passes")), (2.0, 1.0, 0.1, ("fault", "fault")), (1.3, 0.8, 0.3, ("passes", "fault")),
    (1.2, 1.0, 1.0, ("passes", "undecided")), (1.05, 1.05, 0.02, ("fault", "fault"))])
def test_cuts_rule(one, others, spread, verdicts):
    """one, others: Rust / C++ with one token before the cut, and else; spread: of its logarithm, half the cuts each way"""
    rows, value = [], lambda x: {**{k: x for k in ("last", "last 32", "behind", "S")}, "win": 0.0, "layers": [[x] * 4] * 2}
    for i, (_, _, cut, _) in enumerate(model.cuts()):
        f = (one if cut % 32 == 1 else others) * 2.718281828 ** (spread if i % 2 else -spread)
        rows.append({"front": cut % 32, "cpp": value(0.1), "noise": value(0.1), "rust": value(0.1 * f)})
    v = model.judge_cuts(rows)
    assert (v["all"]["verdict"], v["front 1"]["verdict"]) == verdicts and v["ok"] == (verdicts == ("passes", "passes")), v


def test_one_cut():
    """the rows that belong together are compared: a model whose hidden rows and outputs are the tokens' numbers"""
    ns = SimpleNamespace

    class Fake:
        def reset_state(self, st):
            st["pos"], self.states = 0, 0

        def _first_token(self, h):
            pass

    m, st, off = Fake(), {}, {"by": 0.0}
    module = ns(run=lambda x: x)
    whole_state = lambda *_: {"S 0": torch.ones(2), "win 0": torch.ones(2), "last hidden": torch.ones(2)}  # noqa: E731

    def prefill(toks, st, seg):
        a = st["pos"] // 32 * 32
        rows = torch.tensor([1.0 + t if t >= st["pos"] else -99.0 for t in range(a, len(toks))]).view(-1, 1)
        rows[-1] += off["by"] if a else 0.0
        module.run(rows)
        st["pos"] = len(toks)
        m._first_token(rows)

    m.prefill = prefill
    old, old_state, old_env = model.cards, model.state_of, os.environ.get(rust.SWITCH)
    model.cards, model.state_of = (lambda t: torch.stack([t, t]).view(2, 1, 1, *t.shape)), whole_state
    try:
        with model.Seen(m, module) as seen:
            same, whole = model.one_cut(m, st, seen, list(range(300)), 65, "cpp")
            off["by"] = 0.5
            other, _ = model.one_cut(m, st, seen, list(range(300)), 65, "rust", whole=whole)
    finally:
        model.cards, model.state_of = old, old_state
        os.environ.pop(rust.SWITCH) if old_env is None else os.environ.update({rust.SWITCH: old_env})
    assert same == {"last": 0, "last 32": 0, "behind": 0, "S": 0, "win": 0, "layers": [[0] * 4]}, same
    assert other["last"] > 0 and other["last 32"] > 0 and other["behind"] == 0 and "_first_token" not in vars(m)
