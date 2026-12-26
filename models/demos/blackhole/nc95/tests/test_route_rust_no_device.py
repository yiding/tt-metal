# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of moe_route's Rust kernels (NC95_ROUTE_RUST, tt/fused/moe_route/rust.py): the switch, the forms
that take the C++ path, errors without the toolchain, who sends which row to which core, the program plan, and that
tools/route_rust_check.py's comparisons see small errors. The kernels themselves: that tool, on the simulator."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import route_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt import expert_cache as EC  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import moe_route  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_route import rust  # noqa: E402

FORM = dict(k=10, experts=512, rows=3, dense=False, no_lat=False, zones=False, cores=None)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {"rust": 0, "cpp": 0, "cpp_because": {}})
    monkeypatch.delenv("NC95_ROUTE_RUST", raising=False)


def test_switch(monkeypatch):
    assert not rust.enabled() and not rust.select(**FORM)
    monkeypatch.setenv("NC95_ROUTE_RUST", "1")
    assert all(rust.select(**dict(FORM, rows=n)) for n in range(1, 17))
    assert rust.RAN == {"rust": 16, "cpp": 1, "cpp_because": {}}
    monkeypatch.setenv("NC95_ROUTE_RUST", "yes")
    with pytest.raises(ValueError):
        rust.enabled()


def test_other_forms_take_the_cpp_path(monkeypatch):
    monkeypatch.setenv("NC95_ROUTE_RUST", "1")
    others = (dict(k=8), dict(experts=256), dict(rows=17), dict(dense=True), dict(no_lat=True), dict(zones=True), dict(cores=16))
    for x in others:
        assert rust.unsupported(**dict(FORM, **x)) and not rust.select(**dict(FORM, **x))
    assert rust.RAN["rust"] == 0 and rust.RAN["cpp"] == len(others) == len(rust.RAN["cpp_because"])


@pytest.mark.parametrize("switch, dense, arm", [("0", False, "cpp"), ("1", False, "rust"), ("1", True, "cpp")])
def test_run_asks_the_switch(monkeypatch, switch, dense, arm):
    monkeypatch.setenv("NC95_ROUTE_RUST", switch)
    monkeypatch.setattr(moe_route, "run_mc", lambda *a, **k: "cpp")
    monkeypatch.setattr(rust, "run", lambda *a, **k: "rust")
    assert moe_route.run(SimpleNamespace(shape=[1, 1, 3, 512]), None, None, k=10, e_local=256, scale=3.16, dense=dense) == arm
    assert rust.RAN[arm] == 1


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
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused.moe_route import rust\n"
            f"assert not rust.select(**{FORM!r}) and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", "NC95_ROUTE_RUST")}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "rust" not in p and "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.parametrize("split", [1, 2])
@pytest.mark.parametrize("rows", range(1, 17))
def test_who_sends_what(rows, split):
    """each row's core gets the list of each tile once, all from readers or all from writers as its argument says, and
    no processor sends more lines than its buffer has"""
    kernel = SimpleNamespace(Args=lambda **k: SimpleNamespace(**k), From=SimpleNamespace(Readers=lambda: "readers", Writers=lambda: "writers"))
    noc = [(100 + r, 7) for r in range(rows)]
    tiles, to_rows = rust.tile_args(kernel, noc, rows=rows, split=split), rust.row_args(kernel, rows=rows, entry=2)
    lines, got = -(-rows // (2 * split)), {}
    assert len(tiles) == 16 * split and [a.tile for a in tiles] == [t for t in range(16) for _ in range(split)]
    for a in tiles:
        for who, mine, places in (("readers", a.by_reader, a.to), ("writers", a.by_writer, a.to2)):
            of = [r for r in range(rows) if mine >> r & 1]
            assert mine < 1 << rows and len(of) == len(places) <= lines
            for i, (r, (first, n, place, cores)) in enumerate(zip(of, places)):
                assert (first, n, place, cores) == (i, 1, a.tile, [noc[r]])
                got.setdefault((r, who), []).append(place)
    assert [a.row for a in to_rows] == list(range(rows)) and all(a.entry == 2 for a in to_rows)
    assert got == {(a.row, a.from_): list(range(16)) for a in to_rows}


def _descriptor(addresses, entry=0):
    core = lambda i: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(i, 0), ttnn.CoreCoord(i, 0))])  # noqa: E731
    kernels = [ttnn.KernelDescriptor(kernel_source=f"{name}.rs", core_ranges=core(i), compile_time_args=[1], common_runtime_args=addresses[i],
                                     runtime_args=[(ttnn.CoreCoord(i, 0), [i, entry])], config=config)
               for i, name in enumerate(("tiles", "rows")) for config in (ttnn.ReaderConfigDescriptor(), ttnn.ComputeConfigDescriptor(), ttnn.WriterConfigDescriptor())]
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])
    desc.custom_program_hash = 5
    return desc


def test_plans(monkeypatch):
    """a planned program is the built one with this call's addresses, and `check` sees what the key forgot"""
    monkeypatch.setattr(rust, "PLANS", rust.fp.MeshCache())
    monkeypatch.delenv(rust.fp.PLANS_ENV, raising=False)
    mesh, built = object(), []
    ask = lambda addresses, key=("k",), m=mesh, **k: rust.planned(lambda: built.append(1) or _descriptor(addresses, **k), key, addresses, m)  # noqa: E731
    first, second = ask([[1, 2], [3, 4]]), ask([[5, 6], [7, 8]])
    assert len(built) == 1 and second.custom_program_hash == 5
    assert rust.fp.describe(second) == rust.fp.describe(_descriptor([[5, 6], [7, 8]]))
    assert rust.fp.describe(first) == rust.fp.describe(_descriptor([[1, 2], [3, 4]]))
    ask([[1, 2], [3, 4]], key=("other",))
    ask([[1, 2], [3, 4]], m=object())
    assert len(built) == 3
    monkeypatch.setenv(rust.fp.PLANS_ENV, "check")
    ask([[9, 9], [7, 8]])
    with pytest.raises(RuntimeError, match="not the one"):
        ask([[9, 9], [7, 8]], entry=1)
    monkeypatch.setenv(rust.fp.PLANS_ENV, "off")
    ask([[9, 9], [7, 8]])
    assert len(built) == 6


def test_the_checks_expected_outputs():
    """`whole` against moe_route's own unpacking and the host's remap"""
    T, g = 3, torch.Generator().manual_seed(1)
    experts = torch.stack([torch.randperm(512, generator=g)[:10] for _ in range(T)])
    w, lat = torch.rand(T, 10, generator=g), torch.randn(T, 768, generator=g).bfloat16()
    table = check.tables(2)[1, 1]
    out = check.whole(experts, w.view(torch.int32), table[experts].long(), lat)
    ids, ws, lt = moe_route.unpack_record(check.signed(out["record"]), T, 10, 768)
    assert len(out["record"]) == moe_route.record_words(T, 10, 768)
    assert torch.equal(ids, experts) and torch.equal(ws, w) and torch.equal(lt, lat)
    ref_ids, ref_ws = EC.remap_reference(table.reshape(1, 512).numpy(), 0, experts.reshape(-1).numpy(), w.reshape(-1).numpy())
    assert torch.equal(out["ids"], torch.as_tensor(ref_ids).long().flatten())
    assert torch.equal(out["ws"][:30, 0].view(torch.float32), torch.as_tensor(ref_ws).float().flatten())
    assert out["ws"].shape == (32, 32) and not out["ws"][30:].any() and not out["ws"][:, 1:].any()


def test_the_checks_limit_for_weights():
    case = lambda cpp, rust_: {"cpp": dict(sum=100 * cpp**2, n=100, max=cpp, tied=None), "rust": dict(sum=100 * rust_**2, n=100, max=rust_, tied=None)}  # noqa: E731
    assert check.weights([case(2e-7, 6.5e-8)])["ok"]
    assert not check.weights([case(2e-7, 1.2e-7)])["ok"] and not check.weights([case(5e-8, 6e-8)])["ok"]


def test_kernels_are_safe_rust():
    for name, src in rust.SOURCES.items():
        assert "#![forbid(unsafe_code)]" in Path(src).read_text(), name
    for p in Path(rust.KDIR).glob("*.rs"):
        assert "unsafe" not in p.read_text().replace("forbid(unsafe_code)", ""), p
