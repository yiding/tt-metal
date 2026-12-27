# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of head_argmax in Rust (tt/fused/head_argmax/rust.py) and of the sampler's switch (tt/fused/sampler_rust.py): the
switch, errors without the toolchain, what a program is made of and when it is used again, and that the check's own judge knows the law
and notices an error. The kernel itself: tools/argmax_rust_check.py, on the simulator or a card."""

import os
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import argmax_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import head_argmax, resid, sampler_rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.head_argmax import rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.moe_route import rust as route  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(sampler_rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in sampler_rust.PARTS})
    monkeypatch.delenv(sampler_rust.SWITCH, raising=False)


def test_switch(monkeypatch):
    assert sampler_rust.wanted() == () and not sampler_rust.select("argmax")
    for v, parts in (("0", ()), ("1", sampler_rust.PARTS), ("argmax", ("argmax",))):
        monkeypatch.setenv(sampler_rust.SWITCH, v)
        assert sampler_rust.wanted() == parts and sampler_rust.select("argmax") == bool(parts)
    assert not sampler_rust.select("argmax", "a form") and sampler_rust.RAN["argmax"] == {"rust": 2, "cpp": 3, "cpp_because": {"a form": 1}}
    for v in ("", "yes", "argmax,", "argmax,other"):
        monkeypatch.setenv(sampler_rust.SWITCH, v)
        with pytest.raises(ValueError, match=sampler_rust.SWITCH):
            sampler_rust.select("argmax")


def test_missing_toolchain(monkeypatch, tmp_path):
    for root in (None, str(tmp_path)):
        monkeypatch.delenv("TT_METAL_RUST_TOOLCHAIN", raising=False)
        if root:
            monkeypatch.setenv("TT_METAL_RUST_TOOLCHAIN", root)
        with pytest.raises(RuntimeError, match="TT_METAL_RUST_TOOLCHAIN"):
            sampler_rust.helper()
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tt-rust-kernel").write_text("")
    monkeypatch.setitem(sys.modules, "ttnn_rust", None)  # as if it can't be imported
    with pytest.raises(RuntimeError, match="PYTHONPATH"):
        sampler_rust.helper()


def test_switch_off_needs_no_toolchain():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused import head_argmax, sampler_rust\n"
            "assert not sampler_rust.select('argmax') and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", sampler_rust.SWITCH)}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


# ---------------------------------------------------------------- the call and its program

MESH = SimpleNamespace(id=lambda: 0, compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
                       worker_core_from_logical_core=lambda c: SimpleNamespace(x=c.x + 1, y=c.y + 2))


class Tensor:
    def __init__(self, shape, address):
        self.shape, self.address, self.dtype, self.topology = shape, address, ttnn.float32, f"of {address}"

    def buffer_address(self):
        return self.address

    def device(self):
        return MESH

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, x):
        self.topology = x


class Library:
    """ttnn_rust: a program with its words. A tensor's are its address and its pages"""

    def __init__(self):
        words = lambda t: ([2] * len(t), [w for x in t.values() for w in (x.buffer_address(), x.shape[-1] // 32)])  # noqa: E731
        self.built, self.safe_program = [], SimpleNamespace(tensor_args=lambda _, t: words(t))

    def kernel(self, source, **constants):
        assert source == rust.KERNEL
        return SimpleNamespace(KERNEL={}, constants=constants, Args=lambda **kw: kw, part=lambda tensors, cores: (constants, tensors, cores))

    def fused(self, parts):
        ((constants, tensors, cores),) = parts
        self.built.append((constants, cores))
        common = self.safe_program.tensor_args(None, tensors)[1]
        return SimpleNamespace(kernels=[SimpleNamespace(common_runtime_args=list(common)) for _ in range(3)], cbs=[], semaphores=[], custom_program_hash=5)


@pytest.fixture
def library(monkeypatch):
    lib, ran, address = Library(), [], iter(range(1000, 2000, 8))
    monkeypatch.setenv(sampler_rust.SWITCH, "argmax")
    monkeypatch.setattr(sampler_rust, "helper", lambda: lib)
    monkeypatch.setattr(route, "PLANS", route.fp.MeshCache())
    monkeypatch.setattr(route.fp, "plans_mode", lambda: "on")
    monkeypatch.setattr(route.fp, "allocate", lambda shape, *a: Tensor(tuple(shape), next(address)))
    monkeypatch.setattr(route.fp, "run_program", lambda io, d: ran.append((io, [list(k.common_runtime_args) for k in d.kernels])))
    monkeypatch.setattr(ttnn, "ProgramDescriptor", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(resid, "cores_for", lambda mesh, n: [ttnn.CoreCoord(i % 11, i // 11) for i in range(n)])
    lib.ran = ran
    return lib


def test_the_program(library):
    lg, tokens = Tensor((1, 1, 3, 131072), 8), Tensor((1, 1, 1, 131072), 16)
    out = head_argmax.run(lg, tokens)
    ((constants, cores),) = library.built
    n = head_argmax.RUST_CORES
    assert constants == dict(ROWS=3, CORES=n) and [c for c, _ in cores] == [(i % 11, i // 11) for i in range(n)]
    assert [a["core"] for _, a in cores] == list(range(n)) and [a["merges"] for _, a in cores] == [True] + [False] * (n - 1)
    assert all(a["to"] == [(0, 1, i, [(1, 2)])] for i, (_, a) in enumerate(cores))  # its line to place i of the first core, by the NoC's coordinates
    (io, words), = library.ran
    assert io == [lg, tokens, out] and words == [[8, 4096, 16, 4096, out.address, 0]] * 3
    assert out.shape == (1, 1, 3, 2) and out.topology == lg.topology and sampler_rust.RAN["argmax"]["rust"] == 1
    # The same form with other tensors: the kept program with their addresses. Another number of rows or cores: another program
    again = head_argmax.run(Tensor((1, 1, 3, 131072), 24), tokens)
    assert len(library.built) == 1 and library.ran[-1][1] == [[24, 4096, 16, 4096, again.address, 0]] * 3
    head_argmax.run(Tensor((1, 1, 4, 131072), 24), tokens)
    head_argmax.run(lg, tokens, cores=5)
    assert [c for c, _ in library.built[1:]] == [dict(ROWS=4, CORES=n), dict(ROWS=3, CORES=5)]
    head_argmax.run(Tensor((1, 1, 1, 160), 24), tokens)  # never a core without a tile
    assert library.built[-1][0] == dict(ROWS=1, CORES=5)


def test_the_law_is_that_of_samp_rs():
    """no second copy of the order or of the shares in the kernel, and no unsafe code"""
    text = open(rust.KERNEL).read()
    assert '#[path = "../../kernels/samp.rs"]' in text and "#![forbid(unsafe_code)]" in text
    assert all(f"samp::{f}(" in text for f in ("share", "any_from", "order", "bits_of"))
    assert not re.search(r"0x7f|1 << 31|>> 31", text.split("fn argmax")[1], re.I)


# ---------------------------------------------------------------- the judge of the check


def bits(*x):
    return np.array(x, np.float32).view(np.uint32)


def test_expected():
    f = lambda b: np.array(b, np.uint32).view(np.float32)  # noqa: E731
    t = check.expected([bits(1, 3, 3, 2), bits(-1, -0.0, 0.0, -2), bits(-np.inf, -np.inf, -5, -np.inf)], 100)
    assert f(t[:3, :2]).tolist() == [[3, 101], [0, 101], [-5, 102]] and t[1, 0] == 0  # -0 comes out as +0
    assert not t[3:].any() and not t[:, 2:].any()
    nan = check.expected([np.array([0x7F800000, 0x7FC00000], np.uint32), np.full(4, 0xFFFFFFFF, np.uint32)], 0)
    assert nan[0].tolist()[:2] == [0x7FC00000, bits(1)[0]] and f(nan[1, 1]) == 2.0**32


def test_the_rows_that_are_made():
    g = np.random.default_rng(0)
    for V in (160, 4096):
        rows = {k: check.made(k, V, g) for k in check.KINDS}
        assert all(r.dtype == np.uint32 and r.shape == (V,) for r in rows.values())
        x = {k: r.view(np.float32) for k, r in rows.items()}
        assert np.isnan(x["nan"]).any() and not np.isnan(x["nan"]).all() and (rows["-nan"] >> 31)[np.isnan(x["-nan"])].all()
        assert len(np.unique(rows["zeros"])) == 3 and (np.abs(x["tiny"]) < 1e-40).all() and (np.diff(x["rising"]) >= 0).all()


def test_judge():
    want = check.expected([bits(1, 3, 3, 2)], 0)
    for row, column in ((0, 0), (0, 1), (5, 0), (0, 31), (31, 31)):
        other = want.copy()
        other[row, column] ^= 1
        assert check.judge(want, {"cpp": want, "rust": other}) == ["rust"]
    assert check.judge(want, {"cpp": want, "rust": want.copy()}) == []
