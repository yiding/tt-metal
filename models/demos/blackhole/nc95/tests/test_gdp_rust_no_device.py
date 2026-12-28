# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of gdp_step's Rust kernel (NC95_GDP_STEP_RUST, tt/fused/gdp_step/rust.py): the switch, the forms
that take the C++ path, errors without the toolchain, and the arguments that say which core has which part. The kernel
itself: tools/gdp_rust_check.py on the simulator."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt.fused.gdp_step import rust  # noqa: E402

FORM = dict(dvs=2, split=True, win_pad_zero=True)
CHECK_BUILDS = ("NC95_GDP_SPLIT_MASK", "NC95_GDP_DEBUG", "NC95_GDP_ZONES", "NC95_GDP_READ_ZONES", "NC95_GDP_POISON_GALL", "NC95_GDP_LEAK_TEST")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(rust, "RAN", {"rust": 0, "cpp": 0, "cpp_because": {}})
    for name in ("NC95_GDP_STEP_RUST", *CHECK_BUILDS):
        monkeypatch.delenv(name, raising=False)


def test_switch(monkeypatch):
    assert not rust.enabled() and not rust.select(**FORM)
    monkeypatch.setenv("NC95_GDP_STEP_RUST", "1")
    assert rust.select(**FORM)
    assert rust.RAN == {"rust": 1, "cpp": 1, "cpp_because": {}}
    monkeypatch.setenv("NC95_GDP_STEP_RUST", "yes")
    with pytest.raises(ValueError):
        rust.enabled()


def test_other_forms_take_the_cpp_path(monkeypatch):
    monkeypatch.setenv("NC95_GDP_STEP_RUST", "1")
    for form in (dict(FORM, dvs=1), dict(FORM, split=False), dict(FORM, win_pad_zero=False)):
        assert rust.unsupported(**form) and not rust.select(**form)
    for name in CHECK_BUILDS:
        monkeypatch.setenv(name, "1")
        assert rust.unsupported(**FORM) == name and not rust.select(**FORM)
        monkeypatch.setenv(name, "0")
    assert rust.RAN["rust"] == 0 and rust.RAN["cpp"] == 9 and set(CHECK_BUILDS) < set(rust.RAN["cpp_because"])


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
    """gdp_step can be imported and asked without ttnn_rust on the path"""
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused.gdp_step import rust\n"
            f"assert not rust.select(**{FORM!r}) and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", "NC95_GDP_STEP_RUST")}
    env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if "rust" not in p and "toolchain" not in p)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def _kernel():
    """stands for ttnn_rust's kernel: its classes for arguments"""
    role = SimpleNamespace(Alone=lambda: "alone", First=lambda: "first", Other=lambda to: ("other", to))
    return SimpleNamespace(Args=lambda **k: SimpleNamespace(**k), Role=role)


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_parts(lanes):
    heads, rows = 12, 3
    at = lambda lane, h, d: (lane, h, d)  # noqa: E731
    words, slots, lane_places = [7, 0, 5, 1][:lanes], [], {}
    for lane in range(lanes):
        got = rust.core_args(_kernel(), at, lanes=lanes, heads=heads, rows=rows, words=words, lane=lane)
        assert [(a.head, a.half) for _, a in got] == [(h, d) for h in range(heads) for d in range(2)]
        for slot, a in got:
            slots.append(slot)
            assert slot == (lane * heads + a.head) * 2 + a.half  # gdp_step's cores
            assert a.row0 == lane * rows and a.lane == words[lane]
            # The places of both halves are all of the link's buffers, on both cores.
            both = [(lane, a.head, 0), (lane, a.head, 1)]
            assert a.halves == [(0, 4, 4 * a.half, both)] and a.gated == [(0, 1, a.half, both)]
            if lanes == 1:
                assert a.role == "alone"
            elif lane == 0:
                assert a.role == "first"
            else:
                kind, [(first, n, place, to)] = a.role
                assert (kind, first, n, to) == ("other", 0, 1, [(0, a.head, a.half)])
                lane_places.setdefault((a.head, a.half), []).append(place)
    assert slots == list(range(lanes * heads * 2))
    assert all(p == list(range(lanes - 1)) for p in lane_places.values()) and len(lane_places) == (24 if lanes > 1 else 0)


def test_a_kept_program_for_each_form(monkeypatch):
    """a part for each lane with its own tensors, which later calls write into the first one's program; the fold's words are in the cores' arguments"""
    from models.demos.blackhole.nc95.tests.rust_library import Library
    from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH, Tensor
    from models.demos.blackhole.nc95.tt.fused import rust_kept

    lib = Library()
    lib.classes = vars(_kernel())
    monkeypatch.setattr(rust, "helper", lambda: lib)
    monkeypatch.setattr(rust, "PROGRAMS", rust_kept.Programs())
    monkeypatch.setattr(rust_kept.fp, "plans_mode", lambda: "on")
    cores = [ttnn.CoreCoord(i % 11, i // 11) for i in range(16)]

    def call(at, words=(0, 5), folds=True):
        new = iter(range(at, at + 1000, 8))
        t = lambda: Tensor((1, 1, 32, 64), next(new))  # noqa: E731
        P, db, gc, o_norm, out, fold, *rest = [t() for _ in range(6)]
        db.padded_shape = db.shape
        wins, taps, Ss, snaps, hists = ([t() for _ in range(n)] for n in (2, 4, 2, 2, 2))
        d = rust.program(P, db, wins, taps, gc, o_norm, Ss, heads=4, rows=3, snaps=snaps, hists=hists, out=out, shard=None, fold=(fold, words) if folds else None,
                         verify=False, cores=cores, mesh=MESH)
        for lane in range(2):
            its = [P, wins[lane], *taps, db, gc, o_norm, Ss[lane], snaps[lane], hists[lane]]
            assert lib.words(d, lane) == [*(x.address for x in its), fold.address if folds else 0, out.address, out.address]
            own = lib.own(d, lane)
            assert list(own) == [(c.x, c.y) for c in cores[8 * lane : 8 * lane + 8]] and {a.lane for a in own.values()} == {words[lane] if folds else 0}
        return len(lib.built)

    assert [call(0), call(2000), call(0, words=(1, 5)), call(0), call(0, folds=False)] == [1, 1, 2, 2, 3]


def test_kernel_is_safe_rust():
    src = Path(rust.SOURCE)
    assert "#![forbid(unsafe_code)]" in src.read_text()
    for p in src.parent.glob("*.rs"):
        assert "unsafe" not in p.read_text().replace("forbid(unsafe_code)", ""), p
