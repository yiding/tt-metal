# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N41 part B: the kernel-config ring knob (q38fn GL1's rule under NC95_KERNEL_CONFIG_EXTRA_KIB) and
the DevPos mask built only when a DSA call reads it (and that every reader is the dense branch); imports ttnn, opens no
device."""

import inspect
import re
from pathlib import Path

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import decode as Dc  # noqa: E402
from models.demos.blackhole.nc95.tt import dsa as DSA  # noqa: E402
from models.demos.blackhole.nc95.tt import lanes as Ln  # noqa: E402
from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402

TT = Path(R.__file__).resolve().parent


# ------------------------------------------------------------------------------------------- kernel-config ring
def test_ring_default_is_q38fn_gl1():
    from models.demos.blackhole.qwen38_flash_next import config as qc

    assert R.KERNEL_CONFIG_EXTRA_KIB_DEFAULT == qc.KERNEL_CONFIG_EXTRA_KIB_DEFAULT == 64
    assert R.mesh_open_l1_params({}) == {"worker_l1_size": 1_460_288 - 65_536}
    assert R.mesh_open_l1_params({}) == qc.mesh_open_l1_params({})  # the same rule as q38fn's open
    assert R.mesh_open_l1_params({R.KERNEL_CONFIG_EXTRA_ENV: "0"}) == {}
    assert R.mesh_open_l1_params({R.KERNEL_CONFIG_EXTRA_ENV: "32"}) == {"worker_l1_size": 1_460_288 - 32_768}
    assert R.mesh_open_l1_params({"QWEN38_KERNEL_CONFIG_EXTRA_KIB": "0"}) == {"worker_l1_size": 1_394_752}  # nc95's knob


@pytest.mark.parametrize("raw", ["-1", "513", "x", "1.5"])
def test_ring_knob_rejects(raw):
    with pytest.raises(ValueError, match=R.KERNEL_CONFIG_EXTRA_ENV):
        R.kernel_config_extra_kib({R.KERNEL_CONFIG_EXTRA_ENV: raw})


def test_open_mesh_passes_the_ring():
    src = (TT / "runtime.py").read_text()
    body = src[src.index("def open_mesh("):src.index("def close_mesh(")]
    assert "**mesh_open_l1_params()," in body and "mesh.nc95_kernel_config_extra_kib" in body
    assert "info.update(ring_record(m.mesh))" in (TT / "serving.py").read_text()


# ------------------------------------------------------------------------------------------- dead DevPos mask
def test_mask_needed_rule(monkeypatch):
    monkeypatch.setattr(Dc, "DEVPOS_MASK", "auto")
    monkeypatch.setattr(DSA, "SELECT", True)
    assert [Dc.mask_needed(2048, s) for s in (32, 1024, 2048, 2080, 4096, 8192, 262144)] == [True] * 3 + [False] * 4
    monkeypatch.setattr(DSA, "SELECT", False)  # the composed (N4) path reads the mask at every bucket
    assert all(Dc.mask_needed(2048, s) for s in (2048, 8192, 262144))
    monkeypatch.setattr(DSA, "SELECT", True)
    monkeypatch.setattr(Dc, "DEVPOS_MASK", "always")
    assert all(Dc.mask_needed(2048, s) for s in (2048, 8192, 262144))


class _M:
    class d:
        idx_topk = 2048


def test_devpos_and_lanepos_build_the_mask_only_when_read(monkeypatch):
    built = []

    def fake_mask(key_ar, pos_f, Sp):
        built.append((pos_f, Sp))
        return ("mask", Sp)

    monkeypatch.setattr(Dc, "causal_mask", fake_mask)
    monkeypatch.setattr(Ln, "causal_mask", fake_mask)
    monkeypatch.setattr(Dc, "DEVPOS_MASK", "auto")
    monkeypatch.setattr(DSA, "SELECT", True)
    monkeypatch.setattr(DSA, "RT_WIDTH", 0)  # the bucketed DevPos (mode 0); modes 1 / 2: test_n52_rt_width_no_device
    inp = object.__new__(Dc.StepInputs)
    inp.m, inp.rows, inp.pos_i, inp.pos_f = _M, 3, ["p0", "p1", "p2"], "pf"
    dp = inp.devpos("ar", 8192)
    assert dp.mask is None and dp.Sp == 8192 and dp.pos_f == "pf" and dp.i32 == inp.pos_i and not built
    dp = inp.devpos("ar", 2048)
    assert dp.mask == ("mask", 2048) and built == [("pf", 2048)]
    assert inp.devpos("ar", 8192, mask=True).mask == ("mask", 8192)  # tools that read the mask themselves
    built.clear()
    li = object.__new__(Ln.LaneInputs)
    li.m, li.B, li.rows, li.pos_i, li.pos_f = _M, 2, 3, [["a"], ["b"]], ["fa", "fb"]
    lp = li.lanepos("ar", (1024, 32768))
    assert [d.mask for d in lp.lanes] == [("mask", 1024), None] and built == [("fa", 1024)]
    assert [d.Sp for d in lp.lanes] == [1024, 32768] and lp.rows == 3


def test_every_mask_reader_is_the_dense_branch():
    """DevPos.mask is read only as `attend(..., <pos>.mask, ...)` in dsa.py, each in the branch taken when the select
    path is not (not SELECT, or Sp <= topk; mask_needed's rule), and by no other module of the package."""
    readers = []
    for p in sorted(TT.rglob("*.py")):
        for i, line in enumerate(p.read_text().splitlines()):
            if re.search(r"\b(dp|pos|lp|d)\.mask\b", line):
                readers.append((p.name, i, line.strip()))
    assert [r[0] for r in readers] == ["dsa.py", "dsa.py"], readers
    src = (TT / "dsa.py").read_text().splitlines()
    for _, i, line in readers:
        assert re.match(r"(outs\.append\()?(o = )?self\.attend\(", line), line
        prev = "\n".join(src[i - 3:i])
        # N52: the select condition is dsa.selects(<pos>, self.topk) (SELECT, pos_f, Sp > topk, or the run-time width
        # mode 2's rt DevPos, whose mask the DevPos builders skip: test_n52_rt_width_no_device)
        assert re.search(r"if (isinstance\(pos, DevPos\) and )?selects\((dp|pos), self\.topk\)", prev), prev
        assert re.search(r"^\s*(else:|elif isinstance\(pos, DevPos\):)\s*$", src[i - 1]), src[i - 1]
    assert DSA.DSALayer.__init__.__code__.co_names.count("idx_topk") == 1  # topk = d.idx_topk (mask_needed's topk)
    sel = inspect.getsource(DSA.selects)
    assert "if not SELECT or dp.pos_f is None:" in sel and "return dp.Sp > topk or (RT_WIDTH >= 2 and dp.rt is not None" in sel
