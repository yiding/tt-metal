# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N49 (H2): the MTP layer's ARs folded into one-stream norms (resid.run add=, RESID_A). Kernel
sources keep the composed order; resid.run's argument rules; _mtp_x_fused routes through the fold only with TP > 1
and NC95_MTP_AR_FOLD on (fake ops / layers; imports ttnn, opens no device)."""

import re
import types
from pathlib import Path

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import resid  # noqa: E402

KD = Path(resid.__file__).parent / "kernels"


def _src(name):
    return (KD / name).read_text()


def _block(src, start):
    i = src.index(start)
    depth, j = 0, src.index("{", i)
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise AssertionError(start)


def test_compute_fold_order():
    """v = (S_0 + zs z) + (S_1 + zs z) ... then + a: z on each part before the card sum, the addend last"""
    c = _src("compute.cpp")
    b = _block(c, "if constexpr (fold1)")
    i_z = b.index("mul_s<LIVE, ROWS>(2, zs_bits)")
    i_parts = b.index("for (uint32_t p = 1; p < SP; ++p)")
    i_a = b.index("copy_in(cb_y, k, 1)")
    assert i_z < i_parts < i_a
    loop = _block(b, "for (uint32_t p = 1; p < SP; ++p)")
    assert loop.index("add<LIVE, ROWS>(1, 2, 1)") < loop.index("add<LIVE, ROWS>(0, 1, 0)")
    assert "pack_tile(0, cb_sn)" in b and "CircularBuffer(cb_sn).push_back(K)" in b
    # the reads then mix the one summed stream; the fold's cb_sn is released at the end
    assert "constexpr uint32_t SPR = fold1 ? 1 : SP;" in c and "p < SPR" in c
    assert re.search(r"if constexpr \(fold1\) \{\s*CircularBuffer\(cb_sn\)\.pop_front\(K\);", c)
    assert 'static_assert(!fold1 || (NS == 1 && !do_write), "fold: one stream");' in c


def test_reader_writer_fold():
    r = _src("reader.cpp")
    assert "constexpr bool y_in = do_write || fold1;" in r
    assert r.count("if constexpr (y_in)") == 2  # the addend (cb_y) and z read with the fold too
    w = _src("writer.cpp")
    assert "constexpr uint32_t sn_streams = sn_mode == 2 ? 1 : 3;" in w
    assert "wait_front(sn_streams * K)" in w and "s < sn_streams" in w


def test_run_argument_rules():
    with pytest.raises(AssertionError):
        resid.run(None, keep=True, reads=[((1.0,), None)])  # keep without a fold

    class _T:
        def __init__(self, shape, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
            self.shape, self.dtype, self.layout = shape, dtype, layout

    with pytest.raises(AssertionError):  # a fold has no y
        resid.run(_T((2, 1, 3, 3072)), y=_T((1, 1, 3, 3072)), add=_T((1, 1, 3, 3072)))
    with pytest.raises(AssertionError):  # the addend is fp32 TILE
        resid.run(_T((2, 1, 3, 3072)), add=_T((1, 1, 3, 3072), dtype=ttnn.bfloat16))
    with pytest.raises(AssertionError):
        resid.run(_T((2, 1, 3, 3072)), add=_T((1, 1, 3, 3072), layout=ttnn.ROW_MAJOR_LAYOUT))
    with pytest.raises(AssertionError):  # decode rows only
        resid.run(_T((2, 1, 17, 3072)), add=_T((1, 1, 17, 3072)))


def test_fold_order_emulation():
    """the kernel's order in fp32 torch equals the composed ops' (ops.all_reduce card-order sum, then ttnn.add)"""
    g = torch.Generator().manual_seed(49)
    p = torch.randn(2, 1, 3, 64, generator=g) * torch.exp(torch.randn(2, 1, 3, 64, generator=g))
    z = torch.randn(1, 1, 3, 64, generator=g)
    a = torch.randn(1, 1, 3, 64, generator=g)
    h = z * 0.5
    composed = ((p[0:1] + h) + (p[1:2] + h)) + a
    v = p[0:1] + h
    v = v + (p[1:2] + h)
    assert torch.equal(v + a, composed)


class _Rec:
    def __init__(self):
        self.calls = []


def _fake_model(tp):
    rec = _Rec()
    m = M.NC95Device.__new__(M.NC95Device)
    m.ops = types.SimpleNamespace(tp=tp, f32=lambda x: x)
    m.W = {"mtp.linear": "Wl"}
    m.masks = {}

    def dsa(a, st, pos, masks, parts=False):
        rec.calls.append(("dsa", parts))
        return "g_att" if parts else "att"

    def moe(short, f, parts=False, **kw):
        rec.calls.append(("moe", parts))
        return "g_moe" if parts else "y"

    m.mtp = {k: k for k in ("norm_e_r", "norm_h_r", "attn_norm_r", "short_norm_r", "ffn_norm_r", "norm_r")}
    m.mtp.update(dsa=dsa, moe=moe)
    return m, rec


@pytest.mark.parametrize("tp,flag,want", [(2, True, True), (2, False, False), (1, True, False)])
def test_mtp_x_fused_routing(monkeypatch, tp, flag, want):
    m, rec = _fake_model(tp)
    runs = []

    def run(S, **kw):
        runs.append((S, {k: v for k, v in kw.items() if k in ("add", "keep")}))
        if kw.get("add") is not None:
            return ("res" if kw.get("keep") else None), ["f" if S == "g_att" else "out"]
        return None, ["a", "short"]

    monkeypatch.setattr(M, "MTP_AR_FOLD", flag)
    monkeypatch.setattr(M.resid, "run", run)
    monkeypatch.setattr(M.resid, "norm", lambda x, w, **kw: ("norm", x, w))
    monkeypatch.setattr(M.ttnn, "concat", lambda ts, dim: "cat")
    monkeypatch.setattr(M.ttnn, "add", lambda x, y: ("add", x, y))
    m.ops.linear = lambda x, w, dtype=None: "x"
    out = m._mtp_x_fused("e", "h", {"mtp": "st"}, 0)
    if want:
        assert rec.calls == [("dsa", True), ("moe", True)]
        assert runs[1] == ("g_att", {"add": "x", "keep": True})
        assert runs[2] == ("g_moe", {"add": "res"})
        assert out == "out"
    else:
        assert rec.calls == [("dsa", False), ("moe", False)]
        assert all("add" not in kw for _, kw in runs)
        assert out == ("norm", ("add", "y", ("add", "att", "x")), "norm_r")
