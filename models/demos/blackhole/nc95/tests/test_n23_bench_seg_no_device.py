# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device check of n23_bench's prefill segment (N40 follow-up): by default the bench opens serving, prefills (B=1)
and admits lanes (B=2, LaneDriver.seg) with the served segment, the model rule NC95Device.prefill_seg(), so
model.prefill's "segment differs from the served one" assertion cannot trip; --seg N overrides all three
(imports ttnn; opens no device)."""

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import n23_bench as NB  # noqa: E402
from models.demos.blackhole.nc95.tt import model as M  # noqa: E402

ARGS = ["--prompts", "p.json", "--out", "o.json"]


class _Model:
    """The model rule's inputs only: prefill_seg is NC95Device's own method."""

    prefill_seg = M.NC95Device.prefill_seg

    def __init__(self, max_ctx, lanes):
        self.mesh, self.max_ctx, self.lanes = None, max_ctx, lanes


class _Lanes:  # a LaneDriver stand-in: admits prefill with .seg
    seg = None


class _Plain:  # a Decoder / SpecDecoder stand-in (no seg)
    pass


@pytest.fixture
def opened(monkeypatch):
    rec = []
    monkeypatch.setattr(NB, "serve_open", lambda m, states, decs, seg=None: rec.append(seg) or {"seg": seg})
    return rec


@pytest.mark.parametrize("free_gb", [30.0, 3.0, 0.5])
@pytest.mark.parametrize("ctx", [8192, 32768])
@pytest.mark.parametrize("lanes", [1, 2])
def test_default_seg_is_the_served_one(monkeypatch, opened, lanes, ctx, free_gb):
    monkeypatch.setattr(M, "PREFILL_SEG", None)
    monkeypatch.setattr(M.R, "dram_view", lambda mesh: {"free_gb": free_gb, "largest_free_gb": free_gb})
    a = NB.build_parser().parse_args(ARGS)
    assert a.seg is None
    m = _Model(ctx, lanes)
    served = m.prefill_seg()  # what open_serving (seg or m.prefill_seg()) and model.prefill pick by default
    d = _Lanes() if lanes == 2 else _Plain()
    NB._serve(m, [], d, a)
    assert opened == [served]
    assert NB.seg_of(m, a) == served  # the B=1 prefills
    if lanes == 2:
        assert d.seg == served  # the lanes' admits


def test_explicit_seg_overrides(monkeypatch, opened):
    monkeypatch.setattr(M, "PREFILL_SEG", None)
    monkeypatch.setattr(M.R, "dram_view", lambda mesh: {"free_gb": 30.0, "largest_free_gb": 30.0})
    a = NB.build_parser().parse_args(ARGS + ["--seg", "4096"])
    m, d = _Model(8192, 2), _Lanes()
    NB._serve(m, [], d, a)
    assert opened == [4096] and d.seg == 4096 and NB.seg_of(m, a) == 4096
