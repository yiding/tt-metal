# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 no-device check of tools/nc95_vllm.NC95DeviceBackend's decoder wiring (the device classes replaced by
recorders): with two lanes and MTP, the lanes decoder and both lanes' B=1 SpecDecoders share one SharedLaws (N45b,
tt/lanes.LaneDriver's rule), each B=1 decoder knowing its lane; NC95_SHARED_LAWS=0, one lane, or MTP off: no store.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_backend_no_device.py
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
from models.demos.blackhole.nc95.tt import decode as D  # noqa: E402
from models.demos.blackhole.nc95.tt import lanes as LN  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import samp_ctl as SC  # noqa: E402


class Rec:
    made = []

    def __init__(self, *args, **kw):
        self.args, self.kw = args, kw
        Rec.made.append(self)


class Spec(Rec):
    pass


class Multi(Rec):
    pass


class Plain(Rec):
    pass


class Laws(Rec):
    pass


@pytest.fixture
def wired(monkeypatch):
    Rec.made = []
    monkeypatch.setattr(D, "SpecDecoder", Spec)
    monkeypatch.setattr(D, "Decoder", Plain)
    monkeypatch.setattr(LN, "LaneSpecDecoder", Multi)
    monkeypatch.setattr(SC, "SharedLaws", Laws)
    monkeypatch.setenv("NC95_VLLM_PREFIX_CACHE", "0")

    def make(lanes, spec, shared=True):
        monkeypatch.setattr(LN, "SHARED_LAWS", shared)
        m = SimpleNamespace(new_state=lambda mtp: {"mtp": mtp}, prefill_seg=lambda: 2048, mesh="mesh",
                            d=SimpleNamespace(vocab=131072), tp=2)
        return nv.NC95DeviceBackend(m, lanes, 2, spec, open_serving=False)

    return make


def _of(cls):
    return [r for r in Rec.made if type(r) is cls]


def test_two_lanes_share_one_law_store(wired):
    be = wired(2, True)
    (laws,) = _of(Laws)
    assert laws.args == ("mesh", 131072, 2, 2, 2) and be.laws is laws
    one = _of(Spec)
    assert [(s.kw["laws"], s.kw["lane"]) for s in one] == [(laws, 0), (laws, 1)]
    (multi,) = _of(Multi)
    assert multi.kw["laws"] is laws
    assert len(_of(Plain)) == 2


@pytest.mark.parametrize("lanes,spec,shared", [(2, True, False), (1, True, True), (2, False, True)])
def test_no_store_otherwise(wired, lanes, spec, shared):
    be = wired(lanes, spec, shared)
    assert be.laws is None and not _of(Laws)
    for s in _of(Spec):
        assert s.kw["laws"] is None
