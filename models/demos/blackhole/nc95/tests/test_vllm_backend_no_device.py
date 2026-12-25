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

REAL_LAWS = SC.SharedLaws  # the fixture swaps the module's name for a recorder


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


@pytest.mark.parametrize("spec,grammar,want", [(True, True, ["masks", "state", "state"]), (True, False, ["state"] * 2),
                                               (False, True, ["state"] * 2)])
def test_mask_table_is_placed_before_the_states(wired, spec, grammar, want):
    """N53 x N54: the first paged state allocates the KV pool, so the mask table comes first and its sizing sees it"""
    log = []
    m = SimpleNamespace(new_state=lambda mtp: log.append("state") or {"mtp": mtp}, prefill_seg=lambda: 2048, mesh="mesh",
                        d=SimpleNamespace(vocab=131072), tp=2, open_masks=lambda: log.append("masks"))
    nv.NC95DeviceBackend(m, 2, 2, spec, open_serving=False, grammar=grammar)
    assert log == want


@pytest.mark.parametrize("lanes,spec,shared", [(2, True, False), (1, True, True), (2, False, True)])
def test_no_store_otherwise(wired, lanes, spec, shared):
    be = wired(lanes, spec, shared)
    assert be.laws is None and not _of(Laws)
    for s in _of(Spec):
        assert s.kw["laws"] is None


def _laws(own, writer):
    """a real SharedLaws record (no device store): the backend calls its drop(lane)"""
    laws = REAL_LAWS.__new__(REAL_LAWS)
    laws.own, laws.writer = list(own), list(writer)
    return laws


def test_a_lane_state_change_drops_only_that_lanes_draft_laws(wired):
    """N45b x N34 on the vLLM backend: its own _state_changed (the PrefixCache DeviceOps hook, and every prefill) drops
    the lane's shared draft-law record exactly as tt/lanes.LaneDriver._state_changed does; the other lane's stays."""
    from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl

    be = wired(2, True)
    params = object()
    laws = _laws([((5, 6), params, 900), ((7, 8), params, 1200)], [11, 22])
    be.laws = laws
    be.one = [SimpleNamespace(_dev_next=None), SimpleNamespace(_dev_next=(1, (7, 8), 1200))]
    be.multi = SimpleNamespace(_dev_next=(1, (7, 8), 1200))
    be.plain = [SimpleNamespace(_dev_next=None), SimpleNamespace(_dev_next=None)]
    sc = SampCtl.__new__(SampCtl)
    sc.laws, sc.lane0 = laws, 1
    assert sc.keep(0, [7, 8], params, 1200)
    be._state_changed(1)
    assert not sc.keep(0, [7, 8], params, 1200) and laws.own[1] is None and laws.writer[1] is None
    assert laws.own[0] == ((5, 6), params, 900) and laws.writer[0] == 11
    assert be.multi._dev_next is None and be.one[1]._dev_next is None


def test_the_state_change_rule_matches_the_lane_drivers(wired):
    """the backend mirrors LaneDriver._state_changed: same laws record after the same change on the same store"""
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver

    def store():
        return _laws([("a", 1, 2), ("b", 3, 4)], [5, 6])

    drv = LaneDriver.__new__(LaneDriver)
    drv.laws, drv.multi, drv.one = store(), None, [None, None]
    be = wired(2, True)
    be.laws, be.multi, be.one, be.plain = store(), None, [None, None], [None, None]
    for lane in (1, 0):
        drv._state_changed(lane)
        be._state_changed(lane)
        assert (drv.laws.own, drv.laws.writer) == (be.laws.own, be.laws.writer)
