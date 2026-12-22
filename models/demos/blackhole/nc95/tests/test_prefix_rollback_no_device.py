# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: tt/prefix_cache.DeviceOps.rollback settles a pending N29 folded commit before its GDP commits.

The served O1/O2 runs (2026-12-22) logged "hand-back failed (AssertionError: N29: host commit of a state with a
pending folded commit)" on every rollback (PrefixCache.end_turn after a device-accept verify): DeviceOps.rollback
called GDPLayer.commit on states the device spec step had left pending. The real DeviceOps and the real
GDPLayer.commit run here; only gdp.settle (the device program) and GDPLayer._commit (the copies) are recorded.
Without the settle in rollback, GDPLayer.commit's assertion fires. Opens no device.
"""

import pytest

from models.demos.blackhole.nc95.tt import gdp
from models.demos.blackhole.nc95.tt import prefix_cache as PC


class _Model:
    layers = {0: {"kind": "gdp"}, 1: {"kind": "dsa"}, 2: {"kind": "gdp"}}


def _lane_state(pend):
    return {"pos": 100, "layers": {0: {"fused": True, "pend": pend}, 1: {"k": None}, 2: {"fused": True, "pend": pend}}}


@pytest.fixture
def rec(monkeypatch):
    log = []

    def settle(states, keep=None):
        log.append(("settle", [id(s) for s in states]))
        for s in states:
            s["pend"] = None

    def _commit(st, a, full):
        assert dict.get(st, "pend") is None
        log.append(("commit", id(st), a, full))

    monkeypatch.setattr(gdp, "settle", settle)
    monkeypatch.setattr(gdp.GDPLayer, "_commit", staticmethod(_commit))
    return log


def _ops(states):
    ops = PC.DeviceOps.__new__(PC.DeviceOps)  # no Transfers / mesh: rollback needs neither
    ops.m, ops.states, ops.seg, ops.on_change = _Model(), states, 8192, None
    return ops


def test_rollback_settles_pending_first(rec):
    states = [_lane_state("ctl"), _lane_state("ctl")]
    changed = []
    ops = _ops(states)
    ops.on_change = changed.append
    ops.rollback(1, 2)
    g = [states[1]["layers"][0], states[1]["layers"][2]]
    assert rec[0] == ("settle", [id(s) for s in g])
    assert rec[1:] == [("commit", id(g[0]), 2, True), ("commit", id(g[1]), 2, True)]
    assert all(dict.get(s, "pend") is None for s in g)
    assert changed == [1]


def test_rollback_without_pending(rec):
    states = [_lane_state(None)]
    _ops(states).rollback(0, 0)
    assert [r[0] for r in rec] == ["settle", "commit", "commit"]


def test_commit_still_refuses_pending():
    """the guard the fix relies on: GDPLayer.commit itself still asserts on a pending state"""
    with pytest.raises(AssertionError, match="N29"):
        gdp.GDPLayer.commit({"pend": "ctl"}, 0, full=True)


def test_rollback_refuses_state_left_pending(monkeypatch):
    """prefix_store.settle raises if a state stays pending (e.g. a tree without gdp.settle): no silent commit"""
    monkeypatch.setattr(gdp, "settle", lambda states, keep=None: None)
    with pytest.raises(RuntimeError, match="N29"):
        _ops([_lane_state("ctl")]).rollback(0, 1)


class _PrefillModel(_Model):
    def __init__(self, log):
        self.log = log

    def prefill(self, tokens, st, **kw):
        bad = [s for bi, s in st["layers"].items() if bi in (0, 2) and dict.get(s, "pend") is not None]
        assert not bad, "N29: GDP state with a pending folded commit used without settle()"  # as GDPLayer.mix
        self.log.append(("prefill", len(tokens)))
        return 7, None


def test_prefill_settles_pending_first(rec):
    """an own continuation after an end_turn that saved no point (the same history already stored): the lane's
    state still carries the generation's pending folded commit when DeviceOps.prefill runs"""
    states = [_lane_state("ctl")]
    ops = _ops(states)
    ops.m = _PrefillModel(rec)
    assert ops.prefill(0, [1, 2, 3], True, None, None) == (7, None)
    assert [r[0] for r in rec] == ["settle", "prefill"]
