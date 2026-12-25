# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: a prefill from a cached prefix that raises is contained by tools/nc95_vllm.NC95DeviceBackend._prefill.

vLLM ends every running request when a step raises (engine dead), so one failed continuation (e.g. a program-cache
miss under serving rules) would stop the server. The backend logs it (mode, start, front, pass forms), counts it
(stats prefill_retries: the serve gates FAIL on any, n35_serve_gate.hand_back_errors), releases the failed pass,
drops the lane's history and points, resets the lane, and prefills the prompt cold once. A cold failure, or a failure
of the retry, propagates. The other lane's state (KV, GDP, drafter rows, pending token, verify snapshots) and its
points are untouched.

The real PrefixCache and backend method run over N34's FakeOps (tests/test_prefix_cache_no_device.py).
"""

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace

import pytest

nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import ROOM, SEG, FakeOps, _toks  # noqa: E402
from models.demos.blackhole.nc95.tt import prefix_cache as PC  # noqa: E402


class FailingOps(FakeOps):
    """FakeOps whose next prefill(s) raise: fail = number of prefills to fail; cold = also fail cold ones"""

    def __init__(self, lanes):
        super().__init__(lanes)
        self.fail, self.fail_cold = 0, False

    def prefill(self, lane, tokens, mtp, params, hook):
        start = self.st[lane]["pos"]
        if self.fail and (start > 0 or self.fail_cold):
            self.fail -= 1
            self.st[lane]["kv"] = self.st[lane]["kv"][:start] + ["garbage"]  # a half-written pass
            raise RuntimeError("TT_THROW: program cache miss occurred, but cache misses are forbidden")
        return super().prefill(lane, tokens, mtp, params, hook)


def _backend(lanes=2):
    ops = FailingOps(lanes)
    cache = PC.PrefixCache(ops, lanes, SEG, budget=1 << 40)
    be = object.__new__(nv.NC95DeviceBackend)
    be.m = SimpleNamespace(masks={}, cache_rows=lambda: ROOM)
    be.lanes, be.spec, be.seg, be.cache, be.cache_mode = lanes, True, SEG, cache, "1"
    be.one, be.multi, be.plain, be.laws = [None] * lanes, None, [None] * lanes, None
    be.stats = {"prefill": 0, "hand_back": {}, "hand_back_errors": 0, "prefill_retries": 0}
    be.last_prefix = None
    be.loading = {}  # set in __init__ (N54 S3a)
    ops.on_change = be._state_changed
    return ops, cache, be


def _other_lane(ops, cache, lane):
    return copy.deepcopy(ops.st[lane]), sorted(k for k, e in cache.store.entries.items() if e.point.where == f"lane:{lane}")


def test_failed_own_continuation_is_retried_cold(caplog):
    ops, cache, be = _backend()
    p0, p1 = _toks(300, 1), _toks(260, 2)
    be._prefill(0, p0, True, None)
    be._prefill(1, p1, True, None)
    ops.decode(1, [7, 8, 9])  # lane 1: a pending spec step (snapshots, pending token)
    other = _other_lane(ops, cache, 1)
    cold_t0 = FakeOps(1).prefill(0, p0 + _toks(500, 3), True, None, None)[0]

    ops.fail = 1
    with caplog.at_level(logging.ERROR):
        t0, _ = be._prefill(0, p0 + _toks(500, 3), True, None)
    assert t0 == cold_t0 and be.stats["prefill_retries"] == 1
    assert be.last_prefix["mode"] == "cold" and cache.last_decision.mode == "cold"
    assert ("reset", 0) in ops.calls
    line = [r.getMessage() for r in caplog.records if "prefill retried cold" in r.getMessage()]
    assert len(line) == 1 and "mode own, start 300, front 12, P 800" in line[0]
    assert "nc95 prefix cache: lane 0" in line[0]  # what n35_serve_gate.hand_back_errors counts
    assert _other_lane(ops, cache, 1) == other  # lane 1 untouched
    assert cache.lanes[0].pos == 800  # the cold prefill's bookkeeping


def test_failed_host_restore_is_retried_cold_and_drops_the_lanes_points():
    ops, cache, be = _backend()
    a, b = _toks(600, 4), _toks(300, 5)
    be._prefill(0, a, True, None)
    be._prefill(0, b, True, None)  # lane 0 takes another history: a's points spilled to the host
    ops.fail = 1
    be._prefill(0, a + _toks(40, 6), True, None)
    assert be.stats["prefill_retries"] == 1 and be.last_prefix["mode"] == "cold"


def test_cold_failure_propagates_without_retry():
    ops, cache, be = _backend()
    ops.fail, ops.fail_cold = 1, True
    with pytest.raises(RuntimeError, match="forbidden"):
        be._prefill(0, _toks(300, 7), True, None)
    assert be.stats["prefill_retries"] == 0


def test_a_failing_retry_propagates():
    ops, cache, be = _backend()
    p0 = _toks(300, 8)
    be._prefill(0, p0, True, None)
    ops.fail, ops.fail_cold = 2, True
    with pytest.raises(RuntimeError, match="forbidden"):
        be._prefill(0, p0 + _toks(100, 9), True, None)
    assert be.stats["prefill_retries"] == 1


def _key_of(cache, entry):
    return next((k for k, e in cache.store.entries.items() if e is entry), None)


def test_failed_host_point_is_dropped_so_a_shared_prefix_does_not_fail_again():
    """multi-agent case: a stored host point that failed is not picked again by the next request sharing the prefix;
    the image's other points stay"""
    ops, cache, be = _backend()
    a, b = _toks(600, 21), _toks(300, 22)
    be._prefill(0, a, True, None)
    be._prefill(0, b, True, None)  # a's points (grid 128..512, prompt 600) spilled to one host image
    d = cache.decide(0, a + _toks(40, 23), True)
    assert (d.mode, d.start) == ("host", 600)
    failed, image = d.entry, d.entry.kv
    ops.fail = 1
    be._prefill(0, a + _toks(40, 23), True, None)
    assert be.stats["prefill_retries"] == 1 and be.last_prefix["mode"] == "cold"
    assert _key_of(cache, failed) is None, "the failed host point is still stored"
    rest = [e for e in cache.store.entries.values() if e.kv is image]
    assert sorted(e.point.h for e in rest) == [128, 256, 384, 512] and image.stored and image.refs == 4
    d1 = cache.decide(1, a + _toks(10, 24), True)  # the next request sharing a's prefix, on the other lane
    assert d1.entry is not failed and (d1.mode, d1.start) == ("host", 512)


def test_failed_lane_point_is_dropped_and_the_other_lanes_points_stay():
    ops, cache, be = _backend()
    a = _toks(600, 25)
    be._prefill(0, a, True, None)
    be._prefill(1, _toks(400, 26), True, None)
    ops.decode(1, [7, 8])
    other = _other_lane(ops, cache, 1)
    b = a[:300] + _toks(500, 27)
    d = cache.decide(0, b, True)
    assert (d.mode, d.start) == ("lane", 256)
    failed = d.entry
    ops.fail = 1
    t0, _ = be._prefill(0, b, True, None)
    assert be.stats["prefill_retries"] == 1 and be.last_prefix["mode"] == "cold"
    assert all(e is not failed for e in cache.store.entries.values()), "the failed lane point is still stored"
    assert _other_lane(ops, cache, 1) == other  # lane 1's state and points untouched
    assert t0 == FakeOps(1).prefill(0, b, True, None, None)[0]


def test_drop_failed_never_drops_another_lanes_live_point():
    ops, cache, be = _backend()
    be._prefill(1, _toks(300, 28), True, None)
    e1 = next(e for e in cache.store.entries.values() if e.point.where == "lane:1")
    assert cache.drop_failed(0, PC.Decision("lane", e1.point.h, e1)) is False
    assert _key_of(cache, e1) is not None and cache.lanes[1] is not None


def test_a_raise_before_the_decision_is_not_retried_on_the_previous_decision(monkeypatch):
    """last_decision is cleared first: a raise in decide() must not be seen as a failed cached prefill of the
    previous request's decision (here an own continuation, which the backend would retry)"""
    ops, cache, be = _backend()
    p0 = _toks(300, 29)
    be._prefill(0, p0, True, None)
    be._prefill(0, p0 + _toks(50, 30), True, None)
    assert cache.last_decision.mode == "own" and cache.last_decision.start == 300

    def boom(*a, **k):
        raise RuntimeError("decide failed")

    monkeypatch.setattr(cache, "decide", boom)
    with pytest.raises(RuntimeError, match="decide failed"):
        be._prefill(0, p0 + _toks(90, 31), True, None)
    assert cache.last_decision is None and be.stats["prefill_retries"] == 0
