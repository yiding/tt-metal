# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""N38 soak: NC95_COUNTERS_LOG=1 logs the close-time counters after every request's end ("nc95 counters: {...}"),
since vLLM's abort shutdown can kill the engine before the close lines (T2 run 2). Off by default: no line."""

import contextlib
import json
import logging
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tools import nc95_vllm as NV


def _backend(monkeypatch):
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import runtime as R

    monkeypatch.setattr(R, "dram_view", lambda mesh: {"free_gb": 1.83, "largest_free_gb": 1.81})
    monkeypatch.setattr(RS, "section", lambda m, what: contextlib.nullcontext())
    pool = SimpleNamespace(nblocks=8, ref=[0, 1, 1, 0, 2, 0, 0, 0], stats={"dry": 0, "idle_release": 3},
                           live_blocks=lambda: {1, 2}, idle_blocks=lambda: {4})
    t = SimpleNamespace(hits=90, misses=10)
    m = SimpleNamespace(mesh=None, paged_shared_blocks=True, _pools=SimpleNamespace(pool=pool),
                        cache_path=SimpleNamespace(manager=SimpleNamespace(policy=SimpleNamespace(total=t),
                                                                           dropped_misses=0, passes=7)))
    RS.state(m).stats.update(mismatch=0, captures=2)
    cache = SimpleNamespace(stats={"prefills": 3, "reused": 100, "tokens": 900, "modes": {"cold": 2, "own": 1}},
                            store=SimpleNamespace(used=3 << 20))
    be = SimpleNamespace(m=m, cache=cache, stats={"hand_back": {"end_turn": 3}},
                         _release_section=lambda *a, **k: "released")
    be.counters = lambda lane=None: NV.NC95DeviceBackend.counters(be, lane)
    return be


@pytest.mark.parametrize("on", [False, True])
def test_counters_follow_each_request_end_only_when_asked(on, monkeypatch, caplog):
    be = _backend(monkeypatch)
    monkeypatch.setattr(NV, "COUNTERS_LOG", on)
    caplog.set_level(logging.INFO)
    assert NV.NC95DeviceBackend.release(be, 2) == "released"
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("nc95 counters: ")]
    if not on:
        assert lines == []
        return
    (line,) = lines
    got = json.loads(line[len("nc95 counters: "):])
    assert got["lane"] == 2 and got["pool"]["blocks"] == 8 and got["pool"]["live"] == 2 and got["pool"]["idle"] == 1
    assert got["pool"]["free"] == 5 and got["pool"]["dry"] == 0 and got["pool"]["idle_release"] == 3
    assert got["residency"]["mismatch"] == 0 and got["expert_cache"] == {"hits": 90, "misses": 10, "dropped": 0,
                                                                          "passes": 7}
    assert got["dram"] == {"free_gb": 1.83, "largest_gb": 1.81} and got["prefix"]["store_mb"] == 3.0
    assert got["rss_mb"] > 0


def test_a_failing_counter_read_does_not_fail_the_request(monkeypatch, caplog):
    be = _backend(monkeypatch)
    be.counters = lambda lane=None: 1 / 0
    monkeypatch.setattr(NV, "COUNTERS_LOG", True)
    caplog.set_level(logging.INFO)
    assert NV.NC95DeviceBackend.release(be, 0) == "released"
    assert any("nc95 counters failed: ZeroDivisionError" in r.getMessage() for r in caplog.records)
