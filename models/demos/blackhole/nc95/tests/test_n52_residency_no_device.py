# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 decode trace residency (tt/residency.py; NC95_TRACE_RESIDENT=1, default 0): the block-table checks, the
release policy, the region budget's LRU, and that every capture / replay / backend eager entry point goes through
the hooks."""

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import residency as RS  # noqa: E402

TT = Path(RS.__file__).parent
NC95 = TT.parent


# ------------------------------------------------------------------------------------------- block tables
def test_extra_containment():
    before = {"DRAM": [(0, 100), (200, 50)], "L1": []}
    after = {"DRAM": [(0, 100), (200, 50)], "L1": []}
    assert RS.extra(before, after) == {}
    after = {"DRAM": [(0, 40), (40, 60), (200, 50)]}  # a block freed and re-made in parts at the same place: not new
    assert RS.extra(before, after) == {}
    after = {"DRAM": [(0, 100), (120, 30), (200, 50)]}  # in a gap: new
    assert RS.extra(before, after) == {"DRAM": [(120, 30)]}
    after = {"DRAM": [(0, 100), (90, 20)]}  # straddles a block's end: new
    assert RS.extra(before, after) == {"DRAM": [(90, 20)]}
    assert RS.extra(before, {"L1": [(5, 5)]}) == {"L1": [(5, 5)]}
    assert RS.extra(before, after, {"DRAM": [(90, 20)]}) == {}  # a capture's output


def test_program_cache_blocks_are_seen():
    """a program's binaries / semaphores (tt-metal's program-cache context, which the trace tracker skips) are table
    blocks like any other: a new one fails the check"""
    before = {"DRAM": [(0, 4096)], "L1": [(0, 64)], "L1_SMALL": []}
    binaries = {"DRAM": [(0, 4096), (3_500_000_000, 25_600)], "L1": [(0, 64)], "L1_SMALL": [(16, 32)]}
    assert RS.extra(before, binaries) == {"DRAM": [(3_500_000_000, 25_600)], "L1_SMALL": [(16, 32)]}


# ------------------------------------------------------------------------------------------- fakes
class _Dec:
    def __init__(self, m):
        self.m, self.traces, self.released, self.keys_released = m, {}, 0, []
        m.decoders.append(self)

    def release(self):
        self.released += 1
        self.traces.clear()
        RS.forget(self)

    def release_key(self, key):
        self.traces.pop(key, None)
        self.keys_released.append(key)
        RS.forget(self, key)


def _model():
    m = object.__new__(M.NC95Device)
    m.mesh, m.decoders, m.serving = "mesh", [], {"open": True}
    return m


@pytest.fixture
def resident(monkeypatch):
    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(RS, "CHECK", False)


def _tables(monkeypatch, seq):
    it = iter(seq)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: next(it))


# ------------------------------------------------------------------------------------------- release policy
def test_release_policy(monkeypatch, resident):
    m = _model()
    d = _Dec(m)
    m.release_traces()
    assert d.released == 0  # policy release skipped
    m.release_traces(force=True)
    assert d.released == 1
    m.serving = None  # before / during open: today's behaviour
    m.release_traces()
    assert d.released == 2
    monkeypatch.setattr(RS, "RESIDENT", False)
    m.serving = {"open": True}
    m.release_traces()
    assert d.released == 3


def test_forced_release_sites():
    """the releases that must happen keep force=True: the embedding table moved (2 sites), the backend's close, the
    lane driver's release"""
    src = inspect.getsource(M.NC95Device)
    assert src.count("self.release_traces(force=True)") == 2
    from models.demos.blackhole.nc95.tools import nc95_vllm as V
    from models.demos.blackhole.nc95.tt import lanes as LN

    assert "release_traces(force=True)" in inspect.getsource(V.NC95DeviceBackend.close)
    assert "release_traces(force=True)" in inspect.getsource(LN.LaneDriver.release)


# ------------------------------------------------------------------------------------------- sections
def test_section_neutral(monkeypatch, resident):
    m = _model()
    d = _Dec(m)
    t = {"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [t, dict(t)])
    with RS.section(m, "prefill"):
        pass
    assert d.released == 0 and RS.state(m).stats["mismatch"] == 0 and RS.state(m).stats["sections"] == 1


def test_section_mismatch_releases_all(monkeypatch, resident):
    """negative control: a block made in the section and alive at its exit (e.g. h_last re-made per prefill without
    the state's buffer) -> every trace released (force), counted"""
    m = _model()
    d = _Dec(m)
    t0 = {"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}
    t1 = {"DRAM": [(0, 100), (300, 24576)], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [t0, t1, t1])
    with RS.section(m, "prefill"):
        pass
    s = RS.state(m).stats
    assert d.released == 1 and s["mismatch"] == 1 and s["last"][-1]["blocks"] == {"DRAM": [(300, 24576)]}


def test_section_on_exception_still_checks(monkeypatch, resident):
    m = _model()
    d = _Dec(m)
    t0 = {"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}
    t1 = {"DRAM": [(0, 100), (500, 8)], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [t0, t1, t1])
    with pytest.raises(ValueError):
        with RS.section(m, "prefill"):
            raise ValueError("a failed pass")
    assert d.released == 1


def test_inactive_section_reads_nothing(monkeypatch):
    monkeypatch.setattr(RS, "RESIDENT", False)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: pytest.fail("no table read when residency is off"))
    m = _model()
    with RS.section(m, "prefill"):
        pass


# ------------------------------------------------------------------------------------------- captures, budget, check
def test_capture_outputs_allowed_and_lru(monkeypatch, resident):
    m = _model()
    a, b = _Dec(m), _Dec(m)
    region = {"used": 0.0}
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (region["used"], 64.0))
    t0 = {"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}
    t1 = {"DRAM": [(0, 100), (200, 10)], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [t0, t1])
    with RS.capturing(a, ("step_s", 4096)):
        region["used"] = 12.0
    s = RS.state(m)
    assert s.allowed[(id(a), ("step_s", 4096))] == {"DRAM": [(200, 10)]}
    assert s.sizes[("_Dec", "step_s")] == 12.0
    # a section whose exit holds the capture's output is neutral
    _tables(monkeypatch, [t1, t1])
    with RS.section(m, "release"):
        pass
    assert s.stats["mismatch"] == 0
    # budget: 3 more captures of 12 MB, then one that does not fit -> the least recently used key goes first
    for i, d in enumerate((b, a, b)):
        _tables(monkeypatch, [t1, t1])
        with RS.capturing(d, ("k", i)):
            region["used"] += 12.0
    RS.replayed(a, ("step_s", 4096))  # touched: no longer the oldest
    region["used"] = 60.0

    def release_key(self, key, _orig=_Dec.release_key):
        _orig(self, key)
        region["used"] -= 12.0

    monkeypatch.setattr(_Dec, "release_key", release_key)
    _tables(monkeypatch, [t1, t1])
    with RS.capturing(a, ("k", 9)):
        pass
    assert b.keys_released == [("k", 0)] and s.stats["evicted"] == 1


def test_budget_follows_the_opened_region(monkeypatch, resident):
    m = _model()
    a = _Dec(m)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (100.0, 128.0))  # a 128 MB region: 16 MB more fits
    t = {"DRAM": [], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [t, t])
    with RS.capturing(a, ("step_s", 1)):
        pass
    assert RS.state(m).stats["evicted"] == 0


def test_check_before_replay(monkeypatch, resident):
    monkeypatch.setattr(RS, "CHECK", True)
    m = _model()
    a = _Dec(m)
    s = RS.state(m)
    s.ref = {"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [{"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}])
    RS.replayed(a, "k")
    _tables(monkeypatch, [{"DRAM": [(0, 100), (128, 8)], "L1": [], "L1_SMALL": []}])
    with pytest.raises(RuntimeError, match="alive at the replay"):
        RS.replayed(a, "k")


# ------------------------------------------------------------------------------------------- every site hooked
def _src(rel):
    return (NC95 / rel).read_text()


@pytest.mark.parametrize("rel", ["tt/decode.py", "tt/lanes.py"])
def test_every_capture_and_replay_hooked(rel):
    src = _src(rel)
    caps = [m.start() for m in re.finditer(r"ttnn\.begin_trace_capture\(", src)]
    assert caps
    for i in caps:
        assert "with RS.capturing(" in src[max(0, i - 200):i], (rel, src[i - 200:i])
    for m in re.finditer(r"ttnn\.execute_trace\(", src):
        assert "RS.replayed(" in src[max(0, m.start() - 160):m.start()], (rel, src[m.start() - 160:m.start()])
    for m in re.finditer(r"def release\(self\):", src):
        body = src[m.start():m.start() + 500]
        if "ttnn.release_trace(" in body:
            assert "RS.forget(self)" in body
    assert src.count("def release_key(self, key):") == src.count("RS.forget(self)")


def test_backend_eager_entry_points_in_sections():
    """every eager entry point of the serving backend runs inside a section: prefill (cache prefill / restore /
    retry, start) and release (hand-back: save, rollback)"""
    from models.demos.blackhole.nc95.tools import nc95_vllm as V

    B = V.NC95DeviceBackend
    assert 'RS.section(self.m, "prefill")' in inspect.getsource(B.prefill)
    assert 'RS.section(self.m, "release")' in inspect.getsource(B.release)
    src = inspect.getsource(B)
    callers = {name for name, fn in inspect.getmembers(B, inspect.isfunction) if "self._prefill(" in inspect.getsource(fn)}
    assert callers == {"_prefill_section"}
    callers = {name for name, fn in inspect.getmembers(B, inspect.isfunction) if "core.hand_back(" in inspect.getsource(fn)}
    assert callers == {"_release_section"}
    assert ".start(" in inspect.getsource(B._prefill_section)
    assert src.count("RS.section(") == 2


def test_h_last_buffer_and_g_last(monkeypatch):
    src = inspect.getsource(M.NC95Device._prefill_fixed)
    assert 'ttnn.copy(hl, st["h_last_buf"])' in src and "ttnn.deallocate(hl)" in src
    assert 'old is not st.get("h_last_buf")' in src
    assert 'st["h_last_buf"] = ttnn.allocate_tensor_on_device' in inspect.getsource(M.NC95Device.new_state)
    from models.demos.blackhole.nc95.tt import decode as D

    st = inspect.getsource(D.SpecDecoder.start)
    assert "ttnn.deallocate(g_last)" in st and "head_top1(self.Hc" in st


def test_default_off():
    import os

    if "NC95_TRACE_RESIDENT" not in os.environ:
        assert RS.RESIDENT is False and RS.CHECK is False
    assert not RS.active(SimpleNamespace(serving={"x": 1})) or RS.RESIDENT
