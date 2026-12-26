# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 decode trace residency (tt/residency.py; NC95_TRACE_RESIDENT=1, default 0): the block-table checks, the
release policy, the region budget's LRU, and that every capture / replay / backend eager entry point goes through
the hooks."""

import ast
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
    monkeypatch.setattr(RS, "largest_mb", lambda mesh: 1e9)  # contiguity: tests below that need it patch it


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


def _device(monkeypatch, blocks):
    """the device's DRAM table as a mutable list: snapshot() reads it (sections, captures)"""
    cur = {"DRAM": sorted(blocks), "L1": [], "L1_SMALL": []}
    monkeypatch.setattr(RS, "snapshot", lambda mesh: {bt: sorted(bs) for bt, bs in cur.items()})
    return cur


def test_chat_sections_negative_control(monkeypatch, resident):
    """r2 b1_neg (12-25) and its replacement. A 4-turn chat's prefill sections, each against the table after the last
    section (State.ref):
    - h_last without the state's buffer: absent at the first entry (new block: caught), then freed at each prefill
      start and re-made where it was (the same block at exit): neutral, not caught (reading 1: the layout returns to
      the same state; nothing a trace uses moved);
    - the new control: one extra buffer kept in turn 3's section: caught there and only there (later entries hold it)."""
    m = _model()
    d = _Dec(m)
    base = [(0, 1000)]
    H, X = (5000, 24576), (90000, 65536)
    cur = _device(monkeypatch, base)
    exits = [base + [H], base + [H], base + [H, X], base + [H, X]]
    seen = []
    for b in exits:
        mm0 = RS.state(m).stats["mismatch"]
        with RS.section(m, "prefill"):
            cur["DRAM"] = sorted(b)
        seen.append(RS.state(m).stats["mismatch"] - mm0)
    assert seen == [1, 0, 1, 0] and d.released == 2
    # with the turn-1 cause gone (the state's buffer allocated at open), only the chosen turn fires
    m = _model()
    cur = _device(monkeypatch, base + [H])
    seen = []
    for b in exits[1:]:
        mm0 = RS.state(m).stats["mismatch"]
        with RS.section(m, "prefill"):
            cur["DRAM"] = sorted(b)
        seen.append(RS.state(m).stats["mismatch"] - mm0)
    assert seen == [0, 1, 0]


def test_entry_is_the_last_checked_table(monkeypatch, resident):
    """the section's entry table is State.ref (one table read per section): a block allocated after the last section
    / capture / open and alive at the next section's exit is new (a fresh entry snapshot would have hidden it)"""
    m = _model()
    d = _Dec(m)
    cur = _device(monkeypatch, [(0, 1000)])
    RS.state(m).ref = RS.snapshot("mesh")  # open_serving's end
    reads = []
    real = RS.snapshot
    monkeypatch.setattr(RS, "snapshot", lambda mesh: reads.append(1) or real(mesh))
    cur["DRAM"] = sorted(cur["DRAM"] + [(4000, 64)])  # made between sections (outside any check)
    with RS.section(m, "release"):
        pass
    assert RS.state(m).stats["mismatch"] == 1 and d.released == 1
    assert len(reads) == 2  # the exit, the table after the forced release (no entry read)


def test_freed_block_rule(monkeypatch, resident):
    """a persistent buffer freed in a section and made again inside another freed block passes the containment check
    (the new place lies inside an entry block) but a trace would read the old place: any entry block gone at exit
    that the caller did not name as freeable releases every trace (counted); a named one (h_last without its buffer,
    the embedding table) does not"""
    monkeypatch.setattr(RS, "table_addr", lambda mesh, t: t)  # the fake "tensors" are their table addresses
    base, A, F = (0, 1000), (2000, 100), (5000, 24576)
    # 1: A freed and re-made inside F (F freed too, named): caught
    m = _model()
    d = _Dec(m)
    cur = _device(monkeypatch, [base, A, F])
    with RS.section(m, "prefill", [("h_last", F[0])]):
        cur["DRAM"] = sorted([base, (5000, 100)])
    s = RS.state(m).stats
    assert s["mismatch"] == 0 and s["freed_unexpected"] == 1 and d.released == 1
    assert s["last"][-1]["freed"] == {"DRAM": [A]}
    # 2: only the named block freed (h_last re-made elsewhere inside it): no release
    m = _model()
    d = _Dec(m)
    cur = _device(monkeypatch, [base, A, F])
    with RS.section(m, "prefill", [("h_last", F[0])]):
        cur["DRAM"] = sorted([base, A, (5000 + 4096, 24576 - 4096)])
    s = RS.state(m).stats
    assert s.get("freed_unexpected", 0) == 0 and s["mismatch"] == 0 and d.released == 0 and s["freed"] == 1
    assert s["freed_last"]["named"] == ["h_last"]
    # 3: the same block freed but not named: released
    m = _model()
    d = _Dec(m)
    cur = _device(monkeypatch, [base, A, F])
    with RS.section(m, "prefill"):
        cur["DRAM"] = sorted([base, A])
    assert RS.state(m).stats["freed_unexpected"] == 1 and d.released == 1


def test_released_trace_outputs_are_not_entry_memory(monkeypatch, resident):
    """a capture's outputs lie in memory that was free at that capture (an earlier trace's scratch): once the trace is
    released, a block made inside its old output is new, not covered by the entry table"""
    m = _model()
    a, b = _Dec(m), _Dec(m)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (0.0, 64.0))
    cur = _device(monkeypatch, [(0, 1000)])
    with RS.capturing(a, ("step_s", 1)):
        cur["DRAM"] = sorted(cur["DRAM"] + [(3000, 4096)])  # its output
    a.traces[("step_s", 1)] = (1, None)
    with RS.capturing(b, ("chain_h", 1)):
        pass
    b.traces[("chain_h", 1)] = (2, None)
    a.release_key(("step_s", 1))
    with RS.section(m, "prefill"):
        cur["DRAM"] = sorted([(0, 1000), (3000, 512)])  # the output freed, a persistent block made inside it
    s = RS.state(m).stats
    assert s["mismatch"] == 1 and b.released == 1
    # the old output still alive at exit (the tensor not yet collected) is not new
    m = _model()
    a, b = _Dec(m), _Dec(m)
    cur = _device(monkeypatch, [(0, 1000)])
    with RS.capturing(a, ("step_s", 1)):
        cur["DRAM"] = sorted(cur["DRAM"] + [(3000, 4096)])
    with RS.capturing(b, ("chain_h", 1)):
        pass
    a.release_key(("step_s", 1))
    with RS.section(m, "prefill"):
        pass
    assert RS.state(m).stats["mismatch"] == 0 and RS.state(m).dead == {"DRAM": [(3000, 4096)]}


def test_size_key_has_the_live_count(monkeypatch, resident):
    m = _model()
    a = _Dec(m)
    a.B = 2
    region = {"used": 0.0}
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (region["used"], 192.0))
    _device(monkeypatch, [(0, 1000)])
    with RS.capturing(a, ("step_s", (4096, 4096))):
        region["used"] = 12.2
    s = RS.state(m)
    assert s.sizes == {("_Dec", "step_s", 2): 12.2}
    assert RS._need(s, a, ("step_s", (8192, 8192))) == 12.2 + RS.MARGIN_MB
    a.B = 1
    assert RS._need(s, a, ("step_s", 4096)) == RS.REGION_GUESS_MB


def test_trace_region_default(monkeypatch):
    """192 MB with NC95_TRACE_RESIDENT=1 (NC95_TRACE_MB unset), 64 otherwise; the serve script follows the same rule"""
    import importlib

    from models.demos.blackhole.nc95.tt import runtime as R

    for env, want in (({"NC95_TRACE_RESIDENT": "1"}, 192), ({}, 64), ({"NC95_TRACE_RESIDENT": "1", "NC95_TRACE_MB": "96"}, 96)):
        for k in ("NC95_TRACE_RESIDENT", "NC95_TRACE_MB"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        assert importlib.reload(R).TRACE_MB == want
    monkeypatch.delenv("NC95_TRACE_RESIDENT", raising=False)
    monkeypatch.delenv("NC95_TRACE_MB", raising=False)
    importlib.reload(R)
    sh = _src("tools/nc95_vllm_serve.sh")
    assert '"trace_region_size": \'"$((10#$trace_mb * 1048576))"\'' in sh and "trace_mb=192" in sh


def test_record_at_open_placement():
    """recording at open: after the end-of-open embedding check (the table's served address final), before the fit
    record; residency active while it runs; the first section's entry is the opened table"""
    from models.demos.blackhole.nc95.tt import serving as S

    src = inspect.getsource(S.open_serving)
    i_emb, i_rec, i_fit = src.index("emb.moved:  # (N33)"), src.index("record_resident("), src.index("prefill_margin(m")
    assert i_emb < i_rec < i_fit
    assert "m.serving = info  # residency active" in src and "RS.state(m).ref = RS.snapshot(m.mesh)" in src
    rr = inspect.getsource(S.record_resident)
    assert "params=DEV_PARAMS" in rr and "len(cls) != 1" in rr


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
    assert s.sizes[("_Dec", "step_s", 1)] == 12.0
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


def test_budget_needs_a_contiguous_range(monkeypatch, resident):
    """enough bytes in total but no hole that fits (evictions of keys of different sizes) -> evict until the largest
    contiguous free range holds the key"""
    m = _model()
    a, b = _Dec(m), _Dec(m)
    st = {"used": 0.0, "largest": 64.0}
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (st["used"], 64.0))
    monkeypatch.setattr(RS, "largest_mb", lambda mesh: st["largest"])
    t = {"DRAM": [], "L1": [], "L1_SMALL": []}
    for i, d in enumerate((a, b)):
        _tables(monkeypatch, [t, t])
        with RS.capturing(d, ("step_s", i)):
            st["used"] += 12.0
    s = RS.state(m)
    st["used"], st["largest"] = 30.0, 10.0  # 34 MB free in total, the largest hole 10 MB

    def release_key(self, key, _orig=_Dec.release_key):
        _orig(self, key)
        st["used"] -= 12.0
        st["largest"] += 12.0

    monkeypatch.setattr(_Dec, "release_key", release_key)
    _tables(monkeypatch, [t, t])
    with RS.capturing(b, ("step_s", 9)):
        pass
    assert a.keys_released == [("step_s", 0)] and s.stats["evicted"] == 1


def _fail_setup(monkeypatch, end_raises):
    calls = {"end": 0, "release": []}

    def end(mesh, tid, cq_id=0):
        calls["end"] += 1
        if end_raises:
            raise RuntimeError("CQ 0 is not being used for tracing")

    monkeypatch.setattr(RS.ttnn, "end_trace_capture", end)
    monkeypatch.setattr(RS.ttnn, "release_trace", lambda mesh, tid: calls["release"].append(tid))
    return calls


def test_failed_capture_releases_and_the_eager_result_stands(monkeypatch, resident):
    """a capture that still throws (end_trace_capture cannot place the buffer): the failed trace released, every
    trace released (force), counted, the counter leak charged to the budget, the exception swallowed"""
    m = _model()
    a, b = _Dec(m), _Dec(m)
    region = {"used": 0.0}
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (region["used"], 64.0))
    t = {"DRAM": [], "L1": [], "L1_SMALL": []}
    _tables(monkeypatch, [t, t])
    with RS.capturing(a, ("step_s", 1)):
        region["used"] = 12.0
    calls = _fail_setup(monkeypatch, end_raises=True)
    _tables(monkeypatch, [t, t])
    ran_after = []
    with RS.capturing(b, ("step_s", 2)) as cap:
        cap.tid = 77
        raise RuntimeError("TT_FATAL: Creating trace buffers of size 30000000B on MeshDevice 0, but only 67108864B ...")
    ran_after.append(1)  # the caller goes on with its eager result
    s = RS.state(m)
    assert ran_after and calls["release"] == [77] and calls["end"] == 1
    assert s.stats["capture_failed"] == 1 and a.released == 1 and b.released == 1
    assert s.sizes[("_Dec", "step_s", 1)] == 12.0 and ("step_s", 2) not in b.traces
    assert s.leak_mb == pytest.approx(30.0 - 12.0)  # the counter after the bump minus the region in use
    region["used"] = 0.0
    # the body failed while recording: ended (it places: no leak), released, swallowed
    calls = _fail_setup(monkeypatch, end_raises=False)
    _tables(monkeypatch, [t, t])
    with RS.capturing(a, ("step_s", 3)):
        pass
    _tables(monkeypatch, [t, t])
    with RS.capturing(b, ("step_s", 4)) as cap:
        cap.tid = 78
        raise ValueError("an op failed inside the capture")
    assert calls == {"end": 1, "release": [78]} and s.stats["capture_failed"] == 2
    assert s.leak_mb == pytest.approx(18.0)  # no new leak


def test_failed_capture_alone_raises(monkeypatch, resident):
    """no other trace resident: the region cannot hold the key; a clear error, not a retry every step"""
    m = _model()
    a = _Dec(m)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (0.0, 8.0))
    _fail_setup(monkeypatch, end_raises=True)
    _tables(monkeypatch, [{"DRAM": [], "L1": [], "L1_SMALL": []}])
    with pytest.raises(RuntimeError, match="no other trace resident"):
        with RS.capturing(a, ("step_s", 1)) as cap:
            cap.tid = 5
            raise RuntimeError("only 8388608B is allocated for trace region")


def test_leak_reduces_the_budget(monkeypatch, resident):
    m = _model()
    a = _Dec(m)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (40.0, 64.0))
    s = RS.state(m)
    assert RS.fits(m, 16.0)
    s.leak_mb = 12.0
    assert not RS.fits(m, 16.0)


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
    # N38: the decoders' trace calls all go through segments.Tracer (SG.tracer(m)); a direct ttnn trace call here
    # would bypass both the hooks and the segmented path
    src = _src(rel)
    for direct in ("ttnn.begin_trace_capture(", "ttnn.execute_trace(", "ttnn.release_trace("):
        assert direct not in src, (rel, direct)
    caps = [m.start() for m in re.finditer(r"SG\.tracer\([^)]*\)\.capture\(", src)]
    assert caps
    for i in caps:
        assert "with RS.capturing(" in src[max(0, i - 200):i], (rel, src[i - 200:i])
    reps = list(re.finditer(r"SG\.tracer\([^)]*\)\.replay\(", src))
    assert reps
    for m in reps:
        assert "RS.replayed(" in src[max(0, m.start() - 160):m.start()], (rel, src[m.start() - 160:m.start()])
    for m in re.finditer(r"def release\(self\):", src):
        body = src[m.start():m.start() + 500]
        if re.search(r"SG\.tracer\([^)]*\)\.release\(", body):
            assert "RS.forget(self)" in body
    assert src.count("def release_key(self, key):") == src.count("RS.forget(self)")


def _parents(tree):
    par = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            par[ch] = node
    return par


@pytest.mark.parametrize("rel", ["tt/decode.py", "tt/lanes.py"])
def test_trace_outputs_read_before_the_next_replay(rel):
    """the residency invariant (tt/residency.py docstring): a capture's outputs can lie in an earlier resident trace's
    scratch, so every `_exec` result is dropped, or read on the host before any other `_exec` / replay"""
    tree = ast.parse(_src(rel))
    par = _parents(tree)
    n = 0
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "_exec"):
            continue
        n += 1
        p = par[call]
        if isinstance(p, ast.Expr):
            continue  # dropped
        if isinstance(p, ast.Call) and isinstance(p.func, ast.Attribute) and p.func.attr == "_tokens":
            continue  # read now
        assert isinstance(p, ast.Assign) and len(p.targets) == 1 and isinstance(p.targets[0], ast.Name), \
            (rel, ast.unparse(p))
        name = p.targets[0].id
        body = par[p]
        stmts = body.body
        i = stmts.index(p)
        for st in stmts[i + 1:]:
            txt = ast.unparse(st)
            assert "_exec(" not in txt and "execute_trace(" not in txt and ".replay(" not in txt, \
                (rel, "replay before the read", txt)
            if re.search(rf"\b{name}\b", txt):
                assert re.search(rf"_tokens\({name}\)|{name}\.t\b|to_torch\(ttnn\.get_device_tensors\({name}\)", txt), \
                    (rel, txt)
                break
        else:
            pytest.fail(f"{rel}: {name} from _exec never read: {ast.unparse(p)}")
    assert n >= 8  # the parser saw the call sites (decode.py: 8 since the N52 kind merge removed the greedy device units)
    if rel == "tt/decode.py":  # Decoder.step reads its replayed pair in the same call
        from models.demos.blackhole.nc95.tt import decode as D

        src = inspect.getsource(D.Decoder.step)
        assert len(re.findall(r"SG\.tracer\([^)]*\)\.replay\(", src)) == 1 and "execute_trace(" not in src
        assert src.rstrip().endswith("return self._token(pair, kind, params, pos0)")


def test_capture_sites_set_the_tid():
    for rel in ("tt/decode.py", "tt/lanes.py"):
        # N38: the tid reaches the residency hook through on_begin, which segments.Tracer.capture calls right after
        # its plain begin_trace_capture (test_n38_joins_no_device checks that order on a fake ttnn)
        src = _src(rel)
        n = src.count("with RS.capturing(self, key) as cap:")
        assert n
        caps = re.findall(r"SG\.tracer\([^)]*\)\.capture\(", src)
        assert len(caps) == n
        assert src.count('on_begin=lambda t: setattr(cap, "tid", t))') == n
    from models.demos.blackhole.nc95.tt import segments as SGm

    body = inspect.getsource(SGm.Tracer.capture)
    i = body.index("tid = ttnn.begin_trace_capture(")
    assert re.match(r"tid = ttnn\.begin_trace_capture\([^)]*\)\s*if on_begin is not None:\s*on_begin\(tid\)", body[i:])


def test_backend_eager_entry_points_in_sections():
    """every eager entry point of the serving backend runs inside a section: prefill (cache prefill / restore /
    retry, start) and release (hand-back: save, rollback)"""
    from models.demos.blackhole.nc95.tools import nc95_vllm as V

    B = V.NC95DeviceBackend
    assert 'RS.section(self.m, "prefill", self._freeable(lane))' in inspect.getsource(B.prefill)
    assert 'RS.section(self.m, "release")' in inspect.getsource(B.release)
    src = inspect.getsource(B)
    callers = {name for name, fn in inspect.getmembers(B, inspect.isfunction) if "self._prefill(" in inspect.getsource(fn)}
    assert callers == {"_prefill_section", "prefill_chunk"}  # N54 S3a: a chunk of a prompt, its own section
    assert 'RS.section(self.m, "prefill_chunk")' in inspect.getsource(B.prefill_chunk)
    callers = {name for name, fn in inspect.getmembers(B, inspect.isfunction) if "core.hand_back(" in inspect.getsource(fn)}
    assert callers == {"_release_section"}
    assert ".start(" in inspect.getsource(B._prefill_section)
    # N54 S3b packed lanes: a lane swap (eager copies between steps) is its own section
    callers = {name for name, fn in inspect.getmembers(B, inspect.isfunction) if ".swap_lane_states(" in inspect.getsource(fn)}
    assert callers == {"swap_lanes"} and 'RS.section(self.m, "swap")' in inspect.getsource(B.swap_lanes)
    # SP1: prompts prefilled together (their setups, passes, decoder starts), one section
    callers = {name for name, fn in inspect.getmembers(B, inspect.isfunction) if "self._group_section(" in inspect.getsource(fn)}
    assert callers == {"prefill_group"} and 'RS.section(self.m, "prefill", freeable)' in inspect.getsource(B.prefill_group)
    assert src.count("RS.section(") == 5


def test_h_last_buffer_and_g_last(monkeypatch):
    src = inspect.getsource(M.NC95Device._first_token)
    assert 'ttnn.copy(hl, st["h_last_buf"])' in src and "ttnn.deallocate(hl)" in src
    for fn in (M.NC95Device._prefill_fixed, M.NC95Device._group_round):  # alone, and with other prompts (SP1)
        assert "self._first_token(h, f + n - 1, st, " in inspect.getsource(fn)
    src = inspect.getsource(M.NC95Device._prefill_fixed)
    assert 'old is not st.get("h_last_buf")' in src
    assert 'st["h_last_buf"] = ttnn.allocate_tensor_on_device' in inspect.getsource(M.NC95Device._residency_buffers)
    assert "return st" not in inspect.getsource(M.NC95Device.new_state)  # flat and paged (N54) states both take it
    from models.demos.blackhole.nc95.tt import decode as D

    st = inspect.getsource(D.SpecDecoder.start)
    assert "ttnn.deallocate(g_last)" in st and "head_top1(self.Hc" in st


def test_default_off():
    import os

    if "NC95_TRACE_RESIDENT" not in os.environ:
        assert RS.RESIDENT is False and RS.CHECK is False
    assert not RS.active(SimpleNamespace(serving={"x": 1})) or RS.RESIDENT


def test_gate_proof_recorded_at_open():
    """the gate's proof with recording at open: every reply captures nothing; any capture after the open fails"""
    from models.demos.blackhole.nc95.tools.n52_residency_gate import res_proof

    st = {"sections": 8, "mismatch": 0, "capture_failed": 0, "evicted": 0, "captures": 2}
    out = {"residency": st, "traces": {"SpecDecoder@0": ["('step_s', 8192)", "('chain_h', 8192)"]},
           "args": {"lanes": 1}, "captures_open": 2, "replies": [{"captures": 0}] * 4}
    assert all(res_proof(out).values())
    bad = dict(out, replies=[{"captures": 1}] + [{"captures": 0}] * 3, residency=dict(st, captures=3),
               traces={"SpecDecoder@0": ["a", "b", "c"]})
    p = res_proof(bad)
    assert not p["no_capture_after_open"] and p["third_reply_on_captures_nothing"]
    assert not res_proof(dict(out, residency=dict(st, freed_unexpected=1)))["no_freed_unexpected"]
    lanes = dict(out, args={"lanes": 2}, captures_open=5, residency=dict(st, captures=5),
                 traces={"x": ["1", "2", "3", "4", "5"]})
    assert all(res_proof(lanes).values())


def test_gate_opened_as_claimed():
    """r3 arms are checked against the open record, not the environment"""
    from models.demos.blackhole.nc95.tools.n52_residency_gate import opened_as_claimed

    MB = 2**20 / 1e6
    res = {"open": {"rt_width": 2, "trace_resident": True, "decode_steps": {"SpecDecoder": 1, "Decoder": 1}},
           "region_mb": [24.0, 192 * MB], "captures_open": 2, "residency": {"sections": 8}}
    assert opened_as_claimed(res, "rt=2,res=1,region=192")["ok"]
    assert not opened_as_claimed(res, "rt=2,res=1,region=64")["ok"]  # another region
    mode1 = dict(res, open=dict(res["open"], rt_width=1, decode_steps={"SpecDecoder": 5, "Decoder": 5}))
    assert not opened_as_claimed(mode1, "rt=2,res=1,region=192")["ok"]  # another mode
    norec = dict(res, captures_open=0)
    assert not opened_as_claimed(norec, "rt=2,res=1,region=192")["ok"]  # not recorded at open
    off = {"open": {"rt_width": 2, "trace_resident": False, "decode_steps": {"SpecDecoder": 1}},
           "region_mb": [0.0, 64 * MB], "captures_open": 0, "residency": {"sections": 0}}
    assert opened_as_claimed(off, "rt=2,res=0,region=64")["ok"]
    assert not opened_as_claimed(dict(off, open=dict(off["open"], trace_resident=True)), "rt=2,res=0,region=64")["ok"]


# ------------------------------------------------------------------------------------------- section host time
def test_section_records_its_host_time_per_kind(monkeypatch, resident):
    """RS.section's own host time per section kind (stats only): entry, exit snapshot, checks, release; the snapshot
    is timed alone (a slow snapshot lands in snapshot_s, not in checks_s), and a mismatch's release in release_s"""
    import time as _t

    m = _model()
    d = _Dec(m)
    t0 = {"DRAM": [(0, 100)], "L1": [], "L1_SMALL": []}
    t1 = {"DRAM": [(0, 100), (300, 24576)], "L1": [], "L1_SMALL": []}
    seq = iter([t0, t0, t0, t1, t1])

    def slow(mesh):
        _t.sleep(0.02)
        return next(seq)

    monkeypatch.setattr(RS, "snapshot", slow)
    with RS.section(m, "prefill"):  # first: entry snapshot (no ref yet) + exit snapshot
        pass
    with RS.section(m, "prefill"):  # entry from the ref: only the exit snapshot
        pass
    with RS.section(m, "release"):  # a block left: mismatch -> release + re-snapshot
        pass
    st = RS.state(m).stats["section_s"]
    p, r = st["prefill"], st["release"]
    assert p["n"] == 2 and r["n"] == 1 and d.released == 1
    assert p["snapshot_s"] >= 0.04 and p["entry_s"] >= 0.02 and p["checks_s"] < 0.02 and p["release_s"] == 0.0
    assert r["release_s"] >= 0.02 and r["snapshot_s"] >= 0.02 and r["checks_s"] < 0.02
    assert p["max_s"] >= 0.04 and set(p) == {"n", "entry_s", "snapshot_s", "checks_s", "release_s", "max_s"}


def test_section_time_is_stats_only():
    """no switch and no log line for the timer"""
    src = inspect.getsource(RS._section_time) + inspect.getsource(RS.section)
    assert "os.environ" not in src and "logger.info" not in src and "print(" not in src
