# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 on the combined base (N52 residency, N53 masks, N54 pool): the joins of the segmented recordings with N52's
residency (one handle per key: captured, replayed, evicted and released as a unit; the failure paths)."""

from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import decode as D  # noqa: E402
from models.demos.blackhole.nc95.tt import lanes as LN  # noqa: E402
from models.demos.blackhole.nc95.tt import residency as RS  # noqa: E402
from models.demos.blackhole.nc95.tt import segments as SG  # noqa: E402


class _Handle:
    def __init__(self, n):
        self.trace_ids, self.released = list(range(n)), False

    def release(self, mesh):
        self.released = True


class _Tracer:
    """records the calls a decoder makes on the model's tracer"""

    def __init__(self):
        self.log = []

    def release(self, h):
        self.log.append(("release", h))
        h.release(None)


@pytest.mark.parametrize("cls", [D.Decoder, D.SpecDecoder, LN.LaneDecoder])
def test_release_key_releases_the_whole_segmented_handle(monkeypatch, cls):
    """N52's LRU evicts through release_key: with the cache on a key's handle is a SegmentedTrace (29 trace ids at 14
    layers); it must go through the tracer (every segment), not ttnn.release_trace(handle)"""
    tr = _Tracer()
    m = SimpleNamespace(mesh="mesh", tracer=tr)
    dec = object.__new__(cls)
    dec.m = m
    h = _Handle(29)
    dec.traces = {"k": (h, None), "j": (_Handle(29), None)}
    monkeypatch.setattr(D.ttnn, "release_trace", lambda *a: pytest.fail("ttnn.release_trace on a segmented handle"))
    forgot = []
    monkeypatch.setattr(RS, "forget", lambda d, key=None: forgot.append(key))
    dec.release_key("k")
    assert tr.log == [("release", h)] and h.released and "k" not in dec.traces and "j" in dec.traces
    assert forgot == ["k"]


def test_plain_capture_reports_its_tid_and_segmented_does_not(monkeypatch):
    calls = []
    monkeypatch.setattr(SG.ttnn, "begin_trace_capture", lambda mesh, cq_id=0: calls.append("begin") or 41)
    monkeypatch.setattr(SG.ttnn, "end_trace_capture", lambda mesh, tid, cq_id=0: calls.append(("end", tid)))
    seen = []

    def body():
        calls.append(("body", list(seen)))  # the tid is known before the body runs (residency's failure path)
        return "out"

    tid, out = SG.Tracer("mesh").capture(body, "k", on_begin=seen.append)
    assert (tid, out) == (41, "out") and seen == [41] and calls == ["begin", ("body", [41]), ("end", 41)]


def test_failed_segmented_capture_counts_the_placement_leak(monkeypatch):
    """a segmented capture ends and releases its own segments (no cap.tid); a placement failure of one segment still
    leaks its size in tt-metal's counter: charged to the budget from the message"""
    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(RS, "CHECK", False)
    monkeypatch.setattr(RS, "largest_mb", lambda mesh: 1e9)
    from models.demos.blackhole.nc95.tt import model as M

    m = object.__new__(M.NC95Device)
    m.mesh, m.decoders, m.serving = "mesh", [], {"open": True}
    released = []
    m.release_traces = lambda force=False: released.append(force)

    class _Dec:
        def __init__(self):
            self.m, self.traces = m, {}

        def release_key(self, key):
            self.traces.pop(key, None)

    a, b = _Dec(), _Dec()
    region = {"used": 0.0}
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (region["used"], 192.0))
    t = {"DRAM": [], "L1": [], "L1_SMALL": []}
    monkeypatch.setattr(RS, "snapshot", lambda mesh: t)
    with RS.capturing(a, ("step_s", 1)):
        region["used"] = 12.0
    monkeypatch.setattr(RS.ttnn, "end_trace_capture", lambda *a, **k: pytest.fail("no tid to end"))
    monkeypatch.setattr(RS.ttnn, "release_trace", lambda *a, **k: pytest.fail("no tid to release"))
    with RS.capturing(b, ("step_s", 2)):
        raise RuntimeError("TT_FATAL: Creating trace buffers of size 30000000B on MeshDevice 0, but only ...")
    s = RS.state(m)
    assert s.stats["capture_failed"] == 1 and released == [True]
    assert s.leak_mb == pytest.approx(30.0 - 12.0)  # residency: max(estimate 12 + 1, the counter minus the region)
    with RS.capturing(b, ("step_s", 3)):  # a body failure (no placement message): no leak
        raise ValueError("an op failed inside the capture")
    assert s.leak_mb == pytest.approx(18.0) and s.stats["capture_failed"] == 2


def _calls_in_order(fn):
    """the dotted names of the calls in fn's source, in source order"""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    calls.sort(key=lambda n: (n.lineno, n.col_offset))
    return [ast.unparse(n.func) for n in calls]


@pytest.mark.parametrize("cls", [D.SpecDecoder, LN.LaneSpecDecoder])
def test_masks_are_written_before_the_replay_and_applied_after_the_last_cut(cls):
    """join 4 (N53 masks inside segmented recordings): the step's mask rows are written (grammar.step_mask ->
    MaskTable.set_rows, cq0) before the step's first replay, so nothing the mask path writes lands between a cut and
    its resume; the mask program runs in the head (sample_rows -> head_pair -> MaskTable.apply), after forward_x (the
    cached layers' cuts), i.e. in the last segment; and the head / mask path holds no cut of its own, so a masked and
    a plain step record the same segments (one recording for both, as N53 has without the cache)."""
    from models.demos.blackhole.nc95.tt import grammar
    from models.demos.blackhole.nc95.tt import model as M

    seq = _calls_in_order(cls._step_sampled)
    first_exec = next(i for i, c in enumerate(seq) if c.endswith("._exec"))
    assert [c for c in seq[:first_exec] if c == "grammar.step_mask"], seq[:first_exec]
    assert "grammar.step_mask" not in seq[first_exec:]
    v = _calls_in_order(cls._verify_s)
    fx = max(i for i, c in enumerate(v) if c.endswith(".forward_x"))
    sr = [i for i, c in enumerate(v) if c.endswith(".sample_rows")]
    assert sr and min(sr) > fx, v
    import inspect

    for f in (M.NC95Device.sample_rows, M.NC95Device.head_pair, grammar.MaskTable.apply, grammar.MaskTable.set_rows,
              grammar.step_mask):
        src = inspect.getsource(f)
        for cut in ("cache_path", "SG.", "segments", ".cut(", "forward_x", "_moe("):
            assert cut not in src, (f.__qualname__, cut)
