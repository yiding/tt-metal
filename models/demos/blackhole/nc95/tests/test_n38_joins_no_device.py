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
    monkeypatch.setattr(SG, "l1_tensors", lambda mesh: {})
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


def test_open_log_capture_bracket_passes_on_begin_through(monkeypatch):
    """tools/n38_open_log.install() wraps segments.Tracer.capture; the decoders pass on_begin (N52's tid hook) since
    the join, so the bracket must take it and hand it on (else every capture in a logged open raises TypeError)."""
    from models.demos.blackhole.nc95.tools import n38_open_log as OL
    from models.demos.blackhole.nc95.tt import runtime as RT
    from models.demos.blackhole.nc95.tt import stream as ST

    monkeypatch.setattr(SG.Tracer, "capture", SG.Tracer.capture)  # restored after the test (install patches it)
    monkeypatch.setattr(ST.Streamer, "__init__", ST.Streamer.__init__)
    monkeypatch.setattr(ST.Streamer, "prepin", ST.Streamer.prepin)
    monkeypatch.setattr(ST.Streamer, "_n38_timed", False, raising=False)
    monkeypatch.setattr(OL, "_T", {})
    ev = []
    monkeypatch.setattr(SG.ttnn, "begin_trace_capture", lambda mesh, cq_id=0: (ev.append("begin"), 7)[1])
    monkeypatch.setattr(SG.ttnn, "end_trace_capture", lambda mesh, tid, cq_id=0: ev.append(("end", tid)))
    monkeypatch.setattr(SG, "l1_tensors", lambda mesh: {})
    monkeypatch.setattr(RT, "dram_view", lambda mesh: {"allocated_gb": 1.0, "largest_free_gb": 0.5})
    monkeypatch.setattr(RT, "trace_mb", lambda mesh: 3.0)
    OL.install()
    got = []
    tid, out = SG.Tracer(object()).capture(lambda: (ev.append("body"), "o")[1], label="k", on_begin=got.append)
    assert (tid, out, got) == (7, "o", [7]) and ev == ["begin", "body", ("end", 7)]
    assert OL._T["captures"][0]["label"] == "k" and OL._T["captures"][0]["segments"] == 1


def test_open_probe_adds_the_standins_after_the_real_constructors_in_the_backends_order(monkeypatch):
    """tools/n38_open_probe: the stand-ins for lanes 3-4 follow the last real object of each kind, sized from the
    measured per-card delta, in NC95DeviceBackend's order; every wrapper is gone (real classes) when open_serving runs."""
    from models.demos.blackhole.nc95.tools import n38_open_probe as P
    from models.demos.blackhole.nc95.tt import runtime as RT
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.fused import samp_ctl as SC

    alloc = [0.0]
    sizes = {"state": [0.7, 0.1], "Spec": 0.02, "Dec": 0.01, "Lane": 0.03, "Laws": 0.004, "masks": 0.008}
    monkeypatch.setattr(RT, "dram_view", lambda mesh: {"allocated_gb": alloc[0], "free_gb": 1, "largest_free_gb": 1})
    log = []
    monkeypatch.setattr(P, "stage", lambda m, name, **kw: log.append(name))
    monkeypatch.setattr(P, "standin", lambda mesh, name, b: log.append(("standin", name, round(b / 1e6, 3))))
    monkeypatch.setattr(P, "dram_map", lambda m, name: None)  # run 4's block maps (card only)

    def maker(key, real=None):
        def f(*a, **kw):
            v = sizes[key]
            alloc[0] += v.pop(0) if isinstance(v, list) else v
            return (key, a)
        return f

    m = SimpleNamespace(lanes=2, mesh=None, new_state=maker("state"), open_masks=maker("masks"))
    for mod, name, key in ((D, "SpecDecoder", "Spec"), (D, "Decoder", "Dec"), (LN, "LaneSpecDecoder", "Lane"),
                           (SC, "SharedLaws", "Laws"), (SV, "open_serving", None)):
        monkeypatch.setattr(mod, name, maker(key) if key else (lambda *a, **kw: log.append(("open", D.SpecDecoder))))
    real = {"Spec": D.SpecDecoder, "open": SV.open_serving}
    P.install_open_hooks(m)
    # NC95DeviceBackend.__init__'s order
    m.open_masks()
    states = [m.new_state(), m.new_state()]
    SC.SharedLaws(None)
    [D.SpecDecoder(m, s) for s in states]
    LN.LaneSpecDecoder(m, states)
    [D.Decoder(m, s) for s in states]
    SV.open_serving(m, states)
    names = [x if isinstance(x, str) else x[:2] for x in log]
    assert names == ["open_masks (N53 mask table)", "new_state 1 (+ the paged pool)", "new_state 2",
                     ("standin", "lane 3 fixed state"), ("standin", "lane 4 fixed state"),
                     ("standin", "packed-slot spare (one lane's fixed state)"), "SharedLaws (2 lanes)",
                     ("standin", "SharedLaws 4 lanes (extra)"), "SpecDecoder 1", "SpecDecoder 2",
                     ("standin", "SpecDecoder lane 3"), ("standin", "SpecDecoder lane 4"), "LaneSpecDecoder (2 lanes)",
                     ("standin", "LaneSpecDecoder 4 lanes (extra rows)"), "Decoder 1", "Decoder 2",
                     ("standin", "Decoder lane 3"), ("standin", "Decoder lane 4"), "before open_serving",
                     ("open", real["Spec"]), "after open_serving"]
    sz = {x[1]: x[2] for x in log if isinstance(x, tuple) and x[0] == "standin"}
    assert sz["lane 3 fixed state"] == 100.0 and sz["SpecDecoder lane 4"] == 20.0 and sz["SharedLaws 4 lanes (extra)"] == 4.0
    assert D.SpecDecoder is real["Spec"] and SV.open_serving is real["open"]  # restored


def test_open_probe_main_runs_off_the_cards_through_chunks_and_rounds(monkeypatch, tmp_path):
    """tools/n38_open_probe.main() end to end with a fake mesh, model and backend (no ttnn device): the open, the four
    chunks (the first at the context end frees g_last itself: start() is skipped there), the three decode rounds, the
    summary keys (serving.table_kept) and the verdict. Three card runs were lost to calls never executed off the cards
    (a path for a tool name, QWEN38_TP, an unimported ttnn)."""
    import contextlib
    import json
    import sys
    from types import SimpleNamespace

    import ttnn

    from models.demos.blackhole.nc95.tools import n38_open_log as OL
    from models.demos.blackhole.nc95.tools import n38_open_probe as P
    from models.demos.blackhole.nc95.tools import nc95_vllm as V
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt import runtime as RT

    freed, ev = [], []
    mesh = SimpleNamespace(nc95_cqs=2)
    view = {"allocated_gb": 32.2, "free_gb": 1.77, "largest_free_gb": 1.76}
    monkeypatch.setattr(RT, "open_mesh", lambda tp, trace_region_size=0: mesh)
    monkeypatch.setattr(RT, "close_mesh", lambda m: ev.append("close"))
    monkeypatch.setattr(RT, "dram_view", lambda m: dict(view))
    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(RS, "region_mb", lambda m: (12.0, 192.0))
    monkeypatch.setattr(RS, "largest_mb", lambda m: 180.0)
    st_rs = SimpleNamespace(stats={"captures": 0, "mismatch": 0, "evicted": 0, "capture_failed": 0}, sizes={("Spec", "step_s"): 11.7})
    monkeypatch.setattr(RS, "state", lambda m: st_rs)

    @contextlib.contextmanager
    def section(m, name, freeable=()):
        ev.append(("section", name))
        yield

    monkeypatch.setattr(RS, "section", section)
    monkeypatch.setattr(OL, "install", lambda: None)
    monkeypatch.setattr(OL, "open_split", lambda t: {"open_s": t})
    monkeypatch.setattr(P, "install_open_hooks", lambda m: (lambda: None))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: freed.append(t))
    monkeypatch.setenv("NC95_KV_PAGED", "1")

    class Emb:
        resident, moved = True, False

        def release(self):
            ev.append("emb release")

        def upload(self):
            ev.append("emb upload")

    class FakeModel:
        def __init__(self, mesh, max_ctx, blocks=None, load_mtp=True, load_head=True, lanes=2):
            self.mesh, self.max_ctx, self.lanes = mesh, max_ctx, lanes
            self.cache_path, self.emb_dev, self.decoders, self.evict_log = None, Emb(), [], []

        def reset_state(self, st):
            st.clear()

        def _prefill_fixed(self, tokens, st, seg, mtp, params, hook=None):
            return 7, ("g_last", len(tokens))

        def prefill(self, tokens, st, seg=None, mtp=False, params=None):
            return self._prefill_fixed(tokens, st, seg, mtp, params)

    monkeypatch.setattr(M, "NC95Device", FakeModel)

    class One:
        def start(self, g_last, P_):
            freed.append(g_last)  # (start() frees it on the cards)
            return [1, 2]

    class Backend:
        def __init__(self, m, lanes, depth, spec, seg=None, open_serving=True, grammar=True):
            self.m, self.seg = m, 64
            self.states, self.one = [{}, {}], [One(), One()]
            self.serving = {"seg": 64, "open_s": 1.0, "fit": {"margin_released_mb": 700.0},
                            "table_kept": {"kept": True, "why": "residency on and room"}}

        def _state_changed(self, lane):
            ev.append(("changed", lane))

        def spec_step(self, req):
            return {l: ([5, 6], [3, 4]) for l in req}

    monkeypatch.setattr(V, "NC95DeviceBackend", Backend)
    monkeypatch.setattr(M, "prefill_need_mb", lambda rows, *a: 0.5)
    out = tmp_path / "probe.json"
    monkeypatch.setattr(sys, "argv", ["n38_open_probe", "--out", str(out), "--ctx", "256", "--chunk", "64", "--steps", "2"])
    P.STAGES.clear(), P.MAPS.clear()
    rc = P.main()
    d = json.load(open(out))
    assert d["error"] is None, d["error"]
    assert [c["rows"] for c in d["chunks"]] == [[192, 256], [128, 192], [128, 192], [128, 192]]
    assert [r["round"] for r in d["rounds"]] == ["1 lane", "2 lanes", "2 lanes again"]
    assert ("g_last", 256) in freed and ("g_last", 192) in freed  # the context-end chunk freed its own g_last
    assert d["serving"]["table_kept"]["kept"] is True
    assert all(d["verdict"].values()) and rc == 0, d["verdict"]
    assert ev[-1] == "close"
