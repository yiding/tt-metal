# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device gates of the N38 segmented traces (tt/segments.py) and the cached MoE cut (tt/cache_path.py, tt/moe.py).

Ports of qwen38_flash_next/tests/test_segments_no_device.py (recorder layout, failure release, refusals, replay with
cut service and pauses, overlapped read behind an event on cq 1 or one queue, D43 deferred bookkeeping, flush outside a
replay) and of the M5 pass / tail hook gates, with the nc95 cut port in place of the q38fn host-routed readback; plus
the nc95 parts: the Tracer's plain path is exactly the decoders' pre-N38 ttnn calls (the cache off), the decoders trace
through it, the cached MoE call's op order and cuts, the eager cut service, the record format, the moe_route default
build's arguments unchanged, the 2-CQ open only with the cache on. Imports ttnn; opens no device.
"""

from __future__ import annotations

import inspect
import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import expert_cache as EC  # noqa: E402
from models.demos.blackhole.nc95.tt import segments as SG  # noqa: E402

# -- a fake ttnn for the recorder / replayer --------------------------------------------------------------------------


class FakeTraceTTNN:
    """Trace capture, replay, events and plain trace calls logged to ``events``."""

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self._ids = itertools.count(100)
        self.open: int | None = None
        self.fail_begin_at: int | None = None
        self.l1: list = []  # pages of tensors in L1 (in_l1)
        self.BufferType = SG.ttnn.BufferType
        self._ttnn = SimpleNamespace(reports=SimpleNamespace(get_buffer_pages=lambda mesh: list(self.l1)))

    def begin_trace_capture(self, mesh, cq_id=0):
        if self.open is not None:
            raise AssertionError("nested trace capture")
        trace_id = next(self._ids)
        if self.fail_begin_at is not None and trace_id >= self.fail_begin_at:
            raise RuntimeError("injected begin failure")
        self.open = trace_id
        self.events.append(("begin", trace_id, cq_id))
        return trace_id

    def end_trace_capture(self, mesh, trace_id, cq_id=0):
        assert self.open == trace_id, (self.open, trace_id)
        self.open = None
        self.events.append(("end", trace_id, cq_id))

    def release_trace(self, mesh, trace_id):
        self.events.append(("release", trace_id))

    def _ttnn_execute_trace(self, mesh, trace_id, cq_id=0, blocking=True):
        assert blocking is False
        self.events.append(("execute", trace_id))

    def execute_trace(self, mesh, trace_id, cq_id=0, blocking=True):
        self.events.append(("execute_trace", trace_id, cq_id, blocking))

    def record_event(self, mesh, cq_id=0):
        self.events.append(("record", cq_id))
        return ("event", cq_id)

    def wait_for_event(self, cq_id, event):
        self.events.append(("wait", cq_id, event))


@pytest.fixture
def fake_ttnn(monkeypatch):
    fake = FakeTraceTTNN()
    for name in ("begin_trace_capture", "end_trace_capture", "release_trace", "_ttnn_execute_trace", "execute_trace",
                 "record_event", "wait_for_event"):
        monkeypatch.setattr(SG.ttnn, name, getattr(fake, name), raising=False)
    monkeypatch.setattr(SG.ttnn._ttnn.reports, "get_buffer_pages", fake._ttnn.reports.get_buffer_pages)
    return fake


def in_l1(address, cores, pages=1, kind=SG.ttnn.BufferType.L1):
    """the pages of a tensor, as ttnn's report gives them"""
    return [SimpleNamespace(address=address, core_x=x, core_y=y, page_size=4096, buffer_type=kind) for x, y in cores for _ in range(pages)]


class FakePort:
    """The cut port (tt/cache_path.CachePath's read / compute / write), logged to the fake's events."""

    def __init__(self, events, compute=None):
        self.events, self._compute = events, compute

    def read(self, cut, cq_id):
        self.events.append(("read", cut.layer, cq_id))
        return torch.full((4,), cut.layer, dtype=torch.int32)

    def compute(self, cut, host, replayer):
        self.events.append(("routed", cut.layer))
        return None if self._compute is None else self._compute(cut, host, replayer)

    def write(self, cut, routed, cq_id):
        self.events.append(("write", cut.layer, cq_id))


# -- recorder ---------------------------------------------------------------------------------------------------------


def test_recorder_cuts_and_pauses_lay_out_segments(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object())
    port = FakePort(fake_ttnn.events)
    with recorder.capture("decode") as trace:
        recorder.expert_cut(port, 6, 1)
        recorder.pause("head")
        recorder.expert_cut(port, 9, 3)
        recorder.expert_cut(port, 10, 3)
    assert trace.trace_ids == [100, 101, 102, 103, 104]
    assert [cut.kind for cut in trace.cuts] == [SG.EXPERT, SG.PAUSE, SG.EXPERT, SG.EXPERT]
    assert trace.pause_cursors() == (2,) and trace.layers() == (6, 9, 10) and trace.expert_cuts == 3
    cut = trace.cuts[2]
    assert (cut.layer, cut.rows, cut.port) == (9, 3, port)
    kinds = [event[0] for event in fake_ttnn.events]  # strictly alternating begin / end, one open capture at a time
    assert kinds == ["begin", "end"] * 5 and all(event[2] == 0 for event in fake_ttnn.events)
    assert not recorder.capturing
    trace.release(object())
    assert [e for e in fake_ttnn.events if e[0] == "release"] == [("release", t) for t in range(100, 105)]
    trace.release(object())  # idempotent
    assert len([e for e in fake_ttnn.events if e[0] == "release"]) == 5
    assert trace.summary()["segments"] == 5 and not trace.overlapped


def test_recorder_failure_releases_every_captured_segment(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object())
    with pytest.raises(RuntimeError, match="body failed"):
        with recorder.capture("decode"):
            recorder.expert_cut(FakePort(fake_ttnn.events), 3, 1)
            raise RuntimeError("body failed")
    events = fake_ttnn.events
    assert ("end", 101, 0) in events and ("release", 101) in events  # the open segment ended and released
    assert ("release", 100) in events
    assert fake_ttnn.open is None and not recorder.capturing


def test_recorder_failure_at_a_cut_begin_releases_the_captured_segments(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object())
    fake_ttnn.fail_begin_at = 101
    with pytest.raises(RuntimeError, match="injected"):
        with recorder.capture("decode"):
            recorder.expert_cut(FakePort(fake_ttnn.events), 3, 1)
    assert ("release", 100) in fake_ttnn.events and fake_ttnn.open is None and not recorder.capturing


def test_recorder_refuses_cuts_outside_a_capture_and_nested_captures(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object())
    with pytest.raises(SG.SegmentError, match="outside"):
        recorder.pause("head")
    with pytest.raises(SG.SegmentError, match="outside"):
        recorder.expert_cut(FakePort([]), 1, 1)
    with pytest.raises(SG.SegmentError, match="inside"):
        with recorder.capture("outer"):
            with recorder.capture("inner"):
                pass
    with pytest.raises(ValueError, match="kind"):
        SG.SegmentCut("host-routed", "x")


def test_cut_observer_sees_every_cut_before_its_segment_ends(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object(), overlap=True)
    seen = []
    recorder.cut_observer = lambda cut: seen.append((cut.kind, cut.layer, fake_ttnn.open))
    with recorder.capture("decode"):
        recorder.expert_cut(FakePort([]), 7, 1)
        recorder.resume_cut(7, 1)
    assert seen == [(SG.EXPERT, 7, 100), (SG.RESUME, 7, 101)]


def test_validate_refuses_a_released_or_malformed_trace() -> None:
    trace = SG.SegmentedTrace("t", trace_ids=[1, 2], cuts=[])
    with pytest.raises(SG.SegmentError, match="2 segments for 0 cuts"):
        trace.validate()
    trace = SG.SegmentedTrace("t", trace_ids=[1], released=True)
    with pytest.raises(SG.SegmentError, match="released"):
        trace.validate()


# -- replayer ---------------------------------------------------------------------------------------------------------


def test_replayer_services_cuts_between_segments_and_returns_at_pauses(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object())
    port = FakePort(fake_ttnn.events)
    with recorder.capture("decode") as trace:
        recorder.pause("head")
        for layer in (6, 9):
            recorder.expert_cut(port, layer, 1)
    fake_ttnn.events.clear()
    replayer = SG.SegmentReplayer(object())
    assert replayer.run(trace) == trace.pause_cursors()[0] == 1
    assert fake_ttnn.events == [("execute", 100)]
    fake_ttnn.events.clear()
    assert replayer.run(trace, 1) == trace.segments == 4
    assert fake_ttnn.events == [
        ("execute", 101), ("read", 6, 0), ("routed", 6), ("write", 6, 0),
        ("execute", 102), ("read", 9, 0), ("routed", 9), ("write", 9, 0),
        ("execute", 103),
    ]
    counters = replayer.counters
    assert (counters.runs, counters.segments, counters.cuts) == (2, 4, 2)
    assert counters.per(2)["cuts"] == 1.0 and counters.snapshot()["segments"] == 4
    counters.reset()
    assert counters.snapshot()["cuts"] == 0
    with pytest.raises(SG.SegmentError, match="cursor"):
        replayer.run(trace, 4)
    with pytest.raises(SG.SegmentError, match="captured on cq"):
        SG.SegmentReplayer(object(), cq_id=1).run(trace)
    trace.release(object())
    with pytest.raises(SG.SegmentError, match="released"):
        replayer.run(trace)


@pytest.mark.parametrize("read_cq", [1, 0])
def test_overlapped_replay_reads_behind_an_event_while_the_window_runs(fake_ttnn, read_cq) -> None:
    """Overlapped captures cut each cached layer twice; the replayer enqueues the window (cached experts + shared
    expert) before the read (on cq 1 behind an event of the segment before the cut) and writes behind it."""

    recorder = SG.SegmentRecorder(mesh_device=object(), overlap=True)
    port = FakePort(fake_ttnn.events)
    with recorder.capture("decode") as trace:
        recorder.pause("head")
        recorder.expert_cut(port, 6, 3)
        recorder.resume_cut(6, 3)
    assert [cut.kind for cut in trace.cuts] == [SG.PAUSE, SG.EXPERT, SG.RESUME]
    assert trace.overlapped and trace.segments == 4
    fake_ttnn.events.clear()
    replayer = SG.SegmentReplayer(object(), read_cq_id=read_cq)
    assert replayer.run(trace) == 1
    assert replayer.run(trace, 1) == 4
    if read_cq == 1:
        between = [("record", 0), ("execute", 102), ("wait", 1, ("event", 0)), ("read", 6, 1)]
    else:  # one queue: no event, the read waits for the window too
        between = [("execute", 102), ("read", 6, 0)]
    assert fake_ttnn.events == [("execute", 100), ("execute", 101), *between, ("routed", 6), ("write", 6, 0),
                                ("execute", 103)]
    # without overlap the recorder ignores resume: one cut per layer
    plain = SG.SegmentRecorder(mesh_device=object())
    with plain.capture("plain") as flat:
        plain.expert_cut(port, 6, 3)
        plain.resume_cut(6, 3)
    assert [cut.kind for cut in flat.cuts] == [SG.EXPERT] and not flat.overlapped


def test_replayer_refuses_a_resume_without_its_read(fake_ttnn) -> None:
    trace = SG.SegmentedTrace("bad", trace_ids=[1, 2], cuts=[SG.SegmentCut(SG.RESUME, "r", layer=1, rows=1)])
    with pytest.raises(SG.SegmentError, match="without its read"):
        SG.SegmentReplayer(object()).run(trace)


def test_replayer_runs_deferred_cut_bookkeeping_after_the_next_enqueue(fake_ttnn) -> None:
    """D43: a cut's ``defer``-ed bookkeeping runs right after the next segment is enqueued, before the next cut's read,
    and the last cut's before ``run`` returns."""

    events = fake_ttnn.events

    def compute(cut, host, replayer):
        replayer.defer(lambda: events.append(("bookkeeping", cut.layer, int(host[0]))))
        return None

    recorder = SG.SegmentRecorder(mesh_device=object())
    port = FakePort(events, compute)
    with recorder.capture("decode") as trace:
        for layer in (5, 6):
            recorder.expert_cut(port, layer, 1)
    events.clear()
    replayer = SG.SegmentReplayer(object())
    replayer.run(trace)
    t = trace.trace_ids
    order = [e[:2] for e in events if e[0] in ("execute", "read", "write", "bookkeeping")]
    assert order == [("execute", t[0]), ("read", 5), ("write", 5),
                     ("execute", t[1]), ("bookkeeping", 5), ("read", 6), ("write", 6),
                     ("execute", t[2]), ("bookkeeping", 6)]
    assert ("bookkeeping", 6, 6) in events and not replayer._deferred


def test_replayer_flushes_deferred_work_outside_a_replay(fake_ttnn) -> None:
    """D43: a cut serviced outside ``run`` (an eager cut) flushes its own deferred work before returning;
    ``flush_deferred`` runs work queued by work, in order."""

    replayer = SG.SegmentReplayer(object())
    log = []
    replayer.defer(lambda: (log.append(1), replayer.defer(lambda: log.append(3))))
    replayer.defer(lambda: log.append(2))
    replayer.flush_deferred()
    assert log == [1, 2, 3] and not replayer._deferred
    port = FakePort(fake_ttnn.events, lambda cut, host, rp: rp.defer(lambda: log.append("eager")))
    replayer.service(SG.SegmentCut(SG.EXPERT, "eager", layer=4, rows=1, port=port), read_cq_id=0)
    assert log[-1] == "eager" and not replayer._deferred


def test_pass_hooks_run_before_a_first_segment_and_tail_hooks_only_outside_a_replay(fake_ttnn) -> None:
    """M5 C2 / C6: pass hooks before a trace with expert cuts is replayed from segment 0 (not from a pause cursor, not
    for a trace without cuts); tail hooks at ``pass_tail`` outside a replay only."""

    recorder = SG.SegmentRecorder(mesh_device=object())
    port = FakePort(fake_ttnn.events)
    with recorder.capture("step") as trace:
        recorder.pause("head")
        recorder.expert_cut(port, 6, 1)
    with recorder.capture("commit") as plain:
        pass
    replayer = SG.SegmentReplayer(object())
    hooks, tails = [], []
    replayer.pass_hooks.append(lambda t: hooks.append((t.label, len(fake_ttnn.events))))
    replayer.tail_hooks.append(lambda: tails.append(replayer._depth))
    fake_ttnn.events.clear()
    replayer.run(trace)
    replayer.run(trace, 1)
    replayer.run(plain)
    assert hooks == [("step", 0)]
    replayer.pass_tail()
    assert tails == [0]
    replayer._depth = 1
    replayer.pass_tail()
    assert tails == [0]


# -- the tracer (the decoders' trace calls) ---------------------------------------------------------------------------


def test_plain_tracer_is_exactly_the_pre_n38_trace_calls(fake_ttnn) -> None:
    """Cache off: capture = begin / fn / end on cq 0, replay = execute_trace(cq 0, blocking False), release =
    release_trace: the decoders' calls before N38, nothing else."""

    tr = SG.Tracer(object())
    assert not tr.segmented
    tid, out = tr.capture(lambda: (fake_ttnn.events.append(("body",)), "out")[1])
    tr.replay(tid)
    tr.release(tid)
    assert out == "out" and tr.segments(tid) == 1
    assert fake_ttnn.events == [("begin", 100, 0), ("body",), ("end", 100, 0), ("execute_trace", 100, 0, False),
                                ("release", 100)]


def test_segmented_tracer_captures_and_replays_every_segment(fake_ttnn) -> None:
    recorder = SG.SegmentRecorder(mesh_device=object(), overlap=True)
    replayer = SG.SegmentReplayer(object(), read_cq_id=1)
    tr = SG.Tracer(object(), recorder, replayer)
    port = FakePort(fake_ttnn.events)

    def body():
        for layer in (6, 7):
            recorder.expert_cut(port, layer, 3)
            recorder.resume_cut(layer, 3)
        return "pair"

    handle, out = tr.capture(body, label="step")
    assert out == "pair" and tr.segments(handle) == 5 and handle.layers() == (6, 7)
    fake_ttnn.events.clear()
    tr.replay(handle)
    assert [e for e in fake_ttnn.events if e[0] == "execute"] == [("execute", t) for t in handle.trace_ids]
    assert [e for e in fake_ttnn.events if e[0] == "read"] == [("read", 6, 1), ("read", 7, 1)]
    tr.release(handle)
    assert handle.released
    with pytest.raises(ValueError):
        SG.Tracer(object(), recorder, None)
    with recorder.capture("paused") as paused:
        recorder.pause("p")
    with pytest.raises(SG.SegmentError, match="pause"):
        tr.replay(paused)


def test_decoders_trace_through_the_model_tracer() -> None:
    """decode.py / lanes.py capture, replay and release only through segments.tracer(m) (no direct ttnn trace calls)."""
    import inspect

    from models.demos.blackhole.nc95.tt import decode, lanes

    for mod in (decode, lanes):
        src = inspect.getsource(mod)
        for call in ("begin_trace_capture", "end_trace_capture", "execute_trace", "release_trace("):
            assert f"ttnn.{call}" not in src, (mod.__name__, call)
        assert "SG.tracer(" in src
    m = SimpleNamespace(mesh=object())
    t = SG.tracer(m)
    assert SG.tracer(m) is t and not t.segmented


# -- the cached MoE call ----------------------------------------------------------------------------------------------


class _Log(list):
    def op(self, name, out=None):
        self.append(name)
        return out if out is not None else SimpleNamespace(name=name, shape=(1, 1, 3, 768))


PAIR = ["ds_shard", "linears:shard:down+gate:True:['plan(down)', 'plan(gate)']", "deallocate"]  # MoELayer._down_gate
SHARED = ["ds_shard", "shared:shard:sw1+sw2:16.0:['plan(sw1)', 'plan(sw2)']", "deallocate", "to_dram:sh:3072:True"]  # MoELayer._shared


def _moe_with_fakes(monkeypatch, log, tp=2, tiles=False):
    from models.demos.blackhole.nc95.tt import moe as MO

    T = 3
    x = SimpleNamespace(name="xs", shape=(1, 1, T, 3072))
    ops = SimpleNamespace(
        tp=tp, ck={"hifi4": "ck"},
        ds_shard=lambda x, *ws: log.op("ds_shard", "shard" if x.shape[-2] <= 32 else None), ds=SimpleNamespace(plan=lambda w: f"plan({w})"),
        linear=lambda x, w, dtype=None, ck=None, xs=None: log.op(f"linear:{w}", SimpleNamespace(name=w, shape=(1, 1, T, 768))),
        all_reduce=lambda x, parts=False: log.op(f"all_reduce:{x.name}:{parts}", SimpleNamespace(name=f"ar({x.name})", shape=(1, 1, T, 768))),
        linear_ar=lambda x, w, parts=False: log.op(f"linear_ar:{w}:{parts}", SimpleNamespace(name=w, shape=(1, 1, T, 768))),
        ds_cfg=lambda w, T: f"cfg({w})",
        ds_out=lambda x, w: x,
    )
    moe = MO.MoELayer.__new__(MO.MoELayer)
    moe.ops, moe.k, moe.scale = ops, 10, 3.16
    moe.gate, moe.down, moe.up, moe.sw1, moe.sw2 = "gate", "down", "up", "sw1", "sw2"
    moe.bias_rep, moe.lnorm_rep = "bias", "lnorm"
    moe.d = SimpleNamespace(relu2_clamp=16.0, n_experts=512, dim=3072)
    monkeypatch.setattr(MO.linears, "run", lambda x, ws, plans, dtypes: log.op(f"linears:{x}:{'+'.join(ws)}:{dtypes == [MO.ttnn.bfloat16, MO.ttnn.float32]}:{plans}", [
        SimpleNamespace(name=w, shape=(1, 1, T, 768)) for w in ws]))
    monkeypatch.setattr(MO.moe_route, "run", lambda logits, b, k, scale, remap=None: (
        log.op(f"route:{logits.name}:remap={remap}"), "ids", "w")[1:])
    moe.experts_slots = lambda lat, ids, w, rows=False, weights=None: log.op(
        f"experts:{lat.name}:rows={rows}" + ("" if weights is None else f":weights={weights}"),
        SimpleNamespace(name="acc", shape=(tp if rows and not tiles else 1, 1, T, 768), rows=rows and not tiles))
    monkeypatch.setattr(MO.ar_rows, "is_rows", lambda t: getattr(t, "rows", False))
    monkeypatch.setattr(MO.ttnn, "deallocate", lambda t: log.op("deallocate"))
    monkeypatch.setattr(MO.ttnn, "add", lambda a, b: log.op(f"add:{a.name}+{b}", SimpleNamespace(name="acc+h", shape=a.shape)))
    monkeypatch.setattr(MO.shared_expert, "run", lambda x, ws, plans, clamp: log.op(f"shared:{x}:{'+'.join(ws)}:{clamp}:{plans}", SimpleNamespace(name="sh", shape=(1, 1, T, 3072))))
    monkeypatch.setattr(MO.dsmm, "to_dram", lambda y, n, rows=False: log.op(f"to_dram:{y.name}:{n}:{rows}", SimpleNamespace(name="sw2", shape=(1, 1, T, n))))
    from models.demos.blackhole.nc95.tt.fused import resid

    monkeypatch.setattr(resid, "norm", lambda acc, w, shard=None, extra=None: log.op(f"norm:{acc.name}:{shard}" + (f":+{extra}" if extra else ""),
                                                                         SimpleNamespace(name="n", shape=acc.shape)))
    monkeypatch.setattr(resid, "ZParts", lambda pg, routed, s: ("zparts", pg.name, routed.name))
    cache = SimpleNamespace(
        remap=lambda m, T, lat: f"remap({lat.name})",
        cut=lambda m, T: log.op(f"cut:{T}"),
        resume=lambda m, T: log.op(f"resume:{T}"),
        host_lat=lambda T, acc: f"host_lat({acc.name},rows={acc.rows})",
        weights=lambda m: None,
    )
    moe.cache, moe.cache_row, moe.cache_layer = cache, 0, 6
    return moe, x


@pytest.mark.parametrize("shared_first", [True, False])
def test_cached_moe_call_cuts_after_the_route_and_the_latent_norm_adds_host_lat(monkeypatch,
                                                                                         shared_first) -> None:
    """The window: the shared expert and its gather first, then the cached experts (q38fn M5 C1 order: the experts
    op's launch is dispatched while the shared expert runs); CACHED_SHARED_FIRST=0 keeps the S4 order for the A/B."""
    from models.demos.blackhole.nc95.tt import moe as MO

    log = _Log()
    moe, x = _moe_with_fakes(monkeypatch, log)
    monkeypatch.setattr(MO, "CACHED_SHARED_FIRST", shared_first)
    out = moe(x, SimpleNamespace(name="xf", shape=(1, 1, 3, 3072)), parts=True)
    shared = [*SHARED, "all_reduce:sw2:True"]
    experts = ["experts:down:rows=True"]
    assert log == [
        *PAIR, "route:gate:remap=remap(down)",
        "cut:3",                                                    # expert cut: the record is written
        *(shared + experts if shared_first else experts + shared),  # window
        "resume:3",                                                 # resume cut: host_lat written
        "norm:acc:cfg(up):+host_lat(acc,rows=True)", "linear:up",   # the norm adds it
    ]
    assert out == ("zparts", "ar(sw2)", "up")


def test_cached_window_order_default_is_shared_first() -> None:
    import importlib
    import os

    from models.demos.blackhole.nc95.tt import moe as MO

    if "NC95_EXPERT_CACHE_SHARED_FIRST" not in os.environ:
        assert MO.CACHED_SHARED_FIRST is True
    src = importlib.import_module("inspect").getsource(MO)
    assert 'os.environ.get("NC95_EXPERT_CACHE_SHARED_FIRST", "1") != "0"' in src


@pytest.mark.parametrize("rows,parts_dim", [(False, 1), (True, 2), (True, 1), (False, 2)])
def test_cache_path_host_lat_matches_the_experts_output_layout(monkeypatch, rows, parts_dim) -> None:
    """host_lat is handed out only in the experts output's own form: TILE (this card's part) or the rows form, N49's
    gathered parts [tp, 1, T, L]; a buffer of another form is an assertion, not a broadcast add. Rows of one card, or
    gathered tiles, are neither."""
    from models.demos.blackhole.nc95.tt import cache_path as CP
    from models.demos.blackhole.nc95.tt.fused import ar_rows

    monkeypatch.setattr(ar_rows, "is_rows", lambda t: t.rows)
    path = object.__new__(CP.CachePath)
    acc = SimpleNamespace(rows=rows, shape=(parts_dim, 1, 3, 768))
    for b_rows in (False, True):
        path.buffers = lambda T, b=SimpleNamespace(rows=b_rows, host_lat="h"): b
        if b_rows == rows and rows == (parts_dim > 1):
            assert path.host_lat(3, acc) == "h"
        else:
            with pytest.raises(AssertionError):
                path.host_lat(3, acc)


@pytest.mark.parametrize("T", list(range(1, 17)))
def test_rows_form_matches_the_form_experts_slots_hands_back(monkeypatch, T) -> None:
    """cache_path.rows_form says what MoELayer.experts_slots really returns for a cached call that asks
    for rows at TP2: experts_idx's one program (row-major live rows, gathered) up to
    experts_idx.MAX_ROWS (12 with N54 S3b; 3-4 lanes x 3 verify rows = 9 or 12), TILE pieces at 13..16 rows. A
    disagreement would fail host_lat's layout assert mid-reply."""
    from models.demos.blackhole.nc95.tt import cache_path as CP
    from models.demos.blackhole.nc95.tt import moe as MOE
    from models.demos.blackhole.nc95.tt.fused import experts_idx

    assert experts_idx.MAX_ROWS == 12
    for flag in ("AR_FOLD", "SMALL_FUSED"):
        monkeypatch.setattr(MOE, flag, True)
    tile = SimpleNamespace(rows=False, gathered=False)
    monkeypatch.setattr(experts_idx, "run", lambda *a, rows_out=False, gather=False, **kw: SimpleNamespace(
        rows=rows_out, gathered=gather))
    monkeypatch.setattr(ttnn, "slice", lambda t, *a: t, raising=False)
    monkeypatch.setattr(ttnn, "concat", lambda ts, dim: tile, raising=False)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None, raising=False)
    layer = MOE.MoELayer.__new__(MOE.MoELayer)
    layer.ops, layer.k = SimpleNamespace(tp=2), 10
    layer.w1 = layer.w2 = None
    layer.d = SimpleNamespace(expert_hidden=1856, latent=768, relu2_clamp=None)
    lat = SimpleNamespace(shape=(1, 1, T, 768))
    out = layer.experts_slots(lat, None, None, rows=True, weights=("w1", "w2"))
    assert (out.rows, out.gathered) == (CP.rows_form(2, T),) * 2
    assert CP.rows_form(2, T) == (T <= 12)


def test_cached_moe_call_reads_the_slot_weights_of_the_cache(monkeypatch) -> None:
    """With the cache manager (S3), experts_idx reads the layer's K-slot pair instead of its resident weights."""
    log = _Log()
    moe, x = _moe_with_fakes(monkeypatch, log)
    moe.cache.weights = lambda m: ("slot_w1", "slot_w2")
    moe(x, SimpleNamespace(name="xf", shape=(1, 1, 3, 3072)), parts=True)
    assert "experts:down:rows=True:weights=('slot_w1', 'slot_w2')" in log


def test_resident_moe_call_order(monkeypatch) -> None:
    """cache None: down and gate in one program, the route on the logits, experts, latent all-reduce, norm, up, then the shared expert and its
    all-reduce in the residual write."""
    log = _Log()
    moe, x = _moe_with_fakes(monkeypatch, log)
    moe.cache = None
    moe.route_slots = lambda logits: (log.op(f"route_slots:{logits.name}"), "ids", "w")[1:]
    out = moe(x, SimpleNamespace(name="xf", shape=(1, 1, 3, 3072)), parts=True)
    assert log == [*PAIR, "route_slots:gate", "experts:down:rows=True",
                   "all_reduce:acc:True", "norm:ar(acc):cfg(up)", "linear:up", *SHARED, "all_reduce:sw2:True"]
    assert out == ("zparts", "ar(sw2)", "up")


@pytest.mark.parametrize("rows,divided,calls", [
    (3, True, [*PAIR, "route:gate"]),
    (3, False, ["ds_shard", "linear:down", "linear:gate", "route:gate"]),  # weights that aren't DRAM-sharded
    (32, True, [*PAIR, "route:gate"]),
    (33, True, ["linear:gate", "route:gate", "linear:down"]),  # a prompt: lat only after the route
    (8192, True, ["linear:gate", "route:gate", "linear:down"])])
def test_moe_down_and_gate_are_one_program_up_to_32_rows(monkeypatch, rows, divided, calls) -> None:
    log = _Log()
    moe, _ = _moe_with_fakes(monkeypatch, log)
    if not divided:
        monkeypatch.setattr(moe.ops, "ds_shard", lambda x, *ws: (log.op("ds_shard"), None)[1])
    moe.cache, moe.streamed = None, False
    moe.route = moe.route_slots = lambda logits: (log.op(f"route:{logits.name}"), "routing", "idx")[1:]
    moe.experts_slots = moe.experts_grouped = lambda lat, *a, **kw: log.op(f"experts:{lat.name}")
    moe._tail = lambda acc, xf, parts: "out"
    assert moe(SimpleNamespace(name="xs", shape=(1, 1, rows, 3072)), None) == "out"
    assert log[:-1] == [*calls, "experts:down"]


# -- the cache path's host parts --------------------------------------------------------------------------------------


def test_record_words_and_unpack_roundtrip() -> None:
    from models.demos.blackhole.nc95.tt.fused import moe_route

    for T in (1, 2, 3, 6, 16):
        S, L = T * 10, 768
        n = moe_route.record_words(T, 10, L)
        assert n % 8 == 0 and n >= 2 * S + T * L // 2 and n - (2 * S + T * L // 2) < 8
        g = torch.Generator().manual_seed(T)
        ids = torch.randint(0, 512, (T, 10), generator=g)
        ws = torch.rand(T, 10, generator=g)
        lat = torch.randn(T, L, generator=g).to(torch.bfloat16)
        words = torch.zeros(n, dtype=torch.int32)
        words[:S] = ids.reshape(-1).int()
        words[S : 2 * S] = ws.reshape(-1).view(torch.int32)
        words[2 * S : 2 * S + T * L // 2] = lat.reshape(-1).view(torch.int32)
        gi, gw, gl = moe_route.unpack_record(words, T, 10, L)
        assert torch.equal(gi, ids) and torch.equal(gw, ws) and torch.equal(gl.view(torch.int16), lat.view(torch.int16))


def test_probe_table_rows_reproduce_the_default_route_ids() -> None:
    """The probe's table maps every expert to its own number, so the remap build's ids and weights are the default build's."""
    cfg = EC.config_from_env({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_PROBE": "1"})
    table = EC.policy_from_config(cfg).table()
    assert table.shape == (1, 14, 512)  # one for all cards; the default configuration's cached layers (K128: 14)
    assert EC.config_from_env({"NC95_EXPERT_CACHE": "85", "NC95_EXPERT_CACHE_PROBE": "1"}).cached == \
        EC.config_from_env({"NC95_EXPERT_CACHE": "85"}).cached  # a probe cuts the probed K's layers
    ids = np.arange(512)
    r, w = EC.remap_reference(table[:, 3], 0, ids, np.ones(512))
    assert np.array_equal(r, ids) and np.array_equal(w, np.ones(512, np.float32))


def test_eager_cut_is_serviced_at_once_and_a_captured_cut_splits(fake_ttnn, monkeypatch) -> None:
    from models.demos.blackhole.nc95.tt import cache_path as CP

    path = CP.CachePath.__new__(CP.CachePath)
    path.recorder = SG.SegmentRecorder(object(), overlap=True)
    path.replayer = SG.SegmentReplayer(object(), read_cq_id=1)
    path.eager_cuts, path._last, path._eager_open = 0, 9, True
    log = fake_ttnn.events
    monkeypatch.setattr(path, "read", lambda cut, cq: (log.append(("read", cut.layer, cq)), torch.zeros(1))[1], raising=False)
    monkeypatch.setattr(path, "compute", lambda cut, host, rp: log.append(("routed", cut.layer)), raising=False)
    monkeypatch.setattr(path, "write", lambda cut, routed, cq: log.append(("write", cut.layer, cq)), raising=False)
    moe = SimpleNamespace(cache_layer=9)
    path.cut(moe, 1)
    path.resume(moe, 1)  # eager: nothing
    assert log == [("read", 9, 0), ("routed", 9), ("write", 9, 0)] and path.eager_cuts == 1
    assert not path._eager_open  # the last cached layer's eager cut ends the eager pass
    log.clear()
    with path.recorder.capture("step") as trace:
        path.cut(moe, 3)
        path.resume(moe, 3)
    # the route sends the record itself: one cut for both, where the window ends
    assert [(c.kind, c.sent) for c in trace.cuts] == [(SG.EXPERT, True)] and trace.cuts[0].port is path
    assert not any(e[0] in ("read", "write") for e in log)


def test_cache_path_never_allocates_buffers_on_first_use(fake_ttnn) -> None:
    """Every row count's buffers exist from the open (coordinator 12-25: nothing persistent on first use): an unknown
    row count fails, inside a capture or not."""
    from models.demos.blackhole.nc95.tt import cache_path as CP

    path = CP.CachePath.__new__(CP.CachePath)
    path.recorder = SG.SegmentRecorder(object())
    path.rows = {1: "buffers"}
    assert path.buffers(1) == "buffers"
    with pytest.raises(SG.SegmentError, match="allocated at open"):
        path.buffers(5)
    with path.recorder.capture("step"):
        assert path.buffers(1) == "buffers"
        with pytest.raises(SG.SegmentError, match="allocated at open"):
            path.buffers(5)
    assert CP.ROW_COUNTS == tuple(range(1, 17)) and set(CP.decode_rows(4)) <= set(CP.ROW_COUNTS)


def test_cache_path_opens_the_cpu_moe_on_the_banked_images(monkeypatch) -> None:
    """S4 (replaces S3's "no CPU yet" refusal): the cache opens one ``Nc95CpuMoE`` over the banked host images, keyed by
    the cached ordinal and resolved to the layer's image name; NC95_EXPERT_CACHE_CPU_THREADS sets its workers."""
    from models.demos.blackhole.nc95.cpu import moe as cpu_moe
    from models.demos.blackhole.nc95.tt import cache_path as CP

    seen = {}

    class Fake:
        def __init__(self, root, layers, threads=None, resolver=None, banked=False, **kw):
            seen.update(root=root, layers=list(layers), threads=threads, names=[resolver(l) for l in layers],
                        banked=banked)

    monkeypatch.setattr(cpu_moe, "Nc95CpuMoE", Fake)
    monkeypatch.setenv(CP.CPU_THREADS_ENV, "20")
    CP.open_cpu("/imgs", {14: "L39.moe", 9: "L25.moe"})
    assert seen == {"root": "/imgs", "layers": [9, 14], "threads": 20, "names": ["L25", "L39"], "banked": True}
    monkeypatch.delenv(CP.CPU_THREADS_ENV)
    CP.open_cpu("/imgs", {9: "L25.moe"})
    assert seen["threads"] is None


def test_mesh_opens_two_queues_only_with_the_cache_on(monkeypatch) -> None:
    from models.demos.blackhole.nc95.tt import runtime as R

    for name in (EC.CACHE_ENV, EC.PROBE_ENV):
        monkeypatch.delenv(name, raising=False)
    assert R.command_queues() == 1
    monkeypatch.setenv(EC.CACHE_ENV, "off")
    assert R.command_queues() == 1
    monkeypatch.setenv(EC.CACHE_ENV, "on")
    assert R.command_queues() == 2
    # the open call: no num_command_queues argument with one queue (the pre-N38 call, N41's ring keyword included)
    calls = []
    monkeypatch.setenv("TT_METAL_SIMULATOR", "x")
    monkeypatch.setattr(R, "require_kernel_root", lambda: None)
    monkeypatch.setattr(R, "set_tp", lambda tp: None)
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts

    monkeypatch.setattr(contracts, "TP_SIZE", 2)
    monkeypatch.setattr(ttnn, "set_fabric_config", lambda *a, **k: None)
    monkeypatch.setattr(ttnn, "open_mesh_device", lambda **kw: (calls.append(kw), SimpleNamespace(enable_program_cache=lambda: None))[1])
    for cqs, extra in ((1, {}), (2, {"num_command_queues": 2})):
        calls.clear()
        mesh = R.open_mesh(2, cqs=cqs)
        base = {"mesh_shape", "l1_small_size", "trace_region_size", *R.mesh_open_l1_params()}  # N41's ring keyword
        assert set(calls[0]) == base | set(extra) and mesh.nc95_cqs == cqs


@pytest.mark.parametrize("on", [True, False])
def test_cut_trace_records_each_overlapped_cut_in_order_and_costs_nothing_when_off(fake_ttnn, on) -> None:
    """N38 cut trace (q38fn CUT_TRACE_FIELDS + pairs): one record per overlapped expert cut with every timestamp in
    host order (segment, window, read, kernel, routed, image, write, next segment) and the port's kernel / pairs marks;
    off (None): no records and no clock reads beyond the counters'."""
    recorder = SG.SegmentRecorder(mesh_device=object(), overlap=True)
    port = FakePort(fake_ttnn.events)
    with recorder.capture("decode") as trace:
        for layer in (14, 15):
            recorder.expert_cut(port, layer, 3)
            recorder.resume_cut(layer, 3)
    ticks = itertools.count(1000, 10)
    clock_calls = []

    def clock():
        clock_calls.append(1)
        return next(ticks)

    replayer = SG.SegmentReplayer(object(), read_cq_id=1, clock_ns=clock)
    port.trace_marks = (1, 2, 4)
    port.trace_image_ns = 0
    replayer.cut_trace = [] if on else None
    assert replayer.run(trace) == trace.segments
    assert len(clock_calls) == 2 * trace.segments + 4 * 2  # the counters' reads only (enqueue 2, service 4), on or off
    if not on:
        assert replayer.cut_trace is None and replayer._trace_cut is None and replayer._trace_pending is None
        return
    recs = replayer.cut_trace
    assert [r[:2] for r in recs] == [[14, 3], [15, 3]]
    F = {n: i for i, n in enumerate(SG.CUT_TRACE_FIELDS)}
    assert SG.CUT_TRACE_FIELDS[:12] == ("layer", "rows", "segment_enqueued", "shared_enqueued", "read_issued",
                                        "read_done", "kernel_start", "kernel_end", "routed_done", "image_done",
                                        "write_done", "next_enqueued")
    for r in recs:
        order = [r[F[n]] for n in ("segment_enqueued", "shared_enqueued", "read_issued", "read_done", "routed_done",
                                   "image_done", "write_done", "next_enqueued")]
        assert all(v > 0 for v in order) and order == sorted(order), r
        assert (r[F["kernel_start"]], r[F["kernel_end"]], r[F["pairs"]]) == (1, 2, 4)
    s = SG.cut_trace_summary(recs)
    assert s["3_miss"]["cuts"] == 2 and "read" in s["3_miss"] and "handoff" in s["3_miss"]


# -- N38 A: the cached layer's route before the mixer -----------------------------------------------------------------


def test_pre_post_order_puts_the_route_before_the_mixer_and_the_shared_expert_after_the_resume(monkeypatch) -> None:
    """pre: down, gate, the remapped route, the expert cut; post: the cached experts (the window's end), the resume
    cut, the shared expert and its gather, the latent norm, which adds host_lat, and up; the combine as _call_cached's. So the norm is the only program that reads host_lat, and nothing before the resume cut does."""
    log = _Log()
    moe, x = _moe_with_fakes(monkeypatch, log)
    pre = moe.pre(x)
    assert log == [*PAIR, "route:gate:remap=remap(down)",
                   "cut:3"]
    log.clear()
    out = moe.post(SimpleNamespace(name="xf", shape=(1, 1, 3, 3072)), pre, parts=True)
    assert log == ["experts:down:rows=True", "resume:3", *SHARED, "all_reduce:sw2:True",
                   "norm:acc:cfg(up):+host_lat(acc,rows=True)", "linear:up"]
    assert out == ("zparts", "ar(sw2)", "up") and moe._pre is None


def test_tiles_get_host_lat_from_an_add_before_the_all_reduce(monkeypatch) -> None:
    """13 to 16 rows are TILE pieces, one card's part: the norm can't add host_lat to it"""
    log = _Log()
    moe, x = _moe_with_fakes(monkeypatch, log, tiles=True)
    pre = moe.pre(x)
    log.clear()
    moe.post(SimpleNamespace(name="xf", shape=(1, 1, 3, 3072)), pre, parts=True)
    assert log[1] == "resume:3" and log[-4:] == ["add:acc+host_lat(acc,rows=False)", "all_reduce:acc+h:True", "norm:ar(acc+h):cfg(up)", "linear:up"]


def test_pre_without_post_is_refused(monkeypatch) -> None:
    log = _Log()
    moe, x = _moe_with_fakes(monkeypatch, log)
    xf = SimpleNamespace(name="xf", shape=(1, 1, 3, 3072))
    pre = moe.pre(x)
    with pytest.raises(AssertionError, match="twice"):
        moe.pre(x)
    with pytest.raises(AssertionError, match="without its post"):
        moe(x, xf, parts=True)
    moe.abort_pre()
    with pytest.raises(AssertionError, match="without its pre"):
        moe.post(xf, pre, parts=True)
    moe(x, xf, parts=True)  # after the abort the layer runs as usual


class _FakeFfn:
    def __init__(self, log, cached=True):
        self.log, self.cached, self._pre = log, cached, None

    def cached_call(self, T):
        return self.cached

    def pre(self, xs):
        self.log.append("pre")
        self._pre = ("pre", xs)
        return self._pre

    def post(self, xf, pre, parts=False):
        assert pre is self._pre
        self._pre = None
        self.log.append("post")
        return SimpleNamespace(name="y_ffn")

    def abort_pre(self):
        self.log.append("abort")
        self._pre = None

    def __call__(self, xs, xf, parts=False, real=None, front=0):
        self.log.append("call")
        return SimpleNamespace(name="y_ffn")


def _fused_model(monkeypatch, log, ffn, mixer=None):
    from models.demos.blackhole.nc95.tt import model as MD
    from models.demos.blackhole.nc95.tt import moe as MO

    m = MD.NC95Device.__new__(MD.NC95Device)
    m.masks = None
    m.ops = SimpleNamespace()
    m.layers = {14: {"kind": "dsa", "ffn": "moe", "ffn_mod": ffn, "conn_a_h": {"ret": 0, "write": 0},
                     "conn_f_h": {"read": 0, "ret": 0, "write": 0}, "ffn_norm_r": None,
                     "mixer": mixer or (lambda xm, ls, pos, masks, parts=False: (log.append("mixer"),
                                                                                    SimpleNamespace(name="y"))[1])}}
    monkeypatch.setattr(MD.NC95Device, "_ds_sh", lambda self, xcfg, bi: None)
    monkeypatch.setattr(MD.NC95Device, "_reads_of", lambda self, bi: [])
    monkeypatch.setattr(MD.NC95Device, "_ds_att", lambda self, outs: outs)
    monkeypatch.setattr(MD.resid, "run", lambda S, **kw: (log.append("write"), (S, [SimpleNamespace(name="xf")]))[1])
    monkeypatch.setattr(MO, "CACHED_PRE_MIXER", True)
    xs = SimpleNamespace(name="xs", shape=(1, 1, 3, 3072))
    st = {"layers": {14: {}}}
    return m, xs, st


def test_fused_block_runs_pre_before_the_mixer_and_post_after_its_write(monkeypatch) -> None:
    log = []
    m, xs, st = _fused_model(monkeypatch, log, _FakeFfn(log))
    m._fused_block(14, "S", ["xm", xs], st, 5, None)
    assert log == ["pre", "mixer", "write", "post", "write"]


@pytest.mark.parametrize("case", ["resident", "switch_off", "trace_dict"])
def test_fused_block_keeps_todays_order_outside_the_cached_pre_mixer_path(monkeypatch, case) -> None:
    from models.demos.blackhole.nc95.tt import moe as MO

    log = []
    ffn = _FakeFfn(log, cached=case != "resident")
    m, xs, st = _fused_model(monkeypatch, log, ffn)
    if case == "switch_off":
        monkeypatch.setattr(MO, "CACHED_PRE_MIXER", False)
    m._fused_block(14, "S", ["xm", xs], st, 5, None, trace={} if case == "trace_dict" else None)
    assert log == ["mixer", "write", "call", "write"]


def test_fused_block_aborts_the_pre_when_the_mixer_raises(monkeypatch) -> None:
    log = []
    ffn = _FakeFfn(log)

    def bad(xm, ls, pos, masks, parts=False):
        raise RuntimeError("mixer failed")

    m, xs, st = _fused_model(monkeypatch, log, ffn, mixer=bad)
    with pytest.raises(RuntimeError, match="mixer failed"):
        m._fused_block(14, "S", ["xm", xs], st, 5, None)
    assert log == ["pre", "abort"] and ffn._pre is None


def test_fused_block_refuses_the_cached_pre_path_with_prefill_frees(monkeypatch) -> None:
    log = []
    m, xs, st = _fused_model(monkeypatch, log, _FakeFfn(log))
    with pytest.raises(AssertionError, match="frees"):
        m._fused_block(14, "S", ["xm", xs], st, 5, None, free=True)
    assert log == []


# _fused_block as it was before N38 A (db56e8f4), frozen: the reference the whole-model check below compares against
_FUSED_BLOCK_BEFORE_A = '''
def _fused_block_before_a(self, bi, S, outs, st, pos, nxt, trace=None, free=False, xcfg=None):
    def drop(*ts):
        if free:
            for t in ts:
                if isinstance(t, ttnn.Tensor):
                    ttnn.deallocate(t)

    def write(S, **kw):
        Sn, outs = resid.run(S, **kw)
        if free and Sn.buffer_address() != S.buffer_address():
            ttnn.deallocate(S)
        drop(kw.get("y"))
        return Sn, self._ds_att(outs)

    pp = RESID_FOLD and trace is None
    real = getattr(pos, "nreal", None)
    L = self.layers[bi]
    xm = outs[0]
    xs = outs[1] if L["ffn"] == "moe" else None
    ls = lane_layer(st, bi)
    if L["kind"] == "gdp":
        dev = not isinstance(pos, int)
        y = L["mixer"](xm, ls, verify=dev and _has_snap(ls) and _lane_rows(pos, xm) > 1, chunked=not dev, parts=pp,
                       real=real, front=getattr(pos, "front", 0))
    else:
        y = L["mixer"](xm, ls, pos, self.masks, parts=pp)
    drop(xm)
    if trace is not None:
        trace[(bi, "mixer")] = y
    cr = L["conn_a_h"]
    if L["ffn"] != "none":
        sh = self._ds_sh(xcfg, bi)
        S, (xf,) = write(S, y=y, ret=cr["ret"], wr=cr["write"], reads=[(L["conn_f_h"]["read"], L["ffn_norm_r"])],
                         shards=sh and sh[:1])
        y = L["ffn_mod"](xf, parts=pp) if L["ffn"] == "dense" else L["ffn_mod"](xs, xf, parts=pp, real=real)
        drop(xf, xs)
        if trace is not None:
            trace[(bi, "ffn")] = y
        cr = L["conn_f_h"]
    return write(S, y=y, ret=cr["ret"], wr=cr["write"], reads=self._reads_of(nxt), shards=self._ds_sh(xcfg, nxt))
'''


def _nm(v):
    """a recorded value by name (fakes are SimpleNamespaces with a name)"""
    if isinstance(v, SimpleNamespace):  # incl. _FakeS
        return getattr(v, "name", repr(v))
    if isinstance(v, (list, tuple)):
        return type(v)(_nm(x) for x in v)
    if isinstance(v, dict):
        return {k: _nm(x) for k, x in v.items()}
    return v


class _FakeS(SimpleNamespace):
    shape = (1, 1, 3, 3072)

    def buffer_address(self):
        return 0  # the write keeps S in place (no deallocate of a fake)


class _RecMoe:
    """a MoE layer recording its calls; cached: the layer is one of K128's 14 cached ordinals"""

    def __init__(self, log, bi, cached):
        self.log, self.bi, self.cached, self._pre = log, bi, cached, None

    def cached_call(self, T):
        return self.cached

    def pre(self, xs):
        self.log.append(("pre", _nm(xs)))
        self._pre = ("pre", xs)
        return self._pre

    def post(self, xf, pre, parts=False):
        assert pre is self._pre
        self._pre = None
        self.log.append(("ffn", "post", _nm(xf), parts))
        return SimpleNamespace(name=f"yf{self.bi}")

    def abort_pre(self):
        self.log.append(("abort",))
        self._pre = None

    def __call__(self, xs, xf, parts=False, real=None, front=0):
        self.log.append(("ffn", "moe", _nm(xs), _nm(xf), parts, real))
        return SimpleNamespace(name=f"yf{self.bi}")


def _whole_model(monkeypatch, log, cached_blocks):
    """every block of the real layer pattern (40: gdp/dsa x none/moe/dense), with recording fakes and the real
    per-block keys (a block without an ffn has no conn_f_h / ffn_norm_r, as NC95Device builds it)"""
    from models.demos.blackhole.nc95 import config as C
    from models.demos.blackhole.nc95.tt import model as MD

    blocks = C.load_dims().blocks
    m = MD.NC95Device.__new__(MD.NC95Device)
    m.masks = SimpleNamespace(name="masks")
    m.ops = SimpleNamespace(ds_attach=lambda *a: pytest.fail("no DS tuple outs here"))
    m.readout_h, m.final_norm_r = "readout", "final_norm"
    m.layers = {}
    for bi, b in enumerate(blocks):

        def gdp(xm, ls, verify=None, chunked=None, parts=None, real=None, front=None, bi=bi):
            log.append(("mixer", "gdp", _nm(xm), _nm(ls), verify, chunked, parts, real, front))
            return SimpleNamespace(name=f"ym{bi}")

        gdp.joined = lambda: None  # its first two linears stay programs of their own (the other case: test_joined)

        def dsa(xm, ls, pos, masks, parts=None, bi=bi):
            log.append(("mixer", "dsa", _nm(xm), _nm(ls), _nm(pos), _nm(masks), parts))
            return SimpleNamespace(name=f"ym{bi}")

        L = {"kind": b["mixer"], "ffn": b["ffn"], "mixer": gdp if b["mixer"] == "gdp" else dsa,
             "conn_a_h": {"read": f"a{bi}.read", "ret": f"a{bi}.ret", "write": f"a{bi}.write"},
             "attn_norm_r": f"attn_norm{bi}"}
        if b["ffn"] != "none":
            L["conn_f_h"] = {"read": f"f{bi}.read", "ret": f"f{bi}.ret", "write": f"f{bi}.write"}
            L["ffn_norm_r"] = f"ffn_norm{bi}"
        if b["ffn"] == "moe":
            L["ffn_mod"] = _RecMoe(log, bi, bi in cached_blocks)
            L["short_read_h"], L["short_norm_r"] = f"s{bi}.read", f"short_norm{bi}"
        elif b["ffn"] == "dense":

            def dense(xf, parts=None, bi=bi):
                log.append(("ffn", "dense", _nm(xf), parts))
                return SimpleNamespace(name=f"yf{bi}")

            L["ffn_mod"] = dense
        m.layers[bi] = L

    m._nw = 0

    def run(S, **kw):
        m._nw += 1  # the write's ordinal within one block run (reset by _run_block)
        log.append(("write", _nm(S), {k: _nm(v) for k, v in kw.items()}))
        return _FakeS(name=f"S{m._nw}"), [SimpleNamespace(name=f"r{m._nw}.{i}")
                                                   for i in range(len(kw["reads"]))]

    monkeypatch.setattr(MD.resid, "run", run)
    g = dict(vars(MD))
    exec(_FUSED_BLOCK_BEFORE_A, g)
    return m, blocks, g["_fused_block_before_a"]


def _cached_blocks_k128():
    from models.demos.blackhole.nc95 import config as C
    from models.demos.blackhole.nc95.tt import expert_cache as EC

    blocks = C.load_dims().blocks
    moe = [i for i, b in enumerate(blocks) if b["ffn"] == "moe"]
    res = set(EC.resident_for(128, 14))
    return {moe[o] for o in range(len(moe)) if o not in res}


def _run_block(m, fn, log, blocks, bi, trace, free, xcfg, pos):
    log.clear()
    m._nw = 0
    nxt = bi + 1 if bi + 1 < len(blocks) else None
    outs = [SimpleNamespace(name=f"xm{bi}")]
    if blocks[bi]["ffn"] == "moe":
        outs.append(SimpleNamespace(name=f"xs{bi}", shape=(1, 1, 3, 3072)))
    st = {"layers": {bi: SimpleNamespace(name=f"ls{bi}")}}
    tr = {} if trace else None
    ret = fn(m, bi, _FakeS(name="S0"), outs, st, pos, nxt, trace=tr, free=free, xcfg=xcfg)
    return list(log), _nm(ret), _nm(tr)


_WHOLE_ARMS = [dict(trace=False, free=False, xcfg=None), dict(trace=False, free=False, xcfg="X"),
               dict(trace=True, free=False, xcfg=None), dict(trace=False, free=True, xcfg="X")]


@pytest.mark.parametrize("on", [False, True])
def test_fused_block_matches_the_version_before_a_over_every_block_of_the_real_pattern(monkeypatch, on) -> None:
    """Every block of the 40 (the 8 without an ffn, the 4 dense, the 28 MoE): the switch off is the version before A
    call for call (mixer, writes with their ret / write / reads / shards, the ffn, the trace dict, the returned
    reads); the switch on differs only on K128's 14 cached MoE blocks in a decode call: pre before the mixer and post
    in place of the MoE call, every argument the same. A trace dict or prefill's frees keep the old order there."""
    from models.demos.blackhole.nc95.tt import model as MD
    from models.demos.blackhole.nc95.tt import moe as MO

    log = []
    cached = _cached_blocks_k128()
    assert len(cached) == 14
    m, blocks, before = _whole_model(monkeypatch, log, cached)
    assert len(blocks) == 40 and {b["ffn"] for b in blocks} == {"none", "moe", "dense"}
    monkeypatch.setattr(MO, "CACHED_PRE_MIXER", on)
    changed = set()
    for arm in _WHOLE_ARMS:
        for bi in range(len(blocks)):
            ref = _run_block(m, before, log, blocks, bi, pos=5, **arm)
            if on and arm["free"] and bi in cached:
                with pytest.raises(AssertionError, match="frees"):
                    _run_block(m, MD.NC95Device._fused_block, log, blocks, bi, pos=5, **arm)
                continue
            got = _run_block(m, MD.NC95Device._fused_block, log, blocks, bi, pos=5, **arm)
            if on and bi in cached and not arm["trace"]:
                changed.add(bi)
                rl, rr, rt = ref
                mixer, w1, call, w2 = rl
                assert call[:2] == ("ffn", "moe") and w1[0] == w2[0] == "write"
                exp = [("pre", call[2]), mixer, w1, ("ffn", "post", call[3], call[4]), w2]
                assert got == (exp, rr, rt), (bi, arm)
            else:
                assert got == ref, (bi, arm)
            assert m.layers[bi].get("ffn_mod") is None or getattr(m.layers[bi]["ffn_mod"], "_pre", None) is None
    assert changed == (cached if on else set())


def test_cached_call_is_the_call_paths_condition(monkeypatch) -> None:
    from models.demos.blackhole.nc95.tt import moe as MO

    log = _Log()
    moe, _ = _moe_with_fakes(monkeypatch, log)
    assert moe.cached_call(1) and moe.cached_call(16) and not moe.cached_call(17)
    moe.cache = None
    assert not moe.cached_call(1)
    import os

    # A is the default since job 3b; only "0" turns it off
    assert MO.CACHED_PRE_MIXER is (os.environ.get("NC95_EXPERT_CACHE_PRE_MIXER", "1") != "0")
    src = inspect.getsource(MO)
    assert 'os.environ.get("NC95_EXPERT_CACHE_PRE_MIXER", "1") != "0"' in src


def test_n38_open_log_splits_the_open_and_the_trace_region_per_key(monkeypatch) -> None:
    from models.demos.blackhole.nc95.tools import n38_open_log as OL
    from models.demos.blackhole.nc95.tt import runtime as RT

    monkeypatch.setattr(OL, "_T", {"stream_init_s": 30.0, "prepin_s": 12.5, "captures": [{"label": "x"}]})
    assert OL.open_split(100.0) == {"open_s": 100.0, "images_s": 17.5, "prepin_s": 12.5, "rest_s": 70.0,
                                    "streamed": True}
    monkeypatch.setattr(RT, "dram_view", lambda mesh: {"largest_free_gb": 1.5})
    d = SimpleNamespace(trace_mb={(2048, "s"): 10.0, 4096: 25.5}, capture_s={(2048, "s"): 1.234})
    got = OL.trace_log(d, None)
    assert got == {"keys": ["(2048, 's')", "4096"], "region_mb": [10.0, 25.5], "own_mb": [10.0, 15.5],
                   "capture_s": [1.23, 0.0], "dram": {"largest_free_gb": 1.5}, "captures": [{"label": "x"}]}
    monkeypatch.setattr(OL, "_T", {})
    assert OL.open_split(5.0)["streamed"] is False and OL.open_split(5.0)["rest_s"] == 5.0


# -- the wait for a step's result (ResultClock, Tracer.result) ---------------------------------------------------------


class _Time:
    """A clock that moves only by sleeping (a yield costs 1 us) and by the fake read."""

    def __init__(self):
        self.now, self.sleeps, self.yields = 1_000_000_000, [], 0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        if seconds == 0:
            self.yields += 1
            self.now += 1_000
        else:
            self.sleeps.append(seconds)
            self.now += int(seconds * 1e9) + 60_000  # a real sleep returns late

    def card(self, done_ns, log=None):
        """a blocking read of a result that is there at ``done_ns``"""

        def read():
            if log is not None:
                log.append(self.now)
            self.now = max(self.now, done_ns)
            return "record"

        return read


def test_result_clock_sleeps_then_stays_awake_until_shortly_before_the_result():
    t = _Time()
    c = SG.ResultClock(t.clock, t.sleep)
    waits = [4_400_000, 4_300_000, 4_500_000, 4_350_000]
    for w in waits:  # nothing is known yet: the plain blocking read
        t0 = t.now
        assert c.read("k", t0, t.card(t0 + w)) == "record"
    assert not t.sleeps and not t.yields and list(c.seen["k"]) == waits
    t0, entered = t.now, []
    t.now += 1_200_000  # host work under the trace's tail before the wait
    assert c.read("k", t0, t.card(t0 + 4_420_000, entered)) == "record"
    until = t0 + 4_300_000 - c.MARGIN_NS
    assert len(t.sleeps) == 1 and t0 + 1_200_000 + t.sleeps[0] * 1e9 == pytest.approx(until - c.LEAD_NS, abs=2)
    assert until <= entered[0] <= until + 1_000 and t.yields > 800  # awake for the last LEAD_NS, then the read
    assert c.seen["k"][-1] == 4_420_000  # what is remembered is the card's time, not the thread's
    c.read("other", t.now, t.card(t.now + 9_000_000))  # keys don't mix
    assert len(t.sleeps) == 1


def test_result_clock_follows_shorter_and_longer_waits_and_never_adds_up():
    t = _Time()
    c = SG.ResultClock(t.clock, t.sleep)
    for w in [5_000_000] * 8 + [3_000_000] * 3 + [6_000_000] * 40:
        t0 = t.now
        c.read("k", t0, t.card(t0 + w))
        late = t.now - (t0 + w)
        assert late <= max(0, 5_000_000 - w), (w, late)  # only the first shorter wait may be found late
    assert min(c.seen["k"]) == 6_000_000 and len(c.seen["k"]) == c.KEEP  # the old short waits are forgotten
    t0 = t.now
    t.now += 7_000_000  # the host came later than the result: no wait at all
    n = len(t.sleeps), t.yields
    c.read("k", t0, t.card(t0 + 6_000_000))
    assert (len(t.sleeps), t.yields) == n


@pytest.mark.parametrize("segmented", [False, True])
def test_tracer_times_only_replays(monkeypatch, segmented):
    fake = FakeTraceTTNN()
    monkeypatch.setattr(SG, "ttnn", fake)
    fake.execute_trace = fake._ttnn_execute_trace
    if segmented:
        recorder = SG.SegmentRecorder("mesh")
        tracer = SG.Tracer("mesh", recorder, SG.SegmentReplayer("mesh"))
    else:
        tracer = SG.Tracer("mesh")
    seen = tracer.clock.seen
    assert tracer.result("k", lambda: 1) == 1 and not seen  # an eager run: nothing is remembered
    handle, _ = tracer.capture(lambda: None)
    assert tracer.result("k", lambda: 2) == 2 and not seen
    for n in range(3):
        tracer.replay(handle)
        assert tracer.result("k", lambda: 3) == 3 and len(seen["k"]) == n + 1
    assert tracer.result("k", lambda: 4) == 4 and len(seen["k"]) == 3  # a second read of the same replay
    tracer.replay(handle)
    tracer.capture(lambda: None)  # a capture's own run is eager
    tracer.result("k", lambda: 5)
    assert len(seen["k"]) == 3


def test_result_is_read_on_the_second_queue_behind_the_mark_when_deferred_work_enqueued_more(monkeypatch):
    """A tail that calls mark_result (the expert cache's switch): the result's read waits on the read queue for the event that
    queue 0 recorded behind the last segment, before what the tail enqueued. The mark holds for this replay's result
    only: not for a second read, not after an eager pass or another replay whose tail marked nothing."""
    fake = FakeTraceTTNN()
    monkeypatch.setattr(SG, "ttnn", fake)
    rp = SG.SegmentReplayer("mesh", read_cq_id=1)
    tracer = SG.Tracer("mesh", SG.SegmentRecorder("mesh"), rp)
    handle, _ = tracer.capture(lambda: None)

    def tail():
        fake.events.append(("tail", rp.at_end))
        if rp.at_end:
            rp.mark_result()
            fake.events.append(("copies",))

    def read(cq_id=None):
        fake.events.append(("read", cq_id))
        return "record"

    def replay(work=None):
        del fake.events[:]
        if work is not None:  # as a cut's service defers it
            monkeypatch.setattr(rp, "_enqueue", lambda tid: (SG.SegmentReplayer._enqueue(rp, tid), rp.defer(work)))
        else:
            monkeypatch.setattr(rp, "_enqueue", lambda tid: SG.SegmentReplayer._enqueue(rp, tid))
        tracer.replay(handle)

    replay(tail)
    assert tracer._replayed_ns == rp.enqueued_ns  # the wait still counts from the last segment's enqueue
    assert tracer.result("k", read) == "record"
    assert fake.events[1:] == [("tail", True), ("record", 0), ("copies",), ("wait", 1, ("event", 0)), ("read", 1)]
    assert len(tracer.clock.seen["k"]) == 1
    del fake.events[:]
    tracer.result("k", read)
    assert fake.events == [("read", None)]
    replay()
    tracer.result("k", read)
    assert fake.events[1:] == [("read", None)]
    replay(tail)  # its result is never read
    replay()
    assert rp.result_event is None
    replay(tail)
    rp._enqueue = None
    rp.service(SG.SegmentCut(SG.EXPERT, "eager", layer=6, rows=1, port=FakePort(fake.events)), read_cq_id=0)
    del fake.events[:]
    tracer.result("k", read)
    assert fake.events == [("read", None)]


# -- tensors in L1 ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("segmented", [False, True])
def test_a_recording_may_not_leave_a_tensor_in_l1(fake_ttnn, segmented) -> None:
    """What a step leaves in L1 can be written over by the replay of another recording: the recording fails, and the message says where the tensor is and what to do. The recordings made so far of this step are released."""
    recorder = SG.SegmentRecorder("mesh")
    tracer = SG.Tracer("mesh", *((recorder, SG.SegmentReplayer("mesh")) if segmented else ()))
    always = in_l1(1_529_664, [(0, 0)]) + in_l1(900_000, [(x, 1) for x in range(11)], kind=SG.ttnn.BufferType.L1_SMALL)
    fake_ttnn.l1 = list(always)

    def step(leave):
        fake_ttnn.l1 = always + in_l1(1_400_000, [(x, 0) for x in range(8)])  # x's shard, which the next segment reads
        if segmented:
            recorder.pause("cut")
        fake_ttnn.l1 = always + (in_l1(1_310_720, [(6, 0), (7, 0), (2, 5)], pages=32) if leave else [])
        return "out"

    assert tracer.capture(lambda: step(False), "fine")[1] == "out"
    with pytest.raises(SG.SegmentError, match=r"recording of 'planted' leaves a tensor of 131072 bytes at 1310720 on 3 cores \(\(2, 5\), \(6, 0\), \(7, 0\)\) in L1.*Free it in the step \(ttnn.deallocate\)"):
        tracer.capture(lambda: step(True), "planted")
    if segmented:
        assert fake_ttnn.open is None and sorted(e[1] for e in fake_ttnn.events if e[0] == "release") == [102, 103]
    fake_ttnn.open = None  # without segments the caller ends it (tt/residency)
    # The planted one is still there: no further recording before it is gone
    with pytest.raises(SG.SegmentError, match="before the recording of 'next'.*at 1310720 on 3 cores.*Allocate it before the first recording"):
        tracer.capture(lambda: "out", "next")
    fake_ttnn.l1, fake_ttnn.open = list(always), None
    assert tracer.capture(lambda: step(False), "again")[1] == "out"


def test_l1_tensors(fake_ttnn) -> None:
    fake_ttnn.l1 = in_l1(64, [(1, 2), (0, 2)], pages=3) + in_l1(99, [(0, 0)], kind=SG.ttnn.BufferType.L1_SMALL)
    assert SG.l1_tensors("mesh") == {(64, 3 * 4096): [(0, 2), (1, 2)]}
