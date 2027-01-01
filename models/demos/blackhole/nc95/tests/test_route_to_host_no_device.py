# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the cuts whose record the route sends itself (tt/segments.py) and how the expert cache
uses them with the library's HostPlaces (tt/cache_path.py), which has its own tests. The kernel's side: tools/route_host_check.py."""

import itertools
import mmap
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import cache_path as CP  # noqa: E402
from models.demos.blackhole.nc95.tt import segments as SG  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import moe_route  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper  # noqa: E402

LATENT, TOP = 768, 10


@pytest.fixture
def log(monkeypatch):
    """ttnn's calls in order; recordings are numbers from 100 on"""
    events, ids = [], itertools.count(100)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh, **k: events.append(("finish",)))
    monkeypatch.setattr(ttnn, "begin_trace_capture", lambda mesh, cq_id=0: next(ids))
    monkeypatch.setattr(ttnn, "end_trace_capture", lambda mesh, tid, cq_id=0: None)
    monkeypatch.setattr(ttnn, "release_trace", lambda mesh, tid: events.append(("release", tid)))
    monkeypatch.setattr(ttnn, "_ttnn_execute_trace", lambda mesh, tid, cq_id=0, blocking=True: events.append(("run", tid)), raising=False)
    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    return events


class Mesh:
    shape = (1, 2)

    def get_num_devices(self):
        return 2


def places(launches=2, cores=16, lines=26):
    """The library's, in memory of no card"""
    of_library = helper().HostPlaces

    class Here(of_library):
        def find(self, at, core, size, files):
            return mmap.mmap(-1, size), "no file", 0x613, 0x3_0000_1000

    real, ttnn.D2HSocket = ttnn.D2HSocket, lambda *a: "socket"
    try:
        p = Here(Mesh(), launches, cores, lines, card=0)
    finally:
        ttnn.D2HSocket = real
    return p


def of(p, launch, core):
    """The words of a place, with the flag"""
    size = (p.lines + 1) * 64
    return np.frombuffer(p.memory, np.uint32, size // 4, p.first + (launch * p.cores + core) * size)


# ---------------------------------------------------------------- the cuts


class Port:
    sends = True

    def __init__(self, log):
        self.log = log

    def expect(self, cuts):
        self.log.append(("expect", [c.layer for c in cuts]))

    def read(self, cut, cq_id):
        self.log.append(("read", cut.layer))

    def compute(self, cut, host, replayer):
        self.log.append(("sum", cut.layer))

    def write(self, cut, routed, cq_id):
        self.log.append(("write", cut.layer, cq_id))


@pytest.mark.parametrize("cqs", [1, 2])
def test_route_and_window_are_one_recording(log, cqs):
    """N + 1 recordings for N layers; each record is read while its own recording runs, and the sum is behind it"""
    port, recorder = Port(log), SG.SegmentRecorder(object(), overlap=cqs > 1)
    with recorder.capture("step") as trace:
        for layer in (5, 6):
            recorder.expert_cut(port, layer, 3)
            recorder.resume_cut(layer, 3)
    assert trace.segments == 3 and trace.layers() == (5, 6) and trace.expert_cuts == 2 and not trace.overlapped
    assert log == []  # a capture launches nothing
    replayer = SG.SegmentReplayer(object(), read_cq_id=cqs - 1)
    replayer.wake = lambda: log.append(("wake",))
    replayer.cut_trace = []
    for _ in range(2):
        log.clear()
        assert replayer.run(trace) == 3
        assert log == [("expect", [5, 6]), ("run", 100), ("wake",), ("read", 5), ("sum", 5), ("write", 5, 0), ("run", 101), ("wake",), ("read", 6), ("sum", 6), ("write", 6, 0), ("run", 102)]
    assert len(replayer.cut_trace) == 4
    r = dict(zip(SG.CUT_TRACE_FIELDS, replayer.cut_trace[0]))
    assert r["segment_enqueued"] == r["shared_enqueued"] <= r["read_issued"] <= r["read_done"] <= r["write_done"] <= r["next_enqueued"]


def test_expect_hears_only_of_what_this_replay_launches(log):
    port, recorder = Port(log), SG.SegmentRecorder(object())
    with recorder.capture("step") as trace:
        for layer in (5, 6):
            recorder.expert_cut(port, layer, 1)
            recorder.resume_cut(layer, 1)
            recorder.pause("p")
    replayer = SG.SegmentReplayer(object())
    at = replayer.run(trace)
    assert replayer.run(trace, at) == 4 and replayer.run(trace, 4) == trace.segments
    assert [e[1] for e in log if e[0] == "expect"] == [[5], [6]]


def test_a_route_needs_its_resume_cut(log):
    port, recorder = Port(log), SG.SegmentRecorder(object())
    with pytest.raises(SG.SegmentError, match="outside a segmented capture"):
        recorder.expert_cut(port, 5, 1)
    with pytest.raises(SG.SegmentError, match="without its resume cut"):
        with recorder.capture("step"):
            recorder.expert_cut(port, 5, 1)
    with pytest.raises(SG.SegmentError, match="before the resume cut of 'moe 5'"):
        with recorder.capture("step"):
            recorder.expert_cut(port, 5, 1)
            recorder.expert_cut(port, 6, 1)
    with pytest.raises(SG.SegmentError, match="resume cut of layer 6 after the route of 'moe 5'"):
        with recorder.capture("step"):
            recorder.expert_cut(port, 5, 1)
            recorder.resume_cut(6, 1)
    assert [e[0] for e in log] == ["release"] * 3 and not recorder.capturing  # one recording each time, released
    with recorder.capture("step") as trace:
        pass
    assert trace.segments == 1


# ---------------------------------------------------------------- the expert cache


def path(log, layers=(6, 7)):
    from models.demos.blackhole.nc95.cpu.moe import _lib

    p = CP.CachePath.__new__(CP.CachePath)
    p.mesh, p.k, p.latent, p.manager, p.observing, p._eager_open, p.table = object(), TOP, LATENT, None, True, False, "table"
    p.places, p._record = places(len(layers), 16, moe_route.place_lines(LATENT)), _lib().nc95_places_record
    p.unread, p.taken, p.late, p.fences = {}, {}, False, 0
    p.layers = {o: SimpleNamespace(cache_layer=o, cache_row=i) for i, o in enumerate(layers)}
    p.recorder, p.replayer = SG.SegmentRecorder(object()), SG.SegmentReplayer(object())
    p.rows = {T: SimpleNamespace(host_words=torch.empty(moe_route.record_words(T, TOP, LATENT), dtype=torch.int32)) for T in (1, 3, 12, 16)}
    p.compute = lambda cut, host, replayer: log.append(("record", cut.layer, *(x.clone() for x in moe_route.unpack_record(host, cut.rows, TOP, LATENT))))
    p.write = lambda cut, routed, cq_id: None
    p.fill = np.frombuffer(p.places.memory, np.uint32)
    p.fill[:] = 0x7FC07FC0  # NaN as bf16 and as fp32, and flags that are not 0
    p.places.clear()
    return p


def cleared(p):
    """Per table row: how many places are cleared and not read since"""
    return [sum(x == 1 for x in p.places.states[i * p.places.cores : (i + 1) * p.places.cores]) for i in range(p.places.launches)]


def send(p, index, rows, seed):
    """What kernels/rows.rs sends"""
    g = torch.Generator().manual_seed(seed)
    ids, ws = torch.randint(0, 512, (rows, TOP), generator=g), torch.rand(rows, TOP, generator=g)
    lat = torch.randn(rows, LATENT, generator=g).bfloat16()
    for r in range(rows):
        w = of(p.places, index, r)
        w[: LATENT // 2] = lat[r].view(torch.int32).numpy().view(np.uint32)
        w[LATENT // 2 :][:TOP], w[LATENT // 2 + 12 :][:TOP] = ids[r].numpy(), ws[r].view(torch.int32).numpy().view(np.uint32)
        w[-16:] = 1
    return ids, ws, lat


@pytest.mark.parametrize("rows", [1, 3, 12, 16])
def test_the_record_has_only_what_the_rows_send(log, rows):
    """everything else in the places is NaN, as bf16 and as fp32"""
    p = path(log)
    want = send(p, 1, rows, 3)
    words = p.places.wait(1, 1.0, rows)
    out = torch.full((moe_route.record_words(rows, TOP, LATENT),), -1, dtype=torch.int32)
    p._record(words.ctypes.data, rows, words.strides[0], LATENT * 2, TOP, out.data_ptr())
    got = moe_route.unpack_record(out, rows, TOP, LATENT)
    assert all(torch.equal(a, b) for a, b in zip(want, got))
    words = 2 * rows * TOP + rows * LATENT // 2
    assert (out[words:] == -1).all() and len(out) - words < 8


def test_steps_read_each_record_once_and_clear_behind_it(log, monkeypatch):
    """replays with other rows in between, as plain and verify steps"""
    p, traces, sent = path(log), {}, []
    for rows in (1, 3):
        with p.recorder.capture(f"{rows} rows") as traces[rows]:
            for moe in p.layers.values():
                p.remap(moe, rows, "lat")
                p.cut(moe, rows)
                p.resume(moe, rows)
    first = {t: (rows, i) for rows, trace in traces.items() for i, t in enumerate(trace.trace_ids[:-1])}

    def run(mesh, tid, cq_id=0, blocking=True):
        if tid in first:
            rows, index = first[tid]
            assert not any(of(p.places, index, r)[-16] for r in range(rows)), "launched with an old flag"
            sent.append(send(p, index, rows, len(sent)))

    monkeypatch.setattr(ttnn, "_ttnn_execute_trace", run)
    for rows in (3, 1, 1, 3):
        p.replayer.run(traces[rows])
    records = [e for e in log if e[0] == "record"]
    assert [e[1] for e in records] == [6, 7] * 4 and all(torch.equal(a, b) for e, s in zip(records, sent) for a, b in zip(e[2:], s))
    assert p.fences == 0 and not p.unread and ("finish",) not in log


def test_a_launch_that_nobody_read_is_waited_for_before_the_next(log, monkeypatch):
    """its flags would be taken for the new launch's"""
    p = path(log)
    with p.recorder.capture("step") as trace:
        for moe in p.layers.values():
            p.cut(moe, 1)
            p.resume(moe, 1)
    runs, now = [], []

    def run(mesh, tid, cq_id=0, blocking=True):
        runs.append(tid)
        if tid < 102:
            now.append(send(p, tid - 100, 1, len(runs)))

    monkeypatch.setattr(ttnn, "_ttnn_execute_trace", run)
    compute, p.compute = p.compute, lambda *a: (_ for _ in ()).throw(MemoryError("injected"))
    with pytest.raises(MemoryError):
        p.replayer.run(trace)
    assert p.unread == {7: 1}  # layer 6's was read; 7's may not even have been launched
    send(p, 1, 1, 99)  # its flags come late
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: (log.append(("finish",)), send(p, 1, 1, 98)))
    p.compute = compute
    now.clear()
    p.replayer.run(trace)
    records = [e for e in log if e[0] == "record"]
    assert p.fences == 1 and log.count(("finish",)) == 1 and not p.unread
    assert [e[1] for e in records] == [6, 7] and all(torch.equal(a, b) for e, s in zip(records, now) for a, b in zip(e[2:], s))


def test_an_eager_route_is_expected_and_a_capture_s_is_not(log):
    p = path(log)
    moe = p.layers[7]
    m = p.remap(moe, 3, "lat")
    assert m.record is None and m.host(2) == p.places.at(1, 2) and p.unread == {7: 1}
    want = send(p, 1, 3, 5)
    p.eager_cuts, p._last = 0, 7
    p.cut(moe, 3)
    assert not p.unread and all(torch.equal(a, b) for a, b in zip(log[-1][2:], want))
    assert cleared(p) == [16, 16]  # for the next
    with p.recorder.capture("step"):
        p.remap(moe, 3, "lat")
        p.cut(moe, 3)
        p.resume(moe, 3)
    assert not p.unread


def test_after_a_time_out_the_next_step_waits_for_the_cards_and_goes_on(log, monkeypatch):
    p = path(log)
    limit = CP.READ_LIMIT_S
    monkeypatch.setattr(CP, "READ_LIMIT_S", 0.01)
    p.eager_cuts, p._last = 0, 7
    with pytest.raises(SG.SegmentError, match=r"cached layer 6 \(3 rows\), after 0.01 s no record from launch 0, cores 0, 1, 2"):
        p.remap(p.layers[6], 3, "lat")
        p.cut(p.layers[6], 3)
    assert p.late and ("finish",) not in log
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: (log.append(("finish",)), send(p, 0, 3, 7)))  # the old record comes while the cards finish
    monkeypatch.setattr(CP, "READ_LIMIT_S", limit)
    p.remap(p.layers[6], 1, "lat")
    assert p.fences == 1 and not p.late and cleared(p) == [16, 16] and not of(p.places, 0, 0)[-16]
    want = send(p, 0, 1, 8)
    p.cut(p.layers[6], 1)
    assert all(torch.equal(a, b) for a, b in zip(log[-1][2:], want)) and not p.unread
    with pytest.raises(AssertionError, match="a record in DRAM or a place"):
        moe_route.Remap("table", 0, "record", "lat", host=lambda r: None)


def test_close_keeps_the_memory_after_a_time_out(log, monkeypatch):
    """the card may hang: it could still write, and waiting for it would not end"""
    p = path(log)
    p._close_places()
    p._close_places()
    assert log == [("finish",)] and p.places.closed
    p = path(log)
    monkeypatch.setattr(CP, "READ_LIMIT_S", 0.001)
    p.unread[6] = 0
    with pytest.raises(SG.SegmentError):
        p.read(SimpleNamespace(layer=6, rows=1), 0)
    p._close_places()
    assert log == [("finish",)] and not p.places.closed and p.places.socket == "socket"


def test_only_the_program_that_sends_says_its_card(monkeypatch):
    """the library refuses a place in a program for another card, or for an unknown one"""
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust

    parts, kernel = [], SimpleNamespace(constants={}, part=lambda *a, card=None, **k: parts.append(card))
    monkeypatch.setattr(rust, "helper", lambda: None)
    monkeypatch.setattr(rust, "kernel_of", lambda *a, **k: kernel)
    monkeypatch.setattr(rust, "PROGRAMS", SimpleNamespace(program=lambda rust, mesh, key, parts, cores: parts()))
    of_shape = lambda *shape: SimpleNamespace(shape=shape)  # noqa: E731
    remap = moe_route.Remap(of_shape(1, 14, 512), 2, None, of_shape(1, 1, 3, LATENT), host=lambda row: "place")
    for host in (remap.host, None):
        rust.program(of_shape(1, 1, 3, 512), "bias", "ids", "ws", scale=2.5, remap=remap, mesh="mesh", host=host)
    assert parts == [None, 0, None, None]


def test_the_kernel_has_the_same_layout():
    import re
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust

    text = open(rust.SOURCES["rows"]).read()
    assert int(re.search(r"record: Record = (\d+), from Writer", text)[1]) == moe_route.place_lines(LATENT) == 26
    assert "const EXPERTS: u32 = LAT * 64;" in text and "const SHARES: u32 = EXPERTS + 48;" in text
