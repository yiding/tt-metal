# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 segmented traces (N38 S2): one decode step captured as several traces, cut where the host must act in the
middle of it. A port of qwen38_flash_next/ttnn/segments.py (recorder, replayer, overlapped cut, D43 deferred
bookkeeping, M5 pass / tail hooks); the q38fn host-routed readback, unpack and image are replaced by a cut *port*
(tt/cache_path.CutPort: read the record, compute the miss sum, write it), so this module knows no MoE layout.

With the expert cache on (tt/expert_cache, NC95_EXPERT_CACHE) every cached MoE layer of a captured step cuts twice:

* **expert** cut (``SegmentRecorder.expert_cut``, called by ``MoELayer`` right after the remapped router tail): the
  segment ends once the layer's record (global ids, weights, lat rows) is written;
* **resume** cut (overlapped captures, ``SegmentRecorder.resume_cut``, right before the latent all-reduce): the
  segment between the two runs the cached experts (experts_idx) and the shared expert on the device while the host
  reads the record (on the second command queue, behind an event of the segment before the cut) and computes the
  misses; the host's write of the miss sum (``host_lat``) is queued on cq 0 behind that segment, then the next segment.

A **pause** (:meth:`SegmentRecorder.pause`) is a cut where the caller works; :meth:`SegmentReplayer.run` returns there.

Capture (an eager run of the body first: every program compiled and every persistent buffer allocated)::

    with recorder.capture("label") as trace:
        ...body...                         # cached MoE layers cut themselves through the recorder

Replay::

    cursor = replayer.run(trace)           # every segment up to the first pause (or the end), cuts serviced

Lifetime rules (the usual trace rules, segments add none): every tensor the host writes or reads at a cut (the
record, host_lat) is persistent, allocated before the capture; tensors that cross a cut are ordinary intermediates;
nothing is allocated between the replays of one body.

:class:`Tracer` is the decoders' trace calls: with no recorder (the cache off) exactly the ttnn calls the decoders made
before (begin / end capture, execute, release on cq 0); with one, the segmented capture and replay.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import ttnn

EXPERT = "expert"
RESUME = "resume"
PAUSE = "pause"
CUT_KINDS = (EXPERT, RESUME, PAUSE)


class SegmentError(RuntimeError):
    """A segmented capture or replay broke its contract."""


@dataclass
class SegmentCut:
    """One cut between two segments. ``expert``: ``port.read`` (the record the segment before wrote) ->
    ``port.compute`` on the host -> ``port.write`` (host_lat, read by a later segment). ``resume`` (overlapped captures
    only): the same layer's second cut, right before the add of host_lat. ``pause``: the caller's work."""

    kind: str
    label: str
    layer: int | None = None  # MoE ordinal (0..27)
    rows: int = 0
    port: Any = None  # tt/cache_path.CutPort (expert cuts)

    def __post_init__(self) -> None:
        if self.kind not in CUT_KINDS:
            raise ValueError(f"segment cut kind must be one of {CUT_KINDS}, got {self.kind!r}")


@dataclass
class SegmentedTrace:
    """One captured body: ``trace_ids[i]`` runs before ``cuts[i]``; ``len(trace_ids) == len(cuts) + 1``."""

    label: str
    cq_id: int = 0
    trace_ids: list[int] = field(default_factory=list)
    cuts: list[SegmentCut] = field(default_factory=list)
    capture_ns: int = 0
    released: bool = False

    @property
    def segments(self) -> int:
        return len(self.trace_ids)

    @property
    def expert_cuts(self) -> int:
        return sum(1 for cut in self.cuts if cut.kind == EXPERT)

    @property
    def overlapped(self) -> bool:
        return any(cut.kind == RESUME for cut in self.cuts)

    def pause_cursors(self) -> tuple[int, ...]:
        return tuple(index + 1 for index, cut in enumerate(self.cuts) if cut.kind == PAUSE)

    def layers(self) -> tuple[int, ...]:
        return tuple(cut.layer for cut in self.cuts if cut.kind == EXPERT)

    def validate(self) -> None:
        if self.released:
            raise SegmentError(f"segmented trace {self.label!r} was released")
        if len(self.trace_ids) != len(self.cuts) + 1:
            raise SegmentError(f"segmented trace {self.label!r}: {len(self.trace_ids)} segments for {len(self.cuts)} cuts")

    def release(self, mesh_device) -> None:
        """Release the traces (idempotent). The records and host_lat are the cache path's (persistent)."""
        if self.released:
            return
        for trace_id in self.trace_ids:
            ttnn.release_trace(mesh_device, trace_id)
        self.released = True

    def summary(self) -> dict[str, Any]:
        return {"label": self.label, "segments": self.segments, "expert_cuts": self.expert_cuts,
                "overlapped": self.overlapped, "pauses": len(self.pause_cursors()), "layers": list(self.layers()),
                "capture_ms": self.capture_ns / 1e6}


class SegmentRecorder:
    """Captures a body as segments on ``cq_id``; one capture at a time."""

    def __init__(self, mesh_device, *, cq_id: int = 0, overlap: bool = False,
                 clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        """``overlap``: cut each cached layer twice (record | cached experts + shared expert | host_lat add), so a
        replayer reading on a second queue overlaps the host's read and miss sum with the device window."""
        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self.overlap = bool(overlap)
        self.clock_ns = clock_ns
        self.cut_observer: Callable[[SegmentCut], None] | None = None
        self._trace: SegmentedTrace | None = None
        self._trace_id: int | None = None

    @property
    def capturing(self) -> bool:
        return self._trace is not None

    @contextmanager
    def capture(self, label: str) -> Iterator[SegmentedTrace]:
        """Begin the first segment; on exit end the last one. A failure inside ends and releases every segment captured
        so far before it propagates."""
        if self._trace is not None:
            raise SegmentError(f"segmented capture {label!r} inside {self._trace.label!r}")
        trace = SegmentedTrace(label=label, cq_id=self.cq_id)
        started_ns = self.clock_ns()
        self._trace = trace
        self._trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)
        try:
            yield trace
            trace_id, self._trace_id = self._trace_id, None
            ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=self.cq_id)
            trace.trace_ids.append(trace_id)
        except BaseException:
            self._abort(trace)
            raise
        finally:
            self._trace = None
            self._trace_id = None
        trace.capture_ns = self.clock_ns() - started_ns
        trace.validate()

    def _abort(self, trace: SegmentedTrace) -> None:
        if self._trace_id is not None:
            trace_id, self._trace_id = self._trace_id, None
            for step in (lambda: ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=self.cq_id),
                         lambda: ttnn.release_trace(self.mesh_device, trace_id)):
                try:
                    step()
                except BaseException:  # noqa: BLE001 -- the body's failure is the one that propagates
                    pass
        try:
            trace.release(self.mesh_device)
        except BaseException:  # noqa: BLE001
            pass

    def _split(self, cut: SegmentCut) -> None:
        if self._trace is None or self._trace_id is None:
            raise SegmentError(f"segment cut {cut.label!r} outside a segmented capture")
        if self.cut_observer is not None:
            self.cut_observer(cut)
        trace_id, self._trace_id = self._trace_id, None
        ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=self.cq_id)
        self._trace.trace_ids.append(trace_id)
        self._trace.cuts.append(cut)
        self._trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)

    def pause(self, label: str) -> None:
        self._split(SegmentCut(PAUSE, label))

    def expert_cut(self, port, layer: int, rows: int) -> None:
        """Called by MoELayer right after the layer's record is written (in place of the eager host read)."""
        self._split(SegmentCut(EXPERT, f"moe {layer}", layer=int(layer), rows=int(rows), port=port))

    def resume_cut(self, layer: int, rows: int) -> None:
        """Called right before the add of host_lat; an overlapped capture ends the device window's segment here."""
        if self.overlap:
            self._split(SegmentCut(RESUME, f"moe {layer} add", layer=int(layer), rows=int(rows)))


@dataclass
class SegmentCounters:
    """Host time of the replays: segment enqueues, the blocking record reads (they include the device time of the
    segment before the cut), the host miss sums and the host_lat writes."""

    runs: int = 0
    segments: int = 0
    cuts: int = 0
    enqueue_ns: int = 0
    read_ns: int = 0
    routed_ns: int = 0
    write_ns: int = 0
    deferred_ns: int = 0  # D43: the cuts' deferred bookkeeping (host time under the next segment)

    def reset(self) -> None:
        self.runs = self.segments = self.cuts = 0
        self.enqueue_ns = self.read_ns = self.routed_ns = self.write_ns = self.deferred_ns = 0

    def snapshot(self) -> dict[str, Any]:
        return {"runs": self.runs, "segments": self.segments, "cuts": self.cuts, "enqueue_ms": self.enqueue_ns / 1e6,
                "read_ms": self.read_ns / 1e6, "routed_ms": self.routed_ns / 1e6, "write_ms": self.write_ns / 1e6}

    def per(self, units: int) -> dict[str, float]:
        units = max(1, int(units))
        return {"segments": self.segments / units, "cuts": self.cuts / units, "enqueue_ms": self.enqueue_ns / 1e6 / units,
                "read_ms": self.read_ns / 1e6 / units, "routed_ms": self.routed_ns / 1e6 / units,
                "write_ms": self.write_ns / 1e6 / units}


def _execute(mesh_device, trace_id, cq_id: int) -> None:
    run = getattr(ttnn, "_ttnn_execute_trace", None)
    if run is None:
        ttnn.execute_trace(mesh_device, trace_id, cq_id=cq_id, blocking=False)
    else:
        run(mesh_device, trace_id, cq_id=cq_id, blocking=False)


class SegmentReplayer:
    """Replays segmented traces non-blocking on ``cq_id`` and services their expert cuts in between.

    An expert cut followed by its ``resume`` cut (an overlapped capture): the window segment is enqueued right away;
    the record is read on ``read_cq_id`` behind an event of the segment before the cut (a second queue: the read does not
    wait for the window), host_lat written on ``cq_id`` behind the window. With ``read_cq_id == cq_id`` the read waits for
    both segments."""

    def __init__(self, mesh_device, *, cq_id: int = 0, read_cq_id: int | None = None,
                 clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self.read_cq_id = cq_id if read_cq_id is None else read_cq_id
        self.clock_ns = clock_ns
        self.counters = SegmentCounters()
        # D43: the cuts' deferred bookkeeping (``defer``), run once the next segment is enqueued
        self._deferred: list[Callable[[], None]] = []
        # M5 C2: ``hook(trace)`` before a trace with expert cuts is replayed from its first segment while no other
        # replay runs on this replayer (no cut outstanding): the expert cache's pass boundary
        self.pass_hooks: list[Callable[[SegmentedTrace], None]] = []
        # M5 C6: called by :meth:`pass_tail` (the pass driver, once a pass's last device work is enqueued and before its
        # final readback): the expert cache's tail
        self.tail_hooks: list[Callable[[], None]] = []
        # N38 S4 (q38fn ``wake``): restarts the CPU MoE workers' spin as a segment that ends at an expert cut goes in
        self.wake: Callable[[], None] | None = None
        self._depth = 0

    def run(self, trace: SegmentedTrace, start: int = 0) -> int:
        """Replay from segment ``start`` to the next pause or the end; returns the next segment's index
        (``trace.segments`` at the end). Non-blocking past the last segment enqueued."""
        if trace.released:
            raise SegmentError(f"segmented trace {trace.label!r} was released")
        if trace.cq_id != self.cq_id:
            raise SegmentError(f"segmented trace {trace.label!r} was captured on cq {trace.cq_id}, not {self.cq_id}")
        segments = len(trace.trace_ids)
        if not 0 <= start < segments:
            raise SegmentError(f"segmented trace {trace.label!r}: cursor {start} outside [0, {segments})")
        if start == 0 and self._depth == 0 and self.pass_hooks and trace.expert_cuts:
            for hook in self.pass_hooks:
                hook(trace)
        self._depth += 1
        try:
            cursor = self._run(trace, start)
        finally:
            self._depth -= 1
        if self._deferred:
            self.flush_deferred()
        return cursor

    def defer(self, work: Callable[[], None]) -> None:
        """D43: queue a cut's host bookkeeping nothing on the device waits for (the cache's observation of the routed
        ids); it runs right after the next segment is enqueued, before any later record read, and at the latest when
        the replay returns. ``work`` may read the cut's host record view: the next read into it comes after the flush."""
        self._deferred.append(work)

    def flush_deferred(self) -> None:
        started = self.clock_ns()
        while self._deferred:
            work, self._deferred = self._deferred, []
            for item in work:
                item()
        self.counters.deferred_ns += self.clock_ns() - started

    def pass_tail(self) -> None:
        """A pass's last device work is enqueued and its final readback comes next: the tail hooks run."""
        if self._depth == 0:
            for hook in self.tail_hooks:
                hook()

    def _run(self, trace: SegmentedTrace, start: int) -> int:
        segments = len(trace.trace_ids)
        self.counters.runs += 1
        index = start
        while True:
            self._enqueue(trace.trace_ids[index])
            if self._deferred:  # D43: the previous cut's bookkeeping, under the segment just enqueued
                self.flush_deferred()
            if index == segments - 1:
                return segments
            cut = trace.cuts[index]
            index += 1
            if cut.kind == PAUSE:
                return index
            if cut.kind != EXPERT:
                raise SegmentError(f"segmented trace {trace.label!r}: {cut.label!r} ({cut.kind}) without its read")
            if self.wake is not None:
                self.wake()
            resume = trace.cuts[index] if index < len(trace.cuts) else None
            if resume is None or resume.kind != RESUME:
                self.service(cut)
                continue
            # overlapped: the window segment goes in now; the read waits only for the segment before the cut
            event = None if self.read_cq_id == self.cq_id else ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
            self._enqueue(trace.trace_ids[index])
            index += 1
            if event is not None:
                ttnn.wait_for_event(self.read_cq_id, event)
            self.service(cut, read_cq_id=self.read_cq_id)

    def _enqueue(self, trace_id) -> None:
        started = self.clock_ns()
        _execute(self.mesh_device, trace_id, self.cq_id)
        self.counters.enqueue_ns += self.clock_ns() - started
        self.counters.segments += 1

    def service(self, cut: SegmentCut, *, read_cq_id: int | None = None) -> None:
        """Read the cut's record (blocking: completes the segment before it), compute the miss sum on the host and
        write it (queued on ``cq_id`` behind the segments enqueued so far)."""
        if self._deferred:  # D43: a deferred cut's bookkeeping may still read its record view: before this read
            self.flush_deferred()
        clock, counters, port = self.clock_ns, self.counters, cut.port
        started = clock()
        host = port.read(cut, self.cq_id if read_cq_id is None else read_cq_id)
        read = clock()
        routed = port.compute(cut, host, self)
        computed = clock()
        port.write(cut, routed, self.cq_id)
        written = clock()
        counters.cuts += 1
        counters.read_ns += read - started
        counters.routed_ns += computed - read
        counters.write_ns += written - computed
        if self._depth == 0 and self._deferred:  # serviced outside a replay: nothing else would flush it
            self.flush_deferred()


class Tracer:
    """The decoders' trace calls. ``recorder is None`` (the cache off): exactly ``ttnn.begin_trace_capture`` /
    ``end_trace_capture`` / ``execute_trace(blocking=False)`` / ``release_trace`` on cq 0, as the decoders called them
    before N38. Otherwise segmented captures (handles are :class:`SegmentedTrace`) replayed by ``replayer``."""

    def __init__(self, mesh_device, recorder: SegmentRecorder | None = None,
                 replayer: SegmentReplayer | None = None) -> None:
        if (recorder is None) != (replayer is None):
            raise ValueError("Tracer: a recorder needs its replayer and back")
        self.mesh_device, self.recorder, self.replayer = mesh_device, recorder, replayer

    @property
    def segmented(self) -> bool:
        return self.recorder is not None

    def capture(self, fn: Callable[[], Any], label: str = "step", on_begin: Callable[[Any], None] | None = None):
        """Capture ``fn()``; returns (handle, its output). ``on_begin(tid)`` (N52 residency's failure path) right after
        the plain path's begin_trace_capture; a segmented capture ends and releases its own segments on a failure
        (SegmentRecorder.capture), so it reports nothing."""
        mesh = self.mesh_device
        if self.recorder is None:
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            if on_begin is not None:
                on_begin(tid)
            out = fn()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            return tid, out
        with self.recorder.capture(label) as trace:
            out = fn()
        return trace, out

    def replay(self, handle) -> None:
        if self.recorder is None:
            ttnn.execute_trace(self.mesh_device, handle, cq_id=0, blocking=False)
            return
        end = self.replayer.run(handle)
        if end != handle.segments:
            raise SegmentError(f"segmented trace {handle.label!r} stopped at segment {end} (a pause)")

    def release(self, handle) -> None:
        if self.recorder is None:
            ttnn.release_trace(self.mesh_device, handle)
        else:
            handle.release(self.mesh_device)

    def segments(self, handle) -> int:
        return 1 if self.recorder is None else handle.segments


def tracer(m) -> Tracer:
    """The model's tracer (``m.tracer``, set by the cache path), or the plain one."""
    t = getattr(m, "tracer", None)
    if t is None:
        t = m.tracer = Tracer(m.mesh)
    return t
