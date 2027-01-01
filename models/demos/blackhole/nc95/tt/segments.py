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

If the route sends the record to the host itself (``port.sends``, the library's HostPlaces), the expert cut doesn't end the segment: route and window are in one, which ends at
the resume cut. ``port.expect`` hears of all routes of a replay before its first segment goes in; the host then waits for each record (``port.read``) while the cards work.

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

import collections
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
    only): the same layer's second cut, before the programs that need host_lat. ``pause``: the caller's work."""

    kind: str
    label: str
    layer: int | None = None  # MoE ordinal (0..27)
    rows: int = 0
    port: Any = None  # tt/cache_path.CutPort (expert cuts)
    # an expert cut whose record the layer's route sends to the host itself (``port.sends``): the segment ends only at the layer's resume cut, and
    # this cut stands for both
    sent: bool = False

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
        self._sent: SegmentCut | None = None  # the expert cut that ends at the next resume cut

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
        self._trace, self._sent = trace, None
        self._trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)
        try:
            yield trace
            if self._sent is not None:
                raise SegmentError(f"segmented capture {label!r}: {self._sent.label!r} without its resume cut")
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
        cut = SegmentCut(EXPERT, f"moe {layer}", layer=int(layer), rows=int(rows), port=port, sent=getattr(port, "sends", False))
        if not cut.sent:
            self._split(cut)
        elif self._trace is None:
            raise SegmentError(f"segment cut {cut.label!r} outside a segmented capture")
        elif self._sent is not None:
            raise SegmentError(f"segment cut {cut.label!r} before the resume cut of {self._sent.label!r}")
        else:
            self._sent = cut

    def resume_cut(self, layer: int, rows: int) -> None:
        """Called before the first program that may not run ahead of the host's write of host_lat; an overlapped capture ends the device window's segment here."""
        if self._sent is not None:
            cut, self._sent = self._sent, None
            if cut.layer != layer:
                raise SegmentError(f"resume cut of layer {layer} after the route of {cut.label!r}")
            self._split(cut)
        elif self.overlap:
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


# N38 cut trace (q38fn segments.CUT_TRACE_FIELDS, same names and meanings; nc95 adds ``pairs``): one record per
# overlapped expert cut (perf_counter_ns), off unless a tool sets ``SegmentReplayer.cut_trace = []`` (n38_tf_rows timing
# mode): the cut's segment enqueued, the window segment enqueued ("shared_enqueued": q38fn's window is the shared
# expert), the record read issued / returned, the CPU MoE call's start / end (0 without a call), the miss sum returned,
# the host_lat image done, its write returned, the next segment enqueued; ``pairs`` = the cut's missed (row, expert)
# pairs (the port's ``trace_marks``).
CUT_TRACE_FIELDS = (
    "layer",
    "rows",
    "segment_enqueued",
    "shared_enqueued",
    "read_issued",
    "read_done",
    "kernel_start",
    "kernel_end",
    "routed_done",
    "image_done",
    "write_done",
    "next_enqueued",
    "pairs",
)
CUT_TRACE_SPANS = (
    ("read", "read_issued", "read_done"),
    ("pre_kernel", "read_done", "kernel_start"),
    ("kernel", "kernel_start", "kernel_end"),
    ("post_kernel", "kernel_end", "routed_done"),
    ("image", "routed_done", "image_done"),
    ("write", "image_done", "write_done"),
    ("handoff", "write_done", "next_enqueued"),
    ("cut", "read_issued", "next_enqueued"),
    ("issue_to_read", "segment_enqueued", "read_issued"),
)


def cut_trace_summary(records) -> dict:
    """Median / mean / p90 microseconds of each span by row count and by miss / no-miss cut (complete records only;
    the kernel spans only over cuts with a CPU call)."""
    index = {name: i for i, name in enumerate(CUT_TRACE_FIELDS)}
    groups: dict[str, list] = {}
    for r in records:
        if r[index["next_enqueued"]] and r[index["read_issued"]]:
            key = f"{int(r[1])}{'_miss' if r[index['pairs']] else '_hit'}"
            groups.setdefault(key, []).append(r)
    out: dict = {}
    for key, group in sorted(groups.items()):
        entry: dict = {"cuts": len(group)}
        for name, start, end in CUT_TRACE_SPANS:
            vals = sorted((r[index[end]] - r[index[start]]) / 1e3 for r in group if r[index[start]] and r[index[end]])
            if vals:
                entry[name] = {"median_us": round(vals[len(vals) // 2], 2), "mean_us": round(sum(vals) / len(vals), 2),
                               "p90_us": round(vals[min(len(vals) - 1, (9 * len(vals)) // 10)], 2)}
        out[key] = entry
    return out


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
        # the cut trace (CUT_TRACE_FIELDS): None = off (no clock reads, no records)
        self.cut_trace: list[list[int]] | None = None
        self._trace_pending: list[int] | None = None  # serviced, waiting for the next enqueue's time
        self._trace_cut: list[int] | None = None  # opened by _run, filled by the cut's service
        self.enqueued_ns = 0  # when the last segment went in (Tracer.result)
        self.at_end = False  # in a replay: its last segment is enqueued (what deferred work asks)
        self.result_event = None  # mark_result's, until the result is read or another pass runs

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
        self.result_event = None
        if start == 0 and self._depth == 0 and self.pass_hooks and trace.expert_cuts:
            for hook in self.pass_hooks:
                hook(trace)
        self._depth += 1
        try:
            cursor = self._run(trace, start)
        finally:
            self._depth -= 1
            self.at_end = False
        if self._deferred:
            self.flush_deferred()
        return cursor

    def mark_result(self) -> None:
        """What the replay leaves is complete at this point of ``cq_id``: deferred work is about to enqueue more there, which
        the read of the result need not wait for (Tracer.result)."""
        self.result_event = ttnn.record_event(self.mesh_device, cq_id=self.cq_id)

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
        sent = []
        for cut in trace.cuts[start:]:
            if cut.kind == PAUSE:
                break
            if cut.sent:
                sent.append(cut)
        if sent:
            sent[0].port.expect(sent)
        while True:
            self._enqueue(trace.trace_ids[index])
            self.at_end = index == segments - 1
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
            if cut.sent:  # the window is in the segment that has just gone in
                self._trace_open(cut)
                self.service(cut)
                continue
            resume = trace.cuts[index] if index < len(trace.cuts) else None
            if resume is None or resume.kind != RESUME:
                self.service(cut)
                continue
            # overlapped: the window segment goes in now; the read waits only for the segment before the cut
            self._trace_open(cut)
            event = None if self.read_cq_id == self.cq_id else ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
            self._enqueue(trace.trace_ids[index])
            index += 1
            if self._trace_cut is not None:
                self._trace_cut[3] = self.enqueued_ns
            if event is not None:
                ttnn.wait_for_event(self.read_cq_id, event)
            self.service(cut, read_cq_id=self.read_cq_id)

    def _trace_open(self, cut: SegmentCut) -> None:
        if self.cut_trace is not None:
            record = [0] * len(CUT_TRACE_FIELDS)
            record[0], record[1], record[2] = int(cut.layer), int(cut.rows), self.enqueued_ns
            if cut.sent:
                record[3] = self.enqueued_ns
            self.cut_trace.append(record)
            self._trace_pending, self._trace_cut = None, record

    def _enqueue(self, trace_id) -> None:
        started = self.clock_ns()
        _execute(self.mesh_device, trace_id, self.cq_id)
        ended = self.clock_ns()
        self.counters.enqueue_ns += ended - started
        self.counters.segments += 1
        self.enqueued_ns = ended
        if self.cut_trace is not None and self._trace_pending is not None:
            self._trace_pending[11] = ended
            self._trace_pending = None

    def service(self, cut: SegmentCut, *, read_cq_id: int | None = None) -> None:
        """Read the cut's record (blocking: completes the segment before it), compute the miss sum on the host and
        write it (queued on ``cq_id`` behind the segments enqueued so far)."""
        if self._depth == 0:  # an eager pass: its result is not what the last replay marked
            self.result_event = None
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
        record = self._trace_cut
        if record is not None:
            self._trace_cut = None
            k0, k1, pairs = getattr(port, "trace_marks", (0, 0, 0))
            record[4:11] = [started, read, k0, k1, computed, getattr(port, "trace_image_ns", 0) or computed, written]
            record[12] = pairs
            self._trace_pending = record
        counters.cuts += 1
        counters.read_ns += read - started
        counters.routed_ns += computed - read
        counters.write_ns += written - computed
        if self._depth == 0 and self._deferred:  # serviced outside a replay: nothing else would flush it
            self.flush_deferred()


class ResultClock:
    """Keeps the thread that waits for a replayed trace's result awake for the last part of the wait.

    ttnn's blocking read sleeps on a condition variable (its reader thread polls the card). A thread that sleeps for
    milliseconds comes back on a core in a deep idle state at its lowest clock with cold caches, and the host work after
    the read (the step's bookkeeping, vLLM's scheduler, the next step's inputs) then takes 1.3-1.5x as long while the
    cards wait for it (2026-12-31, note `nc95 server overhead per step`). The time from a trace's last enqueue to its
    result varies little per key (4.4 ms with one stream, p1 to p99 0.34 ms apart; 5.7 with four, 0.6 apart), so the
    thread sleeps until ``LEAD_NS`` before ``MARGIN_NS`` before the shortest of the last ``KEEP`` waits and yields in a
    loop from there; the rest is the blocking read as before.
    Waking late can't add up: the shortest wait seen minus the margin is always before the result."""

    LEAD_NS, MARGIN_NS, KEEP, WARM = 1_000_000, 150_000, 16, 4

    def __init__(self, clock_ns: Callable[[], int] = time.perf_counter_ns,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.clock_ns, self.sleep = clock_ns, sleep
        self.seen: dict[Any, collections.deque] = {}  # per key: the last waits, enqueue -> result (ns)

    def read(self, key: Any, since_ns: int, read: Callable[[], Any]) -> Any:
        """``read()`` (blocking), which returns the result of the trace whose last enqueue was at ``since_ns``."""
        seen = self.seen.setdefault(key, collections.deque(maxlen=self.KEEP))
        if len(seen) >= self.WARM:
            until = since_ns + min(seen) - self.MARGIN_NS
            ahead = until - self.LEAD_NS - self.clock_ns()
            if ahead > 0:
                self.sleep(ahead / 1e9)
            while self.clock_ns() < until:
                self.sleep(0)  # yields the core and the interpreter lock, never idles
        out = read()
        seen.append(self.clock_ns() - since_ns)
        return out


def l1_tensors(mesh_device) -> dict[tuple, list]:
    """{(address, bytes on a core): its cores, as (x, y)} of each tensor in L1"""
    size, cores = collections.Counter(), collections.defaultdict(set)
    for p in ttnn._ttnn.reports.get_buffer_pages(mesh_device):
        if p.buffer_type == ttnn.BufferType.L1:
            size[p.address, p.core_x, p.core_y] += p.page_size
            cores[p.address].add((p.core_x, p.core_y))
    return {(a, max(size[a, *c] for c in of)): sorted(of) for a, of in cores.items()}


def _told(tensors: dict, which) -> str:
    """for a message"""
    return "; ".join(f"a tensor of {n} bytes at {a} on {len(tensors[a, n])} cores ({', '.join(map(str, tensors[a, n][:8]))}{', ..' if len(tensors[a, n]) > 8 else ''})" for a, n in sorted(which))


class Tracer:
    """The decoders' trace calls. ``recorder is None`` (the cache off): exactly ``ttnn.begin_trace_capture`` /
    ``end_trace_capture`` / ``execute_trace(blocking=False)`` / ``release_trace`` on cq 0, as the decoders called them
    before N38. Otherwise segmented captures (handles are :class:`SegmentedTrace`) replayed by ``replayer``."""

    def __init__(self, mesh_device, recorder: SegmentRecorder | None = None,
                 replayer: SegmentReplayer | None = None) -> None:
        if (recorder is None) != (replayer is None):
            raise ValueError("Tracer: a recorder needs its replayer and back")
        self.mesh_device, self.recorder, self.replayer = mesh_device, recorder, replayer
        self.clock = ResultClock()
        self._replayed_ns: int | None = None  # the last enqueue of a replay whose result was not read yet
        self._l1: dict | None = None  # l1_tensors at the first recording

    @property
    def segmented(self) -> bool:
        return self.recorder is not None

    def _record(self, fn: Callable[[], Any], label: str) -> Any:
        """``fn()``, whose programs are being recorded. A replay writes to L1 where its recording did, without the
        allocator: a tensor that stays in L1 behind a recording, or that came after the first one, could be written over
        by the replay of another (seen with the middle result of tt/fused/shared_expert in a probe, 2027-01-01). So no
        recording may leave one. Tensors that one segment leaves for the next are fine: nothing runs between the two."""
        before = l1_tensors(self.mesh_device)
        self._l1 = before if self._l1 is None else self._l1
        new = before.keys() - self._l1.keys()
        if new:
            raise SegmentError(f"before the recording of {label!r}: {_told(before, new)} came into L1 after the first recording, and replays of the earlier ones could write over that. "
                               "Allocate it before the first recording, or put it into DRAM")
        out = fn()
        after = l1_tensors(self.mesh_device)
        left = after.keys() - before.keys()
        if left:
            raise SegmentError(f"the recording of {label!r} leaves {_told(after, left)} in L1, and replays of other recordings could write over that. "
                               "Free it in the step (ttnn.deallocate), or put it into DRAM")
        return out

    def capture(self, fn: Callable[[], Any], label: str = "step", on_begin: Callable[[Any], None] | None = None):
        """Capture ``fn()``; returns (handle, its output). ``on_begin(tid)`` (N52 residency's failure path) right after
        the plain path's begin_trace_capture; a segmented capture ends and releases its own segments on a failure
        (SegmentRecorder.capture), so it reports nothing."""
        mesh, self._replayed_ns = self.mesh_device, None
        if self.recorder is None:
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            if on_begin is not None:
                on_begin(tid)
            out = self._record(fn, label)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            return tid, out
        with self.recorder.capture(label) as trace:
            out = self._record(fn, label)
        return trace, out

    def replay(self, handle) -> None:
        if self.recorder is None:
            ttnn.execute_trace(self.mesh_device, handle, cq_id=0, blocking=False)
            self._replayed_ns = self.clock.clock_ns()
            return
        self._replayed_ns = None
        end = self.replayer.run(handle)
        if end != handle.segments:
            raise SegmentError(f"segmented trace {handle.label!r} stopped at segment {end} (a pause)")
        self._replayed_ns = self.replayer.enqueued_ns

    def result(self, key: Any, read: Callable[[], Any]) -> Any:
        """``read()``, the blocking read of what the unit ``key`` just left on the device: awake for the end of the wait
        when the unit was a replay (an eager run's duration says nothing about the next one). If work was enqueued behind
        the replay (SegmentReplayer.mark_result), the read is ``read(cq_id=...)`` on the second queue, behind the mark."""
        since, self._replayed_ns = self._replayed_ns, None
        if since is None:
            return read()
        event = None if self.replayer is None else self.replayer.result_event
        if event is None:
            return self.clock.read(key, since, read)
        cq, self.replayer.result_event = self.replayer.read_cq_id, None
        ttnn.wait_for_event(cq, event)
        return self.clock.read(key, since, lambda: read(cq_id=cq))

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
