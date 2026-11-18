# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Segmented traces: one body captured as several traces, cut wherever the host must act in the middle of it.

The hybrid TP1 / TP2 model runs some MoE layers' routed experts on the host CPU (``ttnn/hybrid.py``): the device
computes the routing and the shared expert, the host reads the gathered hidden and the routing back, computes the routed
sum (``Qwen38CpuMoE``) and writes it into the layer's persistent ``host_routed_input``, then the device adds it. A trace
cannot read or write the host, so a body with offloaded layers is captured as **segments**, cut at each offloaded
layer's host-routed MoE:

* **host-routed cut** (``Qwen38TTNNMoE.forward``, ``Qwen38HostRoutedExperts.cut``): the segment ends right after the
  layer's readback ops (``moe._host_routed_readback``: hidden + scores + indices packed into one UINT16 row-major
  tensor). The readback tensor stays allocated at its captured address: every replay of the segment rewrites it. The
  next segment starts with the shared expert's gate and reduce-scatter and adds ``moe.host_routed_input`` (persistent,
  written by the host between the two replays).
* **pause** (:meth:`Qwen38SegmentRecorder.pause`): a cut where the *caller* does host work (the decode step's PLE row
  between HEAD and TAIL). :meth:`Qwen38SegmentReplayer.run` returns there.

Capture (eager Python body, run once per graph form; every program must be compiled by an eager warm pass first)::

    recorder = Qwen38SegmentRecorder(mesh, cq_id=0)
    with experts.segmented(recorder), recorder.capture("label") as trace:   # experts: Qwen38HybridExperts
        ...body...                         # host-routed layers cut themselves
        recorder.pause("head")             # optional caller cuts
        ...body...
    # trace.trace_ids: len(trace.cuts) + 1 segments; trace.cuts[i] sits between segments i and i + 1

Replay::

    replayer = Qwen38SegmentReplayer(mesh, cq_id=0, wake=experts.wake)
    cursor = replayer.run(trace)           # segments up to the first pause (or the end), host-routed cuts serviced
    ...caller's host work...
    cursor = replayer.run(trace, cursor)   # == trace.segments at the end

Overlapped (``Qwen38SegmentRecorder(overlap=True)``, the replayer reading on a second queue): each host-routed layer
cuts twice, at its readback and right before the routed add; the shared expert, its gate and the reduce-scatter run
between, on the device, while the host reads (on the second queue, behind an event) and computes the routed sum.

Each host-routed cut costs: the blocking read of the readback (device 0's replica, ``rows x 5,184 B``, which waits for
the segment to finish), the CPU's routed sum, the TILE host image of its bf16 cast and one ``copy_host_to_device_tensor``.
The cut does exactly the host work of the eager host-routed forward (``moe.unpack_host_routed_readback``,
``moe.host_routed_image``), so a replay is bitwise the eager body.

Lifetime rules (the usual trace rules, segments add none): every tensor a segment reads that the host writes must exist
before the capture (``host_routed_input`` is allocated by the eager warm pass's ``prepare_host_routed``); tensors that
cross a cut are ordinary intermediates (allocated in one segment's capture, freed in a later one); nothing may be
allocated between the replays of one body.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import torch

import ttnn

HOST_ROUTED = "host-routed"
RESUME = "resume"
PAUSE = "pause"
CUT_KINDS = (HOST_ROUTED, RESUME, PAUSE)


class Qwen38SegmentError(RuntimeError):
    """A segmented capture or replay broke its contract."""


@dataclass
class Qwen38SegmentCut:
    """One cut between two segments.

    ``host-routed``: ``readback`` (device, written by the segment before the cut) -> ``routed(layer, hidden, indices,
    scores)`` on the host -> ``routed_input`` (device, read by the segment after it). ``resume`` (overlapped captures
    only): the same layer's second cut, right before the routed add; the segment between the two (the shared expert,
    its gate, the reduce-scatter) runs while the host reads and computes. ``pause``: the caller's work."""

    kind: str
    label: str
    layer: int | None = None  # flat MoE layer number (backbone 0..47, MTP 48)
    rows: int = 0
    readback: Any = None  # the captured readback, [1, 1, rows, 2592] UINT16 ROW_MAJOR (replicated)
    readback_local: Any = None  # device 0's replica of it (the host reads this one)
    routed_input: Any = None  # moe.host_routed_input: [1, 1, rows, 2560] bf16 TILE, hidden-sharded
    mapper: Any = None  # moe._host_routed_mapper: the routed sum's host image -> its shards
    routed: Callable[..., Any] | None = None  # the host routed callable (Qwen38HostRoutedExperts.routed)

    def __post_init__(self) -> None:
        if self.kind not in CUT_KINDS:
            raise ValueError(f"segment cut kind must be one of {CUT_KINDS}, got {self.kind!r}")


@dataclass
class Qwen38SegmentedTrace:
    """One captured body: ``trace_ids[i]`` runs before ``cuts[i]``; ``len(trace_ids) == len(cuts) + 1``."""

    label: str
    cq_id: int = 0
    trace_ids: list[int] = field(default_factory=list)
    cuts: list[Qwen38SegmentCut] = field(default_factory=list)
    capture_ns: int = 0
    released: bool = False

    @property
    def segments(self) -> int:
        return len(self.trace_ids)

    @property
    def host_routed_cuts(self) -> int:
        return sum(1 for cut in self.cuts if cut.kind == HOST_ROUTED)

    @property
    def overlapped(self) -> bool:
        return any(cut.kind == RESUME for cut in self.cuts)

    def pause_cursors(self) -> tuple[int, ...]:
        """The cursor :meth:`Qwen38SegmentReplayer.run` returns at each pause (the index of the segment after it)."""

        return tuple(index + 1 for index, cut in enumerate(self.cuts) if cut.kind == PAUSE)

    def layers(self) -> tuple[int, ...]:
        """The host-routed cuts' MoE layers, in replay order."""

        return tuple(cut.layer for cut in self.cuts if cut.kind == HOST_ROUTED)

    def validate(self) -> None:
        if self.released:
            raise Qwen38SegmentError(f"segmented trace {self.label!r} was released")
        if len(self.trace_ids) != len(self.cuts) + 1:
            raise Qwen38SegmentError(
                f"segmented trace {self.label!r}: {len(self.trace_ids)} segments for {len(self.cuts)} cuts"
            )

    def release(self, mesh_device) -> None:
        """Release the traces, then the readbacks they wrote (idempotent)."""

        if self.released:
            return
        for trace_id in self.trace_ids:
            ttnn.release_trace(mesh_device, trace_id)
        for cut in self.cuts:
            if cut.readback is not None:
                ttnn.deallocate(cut.readback)
                cut.readback = cut.readback_local = None
        self.released = True

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "segments": self.segments,
            "host_routed_cuts": self.host_routed_cuts,
            "overlapped": self.overlapped,
            "pauses": len(self.pause_cursors()),
            "layers": list(self.layers()),
            "capture_ms": self.capture_ns / 1e6,
        }


class Qwen38SegmentRecorder:
    """Captures a body as segments on ``cq_id``. One capture at a time; the host-routed MoE layers call
    :meth:`host_routed_cut` (through ``Qwen38HostRoutedExperts.cut``), the caller :meth:`pause`."""

    def __init__(
        self,
        mesh_device,
        *,
        cq_id: int = 0,
        overlap: bool = False,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        """``overlap``: cut each host-routed layer twice (readback | shared expert, gate, reduce-scatter | routed add),
        so a replayer reading on a second queue overlaps the host's read and routed sum with the shared expert."""

        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self.overlap = bool(overlap)
        self.clock_ns = clock_ns
        self._trace: Qwen38SegmentedTrace | None = None
        self._trace_id: int | None = None

    @property
    def capturing(self) -> bool:
        return self._trace is not None

    @contextmanager
    def capture(self, label: str) -> Iterator[Qwen38SegmentedTrace]:
        """Begin the first segment; on exit end the last one. A failure inside ends and releases every segment captured
        so far (the readbacks too) before it propagates."""

        if self._trace is not None:
            raise Qwen38SegmentError(f"segmented capture {label!r} inside {self._trace.label!r}")
        trace = Qwen38SegmentedTrace(label=label, cq_id=self.cq_id)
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

    def _abort(self, trace: Qwen38SegmentedTrace) -> None:
        """Best effort after a failure inside the capture: end and release the open segment, release the others."""

        if self._trace_id is not None:
            trace_id, self._trace_id = self._trace_id, None
            for step in (
                lambda: ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=self.cq_id),
                lambda: ttnn.release_trace(self.mesh_device, trace_id),
            ):
                try:
                    step()
                except BaseException:  # noqa: BLE001 -- the body's failure is the one that propagates
                    pass
        try:
            trace.release(self.mesh_device)
        except BaseException:  # noqa: BLE001
            pass

    def _split(self, cut: Qwen38SegmentCut) -> None:
        if self._trace is None or self._trace_id is None:
            raise Qwen38SegmentError(f"segment cut {cut.label!r} outside a segmented capture")
        trace_id, self._trace_id = self._trace_id, None
        ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=self.cq_id)
        self._trace.trace_ids.append(trace_id)
        self._trace.cuts.append(cut)
        self._trace_id = ttnn.begin_trace_capture(self.mesh_device, cq_id=self.cq_id)

    def pause(self, label: str) -> None:
        """A caller's cut: :meth:`Qwen38SegmentReplayer.run` returns to the caller here."""

        self._split(Qwen38SegmentCut(PAUSE, label))

    def host_routed_cut(self, moe, experts, readback) -> None:
        """``Qwen38HostRoutedExperts.cut``: called by ``Qwen38TTNNMoE.forward`` right after the host-routed readback's
        ops, in place of the host read. Keeps ``readback`` (its address is the cut's) and ends the segment."""

        routed_input = getattr(moe, "host_routed_input", None)
        if routed_input is None:
            raise Qwen38SegmentError(
                f"MoE layer {experts.layer}: host_routed_input is not allocated before the capture (run the body "
                "eagerly first: prepare_host_routed allocates it)"
            )
        self._split(
            Qwen38SegmentCut(
                HOST_ROUTED,
                f"moe layer {experts.layer}",
                layer=experts.layer,
                rows=int(moe.rows),
                readback=readback,
                readback_local=ttnn.get_device_tensors(readback)[0],
                routed_input=routed_input,
                mapper=moe._host_routed_mapper,
                routed=experts.routed,
            )
        )

    def host_routed_resume(self, moe, experts) -> None:
        """``Qwen38HostRoutedExperts.resume``: called right before the routed add; an overlapped capture ends the shared
        expert's segment here (the host's write of the routed sum goes between it and the add)."""

        if self.overlap:
            self._split(
                Qwen38SegmentCut(RESUME, f"moe layer {experts.layer} add", layer=experts.layer, rows=int(moe.rows))
            )


@dataclass
class Qwen38SegmentCounters:
    """Host time of the replays: enqueue of the segments, the blocking readback reads (they include the device
    time of the segment before the cut), the CPU's routed sums, the host images and the writes."""

    runs: int = 0
    segments: int = 0
    cuts: int = 0
    enqueue_ns: int = 0
    read_ns: int = 0
    routed_ns: int = 0
    image_ns: int = 0
    write_ns: int = 0

    def reset(self) -> None:
        self.runs = self.segments = self.cuts = 0
        self.enqueue_ns = self.read_ns = self.routed_ns = self.image_ns = self.write_ns = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "segments": self.segments,
            "cuts": self.cuts,
            "enqueue_ms": self.enqueue_ns / 1e6,
            "read_ms": self.read_ns / 1e6,
            "routed_ms": self.routed_ns / 1e6,
            "image_ms": self.image_ns / 1e6,
            "write_ms": self.write_ns / 1e6,
        }

    def per(self, units: int) -> dict[str, float]:
        """Per-unit (per token) milliseconds of each host phase."""

        units = max(1, int(units))
        return {
            "segments": self.segments / units,
            "cuts": self.cuts / units,
            "enqueue_ms": self.enqueue_ns / 1e6 / units,
            "read_ms": self.read_ns / 1e6 / units,
            "routed_ms": self.routed_ns / 1e6 / units,
            "image_ms": self.image_ns / 1e6 / units,
            "write_ms": self.write_ns / 1e6 / units,
        }


class Qwen38SegmentReplayer:
    """Replays segmented traces non-blocking on ``cq_id`` and services their host-routed cuts in between.

    ``wake`` (``Qwen38HybridExperts.wake``: the CPU workers' spin restart) is called as each segment that ends at a
    host-routed cut is enqueued, so the workers spin while the device runs up to the readback.

    A host-routed cut followed by its ``resume`` cut (an overlapped capture): the segment between them (the shared
    expert, gate, reduce-scatter) is enqueued right away; the readback is read on ``read_cq_id`` behind an event of the
    segment before the cut (a second queue: the read does not wait for the shared expert), the routed sum written on
    ``cq_id`` behind the shared expert's segment. With ``read_cq_id == cq_id`` the read waits for both segments."""

    def __init__(
        self,
        mesh_device,
        *,
        cq_id: int = 0,
        read_cq_id: int | None = None,
        wake: Callable[[], None] | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self.read_cq_id = cq_id if read_cq_id is None else read_cq_id
        self.wake = wake
        self.clock_ns = clock_ns
        self.counters = Qwen38SegmentCounters()
        self._routed_out: dict[int, torch.Tensor] = {}

    def run(self, trace: Qwen38SegmentedTrace, start: int = 0) -> int:
        """Replay from segment ``start`` to the next pause or the end; returns the next segment's index
        (``trace.segments`` at the end). Non-blocking past the last segment enqueued."""

        if trace.released:
            raise Qwen38SegmentError(f"segmented trace {trace.label!r} was released")
        if trace.cq_id != self.cq_id:
            raise Qwen38SegmentError(
                f"segmented trace {trace.label!r} was captured on cq {trace.cq_id}, not {self.cq_id}"
            )
        segments = len(trace.trace_ids)
        if not 0 <= start < segments:
            raise Qwen38SegmentError(f"segmented trace {trace.label!r}: cursor {start} outside [0, {segments})")
        counters = self.counters
        counters.runs += 1
        index = start
        while True:
            self._enqueue(trace.trace_ids[index])
            if index == segments - 1:
                return segments
            cut = trace.cuts[index]
            index += 1
            if cut.kind == PAUSE:
                return index
            if cut.kind != HOST_ROUTED:
                raise Qwen38SegmentError(
                    f"segmented trace {trace.label!r}: {cut.label!r} ({cut.kind}) without its read"
                )
            if self.wake is not None:
                self.wake()
            resume = trace.cuts[index] if index < len(trace.cuts) else None
            if resume is None or resume.kind != RESUME:
                self.service_host_routed(cut)
                continue
            # overlapped: the shared expert's segment goes in now; the read waits only for the segment before the cut
            event = None if self.read_cq_id == self.cq_id else ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
            self._enqueue(trace.trace_ids[index])
            index += 1
            if event is not None:
                ttnn.wait_for_event(self.read_cq_id, event)
            self.service_host_routed(cut, read_cq_id=self.read_cq_id)

    def _enqueue(self, trace_id) -> None:
        started = self.clock_ns()
        ttnn._ttnn_execute_trace(self.mesh_device, trace_id, cq_id=self.cq_id, blocking=False)
        self.counters.enqueue_ns += self.clock_ns() - started
        self.counters.segments += 1

    def service_host_routed(self, cut: Qwen38SegmentCut, *, read_cq_id: int | None = None) -> None:
        """Read the cut's readback (blocking: completes the segment before it), compute the routed sum on the host and
        write it into the cut's ``routed_input`` (queued on ``cq_id`` behind the segments enqueued so far)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
            host_routed_image,
            routed_host_sum,
            unpack_host_routed_readback,
        )

        counters, clock = self.counters, self.clock_ns
        started = clock()
        host = ttnn.to_torch(cut.readback_local, cq_id=self.cq_id if read_cq_id is None else read_cq_id)
        read = clock()
        hidden, indices, scores = unpack_host_routed_readback(host, cut.rows)
        out = self._routed_out.get(cut.rows)
        if out is None:
            out = self._routed_out[cut.rows] = torch.empty((cut.rows, hidden.shape[1]), dtype=torch.float32)
        routed = routed_host_sum(cut.routed, cut.layer, hidden, indices, scores, rows=cut.rows, out=out)
        computed = clock()
        image = host_routed_image(routed, cut.rows, cut.mapper)
        imaged = clock()
        ttnn.copy_host_to_device_tensor(image, cut.routed_input, cq_id=self.cq_id)
        written = clock()
        counters.cuts += 1
        counters.read_ns += read - started
        counters.routed_ns += computed - read
        counters.image_ns += imaged - computed
        counters.write_ns += written - imaged


class Qwen38SegmentedReplay:
    """A segmented trace without pauses as a trace handle for a driver that replays a whole body (the chunk driver's
    ``_run_chunk``): ``replay(blocking=)`` runs every segment and services its cuts; ``trace_ids`` lists its traces."""

    def __init__(self, trace: Qwen38SegmentedTrace, replayer: Qwen38SegmentReplayer) -> None:
        if trace.pause_cursors():
            raise Qwen38SegmentError(f"segmented trace {trace.label!r} has pauses: replay it with the replayer")
        self.trace = trace
        self.replayer = replayer

    @property
    def trace_ids(self) -> tuple[int, ...]:
        return tuple(self.trace.trace_ids)

    def replay(self, *, blocking: bool = False) -> None:
        end = self.replayer.run(self.trace)
        if end != self.trace.segments:
            raise Qwen38SegmentError(f"segmented trace {self.trace.label!r} stopped at segment {end}")
        if blocking:
            ttnn.synchronize_device(self.replayer.mesh_device)

    def __repr__(self) -> str:
        return f"Qwen38SegmentedReplay({self.trace.label!r}, segments={self.trace.segments})"


__all__ = [
    "CUT_KINDS",
    "HOST_ROUTED",
    "PAUSE",
    "RESUME",
    "Qwen38SegmentCounters",
    "Qwen38SegmentCut",
    "Qwen38SegmentError",
    "Qwen38SegmentRecorder",
    "Qwen38SegmentReplayer",
    "Qwen38SegmentedReplay",
    "Qwen38SegmentedTrace",
]
