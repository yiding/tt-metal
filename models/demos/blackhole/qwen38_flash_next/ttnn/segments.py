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

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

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
        so a replayer reading on a second queue overlaps the host's read and routed sum with the shared expert.

        ``cut_observer`` (settable; the chunk pipeline's region check) is called with every cut as it is made, before
        the segment ends."""

        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self.overlap = bool(overlap)
        self.clock_ns = clock_ns
        self.cut_observer: Callable[[Qwen38SegmentCut], None] | None = None
        # One-shot: called at the next cut between the end of the segment's capture and the begin of the next one (no
        # trace capture open: allocations there do not count in the trace buffers' DRAM high-water check).
        self.between_captures: Callable[[], None] | None = None
        # U20: the host-routed layers release their gathered hidden and routing before the resume cut (the chunk
        # pipeline's captures; moe.Qwen38HostRoutedExperts.release_before_resume)
        self.release_before_resume = False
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
        if self.cut_observer is not None:
            self.cut_observer(cut)
        trace_id, self._trace_id = self._trace_id, None
        ttnn.end_trace_capture(self.mesh_device, trace_id, cq_id=self.cq_id)
        self._trace.trace_ids.append(trace_id)
        self._trace.cuts.append(cut)
        hook, self.between_captures = self.between_captures, None
        if hook is not None:
            hook()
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


HOST_CUT_STAGING_ENV = "QWEN38_HOST_CUT_STAGING"


STAGING_PARTS = frozenset({"read", "image"})

HOST_CUT_PACKED_ENV = "QWEN38_HOST_CUT_PACKED"
# D13: the packed path is for decode-size cuts only. Read in place, a prefill-size readback (2048 rows) is slower than
# the unpack path (TTFT at 2000 tokens +30-40 ms in the tool, +185 ms in serve); decode, lanes and MTP verify cuts
# (<= 2 x 5 rows) are well under this limit. Both paths give the same bits.
HOST_CUT_PACKED_MAX_ROWS = 32


def host_cut_packed_from_env() -> bool:
    """``QWEN38_HOST_CUT_PACKED`` (default 1): a host-routed cut hands the readback's bits straight to the CPU MoE
    (``Qwen38CpuMoE.routed_packed``) instead of unpacking them first. 0 is the A/B switch; both give the same bits."""

    value = os.environ.get(HOST_CUT_PACKED_ENV, "").strip().lower()
    if value in ("", "1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{HOST_CUT_PACKED_ENV} must be 0 or 1, got {value!r}")


HOST_CUT_WARM_WRITE_ENV = "QWEN38_HOST_CUT_WARM_WRITE"


def host_cut_warm_write_from_env() -> bool:
    """``QWEN38_HOST_CUT_WARM_WRITE`` (default 1): while the CPU MoE workers compute an idle-caller call, the cut
    rewrites ``routed_input`` with the staged image (the previous sum) so the real write after the call runs warm. 0 is
    the A/B switch; the device adds the same sum either way."""

    value = os.environ.get(HOST_CUT_WARM_WRITE_ENV, "").strip().lower()
    if value in ("", "1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{HOST_CUT_WARM_WRITE_ENV} must be 0 or 1, got {value!r}")


HOST_CUT_DEFER_ENV = "QWEN38_HOST_CUT_DEFER"


def host_cut_defer_from_env() -> bool:
    """``QWEN38_HOST_CUT_DEFER`` (default 1, D43): a host-routed cut's bookkeeping that nothing on the device waits for
    (the expert cache's observation of the routed ids, its ``routed_done``; a tool's per-call record) runs right after
    the next segment is enqueued (:meth:`Qwen38SegmentReplayer.defer`), under the device's work, instead of between the
    readback and the write. 0 is the A/B switch; the device reads the same bytes either way."""

    value = os.environ.get(HOST_CUT_DEFER_ENV, "").strip().lower()
    if value in ("", "1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{HOST_CUT_DEFER_ENV} must be 0 or 1, got {value!r}")


CUT_TRACE_ENV = "QWEN38_CUT_TRACE"
# One record per host-routed cut (perf_counter_ns): the cut's segment enqueued, the shared expert's segment enqueued
# (overlapped captures), the read issued / returned, the CPU MoE kernel call's start / end (a tool's hook), the routed
# sum returned, the image done, the write returned, the next segment enqueued.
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
)


def cut_trace_from_env() -> bool:
    return os.environ.get(CUT_TRACE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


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


def cut_trace_summary(records: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Median / mean microseconds of each span of the cut trace, by row count (complete records only; the kernel spans
    are left out when no kernel hook ran)."""

    index = {name: i for i, name in enumerate(CUT_TRACE_FIELDS)}
    by_rows: dict[int, list[Sequence[int]]] = {}
    for record in records:
        if record[index["next_enqueued"]] and record[index["read_issued"]]:
            by_rows.setdefault(int(record[1]), []).append(record)
    result: dict[str, Any] = {}
    for rows, group in sorted(by_rows.items()):
        entry: dict[str, Any] = {"cuts": len(group)}
        for name, start, end in CUT_TRACE_SPANS:
            values = sorted(
                (r[index[end]] - r[index[start]]) / 1e3 for r in group if r[index[start]] and r[index[end]]
            )
            if values:
                entry[name] = {
                    "median_us": round(values[len(values) // 2], 2),
                    "mean_us": round(sum(values) / len(values), 2),
                }
        result[str(rows)] = entry
    return result


def host_cut_staging_from_env() -> frozenset[str]:
    """The staged parts of the replayer's host-routed cuts (:class:`Qwen38HostRoutedStaging`): ``QWEN38_HOST_CUT_STAGING``
    = ``1`` both (default), ``0`` none (the pre-W32 path: ``ttnn.to_torch`` reads and ``host_routed_image`` images),
    ``read`` or ``image`` one of them (the A/B switches)."""

    value = os.environ.get(HOST_CUT_STAGING_ENV, "").strip().lower()
    if value in ("", "1", "true", "yes", "on"):
        return STAGING_PARTS
    if value in ("0", "false", "no", "off"):
        return frozenset()
    if value in STAGING_PARTS:
        return frozenset({value})
    raise ValueError(f"{HOST_CUT_STAGING_ENV} must be 0, 1, read or image, got {value!r}")


def _host_shard_bytes(host_tensor, column: int) -> torch.Tensor:
    """A writable uint8 view of one shard of a host tensor's storage (no copy)."""

    return torch.from_dlpack(host_tensor.host_buffer().get_shard(ttnn.MeshCoordinate(0, column)))


@dataclass
class _StagedImage:
    routed_input: Any  # kept so the dict key (its id) cannot be reused by another tensor
    image: Any  # the persistent host TILE image (host_routed_image's spec)
    copies: list  # (destination view in the image, row start, rows, column start, columns, column tiles)
    verified: bool = False
    fallback: bool = False
    shards: int = 0
    pointers: Any = None  # D13: ctypes array of the shards' storage addresses (the C image writer's destinations)


HOST_CUT_IMAGE_ENV = "QWEN38_HOST_CUT_IMAGE"


def host_cut_image_from_env() -> str:
    """``QWEN38_HOST_CUT_IMAGE``: how the staged image is written: ``c`` (default, D13: one C call writes the bf16 tiles
    straight from the routed sum, ``bf4_moe.cpp`` ``q38_tile_image``) or ``torch`` (W32's strided copies). Same bytes."""

    value = os.environ.get(HOST_CUT_IMAGE_ENV, "").strip().lower()
    if value in ("", "c"):
        return "c"
    if value == "torch":
        return "torch"
    raise ValueError(f"{HOST_CUT_IMAGE_ENV} must be c or torch, got {value!r}")


def _tile_image_function():
    """``q38_tile_image`` of the CPU MoE library, or None when it cannot be loaded (the torch copies then)."""

    try:
        from models.demos.blackhole.qwen38_flash_next.cpu.moe import _lib

        return _lib().q38_tile_image
    except Exception as error:  # noqa: BLE001 (no compiler / library: the torch path is the same bytes)
        from loguru import logger

        logger.warning(f"host-routed image staging: the C image writer is unavailable ({error}); using torch copies")
        return None


class Qwen38HostRoutedStaging:
    """Persistent host buffers for the replayer's host-routed cuts (W32).

    * **read**: one host tensor per readback row count; each cut reads its readback into it with
      ``ttnn.copy_device_to_host_tensor`` and the unpack takes a zero-copy view of its storage (``ttnn.to_torch``
      allocated a host tensor and converted it to a fresh torch tensor on every cut). The view is valid until the next
      read of the same row count; the cut consumes it (the routed sum) before the next cut reads.
    * **write**: one host TILE image per ``routed_input`` (the same spec as ``host_routed_image``: bf16, each device's
      hidden shard); each cut writes the routed sum's bf16 cast straight into the image's tile positions (D13: one C
      call, ``bf4_moe.cpp`` ``q38_tile_image``, ``QWEN38_HOST_CUT_IMAGE``; W32: one strided ``copy_`` per 16-row face
      band and shard: the fp32 -> bf16 cast is torch's round-to-nearest-even, as
      ``routed.to(torch.bfloat16)``) and copies the image to the device. The padding rows keep the zeros of the image's
      first build. The first image of every ``routed_input`` is checked byte for byte against ``host_routed_image``;
      a mismatch (an unexpected layout) puts that input back on ``host_routed_image`` for good.

    The image is rewritten in place for the next cut of the same input: that cut reads a readback the device writes
    after this image's write on the same command queue (in order), so the previous transfer is complete by then."""

    def __init__(self, image_writer: str | None = None) -> None:
        self._reads: dict[int, tuple[Any, torch.Tensor]] = {}
        self._images: dict[int, _StagedImage] = {}
        self.fallback_inputs = 0
        self.image_writer = host_cut_image_from_env() if image_writer is None else image_writer
        self._tile_image = _tile_image_function() if self.image_writer == "c" else None

    def read(self, local, rows: int, cq_id: int) -> torch.Tensor:
        """Read ``local`` (device 0's replica of a host-routed readback) into the persistent host tensor for ``rows``;
        returns its storage as ``[1, 1, rows, HOST_ROUTED_READBACK_WIDTH]`` int16 (the uint16 bits)."""

        entry = self._reads.get(rows)
        if entry is None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HOST_ROUTED_READBACK_WIDTH

            host = local.cpu(blocking=True, cq_id=cq_id)
            raw = _host_shard_bytes(host, 0)
            expected = rows * HOST_ROUTED_READBACK_WIDTH * 2
            if raw.numel() != expected:
                raise Qwen38SegmentError(f"host-routed readback staging: {raw.numel()} B for {rows} rows, expected {expected}")
            view = raw.view(torch.int16).view(1, 1, rows, HOST_ROUTED_READBACK_WIDTH)
            reference = ttnn.to_torch(host)
            if not torch.equal(view.view(torch.uint16).to(torch.int32), reference.to(torch.int32).reshape(view.shape) & 0xFFFF):
                raise Qwen38SegmentError("host-routed readback staging: the storage view differs from ttnn.to_torch")
            self._reads[rows] = (host, view)
            return view
        host, view = entry
        ttnn.copy_device_to_host_tensor(local, host, blocking=True, cq_id=cq_id)
        return view

    def _image_entry(self, cut: Qwen38SegmentCut) -> _StagedImage:
        entry = self._images.get(id(cut.routed_input))
        if entry is not None and entry.routed_input is cut.routed_input:
            return entry
        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, host_routed_image

        rows = cut.rows
        image = host_routed_image(torch.zeros((rows, HIDDEN_SIZE), dtype=torch.float32), rows, cut.mapper)
        shards = int(image.host_buffer().shape()[1])
        columns = HIDDEN_SIZE // shards
        row_tiles = -(-rows // ttnn.TILE_SIZE)
        column_tiles = columns // ttnn.TILE_SIZE
        copies = []
        for shard in range(shards):
            data = _host_shard_bytes(image, shard).view(torch.bfloat16)
            if data.numel() != row_tiles * column_tiles * ttnn.TILE_SIZE * ttnn.TILE_SIZE:
                raise Qwen38SegmentError(
                    f"host-routed image staging: shard {shard} holds {data.numel()} elements for {rows} x {columns}"
                )
            # [row tile, column tile, face row, face column, row in face, column in face]
            tiles = data.view(row_tiles, column_tiles, 2, 2, 16, 16)
            for band in range(-(-rows // 16)):
                start, count = band * 16, min(16, rows - band * 16)
                copies.append((tiles[band // 2, :, band % 2, :, :count, :], start, count, shard * columns, columns, column_tiles))
        entry = _StagedImage(routed_input=cut.routed_input, image=image, copies=copies, shards=shards)
        if self._tile_image is not None:
            import ctypes

            entry.pointers = (ctypes.c_void_p * shards)(
                *(_host_shard_bytes(image, shard).data_ptr() for shard in range(shards))
            )
        self._images[id(cut.routed_input)] = entry
        return entry

    def image(self, routed: torch.Tensor, cut: Qwen38SegmentCut):
        """The host image of ``routed`` (``[rows, 2560]`` fp32) for ``cut.routed_input``: the persistent staged image
        rewritten in place (or ``host_routed_image``'s for an input that failed its check)."""

        entry = self._image_entry(cut)
        if entry.fallback:
            return _moe_module().host_routed_image(routed, cut.rows, cut.mapper)
        if entry.pointers is not None and routed.dtype == torch.float32 and routed.is_contiguous():
            if self._tile_image(routed.data_ptr(), cut.rows, entry.shards, entry.pointers) != 0:
                raise Qwen38SegmentError(f"host-routed image staging: q38_tile_image failed ({cut.label})")
        else:
            for destination, start, count, column, columns, column_tiles in entry.copies:
                source = routed[start : start + count, column : column + columns]
                destination.copy_(source.reshape(count, column_tiles, 2, 16).permute(1, 2, 0, 3))
        if not entry.verified:
            reference = _moe_module().host_routed_image(routed, cut.rows, cut.mapper)
            shards = int(reference.host_buffer().shape()[1])
            entry.verified = True
            if not all(
                torch.equal(_host_shard_bytes(entry.image, shard), _host_shard_bytes(reference, shard))
                for shard in range(shards)
            ):
                entry.fallback = True
                self.fallback_inputs += 1
                from loguru import logger

                logger.warning(
                    f"host-routed image staging differs from host_routed_image ({cut.label}): that input stays on it"
                )
                return reference
        return entry.image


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


_MOE = None


def _moe_module():
    """``ttnn/moe.py`` (imported lazily: it imports this module), cached for the cut's hot path."""

    global _MOE
    if _MOE is None:
        from models.demos.blackhole.qwen38_flash_next.ttnn import moe

        _MOE = moe
    return _MOE


class Qwen38SegmentReplayer:
    """Replays segmented traces non-blocking on ``cq_id`` and services their host-routed cuts in between.

    ``wake`` (``Qwen38HybridExperts.wake``: the CPU workers' spin restart) is called as each segment that ends at a
    host-routed cut is enqueued, so the workers spin while the device runs up to the readback.

    A host-routed cut followed by its ``resume`` cut (an overlapped capture): the segment between them (the shared
    expert, gate, reduce-scatter) is enqueued right away; the readback is read on ``read_cq_id`` behind an event of the
    segment before the cut (a second queue: the read does not wait for the shared expert), the routed sum written on
    ``cq_id`` behind the shared expert's segment. With ``read_cq_id == cq_id`` the read waits for both segments (and a
    ``between`` callback is called after the read, so the read does not wait for what it queues)."""

    def __init__(
        self,
        mesh_device,
        *,
        cq_id: int = 0,
        read_cq_id: int | None = None,
        wake: Callable[[], None] | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        staging: bool | None = None,
    ) -> None:
        """``staging`` (default ``QWEN38_HOST_CUT_STAGING``, on): the cuts read into and write from persistent host
        buffers (:class:`Qwen38HostRoutedStaging`)."""

        self.mesh_device = mesh_device
        self.cq_id = cq_id
        self.read_cq_id = cq_id if read_cq_id is None else read_cq_id
        self.wake = wake
        self.clock_ns = clock_ns
        self.counters = Qwen38SegmentCounters()
        self._routed_out: dict[int, torch.Tensor] = {}
        if staging is None:
            parts = host_cut_staging_from_env()
        else:
            parts = STAGING_PARTS if staging else frozenset()
        self.staging = Qwen38HostRoutedStaging() if parts else None
        self.staged_read = "read" in parts
        self.staged_image = "image" in parts
        # D11: cuts whose routed callable has ``packed`` (the CPU MoE) skip the readback's unpack
        self.packed = host_cut_packed_from_env()
        # D13: warm the write path while the CPU MoE computes (``_warm_write``)
        self.warm_write = host_cut_warm_write_from_env()
        # D43: the cuts' deferred bookkeeping (``defer``), run once the next segment is enqueued
        self.defer_bookkeeping = host_cut_defer_from_env()
        self._deferred: list[Callable[[], None]] = []
        # D13: per-cut host timestamps (``QWEN38_CUT_TRACE=1`` or a tool sets a list): see ``CUT_TRACE_FIELDS``
        self.cut_trace: list[list[int]] | None = [] if cut_trace_from_env() else None
        # a tool's ``() -> (start_ns, end_ns)`` of the CPU MoE's last kernel call (``Qwen38CpuMoE.last_call_ns``)
        self.cut_trace_kernel: Callable[[], tuple[int, int]] | None = None
        self._trace_pending: list[int] | None = None
        self._enqueued_ns = 0
        # M5 C2: called as ``hook(trace)`` before a trace with host-routed cuts is replayed from its first segment
        # while no other replay is running on this replayer (so no host-routed cut is outstanding): the expert
        # cache's pass boundary (``expert_cache.Qwen38ExpertCache.boundary``)
        self.pass_hooks: list[Callable[[Qwen38SegmentedTrace], None]] = []
        # M5 C6: called by :meth:`pass_tail` (a pass driver, once a decode pass's last device work is enqueued and
        # before its final readback): the expert cache's tail (``expert_cache.Qwen38ExpertCache.pass_tail``)
        self.tail_hooks: list[Callable[[], None]] = []
        self._depth = 0

    def run(
        self, trace: Qwen38SegmentedTrace, start: int = 0, *, between: Callable[[], None] | None = None
    ) -> int:
        """Replay from segment ``start`` to the next pause or the end; returns the next segment's index
        (``trace.segments`` at the end). Non-blocking past the last segment enqueued.

        ``between`` (the chunk pipeline) is called at every host-routed cut once the cut's segments are queued (an
        overlapped cut's shared-expert segment too) and before the readback is read: what it queues on ``cq_id`` runs
        on the device while the host reads and sums (the read waits only for the segment before the cut when it runs
        on a second queue), and ahead of the routed write."""

        if trace.released:
            raise Qwen38SegmentError(f"segmented trace {trace.label!r} was released")
        if trace.cq_id != self.cq_id:
            raise Qwen38SegmentError(
                f"segmented trace {trace.label!r} was captured on cq {trace.cq_id}, not {self.cq_id}"
            )
        segments = len(trace.trace_ids)
        if not 0 <= start < segments:
            raise Qwen38SegmentError(f"segmented trace {trace.label!r}: cursor {start} outside [0, {segments})")
        if start == 0 and self._depth == 0 and self.pass_hooks and trace.host_routed_cuts:
            for hook in self.pass_hooks:
                hook(trace)
        self._depth += 1
        try:
            cursor = self._run(trace, start, between)
        finally:
            self._depth -= 1
        if self._deferred:
            self.flush_deferred()
        return cursor

    def defer(self, work: Callable[[], None]) -> bool:
        """D43: queue a cut's host bookkeeping that nothing on the device waits for; it runs right after the next segment
        is enqueued (the device runs that segment meanwhile), before any later readback is read, and at the latest when
        the replay returns. ``work`` may read the cut's readback view: the next read into it comes after the flush.
        Returns False (nothing queued: the caller runs ``work`` itself) with ``QWEN38_HOST_CUT_DEFER=0``."""

        if not self.defer_bookkeeping:
            return False
        self._deferred.append(work)
        return True

    def flush_deferred(self) -> None:
        """Run the deferred bookkeeping, in the order it was queued."""

        while self._deferred:
            work, self._deferred = self._deferred, []
            for item in work:
                item()

    def pass_tail(self) -> None:
        """A decode pass's last device work is enqueued and its final readback comes next (the pass driver's call):
        the tail hooks run (host work and side-queue writes that overlap the device's remaining work)."""

        if self._depth == 0:
            for hook in self.tail_hooks:
                hook()

    def _run(self, trace: Qwen38SegmentedTrace, start: int, between: Callable[[], None] | None) -> int:
        segments = len(trace.trace_ids)
        counters = self.counters
        counters.runs += 1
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
            if cut.kind != HOST_ROUTED:
                raise Qwen38SegmentError(
                    f"segmented trace {trace.label!r}: {cut.label!r} ({cut.kind}) without its read"
                )
            if self.cut_trace is not None:
                self._trace_cut_start(cut)
            if self.wake is not None:
                self.wake()
            resume = trace.cuts[index] if index < len(trace.cuts) else None
            if resume is None or resume.kind != RESUME:
                if between is None:
                    self.service_host_routed(cut)
                    continue
                event = None if self.read_cq_id == self.cq_id else ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
                between()
                if event is not None:
                    ttnn.wait_for_event(self.read_cq_id, event)
                self.service_host_routed(cut, read_cq_id=self.read_cq_id)
                continue
            # overlapped: the shared expert's segment goes in now; the read waits only for the segment before the cut
            event = None if self.read_cq_id == self.cq_id else ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
            self._enqueue(trace.trace_ids[index])
            index += 1
            if self.cut_trace is not None:
                self.cut_trace[-1][CUT_TRACE_FIELDS.index("shared_enqueued")] = self._enqueued_ns
            if event is None:
                # one queue (U22): a read queued behind ``between``'s work would wait for it, so read first (behind the
                # shared expert) and queue ``between`` before the host's routed sum: the device runs it meanwhile
                self.service_host_routed(cut, read_cq_id=self.read_cq_id, after_read=between)
                continue
            if between is not None:
                between()
            ttnn.wait_for_event(self.read_cq_id, event)
            self.service_host_routed(cut, read_cq_id=self.read_cq_id)

    def _enqueue(self, trace_id) -> None:
        started = self.clock_ns()
        ttnn._ttnn_execute_trace(self.mesh_device, trace_id, cq_id=self.cq_id, blocking=False)
        ended = self.clock_ns()
        self.counters.enqueue_ns += ended - started
        self.counters.segments += 1
        if self.cut_trace is not None:
            self._enqueued_ns = ended
            pending = self._trace_pending
            if pending is not None:
                pending[CUT_TRACE_FIELDS.index("next_enqueued")] = ended
                self._trace_pending = None

    def _warm_write(self, cut: Qwen38SegmentCut) -> Callable[[], None] | None:
        """D13: the cut's write path, run once while the CPU MoE workers compute (``during``): the staged image (the
        previous routed sum of this input) written to ``routed_input`` on ``cq_id``. The real write follows on the same
        queue before the segment that reads it is enqueued, so the device only ever adds the new sum; this write just
        brings the host's write path into this thread's caches (the cut's write: ~23 -> ~9 us)."""

        if not self.staged_image:
            return None
        entry = self.staging._images.get(id(cut.routed_input))
        if entry is None or entry.routed_input is not cut.routed_input or not entry.verified or entry.fallback:
            return None
        image, target, cq_id = entry.image, cut.routed_input, self.cq_id
        return lambda: ttnn.copy_host_to_device_tensor(image, target, cq_id=cq_id)

    def _trace_cut_start(self, cut: Qwen38SegmentCut) -> None:
        record = [0] * len(CUT_TRACE_FIELDS)
        record[0], record[1], record[2] = int(cut.layer), int(cut.rows), self._enqueued_ns
        self.cut_trace.append(record)
        self._trace_pending = None

    def service_host_routed(
        self,
        cut: Qwen38SegmentCut,
        *,
        read_cq_id: int | None = None,
        after_read: Callable[[], None] | None = None,
    ) -> None:
        """Read the cut's readback (blocking: completes the segment before it), compute the routed sum on the host and
        write it into the cut's ``routed_input`` (queued on ``cq_id`` behind the segments enqueued so far).
        ``after_read`` is called right after the read (before the routed sum)."""

        if self._deferred:  # D43: a deferred cut's bookkeeping may still read its readback view: before this read
            self.flush_deferred()
        moe = _moe_module()
        counters, clock = self.counters, self.clock_ns
        staging = self.staging
        read_cq = self.cq_id if read_cq_id is None else read_cq_id
        started = clock()
        if self.staged_read:
            host = staging.read(cut.readback_local, cut.rows, read_cq)
        else:
            host = ttnn.to_torch(cut.readback_local, cq_id=read_cq)
        read = clock()
        if after_read is not None:
            after_read()
            started += clock() - read  # the read's time without the callback's
            read = clock()
        out = self._routed_out.get(cut.rows)
        if out is None:
            out = self._routed_out[cut.rows] = torch.empty((cut.rows, moe.HIDDEN_SIZE), dtype=torch.float32)
        packed = getattr(cut.routed, "packed", None) if self.packed and cut.rows <= HOST_CUT_PACKED_MAX_ROWS else None
        if packed is not None and host.element_size() == 2 and host.is_contiguous():
            # D11: the CPU MoE reads the readback's bits in place (no unpack): the same bits as below
            during = self._warm_write(cut) if self.warm_write else None
            if during is None:
                routed = packed(cut.layer, host, cut.rows, out)
            else:
                routed = packed(cut.layer, host, cut.rows, out, during=during)
        else:
            hidden, indices, scores = moe.unpack_host_routed_readback(host, cut.rows)
            routed = moe.routed_host_sum(cut.routed, cut.layer, hidden, indices, scores, rows=cut.rows, out=out)
        computed = clock()
        image = staging.image(routed, cut) if self.staged_image else moe.host_routed_image(routed, cut.rows, cut.mapper)
        imaged = clock()
        ttnn.copy_host_to_device_tensor(image, cut.routed_input, cq_id=self.cq_id)
        written = clock()
        if self.cut_trace is not None and self.cut_trace:
            record = self.cut_trace[-1]
            kernel = self.cut_trace_kernel() if self.cut_trace_kernel is not None else (0, 0)
            record[4:10] = [started, read, kernel[0], kernel[1], computed, imaged]
            record[10] = written
            self._trace_pending = record
        counters.cuts += 1
        counters.read_ns += read - started
        counters.routed_ns += computed - read
        counters.image_ns += imaged - computed
        counters.write_ns += written - imaged
        if self._depth == 0 and self._deferred:  # serviced outside a replay: nothing else would flush it
            self.flush_deferred()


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


# ------------------------------------------------------------------------------------------- untracked eager regions
#
# With TT_METAL_TRACE_ALLOC_TRACKING=1 (the traced chain requires it), every device buffer allocated while traces are
# registered is inserted into *each* registered trace's unsafe-id set, and every deallocation erased from each
# (``AllocatorImpl::record_allocation_if_unsafe`` / ``record_deallocation``): O(registered traces) per buffer.  The
# segmented hybrid chain registers hundreds of traces (TP1: 4 residues x 76 decode segments + the chunk traces), so an
# eager body that allocates thousands of intermediates (the streamed prefill's layer loop) pays that per buffer.  The
# tracker's ids are only read by ``verify_before_replay``; the chain verifies once after its captures and replays
# raw afterwards.  An eager body that frees everything it allocates before any replay can skip the accounting
# (``corruptible_allocation_scope``) -- :class:`Qwen38UntrackedEagerScope` does, and checks that contract.

STREAMED_PREFILL_TRACKED_ENV = "QWEN38_STREAMED_PREFILL_TRACKED"
UNTRACKED_SCOPE_BLOCKS_ENV = "QWEN38_UNTRACKED_SCOPE_BLOCKS"
SNAPSHOT_BUFFER_TYPES = ("DRAM", "L1", "L1_SMALL")


def untracked_scope_blocks_from_env() -> bool:
    """``QWEN38_UNTRACKED_SCOPE_BLOCKS=1``: the untracked eager scope also compares the allocated block tables (the
    debug check).  Default: the allocated bytes per bank only -- the block tables cost a Python walk of every
    allocated block twice per streamed prefill (TS2: ~22 ms at seqs 1, ~50 ms at seqs 4)."""

    value = os.environ.get(UNTRACKED_SCOPE_BLOCKS_ENV, "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{UNTRACKED_SCOPE_BLOCKS_ENV} must be 0 or 1, got {value!r}")


def streamed_prefill_tracked_from_env() -> bool:
    """``QWEN38_STREAMED_PREFILL_TRACKED=1``: the traced chain's streamed prefill keeps the tracker's per-buffer
    accounting (the A/B and debug switch).  Default: it runs in a :class:`Qwen38UntrackedEagerScope`."""

    value = os.environ.get(STREAMED_PREFILL_TRACKED_ENV, "").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return False
    if value in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"{STREAMED_PREFILL_TRACKED_ENV} must be 0 or 1, got {value!r}")


def allocation_snapshot(mesh_device, *, blocks: bool = True) -> dict[str, tuple[int, frozenset | None]]:
    """Per buffer type (DRAM, L1, L1 small): the allocator's allocated bytes per bank and, with ``blocks``, its
    allocated blocks ``(address, size)`` (the memory view's block table)."""

    snapshot: dict[str, tuple[int, frozenset | None]] = {}
    for name in SNAPSHOT_BUFFER_TYPES:
        view = ttnn.get_memory_view(mesh_device, getattr(ttnn.BufferType, name))
        allocated = None
        if blocks:
            allocated = frozenset(
                (int(block["address"]), int(block["size"]))
                for block in view.block_table
                if block.get("allocated") == "yes"
            )
        snapshot[name] = (int(view.total_bytes_allocated_per_bank), allocated)
    return snapshot


def allocation_differences(before: dict, after: dict, *, limit: int = 4) -> list[str]:
    """What changed between two :func:`allocation_snapshot` results (empty: the same allocations)."""

    differences = []
    for name, (bytes_before, blocks_before) in before.items():
        bytes_after, blocks_after = after[name]
        if bytes_after != bytes_before:
            differences.append(f"{name}: {bytes_after - bytes_before:+d} B allocated per bank")
        if blocks_before is not None and blocks_after is not None and blocks_after != blocks_before:
            added = sorted(blocks_after - blocks_before)
            removed = sorted(blocks_before - blocks_after)
            differences.append(
                f"{name}: {len(added)} block(s) allocated (address, size) {added[:limit]}, "
                f"{len(removed)} freed {removed[:limit]}"
            )
    return differences


def _live_unsafe_ids() -> int | None:
    try:
        from ttnn._ttnn.operations.trace import get_all_unsafe_tracked_ids
    except ImportError:  # a ttnn without the tracker
        return None
    return len(get_all_unsafe_tracked_ids())


class Qwen38UntrackedEagerScope:
    """An eager region whose allocations the trace allocation tracker does not account
    (``ttnn.tools.trace_allocation_tracker.corruptible_allocation_scope``), with the checks that keep it safe.

    Contract: nothing allocated inside the scope is alive at a trace replay -- the body replays no trace and frees
    everything it allocates by its end (the caller runs any replay, e.g. the alignment steps' forced decode steps,
    before entering the scope).  Checked:

    * while active, ``ttnn._ttnn_execute_trace`` (every replay: the raw ones, ``ttnn.execute_trace``'s and
      :class:`Qwen38SegmentReplayer`'s) raises :class:`Qwen38SegmentError` instead of replaying;
    * at exit (the body did not raise): the allocated bytes per bank of DRAM, L1 and L1 small equal the entry
      snapshot's, else :class:`Qwen38SegmentError`.  Any allocation the body leaves alive adds bytes, so a leak is
      caught unless the body also frees pre-existing buffers of exactly the same bytes per bank of that buffer type
      (e.g. a persistent tensor replaced by a same-size one at another address).  ``blocks=True`` (or
      ``QWEN38_UNTRACKED_SCOPE_BLOCKS=1``) also compares the allocated blocks ``(address, size)``, which catches that
      too; it walks every allocated block twice (O(blocks) Python), so it is the debug check, not the default.

    ``blocks``: None reads ``QWEN38_UNTRACKED_SCOPE_BLOCKS``.  ``enabled=False`` is a pass-through (no snapshot, no scope).  ``stats``: the live unsafe ids at entry (a non-zero
    count keeps every deallocation's O(traces) erase, scope or not), the checks and their host time.

    ``allowed_trace_ids`` (W25): traces the body may replay -- the streamed prefill's slab bodies
    (``slab_traces.Qwen38SlabTraces``), whose scratch lives in an arena reserved for them for the chain's life, so no
    allocation made inside the scope can be where they write."""

    def __init__(
        self,
        mesh_device,
        *,
        label: str = "eager",
        enabled: bool = True,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        allowed_trace_ids: Sequence[Any] = (),
        blocks: bool | None = None,
    ) -> None:
        self.mesh_device = mesh_device
        self.blocks = untracked_scope_blocks_from_env() if blocks is None else bool(blocks)
        self.allowed_trace_ids = frozenset(allowed_trace_ids)
        self.label = label
        self.enabled = bool(enabled)
        self.clock_ns = clock_ns
        self.entry: dict | None = None
        self.active = False
        self._replay: Callable[..., Any] | None = None
        self.stats: dict[str, Any] = {
            "label": label,
            "enabled": self.enabled,
            "live_unsafe_ids_at_entry": None,
            "checks": 0,
            "check_ms": 0.0,
            "check": "blocks" if self.blocks else "bytes",
        }

    # the tracker's thread-local scope stack (a no-op without TT_METAL_TRACE_ALLOC_TRACKING=1)
    def _push(self) -> None:
        from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING

        if TRACE_ALLOC_TRACKING:
            from ttnn._ttnn.operations.trace import push_corruptible_allocation_scope

            push_corruptible_allocation_scope(self.mesh_device)

    def _pop(self) -> None:
        from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING

        if TRACE_ALLOC_TRACKING:
            from ttnn._ttnn.operations.trace import pop_corruptible_allocation_scope

            pop_corruptible_allocation_scope(self.mesh_device)

    def _refuse_replay(self, mesh_device, trace_id, *args, **kwargs) -> None:
        if trace_id in self.allowed_trace_ids:
            self.stats["allowed_replays"] = self.stats.get("allowed_replays", 0) + 1
            return self._replay(mesh_device, trace_id, *args, **kwargs)
        raise Qwen38SegmentError(
            f"trace replay {trace_id!r} inside the untracked eager scope {self.label!r}: run replays before or after it"
        )

    def check(self, where: str) -> None:
        """Raise unless the allocations (bytes per bank; with ``blocks`` the blocks too) equal the entry snapshot's."""

        started = self.clock_ns()
        differences = allocation_differences(self.entry, allocation_snapshot(self.mesh_device, blocks=self.blocks))
        self.stats["checks"] += 1
        self.stats["check_ms"] += (self.clock_ns() - started) / 1e6
        if differences:
            raise Qwen38SegmentError(
                f"untracked eager scope {self.label!r}: allocations made inside it are alive {where} "
                f"({'; '.join(differences)})"
            )

    def __enter__(self) -> "Qwen38UntrackedEagerScope":
        if not self.enabled:
            return self
        if self.active or self.entry is not None:
            raise Qwen38SegmentError(f"untracked eager scope {self.label!r} entered twice")
        started = self.clock_ns()
        self.stats["live_unsafe_ids_at_entry"] = _live_unsafe_ids()
        self.entry = allocation_snapshot(self.mesh_device, blocks=self.blocks)
        self.stats["check_ms"] += (self.clock_ns() - started) / 1e6
        self._push()
        self._replay, ttnn._ttnn_execute_trace = ttnn._ttnn_execute_trace, self._refuse_replay
        self.active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self.enabled:
            return False
        self.active = False
        ttnn._ttnn_execute_trace, self._replay = self._replay, None
        self._pop()
        if exc_type is None:
            self.check("after the scope")
        return False

    def summary(self) -> dict[str, Any]:
        return {**self.stats, "check_ms": round(self.stats["check_ms"], 2)}


__all__ = [
    "CUT_KINDS",
    "HOST_CUT_STAGING_ENV",
    "HOST_CUT_PACKED_MAX_ROWS",
    "HOST_ROUTED",
    "PAUSE",
    "RESUME",
    "SNAPSHOT_BUFFER_TYPES",
    "STREAMED_PREFILL_TRACKED_ENV",
    "UNTRACKED_SCOPE_BLOCKS_ENV",
    "Qwen38SegmentCounters",
    "Qwen38HostRoutedStaging",
    "Qwen38SegmentCut",
    "Qwen38SegmentError",
    "Qwen38SegmentRecorder",
    "Qwen38SegmentReplayer",
    "Qwen38SegmentedReplay",
    "Qwen38SegmentedTrace",
    "Qwen38UntrackedEagerScope",
    "allocation_differences",
    "allocation_snapshot",
    "host_cut_staging_from_env",
    "STAGING_PARTS",
    "streamed_prefill_tracked_from_env",
    "untracked_scope_blocks_from_env",
]
