# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device gates of the segmented traces (ttnn/segments.py) and their cut in the host-routed MoE.

* the recorder: segment / cut layout, pauses, the failure path releases every captured segment;
* the replayer: per host-routed cut the segment is enqueued, the CPU woken, the readback read, the routed sum computed,
  its host image written behind the segment, then the next segment; a pause returns to the caller;
* ``Qwen38TTNNMoE.forward`` with a cut: no host read, the readback kept (the cut owns it), the routed add reads the
  host-written ``host_routed_input``; the eager form's host work is the replay's (same unpack, same image);
* ``Qwen38HybridExperts.segmented``: offloaded layers get the recorder's cut, resident layers nothing;
* ``Qwen38TTNNTextModel.capture_decode_segmented``: HEAD | pause | TAIL + epilogue in one capture;
* the chain's segmented HEAD / TAIL primitives; the residency budget's trace reserve.
"""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import models.demos.blackhole.qwen38_flash_next.ttnn.moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid
from models.demos.blackhole.qwen38_flash_next.ttnn import segments
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    HIDDEN_SIZE,
    HOST_ROUTED_READBACK_WIDTH,
    HOST_ROUTED_WRITTEN,
    ROUTED_EXPERTS,
    TOP_K,
    Qwen38HostRoutedExperts,
    Qwen38TTNNMoE,
    Qwen38TTNNMoERowContract,
    Qwen38TTNNMoESyncPolicy,
    Qwen38TTNNRouting,
    unpack_host_routed_readback,
)

# -- a fake ttnn for the recorder / replayer --------------------------------------------------------------------------


class FakeTraceTTNN:
    """Trace capture, replay, reads and writes logged to ``events``; ``to_torch`` returns ``readbacks[id(local)]``."""

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self._ids = itertools.count(100)
        self.open: int | None = None
        self.readbacks: dict[int, torch.Tensor] = {}
        self.fail_begin_at: int | None = None

    def begin_trace_capture(self, mesh, cq_id=0):
        if self.open is not None:
            raise AssertionError("nested trace capture")
        trace_id = next(self._ids)
        if self.fail_begin_at is not None and trace_id >= self.fail_begin_at:
            raise RuntimeError("injected begin failure")
        self.open = trace_id
        self.events.append(("begin", trace_id))
        return trace_id

    def end_trace_capture(self, mesh, trace_id, cq_id=0):
        assert self.open == trace_id, (self.open, trace_id)
        self.open = None
        self.events.append(("end", trace_id))

    def release_trace(self, mesh, trace_id):
        self.events.append(("release", trace_id))

    def deallocate(self, tensor):
        self.events.append(("deallocate", getattr(tensor, "name", tensor)))

    def get_device_tensors(self, tensor):
        return [SimpleNamespace(name=f"{tensor.name}[0]", parent=tensor)]

    def _ttnn_execute_trace(self, mesh, trace_id, cq_id=0, blocking=True):
        assert blocking is False
        self.events.append(("execute", trace_id))

    def to_torch(self, local, cq_id=None):
        self.events.append(("read", local.name) if not cq_id else ("read", local.name, cq_id))
        return self.readbacks[id(local.parent)]

    def record_event(self, mesh, cq_id=0):
        self.events.append(("record", cq_id))
        return ("event", cq_id)

    def wait_for_event(self, cq_id, event):
        self.events.append(("wait", cq_id, event))

    def from_torch(self, tensor, **kwargs):
        self.events.append(("image", tuple(tensor.shape), tensor.dtype))
        return SimpleNamespace(name="image", torch=tensor.clone())

    def copy_host_to_device_tensor(self, host, device, cq_id=None):
        self.events.append(("write", device.name))
        device.written = host.torch


def packed_readback(hidden: torch.Tensor, scores: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """The device's readback row as ``ttnn.to_torch`` returns it (uint16 bits)."""

    rows = hidden.shape[0]
    packed = torch.zeros((1, 1, rows, HOST_ROUTED_READBACK_WIDTH), dtype=torch.int16)
    packed[0, 0, :, :HIDDEN_SIZE] = hidden.to(torch.bfloat16).view(torch.int16)
    packed[0, 0, :, HIDDEN_SIZE : HIDDEN_SIZE + TOP_K] = scores.to(torch.bfloat16).view(torch.int16)
    packed[0, 0, :, HIDDEN_SIZE + TOP_K : HIDDEN_SIZE + 2 * TOP_K] = indices.to(torch.int16)
    return packed.view(torch.uint16)


@pytest.fixture
def fake_ttnn(monkeypatch):
    fake = FakeTraceTTNN()
    for name in (
        "begin_trace_capture",
        "end_trace_capture",
        "release_trace",
        "deallocate",
        "get_device_tensors",
        "_ttnn_execute_trace",
        "to_torch",
        "from_torch",
        "copy_host_to_device_tensor",
        "record_event",
        "wait_for_event",
    ):
        monkeypatch.setattr(segments.ttnn, name, getattr(fake, name))
    # the replay protocol on the to_torch / host_routed_image path the fake models; the staged buffers have their own
    # gates below (test_host_routed_staging_*)
    monkeypatch.setenv(segments.HOST_CUT_STAGING_ENV, "0")
    return fake


def fake_moe(layer: int, rows: int = 1):
    return SimpleNamespace(
        rows=rows,
        host_routed_input=SimpleNamespace(name=f"routed_input[{layer}]"),
        _host_routed_mapper=f"mapper[{layer}]",
    )


def test_recorder_cuts_and_pauses_lay_out_segments(fake_ttnn) -> None:
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    routed = mock.Mock()
    with recorder.capture("decode") as trace:
        recorder.host_routed_cut(fake_moe(0), Qwen38HostRoutedExperts(0, routed), SimpleNamespace(name="rb0"))
        recorder.pause("head")
        recorder.host_routed_cut(fake_moe(5), Qwen38HostRoutedExperts(5, routed), SimpleNamespace(name="rb5"))
        recorder.host_routed_cut(fake_moe(6), Qwen38HostRoutedExperts(6, routed), SimpleNamespace(name="rb6"))
    assert trace.trace_ids == [100, 101, 102, 103, 104]
    assert [cut.kind for cut in trace.cuts] == [
        segments.HOST_ROUTED,
        segments.PAUSE,
        segments.HOST_ROUTED,
        segments.HOST_ROUTED,
    ]
    assert trace.pause_cursors() == (2,) and trace.layers() == (0, 5, 6) and trace.host_routed_cuts == 3
    cut = trace.cuts[2]
    assert (cut.layer, cut.rows, cut.readback.name, cut.routed_input.name, cut.mapper) == (
        5,
        1,
        "rb5",
        "routed_input[5]",
        "mapper[5]",
    )
    assert cut.readback_local.name == "rb5[0]" and cut.routed is routed
    # strictly alternating begin / end, one open capture at a time
    kinds = [event[0] for event in fake_ttnn.events]
    assert kinds == ["begin", "end"] * 5
    assert not recorder.capturing
    trace.release(object())
    released = [event for event in fake_ttnn.events if event[0] in ("release", "deallocate")]
    assert released == [("release", trace_id) for trace_id in range(100, 105)] + [
        ("deallocate", "rb0"),
        ("deallocate", "rb5"),
        ("deallocate", "rb6"),
    ]
    trace.release(object())  # idempotent
    assert len([event for event in fake_ttnn.events if event[0] == "release"]) == 5


def test_recorder_failure_releases_every_captured_segment(fake_ttnn) -> None:
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    with pytest.raises(RuntimeError, match="body failed"):  # allow-pytest.raises: injected failure
        with recorder.capture("decode"):
            recorder.host_routed_cut(fake_moe(3), Qwen38HostRoutedExperts(3, mock.Mock()), SimpleNamespace(name="rb3"))
            raise RuntimeError("body failed")
    events = fake_ttnn.events
    assert ("end", 101) in events and ("release", 101) in events  # the open segment ended and released
    assert ("release", 100) in events and ("deallocate", "rb3") in events
    assert fake_ttnn.open is None and not recorder.capturing


def test_recorder_refuses_cuts_outside_a_capture_and_nested_captures(fake_ttnn) -> None:
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    with pytest.raises(segments.Qwen38SegmentError, match="outside"):  # allow-pytest.raises: contract
        recorder.pause("head")
    with pytest.raises(segments.Qwen38SegmentError, match="inside"):  # allow-pytest.raises: contract
        with recorder.capture("outer"):
            with recorder.capture("inner"):
                pass
    moe = fake_moe(1)
    moe.host_routed_input = None
    with pytest.raises(segments.Qwen38SegmentError, match="not allocated"):  # allow-pytest.raises: contract
        with recorder.capture("decode"):
            recorder.host_routed_cut(moe, Qwen38HostRoutedExperts(1, mock.Mock()), SimpleNamespace(name="rb"))


def test_replayer_services_host_routed_cuts_between_segments_and_returns_at_pauses(fake_ttnn) -> None:
    calls = []

    def routed(layer, hidden, indices, scores, out=None):
        calls.append((layer, hidden.dtype, tuple(hidden.shape), indices.dtype, scores.dtype))
        fake_ttnn.events.append(("routed", layer))
        out.copy_(hidden.float() * layer)
        return out

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    readbacks = {}
    with recorder.capture("decode") as trace:
        recorder.pause("head")
        for layer in (4, 9):
            readbacks[layer] = SimpleNamespace(name=f"rb{layer}")
            recorder.host_routed_cut(fake_moe(layer), Qwen38HostRoutedExperts(layer, routed), readbacks[layer])
    generator = torch.Generator().manual_seed(0)
    hidden = {layer: torch.randn((1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16) for layer in (4, 9)}
    for layer in (4, 9):
        fake_ttnn.readbacks[id(readbacks[layer])] = packed_readback(
            hidden[layer], torch.full((1, TOP_K), 0.1), torch.arange(TOP_K).reshape(1, TOP_K) + 500
        )
    fake_ttnn.events.clear()
    woken = []
    replayer = segments.Qwen38SegmentReplayer(object(), wake=lambda: woken.append(len(fake_ttnn.events)))
    assert replayer.run(trace) == trace.pause_cursors()[0] == 1
    assert fake_ttnn.events == [("execute", 100)]
    fake_ttnn.events.clear()
    assert replayer.run(trace, 1) == trace.segments == 4
    image = ("image", (1, 1, 1, HIDDEN_SIZE), torch.bfloat16)
    assert fake_ttnn.events == [
        ("execute", 101),
        ("read", "rb4[0]"),
        ("routed", 4),
        image,
        ("write", "routed_input[4]"),
        ("execute", 102),
        ("read", "rb9[0]"),
        ("routed", 9),
        image,
        ("write", "routed_input[9]"),
        ("execute", 103),
    ]
    assert woken == [1, 6]  # right after each segment that ends at a host-routed cut is enqueued
    assert calls == [(layer, torch.bfloat16, (1, HIDDEN_SIZE), torch.int64, torch.bfloat16) for layer in (4, 9)]
    written = trace.cuts[1].routed_input.written
    assert torch.equal(written.reshape(1, HIDDEN_SIZE), (hidden[4].float() * 4).to(torch.bfloat16))
    counters = replayer.counters
    assert (counters.runs, counters.segments, counters.cuts) == (2, 4, 2)
    with pytest.raises(segments.Qwen38SegmentError, match="cursor"):  # allow-pytest.raises: contract
        replayer.run(trace, 4)
    trace.release(object())
    with pytest.raises(segments.Qwen38SegmentError, match="released"):  # allow-pytest.raises: contract
        replayer.run(trace)


def test_replayer_cut_trace_records_every_span(fake_ttnn, monkeypatch) -> None:
    """D13: ``QWEN38_CUT_TRACE=1`` records one ordered timestamp row per host-routed cut (the kernel span from the
    tool's hook), closed by the next segment's enqueue; the summary gives the spans by row count. Off by default."""

    assert segments.Qwen38SegmentReplayer(object()).cut_trace is None
    monkeypatch.setenv(segments.CUT_TRACE_ENV, "1")
    ticks = iter(range(1000, 10**6, 10))
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    readbacks = {layer: SimpleNamespace(name=f"rb{layer}") for layer in (4, 9)}
    routed = lambda layer, hidden, indices, scores, out=None: out.copy_(hidden.float())  # noqa: E731
    with recorder.capture("decode") as trace:
        for layer in (4, 9):
            recorder.host_routed_cut(fake_moe(layer), Qwen38HostRoutedExperts(layer, routed), readbacks[layer])
    for layer in (4, 9):
        fake_ttnn.readbacks[id(readbacks[layer])] = packed_readback(
            torch.zeros((1, HIDDEN_SIZE), dtype=torch.bfloat16), torch.full((1, TOP_K), 0.1), torch.zeros((1, TOP_K))
        )
    replayer = segments.Qwen38SegmentReplayer(object(), clock_ns=lambda: next(ticks))
    replayer.cut_trace_kernel = lambda: (1, 2)
    replayer.run(trace)
    records = replayer.cut_trace
    assert [r[:2] for r in records] == [[4, 1], [9, 1]]
    index = {name: i for i, name in enumerate(segments.CUT_TRACE_FIELDS)}
    for record in records:
        times = [record[index[name]] for name in ("segment_enqueued", "read_issued", "read_done", "routed_done",
                                                  "image_done", "write_done", "next_enqueued")]  # fmt: skip
        assert times == sorted(times) and times[0] > 0
        assert (record[index["kernel_start"]], record[index["kernel_end"]]) == (1, 2)
    summary = segments.cut_trace_summary(records)
    assert summary["1"]["cuts"] == 2 and {"read", "write", "handoff", "cut", "image"} <= set(summary["1"])


@pytest.mark.parametrize("packed_env", ["", "0", "big"])
def test_replayer_hands_the_readback_bits_to_a_packed_routed_callable(fake_ttnn, monkeypatch, packed_env) -> None:
    """D11: a cut whose routed callable has ``packed`` gets the readback's bits (no unpack) unless
    ``QWEN38_HOST_CUT_PACKED=0`` or the cut has more than ``HOST_CUT_PACKED_MAX_ROWS`` rows ("big": a prefill-size
    cut, where reading the readback in place is slower); either way the routed sum written is the same."""

    big = packed_env == "big"
    monkeypatch.setenv(segments.HOST_CUT_PACKED_ENV, "" if big else packed_env)
    if big:
        monkeypatch.setattr(segments, "HOST_CUT_PACKED_MAX_ROWS", 1)
    seen = []

    class Routed:
        def __call__(self, layer, hidden, indices, scores, out=None):
            seen.append(("call", layer))
            return out.copy_(hidden.float() * layer + indices[:, :1].float() + scores[:, 1:2].float())

        def packed(self, layer, bits, rows, out):
            seen.append(("packed", layer, bits.dtype, tuple(bits.shape)))
            hidden, indices, scores = unpack_host_routed_readback(bits, rows)
            return out.copy_(hidden.float() * layer + indices[:, :1].float() + scores[:, 1:2].float())

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    readback = SimpleNamespace(name="rb6")
    with recorder.capture("decode") as trace:
        recorder.host_routed_cut(fake_moe(6, rows=2), Qwen38HostRoutedExperts(6, Routed()), readback)
    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn((2, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    fake_ttnn.readbacks[id(readback)] = packed_readback(
        hidden, torch.full((2, TOP_K), 0.25), torch.arange(2 * TOP_K).reshape(2, TOP_K) + 300
    )
    replayer = segments.Qwen38SegmentReplayer(object())
    assert replayer.packed == (packed_env != "0")
    replayer.run(trace)
    if packed_env in ("0", "big"):
        assert seen == [("call", 6)]
    else:
        assert seen == [("packed", 6, torch.uint16, (1, 1, 2, HOST_ROUTED_READBACK_WIDTH))]
    expected = hidden.float() * 6 + torch.tensor([[300.0], [310.0]]) + 0.25
    assert torch.equal(trace.cuts[0].routed_input.written.reshape(2, HIDDEN_SIZE), expected.to(torch.bfloat16))


def test_host_cut_packed_env(monkeypatch) -> None:
    for value, packed in (("", True), ("1", True), ("on", True), ("0", False), ("off", False)):
        monkeypatch.setenv(segments.HOST_CUT_PACKED_ENV, value)
        assert segments.host_cut_packed_from_env() is packed
    monkeypatch.setenv(segments.HOST_CUT_PACKED_ENV, "maybe")
    with pytest.raises(ValueError):  # allow-pytest.raises: contract
        segments.host_cut_packed_from_env()


@pytest.mark.parametrize("read_cq", [1, 0])
def test_overlapped_replay_reads_behind_an_event_while_the_shared_expert_runs(fake_ttnn, read_cq) -> None:
    """Overlapped captures cut each host-routed layer twice; the replayer enqueues the shared expert's segment before
    the read (on the second queue behind an event of the segment before the cut) and writes behind it."""

    def routed(layer, hidden, indices, scores, out=None):
        fake_ttnn.events.append(("routed", layer))
        out.zero_()
        return out

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object(), overlap=True)
    readback = SimpleNamespace(name="rb4")
    experts = Qwen38HostRoutedExperts(4, routed)
    with recorder.capture("decode") as trace:
        recorder.pause("head")
        recorder.host_routed_cut(fake_moe(4), experts, readback)
        recorder.host_routed_resume(fake_moe(4), experts)
    assert [cut.kind for cut in trace.cuts] == [segments.PAUSE, segments.HOST_ROUTED, segments.RESUME]
    assert trace.overlapped and trace.segments == 4
    fake_ttnn.readbacks[id(readback)] = packed_readback(
        torch.zeros((1, HIDDEN_SIZE)), torch.zeros((1, TOP_K)), torch.zeros((1, TOP_K), dtype=torch.int64)
    )
    fake_ttnn.events.clear()
    replayer = segments.Qwen38SegmentReplayer(object(), read_cq_id=read_cq)
    assert replayer.run(trace) == 1
    assert replayer.run(trace, 1) == 4
    image = ("image", (1, 1, 1, HIDDEN_SIZE), torch.bfloat16)
    if read_cq == 1:
        between = [("record", 0), ("execute", 102), ("wait", 1, ("event", 0)), ("read", "rb4[0]", 1)]
    else:  # one queue: no event, the read waits for the shared expert's segment too
        between = [("execute", 102), ("read", "rb4[0]")]
    assert fake_ttnn.events == [
        ("execute", 100),
        ("execute", 101),
        *between,
        ("routed", 4),
        image,
        ("write", "routed_input[4]"),
        ("execute", 103),
    ]
    # without overlap the recorder ignores resume: one cut per layer
    plain = segments.Qwen38SegmentRecorder(mesh_device=object())
    with plain.capture("plain") as flat:
        plain.host_routed_cut(fake_moe(4), experts, SimpleNamespace(name="rb"))
        plain.host_routed_resume(fake_moe(4), experts)
    assert [cut.kind for cut in flat.cuts] == [segments.HOST_ROUTED] and not flat.overlapped


def test_unpack_matches_the_device_packing_and_the_eager_host_sum() -> None:
    generator = torch.Generator().manual_seed(1)
    rows = 3
    hidden = torch.randn((rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    scores = torch.rand((rows, TOP_K), generator=generator).to(torch.bfloat16)
    indices = torch.randint(0, ROUTED_EXPERTS, (rows, TOP_K), generator=generator)
    for host in (packed_readback(hidden, scores, indices), packed_readback(hidden, scores, indices).to(torch.int32)):
        got_hidden, got_indices, got_scores = unpack_host_routed_readback(host, rows)
        assert torch.equal(got_hidden.view(torch.int16), hidden.view(torch.int16))
        assert torch.equal(got_scores.view(torch.int16), scores.view(torch.int16))
        assert torch.equal(got_indices, indices) and got_indices.dtype == torch.int64


# -- the replayer's staged host buffers (W32) --------------------------------------------------------------------------


def _reference_tile_image(routed: torch.Tensor, shards: int) -> list[torch.Tensor]:
    """``host_routed_image``'s bytes per shard, built independently: bf16, rows padded to whole tiles with zeros, each
    32 x 32 tile as four 16 x 16 faces (row-major tiles, faces and elements)."""

    rows = routed.shape[0]
    row_tiles = -(-rows // 32)
    padded = torch.zeros((row_tiles * 32, HIDDEN_SIZE), dtype=torch.bfloat16)
    padded[:rows] = routed.to(torch.bfloat16)
    columns = HIDDEN_SIZE // shards
    images = []
    for shard in range(shards):
        block = padded[:, shard * columns : (shard + 1) * columns]
        tiles = block.reshape(row_tiles, 2, 16, columns // 32, 2, 16).permute(0, 3, 1, 4, 2, 5)
        images.append(tiles.contiguous().reshape(-1).view(torch.uint8).clone())
    return images


class _FakeHostImage:
    def __init__(self, shards: list[torch.Tensor]):
        self.shards = shards

    def host_buffer(self):
        return SimpleNamespace(shape=lambda: (1, len(self.shards)))


@pytest.fixture
def staged_shards(monkeypatch):
    """``host_routed_image`` -> the reference tile bytes (mapper = the shard count); shard views -> the fake's tensors."""

    built = []

    def image(routed, rows, mapper):
        assert tuple(routed.shape) == (rows, HIDDEN_SIZE)
        built.append(rows)
        return _FakeHostImage(_reference_tile_image(routed, mapper))

    monkeypatch.setattr(moe_module, "host_routed_image", image)
    monkeypatch.setattr(segments, "_host_shard_bytes", lambda tensor, column: tensor.shards[column])
    return built


@pytest.mark.parametrize("writer", ["c", "torch"])
@pytest.mark.parametrize("shards", [1, 2])
@pytest.mark.parametrize("rows", [1, 2, 5, 16, 17, 32, 40, 130])
def test_host_routed_staging_image_equals_the_host_routed_image(staged_shards, rows, shards, writer) -> None:
    """D13: ``c`` = ``q38_tile_image`` (the default), ``torch`` = W32's strided copies: the same bytes as the reference
    (ties, a denormal, infinities and NaNs of either sign and payload in the cast)."""

    generator = torch.Generator().manual_seed(rows * 10 + shards)
    staging = segments.Qwen38HostRoutedStaging(image_writer=writer)
    assert (staging._tile_image is not None) == (writer == "c")
    cut = segments.Qwen38SegmentCut(
        segments.HOST_ROUTED, "moe layer 40", layer=40, rows=rows, routed_input=object(), mapper=shards
    )
    images = set()
    for _ in range(3):  # the first call checks against host_routed_image, later ones rewrite the image in place
        routed = torch.randn((rows, HIDDEN_SIZE), generator=generator) * 3
        routed[0, :4] = torch.tensor([1.00390625, -2.00390625, 65504.0, 1e-40])  # ties and a denormal for the cast
        routed[-1, -6:] = torch.tensor([float("inf"), -float("inf"), float("nan"), -float("nan"), -1e-41, 3.4e38])
        routed.view(torch.int32)[rows // 2, 1283] = 0x7F800001  # a signalling NaN payload
        image = staging.image(routed, cut)
        images.add(id(image))
        expected = _reference_tile_image(routed, shards)
        assert all(torch.equal(image.shards[shard], expected[shard]) for shard in range(shards))
    assert len(images) == 1 and staging.fallback_inputs == 0
    # the zero image, the first call's check; nothing after
    assert staged_shards == [rows, rows]


@pytest.mark.parametrize("warm_env", ["", "0"])
def test_replayer_warms_the_write_while_the_cpu_moe_computes(fake_ttnn, staged_shards, monkeypatch, warm_env) -> None:
    """D13: once a cut's staged image exists, the packed call gets a ``during`` that rewrites ``routed_input`` with the
    staged image (the previous sum) on the replay queue; the real write follows, so the device's last write of the
    input is always the new sum. ``QWEN38_HOST_CUT_WARM_WRITE=0``: no ``during``."""

    monkeypatch.setenv(segments.HOST_CUT_STAGING_ENV, "image")
    monkeypatch.setenv(segments.HOST_CUT_WARM_WRITE_ENV, warm_env)
    events = fake_ttnn.events
    images = []

    def write(host, device, cq_id=None):
        images.append(torch.cat([shard.clone() for shard in host.shards]))
        events.append(("write", device.name, cq_id))

    monkeypatch.setattr(segments.ttnn, "copy_host_to_device_tensor", write)

    class Routed:
        def __call__(self, layer, hidden, indices, scores, out=None):
            raise AssertionError("the packed path is expected")

        def packed(self, layer, bits, rows, out, during=None):
            events.append(("kernel start", layer))
            if during is not None:
                during()
            hidden, _, _ = unpack_host_routed_readback(bits, rows)
            events.append(("kernel end", layer))
            return out.copy_(hidden.float() * 2)

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    readback = SimpleNamespace(name="rb7")
    moe = fake_moe(7)
    moe._host_routed_mapper = 2  # staged_shards: the mapper is the shard count
    with recorder.capture("decode") as trace:
        recorder.host_routed_cut(moe, Qwen38HostRoutedExperts(7, Routed()), readback)
    replayer = segments.Qwen38SegmentReplayer(object(), cq_id=0)
    assert replayer.warm_write == (warm_env != "0") and replayer.staged_image and not replayer.staged_read
    sums = []
    for token in range(3):
        hidden = torch.full((1, HIDDEN_SIZE), float(token + 1)).to(torch.bfloat16)
        fake_ttnn.readbacks[id(readback)] = packed_readback(hidden, torch.full((1, TOP_K), 0.1), torch.zeros((1, TOP_K)))
        events.clear()
        replayer.run(trace)
        sums.append(_reference_tile_image(hidden.float() * 2, 2))
        cut_events = [e[0] for e in events if e[0] in ("kernel start", "kernel end", "write")]
        warm = warm_env != "0" and token > 0
        assert cut_events == (["kernel start", "write", "kernel end", "write"] if warm else ["kernel start", "kernel end", "write"])
        # the last write of the input carries this token's sum; the warm one the previous token's
        assert torch.equal(images[-1], torch.cat(sums[-1]))
        if warm:
            assert torch.equal(images[-2], torch.cat(sums[-2]))
        assert all(e[2] == 0 for e in events if e[0] == "write")


def test_host_routed_staging_falls_back_when_the_layout_differs(staged_shards, monkeypatch) -> None:
    staging = segments.Qwen38HostRoutedStaging()
    cut = segments.Qwen38SegmentCut(segments.HOST_ROUTED, "moe layer 40", layer=40, rows=1, routed_input=object(), mapper=2)
    staging.image(torch.zeros((1, HIDDEN_SIZE)), cut)  # builds the staged image (verified on zeros)
    other = segments.Qwen38SegmentCut(segments.HOST_ROUTED, "moe layer 41", layer=41, rows=1, routed_input=object(), mapper=2)
    real = moe_module.host_routed_image

    def swapped(routed, rows, mapper):  # a layout the staging does not model: the shards' order swapped
        image = real(routed, rows, mapper)
        return _FakeHostImage(image.shards[::-1])

    monkeypatch.setattr(moe_module, "host_routed_image", swapped)
    routed = torch.randn((1, HIDDEN_SIZE))
    first = staging.image(routed, other)
    expected = swapped(routed, 1, 2).shards
    assert staging.fallback_inputs == 1 and all(torch.equal(first.shards[i], expected[i]) for i in range(2))
    second = staging.image(routed * 2, other)  # stays on host_routed_image
    assert all(torch.equal(second.shards[i], swapped(routed * 2, 1, 2).shards[i]) for i in range(2))


def test_host_routed_staging_reads_into_one_buffer_per_row_count(monkeypatch) -> None:
    generator = torch.Generator().manual_seed(7)
    rows = 2
    device = {}

    def readback():
        hidden = torch.randn((rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        scores = torch.rand((rows, TOP_K), generator=generator).to(torch.bfloat16)
        indices = torch.randint(0, ROUTED_EXPERTS, (rows, TOP_K), generator=generator)
        return packed_readback(hidden, scores, indices)

    class Host:
        def __init__(self, data):
            self.shards = [data.view(torch.int16).reshape(-1).view(torch.uint8).clone()]

    class Local:
        def __init__(self, name):
            self.name = name

        def cpu(self, blocking, cq_id):
            assert blocking and cq_id == 1
            return Host(device[self.name])

    copies = []

    def copy_device_to_host_tensor(local, host, blocking, cq_id):
        assert blocking and cq_id == 1
        copies.append(local.name)
        host.shards[0].copy_(device[local.name].view(torch.int16).reshape(-1).view(torch.uint8))

    monkeypatch.setattr(segments, "_host_shard_bytes", lambda tensor, column: tensor.shards[column])
    monkeypatch.setattr(segments.ttnn, "copy_device_to_host_tensor", copy_device_to_host_tensor)
    monkeypatch.setattr(
        segments.ttnn, "to_torch", lambda host: host.shards[0].view(torch.int16).view(torch.uint16).view(1, 1, rows, -1)
    )
    staging = segments.Qwen38HostRoutedStaging()
    views = []
    for name in ("a", "b", "a"):
        device[name] = readback()
        view = staging.read(Local(name), rows, 1)
        views.append(view)
        for got, want in zip(unpack_host_routed_readback(view, rows), unpack_host_routed_readback(device[name], rows)):
            assert torch.equal(got.view(torch.int16) if got.dtype == torch.bfloat16 else got,
                               want.view(torch.int16) if want.dtype == torch.bfloat16 else want)
    assert copies == ["b", "a"] and all(view.data_ptr() == views[0].data_ptr() for view in views)


# -- the MoE forward's cut ---------------------------------------------------------------------------------------------


class _FakeTensor:
    _ids = itertools.count(1)

    def __init__(self, name: str, shape=(1,)):
        self.name = name
        self.shape = tuple(shape)
        self.tensor_id = next(self._ids)


@pytest.fixture
def cut_moe(monkeypatch):
    """A bare one-row host-routed MoE (TP2 collective form) whose stages log to ``events``."""

    monkeypatch.setattr(moe_module, "TP_SIZE", 2)
    monkeypatch.setattr(moe_module, "LOCAL_HIDDEN_SIZE", HIDDEN_SIZE // 2)
    module = object.__new__(Qwen38TTNNMoE)
    module.row_contract = Qwen38TTNNMoERowContract(1)
    module.rows = 1
    module.synchronization_policy = Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
    module.mesh_device = object()
    module.mesh_contract = mock.Mock()
    module.tt_ccl = SimpleNamespace(get_num_links=lambda axis: 1)
    module.expert_mapping = _FakeTensor("expert_mapping")
    module.local_combine_output = _FakeTensor("local_combine_output")
    module._owned_buffers_released = False
    module._poisoned_error = None
    module._poisoned_device_owners = []
    module.collective_topology = object()
    contract = module.row_contract
    tensors = {
        name: _FakeTensor(name, shape)
        for name, shape in (
            ("hidden_sharded", contract.hidden_sharded),
            ("full_hidden", contract.full_hidden),
            ("scores", contract.routing),
            ("indices", contract.routing),
            ("shared_partial", contract.full_hidden),
            ("output", contract.output_sharded),
            ("readback", (1, 1, 1, HOST_ROUTED_READBACK_WIDTH)),
            ("summed", contract.output_sharded),
        )
    }
    events: list[tuple] = []
    routing = Qwen38TTNNRouting(tensors["scores"], tensors["indices"])
    module._all_gather_hidden = lambda hidden: tensors["full_hidden"]
    module._route = lambda full, **_: routing
    module._shared_partial = (
        lambda hidden, full, tiles=None: events.append(("shared", full.name)) or tensors["shared_partial"]
    )
    module._routed_partial = mock.Mock(side_effect=AssertionError("the device routed experts must not run"))
    module._host_routed_readback = lambda full, route: events.append(("readback", full.name)) or tensors["readback"]
    monkeypatch.setattr(
        moe_module,
        "tt_all_reduce",
        lambda tensor, *a, **k: events.append(("all-reduce", tensor.name)) or tensors["output"],
    )
    monkeypatch.setattr(moe_module.ttnn, "deallocate", lambda tensor: events.append(("deallocate", tensor.name)))
    return SimpleNamespace(module=module, tensors=tensors, events=events)


def test_forward_with_a_cut_ends_the_segment_at_the_readback_and_adds_the_host_written_input(cut_moe) -> None:
    module, tensors, events = cut_moe.module, cut_moe.tensors, cut_moe.events
    module._host_routed_sum = mock.Mock(side_effect=AssertionError("a segmented capture must not read the host"))
    module._add_host_routed = (
        lambda out, routed, full: events.append(("add-routed", out.name, routed)) or tensors["summed"]
    )
    cut = mock.Mock(side_effect=lambda moe, experts, readback: events.append(("cut", experts.layer, readback.name)))
    resume = mock.Mock(side_effect=lambda moe, experts: events.append(("resume", experts.layer)))
    experts = Qwen38HostRoutedExperts(7, lambda *args: None, cut=cut, resume=resume)
    result = module.forward(tensors["hidden_sharded"], experts, None)
    assert result.hidden_sharded is tensors["summed"]
    order = [
        event for event in events if event[0] in ("readback", "cut", "shared", "all-reduce", "resume", "add-routed")
    ]
    assert order == [
        ("readback", "full_hidden"),
        ("cut", 7, "readback"),  # the readback first: the shared expert runs after the cut, under the host's work
        ("shared", "full_hidden"),
        ("all-reduce", "shared_partial"),
        ("resume", 7),
        ("add-routed", "output", HOST_ROUTED_WRITTEN),
    ]
    assert cut.call_args.args[0] is module and cut.call_args.args[1] is experts
    released = [event[1] for event in events if event[0] == "deallocate"]
    assert "readback" not in released  # the cut owns it: every replay rewrites it at its address


def test_eager_host_routed_forward_keeps_its_order(cut_moe) -> None:
    module, tensors, events = cut_moe.module, cut_moe.tensors, cut_moe.events
    module._host_routed_sum = lambda readback, experts: events.append(("host-sum", readback.name)) or "routed"
    module._add_host_routed = (
        lambda out, routed, full: events.append(("add-routed", out.name, routed)) or tensors["summed"]
    )
    module.forward(tensors["hidden_sharded"], Qwen38HostRoutedExperts(7, lambda *args: None), None)
    order = [event[0] for event in events if event[0] in ("readback", "shared", "host-sum", "all-reduce", "add-routed")]
    assert order == ["shared", "readback", "host-sum", "all-reduce", "add-routed"]
    assert [event[1] for event in events if event[0] == "deallocate"].count("readback") == 1


def test_add_host_routed_writes_the_host_image_eagerly_and_only_adds_in_a_segment(monkeypatch) -> None:
    module = object.__new__(Qwen38TTNNMoE)
    module.rows = 1
    module.row_contract = Qwen38TTNNMoERowContract(1)
    module.mesh_contract = mock.Mock()
    module.host_routed_input = _FakeTensor("routed_input")
    module._host_routed_mapper = "mapper"
    module.prepare_host_routed = lambda: None
    writes, images = [], []
    monkeypatch.setattr(moe_module, "host_routed_image", lambda routed, rows, mapper: images.append(mapper) or "image")
    monkeypatch.setattr(
        moe_module.ttnn, "copy_host_to_device_tensor", lambda host, device: writes.append((host, device.name))
    )
    monkeypatch.setattr(moe_module.ttnn, "add", lambda left, right, **_: ("sum", left, right.name))
    out = _FakeTensor("output")
    assert module._add_host_routed(out, torch.zeros(1, HIDDEN_SIZE), None) == ("sum", out, "routed_input")
    assert writes == [("image", "routed_input")] and images == ["mapper"]
    assert module._add_host_routed(out, HOST_ROUTED_WRITTEN, None) == ("sum", out, "routed_input")
    assert len(writes) == 1  # the replayer wrote it


def test_eager_host_sum_and_the_replayer_share_the_unpack_and_the_image() -> None:
    """The eager host-routed forward (``_host_routed_sum`` + ``_add_host_routed``) and the replayer's cut call the same
    module functions: a replay does the eager body's host work bit for bit."""

    import inspect

    eager = inspect.getsource(Qwen38TTNNMoE._host_routed_sum) + inspect.getsource(Qwen38TTNNMoE._add_host_routed)
    replay = inspect.getsource(segments.Qwen38SegmentReplayer.service_host_routed)
    for name in ("unpack_host_routed_readback", "routed_host_sum", "host_routed_image"):
        assert f"{name}(" in eager and f"{name}(" in replay, name


# -- the hybrid experts' recording -------------------------------------------------------------------------------------


def test_hybrid_experts_route_offloaded_layers_to_the_recorder(monkeypatch) -> None:
    owner = object.__new__(hybrid.Qwen38HybridExperts)
    owner.plan = SimpleNamespace(offloaded=(5,), resident=(0,))
    owner.cpu = mock.Mock()
    owner._recorder = None
    owner._probe_slots = None
    routed = mock.Mock()

    @contextmanager
    def layer(index, namespace="backbone"):
        yield (Qwen38HostRoutedExperts(index, routed), None) if index in (5,) else ("w01", "w2")

    owner.resident_set = SimpleNamespace(layer=layer)
    recorder = SimpleNamespace(host_routed_cut=mock.Mock(), host_routed_resume=mock.Mock())
    with owner.layer(5) as packed:
        assert packed[0].cut is None and packed[0].resume is None
    assert owner.cpu.wake.call_count == 1
    with owner.segmented(recorder):
        with owner.layer(5) as packed:
            assert packed[0].cut is recorder.host_routed_cut and packed[0].resume is recorder.host_routed_resume
            assert packed[0].routed is routed and packed[1] is None
        with owner.layer(0) as packed:
            assert packed == ("w01", "w2")
        with pytest.raises(RuntimeError, match="already recording"):  # allow-pytest.raises: contract
            with owner.segmented(recorder):
                pass
    assert owner.cpu.wake.call_count == 1  # no wake while capturing (nothing runs)
    with owner.layer(5) as packed:
        assert packed[0].cut is None
    owner.wake()
    assert owner.cpu.wake.call_count == 3


# -- the model's segmented capture and the chain's primitives ---------------------------------------------------------


def test_capture_decode_segmented_pauses_between_head_and_tail(fake_ttnn, monkeypatch) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module

    monkeypatch.setattr(model_module, "corruptible_allocation_scope", lambda mesh: contextmanager(lambda: (yield))())
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    log = []
    head = model_module.Qwen38TTNNGenericHead(residual="head residual", _owner=None)
    output = SimpleNamespace(name="output")
    owner = object.__new__(model_module.Qwen38TTNNTextModel)
    owner.mesh_device = object()

    def forward_head(prepared, state):
        log.append(("head", recorder._trace_id))
        recorder.host_routed_cut(fake_moe(0), Qwen38HostRoutedExperts(0, mock.Mock()), SimpleNamespace(name="rb0"))
        return head

    def forward_tail(head_arg, prepared, state, *, release_head, retain_mtp_inputs):
        assert head_arg is head and release_head is False and retain_mtp_inputs is False
        log.append(("tail", recorder._trace_id))
        recorder.host_routed_cut(fake_moe(7), Qwen38HostRoutedExperts(7, mock.Mock()), SimpleNamespace(name="rb7"))
        return output

    owner.forward_decode_generic_head = forward_head
    owner.forward_decode_generic_tail = forward_tail

    @contextmanager
    def guard(label):
        log.append(("guard", label))
        yield []

    capture = owner.capture_decode_segmented(
        "prepared",
        "state",
        residue=2,
        recorder=recorder,
        guard=guard,
        epilogue=lambda out: log.append(("epilogue", recorder._trace_id)) or ("candidates", "row"),
        phase_observer=lambda label: log.append((label,)),
    )
    assert [cut.kind for cut in capture.trace.cuts] == [segments.HOST_ROUTED, segments.PAUSE, segments.HOST_ROUTED]
    assert capture.head_cursor == 2 and capture.trace.segments == 4
    assert capture.head is head and capture.output is output and capture.epilogue == ("candidates", "row")
    assert capture.residue == 2 and capture.guard_attempts == ()
    assert log == [
        ("guard", "generic segmented decode residue 2 regime 0 capture"),
        ("before-head-capture",),
        ("head", 100),
        ("after-head-capture",),
        ("before-tail-capture",),
        ("tail", 102),
        ("epilogue", 103),  # the epilogue in the TAIL's last segment
        ("after-tail-capture",),
    ]


def _segmented_chain(trace, head_cursor):
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38TracedChain

    chain = object.__new__(Qwen38TracedChain)
    chain.segment_captures = [SimpleNamespace(trace=trace, head_cursor=head_cursor)] * 4
    chain.segment_replayer = mock.Mock()
    chain._segment_cursor = None
    chain.eager = True
    chain.mtp = None
    return chain


def test_chain_runs_the_head_to_its_pause_then_the_tail_to_the_end() -> None:
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError

    trace = SimpleNamespace(segments=5, label="t")
    chain = _segmented_chain(trace, head_cursor=2)
    assert chain.segmented
    chain.segment_replayer.run.side_effect = [2, 5]
    chain.execute_head(3)
    assert chain._segment_cursor == 2
    with pytest.raises(Qwen38ChatChainError, match="twice"):  # allow-pytest.raises: contract
        chain.execute_head(3)
    chain.execute_tail(3)
    assert chain.segment_replayer.run.call_args_list == [mock.call(trace, 0), mock.call(trace, 2)]
    assert chain._segment_cursor is None
    with pytest.raises(Qwen38ChatChainError, match="without its HEAD"):  # allow-pytest.raises: contract
        chain.execute_tail(3)
    chain.segment_replayer.run.side_effect = [1]
    with pytest.raises(Qwen38ChatChainError, match="expected 2"):  # allow-pytest.raises: contract
        chain.execute_head(0)


def test_chain_guards_the_segmented_replay_loop() -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import resident_decode

    chain = _segmented_chain(SimpleNamespace(segments=3), head_cursor=1)
    import ttnn

    with chain.loop_guard():
        with pytest.raises(resident_decode.ResidentDecodeError):  # allow-pytest.raises: guard
            ttnn.synchronize_device(None)
        for name in resident_decode.REPLAY_LOOP_HOST_IO_CALLS:  # the cuts' read, image and write stay callable
            assert getattr(getattr(ttnn, name), "__name__", "") != "reject", name
    chain.segment_captures = []
    assert chain.loop_guard().__class__.__name__ == "nullcontext"  # the eager decode reads the host mid-body


def test_residency_budget_keeps_the_decode_trace_reserve(monkeypatch) -> None:
    layer = hybrid.expert_layer_bytes_per_device(2)
    workspace = 2 << 30
    free = workspace + 2 * layer + 10 * layer + layer // 2
    plan = hybrid.plan_residency(free_bytes_per_device=free, workspace_bytes_per_device=workspace, tp_size=2)
    assert len(plan.resident) == 10 and plan.trace_bytes_per_device == 0
    plan = hybrid.plan_residency(
        free_bytes_per_device=free, workspace_bytes_per_device=workspace, trace_bytes_per_device=layer, tp_size=2
    )
    assert len(plan.resident) == 9 and plan.trace_bytes_per_device == layer
    with pytest.raises(RuntimeError, match="decode traces"):  # allow-pytest.raises: contract
        hybrid.plan_residency(
            free_bytes_per_device=free,
            workspace_bytes_per_device=workspace,
            trace_bytes_per_device=3 * layer,
            override=tuple(range(10)),
            override_source="10",
            tp_size=2,
        )
    monkeypatch.delenv(hybrid.DECODE_ENV, raising=False)
    monkeypatch.delenv(hybrid.TRACE_RESERVE_ENV, raising=False)
    monkeypatch.delenv(hybrid.CHUNK_TRACES_ENV, raising=False)
    assert hybrid.decode_traced_from_env() and hybrid.chunk_traces_from_env() and hybrid.decode_overlap_from_env()
    decode, chunks = hybrid.DECODE_TRACE_RESERVE_BYTES_PER_DEVICE[2], hybrid.CHUNK_TRACE_RESERVE_BYTES_PER_DEVICE[2]
    assert hybrid.trace_reserve_bytes_per_device(2) == decode + chunks and decode > 0 and chunks > 0
    assert hybrid.trace_reserve_bytes_per_device(2, chunks=False) == decode
    monkeypatch.setenv(hybrid.CHUNK_TRACES_ENV, "0")
    assert hybrid.trace_reserve_bytes_per_device(2) == decode
    monkeypatch.setenv(hybrid.TRACE_RESERVE_ENV, "64")
    assert hybrid.trace_reserve_bytes_per_device(1) == 64 << 20
    monkeypatch.setenv(hybrid.DECODE_ENV, "eager")
    assert not hybrid.decode_traced_from_env() and hybrid.trace_reserve_bytes_per_device(1) == 0
    monkeypatch.setenv(hybrid.DECODE_ENV, "bogus")
    with pytest.raises(ValueError):  # allow-pytest.raises: contract
        hybrid.decode_traced_from_env()


@pytest.mark.parametrize(
    "tp, free, resident, measured_decode, measured_chunks",
    [
        # free DRAM per device at the placement and the trace DRAM measured on the chain open (run b5, q38fn/main
        # 26a7784e with the fused GDN family)
        (2, 28_781_403_648, 32, 20_752_896 * 8, 18_519_296 * 8),
        (1, 23_929_964_032, 11, 25_926_144 * 8, 21_313_792 * 8),
    ],
)
def test_trace_reserves_cover_the_measured_traces_and_keep_the_residency(
    tp, free, resident, measured_decode, measured_chunks, monkeypatch
) -> None:
    """The decode and chunk trace reserves cover what the server chain's captures measured, and the budget with both
    still places the validated split (TP2 32 / 16, TP1 11 / 37)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid

    for name in (hybrid.DECODE_ENV, hybrid.TRACE_RESERVE_ENV, hybrid.CHUNK_TRACES_ENV):
        monkeypatch.delenv(name, raising=False)
    assert hybrid.DECODE_TRACE_RESERVE_BYTES_PER_DEVICE[tp] >= measured_decode
    assert hybrid.CHUNK_TRACE_RESERVE_BYTES_PER_DEVICE[tp] >= measured_chunks
    plan = hybrid.plan_residency(
        free_bytes_per_device=free,
        workspace_bytes_per_device=hybrid.SLAB_WORKSPACE_BYTES_PER_DEVICE,
        trace_bytes_per_device=hybrid.trace_reserve_bytes_per_device(tp),
        tp_size=tp,
    )
    assert len(plan.resident) == resident and plan.resident == tuple(range(resident))


def test_segmented_chunk_handle_replays_every_segment_and_the_driver_calls_it(fake_ttnn, monkeypatch) -> None:
    """A segmented chunk body is a replay handle (``Qwen38SegmentedReplay``): the chunk driver's ``_run_chunk`` calls
    its ``replay`` instead of ``execute_trace``; a trace with pauses is refused."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_prefill_driver as driver

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    with recorder.capture("chunk 32") as trace:
        recorder.host_routed_cut(
            fake_moe(9, rows=32), Qwen38HostRoutedExperts(9, mock.Mock()), SimpleNamespace(name="rb")
        )
    replayer = mock.Mock()
    replayer.run.return_value = trace.segments
    synchronized = []
    monkeypatch.setattr(segments.ttnn, "synchronize_device", lambda mesh: synchronized.append(mesh))
    handle = segments.Qwen38SegmentedReplay(trace, replayer)
    assert handle.trace_ids == (100, 101)
    handle.replay(blocking=False)
    handle.replay(blocking=True)
    assert replayer.run.call_args_list == [mock.call(trace), mock.call(trace)] and synchronized == [
        replayer.mesh_device
    ]
    replayer.run.return_value = 1
    with pytest.raises(segments.Qwen38SegmentError, match="stopped"):  # allow-pytest.raises: contract
        handle.replay()
    with recorder.capture("paused") as paused:
        recorder.pause("p")
    with pytest.raises(segments.Qwen38SegmentError, match="pauses"):  # allow-pytest.raises: contract
        segments.Qwen38SegmentedReplay(paused, replayer)

    prefill = object.__new__(driver.Qwen38ChunkPrefill)
    chunk_handle = mock.Mock(spec=["replay", "trace_ids"])
    prefill.chunk_state, prefill.chunk_trace_id = object(), chunk_handle
    prefill.long_chunk_state = prefill.long_chunk_trace_id = prefill.slab_state = prefill.slab_trace_id = None
    monkeypatch.setattr(driver.ttnn, "_ttnn_execute_trace", mock.Mock(side_effect=AssertionError("not a trace id")))
    prefill._run_chunk(blocking=True, kind="short")
    chunk_handle.replay.assert_called_once_with(blocking=True)


def test_decode_profile_maps_per_device_program_ids_to_the_recorded_ops() -> None:
    """The device profiler reports ``(device op id << 10) | device id`` (tt-metal ``EncodePerDeviceProgramID``); the
    bench's profile ranks the max over chips of each program's kernel duration per step under the op name recorded at
    capture for that device op id."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_decode_trace_bench as bench

    def entry(residue, op, chip, duration, analysis=bench.PROFILER_ANALYSIS):
        runtime_id = (op << bench.PROFILER_DEVICE_ID_BITS) | chip
        return {"residue": residue, "segment": 1, "chip": chip, "runtime_id": runtime_id, "analysis": analysis,
                "duration": duration, "trace_id": 0, "cores": 1}  # fmt: skip

    programs = [
        entry(0, 100, 0, 300),
        entry(0, 100, 1, 500),  # the slower chip counts
        entry(0, 101, 0, 200),
        entry(0, 101, 0, 9_999, analysis="DEVICE FW DURATION [ns]"),  # another analysis: ignored
        entry(1, 200, 0, 700),
        entry(1, 201, 1, 100),
    ]
    names = {
        100: ("ttnn.matmul", "ttnn/moe.py:shared"),
        101: ("ttnn.add", "ttnn/moe.py:add"),
        200: ("ttnn.matmul", "x"),
    }
    result = bench.analyze_profile(programs, names, residues=2)
    assert bench.base_program_id((1 << 31) | (7 << 10) | 1) == 7
    assert result["analysis"] == bench.PROFILER_ANALYSIS
    assert result["per_step_total"] == (500 + 200 + 700 + 100) / 2
    assert [(row["key"], row["per_step"], row["calls_per_step"]) for row in result["top"]] == [
        ("ttnn.matmul", 600.0, 1.0),
        ("ttnn.add", 100.0, 0.5),
        ("?", 50.0, 0.5),
    ]
    assert result["named_fraction"] == 0.75


# -- the untracked eager scope (the streamed prefill on the traced chain) ---------------------------------------------


class FakeAllocator:
    """``ttnn.get_memory_view`` over a set of allocated ``(address, size)`` blocks per buffer type; the tracker's
    scope stack as a list."""

    def __init__(self) -> None:
        self.blocks = {name: {(0, 4096)} for name in segments.SNAPSHOT_BUFFER_TYPES}
        self.scopes: list = []
        self.views = 0

    def get_memory_view(self, mesh, buffer_type):
        self.views += 1
        blocks = self.blocks[buffer_type]
        table = [{"address": str(a), "size": str(s), "allocated": "yes"} for a, s in sorted(blocks)]
        table.append({"address": "999999", "size": "64", "allocated": "no"})  # a free block: ignored
        return SimpleNamespace(total_bytes_allocated_per_bank=sum(s for _, s in blocks), block_table=table)


@pytest.fixture
def fake_allocator(monkeypatch):
    import ttnn.tools.trace_allocation_tracker as tracker

    import ttnn

    fake = FakeAllocator()
    monkeypatch.setenv(segments.UNTRACKED_SCOPE_BLOCKS_ENV, "1")  # the full (blocks) check unless a test says otherwise
    monkeypatch.setattr(segments.ttnn, "get_memory_view", fake.get_memory_view)
    monkeypatch.setattr(
        segments.ttnn, "BufferType", SimpleNamespace(**{name: name for name in segments.SNAPSHOT_BUFFER_TYPES})
    )
    monkeypatch.setattr(tracker, "TRACE_ALLOC_TRACKING", True)
    monkeypatch.setattr(
        ttnn._ttnn.operations.trace, "push_corruptible_allocation_scope", lambda mesh: fake.scopes.append(mesh)
    )
    monkeypatch.setattr(ttnn._ttnn.operations.trace, "pop_corruptible_allocation_scope", lambda mesh: fake.scopes.pop())
    monkeypatch.setattr(ttnn._ttnn.operations.trace, "get_all_unsafe_tracked_ids", lambda: {7})
    return fake


def test_untracked_scope_pushes_the_tracker_scope_and_checks_nothing_survives(fake_allocator) -> None:
    scope = segments.Qwen38UntrackedEagerScope("mesh", label="streamed prefill")
    with scope:
        assert fake_allocator.scopes == ["mesh"] and scope.active
        fake_allocator.blocks["DRAM"].add((8192, 1024))  # an intermediate ...
        fake_allocator.blocks["DRAM"].discard((8192, 1024))  # ... freed before the end
    assert fake_allocator.scopes == [] and not scope.active
    assert scope.summary()["live_unsafe_ids_at_entry"] == 1 and scope.summary()["checks"] == 1

    leaky = segments.Qwen38UntrackedEagerScope("mesh", label="leaky")
    with pytest.raises(segments.Qwen38SegmentError, match="alive after the scope"):  # allow-pytest.raises: contract
        with leaky:
            fake_allocator.blocks["L1"].add((65536, 2048))
    assert fake_allocator.scopes == []
    fake_allocator.blocks["L1"].discard((65536, 2048))

    # same bytes, another block: the block table catches what the byte count cannot
    swapped = segments.Qwen38UntrackedEagerScope("mesh", label="swapped")
    with pytest.raises(segments.Qwen38SegmentError, match=r"1 block\(s\) allocated"):  # allow-pytest.raises: contract
        with swapped:
            fake_allocator.blocks["DRAM"] = {(12288, 4096)}

    # the body's own error propagates (no check over it), the scope still popped
    failing = segments.Qwen38UntrackedEagerScope("mesh", label="failing")
    with pytest.raises(KeyError):  # allow-pytest.raises: the body's error
        with failing:
            fake_allocator.blocks["DRAM"].add((1, 1))
            raise KeyError("body")
    assert fake_allocator.scopes == []


def test_untracked_scope_default_bytes_check_catches_a_leak(fake_allocator, monkeypatch) -> None:
    """The default check (no ``QWEN38_UNTRACKED_SCOPE_BLOCKS``) compares the allocated bytes per bank only: a buffer
    left alive is caught; a same-size swap is the case only the blocks check catches."""

    monkeypatch.delenv(segments.UNTRACKED_SCOPE_BLOCKS_ENV)
    scope = segments.Qwen38UntrackedEagerScope("mesh", label="streamed prefill")
    assert scope.summary()["check"] == "bytes"
    with scope:
        fake_allocator.blocks["DRAM"].add((8192, 1024))
        fake_allocator.blocks["DRAM"].discard((8192, 1024))
    assert scope.summary()["checks"] == 1

    for kind in segments.SNAPSHOT_BUFFER_TYPES:
        leaky = segments.Qwen38UntrackedEagerScope("mesh", label="leaky")
        with pytest.raises(segments.Qwen38SegmentError, match=f"{kind}: \\+2048 B"):  # allow-pytest.raises: contract
            with leaky:
                fake_allocator.blocks[kind].add((65536, 2048))
        assert fake_allocator.scopes == []
        fake_allocator.blocks[kind].discard((65536, 2048))

    swapped = segments.Qwen38UntrackedEagerScope("mesh", label="swapped")
    with swapped:
        fake_allocator.blocks["DRAM"] = {(12288, 4096)}  # same bytes, another block: not seen by the bytes check
    full = segments.Qwen38UntrackedEagerScope("mesh", label="swapped", blocks=True)
    assert full.summary()["check"] == "blocks"
    with pytest.raises(segments.Qwen38SegmentError, match=r"1 block\(s\) allocated"):  # allow-pytest.raises: contract
        with full:
            fake_allocator.blocks["DRAM"] = {(0, 4096)}


def test_untracked_scope_blocks_env(monkeypatch) -> None:
    monkeypatch.delenv(segments.UNTRACKED_SCOPE_BLOCKS_ENV, raising=False)
    assert segments.untracked_scope_blocks_from_env() is False
    monkeypatch.setenv(segments.UNTRACKED_SCOPE_BLOCKS_ENV, "1")
    assert segments.untracked_scope_blocks_from_env() is True
    monkeypatch.setenv(segments.UNTRACKED_SCOPE_BLOCKS_ENV, "maybe")
    with pytest.raises(ValueError):  # allow-pytest.raises: env contract
        segments.untracked_scope_blocks_from_env()


def test_untracked_scope_refuses_every_replay(fake_allocator, fake_ttnn) -> None:
    """Inside the scope ``ttnn._ttnn_execute_trace`` refuses (the replayer's, the raw and ``ttnn.execute_trace``'s
    replays all go through it); outside it replays."""

    replayer = segments.Qwen38SegmentReplayer("mesh")
    scope = segments.Qwen38UntrackedEagerScope("mesh", label="streamed prefill")
    replayer._enqueue(5)
    with scope:
        with pytest.raises(segments.Qwen38SegmentError, match="trace replay 6 inside"):  # allow-pytest.raises: guard
            replayer._enqueue(6)
        with pytest.raises(segments.Qwen38SegmentError, match="trace replay 7 inside"):  # allow-pytest.raises: guard
            segments.ttnn._ttnn_execute_trace("mesh", 7, cq_id=0, blocking=False)
    replayer._enqueue(8)
    assert [event[1] for event in fake_ttnn.events if event[0] == "execute"] == [5, 8]


def test_untracked_scope_replays_only_the_allowed_traces(fake_allocator, fake_ttnn) -> None:
    """W25: the streamed prefill's slab bodies (``allowed_trace_ids``) replay inside the scope; any other replay is
    refused."""

    scope = segments.Qwen38UntrackedEagerScope("mesh", label="streamed prefill", allowed_trace_ids=(11, 12))
    with scope:
        segments.ttnn._ttnn_execute_trace("mesh", 11, cq_id=0, blocking=False)
        segments.ttnn._ttnn_execute_trace("mesh", 12, cq_id=0, blocking=False)
        with pytest.raises(segments.Qwen38SegmentError, match="trace replay 13 inside"):  # allow-pytest.raises: guard
            segments.ttnn._ttnn_execute_trace("mesh", 13, cq_id=0, blocking=False)
    assert [event[1] for event in fake_ttnn.events if event[0] == "execute"] == [11, 12]
    assert scope.summary()["allowed_replays"] == 2


def test_disabled_untracked_scope_is_a_pass_through(fake_allocator, fake_ttnn) -> None:
    scope = segments.Qwen38UntrackedEagerScope("mesh", enabled=False)
    with scope:
        assert fake_allocator.scopes == [] and not scope.active
        fake_allocator.blocks["DRAM"].add((1, 1))
        segments.ttnn._ttnn_execute_trace("mesh", 3, cq_id=0, blocking=False)
    assert fake_allocator.views == 0 and ("execute", 3) in fake_ttnn.events


def test_streamed_prefill_tracked_env(monkeypatch) -> None:
    monkeypatch.delenv(segments.STREAMED_PREFILL_TRACKED_ENV, raising=False)
    assert segments.streamed_prefill_tracked_from_env() is False
    monkeypatch.setenv(segments.STREAMED_PREFILL_TRACKED_ENV, "1")
    assert segments.streamed_prefill_tracked_from_env() is True
    monkeypatch.setenv(segments.STREAMED_PREFILL_TRACKED_ENV, "maybe")
    with pytest.raises(ValueError):  # allow-pytest.raises: env contract
        segments.streamed_prefill_tracked_from_env()


def test_chain_runs_only_the_streamed_path_untracked(fake_allocator, monkeypatch) -> None:
    """The chain's ``prefill_runner`` call: untracked when the prompt takes the streamed path (``min_rows`` rows past
    the alignment steps) on a chain with traces, the alignment steps' forced steps run before the scope (tracked) and
    the runner from the aligned position; tracked and unchanged otherwise."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session_module
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import (
        Qwen38PrefillResult,
        Qwen38PrefillTiming,
    )

    monkeypatch.setattr(session_module, "TRACE_ALLOC_TRACKING", True)
    chain = _segmented_chain(SimpleNamespace(segments=3, trace_ids=[1, 2, 3], released=False), head_cursor=1)
    chain.construction = SimpleNamespace(builder=SimpleNamespace(mesh_device="mesh"))
    chain.head_trace_ids, chain.tail_trace_ids = [], []
    chain.chunk_trace_id = chain.long_chunk_trace_id = chain.slab_trace_id = None
    chain.streamed_prefill_tracked = False
    calls = []

    def runner(chain_, token_ids, *, forced_step, start_position, ple_context, **kwargs):
        calls.append((list(token_ids), start_position, ple_context, list(fake_allocator.scopes)))
        aligned = session_module.alignment_steps(start_position, len(token_ids))
        for token in token_ids[:aligned]:
            ple_context = forced_step(token, ple_context)
        timing = Qwen38PrefillTiming(aligned, 0, 0, (), (), None, 0.0, 1.0)
        return Qwen38PrefillResult(start_position + len(token_ids), ple_context, timing)

    runner.min_rows = 512
    chain.prefill_runner = runner
    steps = []

    def forced_step(token, context):
        steps.append((token, context, list(fake_allocator.scopes)))
        return context + 1

    tokens = list(range(600))
    result = chain.chunk_prefill(tokens, start_position=3, ple_context=0, forced_step=forced_step)
    assert steps == [(token, token, []) for token in range(29)]  # 3 -> 32: before the scope, tracked
    assert calls[-1] == (tokens[29:], 32, 29, ["mesh"])
    assert result.position == 603 and result.ple_context == 29 and result.timing.alignment_steps == 29
    assert chain.last_prefill_scope["enabled"] and chain.last_prefill_scope["checks"] == 1
    steps.clear()
    chain.chunk_prefill(tokens[:300], start_position=3, ple_context=0, forced_step=forced_step)  # the short path
    assert calls[-1][1:] == (3, 0, []) and len(steps) == 29 and chain.last_prefill_scope is None
    chain.streamed_prefill_tracked = True  # QWEN38_STREAMED_PREFILL_TRACKED=1
    chain.chunk_prefill(tokens, start_position=0, ple_context=0, forced_step=forced_step)
    assert calls[-1][1:] == (0, 0, []) and chain.last_prefill_scope is None
    chain.streamed_prefill_tracked = False
    chain.segment_captures = []  # the eager chain: no traces registered
    chain.chunk_prefill(tokens, start_position=0, ple_context=0, forced_step=forced_step)
    assert calls[-1][1:] == (0, 0, [])


def test_streamed_prefill_body_replays_no_trace() -> None:
    """The untracked scope's contract on the streamed prefill: its module issues no trace replay of its own (the chain
    runs the alignment steps' forced steps before the scope; at run time the scope refuses any replay) -- except the
    slab bodies through ``slab_traces`` (W25: ``traces.replay``, allowed by the scope's ``allowed_trace_ids``)."""

    import io
    import tokenize
    from pathlib import Path

    source = Path(segments.__file__).with_name("streamed_prefill.py").read_text()
    names = {
        token.string for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.NAME
    }
    assert not names & {"execute_trace", "_ttnn_execute_trace", "replay_commit", "Qwen38SegmentReplayer"}
    assert source.count("replay(") == source.count("traces.replay(") == 1


def test_host_cut_staging_env_selects_the_staged_parts(monkeypatch) -> None:
    for value, parts in (("", {"read", "image"}), ("1", {"read", "image"}), ("0", set()), ("read", {"read"}), ("image", {"image"})):
        monkeypatch.setenv(segments.HOST_CUT_STAGING_ENV, value)
        assert segments.host_cut_staging_from_env() == parts
    monkeypatch.setenv(segments.HOST_CUT_STAGING_ENV, "both")
    with pytest.raises(ValueError):
        segments.host_cut_staging_from_env()


@pytest.mark.parametrize("defer_env", ["", "0"])
def test_replayer_runs_deferred_cut_bookkeeping_after_the_next_enqueue(fake_ttnn, monkeypatch, defer_env) -> None:
    """D43: a packed call's ``defer``-ed bookkeeping runs right after the next segment is enqueued, before the next
    cut's read, and the last cut's before ``run`` returns; ``QWEN38_HOST_CUT_DEFER=0``: ``defer`` returns False (the
    caller runs it inline, before the write). The writes are the same either way."""

    monkeypatch.setenv(segments.HOST_CUT_DEFER_ENV, defer_env)
    events = fake_ttnn.events
    replayer = segments.Qwen38SegmentReplayer(object())
    assert replayer.defer_bookkeeping == (defer_env != "0")

    class Routed:
        def __call__(self, layer, hidden, indices, scores, out=None):
            raise AssertionError("the packed path is expected")

        def packed(self, layer, bits, rows, out):
            hidden, _, _ = unpack_host_routed_readback(bits, rows)

            def work() -> None:  # reads the readback view, as the expert cache's observation does
                events.append(("bookkeeping", layer, int(bits.reshape(-1)[0])))

            if not replayer.defer(work):
                work()
            return out.copy_(hidden.float() * layer)

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    readbacks = {layer: SimpleNamespace(name=f"rb{layer}") for layer in (5, 6)}
    with recorder.capture("decode") as trace:
        for layer in (5, 6):
            recorder.host_routed_cut(fake_moe(layer), Qwen38HostRoutedExperts(layer, Routed()), readbacks[layer])
    hidden = {layer: torch.full((1, HIDDEN_SIZE), float(layer)).to(torch.bfloat16) for layer in (5, 6)}
    for layer in (5, 6):
        fake_ttnn.readbacks[id(readbacks[layer])] = packed_readback(hidden[layer], torch.zeros((1, TOP_K)), torch.zeros((1, TOP_K)))
    events.clear()
    replayer.run(trace)
    order = [e[:2] for e in events if e[0] in ("execute", "read", "write", "bookkeeping")]
    first = int(fake_ttnn.readbacks[id(readbacks[5])].reshape(-1)[0])
    assert [e for e in events if e[0] == "bookkeeping"] == [("bookkeeping", 5, first), ("bookkeeping", 6, first * 0 + int(fake_ttnn.readbacks[id(readbacks[6])].reshape(-1)[0]))]
    t = trace.trace_ids
    if defer_env == "0":
        assert order == [("execute", t[0]), ("read", "rb5[0]"), ("bookkeeping", 5), ("write", "routed_input[5]"),
                         ("execute", t[1]), ("read", "rb6[0]"), ("bookkeeping", 6), ("write", "routed_input[6]"),
                         ("execute", t[2])]
    else:
        assert order == [("execute", t[0]), ("read", "rb5[0]"), ("write", "routed_input[5]"),
                         ("execute", t[1]), ("bookkeeping", 5), ("read", "rb6[0]"), ("write", "routed_input[6]"),
                         ("execute", t[2]), ("bookkeeping", 6)]
    assert not replayer._deferred
    for layer in (5, 6):
        assert torch.equal(trace.cuts[layer - 5].routed_input.written.reshape(1, HIDDEN_SIZE),
                           (hidden[layer].float() * layer).to(torch.bfloat16))


def test_replayer_flushes_deferred_work_outside_a_replay(fake_ttnn, monkeypatch) -> None:
    """D43: a cut serviced outside ``run`` (depth 0) flushes its own deferred work before returning; a cut's service
    flushes anything still queued before its read; ``flush_deferred`` runs work queued by work, in order."""

    monkeypatch.setenv(segments.HOST_CUT_DEFER_ENV, "1")
    replayer = segments.Qwen38SegmentReplayer(object())
    log = []
    assert replayer.defer(lambda: (log.append(1), replayer.defer(lambda: log.append(3))))
    assert replayer.defer(lambda: log.append(2))
    replayer.flush_deferred()
    assert log == [1, 2, 3] and not replayer._deferred


def test_host_cut_defer_env(monkeypatch) -> None:
    for value, on in (("", True), ("1", True), ("on", True), ("0", False), ("off", False)):
        monkeypatch.setenv(segments.HOST_CUT_DEFER_ENV, value)
        assert segments.host_cut_defer_from_env() is on
    monkeypatch.setenv(segments.HOST_CUT_DEFER_ENV, "maybe")
    with pytest.raises(ValueError):  # allow-pytest.raises: contract
        segments.host_cut_defer_from_env()
