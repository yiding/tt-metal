# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device gates of the chunk pipeline (U20, ttnn/chunk_pipeline.py):

* the split plan (the first offloaded layer, head pieces of near-equal layer counts, one per tail cut) and the switch;
* the DRAM regions on a fake first-fit allocator: the tail region at the bottom of the largest free block (U22; U20's
  placement below the trace buffers' gap as the alternative), the heads kept out of it, the tail kept in it, the tail
  segments' trace buffers in the headroom, the reservation restored, the largest free block whole after the captures,
  the headroom check against the heads, the L1 / DRAM checks at the cuts;
* the recorder's one-shot between-captures hook and cut observer, the replayer's ``between`` callback order;
* the pipelined handle's layout checks and its whole replay;
* the host-routed MoE's early release of the gathered hidden and the routing in a pipelined capture;
* the split's clones (``Qwen38TTNNTextModel._pipeline_tail_inputs``) and the chunk body's pipelined order;
* the chunk driver's pipelined schedule: one head piece of the next chunk per tail cut, the next chunk's inputs at
  the first tail cut, the MTP rows before each tail, the stop poll, the fallbacks to the chunk-by-chunk driver.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import models.demos.blackhole.qwen38_flash_next.ttnn.moe as moe_module
from models.demos.blackhole.qwen38_flash_next.tests.test_segments_no_device import (  # noqa: F401 (fixtures)
    FakeTraceTTNN,
    cut_moe,
    fake_moe,
    fake_ttnn,
    packed_readback,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_prefill_driver as driver_module
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import CHUNK_PAD_TOKEN_ID, Qwen38ChunkPrefill
from models.demos.blackhole.qwen38_flash_next.ttnn import chunk_pipeline, segments
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, LONG_CHUNK_ROWS
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, TOP_K, Qwen38HostRoutedExperts

# -- the split plan ----------------------------------------------------------------------------------------------------


def test_split_plan_tp2_tp1_and_the_mtp_layer() -> None:
    tp2 = chunk_pipeline.plan_chunk_pipeline_split(range(32, 48))
    assert (tp2.split_layer, tp2.tail_cuts, tp2.head_pieces) == (32, 16, 16)
    assert tp2.pause_layers == tuple(range(2, 32, 2))
    # MTP on at TP2: 31 resident + the MTP layer resident, so 31 .. 47 offloaded
    mtp = chunk_pipeline.plan_chunk_pipeline_split(range(31, 48))
    assert (mtp.split_layer, mtp.tail_cuts, mtp.head_pieces) == (31, 17, 17)
    assert len(set(mtp.pause_layers)) == 16 and all(0 < layer < 31 for layer in mtp.pause_layers)
    # the MTP layer offloaded (flat 48) is one more tail cut
    assert chunk_pipeline.plan_chunk_pipeline_split([*range(32, 48), 48]).tail_cuts == 17
    # TP1: 11 resident, 37 cuts: one layer per piece, as many pieces as head layers
    tp1 = chunk_pipeline.plan_chunk_pipeline_split(range(11, 48))
    assert (tp1.split_layer, tp1.tail_cuts, tp1.pause_layers) == (11, 37, tuple(range(1, 11)))
    assert chunk_pipeline.plan_chunk_pipeline_split(range(32, 48), pieces=1).pause_layers == ()
    assert chunk_pipeline.plan_chunk_pipeline_split(range(32, 48), pieces=4).pause_layers == (8, 16, 24)


def test_split_plan_without_a_head_or_a_tail_is_none() -> None:
    assert chunk_pipeline.plan_chunk_pipeline_split(()) is None
    assert chunk_pipeline.plan_chunk_pipeline_split([48]) is None  # only the MTP layer: no backbone tail
    assert chunk_pipeline.plan_chunk_pipeline_split(range(0, 48)) is None  # layer 0 offloaded: no head


@pytest.mark.parametrize(
    "split, pauses, cuts",
    ((0, (), 1), (48, (), 1), (10, (0,), 1), (10, (10,), 1), (10, (5, 3), 1), (10, (3, 3), 1), (10, (), 0)),
)
def test_split_validation(expect_error, split, pauses, cuts) -> None:
    with expect_error(ValueError):
        chunk_pipeline.Qwen38ChunkPipelineSplit(split, pauses, cuts)


@pytest.mark.parametrize(
    "value, expected", ((None, True), ("", True), ("1", True), ("on", True), ("0", False), ("off", False))
)
def test_switch(monkeypatch, value, expected) -> None:
    if value is None:
        monkeypatch.delenv(chunk_pipeline.CHUNK_PIPELINE_ENV, raising=False)
    else:
        monkeypatch.setenv(chunk_pipeline.CHUNK_PIPELINE_ENV, value)
    assert chunk_pipeline.chunk_pipeline_from_env() is expected


def test_switch_refuses_other_values_and_reads_the_tail_size(monkeypatch, expect_error) -> None:
    monkeypatch.setenv(chunk_pipeline.CHUNK_PIPELINE_ENV, "2")
    with expect_error(ValueError):
        chunk_pipeline.chunk_pipeline_from_env()
    monkeypatch.delenv(chunk_pipeline.TAIL_REGION_ENV, raising=False)
    assert chunk_pipeline.tail_region_bytes_per_device_from_env() == chunk_pipeline.DEFAULT_TAIL_REGION_BYTES_PER_DEVICE
    monkeypatch.setenv(chunk_pipeline.TAIL_REGION_ENV, "256")
    assert chunk_pipeline.tail_region_bytes_per_device_from_env() == 256 << 20
    monkeypatch.setenv(chunk_pipeline.TAIL_REGION_ENV, "0")
    with expect_error(ValueError):
        chunk_pipeline.tail_region_bytes_per_device_from_env()
    monkeypatch.delenv(chunk_pipeline.GAP_ENV, raising=False)
    assert chunk_pipeline.gap_bytes_per_device_from_env() == chunk_pipeline.DEFAULT_GAP_BYTES_PER_DEVICE
    monkeypatch.setenv(chunk_pipeline.GAP_ENV, "256")
    assert chunk_pipeline.gap_bytes_per_device_from_env() == 256 << 20
    monkeypatch.setenv(chunk_pipeline.GAP_ENV, "-1")
    with expect_error(ValueError):
        chunk_pipeline.gap_bytes_per_device_from_env()
    monkeypatch.delenv(chunk_pipeline.PLACEMENT_ENV, raising=False)
    assert chunk_pipeline.placement_from_env() == "bottom"
    monkeypatch.setenv(chunk_pipeline.PLACEMENT_ENV, "Top")
    assert chunk_pipeline.placement_from_env() == "top"
    monkeypatch.setenv(chunk_pipeline.PLACEMENT_ENV, "middle")
    with expect_error(ValueError):
        chunk_pipeline.placement_from_env()


def test_filler_pages_divide_the_block() -> None:
    assert chunk_pipeline.filler_page_bytes(96) == 32
    assert chunk_pipeline.filler_page_bytes(3 << 20) == 1 << 20
    assert chunk_pipeline.filler_page_bytes(64 << 20) == chunk_pipeline.FILLER_PAGE_BYTES


# -- the DRAM regions on a fake allocator ------------------------------------------------------------------------------

MiB = 1 << 20
BASE = 5_848_704  # a buffer's address minus its block's address in the allocator view


class FakeDram:
    """One bank's first fit from the bottom over ``[0, size)`` with some fixed allocations (:meth:`trace_buffer`: first
    fit from the top, the dynamic trace buffers); buffers report ``BASE + address``; a separate L1 block set."""

    def __init__(self, size: int, fixed=()) -> None:
        self.size = size
        self.blocks: dict[int, tuple[int, int]] = {}  # handle -> (address, size)
        self.l1: set[tuple[int, int]] = set()
        self.first_fit = True
        for address, length in fixed:
            self.blocks[-1 - len(self.blocks)] = (address, length)
        self.handles = iter(range(1, 10**9))

    def allocated(self, mesh=None) -> frozenset:
        return frozenset(self.blocks.values())

    def free(self, mesh=None) -> list[tuple[int, int]]:
        taken = sorted(self.blocks.values())
        free, cursor = [], 0
        for address, length in taken:
            if address > cursor:
                free.append((cursor, address - cursor))
            cursor = max(cursor, address + length)
        if cursor < self.size:
            free.append((cursor, self.size - cursor))
        return free

    def allocate(self, mesh, size: int, banks: int = 8, top_down: bool = False):
        candidates = [block for block in self.free() if block[1] >= size]
        if not candidates:
            raise MemoryError(f"no {size} B block")
        if top_down or not self.first_fit:
            address = candidates[-1][0] + candidates[-1][1] - size
        else:
            address = candidates[0][0]
        handle = next(self.handles)
        self.blocks[handle] = (address, size)
        return handle

    def trace_buffer(self, size: int):
        return self.allocate("mesh", size, top_down=True)

    def deallocate(self, handle) -> None:
        del self.blocks[handle]

    def address(self, handle) -> int:
        return BASE + self.blocks[handle][0]

    def largest(self) -> tuple[int, int]:
        return max(self.free(), key=lambda block: block[1])

    def regions(self, tail=64 * MiB, gap=128 * MiB, placement="bottom"):
        return chunk_pipeline.Qwen38DramRegions(
            "mesh",
            tail * 8,
            gap_bytes_per_device=gap * 8,
            placement=placement,
            allocate=self.allocate,
            deallocate=self.deallocate,
            address=self.address,
            free_blocks=self.free,
            allocated_blocks=self.allocated,
            l1_blocks=lambda mesh: {"L1": frozenset(self.l1), "L1_SMALL": frozenset()},
            num_banks=8,
        )


def test_regions_put_the_tail_at_the_bottom_of_the_largest_block() -> None:
    dram = FakeDram(1024 * MiB, fixed=[(0, 10 * MiB), (12 * MiB, 30 * MiB), (900 * MiB, 124 * MiB)])
    regions = dram.regions()
    # the largest free block is [42, 900) MiB: the region is its first 64 MiB (the used block below it)
    assert regions.tail == (42 * MiB, 106 * MiB) and regions.block == (42 * MiB, 900 * MiB)
    assert dram.free() == [(10 * MiB, 2 * MiB), (106 * MiB, 794 * MiB)]
    assert regions.stats["largest_free"] == [42 * MiB, 858 * MiB] and regions.stats["placement"] == "bottom"


def test_regions_top_placement_puts_the_tail_below_the_gap() -> None:
    dram = FakeDram(1024 * MiB, fixed=[(0, 10 * MiB), (12 * MiB, 30 * MiB), (900 * MiB, 124 * MiB)])
    regions = dram.regions(placement="top")
    # U20: the region ends 128 MiB below the block's top
    assert regions.tail == (900 * MiB - 128 * MiB - 64 * MiB, 900 * MiB - 128 * MiB)
    assert dram.free() == [(10 * MiB, 2 * MiB), (42 * MiB, regions.tail[0] - 42 * MiB), (regions.tail[1], 128 * MiB)]


def test_regions_refuse_a_small_largest_block_and_a_non_first_fit_allocator(expect_error) -> None:
    with expect_error(segments.Qwen38SegmentError, match="need more"):
        FakeDram(200 * MiB).regions()
    with expect_error(ValueError, match="placement"):
        FakeDram(1024 * MiB).regions(placement="middle")
    dram = FakeDram(1024 * MiB, fixed=[(0, 10 * MiB)])
    dram.first_fit = False
    with expect_error(segments.Qwen38SegmentError, match="not first fit"):
        dram.regions()
    assert dram.allocated() == {(0, 10 * MiB)}  # nothing left behind


def test_regions_keep_heads_out_of_the_tail_and_the_tail_in_it() -> None:
    dram = FakeDram(1024 * MiB, fixed=[(0, 10 * MiB), (1000 * MiB, 24 * MiB)])
    regions = dram.regions()
    low, high = regions.tail
    assert (low, high) == (10 * MiB, 74 * MiB)
    regions.enter_head()
    head = dram.allocate("mesh", 5 * MiB)  # a head transient: above the region
    assert dram.blocks[head][0] == high
    head_trace = dram.trace_buffer(1 * MiB)  # the head segment's trace buffer: at the top
    regions.observe_cut(SimpleNamespace(kind=segments.PAUSE, label="head 2"))
    assert regions.head_ceiling == high + 5 * MiB  # the trace buffer is not a head tensor
    kept = dram.allocate("mesh", 1 * MiB)  # alive into the tail (the split's original, freed after the capture)
    regions.enter_tail()
    headroom = regions.headroom_start()
    assert headroom == 999 * MiB - 128 * MiB and regions.headroom_floor == headroom
    # free: the region, and the headroom under the trace buffers
    assert dram.free() == [(low, 64 * MiB), (headroom, 128 * MiB)]
    tail = dram.allocate("mesh", 3 * MiB)
    assert dram.blocks[tail] == (low, 3 * MiB)
    tail_trace = dram.trace_buffer(1 * MiB)  # the tail segment's trace buffer: in the headroom, not in the region
    assert dram.blocks[tail_trace][0] == 998 * MiB
    regions.observe_cut(SimpleNamespace(kind=segments.RESUME, label="moe layer 32 add"))
    dram.deallocate(tail)
    readback = dram.allocate("mesh", 1 * MiB)  # persistent: stays at the region's bottom
    regions.finish()
    dram.deallocate(kept)
    dram.deallocate(head)
    # the region's free part is reserved again, the outside is free again
    assert [block for block in dram.free() if low <= block[0] < high] == []
    regions.enter_head()  # a second capture
    regions.enter_tail()
    assert dram.free() == [(low + 1 * MiB, 63 * MiB), (998 * MiB - 128 * MiB, 128 * MiB)]
    regions.finish()
    regions.close()
    assert dram.allocated() == {(0, 10 * MiB), (1000 * MiB, 24 * MiB), (low, 1 * MiB), (999 * MiB, MiB), (998 * MiB, MiB)}
    assert regions.stats["cuts_checked"] == 2 and dram.blocks[readback] == (low, 1 * MiB)
    # one free block again, next to the readback
    assert dram.free() == [(low + 1 * MiB, 998 * MiB - low - 1 * MiB)]
    assert regions.stats["after_close"]["free_blocks"] == 1
    assert regions.stats["after_close"]["region_kept"] == [low, low + 1 * MiB]
    del head_trace, tail_trace


def capture_chunks(dram: FakeDram, regions, *, chunks=2, layers=4) -> None:
    """Two chunk traces' captures on the fake allocator: per head piece a transient alive across the pause and a trace
    buffer; per tail cut a transient, a readback that outlives the capture and a trace buffer."""

    for _chunk in range(chunks):
        regions.enter_head()
        alive = []
        for piece in range(layers):
            alive.append(dram.allocate("mesh", 2 * MiB))
            scratch = dram.allocate("mesh", 3 * MiB)
            dram.deallocate(scratch)
            dram.trace_buffer(MiB // 4)
            regions.observe_cut(SimpleNamespace(kind=segments.PAUSE, label=f"head {piece}"))
        regions.enter_tail()
        for layer in range(layers):
            scratch = dram.allocate("mesh", 4 * MiB)
            dram.allocate("mesh", MiB // 8)  # the readback
            dram.deallocate(scratch)
            dram.trace_buffer(MiB // 4)
            regions.observe_cut(SimpleNamespace(kind=segments.HOST_ROUTED, label=f"moe layer {layer}"))
        regions.finish()
        for handle in alive:
            dram.deallocate(handle)
    regions.close()


@pytest.mark.parametrize("placement", ["bottom", "top"])
def test_regions_leave_the_largest_block_whole_with_the_bottom_placement(placement) -> None:
    """U22: what the tails keep sits next to the used memory below the block, the trace buffers at its top, so the
    largest free block after the captures is the block less what the captures keep. U20's top placement splits it."""

    fixed = [(0, 10 * MiB), (1000 * MiB, 24 * MiB)]
    reference = FakeDram(1024 * MiB, fixed=fixed)
    capture_chunks(reference, _NoRegions(reference))
    dram = FakeDram(1024 * MiB, fixed=fixed)
    regions = dram.regions(placement=placement)
    capture_chunks(dram, regions)
    kept = sum(size for _start, size in dram.allocated()) - sum(size for _start, size in fixed)
    assert kept == sum(size for _start, size in reference.allocated()) - sum(size for _start, size in fixed)
    lowest_trace_buffer = min(start for start, _size in dram.allocated() if start >= 900 * MiB)
    if placement == "bottom":
        # the readbacks packed at the block's bottom (a scratch-sized hole under them, as without the pipeline), the
        # rest one block up to the trace buffers
        low, high = regions.tail
        kept_low, kept_high = regions.stats["after_close"]["region_kept"]
        assert low <= kept_low and kept_high <= low + 6 * MiB
        assert dram.largest() == (kept_high, lowest_trace_buffer - kept_high)
        assert dram.largest()[1] >= reference.largest()[1]
        assert regions.head_ceiling <= regions.headroom_floor
    else:
        assert dram.largest()[1] < reference.largest()[1] - 100 * MiB  # split by the readbacks mid-block


class _NoRegions:
    """The pipeline off: no regions, the same allocations."""

    def __init__(self, dram) -> None:
        pass

    def enter_head(self) -> None:
        pass

    enter_tail = finish = close = enter_head

    def observe_cut(self, cut) -> None:
        pass


def test_regions_refuse_a_headroom_below_a_head_tensor(expect_error) -> None:
    dram = FakeDram(1024 * MiB, fixed=[(0, 10 * MiB)])
    regions = dram.regions(gap=128 * MiB)
    regions.enter_head()
    big = dram.allocate("mesh", 850 * MiB)  # a head tensor alive at its cut, freed before the split
    regions.observe_cut(SimpleNamespace(kind=segments.PAUSE, label="head 1"))
    dram.deallocate(big)
    regions.enter_tail()  # its headroom [896, 1024) MiB covers the head tensor's top
    regions.finish()
    with expect_error(segments.Qwen38SegmentError, match="headroom"):
        regions.close()


def test_regions_accept_trace_buffers_in_the_headroom_only(expect_error) -> None:
    dram = FakeDram(1024 * MiB)
    regions = dram.regions()
    regions.enter_head()
    regions.enter_tail()
    dram.trace_buffer(MiB)
    regions.observe_cut(SimpleNamespace(kind=segments.HOST_ROUTED, label="moe layer 32"))
    stray = next(dram.handles)
    dram.blocks[stray] = (regions.tail[1], MiB)  # in the heads' part (impossible with the fillers: forced here)
    with expect_error(segments.Qwen38SegmentError, match="outside the tail region"):
        regions.observe_cut(SimpleNamespace(kind=segments.HOST_ROUTED, label="moe layer 33"))
    dram.deallocate(stray)
    regions.finish()


def test_regions_flag_l1_alive_at_interleaved_cuts_only(expect_error) -> None:
    dram = FakeDram(1024 * MiB)
    regions = dram.regions()
    regions.enter_head()
    regions.enter_tail()
    dram.l1.add((1_398_336, 1024))
    regions.observe_cut(SimpleNamespace(kind=segments.HOST_ROUTED, label="moe layer 32"))  # its shared expert follows
    with expect_error(segments.Qwen38SegmentError, match="L1 block"):
        regions.observe_cut(SimpleNamespace(kind=segments.RESUME, label="moe layer 32 add"))
    regions.interleaved_kinds = frozenset({segments.PAUSE, segments.HOST_ROUTED})  # a capture without overlap
    with expect_error(segments.Qwen38SegmentError, match="L1 block"):
        regions.observe_cut(SimpleNamespace(kind=segments.HOST_ROUTED, label="moe layer 32"))
    regions.finish()


def test_regions_flag_dram_on_the_wrong_side(expect_error) -> None:
    dram = FakeDram(1024 * MiB)
    regions = dram.regions()
    regions.enter_head()
    regions.enter_tail()
    stray = next(dram.handles)
    dram.blocks[stray] = (regions.tail[1], MiB)  # (impossible with the fillers: forced here)
    with expect_error(segments.Qwen38SegmentError, match="outside the tail region"):
        regions.observe_cut(SimpleNamespace(kind=segments.HOST_ROUTED, label="moe layer 33"))
    dram.deallocate(stray)
    regions.finish()


def test_fill_free_leaves_nothing_free_or_raises(expect_error) -> None:
    dram = FakeDram(1024 * MiB, fixed=[(0, MiB), (3 * MiB, MiB), (7 * MiB, MiB)])
    regions = dram.regions()
    before = dram.allocated()
    fillers = regions.fill_free()
    assert dram.free() == []
    for filler in fillers:
        dram.deallocate(filler)
    assert dram.allocated() == before
    regions._allocate = lambda mesh, size, banks=8: dram.allocate(mesh, max(32, size // 2))  # a short filler leaves space
    with expect_error(segments.Qwen38SegmentError, match="still free"):
        regions.fill_free()
    assert dram.allocated() == before


# -- recorder hooks, the replayer's ``between`` -----------------------------------------------------------------------


def test_recorder_runs_the_between_captures_hook_once_outside_any_capture(fake_ttnn) -> None:
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    observed = []
    recorder.cut_observer = lambda cut: observed.append((cut.label, fake_ttnn.open is not None))
    recorder.between_captures = lambda: fake_ttnn.events.append(("hook", fake_ttnn.open))
    with recorder.capture("chunk") as trace:
        recorder.pause("split")
        recorder.pause("later")
    assert fake_ttnn.events == [
        ("begin", 100),
        ("end", 100),
        ("hook", None),  # between the end and the next begin
        ("begin", 101),
        ("end", 101),
        ("begin", 102),
        ("end", 102),
    ]
    assert observed == [("split", True), ("later", True)]  # the observer sees the cut before its segment ends
    assert recorder.between_captures is None and trace.segments == 3


def _host_routed_trace(fake_ttnn, *, overlap: bool, layers=(32, 33)):
    def routed(layer, hidden, indices, scores, out=None):
        fake_ttnn.events.append(("routed", layer))
        out.zero_()
        return out

    recorder = segments.Qwen38SegmentRecorder(mesh_device=object(), overlap=overlap)
    with recorder.capture("chunk") as trace:
        for index in range(2):
            recorder.pause(f"head {index}")
        recorder.between_captures = None
        trace_cuts = []
        for layer in layers:
            readback = SimpleNamespace(name=f"rb{layer}")
            experts = Qwen38HostRoutedExperts(layer, routed)
            recorder.host_routed_cut(fake_moe(layer), experts, readback)
            recorder.host_routed_resume(fake_moe(layer), experts)
            trace_cuts.append(readback)
            fake_ttnn.readbacks[id(readback)] = packed_readback(
                torch.zeros((1, HIDDEN_SIZE)), torch.zeros((1, TOP_K)), torch.zeros((1, TOP_K), dtype=torch.int64)
            )
    trace.cuts[1].label = chunk_pipeline.SPLIT_PAUSE
    return trace


@pytest.mark.parametrize("overlap, read_cq", ((True, 1), (True, 0), (False, 1), (False, 0)))
def test_replayer_queues_between_after_the_cut_segments_and_before_the_read(fake_ttnn, overlap, read_cq) -> None:
    trace = _host_routed_trace(fake_ttnn, overlap=overlap, layers=(32,))
    fake_ttnn.events.clear()
    replayer = segments.Qwen38SegmentReplayer(object(), read_cq_id=read_cq)
    cursor = replayer.run(trace, 2, between=lambda: fake_ttnn.events.append(("between",)))
    assert cursor == trace.segments
    image = ("image", (1, 1, 1, HIDDEN_SIZE), torch.bfloat16)
    if overlap:  # segments 2 (to the readback), 3 (shared expert), 4 (the add)
        cut = [("execute", 102)]
        if read_cq:
            cut += [("record", 0), ("execute", 103), ("between",), ("wait", 1, ("event", 0)), ("read", "rb32[0]", 1)]
        else:  # one queue (U22): the read first, so it does not wait for what ``between`` queues
            cut += [("execute", 103), ("read", "rb32[0]"), ("between",)]
        tail = [("execute", 104)]
    else:
        cut = [("execute", 102)]
        if read_cq:
            cut += [("record", 0), ("between",), ("wait", 1, ("event", 0)), ("read", "rb32[0]", 1)]
        else:
            cut += [("between",), ("read", "rb32[0]")]
        tail = [("execute", 103)]
    assert fake_ttnn.events == [*cut, ("routed", 32), image, ("write", "routed_input[32]"), *tail]


def test_pipelined_chunk_captures_take_the_overlapped_form_without_a_read_queue(fake_ttnn) -> None:
    """V4 / U22: with one queue (or the decode overlap off) the decode recorder is not overlapped; the pipelined chunk
    captures get an overlapped recorder on the same queue (their head pieces go at the resume cuts, where the gathered
    hidden and the routing are released), the unpipelined ones keep the decode recorder."""

    split = chunk_pipeline.Qwen38ChunkPipelineSplit(32, (16,), 16)
    plain = segments.Qwen38SegmentRecorder("mesh", cq_id=0, overlap=False, clock_ns=lambda: 7)
    overlapped = segments.Qwen38SegmentRecorder("mesh", cq_id=0, overlap=True)
    assert chunk_pipeline.chunk_recorder(overlapped, split) is overlapped
    assert chunk_pipeline.chunk_recorder(plain, None) is plain
    chunk = chunk_pipeline.chunk_recorder(plain, split)
    assert chunk is not plain and chunk.overlap and chunk.cq_id == 0 and chunk.mesh_device == "mesh"
    assert chunk.clock_ns() == 7 and chunk.cut_observer is None and not chunk.release_before_resume


def test_pipelined_handle_checks_its_layout_and_replays_whole(fake_ttnn, monkeypatch, expect_error) -> None:
    trace = _host_routed_trace(fake_ttnn, overlap=True)
    split = chunk_pipeline.Qwen38ChunkPipelineSplit(32, (16,), 2)
    synchronized = []
    monkeypatch.setattr(chunk_pipeline.ttnn, "synchronize_device", lambda mesh: synchronized.append(mesh))
    replayer = segments.Qwen38SegmentReplayer(object(), read_cq_id=1)
    handle = chunk_pipeline.Qwen38PipelinedChunkReplay(trace, replayer, split)
    assert handle.head_segments == 2 and handle.tail_cuts == 2 and chunk_pipeline.pipelined(handle)
    assert handle.trace_ids == tuple(trace.trace_ids)
    fake_ttnn.events.clear()
    handle.replay(blocking=True)
    executed = [event[1] for event in fake_ttnn.events if event[0] == "execute"]
    assert executed == list(trace.trace_ids) and synchronized == [replayer.mesh_device]
    with expect_error(segments.Qwen38SegmentError):
        handle.enqueue_head_piece(2)
    with expect_error(segments.Qwen38SegmentError, match="host-routed cuts"):
        chunk_pipeline.Qwen38PipelinedChunkReplay(trace, replayer, chunk_pipeline.Qwen38ChunkPipelineSplit(32, (16,), 3))
    with expect_error(segments.Qwen38SegmentError, match="pauses for"):
        chunk_pipeline.Qwen38PipelinedChunkReplay(trace, replayer, chunk_pipeline.Qwen38ChunkPipelineSplit(32, (), 2))
    trace.cuts[1].label = "head 1"
    with expect_error(segments.Qwen38SegmentError, match="split pause"):
        chunk_pipeline.Qwen38PipelinedChunkReplay(trace, replayer, split)


# -- the host-routed MoE in a pipelined capture -----------------------------------------------------------------------


def test_pipelined_capture_releases_the_gathered_hidden_and_routing_before_resume(cut_moe, monkeypatch) -> None:
    module, tensors, events = cut_moe.module, cut_moe.tensors, cut_moe.events
    module.host_routed_pad = SimpleNamespace(name="pad")
    monkeypatch.setattr(moe_module, "_topology_key", lambda tensor: "replicated")
    references = []
    module._host_routed_sum = None
    module._add_host_routed = (
        lambda out, routed, full: references.append(full.name) or events.append(("add-routed",)) or tensors["summed"]
    )
    cut = lambda moe, experts, readback: events.append(("cut",))
    resume = lambda moe, experts: events.append(("resume",))
    experts = Qwen38HostRoutedExperts(7, lambda *args: None, cut=cut, resume=resume, release_before_resume=True)
    module.forward(tensors["hidden_sharded"], experts, None)
    resumed = events.index(("resume",))
    released_before = [event[1] for event in events[:resumed] if event[0] == "deallocate"]
    assert {"full_hidden", "scores", "indices"} <= set(released_before)
    assert references == ["pad"]
    released = [event[1] for event in events if event[0] == "deallocate"]
    assert released.count("full_hidden") == 1 and released.count("scores") == 1  # released once
    # without the flag: the old order (released after the add)
    events.clear()
    references.clear()
    module.forward(tensors["hidden_sharded"], Qwen38HostRoutedExperts(7, lambda *a: None, cut=cut, resume=resume), None)
    resumed = events.index(("resume",))
    assert "full_hidden" not in [event[1] for event in events[:resumed] if event[0] == "deallocate"]
    assert references == ["full_hidden"]


def test_pipelined_capture_refuses_a_pad_of_another_topology(cut_moe, monkeypatch, expect_error) -> None:
    module, tensors, events = cut_moe.module, cut_moe.tensors, cut_moe.events
    module.host_routed_pad = SimpleNamespace(name="pad")
    monkeypatch.setattr(moe_module, "_topology_key", lambda tensor: tensor.name)
    module._add_host_routed = lambda out, routed, full: tensors["summed"]
    experts = Qwen38HostRoutedExperts(
        7, lambda *a: None, cut=lambda *a: None, resume=lambda *a: None, release_before_resume=True
    )
    with expect_error(RuntimeError):
        module.forward(tensors["hidden_sharded"], experts, None)


def test_hybrid_experts_pass_the_recorder_release_flag(monkeypatch) -> None:
    from contextlib import contextmanager

    from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid

    owner = object.__new__(hybrid.Qwen38HybridExperts)
    owner.plan = SimpleNamespace(offloaded=(5,))
    owner.cpu = None
    owner.serve_mtp = False
    owner._probe_slots = None

    @contextmanager
    def layer(index, namespace="backbone"):
        yield (Qwen38HostRoutedExperts(index, lambda *a: None), None)

    owner.resident_set = SimpleNamespace(layer=layer)
    recorder = segments.Qwen38SegmentRecorder(mesh_device=object())
    owner._recorder = recorder
    for flag in (False, True):
        recorder.release_before_resume = flag
        with owner.layer(5) as packed:
            assert packed[0].release_before_resume is flag and packed[0].cut == recorder.host_routed_cut


# -- the split's clones and the chunk body's order --------------------------------------------------------------------


class _T:
    def __init__(self, name):
        self.name = name

    def memory_config(self):
        return f"mc:{self.name}"


def test_split_clones_every_crossing_tensor_and_releases_or_keeps_the_heads(monkeypatch) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

    log = []
    monkeypatch.setattr(
        model_module.ttnn,
        "clone",
        lambda tensor, memory_config: log.append(("clone", tensor.name, memory_config)) or _T(f"{tensor.name}'"),
    )
    monkeypatch.setattr(model_module, "_deallocate_unique", lambda *ts: log.extend(("free", t.name) for t in ts))
    rope = model_module.Qwen38TTNNRoPEInputs(None, _T("cos"), _T("sin"), _T("bcos"), _T("bsin"))
    qsa = qsa_module.Qwen38TTNNQSAChunkInputs(
        rows=32,
        kv_block_start=_T("kv"),
        block_index_i32=(_T("b0"), _T("b1")),
        indexer_neg_mask=_T("mask"),
        row_keep_bits=_T("keep"),
        row_fill=_T("fill"),
    )
    monkeypatch.setattr(type(qsa), "deallocate", lambda self: log.append(("free", "qsa")))
    selectors = gdn_module.Qwen38TTNNRowsSelectors(
        2, _T("committed"), (_T("o0"), _T("o1")), _T("history"), None, accepted=_T("accepted")
    )
    monkeypatch.setattr(type(selectors), "deallocate", lambda self: log.append(("free", "selectors")))
    residual, tail_rope, tail_qsa, tail_selectors = model_module.Qwen38TTNNTextModel._pipeline_tail_inputs(
        _T("residual"), rope, qsa, selectors
    )
    cloned = [entry[1] for entry in log if entry[0] == "clone"]
    assert cloned == [
        *("residual", "cos", "sin", "bcos", "bsin", "kv", "b0", "b1", "mask", "keep", "fill"),
        *("committed", "o0", "o1", "history", "accepted"),
    ]
    assert ("clone", "residual", "mc:residual") in log  # each clone keeps its tensor's memory config
    assert [entry[1] for entry in log if entry[0] == "free"] == ["residual", "qsa", "selectors"]  # not the RoPE rows
    assert residual.name == "residual'" and tail_rope.cos.name == "cos'" and tail_qsa.block_index_i32[1].name == "b1'"
    assert tail_qsa.compressed_tile_i32 is None and tail_selectors.accepted.name == "accepted'"
    assert tail_selectors.committed_mask_c is None
    log.clear()
    keep = []
    model_module.Qwen38TTNNTextModel._pipeline_tail_inputs(_T("residual"), rope, qsa, None, keep=keep)
    assert [entry for entry in log if entry[0] == "free"] == [] and len(keep) == 2
    for release in keep:
        release()
    assert [entry[1] for entry in log if entry[0] == "free"] == ["residual", "qsa"]


def test_chunk_body_advances_the_position_in_the_head_and_clones_at_the_split(monkeypatch) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module

    log = []
    model = object.__new__(model_module.Qwen38TTNNTextModel)
    model._validate_generic_state = lambda state: None
    model._validate_chunk_state = lambda state: None
    model.qsa_position_constants = None
    model._embed_residual_rows_from_device_token = lambda token, feature_rows: log.append("embed") or _T("r")

    class Layer:
        def __init__(self, index):
            self.index = index

        def forward_chunk_generic(self, residual, *args, rope_rows, qsa_chunk, selectors, **kwargs):
            log.append(("layer", self.index, rope_rows.cos.name, qsa_chunk.name, selectors.name))
            return residual

    model.layers = [Layer(index) for index in range(48)]
    monkeypatch.setattr(model_module, "BACKBONE_LAYERS", 48)
    rope = SimpleNamespace(cos=_T("cos"))
    qsa = _T("qsa")
    qsa.deallocate = lambda: log.append("free qsa")
    selectors = _T("sel")
    selectors.deallocate = lambda: log.append("free sel")
    selectors.accepted = _T("acc")
    monkeypatch.setattr(model_module.gdn_module, "build_rows_selectors", lambda accepted, constants: selectors)
    monkeypatch.setattr(model_module.qsa_module, "derive_qsa_chunk_inputs", lambda *a: log.append("derive") or qsa)
    monkeypatch.setattr(model_module, "_deallocate_unique", lambda *ts: None)
    tail_rope = SimpleNamespace(cos=_T("cos'"), deallocate=lambda: log.append("free rope'"))
    tail_qsa = _T("qsa'")
    tail_qsa.deallocate = lambda: log.append("free qsa'")
    tail_sel = _T("sel'")
    tail_sel.deallocate = lambda: log.append("free sel'")
    tail_sel.accepted = _T("acc'")
    model._pipeline_tail_inputs = lambda residual, r, q, s, keep=None: (
        log.append(("split", r.cos.name, keep)) or (residual, tail_rope, tail_qsa, tail_sel)
    )
    position = SimpleNamespace(scalar=None, advance_by=lambda rows: log.append(("advance", rows)))
    state = SimpleNamespace(position=position, layers=[None] * 48)
    chunk = SimpleNamespace(
        rows=CHUNK_ROWS,
        accepted=None,
        rows_constants=None,
        rope_rows=rope,
        qsa_chunk_constants=None,
        token_row=None,
        feature_rows=SimpleNamespace(tensor=None),
        layers=[None] * 48,
        ple_rows=None,
    )
    split = chunk_pipeline.Qwen38ChunkPipelineSplit(32, (16,), 16)
    boundaries = []
    model.forward_prefill_chunk_generic(
        chunk, state, pipeline=split, boundary=lambda kind, layer: boundaries.append((kind, layer)), pipeline_keep=[]
    )
    assert boundaries == [("head", 16), ("split", 32)]
    assert log[:3] == ["derive", ("advance", CHUNK_ROWS), "embed"]
    assert log[3 : 3 + 32] == [("layer", index, "cos", "qsa", "sel") for index in range(32)]
    assert log[35][0] == "split" and log[35][2] == []
    assert log[36 : 36 + 16] == [("layer", index, "cos'", "qsa'", "sel'") for index in range(32, 48)]
    assert ("advance", CHUNK_ROWS) not in log[4:]
    assert {"free qsa'", "free sel'", "free rope'"} <= set(log[52:])
    # without the pipeline: the position advances last, no boundary, no clones
    log.clear()
    boundaries.clear()
    model.forward_prefill_chunk_generic(chunk, state)
    assert log[-1] == ("advance", CHUNK_ROWS) and boundaries == [] and not [e for e in log if e[0] == "split"]


# -- the chunk driver's pipelined schedule ----------------------------------------------------------------------------


class FakePipelinedHandle(chunk_pipeline.Qwen38PipelinedChunkReplay):
    """A pipelined chunk handle logging its head pieces and tail segments; ``between`` is called at each tail cut."""

    def __init__(self, name: str, log: list, head_segments: int, cuts: int) -> None:  # noqa: D107 (no trace)
        self.name, self.log, self.head_segments, self.cuts = name, log, head_segments, cuts

    def __repr__(self) -> str:
        return f"FakePipelinedHandle({self.name})"

    @property
    def trace_ids(self):
        return (self.name,)

    def enqueue_head_piece(self, index: int) -> None:
        assert 0 <= index < self.head_segments
        self.log.append(("head", self.name, index))

    def run_tail(self, between=None) -> None:
        for cut in range(self.cuts):
            self.log.append(("tail", self.name, cut))
            if between is not None:
                between()
        self.log.append(("tail-end", self.name))

    def replay(self, *, blocking: bool = False) -> None:
        self.log.append(("whole", self.name))


class FakeExtension:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows

    def write_tokens(self, model, tokens, features=None):
        self.log.append(("mtp-rows", self.rows, tuple(tokens)))

    def reset_chunk(self):
        self.log.append(("mtp-reset", self.rows))

    def finish_chunk(self, model, *, prefilled):
        self.log.append(("mtp-finish", prefilled))


SHORT = SimpleNamespace(rows=CHUNK_ROWS)
LONG = SimpleNamespace(rows=LONG_CHUNK_ROWS)


def _driver(prefill_fakes, *, cuts=3, heads=2, long=False, mtp=False, **kwargs):
    log = prefill_fakes.log
    short = FakePipelinedHandle("S", log, heads, cuts)
    long_handle = FakePipelinedHandle("L", log, heads + 1, cuts) if long else None
    return Qwen38ChunkPrefill(
        prefill_fakes.model,
        "mesh",
        "state",
        SHORT,
        short,
        forced_step=prefill_fakes.forced_step,
        long_chunk_state=LONG if long else None,
        long_chunk_trace_id=long_handle,
        mtp=FakeExtension(log, CHUNK_ROWS) if mtp else None,
        long_mtp=FakeExtension(log, LONG_CHUNK_ROWS) if mtp and long else None,
        **kwargs,
    )


def test_pipelined_driver_queues_one_head_piece_per_tail_cut(prefill_fakes) -> None:
    tokens = [1000 + index for index in range(100)]  # 3 full 32-row chunks and a 4-row tail
    prefill = _driver(prefill_fakes)
    short = prefill.chunk_trace_id
    result = prefill.run(tokens, start_position=0, ple_context=None)
    assert result.timing.pipelined and result.position == 100 and result.timing.chunks == 4
    chunks = [tokens[offset : offset + 32] for offset in range(0, 100, 32)]
    padded = [tuple(chunk + [CHUNK_PAD_TOKEN_ID] * (32 - len(chunk))) for chunk in chunks]
    log = [entry for entry in prefill_fakes.log if entry[0] != "prepare"]
    expected = [("synchronize",), ("reset", "state", 32), ("verify", short)]
    expected += [("upload", 32, padded[0]), ("head", "S", 0), ("head", "S", 1)]
    for index in range(4):
        nxt = index + 1 if index < 3 else None
        for cut in range(3):
            expected.append(("tail", "S", cut))
            if nxt is not None and cut == 0:
                if nxt == 3:
                    expected.append(("accepted", CHUNK_ROWS, 3))  # the padded tail's accept count
                expected.append(("upload", 32, padded[nxt]))
            if nxt is not None and cut < 2:
                expected.append(("head", "S", cut))
        expected.append(("tail-end", "S"))
    expected += [("synchronize",), ("finish", CHUNK_ROWS, 100), ("synchronize",)]
    assert log == expected
    serial = [entry for entry in prefill_fakes.log if entry[0] == "prepare"]
    assert [entry[2] for entry in serial] == padded  # each chunk prepared once, in order


def test_pipelined_driver_matches_the_serial_driver_and_runs_leftover_head_pieces(prefill_fakes) -> None:
    tokens = [7 + index for index in range(300)]
    serial_log = []
    fakes = prefill_fakes
    pipelined = _driver(fakes, cuts=2, heads=4, long=True, mtp=True).run(
        tokens, start_position=37, ple_context=(1, 2), following_token=5
    )
    log = list(fakes.log)
    fakes.log.clear()
    serial = _driver(fakes, cuts=2, heads=4, long=True, mtp=True)
    serial.pipeline = False
    reference = serial.run(tokens, start_position=37, ple_context=(1, 2), following_token=5)
    serial_log = list(fakes.log)
    assert pipelined.timing.pipelined and not reference.timing.pipelined
    assert (pipelined.position, pipelined.ple_context) == (reference.position, reference.ple_context)
    assert pipelined.timing.chunks == reference.timing.chunks and pipelined.timing.long_chunks == 1
    # the same uploads, accepts and MTP rows in the same order
    for kind in ("upload", "accepted", "mtp-rows", "forced_step", "prepare", "finish"):
        assert [entry for entry in log if entry[0] == kind] == [entry for entry in serial_log if entry[0] == kind]
    # 27 alignment steps to 64, then S, S (lead-in), L, S, S, S(padded): each chunk's head is whole before its tail
    order = [entry for entry in log if entry[0] in ("head", "tail", "tail-end", "mtp-rows", "upload")]
    tails = [index for index, entry in enumerate(order) if entry[0] == "tail" and entry[2] == 0]
    heads = [index for index, entry in enumerate(order) if entry[0] == "head" and entry[2] == 0]
    assert len(tails) == len(heads) == 6
    for chunk, (head, tail) in enumerate(zip(heads, tails)):
        handle = order[head][1]
        pieces = [entry for entry in order[head:tail] if entry[0] == "head" and entry[1] == handle]
        assert len(pieces) == (5 if handle == "L" else 4)  # every head piece queued before the chunk's tail
        assert order[tail - 1][0] == "mtp-rows"  # its MTP rows written right before its tail
        if chunk:
            # its first head piece goes in at the previous chunk's first tail cut, behind its inputs' upload
            assert order[head - 2 : head] == [("tail", order[tails[chunk - 1]][1], 0), order[head - 1]]
            assert order[head - 1][0] == "upload"


def test_pipelined_driver_stops_before_the_next_head(prefill_fakes) -> None:
    tokens = list(range(10, 10 + 32 * 6))
    calls = []

    def should_stop():
        calls.append(1)
        return "cancelled" if len(calls) == 1 else None

    result = _driver(prefill_fakes, event_interval=2).run(
        tokens, start_position=0, ple_context=None, should_stop=should_stop
    )
    assert result.stopped == "cancelled" and result.position == 64 and result.timing.chunks == 2
    log = prefill_fakes.log
    assert [entry for entry in log if entry[0] == "upload"] == [
        ("upload", 32, tuple(tokens[:32])),
        ("upload", 32, tuple(tokens[32:64])),
    ]
    assert sum(1 for entry in log if entry[0] == "tail-end") == 2
    assert log[-3:] == [("synchronize",), ("finish", CHUNK_ROWS, 64), ("synchronize",)]


@pytest.mark.parametrize("case", ("one-chunk", "between", "timed", "plain-handle"))
def test_driver_falls_back_to_chunk_by_chunk(prefill_fakes, monkeypatch, case) -> None:
    executed = []
    monkeypatch.setattr(
        driver_module,
        "ttnn",
        SimpleNamespace(
            _ttnn_execute_trace=lambda *a, **k: executed.append(a),
            record_event=lambda mesh, cq_id: None,
            event_synchronize=lambda event: None,
            synchronize_device=lambda mesh: None,
        ),
    )
    prefill = _driver(prefill_fakes)
    tokens = list(range(32 if case == "one-chunk" else 96))
    kwargs = {}
    if case == "between":
        kwargs["between_chunks"] = lambda done, total: None
    if case == "timed":
        kwargs["time_each_chunk"] = True
    if case == "plain-handle":
        prefill.chunk_trace_id = SimpleNamespace(replay=lambda blocking: prefill_fakes.log.append(("whole", "plain")))
    result = prefill.run(tokens, start_position=0, ple_context=None, **kwargs)
    assert not result.timing.pipelined and result.position == len(tokens)
    replays = [entry for entry in prefill_fakes.log if entry[0] == "whole"]
    assert len(replays) == len(tokens) // 32
    assert not [entry for entry in prefill_fakes.log if entry[0] in ("head", "tail")]
