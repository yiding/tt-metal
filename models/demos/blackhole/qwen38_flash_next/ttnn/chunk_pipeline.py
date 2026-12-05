# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The chunk pipeline (U20): the short prompts' chunk driver overlaps the CPU-routed experts of one chunk with the
device work of the next.

The hybrid TP1 / TP2 chain keeps the lowest-numbered MoE layers resident (``hybrid.plan_residency``), so a chunk body
is a **head** (the embedding and the resident layers ``0 .. s - 1``: device only, no cut) and a **tail** (layers
``s .. 47`` and the MTP layer: one host-routed cut per offloaded layer, ``ttnn/segments.py``). While the host reads,
sums and writes chunk *i*'s routed experts at a tail cut, the device has nothing to do. The pipeline gives it chunk
*i + 1*'s head: the head is captured in pieces (pause cuts at layer boundaries) and one piece is queued at each of
chunk *i*'s tail cuts, behind the cut's shared-expert segment and ahead of the routed write::

    cq0:  ... tail(i) to readback k | shared expert k | head(i+1) piece k | write(i, k) | tail(i) to readback k+1 ...
    cq1:                            ^ read readback k (behind an event)
    host:                             read k -> CPU routed sum -> image -> write

Ordering: chunk *i + 1* runs layer L only after chunk *i* ran it (head layers < s <= tail layers, chunk *i*'s head
finished before its tail started), so every layer's GDN state, KV and chunk carry are still written in chunk order.
The device queue stays in order; nothing changes in what any device or CPU call computes (bitwise the same prefill).

What has to change for two chunks to be in flight in **one** captured trace (a second instance would double the
chunk-trace DRAM, which the TP2 residency budget does not have):

* **Disjoint transients.** The head's and the tail's intermediates are captured into disjoint DRAM regions
  (:class:`Qwen38DramRegions`): a *tail region* (one fixed address range shared by every chunk trace) is blocked while
  a head is captured, and everything else is blocked while a tail is captured. So the tensors a tail keeps across its
  cuts are never in a head's addresses and the other way round. No L1 tensor may live across a cut (checked at
  capture: :meth:`Qwen38DramRegions.observe_cut`).
* **The crossing tensors move.** At the split (the first tail layer) the body clones what the head hands the tail --
  the residual rows, the QSA chunk inputs, the rows selectors and the persistent RoPE rows (host-written per chunk:
  the next chunk's upload would overwrite them) -- into the tail region (``model._pipeline_tail_inputs``).
* **The position advances in the head** (right after the QSA chunk inputs are derived from it) instead of at the end of
  the body, so the next chunk's head derives its inputs from ``P + rows``. Nothing else in the chunk body reads it.
* **Host writes order.** The next chunk's input upload is queued at the first tail cut (after the split segment's
  clones); the MTP extension's token rows (read only by the MTP layer, at the end of the tail) are written right
  before that chunk's tail starts.

``QWEN38_CHUNK_PIPELINE=0`` captures the chunk traces exactly as before (no pauses, no clones, no regions) and the
driver runs chunk by chunk.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.ttnn.segments import (
    HOST_ROUTED,
    PAUSE,
    RESUME,
    Qwen38SegmentError,
    Qwen38SegmentRecorder,
    Qwen38SegmentReplayer,
    Qwen38SegmentedTrace,
)

CHUNK_PIPELINE_ENV = "QWEN38_CHUNK_PIPELINE"
# The tail region's size per device (MiB): every chunk trace's tail transients and the readbacks (the tail tensors that
# outlive their capture) are captured inside it.
TAIL_REGION_ENV = "QWEN38_CHUNK_PIPELINE_TAIL_MIB"
DEFAULT_TAIL_REGION_BYTES_PER_DEVICE = 512 << 20
# The top of the largest free block kept free while a tail is captured (MiB per device), for the tail segments' trace
# buffers (top down; measured chunk + MTP traces at TP1 / TP2 are about 0.25 GB / device in all, the tail segments of
# one chunk trace less). It must stay above the heads' transients (checked at ``close``).
GAP_ENV = "QWEN38_CHUNK_PIPELINE_GAP_MIB"
DEFAULT_GAP_BYTES_PER_DEVICE = 1 << 30
# Where the tail region goes in the largest free block: ``bottom`` (U22, default: the tail's persistent tensors abut
# the used memory below the block, so nothing splits it once the region is released) or ``top`` (U20: below the gap
# under the block's top; the readbacks are left mid-block).
PLACEMENT_ENV = "QWEN38_CHUNK_PIPELINE_PLACEMENT"
PLACEMENTS = ("bottom", "top")
# Room the heads' transients need at least next to the tail region (per bank).
MIN_HEAD_BYTES_PER_BANK = 64 << 20
BACKBONE_LAYERS = DIMS.layers
SPLIT_PAUSE = "pipeline split"
HEAD_PAUSE_PREFIX = "pipeline head"
# A filler's page (bytes): a power of two dividing the free block, at most this.
FILLER_PAGE_BYTES = 1 << 20


def chunk_pipeline_from_env() -> bool:
    """``QWEN38_CHUNK_PIPELINE``: ``0`` turns the chunk pipeline off (today's chunk traces and driver); default on."""

    value = os.environ.get(CHUNK_PIPELINE_ENV, "").strip().lower()
    if value in ("", "1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{CHUNK_PIPELINE_ENV} must be 0 or 1, got {value!r}")


def _mib_from_env(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    mib = float(value)
    if mib <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return int(mib * (1 << 20))


def tail_region_bytes_per_device_from_env() -> int:
    return _mib_from_env(TAIL_REGION_ENV, DEFAULT_TAIL_REGION_BYTES_PER_DEVICE)


def gap_bytes_per_device_from_env() -> int:
    return _mib_from_env(GAP_ENV, DEFAULT_GAP_BYTES_PER_DEVICE)


def placement_from_env() -> str:
    value = os.environ.get(PLACEMENT_ENV, "").strip().lower() or PLACEMENTS[0]
    if value not in PLACEMENTS:
        raise ValueError(f"{PLACEMENT_ENV} must be one of {PLACEMENTS}, got {value!r}")
    return value


@dataclass(frozen=True)
class Qwen38ChunkPipelineSplit:
    """Where a chunk body splits: ``split_layer`` is the first tail layer (the first offloaded layer); the head is
    captured in pieces ending at ``pause_layers`` (each a pause before that layer) and at the split.

    ``tail_cuts`` is the number of host-routed cuts of the tail (one per offloaded layer, the MTP layer's included)."""

    split_layer: int
    pause_layers: tuple[int, ...]
    tail_cuts: int

    def __post_init__(self) -> None:
        if not 0 < self.split_layer < BACKBONE_LAYERS:
            raise ValueError(f"the split layer must be in [1, {BACKBONE_LAYERS}), got {self.split_layer}")
        if list(self.pause_layers) != sorted(set(self.pause_layers)) or any(
            not 0 < layer < self.split_layer for layer in self.pause_layers
        ):
            raise ValueError(f"head pauses must be increasing layers in (0, {self.split_layer}), got {self.pause_layers}")
        if self.tail_cuts <= 0:
            raise ValueError(f"a pipelined tail has host-routed cuts, got {self.tail_cuts}")

    @property
    def head_pieces(self) -> int:
        return len(self.pause_layers) + 1


def plan_chunk_pipeline_split(
    offloaded: Sequence[int], *, layers: int = BACKBONE_LAYERS, pieces: int | None = None
) -> Qwen38ChunkPipelineSplit | None:
    """The split of a chunk body whose MoE layers ``offloaded`` (flat numbers; the MTP layer is ``layers``) run on the
    host: the tail starts at the first offloaded backbone layer ``s``; the head's ``s`` layers are cut into
    ``min(tail cuts, s)`` pieces of (near) equal layer counts, one per tail cut. None when nothing is offloaded or
    layer 0 is (no head to overlap)."""

    offloaded = sorted(int(layer) for layer in offloaded)
    backbone = [layer for layer in offloaded if 0 <= layer < layers]
    if not backbone or backbone[0] == 0:
        return None
    split = backbone[0]
    cuts = len(offloaded)
    count = min(cuts, split) if pieces is None else max(1, min(int(pieces), split))
    pause_layers = tuple(sorted({(split * index + count // 2) // count for index in range(1, count)} - {0, split}))
    return Qwen38ChunkPipelineSplit(split, pause_layers, cuts)


# ------------------------------------------------------------------------------------------------- DRAM regions


def dram_free_blocks(mesh_device) -> list[tuple[int, int]]:
    """The mesh allocator's free DRAM blocks ``(address, size per bank)``, ascending."""

    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return sorted(
        (int(block["address"]), int(block["size"])) for block in view.block_table if block.get("allocated") != "yes"
    )


def dram_allocated_blocks(mesh_device) -> frozenset[tuple[int, int]]:
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return frozenset(
        (int(block["address"]), int(block["size"])) for block in view.block_table if block.get("allocated") == "yes"
    )


def l1_allocated_blocks(mesh_device) -> dict[str, frozenset[tuple[int, int]]]:
    blocks = {}
    for name in ("L1", "L1_SMALL"):
        view = ttnn.get_memory_view(mesh_device, getattr(ttnn.BufferType, name))
        blocks[name] = frozenset(
            (int(block["address"]), int(block["size"])) for block in view.block_table if block.get("allocated") == "yes"
        )
    return blocks


def dram_num_banks(mesh_device) -> int:
    return int(ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).num_banks)


def filler_page_bytes(size: int) -> int:
    """The largest power of two dividing ``size`` (bytes per bank), at most :data:`FILLER_PAGE_BYTES`."""

    if size <= 0:
        raise ValueError(f"a filler covers a positive size, got {size}")
    page = size & -size
    return min(page, FILLER_PAGE_BYTES)


def allocate_filler(mesh_device, size_per_bank: int, num_banks: int):
    """A DRAM buffer of exactly ``size_per_bank`` bytes in every bank (UINT32 ROW_MAJOR, interleaved: one page per
    row, ``size_per_bank / page`` pages per bank); never written."""

    page = filler_page_bytes(size_per_bank)
    if page % 4:
        raise Qwen38SegmentError(f"a {size_per_bank} B free block is not 4-byte aligned")
    pages_per_bank = size_per_bank // page
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, num_banks * pages_per_bank, page // 4]),
        ttnn.uint32,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh_device,
        ttnn.DRAM_MEMORY_CONFIG,
    )


class Qwen38DramRegions:
    """The chunk traces' two DRAM regions while they are captured (see the module docstring).

    Layout (per bank, the allocator view's addresses; the allocator places buffers first fit from the bottom and, with
    ``trace_region_size=0``, trace buffers first fit from the top, each above every live trace's DRAM activity), in the
    largest free block ``[base, top)``, placement ``bottom`` (default)::

        used | tail region | heads' transients ... free ... | headroom (trace buffers) | top

    The **tail region** ``tail = [low, high)`` starts at the bottom of the largest free block (``low = base``: the
    memory below is in use). It stays *reserved* (held by fillers) except while a tail is captured, so the heads'
    transients go above it. :meth:`enter_tail` (between the split's segment captures) fills every free block except the
    region and the top ``gap`` of the block (the *headroom*, above the heads' transients) and drops the reservation:
    the tail's transients go bottom up into the region and its segments' trace buffers top down into the headroom.
    :meth:`finish` (after the capture) re-reserves the region's free parts while everything else is still filled, then
    drops the outside fillers. :meth:`close` (after the last chunk capture) drops the reservation: what the tails
    keep (readbacks, outputs) sits at the bottom of the block, next to the used memory, and the rest of the region
    joins the free block again (U22). Nothing here allocates or frees inside a trace capture (the trace buffers'
    high-water check counts every DRAM allocation and deletion made during one).

    Placement ``top`` (U20) puts the region ``gap`` below the block's top instead and fills everything outside it at
    the split (the tail segments' trace buffers go to the region's top); what the tails keep is left mid-block.

    The headroom is safe for the tails only above every head tensor that lives across a head cut (another chunk's
    tail runs there): :meth:`observe_cut` records the heads' highest such block and :meth:`close` checks it against
    the lowest headroom.

    :meth:`fill_free` is placement-independent (every free block gets a filler of exactly its size, largest first, and
    nothing may be left free); the region's placement and the split's partial fill check every filler's address.

    :meth:`observe_cut` (the recorder's cut observer) checks that no L1 / L1-small tensor allocated in the capture is
    alive at a cut where another chunk's segments are queued, and that every DRAM block the capture allocated and
    still holds lies on the current side."""

    def __init__(
        self,
        mesh_device,
        tail_bytes_per_device: int | None = None,
        *,
        gap_bytes_per_device: int | None = None,
        placement: str | None = None,
        allocate: Callable[[Any, int, int], Any] = allocate_filler,
        deallocate: Callable[[Any], None] = ttnn.deallocate,
        address: Callable[[Any], int] = lambda tensor: int(tensor.buffer_address()),
        free_blocks: Callable[[Any], list[tuple[int, int]]] = dram_free_blocks,
        allocated_blocks: Callable[[Any], frozenset] = dram_allocated_blocks,
        l1_blocks: Callable[[Any], dict] = l1_allocated_blocks,
        num_banks: int | None = None,
    ) -> None:
        self.mesh_device = mesh_device
        self._allocate = allocate
        self._deallocate = deallocate
        self._address = address
        self._free_blocks = free_blocks
        self._allocated_blocks = allocated_blocks
        self._l1_blocks = l1_blocks
        self.num_banks = dram_num_banks(mesh_device) if num_banks is None else int(num_banks)
        if tail_bytes_per_device is None:
            tail_bytes_per_device = tail_region_bytes_per_device_from_env()
        if gap_bytes_per_device is None:
            gap_bytes_per_device = gap_bytes_per_device_from_env()
        self.placement = placement_from_env() if placement is None else placement
        if self.placement not in PLACEMENTS:
            raise ValueError(f"the tail region's placement must be one of {PLACEMENTS}, got {self.placement!r}")
        unit = FILLER_PAGE_BYTES
        per_bank = -(-int(tail_bytes_per_device) // (self.num_banks * unit)) * unit
        gap = -(-int(gap_bytes_per_device) // (self.num_banks * unit)) * unit
        self.gap = gap
        self.stats = {
            "placement": self.placement,
            "tail_bytes_per_bank": per_bank,
            "gap_bytes_per_bank": gap,
            "fillers": 0,
            "cuts_checked": 0,
        }
        self._offset = self._measure_offset()
        free = self._free_blocks(mesh_device)
        if not free:
            raise Qwen38SegmentError("no free DRAM for the chunk pipeline's tail region")
        base, size = max(free, key=lambda block: (block[1], block[0]))
        if size < per_bank + gap + MIN_HEAD_BYTES_PER_BANK:
            raise Qwen38SegmentError(
                f"the largest free DRAM block holds {size} B per bank: the tail region ({per_bank}), the trace buffers' "
                f"gap ({gap}) and the heads ({MIN_HEAD_BYTES_PER_BANK}) need more"
            )
        self.block = (base, base + size)
        if self.placement == "bottom":
            low = base
        else:
            low = max(base, (base + size - gap - per_bank) // unit * unit)
        # Place the reservation at ``low``: fill every free block below it exactly (first fit from the bottom puts each
        # filler at its block, ascending), then the reservation lands at ``low``; the temporary fillers go.
        temporary: list[Any] = []
        reservation = None
        try:
            for block_start, block_size in sorted(free):
                end = min(block_start + block_size, low)
                if block_start >= end:
                    continue
                temporary.append(self._placed(end - block_start, block_start))
            reservation = self._placed(per_bank, low)
        except BaseException:
            self._release(temporary)
            raise
        self._release(temporary)
        self.tail = (low, low + per_bank)
        self._reserved: list[Any] = [reservation]
        self._outside: list[Any] = []
        self.side: str | None = None
        # The cut kinds where another chunk's segments are queued (the L1 check's cuts): the pauses, and the resume
        # cuts of an overlapped capture or its host-routed cuts otherwise (set by the capture from the recorder).
        self.interleaved_kinds: frozenset[str] = frozenset({PAUSE, RESUME})
        self._entry_dram: frozenset | None = None
        self._entry_l1: dict | None = None
        # the highest end of a head block alive at a head cut, the lowest headroom a tail was captured with
        self.head_ceiling = 0
        self.headroom_floor: int | None = None
        self._headroom: int | None = None
        self.stats.update({"tail_low": low, "tail_high": low + per_bank, "largest_free": [base, size]})

    def _measure_offset(self) -> int:
        """A buffer's address minus the allocator view's address of its block (the bank base the view leaves out)."""

        before = self._allocated_blocks(self.mesh_device)
        probe = self._allocate(self.mesh_device, FILLER_PAGE_BYTES, self.num_banks)
        try:
            added = sorted(self._allocated_blocks(self.mesh_device) - before)
            if len(added) != 1:
                raise Qwen38SegmentError(f"a probe buffer shows as DRAM blocks {added[:4]}")
            return self._address(probe) - added[0][0]
        finally:
            self._deallocate(probe)

    def _placed(self, size: int, expected: int):
        """A filler of ``size`` bytes per bank that must land at ``expected`` (view address)."""

        filler = self._allocate(self.mesh_device, size, self.num_banks)
        self.stats["fillers"] += 1
        actual = self._address(filler) - self._offset
        if actual != expected:
            self._deallocate(filler)
            raise Qwen38SegmentError(
                f"a {size} B filler landed at {actual}, not at {expected}: the DRAM allocator is not first fit from "
                "the bottom"
            )
        return filler

    def inside(self, start: int, end: int) -> bool:
        low, high = self.tail
        return low <= start and end <= high

    def outside(self, start: int, end: int) -> bool:
        low, high = self.tail
        return end <= low or start >= high

    def _release(self, fillers: list[Any]) -> None:
        for filler in fillers:
            self._deallocate(filler)

    def fill_free(self) -> list[Any]:
        """Fill every free DRAM block exactly (largest first); raise unless nothing is left free."""

        fillers: list[Any] = []
        try:
            for _start, size in sorted(self._free_blocks(self.mesh_device), key=lambda block: -block[1]):
                fillers.append(self._allocate(self.mesh_device, size, self.num_banks))
                self.stats["fillers"] += 1
            left = self._free_blocks(self.mesh_device)
            if left:
                raise Qwen38SegmentError(f"DRAM blocks {left[:4]} still free after filling every free block")
        except BaseException:
            self._release(fillers)
            raise
        return fillers

    def enter_head(self) -> None:
        """Before a capture (the tail region reserved): snapshot the allocations."""

        if self.side is not None or not self._reserved:
            raise Qwen38SegmentError(f"chunk pipeline regions entered in {self.side!r} (reserved: {bool(self._reserved)})")
        self._entry_l1 = self._l1_blocks(self.mesh_device)
        self._entry_dram = self._allocated_blocks(self.mesh_device)
        self.side = "head"

    def _top_free_block(self) -> tuple[int, int] | None:
        """The largest free block above the tail region in the original largest block (the heads' transients below
        it, the trace buffers captured so far above it)."""

        high = self.tail[1]
        top = self.block[1]
        above = [block for block in self._free_blocks(self.mesh_device) if high <= block[0] < top]
        return max(above, key=lambda block: (block[1], block[0])) if above else None

    def headroom_start(self) -> int:
        """Placement ``bottom``: where the split's headroom starts (the top ``gap`` of :meth:`_top_free_block`)."""

        block = self._top_free_block()
        if block is None:
            raise Qwen38SegmentError(f"no free DRAM above the tail region {self.tail} for the tail's trace buffers")
        start, size = block
        return max(start, start + size - self.gap)

    def enter_tail(self) -> None:
        """At the split: fill everything outside the tail region (placement ``bottom``: but the headroom), then free
        the region's reservation."""

        if self.side != "head":
            raise Qwen38SegmentError(f"the chunk pipeline's tail region entered from {self.side!r}")
        if self.placement == "bottom":
            headroom = self.headroom_start()
            fillers: list[Any] = []
            try:
                # ascending, each exactly its block's part below the headroom: first fit puts each at its block
                for start, size in sorted(self._free_blocks(self.mesh_device)):
                    end = min(start + size, headroom)
                    if start < end:
                        fillers.append(self._placed(end - start, start))
            except BaseException:
                self._release(fillers)
                raise
            self._outside = fillers
            self.headroom_floor = headroom if self.headroom_floor is None else min(self.headroom_floor, headroom)
        else:
            headroom = None
            self._outside = self.fill_free()
        reserved, self._reserved = self._reserved, []
        self._release(reserved)
        stray = [
            block
            for block in self._free_blocks(self.mesh_device)
            if not (self.inside(block[0], sum(block)) or (headroom is not None and block[0] >= headroom))
        ]
        if stray:
            raise Qwen38SegmentError(
                f"free DRAM {stray[:4]} outside the tail region {self.tail} (headroom from {headroom}) at the split"
            )
        self._headroom = headroom
        self._entry_dram = self._entry_dram | self._allocated_blocks(self.mesh_device)
        self.side = "tail"

    def finish(self) -> None:
        """After the capture (or its failure): re-reserve the tail region's free parts and drop the outside fillers."""

        try:
            if self.side == "tail":
                # everything outside is still filled, except what the capture freed in its tail (none, the body keeps
                # the head's tensors to the end): reserve the region's free parts, drop the others' fillers
                fillers = self.fill_free()
                for filler in fillers:
                    start = self._address(filler) - self._offset
                    if self.inside(start, start + 1):
                        self._reserved.append(filler)
                    else:
                        self._deallocate(filler)
        finally:
            outside, self._outside = self._outside, []
            self._release(outside)
            self.side = None
            self._headroom = None
            self._entry_dram = self._entry_l1 = None

    def close(self) -> None:
        """After the last chunk capture: the tail region is free memory again. Placement ``bottom``: check that every
        headroom was above the heads' tensors that live across their cuts, and record the block's map."""

        reserved, self._reserved = self._reserved, []
        self._release(reserved)
        if self.headroom_floor is not None:
            self.stats.update({"head_ceiling": self.head_ceiling, "headroom_floor": self.headroom_floor})
            if self.head_ceiling > self.headroom_floor:
                raise Qwen38SegmentError(
                    f"chunk pipeline: a head tensor alive at a head cut ends at {self.head_ceiling}, above the tails' "
                    f"headroom from {self.headroom_floor}: a tail's transients may overwrite it (lower "
                    f"{GAP_ENV} or {TAIL_REGION_ENV})"
                )
        self.stats["after_close"] = self.block_map()

    def block_map(self, count: int = 4) -> dict:
        """The largest free block's original range now: its ``count`` largest free blocks and the allocated span
        inside the tail region (what the tails keep)."""

        base, top = self.block
        low, high = self.tail
        free = [block for block in self._free_blocks(self.mesh_device) if base <= block[0] < top]
        kept = [block for block in self._allocated_blocks(self.mesh_device) if low <= block[0] < high]
        return {
            "free": sorted(free, key=lambda block: -block[1])[:count],
            "free_blocks": len(free),
            "region_kept": [min(block[0] for block in kept), max(sum(block) for block in kept)] if kept else None,
            "region_kept_bytes": sum(block[1] for block in kept),
        }

    def observe_cut(self, cut) -> None:
        """The recorder's cut observer: no L1 tensor of the capture alive at a cut; the capture's live DRAM blocks on
        the current side (the readbacks in the tail region; the tail segments' trace buffers there too, or in the
        headroom with placement ``bottom``). Placement ``bottom``: a head cut raises :attr:`head_ceiling`."""

        if self.side is None:
            return
        label = getattr(cut, "label", cut)
        new = self._allocated_blocks(self.mesh_device) - self._entry_dram
        if self.side == "head":
            check = self.outside
            if self.placement == "bottom":
                # the heads' tensors are below the top free block, the trace buffers above it
                top = self._top_free_block()
                below = [sum(block) for block in new if top is None or block[0] < top[0]]
                self.head_ceiling = max([self.head_ceiling, *below])
        elif self._headroom is None:
            check = self.inside
        else:  # the tail segments' trace buffers are in the headroom (and nothing of a head is)
            check = lambda start, end: self.inside(start, end) or start >= self._headroom  # noqa: E731
        stray = sorted(block for block in new if not check(block[0], block[0] + block[1]))
        if stray:
            raise Qwen38SegmentError(
                f"chunk pipeline: DRAM block(s) {stray[:4]} alive at the cut {label!r} outside the {self.side} "
                f"region (tail region {self.tail})"
            )
        if getattr(cut, "kind", None) not in self.interleaved_kinds:
            return  # nothing of another chunk runs at this cut (an overlapped readback: its shared expert follows)
        self.stats["cuts_checked"] += 1
        for name, blocks in self._l1_blocks(self.mesh_device).items():
            alive = blocks - self._entry_l1.get(name, frozenset())
            if alive:
                raise Qwen38SegmentError(
                    f"chunk pipeline: {len(alive)} {name} block(s) {sorted(alive)[:4]} alive at the cut {label!r} "
                    "(the other chunk's segments would overwrite them)"
                )


def chunk_recorder(recorder: Qwen38SegmentRecorder, split: Qwen38ChunkPipelineSplit | None) -> Qwen38SegmentRecorder:
    """The recorder for the chunk traces' captures: ``recorder`` (the decode captures'), or for a pipelined capture
    with a non-overlapped ``recorder`` (one command queue, or the decode overlap off) an overlapped one on its queue.

    The pipeline queues the next chunk's head piece at a host-routed cut; in the non-overlapped form the shared expert
    still reads the gathered hidden and the routing (L1) after that cut, so the head piece would overwrite them (V4:
    "3 L1 block(s) ... alive at the cut 'moe layer 35'" with the streamed prefill off). The overlapped form releases
    them before its resume cut, where the head piece goes; the replayer reads on the same queue then (the read before
    the head piece is queued)."""

    if split is None or recorder.overlap:
        return recorder
    return Qwen38SegmentRecorder(recorder.mesh_device, cq_id=recorder.cq_id, overlap=True, clock_ns=recorder.clock_ns)


# ------------------------------------------------------------------------------------------------- replay


class Qwen38PipelinedChunkReplay:
    """A pipelined chunk trace: ``head_segments`` head pieces (pause cuts, the last one at the split), then the tail
    (host-routed cuts). ``replay`` runs it whole (the driver's unpipelined path); the pipelined driver queues the head
    pieces one by one (:meth:`enqueue_head_piece`) and runs the tail with a callback at every host-routed cut
    (:meth:`run_tail`)."""

    def __init__(self, trace: Qwen38SegmentedTrace, replayer: Qwen38SegmentReplayer, split: Qwen38ChunkPipelineSplit):
        pauses = trace.pause_cursors()
        if not pauses or trace.cuts[pauses[-1] - 1].label != SPLIT_PAUSE:
            raise Qwen38SegmentError(f"segmented trace {trace.label!r} has no pipeline split pause")
        if len(pauses) != split.head_pieces:
            raise Qwen38SegmentError(
                f"segmented trace {trace.label!r}: {len(pauses)} pauses for {split.head_pieces} head pieces"
            )
        if any(cut.kind != PAUSE for cut in trace.cuts[: pauses[-1]]):
            raise Qwen38SegmentError(f"segmented trace {trace.label!r} cuts its head at a host-routed layer")
        if any(cut.kind == PAUSE for cut in trace.cuts[pauses[-1] :]):
            raise Qwen38SegmentError(f"segmented trace {trace.label!r} pauses in its tail")
        if trace.host_routed_cuts != split.tail_cuts:
            raise Qwen38SegmentError(
                f"segmented trace {trace.label!r}: {trace.host_routed_cuts} host-routed cuts, the split expects "
                f"{split.tail_cuts}"
            )
        self.trace = trace
        self.replayer = replayer
        self.split = split
        self.head_segments = pauses[-1]

    @property
    def trace_ids(self) -> tuple[int, ...]:
        return tuple(self.trace.trace_ids)

    @property
    def tail_cuts(self) -> int:
        return self.trace.host_routed_cuts

    def enqueue_head_piece(self, index: int) -> None:
        if not 0 <= index < self.head_segments:
            raise Qwen38SegmentError(f"head piece {index} outside [0, {self.head_segments})")
        cursor = self.replayer.run(self.trace, index)
        if cursor != index + 1:
            raise Qwen38SegmentError(f"head piece {index} of {self.trace.label!r} ran to segment {cursor}")

    def run_tail(self, between: Callable[[], None] | None = None) -> None:
        cursor = self.head_segments
        while cursor < self.trace.segments:
            cursor = self.replayer.run(self.trace, cursor, between=between)

    def replay(self, *, blocking: bool = False) -> None:
        for index in range(self.head_segments):
            self.enqueue_head_piece(index)
        self.run_tail()
        if blocking:
            ttnn.synchronize_device(self.replayer.mesh_device)

    def __repr__(self) -> str:
        return (
            f"Qwen38PipelinedChunkReplay({self.trace.label!r}, segments={self.trace.segments}, "
            f"head={self.head_segments})"
        )


def pipelined(handle: Any) -> bool:
    """A chunk handle the pipelined driver can interleave."""

    return isinstance(handle, Qwen38PipelinedChunkReplay)


__all__ = [
    "CHUNK_PIPELINE_ENV",
    "DEFAULT_GAP_BYTES_PER_DEVICE",
    "DEFAULT_TAIL_REGION_BYTES_PER_DEVICE",
    "GAP_ENV",
    "HEAD_PAUSE_PREFIX",
    "PLACEMENT_ENV",
    "PLACEMENTS",
    "SPLIT_PAUSE",
    "TAIL_REGION_ENV",
    "Qwen38ChunkPipelineSplit",
    "Qwen38DramRegions",
    "Qwen38PipelinedChunkReplay",
    "allocate_filler",
    "chunk_recorder",
    "chunk_pipeline_from_env",
    "dram_free_blocks",
    "filler_page_bytes",
    "gap_bytes_per_device_from_env",
    "pipelined",
    "placement_from_env",
    "plan_chunk_pipeline_split",
    "tail_region_bytes_per_device_from_env",
]
