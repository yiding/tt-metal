# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-RAM swap of conversations for the vLLM adapter (M4 W19): the device side of the plugin's TT host-swap KV
connector (``vllm_tt_plugin.kv_swap_connector``).

A preempted or idle conversation comes back as a host hit instead of a full re-prefill.  What is swapped:

* **Blocks**: a vLLM block of every paged QSA pool (the backbone's 12 layers and the MTP layer's, KV rows and index
  tiles).  A save gathers one block of every pool into a device staging pair (``fused.swap_blocks``: the block form of
  the pools, one block per layer) and copies the staging pair to a host entry; a load is the reverse.  ttnn copies whole
  tensors between host and device, hence the staging.
* **Fixed-size state** at an exact position P (a *point*): the GDN recurrent states and conv rings, the PLE conv slots,
  every QSA layer's staging tile and raw-key ring (the MTP alignment layer's too), packed by ``fused.state_rows`` into
  three device images (fp32 pages, bf16 pages, the conv rows in ring order relative to the next slot written) whose
  host copies are a state entry.  The source is the B=1 chain (``generic_lane_layout``) or a decoding lane of the
  batched adapter (``lane_layout``, the reverse of ``lane_import_jobs``); a restore always targets the chain, from
  which the adapter admits the request into a lane as after any prefill.

Every copy is data movement: a restored state is bit-identical to the saved one.  The host entries are ids chosen by
the plugin's scheduler side (which owns the index, the capacity and the eviction); the tensors are allocated on first
use and reused.  The device tensors (three images and one staging pair, 82 MB per device at TP2) are allocated in the
chain's warm hook, after the expert placement (out of the workspace reserve: a resident layer would not fit beside
them when the placement's margin is thin) and before the traces are captured; the programs compile there too.

**Which points.**  A restore must give the tokens the un-swapped run gives, so the adapter saves the states that run
would reuse (``Qwen38ChatSession.reusable_prefix``): the prompt-end snapshot (all prompt tokens but the last, kind
``snapshot``) at every prompt's end; at B=1 the committed state when a request finishes (``extends``: the next turn
extends it); at B > 1 the chain's state after the whole prompt (``extends``: the lanes decode, the chain keeps the
prompt).  A preempted request's state (its lane's, or the chain's at B=1) serves only that request's resume
(``scope``): an exact restore at ``P = num_tokens - 1`` leaves one forced step, which the never-preempted lane would
have run as its next decode step (lanes are bitwise equal to the one-row chain).

**MTP** (B=1 and the MTP lanes).  An MTP request's last pass stays uncommitted on the device (the next prompt settles
it at B=1).  A save of a request's own state first settles that pass at the saved position (:func:`settle_pass`:
``mtp_leave`` commits the rows vLLM kept and rolls the rest back; the offered drafts are dropped, as vLLM drops a
preempted or finished request's), so the images never catch a half-done pass; the state is then the generic 1-row form
the chain's prefill leaves, with the MTP alignment layer's staging tile and raw-key ring among the bf16 family (an MTP
lane's own, :meth:`Qwen38SwapDevice.mtp_lane_jobs`) and the MTP layer's KV in the 13th pool.  A restored request
re-enters through the ordinary admission and its pass loop bootstraps again, as after any prefill: its tokens are the
never-swapped run's (greedy), its logits may differ in the steps around the resume (the forced step and the bootstrap
pass instead of the pass that would have run).
"""

from __future__ import annotations

import logging
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger("vllm.qwen38_flash_next")

CONV_SLOTS = 4  # gdn.CONV_KERNEL_SIZE
KINDS = ("snapshot", "extends")
# The saves' host copies run on command queue 1, behind an event on queue 0's gather: under the decode overlap a
# copy of <= 64 MB per device there is hidden before the step's first cut (W13), where on queue 0 it would sit in
# front of the next forward. Loads stay on queue 0 (their host copies block the calling thread either way).
SAVE_CQ = 1
# The share of the reserved host bytes (Qwen38SwapDevice.reserve) kept as state entries: a conversation's save holds
# one or two states (119 MB at TP2) beside its blocks (53.5 MB each), e.g. 2 states per 16 blocks of a 32k one.
STATE_RESERVE_SHARE = 0.25


class Qwen38SwapError(ValueError):
    """A swap the adapter cannot serve."""


def token_checksum(token_ids: Sequence[int]) -> int:
    """crc32 of the tokens' int32 bytes (the scheduler side computes the same over ``all_token_ids[:P]``)."""

    return zlib.crc32(np.asarray(list(token_ids), dtype=np.int32).tobytes()) & 0xFFFFFFFF


def conv_image_rows(slots: int) -> int:
    return -(-slots // 32) * 32


def canonical_slot(layer: int, k: int, phase: int) -> int:
    """The ring slot held in image row ``layer * 4 + k``: the k-th slot after the one the next token writes."""

    return layer * CONV_SLOTS + (phase + k) % CONV_SLOTS


def state_families(model: Any, state: Any, mtp: Any = None) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    """A generic (1-row) state's fixed-size tensors as the images' three families: fp32 (the GDN recurrent states),
    bf16 (QSA staging tiles, raw-key rings, PLE slots, then -- ``mtp``, an MTP chain's or lane's bundle -- the MTP
    alignment layer's staging tile and raw-key ring) and the conv slots."""

    generic = model.generic_lane_layout(state)
    extras: tuple[Any, ...] = ()
    if mtp is not None:
        alignment = mtp.alignment.generic_state.attention
        extras = (alignment.kv_staging, alignment.raw_key_ring)
    return (
        tuple(generic.recurrent),
        (*generic.staging, *generic.ring, *generic.ple, *extras),
        tuple(generic.conv),
    )


@dataclass(frozen=True)
class Qwen38SwapPoint:
    """A saved fixed-size state: the state after ``position`` tokens (checksum ``token_crc``), how the un-swapped
    run would meet it (``kind``: ``snapshot`` or ``extends``; ``schedule``: the snapshot's recorded schedule), the PLE
    n-gram context, and its scope (None: any request whose tokens start with them; a request id: that request's
    resume only)."""

    entry: int
    position: int
    token_crc: int
    kind: str
    schedule: str
    ple_context: tuple[int, int] | None
    scope: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "entry": self.entry,
            "position": self.position,
            "token_crc": self.token_crc,
            "kind": self.kind,
            "schedule": self.schedule,
            "ple_context": None if self.ple_context is None else list(self.ple_context),
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Qwen38SwapPoint":
        context = values.get("ple_context")
        return cls(
            int(values["entry"]),
            int(values["position"]),
            int(values["token_crc"]),
            str(values["kind"]),
            str(values.get("schedule", "chunked")),
            None if context is None else (int(context[0]), int(context[1])),
            values.get("scope"),
        )


@dataclass(frozen=True)
class Qwen38SwapLoad:
    """A restore the scheduler side promised: ``point`` (its entry's state) and ``blocks`` ``(entry, logical block)``
    to copy into the request's blocks at those logical indices."""

    point: Qwen38SwapPoint
    blocks: tuple[tuple[int, int], ...]


# ------------------------------------------------------------------------------------------------------ the device


@dataclass
class _HostState:
    tensors: tuple[Any, Any, Any]
    point: Qwen38SwapPoint | None = None


@dataclass
class Qwen38SwapDevice:
    """The device side of the swap (module docstring): the pools as block pairs, the staging pair, the three state
    images, the copy jobs and the host entries."""

    mesh: Any
    page_size: int
    pools: tuple[Any, ...]  # swap_blocks.BlockPair per paged pool (the chain's order)
    staging: Any  # swap_blocks.BlockPair: one block per pool
    images: tuple[Any, Any, Any]  # fp32 pages, bf16 pages, conv rows
    fp32: tuple[Any, ...]  # the chain's fixed-size sources per family (generic, 1-lane)
    bf16: tuple[Any, ...]
    conv: tuple[Any, ...]
    gdn_states: tuple[Any, ...]
    ple: Any
    lane_ext: Any = None
    host_blocks: dict[int, tuple[Any, Any]] = field(default_factory=dict)
    host_states: dict[int, _HostState] = field(default_factory=dict)
    spare_blocks: list[tuple[Any, Any]] = field(default_factory=list)
    spare_states: list[tuple[Any, Any, Any]] = field(default_factory=list)
    # block saves not yet gathered: (entry, block), in order; :meth:`pump` runs them a few per step
    queue: list[tuple[int, int]] = field(default_factory=list)
    # copies to the host in flight on SAVE_CQ: (event recorded after them, the (kind, entry) they complete)
    pending: list[tuple[Any, list[tuple[str, int]]]] = field(default_factory=list)
    staging_free: Any = None  # SAVE_CQ event: the staging pair's last host copy is done
    images_free: Any = None  # SAVE_CQ event: the state images' last host copy is done
    blocks_per_step: int = 1  # the queue's pace while requests decode (stage 3: measured, module docstring)
    settled: list[tuple[str, int]] = field(default_factory=list)  # completed, not yet reported by wait()
    stats: dict[str, float] = field(default_factory=dict)

    @classmethod
    def open(cls, chain: Any, lane_ext: Any = None) -> "Qwen38SwapDevice":
        """The chain's pools and fixed-size state; allocates the staging pair and the images (call before the expert
        placement)."""

        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import chain_paged_pools
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks

        paged = chain_paged_pools(chain)
        if paged is None:
            raise Qwen38SwapError("the host swap needs the paged QSA pools (QWEN38_QSA_PAGED=1)")
        pools = tuple(swap_blocks.BlockPair(pools.kv, pools.index) for _, pools in paged.pools.values())
        model = chain.built_target.model
        mtp = getattr(chain, "mtp", None)
        fp32, bf16, conv = state_families(model, chain.state, mtp)
        gdn_states = tuple(
            s.attention for s in chain.state.layers if hasattr(s.attention, "recurrent") and hasattr(s.attention, "conv")
        )
        ple = next(s.ple for s in chain.state.layers if getattr(s, "ple", None) is not None)
        device = cls.build(
            chain.mesh,
            int(paged.paging.page_size),
            pools,
            fp32=fp32,
            bf16=bf16,
            conv=conv,
            gdn_states=gdn_states,
            ple=ple,
            lane_ext=lane_ext,
        )
        logger.info(
            "qwen38 swap: %d pools of %d-row blocks (%.1f MB per block per device), state image %.1f MB, device "
            "buffers %.1f MB per device",
            len(pools),
            device.page_size,
            device.block_bytes_per_device() / 2**20,
            device.state_bytes_per_device() / 2**20,
            device.device_bytes() / 2**20,
        )
        return device

    @classmethod
    def build(
        cls,
        mesh: Any,
        page_size: int,
        pools: Sequence[Any],
        *,
        fp32: Sequence[Any],
        bf16: Sequence[Any],
        conv: Sequence[Any],
        gdn_states: Sequence[Any],
        ple: Any,
        lane_ext: Any = None,
    ) -> "Qwen38SwapDevice":
        """Allocate the staging pair (one block per pool) and the three images for these sources."""

        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows, swap_blocks

        pools = tuple(pools)
        if not pools:
            raise Qwen38SwapError("the chain has no paged pools")
        _, row_bytes = swap_blocks.pair_geometry(pools[0], page_size)
        if any(swap_blocks.pair_geometry(pair, page_size)[1] != row_bytes for pair in pools):
            raise Qwen38SwapError("the paged pools differ in row width")
        for tensor in fp32:
            if tensor.dtype != ttnn.float32 or tensor.layout != ttnn.TILE_LAYOUT:
                raise Qwen38SwapError("the recurrent states are fp32 tiles")
        for tensor in bf16:
            if tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
                raise Qwen38SwapError("the staging, ring and PLE states are bf16 tiles")
        if not conv or len(conv) % CONV_SLOTS:
            raise Qwen38SwapError(f"{len(conv)} conv slots are not whole rings")
        conv_width = int(tuple(conv[0].padded_shape)[-1])
        fp32_pages = sum(state_rows.page_count(t) for t in fp32)
        bf16_pages = sum(state_rows.page_count(t) for t in bf16)
        replicate = mesh.get_num_devices() == 1

        def sharded(shape, dtype, layout, dim):
            global_shape = list(shape)
            if not replicate:
                global_shape[dim] *= TP_SIZE
            mapper = None if replicate else ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, dim))
            return ttnn.from_torch(
                torch.zeros(global_shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
                dtype=dtype,
                layout=layout,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        layers = len(pools)
        staging = swap_blocks.BlockPair(
            sharded((1, 1, layers * page_size, row_bytes // 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 3),
            sharded((layers, 1, page_size // 4, swap_blocks.INDEX_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, 0),
        )
        images = (
            sharded((fp32_pages, 1, 32, 32), ttnn.float32, ttnn.TILE_LAYOUT, 0),
            sharded((bf16_pages, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, 0),
            sharded((1, 1, conv_image_rows(len(conv)), conv_width), ttnn.bfloat16, ttnn.TILE_LAYOUT, 3),
        )
        return cls(
            mesh,
            int(page_size),
            pools,
            staging,
            images,
            tuple(fp32),
            tuple(bf16),
            tuple(conv),
            tuple(gdn_states),
            ple,
            lane_ext,
        )

    # -- sizes

    def block_bytes_per_device(self) -> int:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks

        _, row_bytes = swap_blocks.pair_geometry(self.pools[0], self.page_size)
        return len(self.pools) * self.page_size * (row_bytes + 64)  # KV rows + index (bs / 4 rows of 256 B)

    def state_bytes_per_device(self) -> int:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows

        return sum(state_rows.page_bytes_of(t) * state_rows.page_count(t) for t in self.images)

    def device_bytes(self) -> int:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows

        tensors = (self.staging.kv, self.staging.index, *self.images)
        return sum(state_rows.page_bytes_of(t) * state_rows.page_count(t) for t in tensors)

    # -- the state copy jobs

    def _page_offsets(self, tensors: Sequence[Any]) -> list[tuple[Any, int, int]]:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows

        out, offset = [], 0
        for tensor in tensors:
            pages = state_rows.page_count(tensor)
            out.append((tensor, offset, pages))
            offset += pages
        return out

    def chain_jobs(self, phase: int, *, to_image: bool) -> tuple[list, list, list]:
        """The chain's state into (``to_image``) or out of the images: (fp32 page jobs, bf16 page jobs, conv rows);
        the conv ring in canonical order for the chain's phase (``P mod 4``)."""

        return self._state_jobs(self.fp32, self.bf16, self.conv, phase, to_image=to_image)

    def mtp_lane_jobs(self, lane: Any, phase: int) -> tuple[list, list, list]:
        """MTP lane ``lane`` (a ``Qwen38MTPLane``: its own generic state and MTP alignment layer, in the 1-row form at a
        position of ring phase ``phase``) into the images: the chain's families on the lane's tensors (the reverse of
        ``Qwen38ChainMTPLanes.import_from_chain``), so a restore into the chain is the lane's state."""

        model = self.lane_ext.model
        fp32, bf16, conv = state_families(model, lane.state, lane.mtp)
        for ours, theirs in ((self.fp32, fp32), (self.bf16, bf16), (self.conv, conv)):
            if len(ours) != len(theirs) or any(
                tuple(a.padded_shape) != tuple(b.padded_shape) or a.dtype != b.dtype for a, b in zip(ours, theirs)
            ):
                raise Qwen38SwapError(f"MTP lane {lane.index}'s state does not match the chain's families")
        return self._state_jobs(fp32, bf16, conv, phase, to_image=True)

    def _state_jobs(
        self, fp32: Sequence[Any], bf16: Sequence[Any], conv: Sequence[Any], phase: int, *, to_image: bool
    ) -> tuple[list, list, list]:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused.state_rows import PageJob, RowJob

        fp32_img, bf16_img, conv_img = self.images
        jobs = []
        for image, tensors in ((fp32_img, fp32), (bf16_img, bf16)):
            family = []
            for tensor, offset, pages in self._page_offsets(tensors):
                family.append(
                    PageJob(tensor, image, 0, offset, pages) if to_image else PageJob(image, tensor, offset, 0, pages)
                )
            jobs.append(family)
        rows = []
        for layer in range(len(conv) // CONV_SLOTS):
            for k in range(CONV_SLOTS):
                slot = conv[canonical_slot(layer, k, phase)]
                row = layer * CONV_SLOTS + k
                rows.append(RowJob(slot, conv_img, 0, row) if to_image else RowJob(conv_img, slot, row, 0))
        return jobs[0], jobs[1], rows

    def lane_jobs(self, lane: int, ring: int) -> tuple[list, list, list]:
        """Lane ``lane`` of the batched lanes (their ring residue ``ring``) into the images (export: the reverse of
        ``model.lane_import_jobs``)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused.state_rows import PageJob, RowJob, batch_pages

        ext = self.lane_ext
        if ext is None:
            raise Qwen38SwapError("no lanes on this chain")
        layout = ext.lane_layout
        if len(self.bf16) != len(layout.staging) + len(layout.ring) + len(layout.ple):
            raise Qwen38SwapError("the lanes do not hold the chain's bf16 families (an MTP chain's lanes)")
        fp32_img, bf16_img, conv_img = self.images
        wide, offset = [], 0
        for src in layout.recurrent:
            first, pages = batch_pages(src, lane, dim=0)
            wide.append(PageJob(src, fp32_img, first, offset, pages))
            offset += pages
        narrow, offset = [], 0
        for src in (*layout.staging, *layout.ring, *layout.ple):
            first, pages = batch_pages(src, lane, dim=1)
            narrow.append(PageJob(src, bf16_img, first, offset, pages))
            offset += pages
        rows = []
        for layer in range(len(layout.conv) // CONV_SLOTS):
            for k in range(CONV_SLOTS):
                rows.append(RowJob(layout.conv[canonical_slot(layer, k, ring)], conv_img, lane, layer * CONV_SLOTS + k))
        return wide, narrow, rows

    @staticmethod
    def run_state_jobs(jobs: tuple[list, list, list]) -> None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows

        wide, narrow, rows = jobs
        state_rows.copy_pages(wide)
        state_rows.copy_pages(narrow)
        state_rows.copy_rows(rows)

    # -- host entries

    def _host_pair(self) -> tuple[Any, Any]:
        if self.spare_blocks:
            return self.spare_blocks.pop()
        return _host_like(self.staging.kv), _host_like(self.staging.index)

    def _host_state(self) -> tuple[Any, Any, Any]:
        if self.spare_states:
            return self.spare_states.pop()
        return tuple(_host_like(image) for image in self.images)

    def reserve(self, nbytes: int, *, state_share: float = STATE_RESERVE_SHARE) -> tuple[int, int]:
        """Host entries for ``nbytes`` of host bytes (the whole mesh's), allocated and written once now: a host
        tensor's first copy pays its allocation and pinning (~6 ms for a 29 MB block entry), which a save during
        decode must not. ``state_share`` of the bytes go to state entries. Returns (block entries, state entries)
        reserved; an entry beyond them is still allocated when first needed."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

        block = self.block_bytes_per_device() * TP_SIZE
        state = self.state_bytes_per_device() * TP_SIZE
        states = int(nbytes * state_share) // state
        blocks = max(int(nbytes) - states * state, 0) // block
        started = time.perf_counter()
        for _ in range(blocks):
            host = (_host_like(self.staging.kv), _host_like(self.staging.index))
            ttnn.copy_device_to_host_tensor(self.staging.kv, host[0], blocking=False, cq_id=0)
            ttnn.copy_device_to_host_tensor(self.staging.index, host[1], blocking=False, cq_id=0)
            self.spare_blocks.append(host)
        for _ in range(states):
            tensors = tuple(_host_like(image) for image in self.images)
            for image, host in zip(self.images, tensors):
                ttnn.copy_device_to_host_tensor(image, host, blocking=False, cq_id=0)
            self.spare_states.append(tensors)
        ttnn.synchronize_device(self.mesh)
        logger.info(
            "qwen38 swap: %d block and %d state host entries reserved (%.1f GiB) in %.1f s",
            blocks,
            states,
            (blocks * block + states * state) / 2**30,
            time.perf_counter() - started,
        )
        return blocks, states

    def free(self, entries: Sequence[int], *, states: bool) -> None:
        entries = [int(entry) for entry in entries]
        kind = "state" if states else "block"
        if any((kind, entry) in done for _, done in self.pending for entry in entries):
            self._settle({(kind, entry) for entry in entries})  # a host tensor still being written
        if not states:
            dropped = set(entries)
            self.queue = [(entry, block) for entry, block in self.queue if entry not in dropped]
        store = self.host_states if states else self.host_blocks
        for entry in entries:
            value = store.pop(entry, None)
            if value is None:
                continue
            if states:
                self.spare_states.append(value.tensors)
            else:
                self.spare_blocks.append(value)

    def has_blocks(self, entries: Sequence[int]) -> bool:
        return all(int(entry) in self.host_blocks for entry in entries)

    # -- block saves and loads

    def save_blocks(self, jobs: Sequence[tuple[int, int]]) -> None:
        """Queue each ``(entry, block)``: the block of every pool into host entry ``entry``. :meth:`pump` gathers
        them; :meth:`wait` reports each one once its host copy is done."""

        for entry, block in jobs:
            if int(block) <= 0:
                raise Qwen38SwapError(f"block {block} is the null block")
            self.queue.append((int(entry), int(block)))

    def pump(self, *, reused: Sequence[int] = (), needed: Sequence[int] = (), idle: bool = False) -> int:
        """The queued block saves this step runs before its forward: every one whose block the step hands to a
        request (``reused``: vLLM's new block ids, which the forward may write) or whose entry a load of the step
        reads (``needed``, completed on the host before the load), then up to ``blocks_per_step`` more (every one
        when ``idle``: no forward). Returns how many ran."""

        reused_set, needed_set = {int(b) for b in reused}, {int(e) for e in needed}
        urgent = [job for job in self.queue if job[1] in reused_set or job[0] in needed_set]
        rest = [job for job in self.queue if job not in urgent]
        take = urgent + (rest if idle else rest[: max(self.blocks_per_step, 0)])
        if not take:
            return 0
        started = time.perf_counter()
        taken = set(take)
        self.queue = [job for job in self.queue if job not in taken]
        for entry, block in take:
            self._gather_block(entry, block)
        if needed_set:
            self._settle({("block", entry) for entry in needed_set})
        self._count("block_saves", len(take), started)
        return len(take)

    def _gather_block(self, entry: int, block: int) -> None:
        """Block ``block`` of every pool through the staging pair (CQ 0, behind everything before it) to host entry
        ``entry`` (SAVE_CQ, non-blocking): the next use of the staging pair waits for the host copy on the device."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks

        host = self.host_blocks.get(entry)
        if host is None:
            host = self._host_pair()
        if self.staging_free is not None:
            ttnn.wait_for_event(0, self.staging_free)
        swap_blocks.transfer_blocks(
            [swap_blocks.BlockJob(pool, block, self.staging, layer) for layer, pool in enumerate(self.pools)],
            page_size=self.page_size,
        )
        ttnn.wait_for_event(SAVE_CQ, ttnn.record_event(self.mesh, 0))
        ttnn.copy_device_to_host_tensor(self.staging.kv, host[0], blocking=False, cq_id=SAVE_CQ)
        ttnn.copy_device_to_host_tensor(self.staging.index, host[1], blocking=False, cq_id=SAVE_CQ)
        self.staging_free = ttnn.record_event(self.mesh, SAVE_CQ)
        self.host_blocks[entry] = host
        self.pending.append((self.staging_free, [("block", entry)]))

    def load_blocks(self, jobs: Sequence[tuple[int, int]]) -> None:
        """Each ``(entry, block)``: host entry ``entry`` into the block of every pool (the host copies block the
        calling thread; the scatter is enqueued behind them). An entry still queued or in flight completes first."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks

        entries = [int(entry) for entry, _ in jobs]
        if any(job[0] in set(entries) for job in self.queue):
            self.pump(needed=entries)
        self._settle({("block", entry) for entry in entries})
        started = time.perf_counter()
        if self.staging_free is not None:
            ttnn.wait_for_event(0, self.staging_free)
        for entry, block in jobs:
            host = self.host_blocks.get(int(entry))
            if host is None:
                raise Qwen38SwapError(f"host block entry {entry} holds nothing")
            if int(block) <= 0:
                raise Qwen38SwapError(f"block {block} is the null block")
            ttnn.copy_host_to_device_tensor(host[0], self.staging.kv, cq_id=0)
            ttnn.copy_host_to_device_tensor(host[1], self.staging.index, cq_id=0)
            swap_blocks.transfer_blocks(
                [swap_blocks.BlockJob(self.staging, layer, pool, int(block)) for layer, pool in enumerate(self.pools)],
                page_size=self.page_size,
            )
        self._count("block_loads", len(jobs), started)

    # -- state saves and restores

    def save_state(self, point: Qwen38SwapPoint, jobs: tuple[list, list, list]) -> None:
        """The state ``jobs`` gather into the images (CQ 0, now: the state moves on with the next forward), copied
        to host state entry ``point.entry`` on SAVE_CQ (non-blocking)."""

        import ttnn

        started = time.perf_counter()
        held = self.host_states.get(point.entry)
        if held is not None:
            self._settle({("state", point.entry)})
        tensors = held.tensors if held is not None else self._host_state()
        if self.images_free is not None:
            ttnn.wait_for_event(0, self.images_free)
        self.run_state_jobs(jobs)
        ttnn.wait_for_event(SAVE_CQ, ttnn.record_event(self.mesh, 0))
        for image, host in zip(self.images, tensors):
            ttnn.copy_device_to_host_tensor(image, host, blocking=False, cq_id=SAVE_CQ)
        self.images_free = ttnn.record_event(self.mesh, SAVE_CQ)
        self.host_states[point.entry] = _HostState(tensors, point)
        self.pending.append((self.images_free, [("state", point.entry)]))
        self._count("state_saves", 1, started)

    def restore_state(self, entry: int) -> Qwen38SwapPoint:
        """Host state entry ``entry`` into the chain's state (the copies; the caller sets the position)."""

        import ttnn

        held = self.host_states.get(int(entry))
        if held is None or held.point is None:
            raise Qwen38SwapError(f"host state entry {entry} holds nothing")
        self._settle({("state", int(entry))})
        started = time.perf_counter()
        if self.images_free is not None:
            ttnn.wait_for_event(0, self.images_free)
        for image, host in zip(self.images, held.tensors):
            ttnn.copy_host_to_device_tensor(host, image, cq_id=0)
        self.run_state_jobs(self.chain_jobs(held.point.position % CONV_SLOTS, to_image=False))
        self._count("state_restores", 1, started)
        return held.point

    def point(self, entry: int) -> Qwen38SwapPoint | None:
        held = self.host_states.get(int(entry))
        return None if held is None else held.point

    def queued(self) -> list[int]:
        """The entries of the block saves not gathered yet."""

        return [entry for entry, _ in self.queue]

    def _settle(self, wanted: set[tuple[str, int]]) -> None:
        """Wait on the host for the in-flight copies up to the last one that completes a ``wanted`` entry (they
        complete in order on SAVE_CQ)."""

        import ttnn

        last = max((k for k, (_, done) in enumerate(self.pending) if wanted & set(done)), default=None)
        if last is None:
            return
        ttnn.event_synchronize(self.pending[last][0])
        self.settled.extend(item for _, done in self.pending[: last + 1] for item in done)
        del self.pending[: last + 1]

    def wait(self) -> list[tuple[str, int]]:
        """Every gathered save completed on the host (this step's copies took ~1 ms a block on SAVE_CQ); returns
        the ``(kind, entry)`` completed since the last call. Queued block saves stay queued."""

        if self.pending:
            self._settle({item for _, done in self.pending for item in done})
        done, self.settled = self.settled, []
        return done

    def _count(self, name: str, count: int, started: float) -> None:
        self.stats[name] = self.stats.get(name, 0) + count
        key = f"{name}_host_s"
        self.stats[key] = round(self.stats.get(key, 0.0) + time.perf_counter() - started, 6)

    def warm(self) -> None:
        """Compile the gather / scatter and state programs (before the traces are captured): the null block's pages
        through the staging and back are not run (block 0 is vLLM's), the pool's last block is (free at open); the
        chain's state into the images and back (an exact round trip), and a lane's export when there are lanes (plain
        or MTP)."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import swap_blocks

        blocks = int(tuple(self.pools[0].kv.shape)[2]) // self.page_size
        last = blocks - 1
        if last <= 0:
            raise Qwen38SwapError(f"a pool of {blocks} blocks has no room for the warm round trip")
        swap_blocks.transfer_blocks(
            [swap_blocks.BlockJob(pool, last, self.staging, layer) for layer, pool in enumerate(self.pools)],
            page_size=self.page_size,
        )
        swap_blocks.transfer_blocks(
            [swap_blocks.BlockJob(self.staging, layer, pool, last) for layer, pool in enumerate(self.pools)],
            page_size=self.page_size,
        )
        self.run_state_jobs(self.chain_jobs(0, to_image=True))
        self.run_state_jobs(self.chain_jobs(0, to_image=False))
        if self.lane_ext is not None and getattr(self.lane_ext, "lane_layout", None) is not None:
            self.run_state_jobs(self.lane_jobs(0, 0))
        elif self.lane_ext is not None and getattr(self.lane_ext, "items", None):
            self.run_state_jobs(self.mtp_lane_jobs(self.lane_ext.lane(0), 0))  # MTP lanes: lane 0's state is scratch
        ttnn.synchronize_device(self.mesh)


def _host_like(tensor: Any) -> Any:
    """A host tensor of ``tensor``'s spec on its mesh (allocated, not read: a host copy's target)."""

    import ttnn

    return ttnn.allocate_tensor_on_host(tensor.spec, tensor.device())


# ------------------------------------------------------------------------------------------------------ the backend


@dataclass
class Qwen38SwapRequest:
    """What the swap holds for one request this step: its staged load (until a prefill consumes it) and the state
    entries armed for its prompt-end points."""

    req_id: str
    load: Qwen38SwapLoad | None = None
    armed: list[int] = field(default_factory=list)


class Qwen38VLLMSwap:
    """The adapter's host-swap backend (the plugin worker connector's ``kv_swap``).  Request ids are the plugin's;
    ``slot_of`` (bound by the connector) maps one to its vLLM state slot when the model is called."""

    def __init__(self, model: Any, device: Qwen38SwapDevice, *, batched: bool) -> None:
        self.model = model
        self.device = device
        self.batched = batched
        self.slot_of: Callable[[str], int | None] = lambda req_id: None
        self.requests: dict[str, Qwen38SwapRequest] = {}
        self.points: list[tuple[str, Qwen38SwapPoint]] = []
        self.load_results: list[tuple[str, str, int]] = []  # (req id, outcome, position)
        self.unused: list[int] = []

    # -- the connector's calls

    def describe(self) -> dict[str, Any]:
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

        return {
            "block_size": self.device.page_size,
            "block_host_bytes": self.device.block_bytes_per_device() * TP_SIZE,
            "state_host_bytes": self.device.state_bytes_per_device() * TP_SIZE,
            "device_bytes_per_device": self.device.device_bytes(),
            "prefill_points": 2 if self.batched else 1,
        }

    def bind(self, slot_of: Callable[[str], int | None]) -> None:
        self.slot_of = slot_of

    def save_blocks(self, jobs: Sequence[tuple[int, int]]) -> None:
        """Queue block saves (:meth:`Qwen38SwapDevice.save_blocks`); :meth:`pump` runs them."""

        self.device.save_blocks(jobs)

    def reserve(self, nbytes: int) -> tuple[int, int]:
        """The connector's ``nbytes`` of host entries, pinned before serving (:meth:`Qwen38SwapDevice.reserve`)."""

        return self.device.reserve(nbytes)

    def pump(self, *, reused: Sequence[int] = (), needed: Sequence[int] = (), idle: bool = False) -> int:
        """Before the step's forward: the queued block saves the step needs now (blocks it hands out, entries its
        loads read) and the step's share of the rest (:meth:`Qwen38SwapDevice.pump`)."""

        return self.device.pump(reused=reused, needed=needed, idle=idle)

    def free(self, *, blocks: Sequence[int] = (), states: Sequence[int] = ()) -> None:
        self.device.free(blocks, states=False)
        self.device.free(states, states=True)

    def stage(self, req_id: str, *, load: Any = None, armed: Sequence[int] = ()) -> None:
        """A load for ``req_id`` (a :class:`Qwen38SwapLoad`, or the connector's ``(point dict, ((entry, logical
        block), ...))``) and state entries armed for its prompt-end points."""

        if load is not None and not isinstance(load, Qwen38SwapLoad):
            point, blocks = load
            load = Qwen38SwapLoad(Qwen38SwapPoint.from_dict(point), tuple((int(e), int(j)) for e, j in blocks))
        request = self.requests.setdefault(req_id, Qwen38SwapRequest(req_id))
        if load is not None:
            request.load = load
        request.armed.extend(int(entry) for entry in armed)

    def forget(self, req_id: str) -> None:
        """The request ended or was preempted: a load it did not consume and its unused armed entries are dropped."""

        request = self.requests.pop(req_id, None)
        if request is None:
            return
        if request.load is not None:
            self.load_results.append((req_id, "dropped", request.load.point.position))
        self.unused.extend(request.armed)

    def save_request_state(self, req_id: str, entry: int, *, position: int, token_crc: int, reason: str) -> bool:
        """The fixed-size state of request ``req_id`` after ``position`` tokens into state entry ``entry``, when the
        un-swapped run could reuse it: at B=1 the chain's committed state (``finished``: kind extends; ``preempted``:
        that request's resume); at B > 1 a preempted request's lane.  Returns whether it was saved (the point is
        reported by :meth:`take_reports`)."""

        slot = self.slot_of(req_id)
        if slot is None:
            return False
        if self.batched:
            if reason != "preempted":
                return False  # a finished lane's state is never what the un-swapped run reuses (the chain's prompt is)
            return self._save_lane(req_id, int(slot), int(entry), position, token_crc)
        return self._save_chain(req_id, int(entry), position, token_crc, scope=req_id if reason == "preempted" else None)

    def take_reports(self) -> dict[str, Any]:
        """The points saved, the loads consumed (or dropped) and the armed entries unused, since the last call."""

        points, self.points = self.points, []
        loads, self.load_results = self.load_results, []
        unused, self.unused = self.unused, []
        return {"points": [(req_id, p.as_dict()) for req_id, p in points], "loads": loads, "unused": unused}

    def wait(self) -> list[tuple[str, int]]:
        return self.device.wait()

    # -- saves

    def _save_chain(self, req_id: str, entry: int, position: int, token_crc: int, *, scope: str | None) -> bool:
        sequence = self.model.sequence
        session = sequence.session
        driver = getattr(self.model, "mtp", None)  # B=1 MTP: the request's last pass may still be uncommitted
        if driver is not None and not sequence.failed and not settle_pass(driver, position, token_crc):
            return False
        if sequence.failed or sequence.partial is not None or len(session.committed) != position:
            return False
        if token_checksum(session.committed) != token_crc:
            return False
        if sequence.chain.position() != position:
            return False
        point = Qwen38SwapPoint(entry, position, token_crc, "extends", "forced-tail", session.ple_context, scope)
        self.device.save_state(point, self.device.chain_jobs(position % CONV_SLOTS, to_image=True))
        self.points.append((req_id, point))
        return True

    def _save_lane(self, req_id: str, slot: int, entry: int, position: int, token_crc: int) -> bool:
        lanes = self.model.lanes
        lane = lanes.lane_of(slot)
        if lane is None or lanes.failed:
            return False
        owner = lanes.owners[lane]
        if hasattr(owner, "driver"):
            return self._save_mtp_lane(req_id, owner, entry, position, token_crc)
        if owner is None or owner.position != position:
            return False
        point = Qwen38SwapPoint(entry, position, token_crc, "extends", "forced-tail", owner.ple_context, req_id)
        self.device.save_state(point, self.device.lane_jobs(lane, lanes.ring))
        self.points.append((req_id, point))
        return True

    def _save_mtp_lane(self, req_id: str, owner: Any, entry: int, position: int, token_crc: int) -> bool:
        """An MTP lane's state at ``position``: its last pass settled there first (the rows vLLM committed of it; the
        rest rolled back, the drafts dropped), then the lane's generic state and MTP alignment layer into the images."""

        driver = owner.driver
        if driver.sequence.failed or driver.half is not None:
            return False  # a host-sampled half pass waits for vLLM's token: no settled state
        if not settle_pass(driver, position, token_crc):
            return False
        lane = self.device.lane_ext.lane(owner.lane)
        if len(driver.session.committed) != position or lane.state.position.read() != position:
            return False
        point = Qwen38SwapPoint(
            entry, position, token_crc, "extends", "forced-tail", driver.session.ple_context, req_id
        )
        self.device.save_state(point, self.device.mtp_lane_jobs(lane, position % CONV_SLOTS))
        self.points.append((req_id, point))
        return True

    # -- the adapter's hooks (Qwen38VLLMSequence)

    def request_for_slot(self, slot: int) -> Qwen38SwapRequest | None:
        for req_id, request in self.requests.items():
            if self.slot_of(req_id) == slot:
                return request
        return None

    def prefill_point(self, request: Qwen38SwapRequest | None, session: Any, kind: str, schedule: str) -> None:
        """A prompt-end point of the chain's state (``session.committed``) for ``request`` when it armed one."""

        if request is None or not request.armed or kind not in KINDS:
            return
        if kind == "extends" and not self.batched:
            return  # B=1 decodes on the chain: its committed state at the request's end is the reusable one
        if not session.committed:
            return
        entry = request.armed.pop(0)
        position = len(session.committed)
        point = Qwen38SwapPoint(
            entry, position, token_checksum(session.committed), kind, schedule, session.ple_context, None
        )
        self.device.save_state(point, self.device.chain_jobs(position % CONV_SLOTS, to_image=True))
        self.points.append((request.req_id, point))

    def prefill_done(self, request: Qwen38SwapRequest | None) -> None:
        """The request's prompt prefill ended: unused armed entries go back."""

        if request is not None and request.armed:
            self.unused.extend(request.armed)
            request.armed = []

    def restore(
        self, request: Qwen38SwapRequest | None, sequence: Any, token_ids: Sequence[int], block_ids: Sequence[int] | None
    ) -> tuple[int, str, str] | None:
        """The request's staged load onto the chain when it beats the resident reuse: the blocks into the request's
        blocks, the state, the position bookkeeping and the session's host mirror.  Returns ``(position, kind,
        schedule)``, or None (nothing restored: no load, or it does not hold these tokens)."""

        if request is None or request.load is None:
            return None
        load, request.load = request.load, None
        point = load.point
        position = point.position
        held = self.device.point(point.entry)
        outcome = None
        if held is None or held != point:
            outcome = "missing"
        elif not 2 <= position <= len(token_ids) - 1:
            outcome = "position"
        elif token_checksum(token_ids[:position]) != point.token_crc:
            outcome = "tokens"
        elif block_ids is None or len(block_ids) < -(-position // self.device.page_size):
            outcome = "blocks"
        elif not self.device.has_blocks([entry for entry, _ in load.blocks]):
            outcome = "missing"
        elif sorted(index for _, index in load.blocks) != list(range(-(-position // self.device.page_size))):
            outcome = "blocks"
        if outcome is not None:
            self.load_results.append((request.req_id, outcome, position))
            logger.info("qwen38 swap: load for %s refused (%s); prefilling anew", request.req_id, outcome)
            return None
        session = sequence.session
        session.reset()  # reset_and_seed: position 0, then every swapped tensor is overwritten
        started = time.perf_counter()
        self.device.load_blocks([(entry, int(block_ids[index])) for entry, index in load.blocks])
        self.device.restore_state(point.entry)
        set_chain_position(sequence.chain, self.device.gdn_states, self.device.ple, position)
        session.committed = list(int(t) for t in token_ids[:position])
        session.ple_context = point.ple_context
        session.committed_vision = ()
        session.last_finish = None
        session.row_unconsumed = False
        session.snapshot = None  # the chain's snapshot buffers do not hold this state (reset dropped the record)
        # a snapshot point keeps its recorded schedule for a one-token suffix, as the snapshot reuse does
        schedule = point.schedule if point.kind == "snapshot" else "forced-tail"
        self.load_results.append((request.req_id, "restored", position))
        logger.info(
            "qwen38 swap: %s restored at %d (%s, %d blocks) in %.3f s",
            request.req_id,
            position,
            point.kind,
            len(load.blocks),
            time.perf_counter() - started,
        )
        return position, point.kind, schedule

    def resident_wins(self, request: Qwen38SwapRequest | None, common: int) -> None:
        """The resident state already covers the staged load: it is not used."""

        if request is not None and request.load is not None and common >= request.load.point.position:
            self.load_results.append((request.req_id, "resident", request.load.point.position))
            request.load = None


def settle_pass(driver: Any, position: int, token_crc: int) -> bool:
    """An MTP pass loop (``Qwen38MTPDriver``: the B=1 chain's or a lane's) brought to the 1-row form at ``position``:
    its uncommitted last pass settled with the rows up to ``position`` (``mtp_leave`` commits them and rolls the rest
    back; the drafts are dropped, as vLLM drops a preempted or finished request's), when those are the request's tokens
    (``token_crc``). Returns whether the committed state is now at ``position`` (no pass pending); a save of the state
    then never catches a half-done pass. Nothing runs when the tokens do not match (the pass stays for the next
    prefill's settle)."""

    run = driver.run
    committed = driver.session.committed
    if run is None:
        return len(committed) == position
    rows = position - len(committed)
    if not 1 <= rows <= len(run.rows):
        return False
    if token_checksum([*committed, *run.rows[:rows]]) != token_crc:
        return False
    driver.settle(rows)
    return driver.run is None and len(driver.session.committed) == position


def set_chain_position(chain: Any, gdn_states: Sequence[Any], ple: Any, position: int) -> None:
    """The bookkeeping ``restore_generic_snapshot`` does after its copies (as the prefix store's ``set_position``):
    the device position (text: no rotary shift), the GDN conv phases, the PLE host context, the MTP step flag."""

    import ttnn

    state = chain.state
    state.position.reset(position, 0)
    for gdn_state in gdn_states:
        gdn_state.conv_phase = position % CONV_SLOTS
    ple.token_context = None
    mtp = getattr(chain, "mtp", None)
    if mtp is not None:
        mtp.step_written = False
    ttnn.synchronize_device(chain.mesh)
    read = state.position.read()
    if read != position:
        raise Qwen38SwapError(f"restore left the device position at {read}, expected {position}")
