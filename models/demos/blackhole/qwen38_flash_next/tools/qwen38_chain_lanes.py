# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W14a: the plain batched decode lanes (MTP off) on the hybrid TP2 / TP1 traced chain.

``Qwen38ChainLanes`` is the chain open's ``lanes`` extension (``Qwen38TracedChain.open(lanes=...)``):

* ``allocate`` (before the expert placement, so the residency counts it): the B-lane text-model state on flat
  per-lane caches (full context per lane), the lane pager on its layout, an import pager on the chain's generic
  (1-lane) layout borrowing the lane pager's pack buffers, the host pool and the B candidate rows of the epilogue;
* ``warm`` (misses allowed): four eager lane steps (one per GDN ring residue) with the epilogue, the pagers' moves;
* ``capture``: per residue one segmented trace of the lane body + epilogue (``model.capture_decode_lanes_segmented``),
  cut at each host-routed MoE layer (one readback of all B rows per cut);
* the runtime: :meth:`import_from_chain` (the chain's generic state after a prefill, evicted into a host slot and
  re-admitted into a lane), :meth:`begin` (the batch's position row, token row and PLE rows) and :meth:`step` (one
  replay; the host reads the B token / candidate rows, decides each lane's token -- greedy: the device's per-row
  argmax; sampled: ``device_sampler_reference`` on the lane's candidate row with the lane's own uniform stream, the
  single-stream device sampler's arithmetic -- and writes the next token and PLE rows).

The residue rule: every lane shares ``P mod 4`` (one trace per GDN ring residue), so an import aligns its position
first (the caller decodes the 0-3 extra single-stream tokens before the import).

M4 W14b, the paged lanes: on a chain whose QSA caches are the paged pools (``model.paged_chain``, QWEN38_QSA_PAGED), the
lanes have no KV of their own.  Their QSA caches are the chain's pools read through the lanes' page table (row u = lane
u's block ids, lane-local rows, an idle lane on the null block), so an import is a table row plus the device copy of
the fixed-size state (``model.import_generic_into_lane``: GDN recurrent and conv ring, PLE slots, QSA staging and
raw-key ring; no host round trip), and the conversation's KV stays in the blocks the chain prefilled it into.  The
caller owns the block ids (a block allocator, or vLLM's table).  The pagers exist only with host slots (a bench's
parked images: the fixed-size families; the KV stays in its blocks).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.blackhole.qwen38_flash_next.tools import resident_decode
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    GDN_RESIDUE_CLASSES,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import candidate_row_lanes, device_sampler_reference
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    SAMPLING_CANDIDATE_ROW_SHAPE,
    Qwen38TTNNSamplingCandidateConstants,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.lanes import Qwen38LaneHostPool, Qwen38TTNNLanePager

# The lanes' decode traces per device (4 residues), kept free by the expert placement. Measured at TP2 B=2
# (``trace_dram_bytes_per_bank`` x 8 banks): 82 MB at 32k (37 segments), 90 MB at 262k (65 segments); TP1's traces
# (more host-routed cuts) are not measured yet, so TP1 keeps the 1-row decode reserve (hybrid.py, 224 MiB).
LANE_TRACE_RESERVE_MIB = {1: 224, 2: 128, 4: 0}
# D5: the lane step's sampling candidate row (``lm_head.sampling_candidates``, the per-shard ttnn.topk: ~0.5 ms of a
# B=2 step) is captured as the trace's last segment behind a pause, so a step with no sampled lane stops before it.
# The same programs on the same buffers when a lane samples (bitwise either way). ``QWEN38_LANE_CANDIDATES_ON_DEMAND=0``
# captures it inside the body's last segment and runs it every step (main's form).
CANDIDATES_ON_DEMAND_ENV = "QWEN38_LANE_CANDIDATES_ON_DEMAND"


def candidates_on_demand(environ=None) -> bool:
    import os

    value = ((os.environ if environ is None else environ).get(CANDIDATES_ON_DEMAND_ENV) or "1").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{CANDIDATES_ON_DEMAND_ENV} must be 0 or 1, got {value!r}")
    return value == "1"
WARM_TOKEN_IDS = resident_decode.SEQUENTIAL_TRACE_WARM_EMBEDDING_TOKEN_IDS


class Qwen38ChainLanesError(RuntimeError):
    pass


@dataclass
class Qwen38LaneRecord:
    """A lane's host record: its position at the next step, the token it consumes next, its PLE n-gram context, the
    tokens it produced, and (sampled) its request (the uniform stream and policy) and the prompt length."""

    position: int
    pending: int
    ple_context: Any
    produced: list[int] = field(default_factory=list)
    request: Any = None
    policy: Any = None
    emitted: set = field(default_factory=set)
    block_ids: tuple = ()  # paged lanes: the conversation's block ids (lane-local pages)


class Qwen38ChainLanes:
    def __init__(self, lanes: int, *, host_slots: int = 1, clock_ns: Callable[[], int] = time.perf_counter_ns):
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes <= 4:
            raise ValueError(f"the chain's plain lanes take 1..4 lanes (D7), got {lanes!r}")
        self.lanes = lanes
        self.host_slots = host_slots
        self.paged = False  # set at allocate: the chain's QSA caches are the paged pools
        self.ring = 0  # the GDN ring residue the next replay binds (begin: the lanes' shared residue)
        self.lane_pager = self.import_pager = self.pool = None
        self.on_demand = candidates_on_demand()  # D5: the candidate row runs only on steps with a sampled lane
        self.clock_ns = clock_ns
        self.chain = None
        self.state = None
        self.captures: list = []
        self.records: list[Qwen38LaneRecord | None] = [None] * lanes
        self.dram: dict[str, Any] = {}
        self.timing: dict[str, float] = {}
        self.trace_dram_bytes_per_bank = None

    # ------------------------------------------------------------------ the chain open's hooks

    def trace_reserve_bytes_per_device(self) -> int:
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

        return LANE_TRACE_RESERVE_MIB[TP_SIZE] << 20

    def allocate(self, chain) -> None:
        started = self.clock_ns()
        self.chain = chain
        self.mesh = mesh = chain.mesh
        self.model = model = chain.built_target.model
        contract = model.mesh_contract
        self.lm_head = model.model_io.lm_head
        self.paged = model.paged_chain is not None
        self.state = model.allocate_lane_state(self.lanes, paged=self.paged)
        self.lane_layout = model.lane_layout(self.state)
        self.generic_layout = model.generic_lane_layout(chain.state)
        if self.host_slots or not self.paged:  # flat lanes import through the pagers
            self.lane_pager = Qwen38TTNNLanePager(mesh, contract, self.lane_layout)
            self.import_pager = Qwen38TTNNLanePager(mesh, contract, self.generic_layout, buffers=self.lane_pager)
            self.pool = Qwen38LaneHostPool(mesh, self.generic_layout, max(self.host_slots, 1))
        self.candidate_constants = Qwen38TTNNSamplingCandidateConstants.build(mesh, contract)
        width = SAMPLING_CANDIDATE_ROW_SHAPE[3]
        self.candidate_rows = ttnn.from_torch(
            torch.zeros((1, 1, self.lanes, width), dtype=torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
        )
        ttnn.synchronize_device(mesh)
        self.timing["allocate_s"] = (self.clock_ns() - started) / 1e9
        self.dram["lane_image_bytes_per_device"] = self.lane_layout.image_bytes_per_device()
        self.dram["host_slot_bytes_per_device"] = 0 if self.pool is None else self.pool.bytes_per_slot_per_device()

    def _epilogue(self, output):
        """The lane epilogue: the per-row greedy resolve into the state's token row, then the B candidate rows (the
        single-stream sampler's row, row u = lane u)."""

        candidates, token_row = self._epilogue_tokens(output)
        return candidates, token_row, self._candidate_tail(output)

    def _epilogue_tokens(self, output):
        """The epilogue's greedy part: the per-row resolve into the state's token row."""

        return self.model.resolve_lane_tokens(output, self.state)

    def _candidate_tail(self, output):
        """The epilogue's sampling part: the B candidate rows into ``candidate_rows``."""

        return self.lm_head.sampling_candidates(output.logits, self.candidate_constants, into=self.candidate_rows)

    def replay(self, ring: int, *, candidates: bool = True) -> int:
        """Replay residue ``ring``'s trace (host-routed cuts serviced); ``candidates`` False stops before the candidate
        row's segment when it is captured on demand. Returns the segment the replay stopped at."""

        trace = self.captures[ring].trace
        tail = self.captures[ring].tail_cursor
        end = self.replayer.run(trace)
        if tail is not None:
            if end != tail:
                raise Qwen38ChainLanesError(f"lane replay stopped at segment {end}, the candidate pause is at {tail}")
            if not candidates:
                return end
            end = self.replayer.run(trace, end)
        if end != trace.segments:
            raise Qwen38ChainLanesError(f"lane replay stopped at segment {end} of {trace.segments}")
        return end

    def warm(self, chain) -> None:
        """Eager lane steps at the four ring residues (misses allowed) and the pagers' moves; the lane state is left
        at position 4, residue 0, every ring phase 0 (the captures start there; an import overwrites the lanes).
        Paged: every lane row null (the steps read and write the null block), and the import's copy programs run
        once (lane 0 from the chain's state, rotated) so the chain's no-miss rule holds after the captures."""

        started = self.clock_ns()
        model, state = self.model, self.state
        state.position.reset([0] * self.lanes)
        contexts = [None] * self.lanes
        for step in range(GDN_RESIDUE_CLASSES):
            tokens = [int(WARM_TOKEN_IDS[step % len(WARM_TOKEN_IDS)])] * self.lanes
            model.write_lane_tokens(state, tokens)
            contexts = list(model.write_lane_ple_rows(state, tokens, contexts))
            output = model.forward_decode_lanes(state)
            candidates, token_row, row = self._epilogue(output)
            ttnn.synchronize_device(self.mesh)
            for tensor in (output.logits.tensor, candidates.local_indices, candidates.local_values, token_row, row):
                ttnn.deallocate(tensor)
        phases = self._lane_phases()
        if state.position.residue != 0 or phases != {0}:
            raise Qwen38ChainLanesError(f"after the lane warm: residue {state.position.residue}, phases {phases}")
        if self.paged:
            model.import_generic_into_lane(
                self.chain.state, state, 0, from_phase=1, to_phase=0, layouts=(self.generic_layout, self.lane_layout)
            )
            # M4 D3: the inverse copies (a lone vLLM request leaves its lane for the chain's 1-row trace) compile
            # here too; this exact inverse puts the chain's state back bit for bit
            self._export_copies(0, lane_phase=0, chain_phase=1)
            # the pools' block copy (vLLM's prefix rebind, the bench's forks) compiles here too: a zero fill of the
            # null block, which nothing reads as data
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages
            from models.demos.blackhole.qwen38_flash_next.ttnn.qsa_paged import NULL_BLOCK

            model.paged_chain.copy_blocks([(qsa_pages.ZERO_SOURCE, NULL_BLOCK)])
        if self.pool is not None:
            slot = self.pool.slots[0]
            self.import_pager.evict(0, slot)
            self.lane_pager.warm_moves(slot)
        ttnn.synchronize_device(self.mesh)
        self.timing["warm_s"] = (self.clock_ns() - started) / 1e9

    def capture(self, chain, recorder, resident_owner) -> None:
        def dram_allocated_per_bank() -> int:
            return int(ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)

        started = self.clock_ns()
        state = self.state
        for tensor in (state.token_row, state.ple_rows.embedding_rows, state.position.row, self.candidate_rows):
            acknowledge_corruptible(tensor)
        if state.position.shift_row is not None:
            acknowledge_corruptible(state.position.shift_row)
        before = dram_allocated_per_bank()
        with resident_owner.segmented(recorder):
            for residue in range(GDN_RESIDUE_CLASSES):
                capture = self.model.capture_decode_lanes_segmented(
                    state,
                    residue=residue,
                    recorder=recorder,
                    guard=lambda label: resident_decode.forbid_trace_body_host_io_and_sync(phase=f"chat {label}"),
                    epilogue=self._epilogue_tokens if self.on_demand else self._epilogue,
                    tail=self._candidate_tail if self.on_demand else None,
                )
                if self.on_demand:
                    capture.epilogue = (*capture.epilogue, capture.tail)  # (candidates, token_row, row) as before
                self.captures.append(capture)
                if capture.guard_attempts:
                    raise Qwen38ChainLanesError(f"lane capture residue {residue} attempted host I/O: {capture}")
                candidates, token_row, row = capture.epilogue
                for tensor in (candidates.local_indices, candidates.local_values, token_row, row):
                    acknowledge_corruptible(tensor)
                for cut in capture.trace.cuts:
                    if cut.readback is not None:
                        acknowledge_corruptible(cut.readback)
                ttnn.synchronize_device(self.mesh)
        self.trace_dram_bytes_per_bank = dram_allocated_per_bank() - before
        self.replayer = chain.segment_replayer
        layout = self.captures[0].trace
        self.layout = {"segments": layout.segments, "host_routed_cuts": layout.host_routed_cuts}
        self.timing["capture_s"] = (self.clock_ns() - started) / 1e9

    def trace_ids(self) -> list[int]:
        return [trace_id for capture in self.captures if not capture.trace.released for trace_id in capture.trace.trace_ids]

    def close(self) -> None:
        mesh = self.mesh
        ttnn.synchronize_device(mesh)
        for capture in self.captures:
            capture.trace.release(mesh)
            candidates, token_row, row = capture.epilogue
            for tensor in (capture.output.logits.tensor, candidates.local_indices, candidates.local_values, token_row, row):
                ttnn.deallocate(tensor)
        self.captures = []
        for pager in (self.import_pager, self.lane_pager):  # the borrower first
            if pager is not None:
                pager.release()
        ttnn.deallocate(self.candidate_rows)
        ttnn.deallocate(self.candidate_constants.shard_vocab_start)
        ttnn.deallocate(self.candidate_constants.readback_row)
        self.model.release_lane_state(self.state)
        self.state = None
        # the host slots' pinned pages (the pinned memory cache) go while the mesh's queues still exist
        self.pool = None
        gc.collect()
        ttnn.synchronize_device(mesh)

    # ------------------------------------------------------------------ the runtime

    def _lane_phases(self) -> set[int]:
        return {
            layer_state.attention.conv_phase
            for layer_state in self.state.layers
            if isinstance(layer_state.attention, gdn_module.Qwen38TTNNGDNState)
        }

    def import_from_chain(
        self,
        lane: int,
        session,
        *,
        slot: int = 0,
        request: Any = None,
        policy: Any = None,
        prompt_tokens: int = 0,
        block_ids: Sequence[int] | None = None,
    ) -> dict[str, float]:
        """The chain's generic state after a prefill (and its 0-3 alignment tokens) into lane ``lane``: the eviction
        into host slot ``slot``, the re-admission into the lane. The lane consumes the chain's pending token (the token
        row) at the chain's position with the session's PLE context next. ``request`` / ``policy``: a sampled lane's
        request (its uniform stream continues) and device policy.  Paged: ``block_ids`` (default the chain's table)
        become the lane's table row and the state moves on the device (:meth:`import_paged`); ``slot`` is unused."""

        chain = self.chain
        position = int(chain.position())
        # The chain's ring slots are those of phase P mod 4 (its trace for residue r was captured at phase r and runs
        # at P = r mod 4; the host ints of a replayed chain are stale), the lane trace's phase at P: they copy as is (the batch's
        # shared residue is checked by the position row's reset at begin()).
        pending = int(chain.read_token_row())
        emitted = set(session.committed[prompt_tokens:]) if request is not None else set()
        if self.paged:
            if block_ids is None:
                block_ids = self.model.paged_chain.page_table.block_ids
            timing = self.import_paged(lane, block_ids, from_phase=position % GDN_RESIDUE_CLASSES)
            self.records[lane] = Qwen38LaneRecord(
                position, pending, session.ple_context, [], request, policy, emitted, tuple(block_ids)
            )
            return timing
        host_slot = self.pool.slots[slot]
        started = self.clock_ns()
        evicted = self.import_pager.evict(0, host_slot)
        admitted = self.lane_pager.readmit(host_slot, lane)
        ttnn.synchronize_device(self.mesh)
        self.records[lane] = Qwen38LaneRecord(position, pending, session.ple_context, [], request, policy, emitted)
        return {"evict_ms": evicted.total_ms, "readmit_ms": admitted.total_ms, "wall_ms": (self.clock_ns() - started) / 1e6}

    def import_paged(
        self, lane: int, block_ids: Sequence[int], *, from_phase: int, to_phase: int | None = None, sync: bool = True
    ) -> dict[str, float]:
        """The paged admission of the chain's current state into ``lane``: the lane's table row = ``block_ids`` (the
        pages the chain prefilled; no KV moves) and the device copy of the fixed-size state, its GDN ring moved from
        ``from_phase`` (the chain's, ``P mod 4``) to ``to_phase`` (the lanes' ring; default unchanged)."""

        if not self.paged:
            raise Qwen38ChainLanesError("import_paged needs the paged lanes")
        started = self.clock_ns()
        self.state.page_table.write(lane, block_ids)
        written = self.clock_ns()
        self.model.import_generic_into_lane(
            self.chain.state,
            self.state,
            lane,
            from_phase=from_phase,
            to_phase=from_phase if to_phase is None else to_phase,
            layouts=(self.generic_layout, self.lane_layout),
        )
        if sync:
            ttnn.synchronize_device(self.mesh)
        done = self.clock_ns()
        return {"table_ms": (written - started) / 1e6, "copy_ms": (done - written) / 1e6, "wall_ms": (done - started) / 1e6}

    def _export_copies(self, lane: int, *, lane_phase: int, chain_phase: int) -> None:
        """The device copies of :meth:`export_paged`: :meth:`import_paged`'s jobs with source and destination
        swapped (generic slot ``(chain_phase + k) % 4`` takes lane slot ``(lane_phase + k) % 4``), enqueued."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import state_rows

        wide, narrow, rows = self.model.lane_import_jobs(
            self.generic_layout, self.lane_layout, lane, from_phase=chain_phase, to_phase=lane_phase
        )
        swap = lambda jobs: [state_rows.PageJob(j.dst, j.src, j.dst_first, j.src_first, j.pages) for j in jobs]
        state_rows.copy_pages(swap(wide))
        state_rows.copy_pages(swap(narrow))
        state_rows.copy_rows([state_rows.RowJob(j.dst, j.src, j.dst_row, j.src_row) for j in rows])

    def export_paged(
        self, lane: int, block_ids: Sequence[int], *, lane_phase: int, position: int
    ) -> dict[str, float]:
        """M4 D3, the inverse of :meth:`import_paged`: lane ``lane``'s fixed-size state into the chain's generic state
        (its GDN ring moved from ``lane_phase``, the lanes' ring, to the chain's ``position mod 4``), the chain's table
        = ``block_ids`` (the conversation's pages; no KV moves) and the chain's position = ``position``, with the
        bookkeeping of a snapshot restore (GDN conv phases, the PLE host context).  The chain's 1-row decode then
        continues the conversation exactly where the lane left it (the lane is left as it was)."""

        if not self.paged:
            raise Qwen38ChainLanesError("export_paged needs the paged lanes")
        started = self.clock_ns()
        chain_phase = int(position) % GDN_RESIDUE_CLASSES
        self._export_copies(lane, lane_phase=lane_phase, chain_phase=chain_phase)
        self.model.paged_chain.write(block_ids)
        state = self.chain.state
        state.position.reset(int(position), 0)
        for layer_state in state.layers:
            if isinstance(layer_state.attention, gdn_module.Qwen38TTNNGDNState):
                layer_state.attention.conv_phase = chain_phase
            if layer_state.ple is not None:
                layer_state.ple.token_context = None
        mtp = getattr(self.chain, "mtp", None)
        if mtp is not None:
            mtp.step_written = False
        ttnn.synchronize_device(self.mesh)
        read = int(state.position.read())
        if read != int(position):
            raise Qwen38ChainLanesError(f"export left the chain's position at {read}, expected {position}")
        return {"wall_ms": (self.clock_ns() - started) / 1e6}

    def release_lane(self, lane: int) -> None:
        """Paged: lane ``lane``'s table row back to the null block (its blocks are the caller's to free)."""

        if self.paged:
            self.state.page_table.write(lane, ())
        self.records[lane] = None

    def reimport(self, lane: int, slot: int, record: Qwen38LaneRecord) -> None:
        """A parked image (host slot ``slot``) back into ``lane`` with its record (paged: its table row too)."""

        self.lane_pager.readmit(self.pool.slots[slot], lane)
        if self.paged:
            self.state.page_table.write(lane, record.block_ids)
        self.records[lane] = record

    def park(self, lane_slot: int) -> None:
        """The chain's generic state into host slot ``lane_slot`` (kept for a later :meth:`reimport`; paged: the
        fixed-size families, the KV stays in the chain's blocks)."""

        self.import_pager.evict(0, self.pool.slots[lane_slot])

    def begin(self, *, idle_ok: bool = False) -> None:
        """The batch start: every lane imported (``idle_ok``: paged lanes may stay idle on the null block, at
        position 0); the position row, the token row and the PLE rows written.  The active lanes share one residue,
        the replays' ring (:meth:`admit_running` joins a lane at another residue later)."""

        if any(record is None for record in self.records) and not (idle_ok and self.paged):
            raise Qwen38ChainLanesError("every lane needs an import before the batch starts")
        active = [record.position for record in self.records if record is not None]
        if not active or len({position % GDN_RESIDUE_CLASSES for position in active}) != 1:
            raise Qwen38ChainLanesError(f"the batch's lanes must share one residue: positions {active}")
        self.ring = active[0] % GDN_RESIDUE_CLASSES
        self._write_positions()
        self._write_inputs()

    def _write_positions(self) -> None:
        """The whole position row from the records (mixed residues allowed: an admitted lane's ring was converted;
        idle lanes at 0), no rotary shift."""

        row = self.state.position
        width = len(row.positions)
        values = [0 if record is None else record.position for record in self.records]
        row.positions = values + [0] * (width - len(values))
        row.shifts = [0] * width
        row._write_mirror()

    def admit_running(
        self,
        lane: int,
        session,
        block_ids: Sequence[int],
        *,
        request: Any = None,
        policy: Any = None,
        prompt_tokens: int = 0,
    ) -> dict[str, float]:
        """Paged: the chain's state after a prefill into idle lane ``lane`` between two steps of the running lanes
        (the vLLM admission): its ring converted to the replays' (:attr:`ring`), its table row ``block_ids``, the
        position row rewritten with mixed residues, its token and PLE rows written."""

        if not self.paged or self.records[lane] is not None:
            raise Qwen38ChainLanesError(f"admit_running takes an idle paged lane, lane {lane} is not")
        position = int(self.chain.position())
        pending = int(self.chain.read_token_row())
        timing = self.import_paged(
            lane, block_ids, from_phase=position % GDN_RESIDUE_CLASSES, to_phase=self.ring, sync=False
        )
        emitted = set(session.committed[prompt_tokens:]) if request is not None else set()
        self.records[lane] = Qwen38LaneRecord(
            position, pending, session.ple_context, [], request, policy, emitted, tuple(block_ids)
        )
        started = self.clock_ns()
        self._write_positions()
        self._write_inputs()
        ttnn.synchronize_device(self.mesh)
        timing["inputs_ms"] = (self.clock_ns() - started) / 1e6
        timing["wall_ms"] += timing["inputs_ms"]
        return timing

    def _write_inputs(self) -> None:
        tokens = [0 if record is None else record.pending for record in self.records]
        contexts = [None if record is None else record.ple_context for record in self.records]
        self.model.write_lane_tokens(self.state, tokens)
        contexts = self.model.write_lane_ple_rows(self.state, tokens, contexts)
        for record, context in zip(self.records, contexts):
            if record is not None:
                record.ple_context = context

    def step(self) -> list[int]:
        """One batched step: replay the residue's trace, read the rows, decide each lane's token, write the next
        inputs. Returns the B tokens produced (lane u's token at its position + 1)."""

        sampled = any(record is not None and record.request is not None for record in self.records)
        self.replay(self.ring, candidates=sampled)
        self.state.position.advance_replayed()
        self.ring = (self.ring + 1) % GDN_RESIDUE_CLASSES
        if sampled:
            rows = ttnn.to_torch(ttnn.get_device_tensors(self.candidate_rows)[0]).reshape(self.lanes, -1)
        tokens_row = ttnn.to_torch(ttnn.get_device_tensors(self.state.token_row)[0]).reshape(-1)
        produced = []
        for lane, record in enumerate(self.records):
            if record is None:  # an idle paged lane (the null block)
                produced.append(None)
                continue
            if record.request is None:
                token = int(tokens_row[lane].item())
            else:
                values, ids = candidate_row_lanes(rows[lane].to(torch.float32))
                seen = torch.tensor([int(i) in record.emitted for i in ids.tolist()], dtype=torch.bool)
                uniform = record.request.next_uniform()
                token = device_sampler_reference(values, ids, record.policy, uniform, seen=seen).token_id
                record.emitted.add(token)
            record.produced.append(token)
            record.position += 1
            record.pending = token
            produced.append(token)
        self._write_inputs()
        return produced
