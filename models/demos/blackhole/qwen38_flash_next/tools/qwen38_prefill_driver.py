# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Chunked prefill of one prompt on the generic chain: alignment steps, traced chunks (the slab rows, then 128, then
32), the padded tail, the hand-off.

:meth:`Qwen38ChunkPrefill.run` prefills ``token_ids`` from ``start_position``: forced steps up to ``P % 32 == 0``,
the chunk carry seeded from the decode buffers, full 32-row chunks up to ``P % 128 == 0`` when slabs or 128-row chunks
follow (:func:`lead_in_rows`), slabs and 128-row chunks where the chain captured them, full 32-row chunks (accept
scalar 31), one padded tail chunk (accept scalar ``r - 1``), then ``finish_prefill`` from the 32-row state.  Each
chunk's host inputs are prepared while the previous chunk replays.  An event every ``event_interval`` chunks (or
``event_rows`` rows) bounds the run-ahead, and ``between_chunks`` runs after each such event.  The eager
seed and hand-off run only after a device synchronize: their transients must not land in a running trace's addresses.
Per-chunk replay times are blocking replays, recorded only with ``time_each_chunk``.

``gdn_step_anchor`` must match what the chunk trace was captured with; the 128-row form has no anchor, so a chain with
the anchor on runs 32-row chunks only.  ``mtp`` / ``long_mtp`` are the MTP-drafting chain's chunk extensions (the
32-row and the 128-row twin) the chunk traces were captured with; a slab runs the 128-row twin's slab form.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker

import ttnn
from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, LONG_CHUNK_ROWS, is_slab_rows

# Rows past the prompt in the padded tail chunk: any in-vocabulary id; their state is never read after the hand-off.
CHUNK_PAD_TOKEN_ID = 0
CHUNK_EVENT_INTERVAL = 4


def alignment_steps(start_position: int, count: int) -> int:
    """Tokens teacher-forced through the decode traces before the first chunk: up to the next multiple of 32."""

    return min(count, (CHUNK_ROWS - start_position % CHUNK_ROWS) % CHUNK_ROWS)


def lead_in_rows(position: int, count: int) -> int:
    """The rows of a ``count``-token prefill from ``position`` (P % 32 == 0) that run as full 32-row chunks ahead of its
    slabs and 128-row chunks: up to the next multiple of 128, or every full 32-row chunk when the prompt ends first.

    A 128-row chunk and a slab write their compressed QSA index rows as whole cache tiles from tile P / 128
    (``qsa.derive_qsa_chunk_inputs``: ``paged_fill_cache``), so they must start at P % 128 == 0. From P % 128 == 64 a
    128-row chunk would write its 32 blocks over blocks P / 4 - 16 .. P / 4 + 15 and leave its own blocks to whatever
    the cache held (the previous request's: a prefix-reusing second turn depended on the turns before it). The 32-row
    form writes its blocks one by one, at any P % 32 == 0."""

    if isinstance(position, bool) or type(position) is not int or position < 0 or position % CHUNK_ROWS:
        raise ValueError(f"a chunk plan starts at a non-negative multiple of {CHUNK_ROWS}, got {position!r}")
    if isinstance(count, bool) or type(count) is not int or count < 0:
        raise ValueError(f"prefill row count must be a non-negative int, got {count!r}")
    return min(-position % LONG_CHUNK_ROWS, count - count % CHUNK_ROWS)


def require_tile_aligned_long_forms(kinds_and_positions) -> None:
    """Every slab and 128-row chunk of a plan starts at P % 128 == 0 (see :func:`lead_in_rows`)."""

    for kind, position in kinds_and_positions:
        if kind != "short" and position % LONG_CHUNK_ROWS:
            raise AssertionError(f"a {kind} chunk must start at P % {LONG_CHUNK_ROWS} == 0, got P = {position}")


def long_chunk_count(count: int, *, long_chunks: bool) -> int:
    """The 128-row chunks of a ``count``-token chunked prefill: ``count // 128`` when the chain has the long trace."""

    return count // LONG_CHUNK_ROWS if long_chunks else 0


def slab_count(count: int, *, slab_rows: int | None) -> int:
    """The slabs of a ``count``-token chunked prefill: ``count // slab_rows`` when the chain has a slab trace."""

    return count // slab_rows if slab_rows else 0


def chunk_accepts(count: int) -> list[int]:
    """The accept scalar of every 32-row chunk of a ``count``-token chunked prefill: 31 per full chunk, r - 1 for the tail."""

    full, tail = divmod(count, CHUNK_ROWS)
    return [CHUNK_ROWS - 1] * full + ([tail - 1] if tail else [])


@dataclass(frozen=True)
class Qwen38PrefillTiming:
    alignment_steps: int
    chunks: int  # the 32-row chunks (full and the padded tail)
    tail_rows: int
    chunk_replay_ms: tuple[float, ...]  # raw blocking replays, one per 32-row chunk; empty unless time_each_chunk
    chunk_host_ms: tuple[float, ...]  # the host writes ahead of each 32-row chunk (lookups, rows); empty unless timed
    verify_ms: float | None
    handoff_ms: float
    wall_ms: float
    traced: bool = True  # chunks replayed the captured traces (False: the eager chunk body ran per chunk)
    gdn_step_anchor: bool = False  # the GDN state re-anchor the 32-row chunks ran with
    long_chunks: int = 0  # the 128-row chunks ahead of the 32-row ones
    long_chunk_replay_ms: tuple[float, ...] = ()  # raw blocking replays, one per 128-row chunk; empty unless timed
    long_chunk_host_ms: tuple[float, ...] = ()
    slabs: int = 0  # the slabs ahead of the 128-row chunks
    slab_rows: int = 0
    slab_replay_ms: tuple[float, ...] = ()  # raw blocking replays, one per slab; empty unless timed
    slab_host_ms: tuple[float, ...] = ()
    # The split of every slab's host work (every run): the input preparation (the n-gram lookup and the row
    # packing), the input copies' enqueue, and the wait at the slab's event sync (non-blocking runs).
    slab_prepare_ms: tuple[float, ...] = ()
    slab_upload_ms: tuple[float, ...] = ()
    slab_wait_ms: tuple[float, ...] = ()
    # U20: the chunks ran through the chunk pipeline (each chunk's head under the previous chunk's tail cuts)
    pipelined: bool = False


@dataclass(frozen=True)
class Qwen38PrefillResult:
    position: int  # P after the prefill: the count of positions consumed
    ple_context: tuple[int, int] | None  # the n-gram context of the committed stream
    timing: Qwen38PrefillTiming
    stopped: str | None = None  # the should_stop reason that ended the prefill after the chunks already replayed
    # The layer-major streamed prefill's statistics (ttnn/streamed_prefill.Qwen38StreamedPrefillStats); None here.
    streamed: Any = None


class Qwen38ChunkPrefill:
    """One prompt's chunked prefill on a chain whose chunk traces are captured (see the module docstring)."""

    # U20: process-wide counts of the runs that took the chunk pipeline / ran chunk by chunk (tools report them)
    runs = {"pipelined": 0, "serial": 0}

    def __init__(
        self,
        model: Any,
        mesh: Any,
        state: Any,
        chunk_state: Any,
        chunk_trace_id: Any | None,
        *,
        forced_step: Callable[[int, tuple[int, int] | None], tuple[int, int] | None],
        pad_token_id: int = CHUNK_PAD_TOKEN_ID,
        event_interval: int = CHUNK_EVENT_INTERVAL,
        event_rows: int | None = None,
        verify_allocations: bool = True,
        gdn_step_anchor: bool = False,
        long_chunk_state: Any | None = None,
        long_chunk_trace_id: Any | None = None,
        mtp: Any = None,
        slab_state: Any | None = None,
        slab_trace_id: Any | None = None,
        long_mtp: Any = None,
    ) -> None:
        if isinstance(event_interval, bool) or type(event_interval) is not int or event_interval <= 0:
            raise ValueError(f"event interval must be a positive int, got {event_interval!r}")
        if event_rows is not None and (
            isinstance(event_rows, bool) or type(event_rows) is not int or event_rows <= 0 or event_rows % CHUNK_ROWS
        ):
            raise ValueError(f"event rows must be a positive multiple of {CHUNK_ROWS} or None, got {event_rows!r}")
        for name, trace_id in (("chunk", chunk_trace_id), ("long chunk", long_chunk_trace_id), ("slab", slab_trace_id)):
            if isinstance(trace_id, (bool, str, float)):  # the runtime's trace handle (MeshTraceId) or None
                raise ValueError(f"{name} trace id must be a trace handle or None (the eager body), got {trace_id!r}")
        if type(gdn_step_anchor) is not bool:
            raise ValueError(f"gdn_step_anchor must be a bool, got {gdn_step_anchor!r}")
        if long_chunk_state is not None and gdn_step_anchor:
            raise ValueError("the GDN step anchor is a 32-row chunk option: no long chunks with the anchor on")
        if (long_chunk_trace_id is not None) and (long_chunk_state is None or chunk_trace_id is None):
            raise ValueError("a long chunk trace needs the long chunk state and the 32-row chunk trace")
        if long_chunk_state is not None and mtp is not None and long_mtp is None:
            raise ValueError("a long chunk state with MTP drafting needs the 128-row MTP chunk extension (long_mtp)")
        if long_mtp is not None and (mtp is None or long_chunk_state is None):
            raise ValueError("the 128-row MTP chunk extension needs the 32-row extension and the long chunk state")
        if slab_state is not None and (long_chunk_state is None or not is_slab_rows(getattr(slab_state, "rows", None))):
            raise ValueError("a slab needs the 128-row chunk state (its remainder) and a slab row count")
        if slab_trace_id is not None and (slab_state is None or long_chunk_trace_id is None):
            raise ValueError("a slab trace needs the slab state and the long chunk trace")
        if slab_state is not None and mtp is not None:
            # The slab's MTP rows run through the 128-row twin's slab form (mtp_v2: forward_slab_rows), captured in
            # the slab trace; a slab with drafting but without that form is refused.
            if long_mtp is None or int(getattr(long_mtp, "slab_rows", 0)) != int(slab_state.rows):
                raise ValueError(
                    "a slab with MTP drafting needs the 128-row MTP chunk extension allocated with the slab form "
                    f"(slab_rows={slab_state.rows}), got {None if long_mtp is None else getattr(long_mtp, 'slab_rows', None)!r}"
                )
        self.model = model
        self.mesh = mesh
        self.state = state
        self.chunk_state = chunk_state
        self.chunk_trace_id = chunk_trace_id
        self.long_chunk_state = long_chunk_state
        self.long_chunk_trace_id = long_chunk_trace_id
        self.slab_state = slab_state
        self.slab_trace_id = slab_trace_id
        self.slab_rows = 0 if slab_state is None else int(slab_state.rows)
        self.forced_step = forced_step
        self.pad_token_id = pad_token_id
        self.event_interval = event_interval
        # The event cadence in chunk rows instead of chunks (None: every ``event_interval`` chunks, the chain owner's
        # form): the lanes' admission takes an event, and a ``between_chunks`` call, per 128 prompt rows.
        self.event_rows = event_rows
        self.verify_allocations = verify_allocations
        self.gdn_step_anchor = gdn_step_anchor
        # The extensions the 32-row (``mtp``) and 128-row (``long_mtp``) chunk traces were captured with: every chunk
        # also takes its MTP tokens through its form's extension, and the hand-off includes the MTP layer.
        self.mtp = mtp
        self.long_mtp = long_mtp
        # U20: run the chunks through the chunk pipeline when every chunk handle of the plan is a pipelined one
        # (``QWEN38_CHUNK_PIPELINE=0`` at chain open captures plain handles; this flag turns it off per driver).
        self.pipeline = True

    def _handle(self, kind: str) -> Any:
        return {"slab": self.slab_trace_id, "long": self.long_chunk_trace_id, "short": self.chunk_trace_id}[kind]

    def _can_pipeline(self, plan: list, *, time_each_chunk: bool, between_chunks) -> bool:
        """The pipelined driver runs a plan of two or more chunks whose every handle is pipelined (no slab: the slab
        trace is not split), without per-chunk timing and without ``between_chunks`` (it needs the device idle
        between chunks)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.chunk_pipeline import pipelined

        if not self.pipeline or time_each_chunk or between_chunks is not None or len(plan) < 2:
            return False
        return all(kind != "slab" and pipelined(self._handle(kind)) for _state, kind, _rows, _accepted in plan)

    def _run_chunk(self, *, blocking: bool, kind: str = "short") -> None:
        """One chunk at the device position: the captured trace's replay, or the eager chunk body with the
        re-anchor flag and the MTP extension of the chunk's form passed per chunk (a blocking eager chunk
        synchronizes so its wall is the chunk's).  ``kind`` is ``slab``, ``long`` (128 rows) or ``short`` (32 rows)."""

        chunk_state, trace_id = {
            "slab": (self.slab_state, self.slab_trace_id),
            "long": (self.long_chunk_state, self.long_chunk_trace_id),
            "short": (self.chunk_state, self.chunk_trace_id),
        }[kind]
        if trace_id is not None:
            replay = getattr(trace_id, "replay", None)
            if replay is not None:
                # a segmented trace (TP1 / TP2, ttnn/segments.py): its replayer services the offloaded layers' cuts
                replay(blocking=blocking)
                return
            ttnn._ttnn_execute_trace(self.mesh, trace_id, cq_id=0, blocking=blocking)
            return
        short = kind == "short"
        self.model.forward_prefill_chunk_generic(
            chunk_state, self.state, gdn_step_anchor=self.gdn_step_anchor and short, mtp=self._extension(kind)
        )
        if blocking:
            ttnn.synchronize_device(self.mesh)

    @staticmethod
    def _chunk_positions(
        positions: mrope.Qwen38MRoPEPositions | None, chunk_start: int, rows: Sequence[int]
    ) -> torch.Tensor:
        """The (t, h, w) rotary positions of a chunk's rows (int64 ``[3, rows]``): the prompt's from ``positions``
        for the real rows, the plain continuation for a padded tail (its rows are never read past the accept
        count); the plain positions ``chunk_start ..`` without ``positions``."""

        count = len(rows)
        if positions is None:
            plain = torch.arange(chunk_start, chunk_start + count, dtype=torch.int64)
            return plain.reshape(1, -1).expand(3, -1).contiguous()
        real = max(0, min(count, positions.length - chunk_start))
        axes = torch.empty((3, count), dtype=torch.int64)
        if real:
            axes[:, :real] = positions.rows(chunk_start, chunk_start + real)
        if real < count:
            after = int(axes[:, real - 1].max().item()) + 1 if real else chunk_start - positions.shift_at(chunk_start)
            axes[:, real:] = torch.arange(count - real, dtype=torch.int64) + after
        return axes

    def _extension(self, kind: str) -> Any:
        """The MTP chunk extension of a chunk kind: the 32-row one for ``short``, the 128-row twin for ``long`` and, in
        its slab form, for ``slab`` (none at all on a plain chain)."""

        return {"short": self.mtp, "long": self.long_mtp, "slab": self.long_mtp}[kind]

    def _prepare(
        self,
        plan: list,
        starts: Sequence[int],
        index: int,
        ple_context: tuple[int, int] | None,
        position: int,
        positions,
        features,
        feature_cursor: int,
    ):
        """The host half of chunk ``index`` of the plan (its rows padded when it is the tail; ``starts[index]`` its
        first row within the prefill, so its rotary positions start at ``position + starts[index]`` and its feature
        rows follow ``feature_cursor``): ``(inputs, ns, feature_cursor after it)``, or None past the last chunk.
        Host work only: it runs while the previous chunk replays."""

        if index >= len(plan):
            return None
        chunk_state, _kind, rows, accepted = plan[index]
        if accepted is not None and accepted != CHUNK_ROWS - 1:
            rows = rows + [self.pad_token_id] * (CHUNK_ROWS - len(rows))
        started_ns = time.perf_counter_ns()
        chunk_positions = self._chunk_positions(positions, position + starts[index], rows)
        chunk_features, feature_cursor = vision_splice.split_features(rows, features, feature_cursor)
        prepared = self.model.prepare_chunk_inputs(
            chunk_state, rows, ple_context=ple_context, positions=chunk_positions, features=chunk_features
        )
        return prepared, time.perf_counter_ns() - started_ns, feature_cursor

    def run(
        self,
        token_ids: Sequence[int],
        *,
        start_position: int,
        ple_context: tuple[int, int] | None,
        time_each_chunk: bool = False,
        following_token: int | None = None,
        should_stop: Callable[[], str | None] | None = None,
        between_chunks: Callable[[int, int], None] | None = None,
        positions: mrope.Qwen38MRoPEPositions | None = None,
        features: torch.Tensor | None = None,
    ) -> Qwen38PrefillResult:
        """Prefill ``token_ids`` at positions ``start_position ..``; the caller's first decode replay consumes
        ``following_token``.  Returns the position after the prefill and the committed stream's n-gram context.

        ``should_stop`` is polled at every event sync and ends the prefill after the chunks already replayed.
        ``between_chunks(done, total)`` runs after every such sync with the device idle and the next chunk's inputs
        prepared but not uploaded (never after a slab's event: the slab may still replay).  An image prompt passes
        ``positions`` (the sequence's rotary positions) and ``features`` (one row per ``<|image_pad|>``); image pads
        never take the alignment steps, so such a prefill must start 32-aligned."""

        tokens = [int(token) for token in token_ids]
        if isinstance(start_position, bool) or type(start_position) is not int or start_position < 0:
            raise ValueError(f"start position must be a non-negative int, got {start_position!r}")
        if self.mtp is not None and following_token is None:
            raise ValueError("an MTP-drafting chain's chunked prefill needs the token following the prefilled ones")
        if start_position + len(tokens) > self.model.allocated_context:
            raise ValueError(
                f"prefill of {len(tokens)} tokens from position {start_position} exceeds the allocated context "
                f"{self.model.allocated_context}"
            )
        started_ns = time.perf_counter_ns()
        aligned = alignment_steps(start_position, len(tokens))
        image_pads = len(vision_splice.image_lanes(tokens))
        feature_count = 0 if features is None else int(features.shape[0])
        if image_pads != feature_count:
            raise ValueError(f"{image_pads} image pads in the prefill vs {feature_count} feature rows")
        if positions is None:
            if image_pads:
                raise ValueError("image pads need the prompt's rotary positions (mrope) and their feature rows")
        else:
            if positions.length < start_position + len(tokens):
                raise ValueError(
                    f"{positions.length} rotary positions for a prefill ending at {start_position + len(tokens)}"
                )
            if vision_splice.image_lanes(tokens[:aligned]):
                raise ValueError(
                    f"image pads in the {aligned} alignment steps from position {start_position}: an image prompt "
                    "prefills from a 32-aligned position"
                )
        feature_cursor = 0
        for token in tokens[:aligned]:
            ple_context = self.forced_step(token, ple_context)
        position = start_position + aligned
        remaining = tokens[aligned:]
        # Full 32-row chunks up to P % 128 == 0 ahead of the slabs and 128-row chunks (a slab needs the long state).
        lead = lead_in_rows(position, len(remaining)) if self.long_chunk_state is not None and remaining else 0
        slabs = slab_count(len(remaining) - lead, slab_rows=self.slab_rows or None)
        after_slabs = len(remaining) - lead - slabs * self.slab_rows
        long_chunks = long_chunk_count(after_slabs, long_chunks=self.long_chunk_state is not None)
        accepts = [CHUNK_ROWS - 1] * (lead // CHUNK_ROWS) + chunk_accepts(after_slabs - long_chunks * LONG_CHUNK_ROWS)
        # The chunk sequence: (chunk state, kind, rows, accept scalar or None): the lead-in 32-row chunks, the slabs,
        # the long chunks, then the 32-row chunks and the padded tail.
        plan: list[tuple[Any, str, list[int], int | None]] = [
            (self.chunk_state, "short", remaining[CHUNK_ROWS * index : CHUNK_ROWS * (index + 1)], CHUNK_ROWS - 1)
            for index in range(lead // CHUNK_ROWS)
        ]
        offset = lead
        plan += [
            (
                self.slab_state,
                "slab",
                remaining[offset + self.slab_rows * index : offset + self.slab_rows * (index + 1)],
                None,
            )
            for index in range(slabs)
        ]
        offset += slabs * self.slab_rows
        plan += [
            (
                self.long_chunk_state,
                "long",
                remaining[offset + LONG_CHUNK_ROWS * index : offset + LONG_CHUNK_ROWS * (index + 1)],
                None,
            )
            for index in range(long_chunks)
        ]
        offset += long_chunks * LONG_CHUNK_ROWS
        plan += [
            (
                self.chunk_state,
                "short",
                remaining[offset + CHUNK_ROWS * index : offset + CHUNK_ROWS * (index + 1)],
                accepted,
            )
            for index, accepted in enumerate(accepts[lead // CHUNK_ROWS :])
        ]
        cursor = position
        kinds_and_positions = []
        for _state, kind, plan_rows, _accepted in plan:
            kinds_and_positions.append((kind, cursor))
            cursor += len(plan_rows)
        require_tile_aligned_long_forms(kinds_and_positions)
        verify_ms = None
        handoff_ms = 0.0
        replay_ms: list[float] = []
        host_ms: list[float] = []
        long_replay_ms: list[float] = []
        long_host_ms: list[float] = []
        slab_replay_ms: list[float] = []
        slab_host_ms: list[float] = []
        slab_prepare_ms: list[float] = []
        slab_upload_ms: list[float] = []
        slab_wait_ms: list[float] = []
        stopped = None
        consumed = len(remaining)
        chunks = len(accepts)
        long_done = long_chunks
        slabs_done = slabs
        pipelined = False
        if plan:
            if position % CHUNK_ROWS:
                raise AssertionError(f"chunks must start at P % {CHUNK_ROWS} == 0, got P = {position}")
            end = position + slabs * self.slab_rows + long_chunks * LONG_CHUNK_ROWS + CHUNK_ROWS * len(accepts)
            if end > self.model.allocated_context:
                raise ValueError(
                    f"the padded tail chunk ends at {end}, past the allocated context {self.model.allocated_context}"
                )
            ttnn.synchronize_device(self.mesh)
            self.model.reset_chunk_state_inplace(self.state, self.chunk_state)
            if long_chunks or slabs:
                self.model.reset_chunk_state_inplace(self.state, self.long_chunk_state)
            if slabs:
                self.model.reset_chunk_state_inplace(self.state, self.slab_state)
            if self.mtp is not None:
                self.mtp.reset_chunk()
                if (long_chunks or slabs) and self.long_mtp is not None:
                    self.long_mtp.reset_chunk()
            if self.verify_allocations and self.chunk_trace_id is not None:
                verify_started_ns = time.perf_counter_ns()
                for trace_id in (
                    (self.chunk_trace_id,)
                    + ((self.long_chunk_trace_id,) if long_chunks or slabs else ())
                    + ((self.slab_trace_id,) if slabs else ())
                ):
                    if trace_id is not None:
                        TraceAllocationTracker.verify_before_replay(self.mesh, trace_id)
                verify_ms = (time.perf_counter_ns() - verify_started_ns) / 1_000_000
            # The MTP layer's tokens sit one position ahead: the chunk's rows shifted by one, then the following token.
            following = remaining[1:] + [following_token if following_token is not None else self.pad_token_id]
            # Their feature rows: ``pads_before[i]`` pads among ``remaining[:i]`` index the prefill's features (the
            # alignment steps hold no pads), so the tokens ahead of rows ``start .. start + w`` take the features of
            # the pads among ``remaining[start + 1 : start + 1 + w]`` (the following token is text: none).
            pads_before = [0]
            for token in remaining:
                pads_before.append(pads_before[-1] + (token == vision_splice.IMAGE_TOKEN_ID))

            def features_ahead(start: int, width: int):
                if features is None:
                    return None
                first, last = (
                    pads_before[min(start + 1, len(remaining))],
                    pads_before[min(start + 1 + width, len(remaining))],
                )
                return features[first:last] if last > first else None

            row_offset = 0
            timings = {
                "slab": (slab_host_ms, slab_replay_ms),
                "long": (long_host_ms, long_replay_ms),
                "short": (host_ms, replay_ms),
            }
            slab_event = None  # recorded after the last slab replay; waited for after the next one is queued
            rows_since_event = 0  # the chunk rows replayed since the last event (the event_rows cadence)
            # The next chunk's host half (the n-gram lookup and the row packing) is prepared while the current chunk
            # replays and consumed at the next iteration: only the first chunk's preparation is exposed.
            starts = [0]
            for _state, _kind, plan_rows, _accepted in plan[:-1]:
                starts.append(starts[-1] + len(plan_rows))
            pending = self._prepare(plan, starts, 0, ple_context, position, positions, features, feature_cursor)
            pipelined = self._can_pipeline(plan, time_each_chunk=time_each_chunk, between_chunks=between_chunks)
            Qwen38ChunkPrefill.runs["pipelined" if pipelined else "serial"] += 1
            if pipelined:
                done, ple_context, stopped = self._run_pipelined(
                    plan, starts, pending, position, positions, features, following, features_ahead, should_stop
                )
                plan_done = plan[:done]
                consumed = sum(len(done_rows) for _, _, done_rows, _ in plan_done)
                chunks = sum(1 for _, done_kind, _, _ in plan_done if done_kind == "short")
                long_done = sum(1 for _, done_kind, _, _ in plan_done if done_kind == "long")
                plan = []  # the loop below has nothing left to run
            for index, (chunk_state, kind, rows, accepted) in enumerate(plan):
                real_rows = len(rows)
                start = row_offset
                row_offset += real_rows
                host_started_ns = time.perf_counter_ns()
                if accepted is not None and accepted != CHUNK_ROWS - 1:
                    self.model.write_chunk_accepted(self.chunk_state, accepted)
                prepared, prepare_ns, feature_cursor = pending
                ple_context = prepared.contexts[real_rows]
                upload_started_ns = time.perf_counter_ns()
                self.model.upload_chunk_inputs(chunk_state, prepared)
                extension = self._extension(kind)
                if extension is not None:
                    # The extension of the chunk's form takes the chunk's rows one position ahead (a long chunk and a
                    # slab are always full; the padded 32-row tail pads its MTP tokens too).
                    if kind == "slab":
                        extension.write_slab_tokens(
                            self.model,
                            following[start : start + self.slab_rows],
                            features=features_ahead(start, self.slab_rows),
                        )
                    else:
                        width = CHUNK_ROWS if kind == "short" else LONG_CHUNK_ROWS
                        ahead = following[start : start + width]
                        extension.write_tokens(
                            self.model,
                            ahead + [self.pad_token_id] * (width - len(ahead)),
                            features=features_ahead(start, width),
                        )
                replay_started_ns = time.perf_counter_ns()
                if kind == "slab":
                    slab_prepare_ms.append(prepare_ns / 1_000_000)
                    slab_upload_ms.append((replay_started_ns - upload_started_ns) / 1_000_000)
                if time_each_chunk:
                    timings[kind][0].append((prepare_ns + replay_started_ns - host_started_ns) / 1_000_000)
                    self._run_chunk(blocking=True, kind=kind)
                    timings[kind][1].append((time.perf_counter_ns() - replay_started_ns) / 1_000_000)
                else:
                    self._run_chunk(blocking=False, kind=kind)
                # The next chunk's host half under this chunk's replay (its copies are queued behind the replay on the
                # same command queue at the next iteration, so the device finishes reading the input buffers before
                # they change); a slab's wait for the previous slab's event follows, so the host runs one slab ahead.
                pending = self._prepare(
                    plan, starts, index + 1, ple_context, position, positions, features, feature_cursor
                )
                if time_each_chunk:
                    continue
                if kind == "slab":
                    wait_started_ns = time.perf_counter_ns()
                    if slab_event is not None:
                        ttnn.event_synchronize(slab_event)
                    slab_event = ttnn.record_event(self.mesh, cq_id=0)
                    slab_wait_ms.append((time.perf_counter_ns() - wait_started_ns) / 1_000_000)
                    rows_since_event = 0
                else:
                    rows_since_event += real_rows
                    if self.event_rows is None:
                        due = (index + 1) % self.event_interval == 0
                    else:
                        due = rows_since_event >= self.event_rows
                    if not due:
                        continue
                    ttnn.event_synchronize(ttnn.record_event(self.mesh, cq_id=0))
                    rows_since_event = 0
                stopped = None if should_stop is None else should_stop()
                if stopped is not None:
                    done = plan[: index + 1]
                    consumed = sum(len(done_rows) for _, _, done_rows, _ in done)
                    chunks = sum(1 for _, done_kind, _, _ in done if done_kind == "short")
                    long_done = sum(1 for _, done_kind, _, _ in done if done_kind == "long")
                    slabs_done = sum(1 for _, done_kind, _, _ in done if done_kind == "slab")
                    break
                if between_chunks is not None and kind != "slab":
                    between_chunks(row_offset, len(remaining))
            position += consumed
            handoff_started_ns = time.perf_counter_ns()
            ttnn.synchronize_device(self.mesh)
            # The decode's shift after the prefill; a prompt that ends in text (Qwen38VisionPrompt.validate_prompt)
            # keeps it within the next position's block start.  A stop inside an image leaves a state no request
            # decodes from (an image prompt always resets), so its shift is clamped to a valid value.
            rope_shift = 0 if positions is None else min(positions.shift_at(position), position & ~3)
            self.model.finish_prefill(self.state, self.chunk_state, position, rope_shift=rope_shift)
            if self.mtp is not None:
                self.mtp.finish_chunk(self.model, prefilled=position)
            ttnn.synchronize_device(self.mesh)
            handoff_ms = (time.perf_counter_ns() - handoff_started_ns) / 1_000_000
        timing = Qwen38PrefillTiming(
            alignment_steps=aligned,
            chunks=chunks,
            tail_rows=consumed % CHUNK_ROWS,
            chunk_replay_ms=tuple(replay_ms),
            chunk_host_ms=tuple(host_ms),
            verify_ms=verify_ms,
            handoff_ms=handoff_ms,
            wall_ms=(time.perf_counter_ns() - started_ns) / 1_000_000,
            traced=self.chunk_trace_id is not None,
            gdn_step_anchor=self.gdn_step_anchor,
            long_chunks=long_done,
            long_chunk_replay_ms=tuple(long_replay_ms),
            long_chunk_host_ms=tuple(long_host_ms),
            slabs=slabs_done,
            slab_rows=self.slab_rows,
            slab_replay_ms=tuple(slab_replay_ms),
            slab_host_ms=tuple(slab_host_ms),
            slab_prepare_ms=tuple(slab_prepare_ms),
            slab_upload_ms=tuple(slab_upload_ms),
            slab_wait_ms=tuple(slab_wait_ms),
            pipelined=pipelined,
        )
        return Qwen38PrefillResult(position, ple_context, timing, stopped)

    def _write_extension_tokens(self, kind: str, start: int, following, features_ahead) -> None:
        """The MTP extension's token rows of a chunk (the chunk's rows one position ahead; the padded tail pads them)."""

        extension = self._extension(kind)
        if extension is None:
            return
        width = CHUNK_ROWS if kind == "short" else LONG_CHUNK_ROWS
        ahead = following[start : start + width]
        extension.write_tokens(
            self.model, ahead + [self.pad_token_id] * (width - len(ahead)), features=features_ahead(start, width)
        )

    def _run_pipelined(
        self, plan: list, starts, pending, position: int, positions, features, following, features_ahead, should_stop
    ) -> tuple[int, Any, str | None]:
        """The chunk pipeline (``ttnn/chunk_pipeline.py``): chunk 0's head, then for each chunk its tail with the next
        chunk's head pieces queued one per host-routed cut. Returns ``(chunks done, n-gram context, stop reason)``.

        Host writes, in queue order: a chunk's accept scalar and inputs go in at the previous chunk's first tail cut
        (behind the split segment that cloned what that tail still reads), its MTP token rows right before its own tail.
        ``should_stop`` is polled at the event cadence's chunks before the next chunk's head is queued: a stop ends the
        prefill after the chunk whose tail runs (no later chunk's head ever runs)."""

        ple_context = None
        rows_since_event = 0
        stopped = None
        uploaded = 0  # chunks whose inputs are queued

        def upload(index: int) -> None:
            nonlocal pending, ple_context, uploaded
            _state, _kind, rows, accepted = plan[index]
            chunk_state = plan[index][0]
            if accepted is not None and accepted != CHUNK_ROWS - 1:
                self.model.write_chunk_accepted(self.chunk_state, accepted)
            prepared, _prepare_ns, _cursor = pending
            ple_context = prepared.contexts[len(rows)]
            self.model.upload_chunk_inputs(chunk_state, prepared)
            uploaded = index + 1

        upload(0)
        first = self._handle(plan[0][1])
        for piece in range(first.head_segments):
            first.enqueue_head_piece(piece)
        feature_cursor = pending[2]
        pending = self._prepare(plan, starts, 1, ple_context, position, positions, features, feature_cursor)
        for index, (_chunk_state, kind, rows, _accepted) in enumerate(plan):
            self._write_extension_tokens(kind, starts[index], following, features_ahead)
            nxt = index + 1 if index + 1 < len(plan) else None
            rows_since_event += len(rows)
            due = (index + 1) % self.event_interval == 0 if self.event_rows is None else rows_since_event >= self.event_rows
            if due:
                rows_since_event = 0
                if should_stop is not None:
                    stopped = should_stop()
                    if stopped is not None:
                        nxt = None
            head = None if nxt is None else self._handle(plan[nxt][1])
            queued = 0

            def between() -> None:
                nonlocal queued
                if head is None:
                    return
                if uploaded <= nxt:
                    upload(nxt)
                if queued < head.head_segments:
                    head.enqueue_head_piece(queued)
                    queued += 1

            self._handle(kind).run_tail(between)
            if head is not None:
                if uploaded <= nxt:
                    upload(nxt)
                while queued < head.head_segments:
                    head.enqueue_head_piece(queued)
                    queued += 1
                feature_cursor = pending[2]
                pending = self._prepare(plan, starts, nxt + 1, ple_context, position, positions, features, feature_cursor)
            if nxt is None:
                return index + 1, ple_context, stopped
        raise AssertionError("unreachable: the last chunk returns")


__all__ = [
    "CHUNK_EVENT_INTERVAL",
    "CHUNK_PAD_TOKEN_ID",
    "Qwen38ChunkPrefill",
    "Qwen38PrefillResult",
    "Qwen38PrefillTiming",
    "alignment_steps",
    "chunk_accepts",
    "lead_in_rows",
    "long_chunk_count",
    "require_tile_aligned_long_forms",
    "slab_count",
]
