# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W20: MTP speculative decoding in B lanes on the hybrid TP2 / TP1 traced chain.

``Qwen38ChainMTPLanes`` is the chain open's ``lanes`` extension (``Qwen38TracedChain.open(lanes=...)``) of a chain
opened with ``mtp`` (the B=1 MTP chain: its own MTP states and traces serve the prefill and the B=1 requests). Each
lane is one **B=1 MTP sequence**: its own generic (1-row) state, its own verify / draft states and its own captured
pass-loop traces (the fused verify, the commit and the draft; with sampling the split head / tail and its draft),
all made by the B=1 functions of ``mtp_v2`` on the lane's buffers. A lane pass is therefore the B=1 pass, op for op
and program for program: a lane's tokens equal the same request served alone at B=1 (greedy and sampled), with no
reduction order, row count or bound shared between lanes (the design note,
``2026-11-22 - q38fn mtp lanes tp2``, compares this with porting TP4's MTP lane chain).

Hooks (the chain open's order):

* ``allocate`` (before the expert placement, so the residency counts it): per lane the generic state
  (``model.allocate_generic_state``: full context), the verify state (with the MTP alignment layer's own generic
  state and, with sampling, the split buffers) and the draft state;
* ``trace_reserve_bytes_per_device``: B times the MTP forms' trace reserve (``hybrid.mtp_trace_reserve...``);
* ``warm`` (misses allowed): one import per lane (the device copies of :meth:`import_from_chain` compile here);
* ``capture`` (misses forbidden): per lane the B=1 MTP forms as segmented traces (cut at every host-routed MoE),
  as the chain captures its own (``capture_segmented_mtp``), on the lane's buffers.

Runtime: :meth:`import_from_chain` copies the chain's generic state and its alignment layer's generic state into a
lane (device copies of every tensor the lane-state helper ``model.generic_lane_layout`` names, the alignment layer's
QSA cache likewise) and sets the lane's position. :class:`Qwen38MTPLaneChain` is the lane's B=1 chain: the
``Qwen38TracedChain`` pass-loop methods (``mtp_enter`` / ``mtp_step`` / ``mtp_leave``) bound to the lane's state and
MTP bundle, plus the host-sampled half pass (:meth:`Qwen38MTPLaneChain.half_begin` /
:meth:`Qwen38MTPLaneChain.half_complete`: a split pass whose decision is the token vLLM's host sampler chose).

The lanes run one after another (a lane step is the active lanes' B=1 passes); the shared verify head, which batches
the lanes' verify rows through one MoE / LM-head pass, is a later step (the design note).
"""

from __future__ import annotations

import contextlib
import gc
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

import ttnn
from models.demos.blackhole.qwen38_flash_next.tools import resident_decode
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
    MTP_BOOTSTRAP_DRAFT_TOKEN,
    Qwen38ChainMTP,
    Qwen38ChatChainError,
    Qwen38TracedChain,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid as hybrid_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn import segments as segments_module
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.lanes import Qwen38LaneLayout

MAX_MTP_LANES = 4  # D7: B=2 first, up to 4


class Qwen38ChainMTPLanesError(RuntimeError):
    pass


def lane_trace_reserve_bytes_per_device(forms: Sequence[str], tp_size: int | None = None) -> int:
    """One lane's MTP pass-loop traces per device: the forms' bodies (the 1-row decode's MTP rows are the chain's)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    table = hybrid_module.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[TP_SIZE if tp_size is None else tp_size]
    return sum(table[form] for form in forms)


def lane_paged_view(paged_chain: Any, mesh_device: Any) -> Any:
    """A lane's view of the chain's paged QSA caches (M4 W20 on the pool): the same pools (the very dict: a module bound
    later binds once for everyone) read through the lane's own page table (``Qwen38QSAPageTable``, a fixed-address
    trace input holding the lane's request's block ids in every row, as the B=1 chain's table does), so the lane's B=1
    forms (fused / split verify, commit, draft) run unchanged on the pools."""

    table = qsa_paged.Qwen38QSAPageTable.allocate(mesh_device, paged_chain.paging)
    return qsa_paged.Qwen38QSAPagedChain(paged_chain.paging, table, paged_chain.pools)


def check_lane_blocks(
    lane: int, held: Sequence[int], block_ids: Sequence[int], position: int, rows: int, page_size: int
) -> tuple[int, ...]:
    """A paged lane's next table ``block_ids`` against the one it ``held``, before a pass writing logical rows
    ``[position, position + rows)``: the blocks holding rows below ``position`` must not move and the ids must hold
    the written rows. Returns the ids."""

    ids, held = tuple(int(b) for b in block_ids), tuple(int(b) for b in held)
    position, rows = int(position), int(rows)
    common = min(len(held), len(ids), -(-position // page_size))
    if ids[:common] != held[:common]:
        raise Qwen38ChainMTPLanesError(f"lane {lane}'s blocks moved: {list(held[:common])} -> {list(ids[:common])}")
    if len(ids) * page_size < position + rows:
        raise Qwen38ChainMTPLanesError(
            f"lane {lane}: {len(ids)} blocks of {page_size} do not hold rows [{position}, {position + rows})"
        )
    return ids


@contextlib.contextmanager
def paged_view_of(model: Any, view: Any):
    """``model.paged_chain`` is ``view`` inside (the B=1 MTP allocations and bodies read the table they bind and derive
    from it); restored after. ``view`` None (flat lanes): unchanged."""

    if view is None:
        yield
        return
    saved = model.paged_chain
    model.paged_chain = view
    try:
        yield
    finally:
        model.paged_chain = saved


def alignment_lane_layout(alignment_generic, allocated_context: int) -> Qwen38LaneLayout:
    """The MTP alignment layer's QSA generic state as a 1-lane layout (``qwen38_lanes_session``'s form); a paged state
    (its caches are the pools) names the fixed-size families only, as ``model.generic_lane_layout`` does."""

    attention = alignment_generic.attention
    flat = getattr(attention, "paged", None) is None
    return Qwen38LaneLayout(
        lanes=1,
        allocated_context=allocated_context,
        kv=(attention.packed_kv_cache,) if flat else (),
        compressed=(attention.compressed_index_cache,) if flat else (),
        staging=(attention.kv_staging,),
        ring=(attention.raw_key_ring,),
        recurrent=(),
        conv=(),
        ple=(),
    )


@dataclass
class Qwen38MTPLane:
    """One lane's device resources: the generic state, the MTP bundle (``Qwen38ChainMTP``: verify / draft states,
    traces, outputs, the live pass loop and its counters), the copy pairs of the import, and its chain view."""

    index: int
    state: Any
    mtp: Qwen38ChainMTP
    copies: list[tuple[Any, Any]] = field(default_factory=list)  # (chain tensor, lane tensor)
    chain: "Qwen38MTPLaneChain | None" = None
    view: Any = None  # paged: the lane's view of the chain's pools (``lane_paged_view``), None for flat caches
    capture_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Qwen38MTPHalfPass:
    """A host-sampled half pass: the split head ran on ``[token, sentinel ...]`` at ``position``; the tail waits for
    the token vLLM's host sampler chooses from ``logits``."""

    position: int
    token: int
    logits: torch.Tensor  # fp32 [VOCAB]: the head's row 0, gathered eagerly


def _in_lane_view(method: Callable[..., Any]) -> Callable[..., Any]:
    """``method`` run with the model's paged view set to the lane's (paged lanes; flat: as is)."""

    def wrapped(self, *args: Any, **kwargs: Any) -> Any:
        with paged_view_of(self.model, self.lane.view):
            return method(self, *args, **kwargs)

    wrapped.__name__ = getattr(method, "__name__", "wrapped")
    wrapped.__doc__ = getattr(method, "__doc__", None)
    return wrapped


class Qwen38MTPLaneChain:
    """Lane ``lane``'s B=1 MTP chain: the attributes the ``Qwen38TracedChain`` pass-loop methods read (``mesh``,
    ``built_target``, ``state``, ``mtp``, ``sampling``), those methods bound to them, and the half pass. On the paged
    pool every pass-loop entry runs with the lane's view of the pools as the model's (``paged_view_of``)."""

    mtp_enter = _in_lane_view(Qwen38TracedChain.mtp_enter)
    mtp_step = _in_lane_view(Qwen38TracedChain.mtp_step)
    mtp_leave = _in_lane_view(Qwen38TracedChain.mtp_leave)
    mtp_pass_fits = Qwen38TracedChain.mtp_pass_fits
    mtp_read_full_logits_rows = Qwen38TracedChain.mtp_read_full_logits_rows
    _replay = Qwen38TracedChain._replay
    _enqueue = Qwen38TracedChain._enqueue

    def __init__(self, parent: Any, lane: Qwen38MTPLane) -> None:
        self.parent = parent
        self.lane = lane
        self.mesh = parent.mesh
        self.built_target = parent.built_target
        self.state = lane.state
        self.mtp = lane.mtp
        self.sampling = parent.sampling
        self.half: Qwen38MTPHalfPass | None = None

    def loop_guard(self):
        return self.parent.loop_guard()

    def write_token_row(self, token_id: int) -> None:
        """A lane has no 1-row token row (it decodes in verify mode only): nothing to write."""

    @property
    def model(self) -> Any:
        return self.built_target.model

    @_in_lane_view
    def mtp_restart(self, tokens: Sequence[int]) -> Any:
        """A pass on host-written ``tokens`` in verify mode after a whole commit: the commit trace, the tokens and
        their PLE rows written (the bootstrap's writes), then the pass as ``Qwen38TTNNMTPChain.step`` runs it."""

        loop, mtp = self.mtp.chain, self.mtp
        if loop is None or not loop.records:
            raise Qwen38ChatChainError("a restart pass needs a pass loop with a completed pass")
        loop._require_room()
        tokens = [int(token) for token in tokens]
        segments: dict[str, int] = {}
        loop._early_rows = None
        loop._timed(segments, "commit_enqueue", lambda: loop.enqueue(loop.traces.commit))
        loop._timed(segments, "host_inputs", lambda: mtp_v2.write_verify_inputs(self.model, mtp.verify, tokens))
        return mtp.record(loop._finish_pass(tokens, segments))

    # -- the host-sampled half pass ------------------------------------------------------------------------------

    @_in_lane_view
    def half_begin(
        self,
        token: int,
        position: int,
        ple_context: Any,
        *,
        decide: Callable[..., Any] | None = None,
        sampled: bool = False,
    ) -> Qwen38MTPHalfPass:
        """Row 0 = ``token`` at ``position`` through the split head; returns its full-vocabulary logits (row 0).

        From the 1-row mode (no pass loop) the eager seed comes first and the pass loop is created as ``mtp_enter``
        creates it (``decide`` / ``sampled`` pick its form for the device passes that may follow); in verify mode
        the previous pass's commit trace runs first (the previous pass committed whole: the caller settles a
        partial commit before). The drafts are the zero-embedding sentinel, so no draft row is verified."""

        mtp, model = self.mtp, self.model
        if self.half is not None:
            raise Qwen38ChatChainError("a half pass is already pending")
        if mtp.split_traces is None or mtp.head_output is None:
            raise Qwen38ChatChainError("the host-sampled half pass needs the split verify traces (mtp_sampled)")
        if mtp.chain is None:
            self._open_loop(position, ple_context, decide=decide, sampled=sampled)
        loop = mtp.chain
        if loop.position != position:
            raise Qwen38ChatChainError(f"half pass at {position}, the lane's pass loop is at {loop.position}")
        if loop.records:
            self._replay(mtp.split_traces.commit)
        # placeholder drafts: host_verify_token_rows refuses -1 (the decision masks them: accepted 0)
        mtp_v2.write_verify_inputs(model, mtp.verify, [int(token)] + [MTP_BOOTSTRAP_DRAFT_TOKEN] * mtp.drafts)
        self._replay(mtp.split_traces.verify_head)
        rows = self.sampling.read_full_logits_rows(mtp.head_output.logits)
        self.half = Qwen38MTPHalfPass(position, int(token), rows[0].reshape(-1).to(torch.float32).clone())
        return self.half

    @_in_lane_view
    def half_complete(self, chosen: int) -> Any:
        """The pending half pass's tail with the host's token ``chosen`` (accepted 0, next token ``chosen``), the
        split draft and the pass row; the pass loop then holds a completed pass (P + 1, its next tokens assembled
        by the draft: ``[chosen, d_1' .. d_k']``). Returns the pass record."""

        half, mtp, model = self.half, self.mtp, self.model
        if half is None:
            raise Qwen38ChatChainError("no half pass is pending")
        loop = mtp.chain
        chosen = int(chosen)
        segments: dict[str, int] = {}
        decision = mtp_v2.Qwen38TTNNVerifyDecision(
            0, chosen, (chosen,) + (ZERO_EMBEDDING_TOKEN,) * mtp.drafts, {"host_sampled": True}
        )
        self.half = None
        mtp_v2.write_verify_decision(model, mtp.verify, decision)
        self._replay(mtp.split_traces.verify_tail)
        self._replay(mtp.split_traces.draft)
        readback, next_tokens = mtp_v2.read_pass_row(mtp.verify, mtp.draft)
        if (readback.accepted, readback.next_token) != (0, chosen):
            raise Qwen38ChatChainError(
                f"half pass row ({readback.accepted}, {readback.next_token}) is not the host's (0, {chosen})"
            )
        mtp_v2.commit_verify_host(mtp.verify, 0)
        tokens = (half.token,) + (MTP_BOOTSTRAP_DRAFT_TOKEN,) * mtp.drafts
        record = mtp_v2.Qwen38TTNNMTPPassRecord(
            index=len(loop.records),
            position=loop.position,
            tokens=tokens,
            accepted=0,
            committed=(chosen,),
            argmaxes=readback.argmaxes,
            next_token=chosen,
            first_draft=readback.first_draft,
            finished=False,
            segments_ns=segments,
            decision=decision,
            statistics=None,
            arithmetic=None,
            guard_deviations=None,
            candidate_rows=None,
        )
        loop.records.append(record)
        loop.position += 1
        loop.next_token, loop.first_draft = chosen, readback.first_draft
        loop.next_tokens = tuple(int(value) for value in next_tokens)
        loop._early_rows = None
        return mtp.record(record)

    def _open_loop(self, position: int, ple_context: Any, *, decide: Callable[..., Any] | None, sampled: bool):
        """``mtp_enter`` without its bootstrap pass: the eager seed and the pass loop of the lane's form."""

        mtp, model = self.mtp, self.model
        actual = self.state.position.read()
        if actual != position:
            raise Qwen38ChatChainError(f"lane position {actual}, the half pass says {position}")
        mtp_v2.enter_verify_mode(model, self.state, mtp.verify, position=position, ple_context=ple_context)
        if decide is not None or sampled:
            traces, verify_output, head_output = mtp.split_traces, mtp.split_verify_output, mtp.head_output
            decision = decide if decide is not None else mtp_v2.decide_greedy
        else:
            traces, verify_output, head_output, decision = mtp.traces, mtp.verify_output, None, mtp_v2.decide_greedy
        early_reader = None
        if mtp.ple_early and head_output is None:
            early_reader = mtp_v2.Qwen38TTNNEarlyRowsReader(self.mesh, verify_output.readback, cq_id=1, main_cq_id=0)
        mtp.chain = mtp_v2.Qwen38TTNNMTPChain(
            model,
            mtp.verify,
            mtp.draft,
            traces,
            verify_output,
            replay=self._replay,
            position=position,
            enqueue=self._enqueue,
            head_output=head_output,
            decide=decision,
            early_reader=early_reader,
        )


class Qwen38ChainMTPLanes:
    """The chain open's ``lanes`` extension for B MTP lanes (module docstring)."""

    def __init__(self, lanes: int, *, clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes <= MAX_MTP_LANES:
            raise ValueError(f"the chain's MTP lanes take 1..{MAX_MTP_LANES} lanes (D7), got {lanes!r}")
        self.lanes = lanes
        self.clock_ns = clock_ns
        self.chain = None
        self.mesh = None
        self.model = None
        self.items: list[Qwen38MTPLane] = []
        self.forms: tuple[str, ...] = ()
        self.dram: dict[str, Any] = {}
        self.timing: dict[str, float] = {}
        self.trace_dram_bytes_per_bank: int | None = None
        self.paged = False

    # ------------------------------------------------------------------ the chain open's hooks

    def _require_mtp(self, chain) -> Qwen38ChainMTP:
        mtp = getattr(chain, "mtp", None)
        if mtp is None:
            raise Qwen38ChainMTPLanesError("the MTP lanes need a chain opened with mtp (its MTP layer and prefill)")
        if mtp.eager_bodies is not None:
            raise Qwen38ChainMTPLanesError("the MTP lanes need the traced (segmented) MTP chain, not the eager bodies")
        if mtp.device_accept:
            raise Qwen38ChainMTPLanesError("the MTP lanes capture the fused and split forms only (no device accept)")
        return mtp

    def trace_reserve_bytes_per_device(self) -> int:
        return self.lanes * lane_trace_reserve_bytes_per_device(self.forms or ("fused", "split"))

    def allocate(self, chain) -> None:
        started = self.clock_ns()
        mtp = self._require_mtp(chain)
        self.chain = chain
        self.mesh = mesh = chain.mesh
        self.model = model = chain.built_target.model
        # Paged (QWEN38_QSA_PAGED): each lane's QSA caches are the chain's pools through the lane's own page table (its
        # view, ``lane_paged_view``); the lane allocates only the fixed-size state (staging, rings, GDN, PLE) and its
        # verify / draft states. Flat: each lane owns full-context caches (stage 1).
        paged = getattr(model, "paged_chain", None)
        self.paged = paged is not None
        self.forms = ("fused", "split") if mtp.sampled else ("fused",)
        before = _dram_allocated_per_bank(mesh)
        chain_pairs = self._layout_tensors(chain.state, mtp)
        candidates = chain.sampling.constants if mtp.sampled else None
        for index in range(self.lanes):
            view = lane_paged_view(paged, mesh) if paged is not None else None
            with paged_view_of(model, view):
                state = model.allocate_generic_state()
                verify = mtp_v2.allocate_verify_state(
                    model,
                    state,
                    drafts=mtp.drafts,
                    mtp_components=mtp.components,
                    gdn_step_anchor_layers=sorted(mtp.verify.gdn_step_anchor_layers),
                    candidates_constants=candidates,
                )
                draft = mtp_v2.allocate_draft_state(model, verify)
            bundle = Qwen38ChainMTP(
                drafts=mtp.drafts,
                anchor=mtp.anchor,
                components=mtp.components,
                verify=verify,
                draft=draft,
                step_inputs=mtp.step_inputs,  # the chain's (the 1-row decode's MTP row): never read by a lane
                chunk_extension=None,
                sampled=mtp.sampled,
                ple_early=mtp.ple_early,
            )
            lane = Qwen38MTPLane(index=index, state=state, mtp=bundle, view=view)
            lane_tensors = self._layout_tensors(state, bundle)
            if len(lane_tensors) != len(chain_pairs):
                raise Qwen38ChainMTPLanesError(f"lane {index} holds {len(lane_tensors)} tensors, the chain {len(chain_pairs)}")
            lane.copies = list(zip(chain_pairs, lane_tensors))
            lane.chain = Qwen38MTPLaneChain(chain, lane)
            self.items.append(lane)
        ttnn.synchronize_device(mesh)
        self.dram["lanes_allocated_bytes_per_bank"] = _dram_allocated_per_bank(mesh) - before
        self.dram["lane_image_bytes_per_device"] = model.generic_lane_layout(chain.state).image_bytes_per_device()
        self.dram["paged"] = self.paged
        self.timing["allocate_s"] = (self.clock_ns() - started) / 1e9

    def _layout_tensors(self, state, bundle: Qwen38ChainMTP) -> list[Any]:
        """Every tensor the import copies, in a fixed order: the generic state's (the lane-state helper's 1-lane
        layout), then the alignment layer's QSA state."""

        model = self.model
        layout = model.generic_lane_layout(state)
        alignment = alignment_lane_layout(bundle.alignment.generic_state, model.allocated_context)
        return [*layout.tensors(), *alignment.tensors()]

    def warm(self, chain) -> None:
        """One import into every lane (misses allowed): the device copies compile here; the lanes are left at P 0."""

        started = self.clock_ns()
        for lane in self.items:
            # The host-routed MoE form's persistent buffers (allocated on first use: the chain's own verify state gets
            # them in its eager MTP warm; a lane runs no eager pass). Every verify layer's (which layers are host-routed
            # is the placement's choice; the buffers are a few KB): here, before any trace is captured, so no live
            # buffer is allocated after a capture (verify_before_replay) or inside one.
            for layer in lane.mtp.verify.layers:
                if layer.moe is not None:
                    layer.moe.prepare_host_routed()
            self._copy_into(lane, position=0)
        if self.paged:
            # the pools' block copy (vLLM's prefix rebind, the bench's forks) compiles here (W14b): a zero fill of the
            # null block, which nothing reads as data
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

            self.model.paged_chain.copy_blocks([(qsa_pages.ZERO_SOURCE, qsa_paged.NULL_BLOCK)])
        ttnn.synchronize_device(self.mesh)
        self.timing["warm_s"] = (self.clock_ns() - started) / 1e9

    def capture(self, chain, recorder, resident_owner) -> None:
        started = self.clock_ns()
        before = _dram_allocated_per_bank(self.mesh)
        for lane in self.items:
            with paged_view_of(self.model, lane.view):
                self._capture_lane(chain, lane, recorder, resident_owner)
        ttnn.synchronize_device(self.mesh)
        self.trace_dram_bytes_per_bank = _dram_allocated_per_bank(self.mesh) - before
        self.timing["capture_s"] = (self.clock_ns() - started) / 1e9

    def _capture_lane(self, chain, lane: Qwen38MTPLane, recorder, resident_owner) -> None:
        """The chain's ``capture_segmented_mtp`` (fused and split forms) on the lane's buffers."""

        model, state, target = self.model, lane.state, lane.mtp
        verify, draft_state = target.verify, target.draft
        replayer = chain.segment_replayer
        for tensor in (verify.token_row, verify.draft_lanes, verify.ple_rows.embedding_rows, verify.accepted):
            acknowledge_corruptible(tensor)
        acknowledge_corruptible(draft_state.pass_row)
        acknowledge_corruptible(state.position.scalar)
        if verify.split is not None:
            for tensor in (*verify.split.host_written(), *verify.split.device_written()):
                acknowledge_corruptible(tensor)

        def guard(label: str):
            return resident_decode.forbid_trace_body_host_io_and_sync(
                phase=f"mtp lane {lane.index} k={target.drafts} {label}"
            )

        def captured(name: str, capture: Callable[[], tuple[Any, Any]]) -> tuple[Any, Any]:
            begun = self.clock_ns()
            with resident_owner.segmented(recorder):
                trace, output = capture()
            lane.capture_ms[name] = (self.clock_ns() - begun) / 1e6
            for cut in trace.cuts:
                if cut.readback is not None:
                    acknowledge_corruptible(cut.readback)
            return segments_module.Qwen38SegmentedReplay(trace, replayer), output

        common = dict(guard=guard, cq_id=0, recorder=recorder)
        verify_first, verify_output = captured(
            "verify_first", lambda: mtp_v2.capture_verify(model, verify, state, catch_up=False, **common)
        )
        commit, _ = captured("commit", lambda: (mtp_v2.capture_commit(model, verify, state, **common), None))
        draft, _ = captured(
            "draft",
            lambda: (mtp_v2.capture_draft(model, verify, draft_state, state, verify_output, **common), None),
        )
        target.traces = mtp_v2.Qwen38TTNNMTPTraces(verify_first=verify_first, draft=draft, commit=commit)
        target.verify_output = verify_output
        acknowledge_corruptible(verify_output.readback)
        if target.sampled:
            verify_head, head_output = captured(
                "verify_head", lambda: mtp_v2.capture_verify_head(model, verify, state, catch_up=False, **common)
            )
            verify_tail, split_output = captured(
                "verify_tail",
                lambda: mtp_v2.capture_verify_tail(model, verify, state, head_output, catch_up=False, **common),
            )
            split_draft, _ = captured(
                "split_draft",
                lambda: (mtp_v2.capture_draft(model, verify, draft_state, state, split_output, **common), None),
            )
            target.split_traces = mtp_v2.Qwen38TTNNMTPTraces(
                verify_first=None, draft=split_draft, commit=commit, verify_head=verify_head, verify_tail=verify_tail
            )
            target.split_verify_output, target.head_output = split_output, head_output
            for tensor in (split_output.readback, head_output.readback, head_output.roots, head_output.logits.tensor):
                acknowledge_corruptible(tensor)

    def trace_ids(self) -> list[int]:
        ids: list[int] = []
        for lane in self.items:
            for trace_id in lane.mtp.captured_trace_ids():
                if trace_id not in ids:
                    ids.append(trace_id)
        return ids

    def close(self) -> None:
        mesh = self.mesh
        if mesh is None:
            return
        ttnn.synchronize_device(mesh)
        model = self.model
        for lane in self.items:
            target = lane.mtp
            target.chain = None
            for handle in target.segmented_handles():
                handle.trace.release(mesh)
            target.traces = target.split_traces = None
            for name in ("verify_output", "split_verify_output", "head_output"):
                output = getattr(target, name)
                if output is not None and getattr(output, "active", True):
                    output.release_tensors()
                setattr(target, name, None)
            with paged_view_of(model, lane.view):
                mtp_v2.release_draft_state(model, target.verify, target.draft)
                mtp_v2.release_verify_state(model, target.verify)
                model.release_generic_state(lane.state)
            if lane.view is not None:
                lane.view.page_table.deallocate()  # the lane's table only: the pools are the chain's
                lane.view = None
        self.items = []
        gc.collect()
        ttnn.synchronize_device(mesh)

    # ------------------------------------------------------------------ the runtime

    def lane(self, index: int) -> Qwen38MTPLane:
        if not 0 <= index < len(self.items):
            raise Qwen38ChainMTPLanesError(f"lane {index} outside the {len(self.items)} MTP lanes")
        return self.items[index]

    def _copy_into(self, lane: Qwen38MTPLane, *, position: int) -> None:
        for source, target in lane.copies:
            landed = ttnn.copy(source, target)
            if landed is not None and _tensor_key(landed) != _tensor_key(target):
                raise Qwen38ChainMTPLanesError(f"lane {lane.index} import copy did not land in its buffer")
        lane.state.position.reset(int(position), 0)

    def import_from_chain(
        self, index: int, position: int, block_ids: Sequence[int] | None = None
    ) -> dict[str, float]:
        """The chain's generic state and its alignment layer's (after a prefill: 1-row mode at ``position``) into
        lane ``index``, which must hold no live pass loop. Synchronizes.

        Paged: ``block_ids`` (default the chain's table: the blocks the prefill wrote) become the lane's table (no KV
        moves); the copies are the fixed-size families only."""

        lane = self.lane(index)
        if lane.mtp.chain is not None or lane.chain.half is not None:
            raise Qwen38ChainMTPLanesError(f"lane {index} still holds a pass loop: release it first")
        chain_position = self.chain.state.position.read()
        if chain_position != position:
            raise Qwen38ChainMTPLanesError(f"the chain is at {chain_position}, the import says {position}")
        started = self.clock_ns()
        timing: dict[str, float] = {}
        if lane.view is not None:
            if block_ids is None:
                block_ids = self.model.paged_chain.page_table.block_ids
            ids = tuple(int(b) for b in block_ids)
            if len(ids) * lane.view.paging.page_size < position + 1:
                raise Qwen38ChainMTPLanesError(f"lane {index}: {len(ids)} blocks do not hold position {position}")
            lane.view.write(ids)
            timing["table_ms"] = round((self.clock_ns() - started) / 1e6, 3)
        elif block_ids is not None:
            raise Qwen38ChainMTPLanesError("block ids for a flat lane")
        self._copy_into(lane, position=position)
        ttnn.synchronize_device(self.mesh)
        timing["copy_ms"] = round((self.clock_ns() - started) / 1e6, 3)
        return timing

    def lane_blocks(self, index: int) -> tuple[int, ...]:
        """Paged: lane ``index``'s block ids (its table's host mirror); () for flat lanes."""

        lane = self.lane(index)
        return () if lane.view is None else tuple(lane.view.page_table.block_ids)

    def sync_blocks(self, index: int, block_ids: Sequence[int], position: int, rows: int) -> bool:
        """Paged: lane ``index``'s table from the request's current block ids (vLLM's table grows as the request
        decodes) before a pass that writes logical rows ``[position, position + rows)``; the blocks holding rows below
        ``position`` must not move. Returns whether the table was uploaded."""

        lane = self.lane(index)
        if lane.view is None:
            return False
        table = lane.view.page_table
        ids = check_lane_blocks(index, table.block_ids, block_ids, position, rows, table.paging.page_size)
        return lane.view.write(ids)

    def release(self, index: int) -> None:
        """Lane ``index``'s pass loop dropped (nothing runs: the next import overwrites the state; its next seed
        rebuilds the verify buffers)."""

        lane = self.lane(index)
        lane.mtp.chain = None
        lane.mtp.step_written = False
        lane.chain.half = None
        if lane.view is not None:
            lane.view.write(())  # its blocks go back to their owner: nothing of the lane reads them


def _tensor_key(tensor) -> tuple[str, int]:
    return mtp_v2._tensor_key(tensor)


def _dram_allocated_per_bank(mesh) -> int:
    return int(ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)
