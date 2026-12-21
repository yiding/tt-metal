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
MTP bundle, plus the host-decided half pass (:meth:`Qwen38MTPLaneChain.half_begin` /
:meth:`Qwen38MTPLaneChain.half_complete`: a split pass whose decision vLLM makes: the token its host sampler chose on
the placeholder drafts, or, M4 W35, its accept walk's verdict on the lane's offered drafts in a ``logits`` verify).
:meth:`Qwen38ChainMTPLanes.run_batch_head` / :meth:`Qwen38ChainMTPLanes.complete_batch` are the same split over a
batch pass.

The lanes run one after another (a lane step is the active lanes' B=1 passes); the shared verify head, which batches
the lanes' verify rows through one MoE / LM-head pass, is a later step (the design note).

**Batch families** (``2026-12-09 - q4a3b dynamic batch policy``, Design A; ``QWEN38_LANES_SUBSET_FAMILIES``, default
on, B >= 3 only): beside the batch over every lane, one batch (state, traces, head roots) per lane subset of size 2 ..
B - 1, so a batch pass replays the family of exactly its live lanes instead of parking the other lanes as riders on the
null block (a rider costs a live lane's per-lane work). A lane pass is bitwise its B=1 pass in any family (each
family's warm checks it). The families are allocated after the expert placement, in the spare it leaves, and refused
(logged; the riders' all-lane batch serves) when they would take the spare below ``FAMILY_MIN_SPARE_BYTES``. The one
state a batch pass leaves for the next is a lane's sampled drafts' q rows in its batch's wide row (D26 q source B,
read by the next device-decided pass): before a pass in another family, or a lane's own B=1 pass (its accept program
reads the all-lane batch's wide row), the rows are moved there (:meth:`Qwen38ChainMTPLanes._move_q_rows`, exact).
"""

from __future__ import annotations

import json
import logging
import os
import contextlib
import gc
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import combinations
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
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as spec_accept_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn import early_pass
from models.demos.blackhole.qwen38_flash_next.ttnn import segments as segments_module
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.lanes import Qwen38LaneLayout

MAX_MTP_LANES = 4  # D7: B=2 first, up to 4
# Stage 2 (``ttnn/mtp_batch``): the lanes' passes batched into one pass when every lane takes one (stage 1's lanes one
# after another serve when the batch warm fails, or with ``batch=False``). A lone lane's passes stay its B=1 traces.
logger = logging.getLogger("qwen38.mtp_lanes")

# Stage 2's trace reserve per lane as fractions of the B=1 table's forms: the lane's own traces, its share of the batch's
LANE_TRACE_RESERVE_SHARE = (13, 20)  # 0.65: TP2 67.6 MiB per lane (measured 59.6)
BATCH_TRACE_RESERVE_SHARE = (1, 2)  # 0.5: TP2 52 MiB per lane (measured 45.2 at B=2)
LANES_TRACE_RESERVE_ENV = "QWEN38_MTP_LANES_TRACE_RESERVE_MIB"  # override of the lanes' trace reserve (experiments)
# D15: the lanes' split heads' roots (the tail's input) live in buffers allocated before any capture. Allocated inside
# the head's capture they would share addresses with intermediates of traces captured earlier (another lane's, the
# chain's), so a replay of one of those between a head and its tail would overwrite the tail's roots (another lane's
# head in a logits verify that ran its heads first: the MTP layer's rows and the next drafts would come out of
# overwritten roots).
# SL1 F1 (``2026-12-11 - lanes switch traces and single-lane early pass``): each lane captures U18's mode switches
# (seed / store per ring residue, on the lane's buffers), so a lane's pass loop enters and leaves by replaying them
# instead of the eager ``enter_verify_mode`` / ``leave_verify_mode`` (bitwise: the same programs on the same buffers).
# Unset: on at TP2 (QWEN38_EARLY_NEXT_PASS's style).
# The lanes' trace reserve is unchanged: it is ~1.75x the measured lane traces, and the switches add ~1.5 MB per bank
# per lane.
LANE_SWITCH_TRACES_ENV = "QWEN38_LANE_SWITCH_TRACES"


def lane_switch_traces_from_env(environ: Any = os.environ, *, tp: int | None = None) -> bool:
    """``QWEN38_LANE_SWITCH_TRACES``: unset = on at TP2 only; ``1`` on, ``0`` off."""

    return early_pass.tp_default_flag_from_env(LANE_SWITCH_TRACES_ENV, environ, tp=tp)


class Qwen38ChainMTPLanesError(RuntimeError):
    pass


# Design A (lab note 2026-12-09 - q4a3b dynamic batch policy): a batch family per live lane subset (module docstring)
SUBSET_FAMILIES_ENV = "QWEN38_LANES_SUBSET_FAMILIES"  # 1 (default): the families at B >= 3; 0: the riders' batch only
# The families' trace estimate per lane slot per device (a family of s lanes: s slots); measured at q4a3b TP2 B=4:
# the all-lane batch's traces 6.68 MB per bank, 13.35 MB per device per lane
FAMILY_TRACE_MIB_PER_LANE_ENV = "QWEN38_LANES_FAMILY_TRACE_MIB_PER_LANE"
FAMILY_TRACE_BYTES_PER_LANE = 16 << 20
FAMILY_MIN_SPARE_BYTES = 500_000_000  # the families never take the spare (beyond the workspace) below this (Q6's bar)


def subset_families_from_env(default: bool = True) -> bool:
    value = os.environ.get(SUBSET_FAMILIES_ENV)
    if value is None or value == "":
        return default
    if value not in ("0", "1"):
        raise ValueError(f"{SUBSET_FAMILIES_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


# SU3 (lab note 2026-12-10 - vllm startup su3): the families' B=1 references. "1" (default): every member lane is reset
# to one canonical state before each family's warm (imported at P 0, its own block 1 + lane zero-filled, its verify
# state seeded from the imported state) and its B=1 references are computed once on that state and reused by every
# family it is in; "check": the same, and each family also recomputes its members' references and requires them
# bitwise equal to the reused ones (a check knob, ~9 s more); "0": each family recomputes its references on the
# lanes as the earlier warms left them (no reset; before SU3). Flat lanes always take "0".
FAMILY_B1_ENV = "QWEN38_LANES_FAMILY_B1"
FAMILY_B1_MODES = {"1": "reuse", "check": "check", "0": "recompute"}


def family_b1_from_env() -> str:
    value = os.environ.get(FAMILY_B1_ENV, "")
    if value == "":
        return "reuse"
    if value not in FAMILY_B1_MODES:
        raise ValueError(f"{FAMILY_B1_ENV} must be one of {sorted(FAMILY_B1_MODES)}, got {value!r}")
    return FAMILY_B1_MODES[value]


def family_trace_bytes_per_lane() -> int:
    value = os.environ.get(FAMILY_TRACE_MIB_PER_LANE_ENV, "")
    return int(value) << 20 if value else FAMILY_TRACE_BYTES_PER_LANE


def family_keys(lanes: int) -> list[tuple[int, ...]]:
    """The subset families of ``lanes`` lanes: every lane subset of size 2 .. lanes - 1 (the all-lane batch is the
    batch itself), in size then lexicographic order."""

    return [key for size in range(2, lanes) for key in combinations(range(lanes), size)]


@dataclass
class Qwen38MTPBatchFamily:
    """One subset family: its lanes (ascending lane indices; lane ``lanes[u]`` takes the batch's rows of lane u), its
    batch state, traces and head roots, and its measurements."""

    lanes: tuple[int, ...]
    batch: Any
    traces: Any = None
    head_roots: Any = None
    capture_ms: dict[str, float] = field(default_factory=dict)
    warm: dict[str, Any] | None = None
    state_bytes_per_bank: int = 0
    trace_bytes_per_bank: int = 0


def lane_trace_reserve_bytes_per_device(forms: Sequence[str], tp_size: int | None = None) -> int:
    """One lane's MTP pass-loop traces per device: the forms' bodies (the 1-row decode's MTP rows are the chain's)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    table = hybrid_module.MTP_TRACE_RESERVE_BYTES_PER_DEVICE[TP_SIZE if tp_size is None else tp_size]
    return sum(table[form] for form in forms)


def batch_draws_sampled(policies: Sequence[Any]) -> bool:
    """D39: whether a batch pass replays the sampled-draft twins (the drafter-only LM head): every live lane's next
    drafts are sampled draws (``mtp_v2.draws_sampled`` of its plan's or decision's draft policy). A greedy lane (the
    fused form, or a split lane with argmax drafts: logprobs, greedy parameters) keeps the verify head for the whole
    batch, so its drafts are the ones its B=1 passes would draw."""

    policies = list(policies)
    return bool(policies) and all(mtp_v2.draws_sampled(policy) for policy in policies)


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
    owned: bool = False  # a request was imported and not released (a batch pass never rides an owned lane along)
    head_roots: Any = None  # D15: the split head's roots buffer, allocated before any capture (sampled)
    # Design A: the batch (lane tuple; the all-lane batch's is every lane) whose wide row holds the lane's last batch
    # drafts' q rows (D26 q source B), None when its last drafts were not a batch pass's
    qb_home: tuple[int, ...] | None = None


@dataclass
class Qwen38MTPHalfPass:
    """A host-decided half pass: the split head ran on ``tokens`` = ``[token, d_1 .. d_k]`` at ``position`` (a
    host-sampled step: the placeholder drafts; a ``logits`` verify (W35): the lane's offered drafts); the tail waits
    for vLLM's decision, read from ``rows``: how many drafts it accepted and the token after them."""

    position: int
    token: int
    logits: torch.Tensor  # fp32 [VOCAB]: the head's row 0, gathered eagerly
    tokens: tuple[int, ...] = ()  # the verify block the head ran on
    rows: torch.Tensor | None = None  # fp32 [1 + k, VOCAB]: every verify row's logits (row j: after tokens[: j + 1])
    head: Any = None  # the head's readback (the device's greedy decision and argmax lanes)
    batch: bool = False  # the head ran in a batch pass: its tail runs with the batch's (``complete_batch``)

    @property
    def drafts(self) -> tuple[int, ...]:
        return tuple(self.tokens[1:])


def host_decision(half: Qwen38MTPHalfPass, accepted: int, chosen: int, rows: int) -> Any:
    """The split tail's decision for vLLM's verdict on ``half``: ``accepted`` drafts, then ``chosen``. When the verdict
    is the head's own greedy one (a greedy row, or a draw that landed on the argmax), the alignment tokens are the
    head's argmax lanes, as ``mtp_v2.decide_greedy`` writes them (the fused body's); else the host-sampled alignment
    ``[d_1 .. d_a, chosen, sentinel ...]`` (``qwen38_sampling.accept_pass``'s form)."""

    accepted, chosen = int(accepted), int(chosen)
    drafts = half.drafts
    if not 0 <= accepted <= len(drafts) or len(drafts) + 1 != rows:
        raise Qwen38ChatChainError(f"a decision of {accepted} accepted drafts on a {len(drafts)}-draft half pass")
    head = half.head
    if head is not None and (accepted, chosen) == (int(head.accepted), int(head.next_token)):
        alignment = tuple(int(value) for value in head.argmaxes)
        statistics = {"host_decided": True, "greedy_alignment": True}
    else:
        alignment = tuple(int(value) for value in drafts[:accepted]) + (chosen,)
        alignment += (ZERO_EMBEDDING_TOKEN,) * (rows - len(alignment))
        statistics = {"host_decided": True}
    return mtp_v2.Qwen38TTNNVerifyDecision(accepted, chosen, alignment, statistics)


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
    _mtp_step = _in_lane_view(Qwen38TracedChain.mtp_step)
    mtp_leave = _in_lane_view(Qwen38TracedChain.mtp_leave)
    # SL1 F2: the D42 early next pass of the lane's own B=1 pass (a single live lane, through the lane driver)
    mtp_prelaunch_refusal = _in_lane_view(Qwen38TracedChain.mtp_prelaunch_refusal)
    _mtp_prelaunch = _in_lane_view(Qwen38TracedChain.mtp_prelaunch)
    mtp_prelaunched = Qwen38TracedChain.mtp_prelaunched
    mtp_pass_fits = Qwen38TracedChain.mtp_pass_fits
    mtp_spec_device_accept = Qwen38TracedChain.mtp_spec_device_accept
    _replay = Qwen38TracedChain._replay
    _enqueue = Qwen38TracedChain._enqueue

    def _cache_pass_tail(self) -> Callable[[], None] | None:
        """M5 C6: the shared segment replayer's pass tail (the chain's)."""

        return Qwen38TracedChain._cache_pass_tail(self.parent)

    def __init__(self, parent: Any, lane: Qwen38MTPLane) -> None:
        self.parent = parent
        self.lane = lane
        self.mesh = parent.mesh
        self.built_target = parent.built_target
        self.state = lane.state
        self.mtp = lane.mtp
        self.sampling = parent.sampling
        self.half: Qwen38MTPHalfPass | None = None
        # A batch pass's decision reads this lane's verify rows of the batch head's logits (``Qwen38ChainMTPLanes``)
        self.full_logits_rows: Callable[[], torch.Tensor] | None = None
        self.owner: Any = None  # the lanes extension (Design A: the q rows' home before the lane's own pass)

    def _home_q_source(self) -> None:
        owner = self.owner
        if owner is not None:
            owner.home_q_source(self.lane.index)

    def mtp_step(self, *args: Any, **kwargs: Any) -> Any:
        """The lane's own B=1 pass (``Qwen38TracedChain.mtp_step`` in the lane's view); Design A: a q source B the
        lane's last batch pass left in a subset family's wide row moves to the all-lane batch's first, where the lane's
        accept program reads it."""

        self._home_q_source()
        return self._mtp_step(*args, **kwargs)

    def mtp_prelaunch(self) -> None:
        """SL1 F2: the lane's next B=1 pass's first part now (``Qwen38TracedChain.mtp_prelaunch`` in the lane's view),
        after the q source move :meth:`mtp_step` makes first (its resume then moves nothing)."""

        self._home_q_source()
        self._mtp_prelaunch()

    def mtp_read_full_logits_rows(self) -> torch.Tensor:
        if self.full_logits_rows is not None:
            return self.full_logits_rows()
        return Qwen38TracedChain.mtp_read_full_logits_rows(self)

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
        self._home_q_source()
        loop._require_room()
        tokens = [int(token) for token in tokens]
        segments: dict[str, int] = {}
        loop._early_rows = None
        loop.forget_proposal()  # D21: host-written drafts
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
        drafts: Sequence[int] | None = None,
        spec_planner: Any = None,
    ) -> Qwen38MTPHalfPass:
        """Row 0 = ``token`` at ``position`` through the split head; returns the half pass (every row's logits).

        From the 1-row mode (no pass loop) the eager seed comes first and the pass loop is created as ``mtp_enter``
        creates it (``decide`` / ``sampled`` pick its form for the device passes that may follow, ``spec_planner`` lets
        the device decide those as after ``mtp_enter``); in verify mode
        the previous pass's commit trace runs first (the previous pass committed whole: the caller settles a
        partial commit before). Without ``drafts`` the drafts are the placeholder token (no draft row is verified);
        with them (a ``logits`` verify, W35: the k drafts the lane's last pass assembled) the head verifies them and
        the decision may accept any prefix."""

        mtp, model = self.mtp, self.model
        if self.half is not None:
            raise Qwen38ChatChainError("a half pass is already pending")
        if mtp.split_traces is None or mtp.head_output is None:
            raise Qwen38ChatChainError("the host-sampled half pass needs the split verify traces (mtp_sampled)")
        if mtp.chain is None:
            self._open_loop(position, ple_context, decide=decide, sampled=sampled, spec_planner=spec_planner)
        loop = mtp.chain
        if loop.position != position:
            raise Qwen38ChatChainError(f"half pass at {position}, the lane's pass loop is at {loop.position}")
        if loop.records:
            self._replay(mtp.split_traces.commit)
        if drafts is None:
            # placeholder drafts: host_verify_token_rows refuses -1 (the decision masks them: accepted 0)
            drafts = [MTP_BOOTSTRAP_DRAFT_TOKEN] * mtp.drafts
        tokens = [int(token)] + [int(value) for value in drafts]
        if len(tokens) != mtp.drafts + 1:
            raise Qwen38ChatChainError(f"a half pass on {len(tokens) - 1} drafts, the lane drafts {mtp.drafts}")
        mtp_v2.write_verify_inputs(model, mtp.verify, tokens)
        self._replay(mtp.split_traces.verify_head)
        head = mtp_v2.read_verify_head(mtp.head_output, rows=mtp.verify.rows)
        rows = self.sampling.read_full_logits_rows(mtp.head_output.logits).to(torch.float32).clone()
        self.half = Qwen38MTPHalfPass(position, int(token), rows[0].reshape(-1).clone(), tuple(tokens), rows, head)
        if CLOBBER_CHECK:
            self._clobber_snapshot = _device_snapshot(mtp.head_output.roots)
        return self.half

    @_in_lane_view
    def half_complete(self, chosen: int, accepted: int = 0) -> Any:
        """The pending half pass's tail with vLLM's decision (``accepted`` drafts, then ``chosen``; a host-sampled
        step: accepted 0), the split draft and the pass row; the pass loop then holds a completed pass (P + a + 1, its
        next tokens assembled by the draft: ``[chosen, d_1' .. d_k']``). Returns the pass record."""

        half, mtp, model = self.half, self.mtp, self.model
        if half is None:
            raise Qwen38ChatChainError("no half pass is pending")
        if half.batch:
            raise Qwen38ChatChainError("a batch half pass completes with its batch (complete_batch)")
        loop = mtp.chain
        chosen, accepted = int(chosen), int(accepted)
        segments: dict[str, int] = {}
        decision = host_decision(half, accepted, chosen, mtp.verify.rows)
        self.half = None
        if CLOBBER_CHECK:
            _clobber_report(self.lane.index, half.position, self._clobber_snapshot, mtp.head_output.roots)
        mtp_v2.write_verify_decision(model, mtp.verify, decision)
        self._replay(mtp.split_traces.verify_tail)
        self._replay(mtp.split_traces.draft)
        readback, next_tokens = mtp_v2.read_pass_row(mtp.verify, mtp.draft)
        if (readback.accepted, readback.next_token) != (accepted, chosen):
            raise Qwen38ChatChainError(
                f"half pass row ({readback.accepted}, {readback.next_token}) is not the host's ({accepted}, {chosen})"
            )
        mtp_v2.commit_verify_host(mtp.verify, accepted)
        record = mtp_v2.Qwen38TTNNMTPPassRecord(
            index=len(loop.records),
            position=loop.position,
            tokens=half.tokens,
            accepted=accepted,
            committed=half.drafts[:accepted] + (chosen,),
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
        loop.position += accepted + 1
        loop.next_token, loop.first_draft = chosen, readback.first_draft
        loop.next_tokens = tuple(int(value) for value in next_tokens)
        loop.forget_proposal()  # D21: vLLM's verdict writes no draft policy: the next drafts are the argmaxes
        loop._early_rows = None
        return mtp.record(record)

    def _open_loop(
        self,
        position: int,
        ple_context: Any,
        *,
        decide: Callable[..., Any] | None,
        sampled: bool,
        spec_planner: Any = None,
    ) -> None:
        """``mtp_enter`` without its bootstrap pass: the eager seed and the pass loop of the lane's form."""

        mtp, model = self.mtp, self.model
        actual = self.state.position.read()
        if actual != position:
            raise Qwen38ChatChainError(f"lane position {actual}, the half pass says {position}")
        switches = mtp.switch_traces
        # SL1 F1: the lane's captured seed of P's ring residue (enqueued; the half pass's head follows on the same queue)
        seed = {} if switches is None else {"seed": lambda residue: self._enqueue(switches.seed[residue])}
        mtp_v2.enter_verify_mode(model, self.state, mtp.verify, position=position, ple_context=ple_context, **seed)
        mtp.chain = self._new_loop(position, decide=decide, sampled=sampled, spec_planner=spec_planner)

    def mtp_reform(self, *, decide: Callable[..., Any], spec_planner: Any = None) -> None:
        """SO1: the pass loop, opened in the greedy form by a half pass (vLLM's host sampler for the whole step, before
        the lane knew its request samples), goes on in the split form, decided by ``decide`` / ``spec_planner``. Nothing
        runs: the last pass, its uncommitted rows and the assembled drafts are on the device either way (a half pass
        writes them through the split traces whatever the loop's form), so only the host's loop object changes."""

        loop = self.mtp.chain
        if loop is None or not loop.records or self.half is not None or loop.prelaunched:
            raise Qwen38ChatChainError("a pass loop changes form after a completed pass only")
        new = self._new_loop(loop.position, decide=decide, sampled=True, spec_planner=spec_planner)
        for name in ("records", "next_token", "first_draft", "next_tokens", "finished", "q_source"):
            setattr(new, name, getattr(loop, name))
        self.mtp.chain = new

    def _new_loop(self, position: int, *, decide: Any, sampled: bool, spec_planner: Any = None) -> Any:
        """The lane's pass loop at ``position``: the split form for a request the host or the planner decides, else the
        fused greedy one."""

        mtp, model = self.mtp, self.model
        if decide is not None or sampled:
            traces, verify_output, head_output = mtp.split_traces, mtp.split_verify_output, mtp.head_output
            decision = decide if decide is not None else mtp_v2.decide_greedy
        else:
            traces, verify_output, head_output, decision = mtp.traces, mtp.verify_output, None, mtp_v2.decide_greedy
        early_reader = None
        if mtp.ple_early and head_output is None:
            early_reader = mtp_v2.Qwen38TTNNEarlyRowsReader(self.mesh, verify_output.readback, cq_id=1, main_cq_id=0)
        return mtp_v2.Qwen38TTNNMTPChain(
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
            spec_planner=spec_planner,
            pass_tail=self._cache_pass_tail(),
        )


class Qwen38ChainMTPLanes:
    """The chain open's ``lanes`` extension for B MTP lanes (module docstring)."""

    def __init__(
        self,
        lanes: int,
        *,
        batch: bool = True,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        switch_traces: bool | None = None,
    ) -> None:
        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes <= MAX_MTP_LANES:
            raise ValueError(f"the chain's MTP lanes take 1..{MAX_MTP_LANES} lanes (D7), got {lanes!r}")
        self.lanes = lanes
        # stage 2: the batched pass over every lane (``ttnn/mtp_batch``), beside the lanes' own B=1 traces
        self.batch_enabled = bool(batch) and lanes >= 2
        self.batch: mtp_batch.Qwen38TTNNMTPBatchState | None = None
        self.batch_traces: mtp_batch.Qwen38TTNNMTPBatchTraces | None = None
        self.batch_capture_ms: dict[str, float] = {}
        self.batch_passes = 0
        self.batch_sampled_head_passes = 0  # D39: batch passes that replayed the sampled-draft twins
        self.pending_batch: dict[str, Any] | None = None  # W35: a batch head awaiting vLLM's decisions
        self.prelaunched_batch: dict[str, Any] | None = None  # D42: a batch pass launched up to its first cut
        # SL1 F1: each lane's captured mode switches (``QWEN38_LANE_SWITCH_TRACES``)
        self.switch_traces = lane_switch_traces_from_env() if switch_traces is None else bool(switch_traces)
        self.batch_head_roots: Any = None  # D15: the batch head's roots buffer (sampled)
        # Design A: the subset families (B >= 3 only: at B = 2 the all-lane batch is every subset)
        self.subset_families = self.batch_enabled and lanes >= 3 and subset_families_from_env()
        self.families: dict[tuple[int, ...], Qwen38MTPBatchFamily] = {}
        self.family_passes: Counter = Counter()  # batch passes per lane tuple (the all-lane batch's too)
        self.family_report: dict[str, Any] = {}
        self.q_moves = 0  # Design A: q source B rows moved between batches' wide rows
        self._head_family: Qwen38MTPBatchFamily | None = None  # the batch of the last batch head (logits verify)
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
        # D39: whether the split captures add the sampled-draft twins (the chain open sets it before the placement)
        self.sampled_head = False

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
        override = os.environ.get(LANES_TRACE_RESERVE_ENV, "")
        if override:  # an experiment's knob: the lanes' whole trace reserve in MiB
            return int(override) << 20
        per_lane = lane_trace_reserve_bytes_per_device(self.forms or ("fused", "split"))
        if self.sampled_head:
            # D39: each lane's (and, through the batch share, the batch's) sampled-draft twins of the split tail and draft
            per_lane += lane_trace_reserve_bytes_per_device(("sampled_head",))
        if not self.batch_enabled:
            return self.lanes * per_lane  # stage 1, unchanged
        # Stage 2 (lab note 2026-11-22 - q38fn mtp batched verify): the B=1 table's reserve is ~1.75x what the lanes'
        # traces take (TP2: 104 MiB per lane reserved, 59.6 MiB measured for the fused + split lane traces), and the
        # batch traces measure ~45 MiB per lane (90.4 MiB at B=2). Sized from the measurements with a margin, so the
        # batch does not cost an expert layer at the vLLM 2x262k pool (22 resident with it, 21 at 2 x 2 x 104 MiB).
        lane_share = per_lane * LANE_TRACE_RESERVE_SHARE[0] // LANE_TRACE_RESERVE_SHARE[1]
        batch_share = per_lane * BATCH_TRACE_RESERVE_SHARE[0] // BATCH_TRACE_RESERVE_SHARE[1]
        return self.lanes * (lane_share + batch_share)

    def _paged_view(self, view: Any):
        return paged_view_of(self.model, view)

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
            if mtp.sampled:
                lane.head_roots = mtp_v2.allocate_head_roots(model, label=f"lane {index} verify head roots")
            lane_tensors = self._layout_tensors(state, bundle)
            if len(lane_tensors) != len(chain_pairs):
                raise Qwen38ChainMTPLanesError(f"lane {index} holds {len(lane_tensors)} tensors, the chain {len(chain_pairs)}")
            lane.copies = list(zip(chain_pairs, lane_tensors))
            lane.chain = Qwen38MTPLaneChain(chain, lane)
            lane.chain.owner = self
            self.items.append(lane)
        ttnn.synchronize_device(mesh)
        self.dram["lanes_allocated_bytes_per_bank"] = _dram_allocated_per_bank(mesh) - before
        if self.batch_enabled:
            before_batch = _dram_allocated_per_bank(mesh)
            self.batch = mtp_batch.allocate_batch_state(
                model,
                [(lane.state, lane.mtp.verify, lane.mtp.draft, lane.view) for lane in self.items],
                sampled=mtp.sampled,
                paged_view=self._paged_view,
            )
            ttnn.synchronize_device(mesh)
            if mtp.sampled:
                self.batch_head_roots = mtp_v2.allocate_head_roots(model, label="batch verify head roots")
            self.dram["batch_allocated_bytes_per_bank"] = _dram_allocated_per_bank(mesh) - before_batch
        self.dram["batch"] = self.batch_enabled
        self.dram["lane_image_bytes_per_device"] = model.generic_lane_layout(chain.state).image_bytes_per_device()
        self.dram["paged"] = self.paged
        self.dram["switch_traces"] = self.switch_traces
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
        if self.batch is not None:
            for moe in self.batch.moe_instances():
                moe.prepare_host_routed()
            # the batch bodies eagerly (their new programs compile here: the captures may not miss), on the lanes
            # just imported at P 0; the lanes' states are scratch after it (every admission imports)
            begun = self.clock_ns()
            self.batch_warm = mtp_batch.warm_batch(
                self.model, self.batch, paged_view=self._paged_view, sampling=getattr(chain, "sampling", None)
            )
            self.timing["batch_warm_s"] = (self.clock_ns() - begun) / 1e9
            for lane in self.items:  # the warm's scratch states out: a rider lane decodes from an imported state
                self._copy_into(lane, position=0)
            spec_device = mtp_batch.spec_accept_batch_ready(self.batch)
            if spec_device and not self.batch_warm["equal"]:
                # D26 (switch on only): the fallback below is a B=2 perf regression, counted in the warm report
                self.batch_warm["batch_fallback"] = 1
            print(json.dumps({"event": "mtp_batch_warm", **self.batch_warm}, default=str), flush=True)
            if not self.batch_warm["equal"]:
                # A batch pass that is not bitwise the lanes' B=1 passes is a bug: fatal under
                # QWEN38_MTP_BATCH_WARM_STRICT=1, otherwise the lanes serve stage 1's lane-by-lane passes (logged).
                if os.environ.get("QWEN38_MTP_BATCH_WARM_STRICT", "0") == "1":
                    raise Qwen38ChainMTPLanesError(f"the batch pass differs from the lanes' B=1 passes: {self.batch_warm}")
                if spec_device:
                    failed = sorted(k for k, v in self.batch_warm.items() if isinstance(v, list) and k.endswith(("_equal", "_copy")) and not all(v))
                    logger.error(
                        "!!! D26 QWEN38_MTP_SPEC_DEVICE_ACCEPT: MTP BATCH WARM FAILED (%s); B=2 BATCH PASSES ARE OFF, "
                        "every lane serves lane-by-lane (a B=2 perf regression) !!! %s",
                        ", ".join(failed) or "equal",
                        self.batch_warm,
                    )
                else:
                    logger.warning(
                        "MTP batch warm differs from the lanes' B=1 passes; serving lane passes: %s", self.batch_warm
                    )
                mtp_batch.release_batch_state(self.batch)
                self.batch = None
                self.batch_enabled = False
                self.dram["batch"] = False
                self.dram["batch_warm_fallback"] = True
        if self.batch is not None and self.subset_families:
            self._warm_families(chain)
        elif self.lanes >= 3:
            self.family_report = {"enabled": False, "reason": "off" if not self.subset_families else "no batch"}
        # D15: the roots copy's program (a zero buffer into each roots buffer) compiles here: the captures may not miss
        family_roots = [family.head_roots for family in self.families.values()]
        for roots in [lane.head_roots for lane in self.items] + [self.batch_head_roots] + family_roots:
            if roots is not None:
                source = mtp_v2.allocate_head_roots(self.model, label="roots warm source")
                mtp_v2.land_roots(source, roots)
        if self.paged:
            # the pools' block copy (vLLM's prefix rebind, the bench's forks) compiles here (W14b): a zero fill of the
            # null block, which nothing reads as data
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

            self.model.paged_chain.copy_blocks([(qsa_pages.ZERO_SOURCE, qsa_paged.NULL_BLOCK)])
        ttnn.synchronize_device(self.mesh)
        self.timing["warm_s"] = (self.clock_ns() - started) / 1e9

    # ------------------------------------------------------------------ Design A: the subset families

    def _warm_families(self, chain) -> None:
        """Allocate and warm every subset family (after the all-lane batch's warm, before any capture), each checked
        bitwise against the lanes' B=1 passes as the all-lane batch is. Refused (logged, nothing kept) when the
        families' states and estimated traces would take the spare beyond the workspace and the placement's trace
        reserve below ``FAMILY_MIN_SPARE_BYTES``, or when a family's warm differs."""

        started = self.clock_ns()
        model, mesh = self.model, self.mesh
        keys = family_keys(self.lanes)
        slots = sum(len(key) for key in keys)
        free, banks, _largest = hybrid_module.dram_free_bytes_per_device(mesh)
        residency = getattr(chain, "expert_residency", None) or {}
        workspace = int(residency.get("workspace_bytes_per_device") or 0)
        reserve = int(residency.get("trace_bytes_per_device") or 0)
        state_estimate = int(self.dram.get("batch_allocated_bytes_per_bank", 0)) * banks * slots // self.lanes
        trace_estimate = family_trace_bytes_per_lane() * slots
        spare_after = free - workspace - reserve - state_estimate - trace_estimate
        report: dict[str, Any] = {
            "families": len(keys),
            "lane_slots": slots,
            "free_bytes_per_device_at_warm": free,
            "workspace_bytes_per_device": workspace,
            "trace_reserve_bytes_per_device": reserve,
            "state_estimate_bytes_per_device": state_estimate,
            "trace_estimate_bytes_per_device": trace_estimate,
            "spare_estimate_after_bytes_per_device": spare_after,
            "min_spare_bytes_per_device": FAMILY_MIN_SPARE_BYTES,
        }
        if spare_after < FAMILY_MIN_SPARE_BYTES:
            self._refuse_families(
                report,
                f"the {len(keys)} subset families need ~{(state_estimate + trace_estimate) / 1e9:.3f} GB per device, "
                f"which would leave {spare_after / 1e9:.3f} GB beyond the workspace and trace reserve (floor "
                f"{FAMILY_MIN_SPARE_BYTES / 1e9:.1f} GB); the pool and the expert placement are kept, batch passes keep "
                "the all-lane batch with riders",
            )
            return
        sampling = getattr(chain, "sampling", None)
        sampled = self.batch.sampled
        b1_mode = family_b1_from_env()
        if b1_mode != "recompute" and not (self.paged and all(lane.view is not None for lane in self.items)):
            b1_mode = "recompute"  # flat lanes: no block to reset (SU3 covers the paged lanes only)
        b1_report: dict[str, Any] = {"mode": b1_mode}
        reuse = False
        try:
            for key in keys:
                before = _dram_allocated_per_bank(mesh)
                members = [self.items[index] for index in key]
                batch = mtp_batch.allocate_batch_state(
                    model,
                    [(lane.state, lane.mtp.verify, lane.mtp.draft, lane.view) for lane in members],
                    sampled=sampled,
                    paged_view=self._paged_view,
                )
                family = Qwen38MTPBatchFamily(lanes=key, batch=batch)
                self.families[key] = family
                if sampled:
                    family.head_roots = mtp_v2.allocate_head_roots(model, label=f"batch {key} verify head roots")
                ttnn.synchronize_device(mesh)
                family.state_bytes_per_bank = _dram_allocated_per_bank(mesh) - before
            reuse = b1_mode != "recompute"
            cached: dict[int, tuple[list[Any], Any]] = {}
            if reuse:
                # SU3: each lane's B=1 references once, on its canonical state (the all-lane batch's lane order)
                begun = self.clock_ns()
                for index, batch_lane in enumerate(self.batch.lanes):
                    self._canonical_lanes((index,))
                    try:
                        passes, heads = mtp_batch.b1_references(
                            model,
                            [batch_lane],
                            rows=self.batch.rows,
                            sampled=sampled,
                            paged_view=self._paged_view,
                            restart=lambda batch_lane=batch_lane: mtp_batch.restart_lane(model, batch_lane),
                        )
                    finally:
                        self._release_family_blocks((index,))
                    cached[index] = (passes[0], heads[0] if sampled else None)
                b1_report["reference_s"] = round((self.clock_ns() - begun) / 1e9, 3)
                b1_report["reference_tokens"] = [cached[index][0][1] for index in range(self.lanes)]
            for key, family in self.families.items():
                for moe in family.batch.moe_instances():
                    moe.prepare_host_routed()
                if reuse:
                    self._canonical_lanes(key)
                    if b1_mode == "check":
                        # the experiment: every member's references again, on the family's canonical state
                        try:
                            passes, heads = mtp_batch.b1_references(
                                model,
                                family.batch.lanes,
                                rows=family.batch.rows,
                                sampled=sampled,
                                paged_view=self._paged_view,
                                restart=lambda batch=family.batch: [
                                    mtp_batch.restart_lane(model, lane) for lane in batch.lanes
                                ],
                            )
                        finally:
                            self._release_family_blocks(key)
                        agree = [
                            passes[u] == cached[index][0]
                            and (not sampled or mtp_batch.head_reference_equal(heads[u], cached[index][1]))
                            for u, index in enumerate(key)
                        ]
                        b1_report.setdefault("check", {})["+".join(map(str, key))] = {
                            "equal": agree,
                            "tokens": [row[1] for row in passes],
                        }
                        if not all(agree):
                            b1_report["check_equal"] = False
                        self._canonical_lanes(key)  # the batch passes start from the canonical state again
                    references = (
                        [cached[index][0] for index in key],
                        [cached[index][1] for index in key] if sampled else [],
                    )
                else:
                    references = None
                    for index in key:  # each family warms on freshly imported lanes, as the all-lane batch does
                        lane = self.items[index]
                        self._copy_into(lane, position=0)
                        if lane.view is not None:
                            # Its own block (1 + lane: no request is live at warm, every prefill rewrites its rows):
                            # the all-lane batch's warm shares the null block, which holds only because its lanes'
                            # histories are the same; a family's lanes have warmed in different families, and their
                            # passes would write different rows into one shared block
                            lane.view.write((1 + index,))
                try:
                    family.warm = mtp_batch.warm_batch(
                        model, family.batch, paged_view=self._paged_view, sampling=sampling, references=references
                    )
                finally:
                    self._release_family_blocks(key)
                if not family.warm["equal"]:
                    if os.environ.get("QWEN38_MTP_BATCH_WARM_STRICT", "0") == "1":
                        raise Qwen38ChainMTPLanesError(f"batch family {key} differs from the lanes' B=1 passes: {family.warm}")
                    self._refuse_families(
                        dict(report, b1=b1_report),
                        f"batch family {key} differs from the lanes' B=1 passes (warm {family.warm})",
                    )
                    return
            if b1_report.get("check_equal") is False:
                # the experiment's verdict after every family (the whole table in the log): a reference that differs
                # between families means the canonical state is not one, so the reuse would not be sound
                if os.environ.get("QWEN38_MTP_BATCH_WARM_STRICT", "0") == "1":
                    raise Qwen38ChainMTPLanesError(f"the families' B=1 references differ between families: {b1_report}")
                self._refuse_families(
                    dict(report, b1=b1_report), "the families' B=1 references differ between families (check mode)"
                )
                return
        except BaseException:
            self._release_families()
            raise
        if reuse and self.paged:
            # the families' blocks zero-filled again (nothing reads them before a prefill rewrites them; a fixed state)
            self.model.paged_chain.copy_blocks([(qsa_paged.ZERO_FILL, 1 + index) for index in range(self.lanes)])
        for lane in self.items:  # the warms' scratch states out (as after the all-lane batch's warm)
            self._copy_into(lane, position=0)
        ttnn.synchronize_device(mesh)
        state_bytes = sum(family.state_bytes_per_bank for family in self.families.values())
        report.update(
            enabled=True,
            b1=b1_report,
            state_bytes_per_bank=state_bytes,
            state_bytes_per_device=state_bytes * banks,
            warm_s=round((self.clock_ns() - started) / 1e9, 3),
        )
        self.family_report = report
        self.timing["families_warm_s"] = report["warm_s"]

    def _canonical_lanes(self, key: Sequence[int]) -> None:
        """SU3: lanes ``key`` (paged) to the families' canonical warm state: imported at P 0, each one's own block
        1 + lane zero-filled (every pool, KV and index), its table that block, and its verify state seeded from the
        imported state (:func:`mtp_v2.seed_verify_state_inplace`: GDN FIR and QSA raw histories, PLE rows, the accept
        count), as a mode switch leaves it. The B=1 references are a function of this state alone. Measured (a3b s4,
        check mode): without the seed a lane's reference moves with the families it warmed in (1885 then 14), with
        it every reference of every family is bitwise one; the zero fill alone does not fix it, it fixes the
        block's contents."""

        for index in key:
            self._copy_into(self.items[index], position=0)
        self.model.paged_chain.copy_blocks([(qsa_paged.ZERO_FILL, 1 + index) for index in key])
        for index in key:
            lane = self.items[index]
            lane.view.write((1 + index,))
            with paged_view_of(self.model, lane.view):
                mtp_v2.seed_verify_state_inplace(self.model, lane.state, lane.mtp.verify, position=0)

    def _release_family_blocks(self, key: Sequence[int]) -> None:
        for index in key:
            if self.items[index].view is not None:
                self.items[index].view.write(())

    def _refuse_families(self, report: dict[str, Any], reason: str) -> None:
        self._release_families()
        self.subset_families = False
        self.family_report = dict(report, enabled=False, reason=reason)
        logger.error("MTP lanes: subset batch families refused: %s", reason)
        print(json.dumps({"event": "mtp_lanes_subset_families", **self.family_report}, default=str), flush=True)

    def _release_families(self) -> None:
        mesh = self.mesh
        for family in self.families.values():
            if family.traces is not None:
                for handle in family.traces.handles():
                    handle.trace.release(mesh)
                for output in family.traces.outputs():
                    if output.active:
                        output.release_tensors()
                family.traces = None
            if family.head_roots is not None and family.head_roots.is_allocated():
                ttnn.deallocate(family.head_roots)
            family.head_roots = None
            if family.batch is not None:
                mtp_batch.release_batch_state(family.batch)
                family.batch = None
        self.families = {}

    def _capture_families(self, chain, recorder, resident_owner) -> None:
        started = self.clock_ns()
        mesh = self.mesh
        for key, family in self.families.items():
            before = _dram_allocated_per_bank(mesh)
            self._capture_batch(chain, recorder, resident_owner, family=family)
            ttnn.synchronize_device(mesh)
            family.trace_bytes_per_bank = _dram_allocated_per_bank(mesh) - before
        free, banks, largest = hybrid_module.dram_free_bytes_per_device(mesh)
        report = self.family_report
        traces = sum(family.trace_bytes_per_bank for family in self.families.values())
        report.update(
            trace_bytes_per_bank=traces,
            trace_bytes_per_device=traces * banks,
            total_bytes_per_device=(traces + report.get("state_bytes_per_bank", 0)) * banks,
            capture_s=round((self.clock_ns() - started) / 1e9, 3),
            free_bytes_per_device_after_family_captures=free,
            largest_contiguous_bytes_per_bank_after_family_captures=largest,
            per_family={
                "+".join(str(index) for index in key): {
                    "state_bytes_per_device": family.state_bytes_per_bank * banks,
                    "trace_bytes_per_device": family.trace_bytes_per_bank * banks,
                    "capture_ms": round(sum(family.capture_ms.values()), 1),
                    "warm_equal": bool(family.warm and family.warm["equal"]),
                    "warm_b1_tokens": [row[1] for row in (family.warm or {}).get("b1", [])],
                }
                for key, family in self.families.items()
            },
        )
        self.timing["families_capture_s"] = report["capture_s"]
        self.dram["families"] = {
            key: report[key]
            for key in ("state_bytes_per_device", "trace_bytes_per_device", "total_bytes_per_device")
            if key in report
        }
        print(json.dumps({"event": "mtp_lanes_subset_families", **report}, default=str), flush=True)

    def capture(self, chain, recorder, resident_owner) -> None:
        started = self.clock_ns()
        before = _dram_allocated_per_bank(self.mesh)
        for lane in self.items:
            with paged_view_of(self.model, lane.view):
                self._capture_lane(chain, lane, recorder, resident_owner)
        ttnn.synchronize_device(self.mesh)
        self.trace_dram_bytes_per_bank = _dram_allocated_per_bank(self.mesh) - before
        if self.batch is not None:
            before_batch = _dram_allocated_per_bank(self.mesh)
            self._capture_batch(chain, recorder, resident_owner)
            ttnn.synchronize_device(self.mesh)
            self.dram["batch_trace_bytes_per_bank"] = _dram_allocated_per_bank(self.mesh) - before_batch
            if self.families:
                self._capture_families(chain, recorder, resident_owner)
        self.timing["capture_s"] = (self.clock_ns() - started) / 1e9
        if CLOBBER_CHECK:
            addresses = {}
            for lane in self.items:
                head = lane.mtp.head_output
                if head is not None:
                    addresses[lane.index] = {
                        "roots": int(head.roots.buffer_address()),
                        "logits": [int(t.buffer_address()) for t in mtp_v2.logit_buffers(head.logits)],
                        "head_readback": int(head.readback.buffer_address()),
                        "split_readback": int(lane.mtp.split_verify_output.readback.buffer_address()),
                    }
            print(json.dumps({"event": "mtp_lane_retained_addresses", "lanes": addresses}), flush=True)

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
                "verify_head",
                lambda: mtp_v2.capture_verify_head(
                    model, verify, state, catch_up=False, roots_into=lane.head_roots, **common
                ),
            )
            draft_sampler = verify.split.draft_sampler  # D21 (QWEN38_MTP_SAMPLED_DRAFTS), else None
            verify_tail, split_output = captured(
                "verify_tail",
                lambda: mtp_v2.capture_verify_tail(
                    model, verify, state, head_output, catch_up=False, draft_sampler=draft_sampler, **common
                ),
            )
            split_draft, _ = captured(
                "split_draft",
                lambda: (
                    mtp_v2.capture_draft(
                        model, verify, draft_state, state, split_output, draft_sampler=draft_sampler, **common
                    ),
                    None,
                ),
            )
            target.split_traces = mtp_v2.Qwen38TTNNMTPTraces(
                verify_first=None, draft=split_draft, commit=commit, verify_head=verify_head, verify_tail=verify_tail
            )
            target.split_verify_output, target.head_output = split_output, head_output
            for tensor in (
                split_output.readback,
                head_output.readback,
                head_output.roots,
                *mtp_v2.logit_buffers(head_output.logits),
            ):
                acknowledge_corruptible(tensor)
            if mtp_v2.sampled_head_twins_wanted(model, draft_sampler):
                # D39: the tail and its draft again on the drafter-only head (the lane's sampled-draft passes)
                with mtp_v2.sampled_draft_head(model):
                    twin_tail, twin_output = captured(
                        "verify_tail_sampled_head",
                        lambda: mtp_v2.capture_verify_tail(
                            model, verify, state, head_output, catch_up=False, draft_sampler=draft_sampler, **common
                        ),
                    )
                    twin_draft, _ = captured(
                        "split_draft_sampled_head",
                        lambda: (
                            mtp_v2.capture_draft(
                                model, verify, draft_state, state, twin_output, draft_sampler=draft_sampler, **common
                            ),
                            None,
                        ),
                    )
                target.split_traces = replace(
                    target.split_traces, verify_tail_sampled_head=twin_tail, draft_sampled_head=twin_draft
                )
                target.split_verify_output_sampled_head = twin_output
                acknowledge_corruptible(twin_output.readback)
            if mtp_v2.spec_accept_ready(verify):
                # D26: the lane's device accept program (QWEN38_MTP_SPEC_DEVICE_ACCEPT=1), between head and tail
                # q source B: the lane's segment of the batch wide row (its next drafts' q after a batch pass)
                q_b = mtp_batch.lane_q_source_b(self.batch, self.items.index(lane)) if self.batch is not None else {}
                verify_accept, _ = captured(
                    "verify_accept",
                    lambda: mtp_v2.capture_spec_accept(model, verify, head_output, **common, **q_b),
                )
                target.split_traces = replace(target.split_traces, verify_accept=verify_accept)
        if self.switch_traces:
            self._capture_lane_switches(lane, replayer, guard, recorder)

    def _capture_lane_switches(self, lane: Qwen38MTPLane, replayer, guard, recorder) -> None:
        """SL1 F1: the chain's U18 mode-switch capture (``capture_mode_switches``) on the lane's buffers, in the lane's
        view (the hand-off inputs read the lane's page table). Their programs are the chain's (compiled by its warm's
        switches at every residue on the same specs): the capture may not miss."""

        model, target = self.model, lane.mtp
        before = _dram_allocated_per_bank(self.mesh)
        begun = self.clock_ns()
        switch_inputs = qsa_module.Qwen38TTNNQSAHandoffInputs.allocate(
            self.mesh, qsa_paged.handoff_table(getattr(model, "paged_chain", None))
        )
        for tensor in switch_inputs.tensors():
            acknowledge_corruptible(tensor)
        try:
            switches = mtp_v2.capture_mode_switches(
                model, lane.state, target.verify, guard=guard, cq_id=0, recorder=recorder, handoff_inputs=switch_inputs
            )
        except BaseException:
            switch_inputs.deallocate()
            raise
        for trace in switches.ids():
            if trace.cuts:
                raise Qwen38ChainMTPLanesError(f"lane {lane.index} mode switch capture {trace.label} cut {len(trace.cuts)} times")
        target.switch_traces = mtp_v2.Qwen38TTNNModeSwitchTraces(
            seed=tuple(segments_module.Qwen38SegmentedReplay(trace, replayer) for trace in switches.seed),
            store=tuple(segments_module.Qwen38SegmentedReplay(trace, replayer) for trace in switches.store),
            handoff_inputs=switch_inputs,
        )
        lane.capture_ms["mode_switches"] = (self.clock_ns() - begun) / 1e6
        ttnn.synchronize_device(self.mesh)
        self.dram.setdefault("lane_switch_trace_bytes_per_bank", []).append(_dram_allocated_per_bank(self.mesh) - before)

    def _capture_batch(self, chain, recorder, resident_owner, *, family: Qwen38MTPBatchFamily | None = None) -> None:
        """The batch bodies (``mtp_batch.capture_batch``) as segmented traces, as the lanes' own: the all-lane batch's,
        or (Design A) ``family``'s."""

        batch = self.batch if family is None else family.batch
        capture_ms = self.batch_capture_ms if family is None else family.capture_ms
        replayer = chain.segment_replayer
        acknowledge_corruptible(batch.pass_row)
        if batch.candidates is not None:
            acknowledge_corruptible(batch.candidates)
        for tensor in batch.sampler_written():  # D21: the batch draft sampler rows and wide row
            acknowledge_corruptible(tensor)

        def guard(label: str):
            return resident_decode.forbid_trace_body_host_io_and_sync(phase=f"mtp batch {label}")

        def wrap(name: str, capture: Callable[[], tuple[Any, Any]]) -> tuple[Any, Any]:
            begun = self.clock_ns()
            with resident_owner.segmented(recorder):
                trace, output = capture()
            capture_ms[name] = (self.clock_ns() - begun) / 1e6
            for cut in trace.cuts:
                if cut.readback is not None:
                    acknowledge_corruptible(cut.readback)
            return segments_module.Qwen38SegmentedReplay(trace, replayer), output

        traces = mtp_batch.capture_batch(
            self.model,
            batch,
            paged_view=self._paged_view,
            guard=guard,
            recorder=recorder,
            wrap=wrap,
            head_roots=self.batch_head_roots if family is None else family.head_roots,
        )
        for output in traces.outputs():
            if isinstance(output, mtp_batch.Qwen38TTNNBatchHeadOutput):
                for tensor in (output.readback, output.roots, *mtp_v2.logit_buffers(output.logits)):
                    acknowledge_corruptible(tensor)
            else:
                for lane_output in output.lanes:
                    acknowledge_corruptible(lane_output.readback)
        if family is None:
            self.batch_traces = traces
        else:
            family.traces = traces

    def trace_ids(self) -> list[int]:
        ids: list[int] = []
        for lane in self.items:
            for trace_id in lane.mtp.captured_trace_ids():
                if trace_id not in ids:
                    ids.append(trace_id)
        handles = [] if self.batch_traces is None else list(self.batch_traces.handles())
        for family in self.families.values():
            if family.traces is not None:
                handles.extend(family.traces.handles())
        for handle in handles:
            for trace_id in getattr(handle, "trace_ids", (handle,)):
                if trace_id not in ids:
                    ids.append(trace_id)
        return ids

    def close(self) -> None:
        mesh = self.mesh
        if mesh is None:
            return
        ttnn.synchronize_device(mesh)
        model = self.model
        self._release_families()
        if self.batch_traces is not None:
            for handle in self.batch_traces.handles():
                handle.trace.release(mesh)
            for output in self.batch_traces.outputs():
                if output.active:
                    output.release_tensors()
            self.batch_traces = None
        if self.batch is not None:
            mtp_batch.release_batch_state(self.batch)
            self.batch = None
        for lane in self.items:
            target = lane.mtp
            target.chain = None
            for handle in target.segmented_handles():
                handle.trace.release(mesh)  # SL1 F1: the switch traces' too (segmented_handles names them)
            target.traces = target.split_traces = None
            switches, target.switch_traces = target.switch_traces, None
            if switches is not None:
                switches.handoff_inputs.deallocate()
            for name in ("verify_output", "split_verify_output", "split_verify_output_sampled_head", "head_output"):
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
        self._release_uncaptured_roots()  # after the head outputs (a captured head's roots went with them)
        self.items = []
        gc.collect()
        ttnn.synchronize_device(mesh)

    def _release_uncaptured_roots(self) -> None:
        """D15: a roots buffer whose head was captured is its head output's (released with it); one never captured
        (a failed open) is released here."""

        batch_roots = self.batch_head_roots
        if batch_roots is not None and batch_roots.is_allocated():
            ttnn.deallocate(batch_roots)
        self.batch_head_roots = None
        for lane in self.items:
            if lane.head_roots is not None and lane.head_roots.is_allocated():
                ttnn.deallocate(lane.head_roots)
            lane.head_roots = None

    # ------------------------------------------------------------------ the runtime

    def lane(self, index: int) -> Qwen38MTPLane:
        if not 0 <= index < len(self.items):
            raise Qwen38ChainMTPLanesError(f"lane {index} outside the {len(self.items)} MTP lanes")
        return self.items[index]

    def _copy_into(self, lane: Qwen38MTPLane, *, position: int, rope_shift: int = 0) -> None:
        for source, target in lane.copies:
            landed = ttnn.copy(source, target)
            if landed is not None and _tensor_key(landed) != _tensor_key(target):
                raise Qwen38ChainMTPLanesError(f"lane {lane.index} import copy did not land in its buffer")
        lane.state.position.reset(int(position), int(rope_shift))

    def import_from_chain(
        self, index: int, position: int, block_ids: Sequence[int] | None = None, *, rope_shift: int | None = None
    ) -> dict[str, float]:
        """The chain's generic state and its alignment layer's (after a prefill: 1-row mode at ``position``) into
        lane ``index``, which must hold no live pass loop. Synchronizes.

        Paged: ``block_ids`` (default the chain's table: the blocks the prefill wrote) become the lane's table (no KV
        moves); the copies are the fixed-size families only.

        D22: the lane's position carries the prompt's rotary shift (an image prompt's, 0 for text): ``rope_shift``,
        which must equal the shift the chain's prefill left on the chain's position (its host mirror; None: that
        one). Every RoPE row of the lane's forms, its own B=1 traces and the batch pass's verify, alignment and
        draft rows, reads ``P - S`` through the position's shift tensor."""

        lane = self.lane(index)
        if lane.mtp.chain is not None or lane.chain.half is not None:
            raise Qwen38ChainMTPLanesError(f"lane {index} still holds a pass loop: release it first")
        if self.pending_batch is not None:
            raise Qwen38ChainMTPLanesError("an import while a batch half pass awaits its decisions (its tail rides the lane)")
        chain_position = self.chain.state.position.read()
        if chain_position != position:
            raise Qwen38ChainMTPLanesError(f"the chain is at {chain_position}, the import says {position}")
        chain_shift = int(getattr(self.chain.state.position, "rope_shift", 0) or 0)
        if rope_shift is None:
            rope_shift = chain_shift
        elif int(rope_shift) != chain_shift:
            raise Qwen38ChainMTPLanesError(
                f"lane {index}: the admission's rotary shift {rope_shift} is not the chain's {chain_shift} after the "
                "prefill"
            )
        rope_shift = int(rope_shift)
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
        self._copy_into(lane, position=position, rope_shift=rope_shift)
        lane.owned = True
        lane.qb_home = None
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

    # ------------------------------------------------------------------ the batch pass (stage 2)

    def _family_for(self, live: Any) -> Qwen38MTPBatchFamily | None:
        """Design A: the captured subset family of exactly the lanes ``live``, or None: the all-lane batch (its other
        lanes ride along, parked)."""

        families = getattr(self, "families", None)
        if not families:
            return None
        family = families.get(tuple(sorted(int(index) for index in live)))
        return family if family is not None and family.traces is not None else None

    def _family_parts(self, family: Qwen38MTPBatchFamily | None) -> tuple[tuple[int, ...], Any, Any]:
        """``(lanes, batch state, traces)`` of ``family`` (None: the all-lane batch)."""

        if family is None:
            return tuple(range(len(self.items))), self.batch, self.batch_traces
        return family.lanes, family.batch, family.traces

    def _count_pass(self, lanes: tuple[int, ...]) -> None:
        passes = getattr(self, "family_passes", None)
        if passes is not None:
            passes[lanes] += 1

    def _wide_values(self, tensor) -> torch.Tensor:
        """A batch wide row's values (fp32), the same on every device (the batch bodies write it replicated)."""

        shards = [ttnn.to_torch(shard).reshape(-1).to(torch.float32) for shard in ttnn.get_device_tensors(tensor)]
        for shard in shards[1:]:
            if shard.shape != shards[0].shape or not torch.equal(shard.view(torch.int32), shards[0].view(torch.int32)):
                raise Qwen38ChainMTPLanesError("a batch wide row differs between devices: its q rows cannot move")
        return shards[0]

    def _move_q_rows(self, index: int, target: tuple[int, ...]) -> None:
        """Design A: lane ``index``'s q source B rows (its segment of the wide row of the batch ``lane.qb_home``) into
        its segment of batch ``target``'s wide row (a host copy of fp32 values: exact); the target's other segments
        are kept."""

        lane = self.items[index]
        full = tuple(range(len(self.items)))
        source = lane.qb_home

        def batch_of(key):
            return self.batch if key == full else self.families[key].batch

        source_batch, target_batch = batch_of(source), batch_of(target)
        width = target_batch.wide_width
        if source_batch.wide_width != width:
            raise Qwen38ChainMTPLanesError(f"wide rows of {source} and {target} have different segment widths")
        values = self._wide_values(source_batch.wide_row)
        row = self._wide_values(target_batch.wide_row).clone()
        u, v = source.index(index), target.index(index)
        row[v * width : (v + 1) * width] = values[u * width : (u + 1) * width]
        mesh = self.mesh
        mapper = mtp_v2.replicate_tensor_2d_mesh_mapper(mesh) if mesh.get_num_devices() > 1 else None
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(row.reshape(1, 1, 1, -1), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper),
            target_batch.wide_row,
        )
        lane.qb_home = target
        self.q_moves += 1

    def _needs_q_move(self, index: int, target: tuple[int, ...]) -> bool:
        lane = self.items[index]
        home = getattr(lane, "qb_home", None)
        loop = lane.mtp.chain
        return (
            home is not None
            and home != target
            and loop is not None
            and getattr(loop, "q_source", None) == spec_accept_module.MODE_SPEC_B
        )

    def _place_q_sources(self, live: Sequence[int], lanes: tuple[int, ...], batch: Any) -> None:
        """Design A: before a batch pass of ``lanes``, every live lane's q source B rows into that batch's wide row."""

        if not getattr(self, "families", None) or getattr(batch, "wide_row", None) is None:
            return
        for index in live:
            if self._needs_q_move(index, lanes):
                self._move_q_rows(index, lanes)

    def home_q_source(self, index: int) -> None:
        """Design A: before lane ``index``'s own B=1 pass, its q source B rows into the all-lane batch's wide row (its
        accept program's q source B)."""

        if not getattr(self, "families", None) or self.batch is None or self.batch.wide_row is None:
            return
        full = tuple(range(len(self.items)))
        if self._needs_q_move(index, full):
            self._move_q_rows(index, full)

    def batch_ready(self, live: Sequence[int]) -> bool:
        """Whether one batch pass serves the lanes ``live``: two or more, each in verify mode after a completed pass
        (no half pass, the fused or the split form), every other lane holding no pass loop (it rides along on the null
        block: its state is nobody's)."""

        if self.batch_traces is None or self.pending_batch is not None:
            return False
        live = set(int(index) for index in live)
        if len(live) < 2 or not live <= set(range(len(self.items))):
            return False
        for index, lane in enumerate(self.items):
            loop = lane.mtp.chain
            if index in live:
                if loop is None or not loop.records or loop.finished or lane.chain.half is not None:
                    return False
                if loop.traces.device_sampled or (loop.traces.split and self.batch_traces.verify_head is None):
                    return False
            elif lane.owned or loop is not None or lane.chain.half is not None:
                return False
        return True

    def _park_riders(self, live: Any) -> None:
        """Every lane outside ``live`` rides the batch pass: its position at 0 and its rotary shift 0 (D22: a released
        image lane's shift must not stay, or its RoPE rows would read ``0 - S``), decoding into the null block."""

        for index, lane in enumerate(self.items):
            if index not in live:
                lane.state.position.reset(0, 0)  # a rider decodes from P 0 into the null block

    def run_batch(self, live: Sequence[int]) -> dict[int, Any]:
        """One batch pass of the lanes ``live`` (``batch_ready``): the commit, each lane's PLE rows, the fused verify
        (every live lane greedy) or the split head / decisions / tail, the draft, one read of the batch pass row;
        each lane's pass loop then completes its pass from its row (``Qwen38TTNNMTPChain.complete_pass``). Returns the
        lanes' pass records. D42: a pass prelaunched for exactly these lanes (:meth:`prelaunch_batch`) resumes."""

        live = sorted(set(int(index) for index in live))
        state, self.prelaunched_batch = self.prelaunched_batch, None
        if state is not None:
            if state["live"] != live:
                self.prelaunched_batch = state
                raise Qwen38ChainMTPLanesError(f"lanes {live}: the prelaunched batch pass is of lanes {state['live']}")
        else:
            if not self.batch_ready(live):
                raise Qwen38ChainMTPLanesError(f"lanes {live} are not ready for a batch pass")
            state = self._batch_begin(live, prefix=False)
        return self._batch_finish(state)

    @property
    def batch_prelaunched(self) -> tuple[int, ...] | None:
        """D42: the lanes of the prelaunched batch pass (None: none)."""

        return None if self.prelaunched_batch is None else tuple(self.prelaunched_batch["live"])

    def prelaunch_refusal(self, live: Sequence[int]) -> str | None:
        """D42: why the next batch pass of ``live`` cannot be prelaunched (None: it can)."""

        live = sorted(set(int(index) for index in live))
        if self.prelaunched_batch is not None:
            return "already prelaunched"
        if not self.batch_ready(live):
            return "batch not ready"
        for index in live:
            loop = self.items[index].mtp.chain
            if loop.commit_queue is not None or loop.early_reader is not None or loop.enqueue is None:
                return "lane loop form"
            if not mtp_v2.verify_pass_fits(loop.position, loop.model.allocated_context):
                return "no room"
        return None

    def prelaunch_batch(self, live: Sequence[int]) -> None:
        """D42: the next batch pass's first part now (as :meth:`run_batch` starts it: the commit, the PLE rows, the
        plans and control rows, the verify or head launched up to its first host-routed cut); :meth:`run_batch` of the
        same lanes resumes it, :meth:`drain_batch` completes it otherwise."""

        live = sorted(set(int(index) for index in live))
        why = self.prelaunch_refusal(live)
        if why is not None:
            raise Qwen38ChainMTPLanesError(f"lanes {live}: the next batch pass cannot be prelaunched: {why}")
        self.prelaunched_batch = self._batch_begin(live, prefix=True)

    def drain_batch(self) -> dict[int, Any] | None:
        """D42: complete the prelaunched batch pass (None: none); returns the lanes' pass records."""

        state, self.prelaunched_batch = self.prelaunched_batch, None
        return None if state is None else self._batch_finish(state)

    def _batch_begin(self, live: list[int], *, prefix: bool) -> dict[str, Any]:
        """:meth:`run_batch` up to and including its first launch (the verify, or the head); ``prefix`` (D42) launches
        it only up to its first host-routed cut (``early_pass.launch_prefix``)."""

        family = self._family_for(live)
        members, batch, traces = self._family_parts(family)
        chain, model = self.chain, self.model
        loops = {index: self.items[index].mtp.chain for index in live}
        split = any(loop.traces.split for loop in loops.values())
        if family is None:
            self._park_riders(loops)
        self._place_q_sources(live, members, batch)
        tokens: dict[int, tuple[int, ...]] = {}
        for index, loop in loops.items():
            loop._require_room()
            tokens[index] = tuple(int(token) for token in loop.next_tokens)
            loop._early_rows = None  # the lane's next B=1 pass (if any) looks every row up
        # D26: the device decides the batch pass when the batch accept program is captured and every live split lane
        # has a planner (greedy lanes and riders: the head's verdict copied); else the host decides it
        device = (
            split
            and traces.verify_accept is not None
            and all(loop.spec_planner is not None for loop in loops.values() if loop.traces.split)
        )
        plans: dict[int, Any] = {}
        timing: dict[str, int] = {}
        clock = self.clock_ns
        state = {
            "live": live, "loops": loops, "split": split, "device": device, "tokens": tokens, "plans": plans,
            "timing": timing, "pending": None, "elapsed": 0, "family": family,
        }

        def timed(name: str, action: Callable[[], Any]) -> Any:
            begun = clock()
            result = action()
            timing[name] = timing.get(name, 0) + clock() - begun
            return result

        def first_launch(name: str, trace: Any) -> None:
            if prefix:
                state["pending"] = timed(name, lambda: early_pass.launch_prefix(trace, chain._enqueue))
            else:
                timed(name, lambda: chain._enqueue(trace))

        started = clock()
        with chain.loop_guard():
            launch = chain._enqueue
            timed("commit_enqueue", lambda: launch(traces.commit))
            for index in live:
                timed("ple_rows", lambda i=index: mtp_v2.write_verify_ple_rows(model, self.items[i].mtp.verify, tokens[i]))
            if not split:
                first_launch("verify_enqueue", traces.verify)
            elif device:
                for index in members:
                    lane = self.items[index]
                    loop = loops.get(index)
                    if loop is not None and loop.traces.split:
                        plan = timed(
                            "plan",
                            lambda l=loop, i=index: l.spec_planner.plan(list(tokens[i]), l.draft_proposal, l.q_source),
                        )
                    else:
                        plan = mtp_v2.GREEDY_SPEC_PLAN  # a greedy lane or a rider: the head's verdict
                    if loop is not None:
                        plans[index] = plan
                    timed("control_write", lambda p=plan, l=lane: mtp_v2.write_spec_control(model, l.mtp.verify, p))
                first_launch("verify_head_enqueue", traces.verify_head)
            else:
                first_launch("verify_head_enqueue", traces.verify_head)
        state["elapsed"] = clock() - started
        return state

    def _batch_finish(self, state: dict[str, Any]) -> dict[int, Any]:
        """:meth:`run_batch` from its first launch on (a prelaunched launch's cut serviced and the launch completed)."""

        family = state.get("family")
        members, batch, traces = self._family_parts(family)
        chain, model = self.chain, self.model
        loops, split, device = state["loops"], state["split"], state["device"]
        tokens, plans, timing = state["tokens"], state["plans"], state["timing"]
        decisions: dict[int, Any] = {}
        clock = self.clock_ns

        def timed(name: str, action: Callable[[], Any]) -> Any:
            begun = clock()
            result = action()
            timing[name] = timing.get(name, 0) + clock() - begun
            return result

        started = clock()
        with chain.loop_guard():
            launch = chain._enqueue
            if state["pending"] is not None:
                timed("prefix_resume", lambda: early_pass.resume_prefix(state["pending"]))
            if not split:
                timed("draft_enqueue", lambda: launch(traces.draft))
            elif device:
                # D39: the twins (the drafter-only head's tail and draft) when every live lane's next drafts are sampled
                tail, draft, chosen = traces.tail_and_draft(
                    batch_draws_sampled([plans[index].draft_policy for index in sorted(loops)])
                )
                timed("verify_accept_enqueue", lambda: launch(traces.verify_accept))
                timed("verify_tail_enqueue", lambda: launch(tail))
                timed("draft_enqueue", lambda: launch(draft))
            else:
                heads = timed("head_readback", lambda: mtp_batch.read_batch_head(traces.head_output, batch))
                for u, index in enumerate(members):
                    lane = self.items[index]
                    head = heads[u]
                    if index in loops:
                        rows = slice(u * batch.rows, (u + 1) * batch.rows)
                        lane.chain.full_logits_rows = lambda rows=rows: chain.sampling.read_full_logits_rows(
                            traces.head_output.logits
                        )[rows]
                        try:
                            decision = timed(
                                "decision", lambda i=index, h=head: loops[i].decide_pass(list(tokens[i]), h)
                            )
                        finally:
                            lane.chain.full_logits_rows = None
                        decisions[index] = decision
                    else:
                        decision = mtp_v2.Qwen38TTNNVerifyDecision(
                            head.accepted, head.next_token, tuple(head.argmaxes), {"rider": True}
                        )
                    timed("decision_write", lambda d=decision, l=lane: mtp_v2.write_verify_decision(model, l.mtp.verify, d))
                lane_policies = [
                    decisions[index].draft_policy if index in decisions else None for index in sorted(loops)
                ]
                tail, draft, chosen = traces.tail_and_draft(batch_draws_sampled(lane_policies))
                timed("verify_tail_enqueue", lambda: launch(tail))
                timed("draft_enqueue", lambda: launch(draft))
            cache_tail = chain._cache_pass_tail()
            if cache_tail is not None:
                timed("cache_tail", cache_tail)  # M5 C6: the expert cache's tail work under the tail and the draft
            if split and batch.draft_samplers is not None:
                rows = timed("readback", lambda: mtp_batch.read_batch_pass_rows_sampled(batch))
            else:
                rows = timed("readback", lambda: mtp_batch.read_batch_pass_rows(batch))
        timing["batch_pass"] = state["elapsed"] + clock() - started
        if split:
            self.batch_sampled_head_passes += int(chosen)
            mtp_v2.SAMPLED_HEAD_PASSES["batch_passes"] += int(chosen)
        records: dict[int, Any] = {}
        for index, loop in loops.items():
            readback, next_tokens, *draw_rows = rows[members.index(index)]
            segments = {f"batch_{name}": value for name, value in timing.items()}
            if index in plans and not loop.traces.split:
                plans.pop(index)  # a greedy (fused-form) lane of a device-decided batch: the head's verdict, copied
            record = loop.complete_pass(
                list(tokens[index]),
                segments,
                readback,
                next_tokens,
                decisions.get(index),
                draw_rows=draw_rows[0] if draw_rows else None,
                spec_plan=plans.get(index),
                q_source=spec_accept_module.MODE_SPEC_B,
            )
            records[index] = self.items[index].mtp.record(record)
            self.items[index].qb_home = members  # Design A: where this pass landed the lane's next drafts' q rows
        self.batch_passes += 1
        self._count_pass(members)
        return records

    # ------------------------------------------------------------------ the batch half pass (W35: logits verifies)

    def batch_head_ready(self, live: Sequence[int]) -> bool:
        """Whether :meth:`run_batch_head` serves the lanes ``live``: :meth:`batch_ready` and the batch's split head."""

        return (
            self.batch_traces is not None
            and self.batch_traces.verify_head is not None
            and self.pending_batch is None
            and self.batch_ready(live)
        )

    def run_batch_head(self, live: Sequence[int], *, gather: bool = True) -> dict[int, Qwen38MTPHalfPass]:
        """The first half of a batch pass whose decisions vLLM makes (a ``logits`` verify): the commit, each lane's PLE
        rows, the split head over every lane, one read of the head row and one gather of the rows' logits. Each live
        lane then holds a batch half pass (its ``half``) until :meth:`complete_batch` runs the tail and the draft with
        the decisions; nothing else may run on the lanes in between. ``gather`` False (D14: the decisions are the
        head's own; the rows are read under the tail, :meth:`complete_batch`'s ``under_tail``) skips the gather: the
        halves carry no logits."""

        live = sorted(set(int(index) for index in live))
        if not self.batch_head_ready(live):
            raise Qwen38ChainMTPLanesError(f"lanes {live} are not ready for a batch head")
        family = self._family_for(live)
        members, batch, traces = self._family_parts(family)
        chain, model = self.chain, self.model
        loops = {index: self.items[index].mtp.chain for index in live}
        if family is None:
            self._park_riders(loops)
        self._head_family = family
        tokens: dict[int, tuple[int, ...]] = {}
        for index, loop in loops.items():
            loop._require_room()
            tokens[index] = tuple(int(token) for token in loop.next_tokens)
            loop._early_rows = None
        timing: dict[str, int] = {}
        clock = self.clock_ns

        def timed(name: str, action: Callable[[], Any]) -> Any:
            begun = clock()
            result = action()
            timing[name] = timing.get(name, 0) + clock() - begun
            return result

        started = clock()
        with chain.loop_guard():
            launch = chain._enqueue
            timed("commit_enqueue", lambda: launch(traces.commit))
            for index in live:
                timed("ple_rows", lambda i=index: mtp_v2.write_verify_ple_rows(model, self.items[i].mtp.verify, tokens[i]))
            timed("verify_head_enqueue", lambda: launch(traces.verify_head))
            heads = timed("head_readback", lambda: mtp_batch.read_batch_head(traces.head_output, batch))
        full = None
        if gather:
            full = timed(
                "logits_gather",
                lambda: chain.sampling.read_full_logits_rows(traces.head_output.logits).to(torch.float32),
            )
        timing["batch_head"] = clock() - started
        halves: dict[int, Qwen38MTPHalfPass] = {}
        for index in live:
            u = members.index(index)
            rows = None if full is None else full[u * batch.rows : (u + 1) * batch.rows].clone()
            half = Qwen38MTPHalfPass(
                loops[index].position, tokens[index][0], None if rows is None else rows[0].reshape(-1).clone(),
                tokens[index], rows, heads[u], batch=True,
            )  # fmt: skip
            self.items[index].chain.half = halves[index] = half
        self.pending_batch = {"live": live, "tokens": tokens, "heads": heads, "timing": timing, "family": family}
        return halves

    def complete_batch(
        self, decisions: dict[int, tuple[int, int]], *, under_tail: Callable[[torch.Tensor], Any] | None = None
    ) -> dict[int, Any]:
        """The second half of the pending batch pass: ``decisions`` = ``{lane: (accepted, chosen)}`` (vLLM's verdict) for
        every live lane still owned; a lane released meanwhile and the riders take the head's own decision. The decisions
        written, the split tail and draft over the batch, one read of the batch pass row, each live lane's pass loop
        completed from its row (``Qwen38TTNNMTPChain.complete_pass``). Returns the pass records of the decided lanes.

        ``under_tail`` (D14) is called with the head's fp32 ``[B * R, VOCAB]`` logits rows (:meth:`read_head_logits`,
        on the second queue) after the tail and the draft are enqueued, so its host work runs under them; the rows
        are :meth:`head_members`' lanes' in that order."""

        pending, self.pending_batch = self.pending_batch, None
        if pending is None:
            raise Qwen38ChainMTPLanesError("no batch half pass is pending")
        family = pending.get("family")
        members, batch, traces = self._family_parts(family)
        chain, model = self.chain, self.model
        live, tokens, heads, timing = pending["live"], pending["tokens"], pending["heads"], pending["timing"]
        decided = {int(index): (int(a), int(x)) for index, (a, x) in dict(decisions).items()}
        unknown = set(decided) - set(live)
        if unknown:
            raise Qwen38ChainMTPLanesError(f"decisions for lanes {sorted(unknown)} outside the batch {live}")
        clock = self.clock_ns
        started = clock()
        written: dict[int, Any] = {}
        try:
            with chain.loop_guard():
                launch = chain._enqueue
                for u, index in enumerate(members):
                    lane = self.items[index]
                    half = lane.chain.half
                    head = heads[u]
                    if index in decided:
                        if half is None or not half.batch:
                            raise Qwen38ChainMTPLanesError(f"lane {index} holds no batch half pass")
                        decision = host_decision(half, *decided[index], batch.rows)
                        written[index] = decision
                    else:
                        decision = mtp_v2.Qwen38TTNNVerifyDecision(
                            head.accepted, head.next_token, tuple(head.argmaxes), {"rider": True}
                        )
                    mtp_v2.write_verify_decision(model, lane.mtp.verify, decision)
                launch(traces.verify_tail)
                launch(traces.split_draft)
                if under_tail is not None:
                    begun = clock()
                    under_tail(self.read_head_logits())
                    timing["under_tail"] = clock() - begun
                tail = chain._cache_pass_tail()
                if tail is not None:
                    begun = clock()
                    tail()  # M5 C6: after the under-tail read on the second queue, which the tail's write would delay
                    timing["cache_tail"] = clock() - begun
                rows = mtp_batch.read_batch_pass_rows(batch)
        finally:
            for index in live:
                half = self.items[index].chain.half
                if half is not None and half.batch:
                    self.items[index].chain.half = None
        timing["batch_tail"] = clock() - started
        records: dict[int, Any] = {}
        for index, decision in written.items():
            loop = self.items[index].mtp.chain
            readback, next_tokens = rows[members.index(index)]
            segments = {f"batch_{name}": value for name, value in timing.items()}
            record = loop.complete_pass(list(tokens[index]), segments, readback, next_tokens, decision)
            records[index] = self.items[index].mtp.record(record)
        self.batch_passes += 1
        self._count_pass(members)
        return records

    def read_head_logits(self, *, cq_id: int = 1) -> torch.Tensor:
        """D14: the batch head's retained logits rows as fp32 ``[B * R, VOCAB]``, each device's vocabulary shard read on
        queue ``cq_id`` (no device op: the head finished when its readback returned, and nothing after it writes the
        retained tensor until the next head). The values are those of ``read_full_logits_rows`` (the all-gather):
        ``check_head_logits`` compares the two once."""

        logits = self._family_parts(getattr(self, "_head_family", None))[2].head_output.logits
        # HT2: the head's logits may be the LM head's column chunks: each device's shard is its chunks side by side
        per_chunk = [ttnn.get_device_tensors(tensor) for tensor in mtp_v2.logit_buffers(logits)]
        ranges = tuple(tuple(int(v) for v in r) for r in logits.vocab_ranges)
        if any(len(shards) != len(ranges) for shards in per_chunk):
            raise Qwen38ChainMTPLanesError(f"{[len(s) for s in per_chunk]} logits shards for vocabulary ranges {ranges}")
        rows = int(logits.global_shape[2])
        parts = []
        for device, (start, end) in enumerate(ranges):
            pieces = [ttnn.to_torch(shards[device], cq_id=cq_id) for shards in per_chunk]
            part = torch.cat([piece.reshape(-1, piece.shape[-1]) for piece in pieces], dim=1)
            parts.append(part[:rows, : end - start])
        order = sorted(range(len(ranges)), key=lambda i: ranges[i][0])
        if [ranges[i][0] for i in order] != [0] + [ranges[i][1] for i in order[:-1]]:
            raise Qwen38ChainMTPLanesError(f"vocabulary ranges {ranges} are not contiguous")
        return torch.cat([parts[i] for i in order], dim=1).to(torch.float32)

    def head_members(self) -> tuple[int, ...]:
        """LP1: the lanes of :meth:`read_head_logits`' rows, in row order (each lane's ``R`` rows in turn): the last
        batch head's family's lanes, or every lane for the all-lane batch (riders included). A subset family's rows
        are its lanes' only, so a lane's rows sit at its position here, not at its lane index."""

        return tuple(int(index) for index in self._family_parts(getattr(self, "_head_family", None))[0])

    def check_head_logits(self) -> None:
        """D14: :meth:`read_head_logits` against ``read_full_logits_rows`` of the same head (bitwise), once; raises on
        any difference. Runs on the main queue while the device is idle."""

        direct = self.read_head_logits(cq_id=0)
        traces = self._family_parts(getattr(self, "_head_family", None))[2]
        gathered = self.chain.sampling.read_full_logits_rows(traces.head_output.logits).to(torch.float32)
        if direct.shape != gathered.shape or not torch.equal(direct, gathered):
            raise Qwen38ChainMTPLanesError(
                f"the shard read of the head logits {tuple(direct.shape)} differs from the gather "
                f"{tuple(gathered.shape)}"
            )

    def release(self, index: int) -> None:
        """Lane ``index``'s pass loop dropped (nothing runs: the next import overwrites the state; its next seed
        rebuilds the verify buffers)."""

        lane = self.lane(index)
        lane.mtp.chain = None
        lane.mtp.step_written = False
        lane.chain.half = None  # a pending batch head completes without it (the head's decision: a rider)
        lane.owned = False
        lane.qb_home = None
        if lane.view is not None:
            lane.view.write(())  # its blocks go back to their owner: nothing of the lane reads them
        position = getattr(lane.state, "position", None)
        if int(getattr(position, "rope_shift", 0) or 0):
            # D22: an image request's lane returns to text (P 0, shift 0); a text lane's release writes nothing (as
            # before), its next import or batch ride sets the position
            position.reset(0, 0)


CLOBBER_CHECK = os.environ.get("QWEN38_MTP_LANE_CLOBBER_CHECK", "0") == "1"  # D15 diagnostic


def _device_snapshot(tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(shard).clone() for shard in ttnn.get_device_tensors(tensor)]


def _clobber_report(lane: int, position: int, before: list[torch.Tensor], tensor) -> None:
    """D15 diagnostic: the head's retained roots at the tail against their value right after the head."""

    after = _device_snapshot(tensor)
    equal = all(torch.equal(a, b) for a, b in zip(before, after))
    diff = max(float((a.float() - b.float()).abs().max()) for a, b in zip(before, after))
    print(
        json.dumps(
            {
                "event": "mtp_lane_clobber_check",
                "lane": lane,
                "position": int(position),
                "roots_equal": equal,
                "max_abs_diff": diff,
                "address": int(tensor.buffer_address()),
            }
        ),
        flush=True,
    )


def _tensor_key(tensor) -> tuple[str, int]:
    return mtp_v2._tensor_key(tensor)


def _dram_allocated_per_bank(mesh) -> int:
    return int(ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)
