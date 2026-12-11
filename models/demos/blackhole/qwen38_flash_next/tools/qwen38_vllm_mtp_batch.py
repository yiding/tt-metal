# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W20: MTP speculative decoding under vLLM at ``--max-num-seqs`` B in 2..4 (``Qwen38MTPBatchForCausalLM``).

``Qwen38ForCausalLM.initialize_vllm_model`` builds this class for a launch with ``--max-num-seqs`` above 1 and vLLM's
``mtp`` method (``--speculative-config '{"method": "mtp", "num_speculative_tokens": 4}'``), on the MTP chain opened
with ``Qwen38ChainMTPLanes(B)`` (``tools/qwen38_chain_mtp_lanes.py``): B lanes, each one B=1 MTP sequence with its own
generic, verify and draft states and its own captured B=1 pass-loop traces.

* **prefill**: as the batched MTP-off class (W15): each row's history through the chain's single stream
  (``Qwen38VLLMSequence.prefill``: the reuse rule, the streamed prefill, the first token: the device argmax, the
  server's host loop for a sampled row, or the logits), then the chain's state (and its MTP layer's) copied into a
  free lane for ``empty_slots[r]``.
* **per row, per lane: the one-sequence MTP class's cycle** (``qwen38_vllm_mtp``: ``Qwen38MTPDriver`` over the lane):
  the first step after a prefill is an ordinary decode the lane answers with its bootstrap pass; a verify row is one
  pass of the lane on ``[token, drafts]``; ``propose_draft_tokens`` returns each lane's assembled drafts per row
  (``num_valid`` 0 declines a row); a short commit rolls the lane back (``mtp_leave``). Greedy rows take the fused
  verify, sampled rows the split verify decided on the host with the request's own generator (``accept_pass``).
* **logits verifies** (M4 W35): the plan also offers vLLM's ``logits`` accept mode, so every request is speculable;
  a step with drafts and a row the id walk cannot certify (a logprobs request, a sampled request vLLM keeps on its
  host sampler) is a ``logits`` verify. Each live lane runs a *half pass*: the split head on its offered drafts
  ``[token, d_1 .. d_4]`` (one batch head over the lanes when every live lane is drafted), and the answer is every
  verify row's full-vocabulary logits. vLLM's accept walk decides (and computes the logprobs, from the raw logits, as
  vLLM does for spec decode); ``propose_draft_tokens`` then runs each lane's tail with that verdict (``count - 1``
  drafts accepted, then the committed token: the split decision written, the tail and the split draft) and offers
  the new drafts at once. A logprobs request therefore speculates like any other; its tokens are the verify form's.
* **id verifies with logprobs** (D14, default on; ``QWEN38_VLLM_MTP_ARGMAX_LOGPROBS=0``: off, every logprobs step
  the ``logits`` verify above): the class declares ``spec_argmax_logprobs``, so a step whose rows are all greedy and
  need the logits only for logprobs stays an ``argmax_ids`` verify with ``spec_logprobs`` (the step's
  ``max_num_logprobs``). The lanes run the batch head, write the head's own greedy decisions (the decisions vLLM's
  greedy walk takes on the same rows) and enqueue the tail and the draft at once; under them the host reads the
  head's logits rows on the second queue and computes every verify column's logprobs with vLLM's own
  ``Sampler.compute_logprobs`` / ``gather_logprobs`` (the formula and the rows of vLLM's logits walk), returned as
  ``VerifyOutput.logprobs``. No vLLM round trip sits between head and tail, and the gather and the logprobs leave the
  pass's critical path. A step the batch does not serve runs each lane's half pass with the host's greedy verdict.
  A step with a random row stays a ``logits`` verify (vLLM's draws).
* **host-sampled steps** (``sampling_params`` None, no row drafted: e.g. the first step after a logprobs request's
  prefill): each live lane runs the half pass on the placeholder drafts ``[token, 0, 0, 0, 0]`` and returns row 0's
  logits; the tail runs at the proposal with vLLM's draw (no draft accepted), or, when no proposal came, with the
  row's next step. The lanes keep no 1-row decode.
* ``slot_remap`` is applied once to the slot -> lane map; ``note_state_slots_moved`` is checked against it;
  ``release_request(slot)`` frees the lane.
* **the paged pool** (QWEN38_QSA_PAGED, the default at TP1 / TP2): a lane's QSA caches are the chain's pools (vLLM's
  KV pool) read through the lane's own page table, which holds the request's vLLM block ids. A prefill runs on the
  chain with the row's block ids; the admission writes them into the lane's table and copies the fixed-size state
  (no KV moves); every decode step syncs each live lane's table from vLLM's block table before its pass; a release
  points the lane at the null block. The chain's prefix reuse follows the batched class's rule (W14b,
  ``qwen38_vllm_batch``): the chain's last prefill's blocks are reused only while they still hold it.

Refused at B > 1 as with MTP off (W15): penalties (the frontend guard and again at prefill), grammars and token filters
with MTP (deferred device sampling is not declared).

**Images** (D22): served, unlike the plain lanes. Each prefill row takes its slice of the plugin's per-request
multimodal lists (``qwen38_vllm_vision.row_kwargs``) and prefills on the chain as the one-sequence class does (the host
tower for the images it writes, the image spans in the reuse key, no host swap); an image prompt under interleaving
interleaves like text (T15: the runner streams it; the tower at its first chunk, each piece its features' slice), or,
with ``QWEN38_STREAMED_IMAGES=0``, takes the whole-prompt route (its intermediate chunks compute nothing, its last
chunk prefills it whole). The
admission carries the prompt's rotary shift into the lane's position (``import_from_chain(rope_shift=)``: the lane's
B=1 traces and the batch pass read every RoPE row at ``P - S``); a release and a batch ride return it to 0. The
prefill returns each row's rope delta; a decode checks vLLM's per-row deltas against each lane's request
(:func:`check_lane_rope_deltas`).
"""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_vision as vllm_vision
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import (
    Qwen38ForCausalLM,
    Qwen38StepTiming,
    Qwen38VLLMError,
    Qwen38VLLMSamplingRow,
    intermediate_output,
    request_block_ids,
    sampling_request,
    sync_output_start,
)
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_batch import (
    MAX_BATCH,
    batch_request_refusal,
    interleaved_rows,
    row_values,
    sampling_row,
)
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_mtp import (
    ACCEPT_MODE,
    ACCEPT_MODE_LOGITS,
    MTP_DEPTH,
    PLACEHOLDER_TOKEN_ID,
    Qwen38MTPDriver,
    Qwen38MTPForCausalLM,
    Qwen38MTPRun,
    Qwen38MTPStats,
    mtp_spec_plan,
    spec_types,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import MAX_TOP_K
from models.demos.blackhole.qwen38_flash_next.ttnn.early_pass import (
    early_next_pass_from_env,
    lane_early_next_pass_from_env,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

logger = logging.getLogger("vllm.qwen38_flash_next.mtp_batch")

MTP_ROWS_DUMP_ENV = "QWEN38_D15_MTP_ROWS_DUMP"  # D15 diagnostic: a directory for the MTP layer's KV rows at release

BOOTSTRAP_DRAFT_TOKEN = 0  # the chat session's MTP_BOOTSTRAP_DRAFT_TOKEN: a restart pass's placeholder drafts


def mtp_lanes_extension(lanes: int) -> Any:
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_mtp_lanes import Qwen38ChainMTPLanes

    return Qwen38ChainMTPLanes(lanes)


# -- one lane's B=1 sequence view ----------------------------------------------------------------------------------------


class Qwen38MTPLaneSession:
    """What the pass loop's host side reads off a session: the committed ids (the request's history, the sampled
    acceptance's token history) and the PLE n-gram context, and ``chain`` (the lane's chain view)."""

    def __init__(self, chain: Any, committed: Sequence[int], ple_context: Any) -> None:
        self.chain = chain
        self.committed = [int(token) for token in committed]
        self.ple_context = ple_context

    def _forced_step(self, token_id: int) -> None:
        raise Qwen38ChatChainError("an MTP lane has no 1-row step (a settle never consumes t' in a lane)")


@dataclass
class Qwen38MTPLaneSequence:
    """``Qwen38VLLMSequence``'s fields the driver reads, for one lane."""

    session: Qwen38MTPLaneSession
    sampling_request: Any = None
    row_token: int | None = None
    failed: bool = False
    active: bool = True

    @property
    def chain(self) -> Any:
        return self.session.chain


class Qwen38MTPLaneDriver(Qwen38MTPDriver):
    """``Qwen38MTPDriver`` on one lane, plus what a batch needs beyond one sequence: the restart pass (a whole commit
    stays in verify mode and the next pass is fed the plugin's token with placeholder drafts) and the host-sampled
    half pass (``Qwen38MTPLaneChain.half_begin`` / ``half_complete``)."""

    # SL1 F2: a drained pass answering a ``logits`` verify of its own block (:meth:`_drained_half`)
    drained_half: Any = None

    @property
    def half(self) -> Any:
        return self.drained_half if self.drained_half is not None else self.chain.half

    @property
    def next_position(self) -> int:
        """The position of the token this lane consumes next."""

        half = self.half
        return self.position if half is None else half.position + 1

    def _check_token(self, token: int, position: int) -> None:
        half = self.half
        if half is not None:
            # a pending half pass: vLLM committed 1 .. 1 + k of its tokens (accepted drafts, then the token)
            if not half.position < position <= half.position + len(half.tokens):
                raise Qwen38ChatChainError(f"runner position {position} after a half pass at {half.position}")
            return
        if position != self.next_position:
            raise Qwen38ChatChainError(f"runner position {position} vs the lane's {self.next_position}")

    def resolve(self, token: int, position: int, count: int, *, sampled: bool | None = None) -> None:
        """Before a pass on ``token`` at ``position``: a pending half pass not completed at the proposal is completed
        here (its decision: the drafts up to ``position``, then ``token``: vLLM's verdict), then the last device pass's
        commit resolved: a short ``count`` rolls back (leave), a whole one stays in verify mode (the next pass's
        commit trace commits it). ``sampled`` (not None): a pass loop of the other form is left too."""

        self._require_live()
        self._check_token(token, position)
        half = self.half
        if half is not None:
            if half.batch:
                raise Qwen38ChatChainError("a batch half pass completes with its batch, not one lane")
            accepted = position - half.position - 1
            self.half_complete(token, accepted)
            count = accepted + 1  # the half pass's decision is the whole commit
        run = self.run
        if run is None:
            if self.chain.mtp.chain is not None:
                raise Qwen38ChatChainError("a lane pass loop without a pending pass")
            return
        if not 1 <= count <= len(run.rows):
            raise Qwen38ChatChainError(f"accepted count {count} for a pass of {len(run.rows)} rows")
        if run.emitted[count - 1] != token:
            raise Qwen38ChatChainError(f"token {token} at {position} is not the pass's emitted {list(run.emitted)}")
        if count < len(run.rows):
            self.stats.rollbacks += 1
            self.settle(count)
        elif sampled is not None and sampled != self.sampled:
            self.settle(count)  # the request changed form (host-routed at its prefill, sampled on the device now)

    def ordinary(self, token: int, position: int, count: int, decide: Any, spec_planner: Any = None) -> Qwen38MTPRun:
        """A drafter-answered ordinary decode: the bootstrap pass (1-row mode) or the restart pass (verify mode).
        ``spec_planner`` (D26): the device decides the new pass loop's split passes."""

        self.resolve(token, position, count, sampled=decide is not None)
        if self.run is None:
            return self.enter(token, position, decide, spec_planner)
        return self.restart(token, position)

    def restart(self, token: int, position: int) -> Qwen38MTPRun:
        """In verify mode after a whole commit: the next pass on ``[token, 0 .. 0]`` (the bootstrap's placeholder
        drafts; the plugin's token is the pass's ``t'``)."""

        run = self.run
        if token != run.next_tokens[0] or position != self.position:
            raise Qwen38ChatChainError(f"restart on {token} at {position}: the pass loop is at {run.next_tokens[0]}")
        try:
            self.session.committed.extend(run.rows)
            with self.chain.loop_guard():
                record = self.chain.mtp_restart([token] + [BOOTSTRAP_DRAFT_TOKEN] * self.drafts)
            self.run = self._run_from(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise
        self.offered = None
        self.stats.passes += 1
        self.stats.bootstraps += 1
        return self.run

    def _take_offered(self, token: int, drafts: Sequence[int], position: int) -> tuple[int, ...]:
        """A verify of the offered drafts (a prefix of them) is starting: :meth:`step`'s checks, the previous pass's
        rows committed to the session; returns the k drafts the device assembled (the verify block's columns)."""

        self._require_live()
        run, offered = self.run, self.offered
        drafts = tuple(int(value) for value in drafts)
        if self.half is not None or run is None or offered is None or not drafts:
            raise Qwen38ChatChainError(f"a verify of {len(drafts)} drafts the lane never offered")
        if token != run.next_tokens[0] or drafts != offered[: len(drafts)]:
            raise Qwen38ChatChainError(f"verify block {[token, *drafts]} is not the lane's next pass {list(run.next_tokens)}")
        if position != self.position:
            raise Qwen38ChatChainError(f"runner position {position} vs the lane's {self.position}")
        self.session.committed.extend(run.rows)
        self.run, self.offered = None, None
        return tuple(int(value) for value in run.next_tokens[1:])

    def half_begin(
        self,
        token: int,
        position: int,
        count: int,
        *,
        decide: Any,
        sampled: bool,
        drafts: Sequence[int] | None = None,
    ) -> Any:
        """A host-decided step: the half pass on ``token`` at ``position`` (``drafts``: a ``logits`` verify of the
        offered drafts; None: a host-sampled ordinary step on the placeholder drafts). Returns the half pass (its
        ``rows``: every verify row's fp32 logits)."""

        if drafts is not None and self.drained_step is not None:
            return self._drained_half(token, drafts, position)
        if drafts is None:
            self.resolve(token, position, count)
            run = self.run
            if run is not None:  # a whole commit: the half pass's commit trace commits it
                self.session.committed.extend(run.rows)
                self.run, self.offered = None, None
            fed = None
        else:
            fed = self._take_offered(token, drafts, position)
        opened = self.chain.mtp.chain is None
        try:
            half = self.chain.half_begin(
                token, position, self.session.ple_context, decide=decide, sampled=sampled, drafts=fed
            )
        except BaseException:
            self.sequence.failed = True
            raise
        if opened:  # the pass loop's form, for the device passes that may follow
            self.sampled = bool(sampled or decide is not None)
        if drafts is None:
            self.stats.one_row_steps += 1
        return half

    def _drained_half(self, token: int, drafts: Sequence[int], position: int) -> Any:
        """SL1 F2: a ``logits`` verify of the block a drained (D42) pass already ran: a request arrived after the
        plugin's gate answered and made this step host-decided (a host-sampled or logprobs neighbour). The pass is not
        run again: its rows answer as one-hot logits of its columns (``-inf`` elsewhere), on which vLLM's accept walk
        (greedy, or sampled: every temperature / top-k / top-p keeps a one-hot row) takes exactly the drained pass's
        decision, ``accepted`` drafts then ``t'``, a decision the device already made (greedy: the argmaxes; a
        device-accept sampled loop: its exact speculative sample). :meth:`half_complete` then adopts the pass."""

        drafts = tuple(int(value) for value in drafts)
        if (int(token), drafts, int(position)) != self.drained_step:
            raise Qwen38ChatChainError(
                f"lane verify block {[token, *drafts]} at {position} is not the drained pass's {self.drained_step}"
            )
        run = self.run
        width = self.drafts + 1
        rows = torch.full((width, VOCAB_SIZE), float("-inf"), dtype=torch.float32)
        last = int(run.emitted[-1])
        for column in range(width):
            value = int(run.argmaxes[column]) if column < len(run.argmaxes) else last
            if column < len(run.emitted):
                value = int(run.emitted[column])
            elif not 0 <= value < TOKENIZER_SIZE:
                value = last  # past the decision: any real token (the walk stops at column len(emitted) - 1)
            rows[column, value] = 0.0
        tokens = (int(token), *drafts)
        self.drained_half = Qwen38MTPDrainedHalf(
            position=int(position), token=int(token), tokens=tokens, drafts=drafts, rows=rows, logits=rows[0].clone()
        )
        self.early["drained_half"] += 1
        return self.drained_half

    def half_complete(self, chosen: int, accepted: int = 0) -> Qwen38MTPRun:
        """The pending half pass's tail with vLLM's verdict: ``accepted`` drafts, then ``chosen``."""

        if self.drained_half is not None:
            # SL1 F2: the drained pass is the step's pass; vLLM's walk on its one-hot rows took its decision
            run, self.drained_half = self.run, None
            if (int(accepted), int(chosen)) != (len(run.emitted) - 1, int(run.emitted[-1])):
                self.sequence.failed = True
                raise Qwen38ChatChainError(
                    f"verdict ({accepted}, {chosen}) on a drained pass that emitted {list(run.emitted)}"
                )
            self.drained_step = None
            self.offered = None
            self.stats.passes += 1
            return run
        half = self.chain.half
        try:
            record = self.chain.half_complete(chosen, accepted)
        except BaseException:
            self.sequence.failed = True
            raise
        return self._adopt_half(half, record, int(chosen), int(accepted))

    def _adopt_half(self, half: Any, record: Any, chosen: int, accepted: int) -> Qwen38MTPRun:
        next_tokens = tuple(int(value) for value in self.chain.mtp.chain.next_tokens)
        argmaxes = tuple(int(value) for value in record.argmaxes[: self.drafts + 1])
        drafts = tuple(int(value) for value in half.drafts[:accepted]) if accepted else ()
        if next_tokens[0] != chosen:
            raise Qwen38ChatChainError(f"next pass tokens {next_tokens} do not start at the chosen {chosen}")
        self.run = Qwen38MTPRun(half.position, (half.token, *drafts), (*drafts, chosen), argmaxes, next_tokens)
        self.offered = None
        self.stats.passes += 1
        return self.run

    def begin_batch_half(self, token: int, drafts: Sequence[int], position: int) -> None:
        """A ``logits`` verify of the offered drafts in a batch head (``Qwen38ChainMTPLanes.run_batch_head``)."""

        self._take_offered(token, drafts, position)

    def end_batch_half(self, half: Any, record: Any, chosen: int, accepted: int) -> Qwen38MTPRun:
        try:
            run = self._adopt_half(half, record, chosen, accepted)
        except BaseException:
            self.sequence.failed = True
            raise
        if int(record.tokens[0]) != half.token or int(record.accepted) != accepted:
            self.sequence.failed = True
            raise Qwen38ChatChainError(f"batch pass record {record.tokens} / {record.accepted} vs the half pass's")
        return run

    def batch_steppable(self, token: int, drafts: Sequence[int], position: int) -> bool:
        """Whether :meth:`step` on these arguments would run a plain pass (what a batch pass takes over)."""

        run, offered = self.run, self.offered
        if self.sequence.failed or not self.sequence.active or self.half is not None:
            return False
        if self.drained_step is not None:
            return False  # D42: a drained pass; the lane's own step takes it
        if run is None or offered is None or position != self.position or token != run.next_tokens[0]:
            return False
        drafts = tuple(int(value) for value in drafts)
        return bool(drafts) and drafts == offered[: len(drafts)]

    def begin_batch_step(self, token: int, drafts: Sequence[int], position: int) -> None:
        """:meth:`step` up to its device pass (the batch pass runs every lane's): the checks, the previous pass's rows
        committed to the session."""

        if not self.batch_steppable(token, drafts, position):
            raise Qwen38ChatChainError(f"lane pass on {[token, *drafts]} at {position} is not a plain verify step")
        if self.prelaunched:
            self.prelaunched = False  # D42: the rows went to the session at the prelaunch (Qwen38MTPLanes.prelaunch)
        else:
            self.session.committed.extend(self.run.rows)

    def end_batch_step(self, record: Any, token: int, position: int) -> Qwen38MTPRun:
        try:
            self.run = self._run_from(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise
        self.offered = None
        self.stats.passes += 1
        return self.run

    def drop(self) -> None:
        """The request's lane is released: nothing runs (the next import overwrites the lane)."""

        self.run, self.offered, self.prelaunched, self.drained_step = None, None, False, None
        self.drained_half = None


@dataclass
class Qwen38MTPDrainedHalf:
    """SL1 F2: the half pass a drained pass answers a ``logits`` verify with (``Qwen38MTPLaneDriver._drained_half``):
    the fields the adapter reads of a lane's half pass."""

    position: int
    token: int
    tokens: tuple
    drafts: tuple
    rows: torch.Tensor
    logits: torch.Tensor
    batch: bool = False


@dataclass
class Qwen38MTPLaneOwner:
    """The request decoding in a lane: its vLLM slot, its driver (session, pass loop, stats), its sampling request
    (None: greedy or host-sampled) and timing."""

    slot: int
    lane: int
    driver: Qwen38MTPLaneDriver
    request: Any = None
    prompt_tokens: int = 0
    block_ids: tuple = ()  # paged: the request's vLLM block ids (its lane's table)
    rope_delta: int = 0  # D22: the request's MRoPE delta (0 for text), what vLLM's decode rope deltas must carry
    rope_shift: int = 0  # D22: the rotary shift its lane's position carries (0 for text)
    admission: dict = field(default_factory=dict)
    timing: Qwen38StepTiming = field(default_factory=Qwen38StepTiming)
    steps: int = 0
    host_steps: int = 0
    logits_steps: int = 0  # W35: logits verifies of its drafts (vLLM's accept walk decides)
    logprob_steps: int = 0  # D14: argmax_ids verifies answering its logprobs


class Qwen38MTPLanes:
    """The vLLM slot -> lane bookkeeping over the chain's MTP lanes extension (``Qwen38ChainMTPLanes``, or the
    no-device tests' stand-in: ``lanes``, ``lane(i).chain``, ``import_from_chain(i, position, rope_shift=)``,
    ``release(i)``). A slot remap moves only the slot -> lane map: each request's rotary shift stays in its lane's
    position and its rope delta with its owner."""

    def __init__(self, ext: Any, *, drafts: int = MTP_DEPTH, clock: Any = time.perf_counter) -> None:
        self.ext = ext
        self.lanes = int(ext.lanes)
        self.drafts = drafts
        self.clock = clock
        self.owners: list[Qwen38MTPLaneOwner | None] = [None] * self.lanes
        self.slot_lane: list[int | None] = [None] * self.lanes
        self.last_moves: dict[int, int] | None = None
        self.failed = False

    @property
    def paged(self) -> bool:
        return bool(getattr(self.ext, "paged", False))

    @property
    def paging(self) -> Any:
        """The pool's geometry (paged lanes), else None."""

        return self.ext.model.paged_chain.paging if self.paged else None

    def sync_blocks(self, slot: int, block_ids: Sequence[int], position: int, rows: int) -> bool:
        """Paged: slot ``slot``'s lane table from the request's block ids before a pass writing ``rows`` rows at
        ``position`` (``Qwen38ChainMTPLanes.sync_blocks``)."""

        owner = self.owner_of(slot)
        try:
            written = self.ext.sync_blocks(owner.lane, block_ids, position, rows)
        except BaseException:
            self.failed = True
            raise
        owner.block_ids = tuple(int(b) for b in block_ids)
        return written

    def lane_of(self, slot: int) -> int | None:
        if not 0 <= slot < self.lanes:
            raise Qwen38VLLMError(f"vLLM slot {slot} outside the {self.lanes} lanes")
        return self.slot_lane[slot]

    def owner_of(self, slot: int) -> Qwen38MTPLaneOwner | None:
        lane = self.lane_of(slot)
        return None if lane is None else self.owners[lane]

    def active_lanes(self) -> list[int]:
        return [lane for lane, owner in enumerate(self.owners) if owner is not None]

    def free_lane(self) -> int:
        for lane, owner in enumerate(self.owners):
            if owner is None:
                return lane
        raise Qwen38VLLMError(f"no free lane: owners {[o.slot if o else None for o in self.owners]}")

    def apply_remap(self, remap: Sequence[int] | None) -> dict[int, int]:
        """``remap[i] = j``: slot i takes slot j's state, applied once; returns the moves ``{old: new}``."""

        if remap is None:
            self.last_moves = {}
            return {}
        remap = [int(value) for value in remap]
        if sorted(remap) != list(range(self.lanes)):
            raise Qwen38VLLMError(f"slot_remap must be a permutation of the {self.lanes} slots, got {remap}")
        moves = {old: new for new, old in enumerate(remap) if old != new}
        self.slot_lane = [self.slot_lane[old] for old in remap]
        for slot, lane in enumerate(self.slot_lane):
            if lane is not None:
                self.owners[lane].slot = slot
        self.last_moves = moves
        return moves

    def check_moves(self, moves: dict[int, int]) -> None:
        moves = {int(old): int(new) for old, new in dict(moves).items()}
        if self.last_moves is None or moves != self.last_moves:
            raise Qwen38VLLMError(
                f"note_state_slots_moved {moves} is not the permutation the last decode applied ({self.last_moves})"
            )
        self.last_moves = None

    def admit(
        self,
        slot: int,
        sequence: Any,
        *,
        request: Any = None,
        block_ids: Sequence[int] | None = None,
        rope_shift: int = 0,
        rope_delta: int = 0,
    ) -> Qwen38MTPLaneOwner:
        """The chain's state after ``sequence``'s prefill into a free lane for vLLM slot ``slot`` (paged: the request's
        ``block_ids``, default the chain's table, become the lane's table). D22: ``rope_shift`` (an image prompt's
        rotary shift, ``qwen38_vllm_vision.admission_rope_shift``; 0 for text) goes with the state into the lane's
        position; ``rope_delta`` (the prompt's MRoPE delta) is what the request's decode rope deltas must carry."""

        if self.lane_of(slot) is not None:
            raise Qwen38VLLMError(f"slot {slot} already decodes in lane {self.slot_lane[slot]}")
        lane = self.free_lane()
        session = sequence.session
        position = len(session.committed)
        started = self.clock()
        if self.paged and block_ids is None:
            block_ids = sequence.chain.built_target.model.paged_chain.page_table.block_ids
        try:
            if self.paged:
                moved = self.ext.import_from_chain(lane, position, block_ids, rope_shift=int(rope_shift))
            else:
                moved = self.ext.import_from_chain(lane, position, rope_shift=int(rope_shift))
        except BaseException:
            self.failed = True
            raise
        view = self.ext.lane(lane).chain
        lane_sequence = Qwen38MTPLaneSequence(
            Qwen38MTPLaneSession(view, session.committed, session.ple_context), sampling_request=request
        )
        driver = Qwen38MTPLaneDriver(lane_sequence, drafts=self.drafts)
        owner = Qwen38MTPLaneOwner(
            slot=slot,
            lane=lane,
            driver=driver,
            request=request,
            prompt_tokens=position,
            block_ids=tuple(int(b) for b in block_ids) if self.paged else (),
            rope_delta=int(rope_delta),
            rope_shift=int(rope_shift),
            admission=dict(moved, lane=lane, position=position),
        )
        if rope_shift or rope_delta:
            owner.admission.update(rope_shift=int(rope_shift), rope_delta=int(rope_delta))
        owner.admission["admit_s"] = round(self.clock() - started, 4)
        self.owners[lane] = owner
        self.slot_lane[slot] = lane
        return owner

    @property
    def batch_enabled(self) -> bool:
        return getattr(self.ext, "batch_traces", None) is not None

    def step_batch(self, steps: dict[int, tuple[int, Sequence[int], int]]) -> dict[int, Qwen38MTPRun] | None:
        """Stage 2: ``steps`` = ``{lane: (token, drafts, position)}``, each a plain verify step of the lane's driver,
        as one batch pass (``Qwen38ChainMTPLanes.run_batch``); None (nothing ran) when the batch does not serve them:
        batching off, fewer than two lanes, a lane not in a plain step, or an owned lane outside ``steps``."""

        if not self.batch_enabled or len(steps) < 2:
            return None
        for lane, owner in enumerate(self.owners):
            if (owner is None) != (lane not in steps):
                return None
            if owner is not None and not owner.driver.batch_steppable(*steps[lane]):
                return None
        if not self.ext.batch_ready(list(steps)):
            return None
        drivers = {lane: self.owners[lane].driver for lane in steps}
        for lane, (token, drafts, position) in steps.items():
            drivers[lane].begin_batch_step(token, drafts, position)
        try:
            records = self.ext.run_batch(list(steps))
        except BaseException:
            self.failed = True
            for driver in drivers.values():
                driver.sequence.failed = True
            raise
        return {
            lane: drivers[lane].end_batch_step(records[lane], steps[lane][0], steps[lane][2]) for lane in steps
        }

    # -- D42: the early next batch pass

    @property
    def prelaunched(self) -> tuple[int, ...] | None:
        """The lanes of the prelaunched batch pass, or (SL1 F2) the one lane whose own pass is prelaunched (None:
        none)."""

        batch = getattr(self.ext, "batch_prelaunched", None)
        if batch is not None:
            return batch
        lane = self.lane_prelaunched
        return None if lane is None else (lane,)

    @property
    def lane_prelaunched(self) -> int | None:
        """SL1 F2: the lane whose own B=1 pass is prelaunched (no batch pass is; None: none)."""

        if getattr(self.ext, "batch_prelaunched", None) is not None:
            return None
        for lane, owner in enumerate(self.owners):
            if owner is not None and owner.driver.prelaunched:
                return lane
        return None

    def prelaunch_refusal(self, lanes: Sequence[int]) -> str | None:
        """Why the next batch pass of ``lanes`` (every owned lane, each after a batch verify pass) cannot be
        prelaunched now (None: it can). SL1 F2: one lane (the only owned one, after its own verify pass): its own next
        pass (``Qwen38MTPDriver.prelaunch_refusal``)."""

        lanes = sorted(int(lane) for lane in lanes)
        if self.failed:
            return "lanes"
        if lanes != self.active_lanes():
            return "lane set"
        if len(lanes) == 1:
            driver = self.owners[lanes[0]].driver
            if not hasattr(driver.chain, "mtp_prelaunch_refusal"):
                return "lanes"
            if driver.half is not None:
                return "pass loop state"
            return driver.prelaunch_refusal()
        if not hasattr(self.ext, "prelaunch_batch"):
            return "lanes"
        for lane in lanes:
            driver = self.owners[lane].driver
            if driver.sequence.failed or not driver.sequence.active or driver.half is not None:
                return "pass loop state"
            if driver.run is None or driver.offered is not None or driver.prelaunched or driver.drained_step is not None:
                return "pass loop state"
            if not driver.pass_fits(driver.position):
                return "no room"
        return self.ext.prelaunch_refusal(lanes)

    def prelaunch(self, lanes: Sequence[int]) -> None:
        """The next batch pass's first part now (``Qwen38ChainMTPLanes.prelaunch_batch``); each lane's last pass rows
        go to its session first, as ``begin_batch_step`` does."""

        lanes = sorted(int(lane) for lane in lanes)
        why = self.prelaunch_refusal(lanes)
        if why is not None:
            raise Qwen38ChatChainError(f"lanes {lanes}: the next batch pass cannot be prelaunched: {why}")
        if len(lanes) == 1:
            # SL1 F2: the lane's own next pass (its rows to its session, the chain's prelaunch in the lane's view)
            try:
                self.owners[lanes[0]].driver.prelaunch()
            except BaseException:
                self.failed = True
                raise
            return
        drivers = [self.owners[lane].driver for lane in lanes]
        try:
            for driver in drivers:
                driver.session.committed.extend(driver.run.rows)
                driver.prelaunched = True
            self.ext.prelaunch_batch(lanes)
        except BaseException:
            self.failed = True
            for driver in drivers:
                driver.sequence.failed = True
            raise

    def drain(self) -> list[int]:
        """The prelaunched batch pass completed (``drain_batch``): each lane holds it as a drained pass that its own
        step on that block takes (``Qwen38MTPDriver.drained_step``). SL1 F2: a lane's own prelaunched pass likewise
        (``Qwen38MTPDriver.drain``). Returns the lanes drained."""

        lane = self.lane_prelaunched
        if lane is not None:
            try:
                self.owners[lane].driver.drain()
            except BaseException:
                self.failed = True
                raise
            return [lane]
        lanes = self.prelaunched
        if lanes is None:
            return []
        try:
            records = self.ext.drain_batch()
            for lane in lanes:
                driver = self.owners[lane].driver
                driver.prelaunched = False
                driver.adopt_drained(records[lane], driver.run.next_tokens[0], len(driver.session.committed))
        except BaseException:
            self.failed = True
            raise
        return list(lanes)

    def head_batch(
        self, steps: dict[int, tuple[int, Sequence[int], int]], *, gather: bool = True
    ) -> dict[int, Any] | None:
        """W35: ``steps`` as :meth:`step_batch`'s, as one batch *head* (a ``logits`` verify:
        ``Qwen38ChainMTPLanes.run_batch_head``); each lane then holds a batch half pass until
        :meth:`complete_batch`. None (nothing ran) when the batch does not serve them."""

        if not self.batch_enabled or len(steps) < 2 or not hasattr(self.ext, "run_batch_head"):
            return None
        for lane, owner in enumerate(self.owners):
            if (owner is None) != (lane not in steps):
                return None
            if owner is not None and not owner.driver.batch_steppable(*steps[lane]):
                return None
        if not self.ext.batch_head_ready(list(steps)):
            return None
        drivers = {lane: self.owners[lane].driver for lane in steps}
        for lane, (token, drafts, position) in steps.items():
            drivers[lane].begin_batch_half(token, drafts, position)
        try:
            if gather:
                return self.ext.run_batch_head(list(steps))
            return self.ext.run_batch_head(list(steps), gather=False)
        except BaseException:
            self.failed = True
            for driver in drivers.values():
                driver.sequence.failed = True
            raise

    def batch_pending(self) -> dict[int, Any]:
        """The owned lanes holding a batch half pass: ``{lane: half}``."""

        pending = {}
        for lane, owner in enumerate(self.owners):
            half = None if owner is None else owner.driver.half
            if half is not None and half.batch:
                pending[lane] = half
        return pending

    def complete_batch(
        self, decisions: dict[int, tuple[int, int]], *, under_tail: Any = None
    ) -> dict[int, Qwen38MTPRun]:
        """The pending batch pass's tail with vLLM's verdicts ``{lane: (accepted, chosen)}``: one per owned lane in
        it. ``under_tail``: ``Qwen38ChainMTPLanes.complete_batch``'s (D14)."""

        halves = self.batch_pending()
        if set(halves) != set(decisions):
            self.failed = True
            raise Qwen38ChatChainError(f"batch half pass of lanes {sorted(halves)}: decisions for {sorted(decisions)}")
        try:
            decided = {lane: tuple(decision) for lane, decision in decisions.items()}
            if under_tail is None:
                records = self.ext.complete_batch(decided)
            else:
                records = self.ext.complete_batch(decided, under_tail=under_tail)
        except BaseException:
            self.failed = True
            raise
        return {
            lane: self.owners[lane].driver.end_batch_half(halves[lane], records[lane], decisions[lane][1], decisions[lane][0])
            for lane in decisions
        }

    def release(self, slot: int) -> Qwen38MTPLaneOwner | None:
        lane = self.lane_of(slot)
        if lane is None:
            return None
        if self.prelaunched is not None and not self.failed:
            self.drain()  # D42: the batch pass's other lanes keep their pass
        owner = self.owners[lane]
        self.owners[lane] = None
        self.slot_lane[slot] = None
        owner.driver.drop()
        self.ext.release(lane)
        return owner


def check_lane_rope_deltas(rope_deltas_all_users: Any, owners: dict[int, Qwen38MTPLaneOwner]) -> None:
    """D22, ``check_rope_deltas`` per row: the plugin's decode rope deltas (None between steps of the same requests;
    else one per row, in the row order the slot remap gave) must be each live row's request delta, the prefill's,
    whose rotary shift its lane's position carries (0 for text). Rows past the list (padding) are not checked."""

    if rope_deltas_all_users is None:
        return
    deltas = [int(delta) for delta in torch.as_tensor(rope_deltas_all_users).reshape(-1).tolist()]
    for row, owner in sorted(owners.items()):
        if row < len(deltas) and deltas[row] != owner.rope_delta:
            raise Qwen38VLLMError(
                f"decode rope delta {deltas[row]} of row {row} (slot {owner.slot}, lane {owner.lane}) vs its request's "
                f"{owner.rope_delta} (the lane's device position carries the prefill's rotary shift {owner.rope_shift})"
            )


def _row_block(values: Any, name: str, rows: int, width: int) -> list[list[int]]:
    tensor = torch.as_tensor(values)
    if tensor.dim() == 1 and width == 1:
        tensor = tensor.reshape(-1, 1)
    if tensor.dim() != 2 or tensor.shape[0] < rows or tensor.shape[1] != width:
        raise Qwen38VLLMError(f"{name} must be [rows >= {rows}, {width}], got {tuple(tensor.shape)}")
    return [[int(value) for value in tensor[row].tolist()] for row in range(rows)]


class Qwen38MTPBatchForCausalLM(Qwen38ForCausalLM):
    """The vLLM adapter at ``--max-num-seqs`` B > 1 with MTP: B MTP lanes (module docstring)."""

    model_capabilities = dict(Qwen38ForCausalLM.model_capabilities)

    def __init__(self, sequence: Any, *, lanes: Any = None, lane_device: Any = None, **kwargs: Any) -> None:
        super().__init__(sequence, **kwargs)
        # M4 W18: no presence penalty here, so a chunk may run its plan's alignment steps before the request begins
        sequence.defer_alignment = False
        self.lanes = Qwen38MTPLanes(lane_device if lane_device is not None else lanes, drafts=self.mtp_depth())
        self.tt_supported_decode_batch_sizes = [self.lanes.lanes]
        # D42: the plugin's early_next_pass gate on each batch verify (QWEN38_EARLY_NEXT_PASS: on at TP2)
        self.early_next_pass = early_next_pass_from_env()
        # SL1 F2: also when a single lane is live (its own pass; QWEN38_LANE_EARLY_NEXT_PASS: on at TP2)
        self.lane_early_next_pass = self.early_next_pass and lane_early_next_pass_from_env()
        self.early: Counter = Counter()
        if self.early_next_pass:
            self.model_capabilities = {**self.model_capabilities, "supports_early_next_pass": True}
        # Sampled rows (top_k in [1, 32]) are the server's host loop and the host-decided split verify, as at B=1.
        if self.settings is None or self.settings.device_sampler:
            self.model_capabilities["max_device_top_k"] = MAX_TOP_K
        self.counters = {
            "host_steps": 0,
            "ordinary_steps": 0,
            "verify_steps": 0,
            "batch_steps": 0,
            "logits_steps": 0,  # W35: logits verifies (vLLM's accept walk decides; the tails run at the proposal)
            "logits_batch_steps": 0,
            "logprob_steps": 0,  # D14: argmax_ids verifies answering logprobs (spec_argmax_logprobs)
            "logprob_batch_steps": 0,
            "logprob_argmax_mismatch": 0,  # columns whose device argmax differs from the host's (must stay 0)
            "logprob_under_tail_ms": 0.0,
        }
        # D14: answer the logprobs of an all-greedy verify with its ids (default on)
        if os.environ.get("QWEN38_VLLM_MTP_ARGMAX_LOGPROBS", "1") != "0":
            self.model_capabilities["spec_argmax_logprobs"] = True
        self.head_logits_checked = False
        # Paged: the request the chain last prefilled (its lane owner) and its blocks; the chain's prefix may be
        # reused while that request lives, or after it while no lane has been handed one of its blocks (W14b's rule).
        self.chain_owner: Qwen38MTPLaneOwner | None = None
        self.chain_blocks: tuple = ()
        self.chain_blocks_clobbered = False

    @property
    def paged(self) -> bool:
        return self.lanes.paged

    def chain_prefix_reusable(self) -> bool:
        """Whether the chain's prefix (in :attr:`chain_blocks`) may serve the next prefill (always on flat lanes)."""

        if not self.paged or (self.chain_owner is None and not self.chain_blocks):
            return True
        if self.chain_owner is not None and any(owner is self.chain_owner for owner in self.lanes.owners):
            return True
        return not self.chain_blocks_clobbered

    @classmethod
    def mtp_depth(cls) -> int:
        return MTP_DEPTH

    @classmethod
    def spec_plan(cls, vllm_config: Any, max_num_seqs: int, requested_k: int) -> Any:
        return mtp_spec_plan(vllm_config, max_num_seqs, requested_k, logits=True)

    @classmethod
    def lanes_extension(cls, max_batch_size: int) -> Any:
        return mtp_lanes_extension(max_batch_size)

    # -- prefill

    def _row_request(self, sampling_params: Any, row: int) -> tuple[Any, str]:
        if sampling_params is None:
            return None, "vllm-host"
        request = sampling_request(sampling_row(sampling_params, row))
        return request, "greedy" if request is None else "host-loop"

    def prefill_forward(
        self,
        *,
        tokens: torch.Tensor,
        prompt_lens: Any,
        start_pos: Any = None,
        page_table: Any = None,
        kv_cache: Any = None,
        enable_trace: bool = False,
        empty_slots: Any = None,
        sampling_params: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Each row's history through the chain's single stream, its first token (or logits) from the chain, then
        the chain's state copied into a free lane for slot ``empty_slots[r]``."""

        if self.lanes.prelaunched is not None and not self.lanes.failed:
            self.early["drained_prefill"] += 1
            self.lanes.drain()  # D42: a request that arrived after the gate answered
        if tokens.dim() != 2 or not 1 <= tokens.shape[0] <= self.lanes.lanes:
            raise Qwen38VLLMError(f"prefill tokens must be [rows <= {self.lanes.lanes}, T], got {tuple(tokens.shape)}")
        if kwargs.get("stage_inputs") is not None:
            raise Qwen38VLLMError("stage inputs are not declared")
        rows = int(tokens.shape[0])
        ends = row_values(prompt_lens, "prompt_lens", rows)[:rows]
        starts = [0] * rows if start_pos is None else row_values(start_pos, "start_pos", rows)[:rows]
        slots = list(range(rows)) if empty_slots is None else row_values(empty_slots, "empty_slots", rows)[:rows]
        if len(set(slots)) != rows or any(not 0 <= slot < self.lanes.lanes for slot in slots):
            raise Qwen38VLLMError(f"empty_slots {slots} must name {rows} distinct slots of {self.lanes.lanes}")
        for start, end in zip(starts, ends):
            if not 0 <= start < end <= tokens.shape[1]:
                raise Qwen38VLLMError(f"prefill span [{start}, {end}) outside tokens {tuple(tokens.shape)}")
        histories = [tokens[row, : ends[row]].tolist() for row in range(rows)]
        wholes = interleaved_rows(tokens, kwargs, ends)
        plans, visions = [], []
        for row, history in enumerate(histories):
            if sampling_params is not None:
                why = batch_request_refusal(sampling_row(sampling_params, row))
                if why is not None:
                    raise Qwen38VLLMError(why)
            plans.append(self._row_request(sampling_params, row))
            # D22: the row's images (its slice of the plugin's per-request multimodal lists), checked against its
            # whole sequence (an interleaved chunk's placeholders are the whole prompt's); the tower runs at its prefill
            try:
                visions.append(
                    vllm_vision.vision_inputs(
                        history if wholes is None else wholes[row],
                        vllm_vision.row_kwargs(kwargs, row, rows),
                        self.vision_encoder,
                    )
                )
            except vllm_vision.Qwen38VLLMVisionError as error:
                raise Qwen38VLLMError(f"prefill row {row}: {error}") from error
        self._note_trace_mode(enable_trace)
        if wholes is not None:
            self.sequence.note_prefill_rows(list(zip(wholes, starts)))
        outputs, deltas = [], []
        for row, (history, slot, (request, route), vision) in enumerate(zip(histories, slots, plans, visions)):
            if self.lanes.lane_of(slot) is not None:
                self.release_request(slot)  # a re-prefill of a request that decodes in a lane: its lane is superseded
            interleave_vision = vision is not None and wholes is not None and self.sequence.streams_images
            if vision is not None and wholes is not None and not interleave_vision:
                # D22 (QWEN38_STREAMED_IMAGES=0: the chunk driver, no pass boundaries): an image prompt takes the
                # whole-prompt route: its intermediate chunks compute nothing (no token, no lane); its last chunk
                # prefills the whole prompt. T15 (streamed images): it interleaves like text (prefill_chunk below).
                if ends[row] < len(wholes[row]):
                    logger.info(
                        "qwen38 MTP lanes: chunk [%d, %d) of a %d-token image prompt (slot %d): deferred to its last "
                        "chunk (an image prompt prefills whole)",
                        starts[row], ends[row], len(wholes[row]), slot,
                    )  # fmt: skip
                    outputs.append(intermediate_output(route))
                    deltas.append(0)
                    continue
                if self.sequence.partial is not None:
                    logger.info(
                        "qwen38 interleave: an image prompt prefills over the one under way (%d of %d tokens "
                        "computed): that one starts over at its next chunk",
                        len(self.sequence.session.committed), len(self.sequence.partial.tokens),
                    )  # fmt: skip
                    self.sequence.partial = None  # prefill_chunk's rule for a prompt ending in its chunk
            started = time.perf_counter()
            block_ids = None
            if self.paged:
                block_ids = request_block_ids(page_table, self.lanes.paging, row)
                if block_ids is None:
                    raise Qwen38VLLMError("a paged batched prefill without vLLM's block table")
            reuse = self.sequence.prefix_reuse
            if not self.chain_prefix_reusable():
                self.sequence.prefix_reuse = False  # the chain's blocks were handed to another request
            swap = self.sequence.swap  # M4 W19: the row's staged swap load and armed points
            self.sequence.swap_request = None if swap is None else swap.request_for_slot(slot)
            try:
                if wholes is not None and (vision is None or interleave_vision):
                    residue = self.sequence.prefill_chunk(
                        wholes[row], starts[row], ends[row], request, block_ids=block_ids, vision=vision
                    )
                elif block_ids is None:
                    residue = self.sequence.prefill(history, request, vision)
                else:
                    residue = self.sequence.prefill(history, request, vision, block_ids=block_ids)
            except vllm_vision.Qwen38VLLMVisionError as error:
                raise Qwen38VLLMError(str(error)) from error
            finally:
                self.sequence.prefix_reuse = reuse
                self.sequence.swap_request = None
            if wholes is not None and residue is None:
                # M4 W18: a chunk that ends before its prompt does: no token, no lane (the next chunk prefills on)
                self.sequence.release()
                if self.sequence.partial is not None:
                    deferred = self.sequence.partial.deferred
                    if deferred is None:
                        # the chain's state is the prompt under way: no lane's prefix (its blocks are the request's own)
                        self.chain_owner, self.chain_blocks, self.chain_blocks_clobbered = None, (), False
                    else:
                        # M4 W30: the reused pages sit in the chain's old blocks until they move: watched (a lane
                        # handed one of them clears the reuse at the request's next chunk)
                        self.chain_blocks = tuple(deferred)
                outputs.append(intermediate_output(route))
                deltas.append(0)
                continue
            if route == "greedy":
                output = torch.tensor([[self.sequence.read_token()]], dtype=torch.int32)
            elif route == "host-loop":
                output = torch.tensor([[self.sequence.sample(residue)]], dtype=torch.int32)
            else:
                output = self.sequence.read_logits(residue)
            prefill_s = time.perf_counter() - started
            record = self.sequence.last_prefill
            rope_delta = int(self.sequence.rope_delta)  # the prompt's MRoPE delta (0 for text)
            rope_shift = vllm_vision.admission_rope_shift(vision, len(self.sequence.session.committed))
            if vision is not None:
                self._log_vision(history, vision, record)
            self.sequence.release()  # the chain holds no request: the lane decodes it from here
            owner = self.lanes.admit(
                slot, self.sequence, request=request, block_ids=block_ids, rope_shift=rope_shift, rope_delta=rope_delta
            )
            if self.paged:
                self.chain_owner, self.chain_blocks, self.chain_blocks_clobbered = owner, tuple(block_ids), False
            owner.timing.prefill_s = prefill_s
            owner.timing.last_return = time.perf_counter()
            owner.admission.update(prefill_s=round(prefill_s, 4), reuse=record.reuse, reused=record.prefix_reused)
            if vision is not None:
                owner.admission.update(images=len(vision.images), tower_s=round(vision.tower_s, 4))
            logger.info(
                "qwen38 MTP lane admission: slot %d, %d tokens (%s %d reused), route %s, prefill %.3f s, %s",
                slot,
                record.prompt_tokens,
                record.reuse,
                record.prefix_reused,
                route,
                prefill_s,
                owner.admission,
            )
            outputs.append(output)
            deltas.append(rope_delta)
        if sampling_params is None:
            out = torch.cat([output.reshape(1, 1, VOCAB_SIZE) for output in outputs], dim=0)
        else:
            out = torch.cat([output.reshape(1, 1) for output in outputs], dim=0)
        if self.mrope:
            return out, torch.tensor(deltas, dtype=torch.long)  # D22: each row's delta (0 for text)
        return out

    # -- decode

    def _decide(self, owner: Qwen38MTPLaneOwner, kind: str) -> Any:
        if kind != "sampled":
            return None
        request = owner.request
        if request is None:
            raise Qwen38ChatChainError("a sampled row without a sampling request")
        request.mtp_drafting = "drafted"
        return partial(sampling_step.accept_pass, owner.driver.session, request, request.prompt_tokens)

    def _spec_planner(self, owner: Qwen38MTPLaneOwner, kind: str) -> Any:
        """D26: the device accept planner of a sampled request the device policy serves, on a lane whose split traces
        carry the accept program (QWEN38_MTP_SPEC_DEVICE_ACCEPT on); None keeps the host decision."""

        if kind != "sampled" or not getattr(owner.driver.chain, "mtp_spec_device_accept", False):
            return None
        request = owner.request
        if request is None or sampling_step.spec_device_admission(request) is not None:
            return None
        return sampling_step.Qwen38SpecDevicePlanner(request)

    def _row_kind(self, owner: Qwen38MTPLaneOwner, sampling_params: Any, row: int) -> str:
        """``host`` (vLLM's host sampler: a half pass), ``greedy`` or ``sampled``; a sampled row host-routed at its
        prefill begins its request here (its draws start now)."""

        if sampling_params is None:
            return "host"
        params = sampling_row(sampling_params, row)
        why = params.refusal() or batch_request_refusal(params)
        if why is not None:
            raise Qwen38VLLMError(why)
        if params.greedy and not params.penalized:  # D28: a penalized greedy row is decided on the host
            return "greedy"
        if owner.request is None:
            owner.request = sampling_request(params)
            owner.request.prompt_tokens = len(owner.driver.session.committed)
            owner.driver.sequence.sampling_request = owner.request
            logger.info("qwen38 MTP lane %d: a sampled request from this step on (host-decided split verify)", owner.lane)
        return "sampled"

    def decode_forward(
        self,
        *,
        tokens: torch.Tensor,
        start_pos: Any,
        page_table: Any = None,
        kv_cache: Any = None,
        enable_trace: bool = False,
        read_from_device: bool = False,
        rope_deltas_all_users: Any = None,
        slot_remap: Any = None,
        reload_inputs: bool = True,
        reload_page_table: bool = False,
        reload_sampling_params: bool = False,
        reset_sampling_state: bool = False,
        sampling_params: Any = None,
        prompt_tokens: Any = None,
        output_tokens: Any = None,
        **kwargs: Any,
    ) -> Any:
        """An ordinary decode (``[R, 1]``) or a verify (``[R, 1 + K]``) of the R slot rows: each live row is its lane's
        B=1 pass (or its half pass on a host-sampled step); rows with position -1 are inactive."""

        gate = kwargs.pop("early_next_pass", None)
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid_drafts = kwargs.pop("num_valid_drafts", None)
        accepted_counts = kwargs.pop("accepted_counts", None)
        spec_logprobs = kwargs.pop("spec_logprobs", None)
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract 1: reset_batch is not accepted")
        if (spec_mode is None) != (num_valid_drafts is None):
            raise Qwen38VLLMError("spec_mode and num_valid_drafts arrive together (the contract's verify call)")
        if kwargs.get("defer_device_sampling"):
            raise Qwen38VLLMError("deferred (grammar) device sampling is not declared")
        if not reload_inputs:
            raise Qwen38VLLMError("host tokens are authoritative on this adapter: reload_inputs must be True")
        if self.lanes.failed:
            raise Qwen38ChatChainError("a lane call failed earlier: the MTP lanes are not usable")
        drafts = self.mtp_depth()
        width = 1 if spec_mode is None else drafts + 1
        if tokens.dim() != 2 or tokens.shape[1] != width or not 1 <= tokens.shape[0] <= self.lanes.lanes:
            raise Qwen38VLLMError(f"decode tokens must be [rows <= {self.lanes.lanes}, {width}], got {tuple(tokens.shape)}")
        if spec_mode is not None and spec_mode not in (ACCEPT_MODE, ACCEPT_MODE_LOGITS):
            raise Qwen38VLLMError(f"spec_mode {spec_mode!r}: this plan serves {ACCEPT_MODE!r} and {ACCEPT_MODE_LOGITS!r}")
        if spec_logprobs is not None and (
            spec_mode != ACCEPT_MODE or not self.model_capabilities.get("spec_argmax_logprobs")
        ):
            raise Qwen38VLLMError(f"spec_logprobs on a {spec_mode!r} verify (spec_argmax_logprobs off, or not ids)")
        if spec_mode == ACCEPT_MODE and sampling_params is None and spec_logprobs is None:
            raise Qwen38VLLMError("an argmax_ids verify of host-sampled rows (the plugin certifies device-sampled rows)")
        if spec_mode == ACCEPT_MODE_LOGITS and sampling_params is not None:
            raise Qwen38VLLMError("a logits verify with device sampling parameters (vLLM's walk samples it)")
        rows = int(tokens.shape[0])
        block = _row_block(tokens, "tokens", rows, width)
        positions = [values[0] for values in _row_block(start_pos, "start_pos", rows, width)]
        valid = [0] * rows if num_valid_drafts is None else row_values(num_valid_drafts, "num_valid_drafts", rows)
        counts = [1] * rows if accepted_counts is None else row_values(accepted_counts, "accepted_counts", rows)
        self.lanes.apply_remap(None if slot_remap is None else row_values(slot_remap, "slot_remap"))
        live = [row for row in range(rows) if positions[row] >= 0]
        if not live:
            raise Qwen38VLLMError("a decode with no live row")
        owners: dict[int, Qwen38MTPLaneOwner] = {}
        for row in live:
            owner = self.lanes.owner_of(row)
            if owner is None:
                raise Qwen38VLLMError(f"decode row {row} (slot {row}) has no lane: no prefill admitted it")
            if not 0 <= valid[row] <= drafts:
                raise Qwen38VLLMError(f"row {row}: num_valid_drafts {valid[row]} outside [0, {drafts}]")
            owners[row] = owner
        check_lane_rope_deltas(rope_deltas_all_users, owners)
        kinds = {row: self._row_kind(owners[row], sampling_params, row) for row in live}
        for row in live:
            if kinds[row] == "sampled":  # D28: a penalized request's output start from vLLM's output tokens
                sync_output_start(owners[row].request, positions[row], output_tokens, row, last_token=block[row][0])
        resuming = self._resumes_prelaunched(owners, block, positions, valid, kinds, live, spec_mode, spec_logprobs)
        if self.lanes.prelaunched is not None and not resuming:
            self.early["drained_steps"] += 1
            self.lanes.drain()
        if self.paged:
            if page_table is None:
                raise Qwen38VLLMError("a paged batched decode without vLLM's block table")
            chain_alive = self.chain_owner is not None and any(owner is self.chain_owner for owner in self.lanes.owners)
            for row in live:
                ids = request_block_ids(page_table, self.lanes.paging, row)
                if ids is None:
                    raise Qwen38VLLMError(f"decode row {row} has no block table row")
                # the pass writes the consumed token's row and the verified drafts' rows (vLLM's slots)
                written = 1 + (valid[row] if spec_mode is not None else 0)
                if self.lanes.sync_blocks(row, ids, positions[row], written) and resuming:
                    self.early["table_after_prefix"] += 1  # past the prefix's rows (_early_refusal's margin)
                if not chain_alive and self.chain_blocks and set(ids) & set(self.chain_blocks):
                    self.chain_blocks_clobbered = True
        self._note_trace_mode(enable_trace)
        try:
            self._complete_pending_batch(owners, block, positions, live)
            if spec_mode == ACCEPT_MODE_LOGITS:
                return self._logits_verify(owners, block, positions, valid, counts, live, rows, width)
            if spec_logprobs is not None:
                if any(kinds[row] == "sampled" for row in live):
                    raise Qwen38VLLMError("an argmax_ids verify with logprobs carries a sampled row (all rows greedy)")
                return self._logprobs_verify(
                    owners, block, positions, valid, counts, live, rows, width, int(spec_logprobs)
                )
            if sampling_params is None:
                self.counters["host_steps"] += 1
                out = torch.zeros((rows, 1, VOCAB_SIZE), dtype=torch.float32)
                for row in live:
                    out[row, 0] = self._host_row(owners[row], block[row][0], positions[row], counts[row])
                return out
            if spec_mode is None:
                self.counters["ordinary_steps"] += 1
                out = torch.zeros((rows, 1), dtype=torch.int32)
                for row in live:
                    owner = owners[row]
                    started = owner.timing.start()
                    run = owner.driver.ordinary(
                        block[row][0],
                        positions[row],
                        counts[row],
                        self._decide(owner, kinds[row]),
                        self._spec_planner(owner, kinds[row]),
                    )
                    owner.timing.step_done(started)
                    owner.steps += 1
                    out[row, 0] = run.emitted[0]
                return out
            self.counters["verify_steps"] += 1
            argmax = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            batched = self._verify_batch(owners, block, positions, valid, kinds, live)
            # SL1 F2: a single live lane's verify pass (its own pass, not a bootstrap) prelaunches its next pass
            single = batched is None and self.lane_early_next_pass and len(live) == 1 and valid[live[0]] > 0
            if batched is not None:
                self._maybe_prelaunch(gate, owners, kinds, live, batched)
            elif gate is not None and not single:
                self.early["fallback:not a batch pass"] += 1
            rows_emitted = {}
            for row in live:
                if batched is not None:
                    emitted = batched[row]
                else:
                    emitted = self._verify_row(
                        owners[row], block[row], positions[row], valid[row], counts[row], kinds[row]
                    )
                rows_emitted[row] = emitted
                argmax[row, : len(emitted)] = torch.tensor(emitted, dtype=torch.int32)
            if single:
                self._maybe_prelaunch(gate, owners, kinds, live, rows_emitted, lane=True)
            return spec_types().VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax)
        except Qwen38VLLMError:
            raise
        except BaseException:
            self.lanes.failed = True
            raise

    # -- D42: the early next batch pass

    def _resumes_prelaunched(self, owners, block, positions, valid, kinds, live, spec_mode, spec_logprobs) -> bool:
        """Whether this step is the batch verify the prelaunched batch pass started (else it is drained first)."""

        lanes = self.lanes.prelaunched
        if lanes is None:
            return False
        if spec_mode != ACCEPT_MODE or spec_logprobs is not None or sorted(owners[row].lane for row in live) != list(
            lanes
        ):
            return False
        for row in live:
            driver = owners[row].driver
            run = driver.run
            if valid[row] != driver.drafts or (kinds[row] == "sampled") != driver.sampled:
                return False
            if positions[row] != driver.position or tuple(block[row]) != (run.next_tokens[0], *(driver.offered or ())):
                return False
        return True

    def _early_refusal(self, owners, kinds, live) -> str | None:
        """The adapter's own conditions for prelaunching the next batch pass (None: it may)."""

        lanes = [owners[row].lane for row in live]
        for row in live:
            owner = owners[row]
            if kinds[row] == "sampled":
                loop = self.lanes.ext.lane(owner.lane).mtp.chain if hasattr(self.lanes.ext, "lane") else None
                if loop is None or loop.spec_planner is None:
                    return "host decision"
                if owner.request is None or getattr(owner.request.parameters, "penalizes", False):
                    return "penalized"
            if self.paged:
                # the next pass's rows and vLLM's lookahead inside the lane's synced blocks (as at B=1)
                driver = owner.driver
                page_size = self.lanes.paging.page_size
                if -(-(driver.position + 2 * (driver.drafts + 1)) // page_size) > len(owner.block_ids):
                    return "page block"
        return self.lanes.prelaunch_refusal(lanes)

    def _maybe_prelaunch(self, gate, owners, kinds, live, emitted, *, lane: bool = False) -> None:
        """After a batch verify pass (or, SL1 F2 ``lane``, a single live lane's own verify pass): the next pass's first
        part now, when the plugin's gate and the adapter agree. The lane form counts under ``*_lane`` keys."""

        if gate is None:
            return
        suffix = "_lane" if lane else ""
        if not self.early_next_pass:
            self.early["off"] += 1
            return
        why = self._early_refusal(owners, kinds, live)
        if why is None:
            why = gate({row: emitted[row] for row in live})
        if why is not None:
            self.early[f"fallback{suffix}:{why}"] += 1
            return
        self.lanes.prelaunch([owners[row].lane for row in live])
        self.early[f"early{suffix}"] += 1

    def _complete_pending_batch(self, owners, block, positions, live) -> None:
        """A batch half pass whose proposal never came (W35): its tail with the verdicts this step's rows imply (each
        row's position and token). Every lane of the batch must be live in this step."""

        pending = self.lanes.batch_pending()
        if not pending:
            return
        decisions = {}
        for row in live:
            lane = owners[row].lane
            if lane in pending:
                decisions[lane] = (positions[row] - pending[lane].position - 1, int(block[row][0]))
        self.lanes.complete_batch(decisions)

    def _logits_verify(self, owners, block, positions, valid, counts, live, rows, width) -> Any:
        """W35: a ``logits`` verify (a row the id walk cannot certify: logprobs, a host-sampled request). Each live
        lane runs the split head on its offered drafts (a drafted row) or on the placeholder drafts (a row without
        drafts: the host-sampled half pass), in one batch head when every live lane is drafted; the answer is every
        row's fp32 logits. vLLM's accept walk decides; the tails run with its verdicts at the proposal."""

        self.counters["logits_steps"] += 1
        out = torch.zeros((rows, width, VOCAB_SIZE), dtype=torch.float32)
        halves = self._logits_batch(owners, block, positions, valid, live)
        for row in live:
            owner = owners[row]
            half = halves[owner.lane] if halves is not None else None
            if half is None:
                started = owner.timing.start()
                half = self._half_row(owner, block[row], positions[row], valid[row], counts[row])
                owner.timing.step_done(started)
            owner.steps += 1
            if valid[row]:
                owner.logits_steps += 1
            else:
                owner.host_steps += 1
            columns = valid[row] + 1
            if half.rows is None or tuple(half.rows.shape) != (width, VOCAB_SIZE):
                raise Qwen38ChatChainError(f"half pass rows {None if half.rows is None else tuple(half.rows.shape)}")
            out[row, :columns] = half.rows[:columns]
        out[:, :, TOKENIZER_SIZE:] = float("-inf")
        return spec_types().VerifyOutput(spec_mode=ACCEPT_MODE_LOGITS, logits=out)

    def _logprobs_verify(self, owners, block, positions, valid, counts, live, rows, width, num_logprobs: int) -> Any:
        """D14: an ``argmax_ids`` verify of greedy rows that answers their logprobs (``spec_argmax_logprobs``). One
        batch pass when the batch serves the step: the head, the head's own greedy decisions written, tail and draft
        enqueued, and under them the head's logits rows read and every column's logprobs computed; else each lane's
        half pass decided by the host's greedy walk on its rows (vLLM's greedy walk). Returns the committed ids and the
        column logprobs (each column's entry for its host argmax, the id a greedy walk commits there)."""

        self.counters["logprob_steps"] += 1
        argmax = torch.full((rows, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        n_ids = num_logprobs + 1
        column = {"ids": None, "values": None, "ranks": None, "argmax": {}, "rows": {}}

        def answer(row: int, logits_rows: torch.Tensor) -> None:
            masked = _vllm_rows(logits_rows)
            ids, values, ranks, host_argmax = _column_logprobs(masked, num_logprobs)
            if column["ids"] is None:
                column["ids"] = torch.zeros((rows, width, n_ids), dtype=ids.dtype)
                column["values"] = torch.zeros((rows, width, n_ids), dtype=values.dtype)
                column["ranks"] = torch.zeros((rows, width), dtype=ranks.dtype)
            column["ids"][row], column["values"][row], column["ranks"][row] = ids, values, ranks
            column["argmax"][row] = host_argmax
            column["rows"][row] = masked

        emitted = self._logprobs_batch(owners, block, positions, valid, live, answer)
        if emitted is None:
            # every lane's head first, then each tail in row order: the device order of the logits verify's half
            # passes (``_logits_verify``, tails at the proposal), so a lane's draft is the one the logits path made
            # (a tail run before the next lane's head drafts differently; see the D14 note)
            emitted, halves, started = {}, {}, {}
            for row in live:
                owner = owners[row]
                started[row] = owner.timing.start()
                half = self._half_row(owner, block[row], positions[row], valid[row], counts[row])
                if half.rows is None or tuple(half.rows.shape) != (width, VOCAB_SIZE):
                    shape = None if half.rows is None else tuple(half.rows.shape)
                    raise Qwen38ChatChainError(f"half pass rows {shape}")
                halves[row] = half
            for row in live:
                owner = owners[row]
                answer(row, halves[row].rows)
                accepted, chosen = _greedy_verdict(column["argmax"][row], block[row][1 : valid[row] + 1])
                run = owner.driver.half_complete(chosen, accepted)
                owner.timing.step_done(started[row])
                owner.steps += 1
                owner.logprob_steps += 1
                if not valid[row]:
                    owner.host_steps += 1
                emitted[row] = run.emitted
        for row in live:
            run_emitted = tuple(int(value) for value in emitted[row])
            if any(not 0 <= value < TOKENIZER_SIZE for value in run_emitted):
                raise Qwen38ChatChainError(f"row {row} emitted {run_emitted}: an LM-head padding row")
            host = column["argmax"][row]
            for j, value in enumerate(run_emitted):
                if value != int(host[j]):
                    # the device's argmax where the host's differs (a tie broken otherwise; the tie rules are meant to
                    # agree, so this is counted and logged): the column's logprobs follow the committed id
                    self.counters["logprob_argmax_mismatch"] += 1
                    logger.warning(
                        "qwen38 MTP logprobs: row %d column %d device id %d, host argmax %d",
                        row,
                        j,
                        value,
                        int(host[j]),
                    )
                    ids, values, ranks, _ = _column_logprobs(
                        column["rows"][row][j : j + 1], num_logprobs, torch.tensor([value], dtype=torch.int64)
                    )
                    column["ids"][row, j] = ids[0]
                    column["values"][row, j] = values[0]
                    column["ranks"][row, j] = ranks[0]
            argmax[row, : len(run_emitted)] = torch.tensor(run_emitted, dtype=torch.int32)
        logprobs = spec_types().ColumnLogprobs(column["ids"], column["values"], column["ranks"])
        return spec_types().VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax, logprobs=logprobs)

    def _logprobs_batch(self, owners, block, positions, valid, live, answer) -> dict[int, tuple[int, ...]] | None:
        """D14's batch pass (``_logprobs_verify``); None when the batch does not serve the step."""

        if not self.lanes.batch_enabled or len(live) < 2:
            return None
        steps: dict[int, tuple[int, list[int], int]] = {}
        for row in live:
            if not valid[row]:
                return None
            drafts = [int(v) for v in block[row][1 : valid[row] + 1]]
            steps[owners[row].lane] = (int(block[row][0]), drafts, positions[row])
        started = {row: owners[row].timing.start() for row in live}
        halves = self.lanes.head_batch(steps, gather=False)
        if halves is None:
            return None
        self.counters["logprob_batch_steps"] += 1
        decisions = {}
        for row in live:
            lane = owners[row].lane
            # vLLM's greedy walk on the head's argmax lanes (the device's argmax of the same rows)
            decisions[lane] = _greedy_verdict(tuple(halves[lane].head.argmaxes), block[row][1 : valid[row] + 1])
        rows_per_lane = len(block[live[0]])

        def under_tail(full: torch.Tensor) -> None:
            begun = time.perf_counter()
            # LP1: the rows are the head's members' in member order (a subset family's lanes only), not by lane index
            members = tuple(self.lanes.ext.head_members())
            if tuple(full.shape[:1]) != (len(members) * rows_per_lane,):
                raise Qwen38VLLMError(
                    f"head logits rows {tuple(full.shape)} for members {members} at {rows_per_lane} rows each"
                )
            for row in live:
                lane = owners[row].lane
                if lane not in members:
                    raise Qwen38VLLMError(f"lane {lane} is not in the batch head's members {members}")
                u = members.index(lane)
                answer(row, full[u * rows_per_lane : (u + 1) * rows_per_lane])
            self.counters["logprob_under_tail_ms"] += 1e3 * (time.perf_counter() - begun)

        runs = self.lanes.complete_batch(decisions, under_tail=under_tail)
        if not self.head_logits_checked and hasattr(self.lanes.ext, "check_head_logits"):
            self.lanes.ext.check_head_logits()  # the shard read equals the gather (once)
            self.head_logits_checked = True
        emitted = {}
        for row in live:
            owner = owners[row]
            owner.timing.step_done(started[row])
            owner.steps += 1
            owner.logprob_steps += 1
            emitted[row] = runs[owner.lane].emitted
        return emitted

    def _logits_batch(self, owners, block, positions, valid, live) -> dict[int, Any] | None:
        if not self.lanes.batch_enabled or len(live) < 2:
            return None
        steps: dict[int, tuple[int, list[int], int]] = {}
        for row in live:
            if not valid[row]:
                return None
            steps[owners[row].lane] = (int(block[row][0]), [int(v) for v in block[row][1 : valid[row] + 1]], positions[row])
        started = {row: owners[row].timing.start() for row in live}
        halves = self.lanes.head_batch(steps)
        if halves is None:
            return None
        self.counters["logits_batch_steps"] += 1
        for row in live:
            owners[row].timing.step_done(started[row])
        return halves

    def _half_row(self, owner: Qwen38MTPLaneOwner, block: list[int], position: int, valid: int, count: int) -> Any:
        driver = owner.driver
        sampled = owner.request is not None
        decide = self._decide(owner, "sampled" if sampled else "greedy")
        drafts = [int(value) for value in block[1 : valid + 1]] if valid else None
        return driver.half_begin(int(block[0]), position, count, decide=decide, sampled=sampled, drafts=drafts)

    def _host_row(self, owner: Qwen38MTPLaneOwner, token: int, position: int, count: int) -> torch.Tensor:
        started = owner.timing.start()
        half = self._half_row(owner, [int(token)], position, 0, count)
        owner.timing.step_done(started)
        owner.steps += 1
        owner.host_steps += 1
        logits = half.logits.reshape(-1).to(torch.float32).clone()
        if logits.numel() != VOCAB_SIZE:
            raise Qwen38ChatChainError(f"half pass logits of {logits.numel()} entries, expected {VOCAB_SIZE}")
        logits[TOKENIZER_SIZE:] = float("-inf")
        return logits

    def _verify_batch(
        self,
        owners: dict[int, Qwen38MTPLaneOwner],
        block: list[list[int]],
        positions: list[int],
        valid: list[int],
        kinds: dict[int, str],
        live: list[int],
    ) -> dict[int, tuple[int, ...]] | None:
        """Stage 2: every live row a plain verify of its lane's offered drafts (in its pass loop's form) -> one batch
        pass of the lanes (``Qwen38MTPLanes.step_batch``); None when the step is not one (the rows run one by one)."""

        if not self.lanes.batch_enabled or len(live) < 2:
            return None
        steps: dict[int, tuple[int, list[int], int]] = {}
        for row in live:
            owner, count = owners[row], valid[row]
            if not count or (kinds[row] == "sampled") != owner.driver.sampled:
                return None
            steps[owner.lane] = (int(block[row][0]), [int(value) for value in block[row][1 : count + 1]], positions[row])
        started = {row: owners[row].timing.start() for row in live}
        runs = self.lanes.step_batch(steps)
        if runs is None:
            return None
        self.counters["batch_steps"] += 1
        emitted: dict[int, tuple[int, ...]] = {}
        for row in live:
            owner = owners[row]
            owner.timing.step_done(started[row])
            owner.steps += 1
            run = runs[owner.lane]
            if any(not 0 <= value < TOKENIZER_SIZE for value in run.emitted):
                raise Qwen38ChatChainError(f"lane {owner.lane} emitted {run.emitted}: an LM-head padding row")
            emitted[row] = run.emitted
        return emitted

    def _verify_row(
        self, owner: Qwen38MTPLaneOwner, block: list[int], position: int, valid: int, count: int, kind: str
    ) -> tuple[int, ...]:
        driver = owner.driver
        token, drafts = int(block[0]), [int(value) for value in block[1 : valid + 1]]
        started = owner.timing.start()
        if valid:
            if driver.half is not None or driver.run is None or (driver.offered is None and driver.drained_step is None):
                raise Qwen38VLLMError(f"a verify of {valid} drafts lane {owner.lane} never offered")
            if (kind == "sampled") != driver.sampled:
                raise Qwen38VLLMError(
                    f"a {kind} verify of a pass loop entered {'sampled' if driver.sampled else 'greedy'}"
                )
            run = driver.step(token, drafts, position)
        else:
            run = driver.ordinary(token, position, count, self._decide(owner, kind), self._spec_planner(owner, kind))
        owner.timing.step_done(started)
        owner.steps += 1
        if any(not 0 <= value < TOKENIZER_SIZE for value in run.emitted):
            raise Qwen38ChatChainError(f"lane {owner.lane} emitted {run.emitted}: an LM-head padding row")
        return run.emitted

    def propose_draft_tokens(
        self,
        num_drafts: int,
        committed_tokens: torch.Tensor,
        committed_positions: torch.Tensor,
        accepted_counts: torch.Tensor,
        hidden: Any = None,
    ) -> Any:
        """Per row: the drafts its lane's last pass assembled (nothing runs), or none (``num_valid`` 0)."""

        types = spec_types()
        drafts = self.mtp_depth()
        if int(num_drafts) != drafts:
            raise Qwen38VLLMError(f"num_drafts {num_drafts}: the lanes draft {drafts}")
        tokens = torch.as_tensor(committed_tokens)
        rows = int(tokens.shape[0])
        blocks = _row_block(tokens, "committed_tokens", rows, drafts + 1)
        positions = torch.as_tensor(committed_positions).reshape(rows, -1)[:, 0].tolist()
        counts = row_values(accepted_counts, "accepted_counts", rows)
        ids = torch.full((rows, drafts), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        offered_counts = torch.zeros(rows, dtype=torch.int32)
        self._complete_halves(blocks, positions, counts, rows)
        for row in range(rows):
            if int(positions[row]) < 0 or row >= self.lanes.lanes:
                continue
            owner = self.lanes.owner_of(row)
            if owner is None or owner.driver.half is not None:
                continue
            try:
                offered_drafts, offered = owner.driver.propose(counts[row], blocks[row])
            except BaseException:
                self.lanes.failed = True
                raise
            if offered:
                ids[row, :offered] = torch.tensor(offered_drafts[:offered], dtype=torch.int32)
                offered_counts[row] = offered
        return types.DraftOutput(draft_token_ids=ids, num_valid=offered_counts)

    def _complete_halves(self, blocks: list[list[int]], positions: list[int], counts: list[int], rows: int) -> None:
        """W35: every pending half pass completed with vLLM's verdict on it (the step's committed tokens: ``count - 1``
        accepted drafts, then the token), so the lane drafts again at once: a host-sampled or logits step's row
        keeps speculating. A batch half pass's lanes complete together."""

        batch: dict[int, tuple[int, int]] = {}
        for row in range(min(rows, self.lanes.lanes)):
            if int(positions[row]) < 0:
                continue
            owner = self.lanes.owner_of(row)
            half = None if owner is None else owner.driver.half
            if half is None:
                continue
            count = int(counts[row])
            committed = [int(value) for value in blocks[row][:count]]
            if not 1 <= count <= len(half.tokens) or committed[:-1] != list(half.drafts[: count - 1]):
                self.lanes.failed = True
                raise Qwen38ChatChainError(
                    f"lane {owner.lane}: committed {committed} is not a verdict on the half pass's drafts {half.drafts}"
                )
            if half.batch:
                batch[owner.lane] = (count - 1, committed[-1])
                continue
            try:
                owner.driver.half_complete(committed[-1], count - 1)
            except BaseException:
                self.lanes.failed = True
                raise
        if batch or self.lanes.batch_pending():
            self.lanes.complete_batch(batch)

    def note_state_slots_moved(self, moves: dict) -> None:
        self.lanes.check_moves(moves)

    # -- warmup and lifecycle

    def warmup_model_decode(
        self,
        *,
        enable_trace: bool = False,
        kv_cache: Any = None,
        max_batch_size: int = 1,
        num_blocks: int = 0,
        can_sample_on_device: bool = False,
        **kwargs: Any,
    ) -> None:
        """The one-sequence smoke, then per lane (two at most) an import, a bootstrap pass, a proposal, a verify pass,
        a logits verify (W35) and its completion, a host-sampled half pass and its completion, a short settle; every lane
        released and the chain reset."""

        self._require_open()
        if max_batch_size != self.lanes.lanes:
            raise Qwen38VLLMError(f"max_batch_size {max_batch_size} vs the chain's {self.lanes.lanes} lanes")
        if self.warmed:
            return
        super().warmup_model_decode(max_batch_size=1)
        if self.settings is not None and not self.settings.warmup_smoke:
            return
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import WARMUP_PROMPT_TOKEN_IDS

        started = time.perf_counter()
        sequence, lanes = self.sequence, self.lanes
        prompt = list(WARMUP_PROMPT_TOKEN_IDS)
        try:
            for slot in range(min(lanes.lanes, 2)):
                sequence.prefill(prompt)
                first = sequence.read_token()
                sequence.release()
                owner = lanes.admit(slot, sequence)
                driver, position = owner.driver, len(prompt)
                run = driver.ordinary(first, position, 1, None)
                offered_drafts, offered = driver.propose(len(run.rows), run.emitted)
                if offered:
                    run = driver.step(run.next_tokens[0], offered_drafts, driver.position)
                offered_drafts, offered = driver.propose(len(run.rows), run.emitted)
                if offered:  # W35: a logits verify of the offered drafts, its tail with the host's greedy verdict
                    token, position = run.next_tokens[0], driver.position
                    half = driver.half_begin(token, position, 1, decide=None, sampled=False, drafts=offered_drafts)
                    argmaxes = [int(torch.argmax(row[:TOKENIZER_SIZE]).item()) for row in half.rows]
                    accepted = 0
                    while accepted < len(half.drafts) and half.drafts[accepted] == argmaxes[accepted]:
                        accepted += 1
                    run = driver.half_complete(argmaxes[accepted], accepted)
                    driver.propose(len(run.rows), run.emitted)
                token, position = run.emitted[-1], driver.position
                half = driver.half_begin(token, position, len(run.rows) if driver.run else 1, decide=None, sampled=False)
                chosen = int(torch.argmax(half.logits[:TOKENIZER_SIZE]).item())
                run = driver.ordinary(chosen, position + 1, 1, None)
                driver.settle(1)
        finally:
            for slot in range(lanes.lanes):
                self.release_request(slot)
            sequence.reset()
            self.chain_owner, self.chain_blocks, self.chain_blocks_clobbered = None, (), False
        logger.info("qwen38 MTP lanes warmup: %.2f s", time.perf_counter() - started)

    def release_request(self, slot: int) -> None:
        dump = os.environ.get(MTP_ROWS_DUMP_ENV)
        if dump:
            self._dump_mtp_rows(int(slot), dump)
        owner = self.lanes.release(int(slot))  # D42: drains a prelaunched batch pass first
        if self.early:
            logger.info("qwen38 early next pass (lanes): %s", dict(sorted(self.early.items())))
            self.early = Counter()
        ext = getattr(self.lanes, "ext", None)
        families = getattr(ext, "family_passes", None)
        if families and getattr(ext, "lanes", 0) >= 3:  # Design A: cumulative batch passes per lane set, q row moves
            logger.info(
                "qwen38 MTP batch family passes (cumulative): %s, q moves %d",
                {",".join(map(str, key)): count for key, count in sorted(families.items())},
                int(getattr(ext, "q_moves", 0)),
            )  # fmt: skip
        if owner is not None:
            summary = owner.timing.summary()
            summary.update(
                lane=owner.lane,
                lane_admission=owner.admission,
                steps=owner.steps,
                host_steps=owner.host_steps,
                adapter_counters=dict(self.counters),
            )
            stats = owner.driver.stats.summary()
            request = owner.request
            if request is not None and request.mtp_drafting == "drafted":  # D21: the sampled counters, as at B=1
                logger.info(
                    "qwen38 MTP lane request (slot %d): %s, MTP %s, sampled %s",
                    int(slot), summary, stats, request.mtp.as_dict(),
                )  # fmt: skip
            else:
                logger.info("qwen38 MTP lane request (slot %d): %s, MTP %s", int(slot), summary, stats)
            twins = mtp_v2.sampled_head_counts()  # D39: cumulative sampled-draft head passes (only once any ran)
            if any(twins.values()):
                logger.info("qwen38 MTP sampled-draft head passes (cumulative): %s", twins)

    def _dump_mtp_rows(self, slot: int, out_dir: str) -> None:
        """D15 diagnostic: the MTP layer's paged KV rows around the request's first decode position (its prompt end),
        read from the pool through the lane's blocks, saved to ``out_dir`` (a debugging aid: a whole-pool readback)."""

        from pathlib import Path

        import ttnn

        owner = self.lanes.owner_of(slot)
        if owner is None or not self.paged:
            return
        lane = self.lanes.ext.lane(owner.lane)
        kv = lane.mtp.verify.alignment.generic_state.attention.packed_kv_cache
        blocks = self.lanes.ext.lane_blocks(owner.lane)
        page = self.lanes.paging.page_size
        start = int(owner.prompt_tokens)
        positions = list(range(max(0, start - 4), start + 12))
        pool_rows = [blocks[p // page] * page + p % page for p in positions if p // page < len(blocks)]
        shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(kv)]
        rows = torch.stack([shard.reshape(-1, shard.shape[-1])[pool_rows] for shard in shards])
        path = Path(out_dir) / f"mtp_rows_slot{slot}_lane{owner.lane}_p{start}_{time.time_ns()}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"slot": slot, "lane": owner.lane, "prompt_tokens": start, "positions": positions, "rows": rows,
             "committed": list(owner.driver.session.committed[:start + 16])},
            path,
        )  # fmt: skip
        logger.info("qwen38 D15 MTP rows of slot %d (lane %d, P %d) -> %s", slot, owner.lane, start, path)

    def release_persistent_capture(self) -> None:
        if self.closed:
            return
        if self.lanes.prelaunched is not None and not self.lanes.failed:
            try:
                self.lanes.drain()
            except BaseException:
                logger.exception("qwen38: draining the prelaunched batch pass failed before the chain close")
        if self.lanes.failed:
            self.sequence.failed = True
        super().release_persistent_capture()


# The registered class's declarations (the speculative ones) are read off Qwen38ForCausalLM; the stats type is the
# one-sequence class's.
__all__ = [
    "Qwen38MTPBatchForCausalLM",
    "Qwen38MTPLaneDriver",
    "Qwen38MTPLanes",
    "Qwen38MTPLaneSession",
    "Qwen38MTPLaneSequence",
    "Qwen38MTPStats",
    "Qwen38MTPForCausalLM",
    "Qwen38VLLMSamplingRow",
    "mtp_lanes_extension",
]


# -- D14: logprobs with the ids ----------------------------------------------------------------------------------------


def _vllm_rows(logits_rows: torch.Tensor) -> torch.Tensor:
    """The verify rows as vLLM's ``logits`` walk reads them (``_logits_verify``'s answer): fp32, the LM head's
    padding columns past the tokenizer at -inf."""

    rows = logits_rows.to(torch.float32).clone()
    rows[:, TOKENIZER_SIZE:] = float("-inf")
    return rows


def _column_logprobs(
    rows: torch.Tensor, num_logprobs: int, ids: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Every column's logprobs for its argmax id (or ``ids``) with vLLM's own ``Sampler`` arithmetic (the plugin's
    ``committed_logprobs`` on the same rows): ``(ids [W, n + 1], values [W, n + 1], ranks [W], argmaxes)``."""

    argmaxes = rows.argmax(dim=-1).to(torch.int64) if ids is None else ids
    try:
        from vllm.v1.sample.sampler import Sampler
    except ImportError:  # python_env (the no-device suites): the same arithmetic, written out
        logprobs = rows.log_softmax(dim=-1, dtype=torch.float32)
        top_values, top_ids = torch.topk(logprobs, num_logprobs, dim=-1)
        chosen = logprobs.gather(-1, argmaxes.unsqueeze(-1))
        ranks = (logprobs >= chosen).sum(-1)
        ids = torch.cat((argmaxes.unsqueeze(-1), top_ids), dim=1).to(torch.int32)
        return ids, torch.cat((chosen, top_values), dim=1), ranks, [int(value) for value in argmaxes.tolist()]
    gathered = Sampler.gather_logprobs(Sampler.compute_logprobs(rows), num_logprobs, argmaxes)
    ids, values, ranks = gathered[:3]
    return ids, values, ranks, [int(value) for value in argmaxes.tolist()]


def _greedy_verdict(argmaxes: Sequence[int], drafts: Sequence[int]) -> tuple[int, int]:
    """vLLM's greedy walk (``accept_greedy_drafts``): the drafts accepted while each equals its column's argmax, then
    the argmax after them: ``(accepted, chosen)``."""

    accepted = 0
    while accepted < len(drafts) and int(drafts[accepted]) == int(argmaxes[accepted]):
        accepted += 1
    return accepted, int(argmaxes[accepted])
