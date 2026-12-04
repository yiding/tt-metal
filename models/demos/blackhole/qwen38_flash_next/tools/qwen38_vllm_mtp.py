# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP speculative decoding under vLLM (M3 tasks V7, V9): :class:`Qwen38MTPForCausalLM`, depth 4, greedy and sampled.

The class is :class:`~models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm.Qwen38ForCausalLM` on the chat
server's MTP chain (``mtp=4``, sampling captured, host sampler: the server's TP1 / TP2 default), served through
vllm-tt-plugin's spec-decode contract (``docs/SPEC_DECODE_CONTRACT.md``) with the model-owned drafter and the
``argmax_ids`` accept mode. It is selected by vLLM's own speculative method for the checkpoint's MTP layer::

    --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}'

The registered class (``Qwen38ForCausalLM``) declares ``checkpoint_mtp`` (the plugin then routes vLLM's ``mtp`` method
to the model's own ``propose_draft_tokens`` and never loads vLLM's ``Qwen4ExpMTP`` draft model), and its
``initialize_vllm_model`` builds this class when the launch's speculative config asks for ``mtp``. vLLM core's
``Qwen4ExpForConditionalGenerationConfig`` admits ``mtp``, so the checkpoint's architecture is used unchanged. The
plugin turns asynchronous scheduling off (``supports_async_decode`` False). Depths other than 4 are refused at
config time (the chain's traces are captured for depth 4).

**Mapping.** The chain's pass loop is the contract's verify / propose cycle with no work moved:

* A device pass (``mtp_step``) commits the previous pass's accepted rows, verifies ``[t, d_1 .. d_4]``, decides the
  acceptance on the device and drafts the next pass's ``[t', d_1' .. d_4']`` (read back with the verify row, no extra
  read). ``decode_forward`` runs one pass per verify call and answers with the pass's decision ``[d_1 .. d_a, t']``
  padded to 5 columns; the plugin's accept walk compares them with the same drafts and stops at ``t'`` (which never
  equals the draft it replaced), so it accepts exactly what the pass accepted.
* ``propose_draft_tokens`` runs nothing on the device: it returns the drafts the last pass already assembled, after
  checking that the plugin committed as many tokens as the device did.
* The first decode step after a prefill is the plugin's ordinary ``[1, 1]`` decode (``supports_narrow_decode``):
  greedy or sampled, it is answered by the chain's bootstrap pass (``mtp_enter``, the server's first pass), whose
  first column is the step's token (a drafter-answered ordinary decode; contract section 4d).
* A count mismatch (the plugin committed fewer tokens than the device accepted: a short ``num_valid_drafts`` near
  ``max_model_len``, or the bootstrap's placeholder drafts matching) is resolved by leaving verify mode with that
  many rows (``mtp_leave`` rolls the rest back) and declining to draft (``num_valid`` 0); the next step bootstraps
  again.
* A request's last pass stays uncommitted on the device (vLLM decides stops after the step; the plugin never says
  how many of the last tokens the client kept). The next prefill settles it against the new prompt
  (:meth:`Qwen38MTPDriver.settle_for_prompt`): the rows the prompt repeats are committed as the server's
  ``_mtp_settle`` would (through a stop token; else the last delivered token is left unconsumed), the rest rolled
  back, and the prompt then meets the device state by the usual prefix rule.

**Sampled requests** (task V9) take the chat server's sampled pass loop (``_generate_mtp`` with
``sampling_step.accept_pass``). The instance declares ``max_device_top_k`` 32, so the plugin routes a row with a
nonzero temperature, ``top_k`` in ``[1, 32]``, no penalty and no logprobs to the device; the MTP chain has no device
sampler, so such a row is sampled on the server's host loop (``Qwen38VLLMSequence.sample``: the candidate row with the
request's torch generator), and each pass runs the split verify with the host deciding the point-mass acceptance on
the same generator. The pass answers with the decision's alignment ``[d_1 .. d_a, x*]`` (then padding) as its ids:
the correction ``x*`` is drawn with the rejected draft excluded, so the plugin's id walk (``spec_ids_are_sampled``)
stops where the host decision did and commits the same ``a + 1`` tokens, and the request's draws are the server's, in
the server's order. Rows the plugin keeps on vLLM's host sampler (a penalty, logprobs, ``top_k`` 0 / unset or above
32, min_p and the other host-only controls) are not speculable: they decode on the 1-row path with MTP off for that
request, as the server's ``drafting_admission`` refuses them. The plugin admits a logprobs request on this launch
because the plan keeps ``supports_narrow_decode`` (plugin ``q38fn/logprobs``, task V11; before it, HTTP 400). Its
logprobs equal an MTP-off launch's only under the same expert placement: the MTP layer's experts take a resident slot,
so at TP2 layers 30-31 run on the CPU here (``QWEN38_RESIDENT_EXPERT_LAYERS=30`` on the MTP-off launch: bitwise equal).
On the MTP lanes (``--max-num-seqs`` > 1, ``qwen38_vllm_mtp_batch``) the plan also serves the ``logits`` accept mode
(M4 W35): there a logprobs or host-sampled request speculates, its verify rows' logits decided by vLLM's accept walk.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS, TOKENIZER_SIZE
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_vision as vllm_vision
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import (
    Qwen38ForCausalLM,
    Qwen38VLLMError,
    Qwen38VLLMSamplingRow,
    Qwen38VLLMSequence,
    _first,
    sync_output_start,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import MAX_TOP_K
from models.demos.blackhole.qwen38_flash_next.ttnn.early_pass import early_next_pass_from_env
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

logger = logging.getLogger("vllm.qwen38_flash_next.mtp")

MTP_DEPTH = 4  # the server's default --mtp at TP1 / TP2; the chain's traces are captured for one depth
SPEC_METHOD = "mtp"  # vLLM's method for the checkpoint's own MTP layers (vllm_tt_plugin: checkpoint_mtp)
SPECULATIVE_CONFIG = f'{{"method": "{SPEC_METHOD}", "num_speculative_tokens": {MTP_DEPTH}}}'  # the launch argument
ACCEPT_MODE = "argmax_ids"
# M4 W35: the MTP lanes also answer vLLM's ``logits`` verify (a step with a row the id walk cannot certify, e.g. a
# logprobs request): the split head's rows go to vLLM's accept walk, the tail runs with its verdict at the proposal.
ACCEPT_MODE_LOGITS = "logits"
MTP_MAX_LANES = 4  # M4 W20: --max-num-seqs 2..4 decodes in the MTP lanes (qwen38_vllm_mtp_batch)
PLACEHOLDER_TOKEN_ID = -1  # the plugin's PLACEHOLDER_TOKEN_ID (vllm_tt_plugin.spec_decode)


def device_row_kind(sampling_params: Any) -> str:
    """How a pass serves this step's row: ``"host"`` (vLLM's host sampler: no pass, the 1-row path), ``"greedy"`` (the
    fused verify) or ``"sampled"`` (the split verify, decided on the host). A device-routed row the adapter does not
    sample (a penalty, logprobs, ``top_k`` outside ``[1, 32]``) means the plugin's routing changed: refused by name."""

    if sampling_params is None:
        return "host"
    row = Qwen38VLLMSamplingRow.from_params(sampling_params)
    why = row.refusal()
    if why is not None:
        raise Qwen38VLLMError(why)
    # D28: a penalized greedy row is decided on the host too (the penalized argmax of the split verify's rows)
    return "greedy" if row.greedy and not row.penalized else "sampled"


def spec_types() -> Any:
    """The plugin's contract value types (``SpecPlan``, ``SpecReject``, ``DraftOutput``, ``VerifyOutput``): imported
    when called, so this module imports without the plugin (the no-device suites patch this)."""

    from vllm_tt_plugin import spec_decode

    return spec_decode


# M4 W20: the MTP lanes (qwen38_vllm_mtp_batch) are built and validated at TP2 (TP1 the same code); TP4 keeps its
# one-sequence MTP launch unchanged.
MTP_LANES_TP = (1, 2)


def mtp_lanes_served(tp_size: int | None = None) -> bool:
    return (TP_SIZE if tp_size is None else tp_size) in MTP_LANES_TP


def mtp_spec_plan(vllm_config: Any, max_num_seqs: int, requested_k: int, *, logits: bool = False) -> Any:
    """The plan for vLLM's ``mtp`` method at depth exactly 4 (the chain's verify / draft traces are captured for one
    depth) on one sequence or on 2..4 MTP lanes (M4 W20: ``qwen38_vllm_mtp_batch``), else the refusal the plugin
    quotes. ``logits`` (the MTP lanes, M4 W35) adds the ``logits`` accept mode: a step with a row the id walk cannot
    certify (logprobs, a host-sampled request) verifies its drafts on vLLM's accept walk instead of decoding plainly."""

    types = spec_types()
    method = str(getattr(getattr(vllm_config, "speculative_config", None), "method", None))
    if method != SPEC_METHOD:
        return types.SpecReject(
            f"the drafter is the checkpoint's MTP layer on the chain: --speculative-config '{SPECULATIVE_CONFIG}', "
            f"not method {method!r}"
        )
    if max_num_seqs > 1 and not mtp_lanes_served():
        return types.SpecReject(
            f"MTP at --max-num-seqs above 1 (the MTP lanes, M4 W20) is served at TP {MTP_LANES_TP}, not TP {TP_SIZE}: "
            "use --max-num-seqs 1 with MTP"
        )
    if not 1 <= max_num_seqs <= MTP_MAX_LANES:
        return types.SpecReject(
            f"MTP serves --max-num-seqs 1 (one sequence) to {MTP_MAX_LANES} (the MTP lanes), got --max-num-seqs "
            f"{max_num_seqs}"
        )
    if requested_k != MTP_DEPTH:
        return types.SpecReject(
            f"the chain drafts {MTP_DEPTH} tokens per pass (its traces are captured for that depth)",
            supported_k=(MTP_DEPTH,),
        )
    return types.SpecPlan(
        effective_k=MTP_DEPTH,
        lanes_per_request=1,
        # The MTP layer, its states and traces are inside the chain's own residency plan (built at open, for the one
        # resident sequence); vLLM's KV pool is not used, so a speculating request adds nothing to it.
        extra_bytes_per_seq=0,
        extra_bytes_per_token=0,
        accept_modes=(ACCEPT_MODE, ACCEPT_MODE_LOGITS) if logits else (ACCEPT_MODE,),
        drafter_state="internal",
        supports_narrow_decode=True,  # sampled requests decode plainly; the first step is a drafter-answered one
    )


@dataclass(frozen=True)
class Qwen38MTPRun:
    """One device pass the device has not committed yet: fed ``rows[0]`` at ``position``, accepted
    ``len(rows) - 1`` drafts, emitted ``[d_1 .. d_a, t']``; ``argmaxes`` are its ``1 + k`` verify columns and
    ``next_tokens`` the next pass's ``[t', d_1' .. d_k']``."""

    position: int
    rows: tuple[int, ...]
    emitted: tuple[int, ...]
    argmaxes: tuple[int, ...]
    next_tokens: tuple[int, ...]

    @property
    def accepted(self) -> int:
        return len(self.rows) - 1


@dataclass
class Qwen38MTPStats:
    """Per-request pass accounting (logged at ``release_request``)."""

    passes: int = 0
    bootstraps: int = 0
    committed_tokens: int = 0  # tokens the plugin committed from passes (sum of accepted counts)
    rollbacks: int = 0  # count mismatches resolved by a short leave
    declined: int = 0  # proposals declined (no room for a pass, a mismatch, a non-speculable request)
    one_row_steps: int = 0
    propose_s: float = 0.0
    settle_s: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "passes": self.passes,
            "bootstraps": self.bootstraps,
            "tokens_per_pass": round(self.committed_tokens / self.passes, 3) if self.passes else None,
            "rollbacks": self.rollbacks,
            "declined": self.declined,
            "one_row_steps": self.one_row_steps,
            "propose_ms_per_pass": round(1e3 * self.propose_s / self.passes, 3) if self.passes else None,
            "settle_ms": round(1e3 * self.settle_s, 3),
        }


@dataclass
class Qwen38MTPDriver:
    """The pass loop over a :class:`Qwen38VLLMSequence` (whose session mirrors the committed ids, PLE context and
    snapshot). ``run`` is the device's uncommitted last pass (verify mode) or None (the 1-row mode);
    ``offered`` the drafts published for the next verify."""

    sequence: Qwen38VLLMSequence
    drafts: int = MTP_DEPTH
    stop_ids: tuple[int, ...] = EOS_TOKEN_IDS
    run: Qwen38MTPRun | None = None
    offered: tuple[int, ...] | None = None
    sampled: bool = False  # the pass loop decides on the host (a sampled request); set by enter
    proposals_seen: int = 0
    stats: Qwen38MTPStats = field(default_factory=Qwen38MTPStats)
    clock: Any = field(default=time.perf_counter)
    # D42: the next pass is prelaunched (its commit of ``run``'s rows enqueued, ``session.committed`` extended by them)
    prelaunched: bool = False
    # D42: a drained prelaunched pass the plugin has not stepped on yet: its (token, drafts, position); the step on
    # exactly that block takes the pass (``run``) without running anything
    drained_step: tuple | None = None
    early: Counter = field(default_factory=Counter)  # early next pass counts (logged apart from the MTP stats)

    @property
    def session(self) -> Any:
        return self.sequence.session

    @property
    def chain(self) -> Any:
        return self.sequence.chain

    @property
    def position(self) -> int:
        """The position of the next token the device consumes (the plugin's column-0 position)."""

        committed = len(self.session.committed)
        return committed if self.run is None or self.prelaunched else committed + len(self.run.rows)

    def pass_fits(self, position: int) -> bool:
        return bool(self.chain.mtp_pass_fits(position))

    def _require_live(self) -> None:
        if self.sequence.failed:
            raise Qwen38ChatChainError("a device call failed earlier; the next prefill resets the sequence")
        if not self.sequence.active:
            raise Qwen38ChatChainError("decode without a prefill: no request owns the sequence")

    def _run_from(self, record: Any, token: int, position: int) -> Qwen38MTPRun:
        accepted = int(record.accepted)
        argmaxes = tuple(int(value) for value in record.argmaxes[: self.drafts + 1])
        if not 0 <= accepted <= self.drafts or len(argmaxes) != self.drafts + 1:
            raise Qwen38ChatChainError(f"pass record: accepted {accepted}, {len(argmaxes)} argmax columns")
        if int(record.tokens[0]) != token:
            raise Qwen38ChatChainError(f"the pass fed {record.tokens[0]} at row 0, the plugin's token is {token}")
        emitted = argmaxes[: accepted + 1]
        if any(not 0 <= value < TOKENIZER_SIZE for value in emitted):
            raise Qwen38ChatChainError(f"the pass emitted {emitted}: an LM-head padding row")
        next_tokens = tuple(int(value) for value in self.chain.mtp.chain.next_tokens)
        if len(next_tokens) != self.drafts + 1 or next_tokens[0] != emitted[-1]:
            raise Qwen38ChatChainError(f"next pass tokens {next_tokens} do not start at t' = {emitted[-1]}")
        return Qwen38MTPRun(position, (token, *emitted[:accepted]), emitted, argmaxes, next_tokens)

    # -- device passes ---------------------------------------------------------------------------------------------

    def enter(
        self, token: int, position: int, decide: Callable[..., Any] | None = None, spec_planner: Any = None
    ) -> Qwen38MTPRun:
        """1-row mode -> verify mode: the bootstrap pass with row 0 ``token`` (the server's first pass after the
        prompt); its first column is the next token whatever its placeholder drafts were. ``decide`` (a sampled
        request: ``sampling_step.accept_pass`` bound to it) runs the split verify, the host deciding every pass of the
        loop; None runs the fused greedy verify. ``spec_planner`` (D26, with ``decide``) lets the device decide the
        split passes."""

        self._require_live()
        if self.run is not None:
            raise Qwen38ChatChainError("the pass loop is already active")
        session = self.session
        if position != len(session.committed):
            raise Qwen38ChatChainError(f"runner position {position} vs device position {len(session.committed)}")
        try:
            if token != self.sequence.row_token:
                self.chain.write_token_row(token)  # the row the server's pass loop starts from (the pending token)
            self.sequence.row_token = None
            # The mode switch synchronizes: outside the loop guard, as the server's _generate_mtp
            if decide is None:
                record = self.chain.mtp_enter(token, session.ple_context)
            elif spec_planner is None:
                record = self.chain.mtp_enter(token, session.ple_context, decide=decide)
            else:
                record = self.chain.mtp_enter(
                    token, session.ple_context, decide=decide, spec_planner=spec_planner
                )
            self.run = self._run_from(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise
        self.sampled = decide is not None
        self.offered = None
        self.stats.passes += 1
        self.stats.bootstraps += 1
        return self.run

    def step(self, token: int, drafts: Sequence[int], position: int) -> Qwen38MTPRun:
        """One pass on the verify block ``[token, *drafts]``: the block must be the offered one (a prefix of it)."""

        self._require_live()
        if self.drained_step is not None:
            # D42: the pass this block asks for already ran (drained); it is the pending pass
            drafts = tuple(int(value) for value in drafts)
            if (token, drafts, position) != self.drained_step:
                raise Qwen38ChatChainError(
                    f"verify block {[token, *drafts]} at {position} is not the drained pass's {self.drained_step}"
                )
            self.drained_step = None
            self.stats.passes += 1
            return self.run
        run, offered = self.run, self.offered
        if run is None or offered is None:
            raise Qwen38ChatChainError(
                "a decode in verify mode without a published proposal: Qwen38MTPForCausalLM needs vLLM's speculative "
                f"config --speculative-config '{SPECULATIVE_CONFIG}'"
            )
        drafts = tuple(int(value) for value in drafts)
        if self.prelaunched and (
            token != run.next_tokens[0] or drafts != offered or position != self.position
        ):
            self.drain()  # D42: never leave a prelaunched pass outstanding
            raise Qwen38ChatChainError(
                f"verify block {[token, *drafts]} at {position} is not the prelaunched pass {list(run.next_tokens)}"
            )
        if token != run.next_tokens[0] or drafts != offered[: len(drafts)]:
            raise Qwen38ChatChainError(
                f"verify block {[token, *drafts]} is not the device's next pass {list(run.next_tokens)}"
            )
        if position != self.position:
            raise Qwen38ChatChainError(f"runner position {position} vs device position {self.position}")
        try:
            if self.prelaunched:
                # D42: the commit and the first part of this pass were enqueued at the last pass's end (prelaunch)
                self.prelaunched = False
            else:
                # The previous pass's rows are committed first, as the server's loop does: a sampled pass's decision
                # reads session.committed as the history before its row 0.
                self.session.committed.extend(run.rows)
            with self.chain.loop_guard():
                record = self.chain.mtp_step()  # commits the previous pass's rows, then verify + draft
            self.run = self._run_from(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise
        self.offered = None
        self.stats.passes += 1
        return self.run

    def prelaunch_refusal(self) -> str | None:
        """D42: why the next pass cannot be prelaunched now (None: it can): after a verify pass (not a bootstrap: its
        placeholder drafts can match, so the plugin may commit fewer rows), before the proposal."""

        if self.sequence.failed or not self.sequence.active:
            return "sequence"
        if self.run is None or self.offered is not None or self.prelaunched or self.drained_step is not None:
            return "pass loop state"
        if not self.pass_fits(self.position):
            return "no room"
        return self.chain.mtp_prelaunch_refusal()

    def prelaunch(self) -> None:
        """D42: the next pass's commit and first part now, before the plugin's between-step work. The caller (the
        adapter, on the plugin's gate) guarantees the plugin commits all of ``run``'s rows and steps on its next
        tokens; ``propose`` refuses anything else."""

        why = self.prelaunch_refusal()
        if why is not None:
            raise Qwen38ChatChainError(f"the next pass cannot be prelaunched: {why}")
        try:
            self.session.committed.extend(self.run.rows)  # as step() does first (the planner reads the history)
            self.prelaunched = True
            with self.chain.loop_guard():
                self.chain.mtp_prelaunch()
        except BaseException:
            self.sequence.failed = True
            raise

    def drain(self) -> None:
        """D42: a prelaunched pass the plugin will not step on (a release, a prefill, a mismatch): run it to its
        readback now; it becomes the pending pass (as if the plugin had stepped on it and the request ended)."""

        if not self.prelaunched:
            return
        run = self.run
        token, position = run.next_tokens[0], len(self.session.committed)
        try:
            self.prelaunched = False
            with self.chain.loop_guard():
                record = self.chain.mtp_step()
            self.adopt_drained(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise

    def adopt_drained(self, record: Any, token: int, position: int) -> None:
        """D42: the drained pass becomes the pending pass; the plugin's step on its block (if one comes) takes it.
        ``stats.passes`` counts it only then."""

        self.drained_step = (int(token), tuple(self.offered or ()), int(position))
        self.run = self._run_from(record, token, position)
        self.offered = None
        self.early["drained"] += 1

    def settle(self, rows: int, *, consume_next: bool = False) -> None:
        """Verify mode -> 1-row mode: commit ``rows`` of the last pass (fewer than accepted roll the rest back) and
        leave the row as the server's ``_mtp_settle`` does: the model's next token unconsumed, or (``consume_next``,
        all rows) fed by a forced step."""

        run = self.run
        if run is None:
            return
        if self.prelaunched:
            raise Qwen38ChatChainError("settle with a prelaunched pass: drain it first (D42)")
        self.drained_step = None
        if not 1 <= rows <= len(run.rows) or (consume_next and rows != len(run.rows)):
            raise Qwen38ChatChainError(f"settle {rows} rows (consume {consume_next}) of a {len(run.rows)}-row pass")
        started = self.clock()
        session = self.session
        self.run, self.offered = None, None
        try:
            session.ple_context = self.chain.mtp_leave(position=run.position + rows, committed_rows=rows)
            session.committed.extend(run.rows[:rows])
            if consume_next:
                session._forced_step(run.emitted[-1])
                self.sequence.row_token = None
            else:
                self.chain.write_token_row(run.emitted[rows - 1])
                self.sequence.row_token = run.emitted[rows - 1]
        except BaseException:
            self.sequence.failed = True
            raise
        self.stats.settle_s += self.clock() - started

    def settle_for_prompt(self, token_ids: Sequence[int]) -> int | None:
        """Before a prefill: settle the last request's uncommitted pass against the new history ``token_ids``.

        The pass's rows and ``t'`` that the history repeats are what the plugin delivered of it (vLLM cuts a step's
        tokens at a stop, ``max_tokens`` or a stop string after the step ran). As the server's settle: a delivered
        stop token is consumed; otherwise the last delivered token stays unconsumed in the row. A history that does
        not repeat the pass's first row commits that row and leaves the prefix rule to restore or reset. Returns the
        rows committed (None: nothing was pending)."""

        self.drain()
        run = self.run
        if run is None:
            return None
        committed = self.session.committed
        start = len(committed)
        tokens = [int(value) for value in token_ids]
        delivered = [*run.rows, run.emitted[-1]]
        matched = 0
        if tokens[:start] == committed:
            while (
                matched < len(delivered)
                and start + matched < len(tokens)
                and tokens[start + matched] == delivered[matched]
            ):
                matched += 1
        stop = next((index for index in range(1, matched) if delivered[index] in self.stop_ids), None)
        if stop is not None and stop < len(run.rows):
            rows, consume = stop + 1, False  # through the stop token
        elif stop is not None:
            rows, consume = len(run.rows), True  # the stop token is t': a forced step consumes it
        else:
            rows, consume = max(1, min(matched - 1, len(run.rows))), False
        self.settle(rows, consume_next=consume)
        return rows

    # -- the contract's calls ------------------------------------------------------------------------------------

    def propose(self, count: int, committed_tokens: Sequence[int]) -> tuple[tuple[int, ...], int]:
        """After a commit of ``count`` tokens: the drafts the last pass assembled and how many are offered (0:
        declined, back in 1-row mode or not in verify mode at all)."""

        started = self.clock()
        self.proposals_seen += 1
        run = self.run
        try:
            if run is None:
                return (), 0
            if self.offered is not None:
                raise Qwen38ChatChainError("a second proposal for one pass")
            if not 1 <= count <= len(run.rows):
                # The plugin cannot commit more than the device accepted: its walk reads the same columns.
                raise Qwen38ChatChainError(
                    f"the plugin committed {count} tokens of a pass that accepted {run.accepted} drafts"
                )
            if tuple(int(value) for value in committed_tokens[:count]) != run.emitted[:count]:
                raise Qwen38ChatChainError(
                    f"committed {list(committed_tokens[:count])} vs the pass's emitted {list(run.emitted)}"
                )
            if self.prelaunched and count != len(run.rows):
                # The prelaunched pass already enqueued the commit of every row: the gate promised all of them.
                self.sequence.failed = True
                raise Qwen38ChatChainError(
                    f"the plugin committed {count} of a prelaunched pass's {len(run.rows)} rows (D42 gate violated)"
                )
            if count < len(run.rows):
                self.stats.rollbacks += 1
                self.stats.declined += 1
                self.settle(count)
                return (), 0
            if not self.pass_fits(run.position + len(run.rows)):
                self.stats.declined += 1
                self.settle(count)
                return (), 0
            self.offered = run.next_tokens[1:]
            return self.offered, self.drafts
        finally:
            if run is not None:
                self.stats.committed_tokens += int(count)
            self.stats.propose_s += self.clock() - started

    def close(self) -> None:
        """Before the chain closes: back to the 1-row mode (one row committed), skipped after a failed device call."""

        if self.prelaunched and not self.sequence.failed:
            self.drain()
        if self.run is not None and not self.sequence.failed:
            self.settle(1)
        self.run, self.offered, self.prelaunched, self.drained_step = None, None, False, None


def _rows(value: Any, name: str, width: int) -> list[int]:
    tensor = torch.as_tensor(value)
    if tensor.dim() != 2 or tuple(tensor.shape) != (1, width):
        raise Qwen38VLLMError(f"one resident sequence: {name} must be [1, {width}], got {tuple(tensor.shape)}")
    return [int(item) for item in tensor[0].tolist()]


class Qwen38MTPForCausalLM(Qwen38ForCausalLM):
    """:class:`Qwen38ForCausalLM` on the MTP chain, speculating through the plugin's model-owned drafter (module
    docstring)."""

    # The registered class's declarations (the speculative ones included): the plugin reads them off that class at
    # config time.
    model_capabilities = dict(Qwen38ForCausalLM.model_capabilities)

    def __init__(
        self, sequence: Qwen38VLLMSequence, *, vllm_config: Any = None, prefix: str = "", **kwargs: Any
    ) -> None:
        super().__init__(sequence, vllm_config=vllm_config, prefix=prefix, **kwargs)
        self.mtp = Qwen38MTPDriver(sequence, drafts=self.mtp_depth())
        # D42: the plugin's early_next_pass gate on each argmax_ids verify (QWEN38_EARLY_NEXT_PASS: on at TP2)
        self.early_next_pass = early_next_pass_from_env()
        if self.early_next_pass:
            self.model_capabilities = {**self.model_capabilities, "supports_early_next_pass": True}
        # The MTP chain has no device sampler (the base then declares 0), yet its sampled rows are the server's: the
        # host loop on the candidate row, the passes decided on the host (module docstring). top_k in [1, 32] routes
        # them here; QWEN38_VLLM_DEVICE_SAMPLER=0 keeps every sampled row on vLLM's host sampler instead.
        if self.settings is None or self.settings.device_sampler:
            self.model_capabilities["max_device_top_k"] = MAX_TOP_K
        if sequence.prefix_store is not None:
            # D9: vLLM's mamba "align" scheduler splits a prompt even within the step budget (it stops a chunk at a
            # shared-prefix junction whose GDN state it has not cached, to cache it there), and the MTP layer's row of
            # a chunk's last token needs the token after it. This instance (the plugin's model runner reads its
            # declaration per step) asks for every prefill row's whole sequence, so each chunk runs the passes of the
            # whole prompt's plan (Qwen38VLLMSequence.prefill(sequence_tokens=), M4 W18's form) and its MTP rows get
            # their following tokens. One sequence: the scheduler's one-prefill-per-step rule changes nothing here.
            self.model_capabilities = {**self.model_capabilities, "prefill_reads_whole_sequence": True}

    @classmethod
    def mtp_depth(cls) -> int:
        return MTP_DEPTH

    @classmethod
    def spec_plan(cls, vllm_config: Any, max_num_seqs: int, requested_k: int) -> Any:
        return mtp_spec_plan(vllm_config, max_num_seqs, requested_k)

    # -- forward calls ---------------------------------------------------------------------------------------------

    def prefill_forward(self, *, tokens: torch.Tensor, prompt_lens: Any, **kwargs: Any) -> Any:
        """Settle the last request's pending pass against this history, then the base prefill."""

        end = _first(prompt_lens, "prompt_lens")
        self._drain_early()
        if tokens.dim() == 2 and tokens.shape[0] == 1 and 0 < end <= tokens.shape[1] and not self.sequence.failed:
            self.mtp.settle_for_prompt(tokens[0, :end].tolist())
        self.mtp.stats = Qwen38MTPStats()
        self.mtp.early = Counter()
        return super().prefill_forward(tokens=tokens, prompt_lens=prompt_lens, **kwargs)

    def decode_forward(self, *, tokens: torch.Tensor, start_pos: Any, **kwargs: Any) -> Any:
        gate = kwargs.pop("early_next_pass", None)
        spec_mode = kwargs.get("spec_mode")
        if self.mtp.prelaunched and spec_mode is None:
            self._drain_early()  # D42: only a verify resumes a prelaunched pass
        paged = self.paged_chain if self.mtp.prelaunched else None
        writes = None if paged is None else paged.page_table.writes
        self._sync_page_table(kwargs.get("page_table"))  # M4 W16b: before any pass writes the pools
        if writes is not None and paged.page_table.writes != writes:
            # D42: the prelaunch's margin (_early_refusal) keeps the rows the prefix touched in blocks it already had
            self.mtp.early["table_after_prefix"] += 1
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid_drafts = kwargs.pop("num_valid_drafts", None)
        accepted_counts = kwargs.pop("accepted_counts", None)
        if (spec_mode is None) != (num_valid_drafts is None):
            raise Qwen38VLLMError("spec_mode and num_valid_drafts arrive together (the contract's verify call)")
        sampling_params = kwargs.get("sampling_params")
        kind = device_row_kind(sampling_params)
        if kind == "sampled":
            self._begin_moved_request(sampling_params)
            start = torch.as_tensor(start_pos).reshape(-1)
            if start.numel():
                sync_output_start(
                    self.sequence.sampling_request,
                    int(start[0]),
                    kwargs.get("output_tokens"),
                    last_token=int(torch.as_tensor(tokens).reshape(-1)[0]),
                )
        if spec_mode is None:
            return self._ordinary_decode(tokens, start_pos, kind, accepted_counts, kwargs)
        return self._verify(tokens, start_pos, num_valid_drafts, accepted_counts, spec_mode, kind, kwargs, gate)

    # -- D42: the early next pass --------------------------------------------------------------------------------

    def _drain_early(self) -> None:
        """A prelaunched pass the plugin will not step on: run it to its readback (``Qwen38MTPDriver.drain``)."""

        if self.mtp.prelaunched and not self.sequence.failed:
            self.mtp.drain()

    def _early_refusal(self, kind: str) -> str | None:
        """The adapter's own conditions for prelaunching the next pass (None: it may)."""

        driver = self.mtp
        if kind == "sampled":
            mtp = getattr(driver.chain, "mtp", None)
            if mtp is None or mtp.chain is None or mtp.chain.spec_planner is None:
                return "host decision"
            request = self.sequence.sampling_request
            if request is None or getattr(request.parameters, "penalizes", False):
                return "penalized"
        paged = self.paged_chain
        if paged is not None:
            # the next pass's rows and vLLM's lookahead stay inside the blocks synced now: the next step's sync then
            # writes no block the prelaunched prefix depends on (a block vLLM adds lies past its rows)
            page_size = paged.paging.page_size
            if -(-(driver.position + 2 * (driver.drafts + 1)) // page_size) > len(paged.page_table.block_ids):
                return "page block"
        return driver.prelaunch_refusal()

    def _maybe_prelaunch(self, gate: Callable[..., Any] | None, kind: str, run: Qwen38MTPRun) -> None:
        """After a verify pass: the next pass's first part now, when the plugin's gate and the adapter agree."""

        early = self.mtp.early
        if gate is None:
            return
        if not self.early_next_pass:
            early["off"] += 1
            return
        why = self._early_refusal(kind)
        if why is None:
            why = gate({0: run.emitted})
        if why is not None:
            early[f"fallback:{why}"] += 1
            return
        self.mtp.prelaunch()
        early["early"] += 1

    def _decide(self, kind: str) -> Callable[..., Any] | None:
        """The pass loop's decision for this request: None (greedy: the fused verify decides on the device) or the
        server's ``accept_pass`` bound to the request's sampler state (its generator, its prompt length)."""

        if kind != "sampled":
            return None
        request = self.sequence.sampling_request
        if request is None:
            raise Qwen38ChatChainError("a sampled row without a sampling request")
        request.mtp_drafting = "drafted"
        return partial(sampling_step.accept_pass, self.sequence.session, request, request.prompt_tokens)

    def _spec_planner(self, kind: str) -> Any:
        """D26: the device accept planner of a sampled request the device policy serves, on a chain whose split traces
        carry the accept program (QWEN38_MTP_SPEC_DEVICE_ACCEPT on); None keeps the host decision."""

        if kind != "sampled" or not getattr(self.sequence.chain, "mtp_spec_device_accept", False):
            return None
        request = self.sequence.sampling_request
        if request is None or sampling_step.spec_device_admission(request) is not None:
            return None
        return sampling_step.Qwen38SpecDevicePlanner(request)

    def _ordinary_decode(self, tokens, start_pos, kind, accepted_counts, kwargs) -> torch.Tensor:
        driver = self.mtp
        if accepted_counts is not None and _first(accepted_counts, "accepted_counts") != 1:
            # Only after a multi-token commit shared with a non-speculable row (batch > 1): never on one sequence.
            raise Qwen38VLLMError(f"an ordinary decode after a multi-token commit: accepted_counts {accepted_counts}")
        if tokens.dim() != 2 or tuple(tokens.shape) != (1, 1):
            raise Qwen38VLLMError(f"one resident sequence: decode tokens must be [1, 1], got {tuple(tokens.shape)}")
        token, position = int(tokens[0, 0]), _first(start_pos, "start_pos")
        if driver.run is not None:
            # Verify mode, yet no verify: the plugin never asked for the proposal (no speculative config), or an
            # offered one was dropped (a non-speculable row, batch > 1).
            raise Qwen38ChatChainError(
                "an ordinary decode while a pass is pending: Qwen38MTPForCausalLM needs vLLM's speculative config "
                f"--speculative-config '{SPECULATIVE_CONFIG}'"
            )
        if kind != "host" and driver.pass_fits(position):
            self._check_decode_kwargs(kwargs)
            started = self.timing.start()
            run = driver.enter(token, position, self._decide(kind), self._spec_planner(kind))
            self.timing.step_done(started)
            return torch.tensor([[run.emitted[0]]], dtype=torch.int32)
        driver.stats.one_row_steps += 1
        return super().decode_forward(tokens=tokens, start_pos=start_pos, **kwargs)

    def _verify(self, tokens, start_pos, num_valid_drafts, accepted_counts, spec_mode, kind, kwargs, gate=None) -> Any:
        types = spec_types()
        driver = self.mtp
        width = driver.drafts + 1
        if spec_mode != ACCEPT_MODE:
            raise Qwen38VLLMError(f"spec_mode {spec_mode!r}: this plan serves {ACCEPT_MODE!r} only")
        if kind == "host":
            raise Qwen38VLLMError(
                "an argmax_ids verify of a host-sampled row (the plugin certifies device-sampled rows only)"
            )
        self._check_decode_kwargs(kwargs)
        block = _rows(tokens, "verify tokens", width)
        positions = _rows(start_pos, "verify start_pos", width)
        valid = _first(num_valid_drafts, "num_valid_drafts")
        counts = 1 if accepted_counts is None else _first(accepted_counts, "accepted_counts")
        if not 0 <= valid <= driver.drafts or positions[0] < 0:
            raise Qwen38VLLMError(f"verify row: num_valid_drafts {valid}, positions {positions}")
        if positions[: valid + 1] != list(range(positions[0], positions[0] + valid + 1)):
            raise Qwen38VLLMError(f"verify positions {positions} are not consecutive over {valid} drafts")
        token, position, drafts = block[0], positions[0], block[1 : valid + 1]
        started = self.timing.start()
        stepped = False
        if driver.run is not None:
            if (kind == "sampled") != driver.sampled:
                raise Qwen38VLLMError(
                    f"a {kind} verify of a pass loop entered {'sampled' if driver.sampled else 'greedy'}"
                )
            run = driver.step(token, drafts, position)
            stepped = True
        elif valid:
            raise Qwen38VLLMError(f"a verify of {valid} drafts in the 1-row mode (none was offered)")
        elif driver.pass_fits(position):
            # the step after a rollback (counts {counts})
            run = driver.enter(token, position, self._decide(kind), self._spec_planner(kind))
        else:
            # No room for a pass: one 1-row step answers column 0 (the only column a draftless walk reads).
            driver.stats.one_row_steps += 1
            residue = self.sequence.step(token, position)
            first = self.sequence.read_token() if kind == "greedy" else self.sequence.sample(residue)
            self.timing.step_done(started)
            argmax = torch.full((1, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            argmax[0, 0] = first
            return types.VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax)
        self.timing.step_done(started)
        if stepped:
            self._maybe_prelaunch(gate, kind, run)
        # The pass's decision [d_1 .. d_a, t'], then PLACEHOLDER_TOKEN_ID: the walk stops at t', which never equals
        # the draft it replaced (greedy: the argmax that rejected it; sampled: x*, drawn with that draft excluded).
        argmax = torch.full((1, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        argmax[0, : len(run.emitted)] = torch.tensor(run.emitted, dtype=torch.int32)
        return types.VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax)

    def _log_route(self, route: str, *, switched: bool = False) -> None:
        if route != "host-loop":
            super()._log_route(route, switched=switched)
            return
        when = "from this step on" if switched else "request"
        parameters = sampling_step.parameters_as_dict(self.sequence.sampling_request.parameters)
        logger.info("qwen38 sampling (%s): the server's sampled MTP pass loop (host-decided), %s", when, parameters)

    def _check_decode_kwargs(self, kwargs: dict) -> None:
        """The base decode's refusals that apply to a pass (the 1-row path checks its own)."""

        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract 1: reset_batch is not accepted")
        if kwargs.get("defer_device_sampling"):
            raise Qwen38VLLMError("deferred (grammar) device sampling is not declared")
        if not kwargs.get("reload_inputs", True):
            raise Qwen38VLLMError("host tokens are authoritative on this adapter: reload_inputs must be True")
        slot_remap = kwargs.get("slot_remap")
        if slot_remap is not None and [int(slot) for slot in slot_remap] != [0]:
            raise Qwen38VLLMError(f"one resident sequence: slot_remap must be None or [0], got {list(slot_remap)}")
        try:
            vllm_vision.check_rope_deltas(kwargs.get("rope_deltas_all_users"), self.sequence.rope_delta)
        except vllm_vision.Qwen38VLLMVisionError as error:
            raise Qwen38VLLMError(str(error)) from error

    def propose_draft_tokens(
        self,
        num_drafts: int,
        committed_tokens: torch.Tensor,
        committed_positions: torch.Tensor,
        accepted_counts: torch.Tensor,
        hidden: Any = None,
    ) -> Any:
        """The drafts of the pass that answered this step (nothing runs on the device), or none (``num_valid`` 0)."""

        types = spec_types()
        driver = self.mtp
        if int(num_drafts) != driver.drafts:
            raise Qwen38VLLMError(f"num_drafts {num_drafts}: the chain drafts {driver.drafts}")
        block = _rows(committed_tokens, "committed_tokens", driver.drafts + 1)
        count = _first(accepted_counts, "accepted_counts")
        position = int(torch.as_tensor(committed_positions).reshape(-1)[0])
        ids = torch.full((1, driver.drafts), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
        if position < 0:  # a padding row: no request owns it
            return types.DraftOutput(draft_token_ids=ids, num_valid=torch.zeros(1, dtype=torch.int32))
        drafts, offered = driver.propose(count, block)
        if offered:
            ids[0, :offered] = torch.tensor(drafts[:offered], dtype=torch.int32)
        return types.DraftOutput(draft_token_ids=ids, num_valid=torch.tensor([offered], dtype=torch.int32))

    # -- lifecycle -------------------------------------------------------------------------------------------------

    def warmup_model_decode(self, **kwargs: Any) -> None:
        """The base smoke, then one MTP round trip (bootstrap, a proposal, a pass, a short settle) and a reset."""

        warmed = self.warmed
        super().warmup_model_decode(**kwargs)
        if warmed or (self.settings is not None and not self.settings.warmup_smoke):
            return
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import WARMUP_PROMPT_TOKEN_IDS

        started = time.perf_counter()
        sequence, driver = self.sequence, self.mtp
        sequence.prefill(WARMUP_PROMPT_TOKEN_IDS)
        first = sequence.read_token()
        run = driver.enter(first, len(WARMUP_PROMPT_TOKEN_IDS))
        drafts, offered = driver.propose(len(run.rows), run.emitted)
        if offered:
            driver.step(run.next_tokens[0], drafts, driver.position)
        driver.settle(1)
        sequence.reset()
        driver.stats = Qwen38MTPStats()
        logger.info("qwen38 MTP warmup smoke: %.2f s", time.perf_counter() - started)

    def release_request(self, slot: int) -> None:
        """The request ended: its last pass stays pending until the next prefill settles it (module docstring)."""

        self._drain_early()  # D42: an abort that reached the engine after the gate answered
        if self.mtp.early:
            logger.info("qwen38 early next pass: %s", dict(sorted(self.mtp.early.items())))
            self.mtp.early = Counter()
        if self.timing.last_return is not None:
            request = self.sequence.sampling_request
            if request is not None and request.mtp_drafting == "drafted":
                logger.info("qwen38 MTP request: %s, sampled %s", self.mtp.stats.summary(), request.mtp.as_dict())
            else:
                logger.info("qwen38 MTP request: %s", self.mtp.stats.summary())
            twins = mtp_v2.sampled_head_counts()  # D39: cumulative sampled-draft head passes (only once any ran)
            if any(twins.values()):
                logger.info("qwen38 MTP sampled-draft head passes (cumulative): %s", twins)
        super().release_request(slot)

    def release_persistent_capture(self) -> None:
        if not self.closed:
            try:
                self.mtp.close()
            except BaseException:
                logger.exception("qwen38: leaving the MTP pass loop failed before the chain close")
        super().release_persistent_capture()
