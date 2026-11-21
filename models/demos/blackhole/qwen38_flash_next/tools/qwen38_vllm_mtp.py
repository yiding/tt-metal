# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP speculative decoding under vLLM (M3 task V7): :class:`Qwen38MTPForCausalLM`, depth 4, greedy.

The class is :class:`~models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm.Qwen38ForCausalLM` on the chat
server's MTP chain (``mtp=4``, sampling captured, host sampler: the server's TP1 / TP2 default), served through
vllm-tt-plugin's spec-decode contract (``docs/SPEC_DECODE_CONTRACT.md``) with the model-owned drafter
(``custom_class``) and the ``argmax_ids`` accept mode. It is selected with the plugin's existing class override and
vLLM's speculative config::

    TT_MODEL_CLASS_OVERRIDES=Qwen4ExpForConditionalGeneration=models.demos.blackhole.qwen38_flash_next.tools.\
qwen38_vllm_mtp:Qwen38MTPForCausalLM
    --speculative-config '{"method": "custom_class", "model": "vllm_tt_plugin.model_owned_drafter",
                           "num_speculative_tokens": 4}' --no-async-scheduling \
    --hf-overrides '{"architectures": ["TTQwen4ExpForConditionalGeneration"]}'

``--hf-overrides`` is needed because vLLM core's ``Qwen4ExpForConditionalGenerationConfig.verify_and_update_config``
refuses every speculative method but its native ``mtp`` and n-gram ones; it runs while the engine config is built,
before the plugin renames the architecture, and the TT architecture name skips it. (Without the speculative config
the class refuses its first verify-mode decode with an error naming the missing config.)

**Mapping.** The chain's pass loop is the contract's verify / propose cycle with no work moved:

* A device pass (``mtp_step``) commits the previous pass's accepted rows, verifies ``[t, d_1 .. d_4]``, decides the
  acceptance on the device and drafts the next pass's ``[t', d_1' .. d_4']`` (read back with the verify row, no extra
  read). ``decode_forward`` runs one pass per verify call and answers with the pass's 5 argmax columns; the plugin's
  greedy accept walk compares the same columns with the same drafts, so it accepts exactly what the device accepted.
* ``propose_draft_tokens`` runs nothing on the device: it returns the drafts the last pass already assembled, after
  checking that the plugin committed as many tokens as the device did.
* The first decode step after a prefill is the plugin's ordinary ``[1, 1]`` decode (``supports_narrow_decode``):
  greedy, it is answered by the chain's bootstrap pass (``mtp_enter``, the server's first pass), whose first
  column is the step's token (a drafter-answered ordinary decode; contract section 4d).
* A count mismatch (the plugin committed fewer tokens than the device accepted: a short ``num_valid_drafts`` near
  ``max_model_len``, or the bootstrap's placeholder drafts matching) is resolved by leaving verify mode with that
  many rows (``mtp_leave`` rolls the rest back) and declining to draft (``num_valid`` 0); the next step bootstraps
  again.
* A request's last pass stays uncommitted on the device (vLLM decides stops after the step; the plugin never says
  how many of the last tokens the client kept). The next prefill settles it against the new prompt
  (:meth:`Qwen38MTPDriver.settle_for_prompt`): the rows the prompt repeats are committed as the server's
  ``_mtp_settle`` would (through a stop token; else the last delivered token is left unconsumed), the rest rolled
  back, and the prompt then meets the device state by the usual prefix rule.

Sampled or penalized requests (and logprobs) are not speculable on an ``argmax_ids``-only plan: the plugin sends them
as ordinary decodes, which this class serves on the 1-row path with the plugin's host sampler (MTP off for that
request). The MTP chain has no device sampler (the server refuses ``--device-sampler`` with ``--mtp``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS, TOKENIZER_SIZE
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import (
    Qwen38ForCausalLM,
    Qwen38VLLMError,
    Qwen38VLLMSamplingRow,
    Qwen38VLLMSequence,
    _first,
)

logger = logging.getLogger("vllm.qwen38_flash_next.mtp")

MTP_DEPTH = 4  # the server's default --mtp at TP1 / TP2; the chain's traces are captured for one depth
SPEC_METHOD = "custom_class"
ACCEPT_MODE = "argmax_ids"
PLACEHOLDER_TOKEN_ID = -1  # the plugin's PLACEHOLDER_TOKEN_ID (vllm_tt_plugin.spec_decode)


def device_greedy_row(sampling_params: Any) -> bool:
    """Whether the plugin's device-sampling row is greedy (the only device-routed row on the MTP chain: it has no
    device sampler, so ``max_device_top_k`` is 0 and sampled rows stay on vLLM's host sampler). A device-routed
    sampled or penalized row means the plugin's routing changed: refused by name."""

    row = Qwen38VLLMSamplingRow.from_params(sampling_params)
    why = row.refusal()
    if why is not None:
        raise Qwen38VLLMError(why)
    if not row.greedy:
        raise Qwen38VLLMError(
            f"device sampling of temperature {row.temperature} on the MTP chain (no device sampler; "
            "max_device_top_k 0 keeps sampled rows on vLLM's host sampler)"
        )
    return True


def spec_types() -> Any:
    """The plugin's contract value types (``SpecPlan``, ``SpecReject``, ``DraftOutput``, ``VerifyOutput``): imported
    when called, so this module imports without the plugin (the no-device suites patch this)."""

    from vllm_tt_plugin import spec_decode

    return spec_decode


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
    proposals_seen: int = 0
    stats: Qwen38MTPStats = field(default_factory=Qwen38MTPStats)
    clock: Any = field(default=time.perf_counter)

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
        return committed if self.run is None else committed + len(self.run.rows)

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

    def enter(self, token: int, position: int) -> Qwen38MTPRun:
        """1-row mode -> verify mode: the bootstrap pass with row 0 ``token`` (the server's first pass after the
        prompt); its first column is the next token whatever its placeholder drafts were."""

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
            record = self.chain.mtp_enter(token, session.ple_context)
            self.run = self._run_from(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise
        self.offered = None
        self.stats.passes += 1
        self.stats.bootstraps += 1
        return self.run

    def step(self, token: int, drafts: Sequence[int], position: int) -> Qwen38MTPRun:
        """One pass on the verify block ``[token, *drafts]``: the block must be the offered one (a prefix of it)."""

        self._require_live()
        run, offered = self.run, self.offered
        if run is None or offered is None:
            raise Qwen38ChatChainError(
                "a decode in verify mode without a published proposal: Qwen38MTPForCausalLM needs vLLM's speculative "
                f"config (method {SPEC_METHOD!r}, num_speculative_tokens {self.drafts}); without it serve "
                "Qwen38ForCausalLM"
            )
        drafts = tuple(int(value) for value in drafts)
        if token != run.next_tokens[0] or drafts != offered[: len(drafts)]:
            raise Qwen38ChatChainError(
                f"verify block {[token, *drafts]} is not the device's next pass {list(run.next_tokens)}"
            )
        if position != self.position:
            raise Qwen38ChatChainError(f"runner position {position} vs device position {self.position}")
        try:
            with self.chain.loop_guard():
                record = self.chain.mtp_step()  # commits the previous pass's rows, then verify + draft
            self.session.committed.extend(run.rows)
            self.run = self._run_from(record, token, position)
        except BaseException:
            self.sequence.failed = True
            raise
        self.offered = None
        self.stats.passes += 1
        return self.run

    def settle(self, rows: int, *, consume_next: bool = False) -> None:
        """Verify mode -> 1-row mode: commit ``rows`` of the last pass (fewer than accepted roll the rest back) and
        leave the row as the server's ``_mtp_settle`` does: the model's next token unconsumed, or (``consume_next``,
        all rows) fed by a forced step."""

        run = self.run
        if run is None:
            return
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

        if self.run is not None and not self.sequence.failed:
            self.settle(1)
        self.run, self.offered = None, None


def _rows(value: Any, name: str, width: int) -> list[int]:
    tensor = torch.as_tensor(value)
    if tensor.dim() != 2 or tuple(tensor.shape) != (1, width):
        raise Qwen38VLLMError(f"one resident sequence: {name} must be [1, {width}], got {tuple(tensor.shape)}")
    return [int(item) for item in tensor[0].tolist()]


class Qwen38MTPForCausalLM(Qwen38ForCausalLM):
    """:class:`Qwen38ForCausalLM` on the MTP chain, speculating through the plugin's model-owned drafter (module
    docstring)."""

    model_capabilities = {
        **Qwen38ForCausalLM.model_capabilities,
        "max_device_top_k": 0,  # sampled rows: the host sampler (the MTP chain has no device sampler)
        "supports_spec_decode": True,
        "spec_requirements": ["device_propose"],  # the drafter keeps its hidden state on the device
    }

    def __init__(self, sequence: Qwen38VLLMSequence, *, vllm_config: Any = None, prefix: str = "", **kwargs: Any) -> None:
        super().__init__(sequence, vllm_config=vllm_config, prefix=prefix, **kwargs)
        self.mtp = Qwen38MTPDriver(sequence, drafts=self.mtp_depth())

    @classmethod
    def mtp_depth(cls) -> int:
        return MTP_DEPTH

    @classmethod
    def get_max_tokens_all_users(cls, **kwargs: Any) -> int:
        """The base budget plus the scheduler's speculative lookahead (``k + 1`` per sequence)."""

        seqs = max(int(kwargs.get("max_num_seqs") or 1), 1)
        return super().get_max_tokens_all_users(**kwargs) + (cls.mtp_depth() + 1) * seqs

    @classmethod
    def spec_plan(cls, vllm_config: Any, max_num_seqs: int, requested_k: int) -> Any:
        """Depth 4 for one sequence: the chain's verify / draft traces are captured for one depth."""

        types = spec_types()
        depth = cls.mtp_depth()
        method = getattr(getattr(vllm_config, "speculative_config", None), "method", SPEC_METHOD)
        if str(method) != SPEC_METHOD:
            return types.SpecReject(f"the drafter is the chain's MTP layer: method {SPEC_METHOD!r}, not {method!r}")
        if max_num_seqs != 1:
            return types.SpecReject(f"one resident sequence: --max-num-seqs 1, got {max_num_seqs}")
        if requested_k < depth:
            return types.SpecReject(
                f"the chain drafts {depth} tokens per pass (its traces are captured for that depth)",
                supported_k=(depth,),
            )
        return types.SpecPlan(
            effective_k=depth,
            lanes_per_request=1,
            # The MTP layer, its states and traces are inside the chain's own residency plan (built at open, for
            # the one resident sequence); vLLM's KV pool is not used, so a speculating request adds nothing to it.
            extra_bytes_per_seq=0,
            extra_bytes_per_token=0,
            accept_modes=(ACCEPT_MODE,),
            drafter_state="internal",
            supports_narrow_decode=True,  # sampled requests decode plainly; the first step is a drafter-answered one
        )

    # -- forward calls ---------------------------------------------------------------------------------------------

    def prefill_forward(self, *, tokens: torch.Tensor, prompt_lens: Any, **kwargs: Any) -> Any:
        """Settle the last request's pending pass against this history, then the base prefill."""

        end = _first(prompt_lens, "prompt_lens")
        if tokens.dim() == 2 and tokens.shape[0] == 1 and 0 < end <= tokens.shape[1] and not self.sequence.failed:
            self.mtp.settle_for_prompt(tokens[0, :end].tolist())
        self.mtp.stats = Qwen38MTPStats()
        return super().prefill_forward(tokens=tokens, prompt_lens=prompt_lens, **kwargs)

    def decode_forward(self, *, tokens: torch.Tensor, start_pos: Any, **kwargs: Any) -> Any:
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid_drafts = kwargs.pop("num_valid_drafts", None)
        accepted_counts = kwargs.pop("accepted_counts", None)
        if (spec_mode is None) != (num_valid_drafts is None):
            raise Qwen38VLLMError("spec_mode and num_valid_drafts arrive together (the contract's verify call)")
        sampling_params = kwargs.get("sampling_params")
        greedy = sampling_params is not None and device_greedy_row(sampling_params)
        if spec_mode is None:
            return self._ordinary_decode(tokens, start_pos, greedy, accepted_counts, kwargs)
        return self._verify(tokens, start_pos, num_valid_drafts, accepted_counts, spec_mode, greedy, kwargs)

    def _ordinary_decode(self, tokens, start_pos, greedy, accepted_counts, kwargs) -> torch.Tensor:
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
                f"(method {SPEC_METHOD!r}, model 'vllm_tt_plugin.model_owned_drafter', num_speculative_tokens "
                f"{driver.drafts}); without it serve Qwen38ForCausalLM"
            )
        if greedy and driver.pass_fits(position):
            self._check_decode_kwargs(kwargs)
            started = self.timing.start()
            run = driver.enter(token, position)
            self.timing.step_done(started)
            return torch.tensor([[run.argmaxes[0]]], dtype=torch.int32)
        driver.stats.one_row_steps += 1
        return super().decode_forward(tokens=tokens, start_pos=start_pos, **kwargs)

    def _verify(self, tokens, start_pos, num_valid_drafts, accepted_counts, spec_mode, greedy, kwargs) -> Any:
        types = spec_types()
        driver = self.mtp
        width = driver.drafts + 1
        if spec_mode != ACCEPT_MODE:
            raise Qwen38VLLMError(f"spec_mode {spec_mode!r}: this plan serves {ACCEPT_MODE!r} only")
        if not greedy:
            raise Qwen38VLLMError("an argmax_ids verify of a non-greedy row (the plugin keeps those plain)")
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
        if driver.run is not None:
            run = driver.step(token, drafts, position)
        elif valid:
            raise Qwen38VLLMError(f"a verify of {valid} drafts in the 1-row mode (none was offered)")
        elif driver.pass_fits(position):
            run = driver.enter(token, position)  # the step after a rollback (accepted_counts {counts})
        else:
            # No room for a pass: one 1-row step answers column 0 (the only column a draftless walk reads).
            driver.stats.one_row_steps += 1
            self.sequence.step(token, position)
            first = self.sequence.read_token()
            self.timing.step_done(started)
            argmax = torch.full((1, width), PLACEHOLDER_TOKEN_ID, dtype=torch.int32)
            argmax[0, 0] = first
            return types.VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax)
        self.timing.step_done(started)
        argmax = torch.tensor([list(run.argmaxes)], dtype=torch.int32)
        return types.VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax)

    @staticmethod
    def _check_decode_kwargs(kwargs: dict) -> None:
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
        deltas = kwargs.get("rope_deltas_all_users")
        if deltas is not None and any(int(delta) != 0 for delta in torch.as_tensor(deltas).reshape(-1)):
            raise Qwen38VLLMError("nonzero rope deltas: image prompts are not served")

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

        if self.timing.last_return is not None:
            logger.info("qwen38 MTP request: %s", self.mtp.stats.summary())
        super().release_request(slot)

    def release_persistent_capture(self) -> None:
        if not self.closed:
            try:
                self.mtp.close()
            except BaseException:
                logger.exception("qwen38: leaving the MTP pass loop failed before the chain close")
        super().release_persistent_capture()
