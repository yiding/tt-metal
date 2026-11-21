# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""vLLM adapter for the Qwen3.8-Flash-Next Blackhole port (M3 task V3): one resident sequence, TP1 and TP2.

vllm-tt-plugin (``main``, vLLM 0.31.0) constructs :class:`Qwen38ForCausalLM` through ``initialize_vllm_model`` on the
mesh its worker opened. The chain is built through ``qwen38_chain_build`` exactly as the chat server builds it (the
segmented decode traces with CPU-routed MoE, the streamed / chunk prefill selection by the streamed cutoff (``QWEN38_STREAM_MIN_ROWS``, default 1024 rows with the
chunk pipeline: ``streamed_prefill.resolve_stream_min_rows``), the slab
forms, the chunk pipeline switch), adapted to the mesh's command-queue count. vLLM's paged KV is not used: the QSA
caches and GDN states are the chain's resident ones, so ``allocate_kv_cache`` allocates nothing.

* ``prefill_forward`` takes the request's whole token history (``tokens[0, :prompt_lens[0]]``) and meets it from the
  device state with the chat session's reuse rule (``Qwen38ChatSession.reusable_prefix``): an extension of the
  committed sequence prefills only the new tokens, an extension of the prompt-end snapshot restores it, anything
  else resets. Multi-turn chats therefore skip the shared prefix without vLLM's prefix caching. The new tokens but
  the last run through the chain's chunk prefill when they are at least ``CHUNK_PREFILL_MIN_ROWS`` (the streamed
  layer-major prefill from the streamed cutoff's rows on, else the eager chunk driver); the last token is the first
  decode replay.
* ``decode_forward`` replays HEAD / PLE row / TAIL for the token vLLM committed. When that token is the one the
  device's TAIL already wrote into its token row (every greedy step), the row is not rewritten: the step is the chat
  server's greedy loop step.
* Sampling: greedy rows are sampled on the device (``sample_on_device_mode`` ``"all"`` or ``"decode_only"``; the
  adapter returns the token row's id as int32 ``[1, 1]``). ``max_device_top_k = 0`` routes every row with a nonzero
  temperature to the plugin's host sampler, as do penalties (``supports_device_penalties`` False), logprobs and the
  host-only controls; those steps return fp32 ``[1, 1, VOCAB]`` logits (the eager full gather of the TAIL's logits,
  the LM head's padding rows at ``-inf``) and vLLM samples them with its own sampler. The device sampler's stochastic
  path is task V5.
* Blocking decode (``supports_async_decode`` False); one request at a time (``--max-num-seqs 1``); text only.
* MTP is off under vLLM for now (the chat server defaults it on at TP1 / TP2). Task V7 adds the depth-4 MTP class on
  the spec-decode ``custom_class`` contract: :class:`Qwen38VLLMSequence` is the step driver it extends with verify /
  propose, and :meth:`Qwen38ForCausalLM.chain_config` is where it turns ``mtp`` on.

vLLM imports this module in its registry inspection, frontend, engine and worker processes: nothing here opens a
device or reads ``sys.argv`` at import. Configuration comes from the environment (:class:`Qwen38VLLMSettings`).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next import vision_splice
from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
    Qwen38ChainConfig,
    Qwen38ChainPlan,
    cache_layout,
)
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
    CHUNK_PREFILL_MIN_ROWS,
    RESIDUE_CLASSES,
    Qwen38ChatChainError,
    Qwen38ChatSession,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_QSA_CACHE_CAPACITIES, Qwen38ResidentContext
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import FABRIC_CONFIG, TP_SIZE

# Under vLLM's logger tree: vLLM configures only the "vllm" logger (INFO, its own handler, no propagation to the
# root), so a module-named logger's INFO records (queue count, plan, prefill records) would be dropped.
logger = logging.getLogger("vllm.qwen38_flash_next")

ARCHITECTURE = "Qwen4ExpForConditionalGeneration"  # the checkpoint's; the plugin registers it as TT<arch>
OPTIMIZATIONS = (None, "performance", "accuracy")  # the plugin's tt.optimizations values; no effect on this chain
PROTOCOL_SHIM_MESSAGE = "Qwen38ForCausalLM runs on the device through prefill_forward and decode_forward"

# Environment (all optional; read in initialize_vllm_model, never at import)
CHECKPOINT_VARIABLE = "QWEN38_CHECKPOINT"  # default: the --model path vLLM was given
CACHE_ROOT_VARIABLE = "QWEN38_CACHE_ROOT"  # the chat server launcher's --cache-root layout
DEFAULT_CACHE_ROOT = "/data/models/qwen38-cache"
CACHE_LABEL_VARIABLE = "QWEN38_CACHE_LABEL"  # default c<allocated context>-<hardware profile>, the server's caches
HARDWARE_PROFILE_VARIABLE = "QWEN38_HARDWARE_PROFILE"  # default p150-x2-tp<TP>
VERIFY_ROUTE_VARIABLE = "QWEN38_VLLM_VERIFY_ROUTE"  # 1 (default): the mesh's physical order must be the profile route
COMMAND_QUEUES_VARIABLE = "QWEN38_VLLM_COMMAND_QUEUES"  # auto (default: probe the mesh), 1 or 2
PREFIX_REUSE_VARIABLE = "QWEN38_VLLM_PREFIX_REUSE"  # 1 (default): meet a continuation from the device state
DEVICE_SAMPLER_VARIABLE = "QWEN38_VLLM_DEVICE_SAMPLER"  # 1 (default): the chain's device sampler (the server's form)
WARMUP_SMOKE_VARIABLE = "QWEN38_VLLM_WARMUP_SMOKE"  # 1 (default): one short prefill + decode at warmup
MTP_VARIABLE = "QWEN38_VLLM_MTP"  # unset / 0 only: MTP under vLLM is task V7
# U21: the streamed prefill's cutoff (rows; 0: always stream), the chat server's knob; default 1024 / 512 (pipeline off)
STREAM_MIN_ROWS_VARIABLE = "QWEN38_STREAM_MIN_ROWS"
# The plugin option that opens the mesh with two command queues (plugin bookmark q38fn/cq2, 6779c741):
# --additional-config '{"tt": {"num_command_queues": 2}}'; absent = ttnn's default, one queue. The plugin does not
# pass the count to the model: launch_command_queues reads it from vLLM's current config when one is set, else the
# adapter probes the opened mesh (probe_command_queues).
PLUGIN_COMMAND_QUEUES_KEY = "num_command_queues"

# The warmup smoke's prompt: 40 tokens (a 32-row chunk, the alignment / tail and the hand-off), then one decode.
WARMUP_PROMPT_TOKEN_IDS = tuple(1000 + (index * 7919) % 50000 for index in range(40))


class Qwen38VLLMError(ValueError):
    """A request or launch this adapter does not serve (refused before the device is touched)."""


def _flag(environ: Mapping[str, str], name: str, default: bool) -> bool:
    raw = environ.get(name, "").strip()
    if raw == "":
        return default
    if raw in ("0", "1"):
        return raw == "1"
    raise Qwen38VLLMError(f"{name} must be 0 or 1, got {raw!r}")


def allocated_context_for(max_model_len: int) -> int:
    """The smallest resident build whose context limit holds ``max_model_len``."""

    for capacity in sorted(RESIDENT_QSA_CACHE_CAPACITIES):
        if Qwen38ResidentContext(capacity).context_limit >= int(max_model_len):
            return capacity
    limits = [Qwen38ResidentContext(capacity).context_limit for capacity in sorted(RESIDENT_QSA_CACHE_CAPACITIES)]
    raise Qwen38VLLMError(f"max_model_len {max_model_len} exceeds every resident context limit {limits}")


def uses_mrope(hf_config: Any) -> bool:
    """vLLM's ``uses_mrope`` for the checkpoint (``mrope_section`` in the text config's rope parameters): the plugin
    then expects ``prefill_forward`` to return ``(output, rope_deltas)``."""

    for config in (getattr(hf_config, "text_config", None), hf_config):
        if config is None:
            continue
        for name in ("rope_parameters", "rope_scaling"):
            parameters = getattr(config, name, None)
            if isinstance(parameters, Mapping) and "mrope_section" in parameters:
                return True
    return False


@dataclass(frozen=True)
class Qwen38VLLMSettings:
    """The adapter's launch configuration: the environment plus what vLLM passed to the factory."""

    checkpoint: Path
    cache_root: Path
    cache_label: str
    hardware_profile: str
    allocated_context: int
    verify_route: bool
    command_queues: int | None  # None: probe the opened mesh
    prefix_reuse: bool
    device_sampler: bool
    warmup_smoke: bool
    stream_min_rows: int | None = None  # None: the chain's default (QWEN38_STREAM_MIN_ROWS unset)

    @classmethod
    def from_env(
        cls, hf_config: Any, max_seq_len: int, environ: Mapping[str, str] | None = None
    ) -> "Qwen38VLLMSettings":
        environ = os.environ if environ is None else environ
        mtp = environ.get(MTP_VARIABLE, "").strip()
        if mtp not in ("", "0"):
            raise Qwen38VLLMError(
                f"{MTP_VARIABLE}={mtp!r}: MTP drafting under vLLM is not served yet (task V7, the spec-decode "
                "custom_class contract); unset it"
            )
        checkpoint = environ.get(CHECKPOINT_VARIABLE) or getattr(hf_config, "_name_or_path", None) or ""
        if not checkpoint or not Path(checkpoint).is_dir():
            raise Qwen38VLLMError(
                f"the checkpoint must be a local directory: pass it as vLLM's --model or set {CHECKPOINT_VARIABLE} "
                f"(got {checkpoint!r})"
            )
        allocated_context = allocated_context_for(max_seq_len)
        profile = environ.get(HARDWARE_PROFILE_VARIABLE) or f"p150-x2-tp{TP_SIZE}"
        queues = environ.get(COMMAND_QUEUES_VARIABLE, "auto").strip() or "auto"
        if queues not in ("auto", "1", "2"):
            raise Qwen38VLLMError(f"{COMMAND_QUEUES_VARIABLE} must be auto, 1 or 2, got {queues!r}")
        stream_min_rows = environ.get(STREAM_MIN_ROWS_VARIABLE, "").strip()
        if stream_min_rows:
            from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import parse_stream_min_rows

            try:
                stream_min_rows = parse_stream_min_rows(stream_min_rows, name=STREAM_MIN_ROWS_VARIABLE)
            except ValueError as error:
                raise Qwen38VLLMError(str(error)) from error
        return cls(
            checkpoint=Path(checkpoint),
            cache_root=Path(environ.get(CACHE_ROOT_VARIABLE) or DEFAULT_CACHE_ROOT),
            cache_label=environ.get(CACHE_LABEL_VARIABLE) or f"c{allocated_context}-{profile}",
            hardware_profile=profile,
            allocated_context=allocated_context,
            verify_route=_flag(environ, VERIFY_ROUTE_VARIABLE, True),
            command_queues=None if queues == "auto" else int(queues),
            prefix_reuse=_flag(environ, PREFIX_REUSE_VARIABLE, True),
            device_sampler=_flag(environ, DEVICE_SAMPLER_VARIABLE, True),
            warmup_smoke=_flag(environ, WARMUP_SMOKE_VARIABLE, True),
            stream_min_rows=stream_min_rows if stream_min_rows != "" else None,
        )

    def chain_config(self, *, command_queues: int, mtp: int | None = None) -> Qwen38ChainConfig:
        """The chain under vLLM: the server's TP1 / TP2 form (chunked prefill, candidate row, device sampler) on the
        mesh's queue count, MTP off; the lock proof off (EngineCore holds no inherited lock fd), the route check as
        configured."""

        return Qwen38ChainConfig(
            checkpoint=self.checkpoint,
            **cache_layout(self.cache_root, self.cache_label),
            tp=TP_SIZE,
            allocated_context=self.allocated_context,
            prefill_mode="chunked",
            sampling=True,
            device_sampler=self.device_sampler and mtp is None,
            mtp=mtp,
            command_queues=command_queues,
            stream_min_rows=self.stream_min_rows,
            verify_locks=False,
            verify_route=self.verify_route,
        )


MULTIPROC_METHOD_VARIABLE = "VLLM_WORKER_MULTIPROC_METHOD"  # vLLM's; "spawn" required when EngineCore is a child


def require_spawned_engine(environ: Mapping[str, str] | None = None, *, parent: Any = None) -> None:
    """Refuse a forked EngineCore. vLLM forks its EngineCore by default (``VLLM_WORKER_MULTIPROC_METHOD`` unset or
    ``fork``); in a forked child the chain's CPU preparation hung at the BF4 group-cache admission (V4, TP2: 36
    threads in futex waits, no progress for 10 min; the same launch with ``spawn`` built in 23 s), consistent with a
    thread pool inherited across the fork. An in-process engine (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) has no parent
    process and passes."""

    import multiprocessing

    environ = os.environ if environ is None else environ
    parent = multiprocessing.parent_process() if parent is None else parent
    method = environ.get(MULTIPROC_METHOD_VARIABLE, "").strip() or "fork"
    if parent is not None and method != "spawn":
        raise Qwen38VLLMError(
            f"vLLM started this EngineCore with {MULTIPROC_METHOD_VARIABLE}={method}: the chain build hangs in a forked "
            f"process; export {MULTIPROC_METHOD_VARIABLE}=spawn before starting vLLM"
        )


def launch_command_queues() -> int | None:
    """The queue count the plugin opened the mesh with, from vLLM's current config (``additional_config["tt"]
    ["num_command_queues"]``, absent = 1), or None when no config is current (vLLM's worker sets one around worker
    construction and init_device, not around load_model, so on the TT load path this is usually None) or vLLM is not
    importable."""

    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    config = get_current_vllm_config_or_none()
    if config is None:
        return None
    tt_config = (getattr(config, "additional_config", None) or {}).get("tt") or {}
    queues = tt_config.get(PLUGIN_COMMAND_QUEUES_KEY, 1)
    if type(queues) is not int or queues not in (1, 2):  # the plugin's own check (worker.py)
        raise Qwen38VLLMError(f"additional_config tt.{PLUGIN_COMMAND_QUEUES_KEY} must be 1 or 2, got {queues!r}")
    return queues


def mesh_command_queues(mesh: Any) -> int:
    """QWEN38_VLLM_COMMAND_QUEUES is applied by the caller; then the launch config's count, else the probe."""

    queues = launch_command_queues()
    if queues is not None:
        logger.info("qwen38: %d command queue(s) from additional_config tt.%s", queues, PLUGIN_COMMAND_QUEUES_KEY)
        return queues
    queues = probe_command_queues(mesh)
    logger.info("qwen38: %d command queue(s) probed on the mesh", queues)
    return queues


def probe_command_queues(mesh: Any) -> int:
    """2 when the opened mesh has a second command queue, else 1: an event recorded on queue 1 (refused by the
    runtime, before any device work, on a one-queue mesh)."""

    import ttnn

    try:
        event = ttnn.record_event(mesh, cq_id=1)
    except (RuntimeError, ValueError, IndexError) as error:
        logger.info("the mesh has one command queue (queue 1 refused: %s)", str(error).splitlines()[0][:200])
        return 1
    ttnn.event_synchronize(event)
    return 2


# -- sampling parameters ---------------------------------------------------------------------------------------------


def _row(value: Any, name: str) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise Qwen38VLLMError(f"one resident sequence: sampling_params.{name} must hold one row, got {len(value)}")
        value = value[0]
    return value


def device_greedy_row(sampling_params: Any) -> bool:
    """Whether the plugin's device-sampling row (``TTSamplingParams``) is a greedy row this adapter samples on the
    device: temperature 0, no penalty, no logprobs. Anything else is refused by name: the declared
    ``max_device_top_k = 0`` and ``supports_device_penalties = False`` keep such rows on the plugin's host sampler,
    so reaching here means the plugin's routing changed."""

    temperature = float(_row(getattr(sampling_params, "temperature", 0.0), "temperature"))
    penalties = {
        "presence_penalty": (float(_row(getattr(sampling_params, "presence_penalty", 0.0), "presence_penalty")), 0.0),
        "frequency_penalty": (
            float(_row(getattr(sampling_params, "frequency_penalty", 0.0), "frequency_penalty")),
            0.0,
        ),
        "repetition_penalty": (
            float(_row(getattr(sampling_params, "repetition_penalty", 1.0), "repetition_penalty")),
            1.0,
        ),
    }
    logprobs = _row(getattr(sampling_params, "enable_log_probs", None), "enable_log_probs")
    if temperature != 0.0:
        raise Qwen38VLLMError(
            f"device sampling of temperature {temperature}: this adapter samples only greedy rows on the device "
            "(max_device_top_k 0 routes sampled rows to the host sampler; the device sampler is task V5)"
        )
    active = [name for name, (value, neutral) in penalties.items() if value != neutral]
    if active:
        raise Qwen38VLLMError(f"device sampling with {active}: penalties are host-sampled (supports_device_penalties)")
    if logprobs:
        raise Qwen38VLLMError("device sampling with logprobs: logprobs are host-sampled on this mesh")
    return True


# -- the step driver -------------------------------------------------------------------------------------------------


@dataclass
class Qwen38PrefillRecord:
    """What one ``prefill`` did, for the log and the tests."""

    prompt_tokens: int
    reuse: str  # "extends", "snapshot" or "reset"
    prefix_reused: int
    chunked_rows: int
    forced_steps: int
    seconds: float


@dataclass
class Qwen38VLLMSequence:
    """The one resident sequence, step by step, over a :class:`Qwen38ChatSession` (its committed ids, PLE context and
    prompt-end snapshot are the device state's host mirror).

    ``row_token`` is the id the device's token row is known to hold unconsumed (the greedy id read back after a
    TAIL), or None. ``failed`` marks a device call that raised: decodes are refused until a prefill resets.
    """

    session: Qwen38ChatSession
    prefix_reuse: bool = True
    row_token: int | None = None
    failed: bool = False
    active: bool = False  # a request owns the sequence (prefill done, release_request not yet called)
    last_prefill: Qwen38PrefillRecord | None = None
    clock: Any = field(default=time.perf_counter)

    @property
    def chain(self) -> Any:
        return self.session.chain

    @property
    def position(self) -> int:
        return len(self.session.committed)

    # -- prefill ----------------------------------------------------------------------------------------

    def prefill(self, token_ids: Sequence[int]) -> int:
        """Bring the device to ``token_ids`` (all consumed; the row then holds the next token) and return the residue
        of the last step's TAIL."""

        token_ids = [int(value) for value in token_ids]
        if not token_ids:
            raise Qwen38VLLMError("an empty prompt")
        if min(token_ids) < 0 or max(token_ids) >= TOKENIZER_SIZE:
            raise Qwen38VLLMError(
                f"prompt ids must be in [0, {TOKENIZER_SIZE}), got {min(token_ids)}..{max(token_ids)}"
            )
        if vision_splice.image_lanes(token_ids):
            raise Qwen38VLLMError("image prompts are not served under vLLM yet (text only)")
        if len(token_ids) > self.session.context_limit:
            raise Qwen38VLLMError(
                f"prompt of {len(token_ids)} tokens exceeds the context limit {self.session.context_limit}"
            )
        session = self.session
        started = self.clock()
        common, reuse = (0, "reset")
        if self.prefix_reuse and not self.failed:
            common, reuse = session.reusable_prefix(token_ids)
        snapshot_before = session.snapshot
        self.row_token = None
        try:
            if reuse == "snapshot":
                session._restore_prompt_snapshot()
            elif reuse == "reset":
                session.reset()  # reset_and_seed: position 0, verified on the device
            self.failed = False
            sampling = getattr(self.chain, "sampling", None)
            if getattr(sampling, "sampler", None) is not None:
                # the device sampler's greedy policy, written before the request's first TAIL (the session's order)
                sampling.begin_request(None)
            suffix = token_ids[common:]
            if reuse == "reset" or common == 0:
                schedule = "chunked"
            elif reuse == "snapshot" and len(suffix) == 1:
                schedule = snapshot_before.schedule
            else:
                schedule = "forced-tail"
            capture = partial(session._capture_prompt_snapshot, schedule)
            before_last = capture
            chunked_rows = 0
            if session.chunk_prefill_rows(len(suffix) - 1) >= CHUNK_PREFILL_MIN_ROWS:
                result = session._prefill_chunked(suffix[:-1], suffix[-1], None)
                chunked_rows = result.position - common - result.timing.alignment_steps
                suffix = suffix[-1:]
                before_last = None
                capture()
            forced = len(suffix)
            with self.chain.loop_guard():
                stopped = session._prefill(suffix, None, before_last)
            if stopped is not None:
                raise Qwen38ChatChainError(f"prefill stopped: {stopped}")
            position = self.chain.position()
            if position != len(session.committed) or session.committed != token_ids:
                raise Qwen38ChatChainError(
                    f"device position {position} / committed {len(session.committed)} after a {len(token_ids)}-token "
                    "prefill"
                )
        except BaseException:
            self.failed = True
            raise
        self.active = True
        self.last_prefill = Qwen38PrefillRecord(
            prompt_tokens=len(token_ids),
            reuse=reuse,
            prefix_reused=common,
            chunked_rows=chunked_rows,
            forced_steps=forced,
            seconds=self.clock() - started,
        )
        return (len(session.committed) - 1) % RESIDUE_CLASSES

    # -- decode -----------------------------------------------------------------------------------------

    def step(self, token_id: int, position: int) -> int:
        """One decode step for ``token_id`` at ``position`` (vLLM's): HEAD, the PLE row, TAIL; returns the residue.
        The token row is rewritten only when it does not already hold ``token_id``."""

        if self.failed:
            raise Qwen38ChatChainError("a device call failed earlier; the next prefill resets the sequence")
        if not self.active:
            raise Qwen38ChatChainError("decode without a prefill: no request owns the sequence")
        token_id = int(token_id)
        if not 0 <= token_id < TOKENIZER_SIZE:
            raise Qwen38VLLMError(f"decode token must be in [0, {TOKENIZER_SIZE}), got {token_id}")
        session = self.session
        if int(position) != len(session.committed):
            raise Qwen38ChatChainError(f"runner position {position} vs device position {len(session.committed)}")
        residue = len(session.committed) % RESIDUE_CLASSES
        try:
            with self.chain.loop_guard():
                if token_id != self.row_token:
                    self.chain.write_token_row(token_id)
                self.row_token = None
                self.chain.execute_head(residue)
                session.ple_context = self.chain.refresh_ple_row(token_id, session.ple_context)
                self.chain.execute_tail(residue)
                session.committed.append(token_id)
        except BaseException:
            self.failed = True
            raise
        return residue

    # -- outputs ----------------------------------------------------------------------------------------

    def read_token(self) -> int:
        """The id the last TAIL wrote into the token row (blocking: completes the TAIL)."""

        try:
            with self.chain.loop_guard():
                token_id = int(self.chain.read_token_row())
        except BaseException:
            self.failed = True
            raise
        if not 0 <= token_id < TOKENIZER_SIZE:
            self.failed = True
            raise Qwen38ChatChainError(f"the device token {token_id} is an LM-head padding row")
        self.row_token = token_id
        return token_id

    def read_logits(self, residue: int) -> torch.Tensor:
        """TAIL(residue)'s full-vocabulary logits (the eager gather, blocking) as fp32 ``[1, 1, VOCAB_SIZE]`` with the
        LM head's padding rows at ``-inf``."""

        try:
            with self.chain.loop_guard():
                logits = self.chain.sampling.read_full_logits(residue)
        except BaseException:
            self.failed = True
            raise
        logits = logits.reshape(-1).to(torch.float32)
        if logits.numel() != VOCAB_SIZE:
            raise Qwen38ChatChainError(f"full logits of {logits.numel()} entries, expected {VOCAB_SIZE}")
        logits[TOKENIZER_SIZE:] = float("-inf")
        return logits.view(1, 1, VOCAB_SIZE)

    def release(self) -> None:
        """The request ended: the device state stays (the next prompt may continue it); nothing runs."""

        self.active = False

    def reset(self) -> None:
        """Position 0 on the device (``reset_and_seed``), the host mirror and the snapshot record cleared."""

        self.row_token = None
        self.active = False
        try:
            self.session.reset()
        except BaseException:
            self.failed = True
            raise
        self.failed = False


@dataclass
class Qwen38StepTiming:
    """Per-request split of the decode wall time (logged at ``release_request``): the time inside
    ``decode_forward`` (the chain's step and the readback) and the time between two consecutive decode calls (vLLM's
    scheduler, the plugin's runner and sampler, the engine's output path). ``inside_s`` / ``between_s`` sum the decode
    steps after the first; the prefill call is reported apart."""

    clock: Any = field(default=time.perf_counter)
    prefill_s: float = 0.0
    steps: int = 0
    inside_s: float = 0.0
    between_s: float = 0.0
    last_return: float | None = None

    def start(self) -> float:
        now = self.clock()
        if self.last_return is not None:
            self.between_s += now - self.last_return
        return now

    def prefill_done(self, started: float) -> None:
        self.last_return = self.clock()
        self.prefill_s = self.last_return - started

    def step_done(self, started: float) -> None:
        self.last_return = self.clock()
        self.steps += 1
        self.inside_s += self.last_return - started

    def summary(self) -> dict[str, Any]:
        steps = max(self.steps, 1)
        return {
            "decode_steps": self.steps,
            "prefill_s": round(self.prefill_s, 4),
            "inside_ms_per_step": round(1e3 * self.inside_s / steps, 3),
            "between_ms_per_step": round(1e3 * self.between_s / steps, 3),
        }


# -- the adapter -----------------------------------------------------------------------------------------------------


def _first(values: Any, name: str) -> int:
    if values is None:
        raise Qwen38VLLMError(f"{name} is missing")
    if isinstance(values, torch.Tensor):
        values = values.reshape(-1).tolist()
    values = list(values)
    if len(values) != 1:
        raise Qwen38VLLMError(f"one resident sequence: {name} must hold one row, got {len(values)}")
    return int(values[0])


class Qwen38ForCausalLM:
    """The vLLM adapter: one resident sequence on the traced chain (module docstring)."""

    model_capabilities = {
        "fabric_config": dict(FABRIC_CONFIG),
        "supports_chunked_prefill": False,  # the whole prompt in one call: the streamed prefill sees every row
        "supports_prefix_caching": False,  # continuations are met from the resident state instead
        "supports_async_decode": False,  # blocking decode: the segmented traces service CPU MoE cuts mid-step
        "supports_sample_on_device": True,  # greedy rows: the token row's id
        "max_device_top_k": 0,  # every row with a nonzero temperature samples on the host
        "supports_device_penalties": False,  # penalized rows sample on the host
    }
    decode_input_update_contract = 1

    def __init__(
        self,
        sequence: Qwen38VLLMSequence,
        *,
        settings: Qwen38VLLMSettings | None = None,
        plan: Qwen38ChainPlan | None = None,
        mrope: bool = True,
        mesh_record: Mapping[str, Any] | None = None,
        vllm_config: Any = None,
        prefix: str = "",
    ) -> None:
        # vllm_config / prefix: vLLM's registry admits a text-generation class only when __init__ takes vllm_config
        # (interfaces_base._check_vllm_model_init); the TT path constructs through initialize_vllm_model instead.
        self.sequence = sequence
        self.settings = settings
        self.plan = plan
        self.mrope = mrope
        self.mesh_record = dict(mesh_record or {})
        self.model_capabilities = dict(type(self).model_capabilities)
        self.warmed = False
        self.trace_mode_logged = False
        self.closed = False
        self.timing = Qwen38StepTiming()

    # -- vLLM's text-generation protocol: inspected by the registry, never called on the TT path ----------------------

    def embed_input_ids(self, input_ids: Any) -> Any:
        raise NotImplementedError(PROTOCOL_SHIM_MESSAGE)

    def forward(self, input_ids: Any, positions: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(PROTOCOL_SHIM_MESSAGE)

    def compute_logits(self, hidden_states: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(PROTOCOL_SHIM_MESSAGE)

    # -- construction ------------------------------------------------------------------------------------------------

    @classmethod
    def get_max_tokens_all_users(
        cls,
        *,
        model_name: str = "",
        num_devices: int = 1,
        tt_data_parallel: int = 1,
        max_model_len: int | None = None,
        max_num_seqs: int | None = None,
        **kwargs: Any,
    ) -> int:
        """The plugin's (unused) KV block pool: one full context per sequence, so the scheduler never preempts."""

        return int(max_model_len or 0) * max(int(max_num_seqs or 1), 1)

    @classmethod
    def mtp_depth(cls) -> int | None:
        """The chain's MTP drafts: none here (the V7 class returns 4)."""

        return None

    @classmethod
    def initialize_vllm_model(
        cls,
        hf_config: Any,
        mesh_device: Any,
        max_batch_size: int,
        max_seq_len: int,
        tt_data_parallel: int = 1,
        optimizations: str | None = None,
        **kwargs: Any,
    ) -> "Qwen38ForCausalLM":
        """The chain on the mesh vLLM opened, built through ``qwen38_chain_build`` as the chat server builds it."""

        from ttnn.tools.trace_allocation_tracker import TRACE_ALLOC_TRACKING

        from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
            adopt_mesh,
            build_chain,
            chain_plan,
            check_chain,
            prepare_chain_cpu,
        )

        if not TRACE_ALLOC_TRACKING:
            raise Qwen38VLLMError("the chain needs TT_METAL_TRACE_ALLOC_TRACKING=1 exported before ttnn is imported")
        require_spawned_engine()
        if max_batch_size != 1 or tt_data_parallel != 1:
            raise Qwen38VLLMError(
                f"Qwen3.8 serves one resident sequence: --max-num-seqs 1 and no data parallelism, got batch "
                f"{max_batch_size}, DP {tt_data_parallel}"
            )
        if optimizations not in OPTIMIZATIONS:
            raise Qwen38VLLMError(f"optimizations must be one of {OPTIMIZATIONS}, got {optimizations!r}")
        settings = Qwen38VLLMSettings.from_env(hf_config, max_seq_len)
        started = time.perf_counter()

        def marker(phase: str) -> None:
            logger.info("qwen38 phase %s (%.1f s)", phase, time.perf_counter() - started)

        try:
            profile = hardware_profiles.resolve_hardware_profile(settings.hardware_profile)
        except hardware_profiles.HardwareProfileError as error:
            raise Qwen38VLLMError(f"{HARDWARE_PROFILE_VARIABLE}: {error}") from error
        queues = settings.command_queues or mesh_command_queues(mesh_device)
        config = settings.chain_config(command_queues=queues, mtp=cls.mtp_depth())
        plan = chain_plan(config)
        for note in plan.notes:
            logger.warning("qwen38: %s", note)
        logger.info("qwen38 chain plan: %s", plan.summary())
        mesh_record = adopt_mesh(config, mesh_device, hardware_profile=profile)
        logger.info("qwen38 mesh: %s", mesh_record)
        identity = runtime_admission.checkout_identity()
        for path in cache_layout(settings.cache_root, settings.cache_label).values():
            path.mkdir(parents=True, exist_ok=True)
        prepared = prepare_chain_cpu(config, physical_ids=mesh_record["physical_ids"], identity=identity, marker=marker)
        chain = build_chain(plan, prepared, mesh_device, marker=marker)
        try:
            session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
            check_chain(plan, chain, session)
            if max_seq_len > session.context_limit:
                raise Qwen38VLLMError(f"max_model_len {max_seq_len} exceeds the context limit {session.context_limit}")
        except BaseException:
            chain.close()
            raise
        logger.info(
            "qwen38 chain open: %.1f s (decode %s, streamed prefill %s, %d queue(s))",
            time.perf_counter() - started,
            "segmented traces" if getattr(chain, "segmented", False) else "traces",
            getattr(chain, "prefill_runner", None) is not None,
            plan.command_queues,
        )
        sequence = Qwen38VLLMSequence(session, prefix_reuse=settings.prefix_reuse)
        return cls(sequence, settings=settings, plan=plan, mrope=uses_mrope(hf_config), mesh_record=mesh_record)

    def allocate_kv_cache(self, kv_cache_shape: Any, dtype: Any, num_layers: int) -> list:
        """vLLM's paged KV is not used: the chain allocated its resident QSA caches and GDN states at open."""

        logger.info(
            "vLLM KV cache %s %s x %s layers not allocated: the chain's resident caches serve",
            tuple(kv_cache_shape),
            dtype,
            num_layers,
        )
        return []

    # -- the two forward calls -----------------------------------------------------------------------------------------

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
        """The request's history ``tokens[0, :prompt_lens[0]]`` into the device; returns the greedy token (device
        sampling) or the last position's logits, with zero rope deltas when the model uses mrope."""

        if tokens.dim() != 2 or tokens.shape[0] != 1:
            raise Qwen38VLLMError(f"one resident sequence: tokens must be [1, T], got {tuple(tokens.shape)}")
        if empty_slots is not None and [int(slot) for slot in empty_slots] != [0]:
            raise Qwen38VLLMError(f"one resident sequence: empty_slots must be [0], got {list(empty_slots)}")
        if kwargs.get("stage_inputs") is not None:
            raise Qwen38VLLMError("stage inputs are not declared")
        end = _first(prompt_lens, "prompt_lens")
        start = 0 if start_pos is None else _first(start_pos, "start_pos")
        if not 0 <= start < end <= tokens.shape[1]:
            raise Qwen38VLLMError(f"prefill span [{start}, {end}) outside tokens {tuple(tokens.shape)}")
        greedy = sampling_params is not None and device_greedy_row(sampling_params)
        self._note_trace_mode(enable_trace)
        self.timing = Qwen38StepTiming()
        started = self.timing.start()
        # The history from position 0 (vLLM sends it whole): the resident state meets it however much it holds.
        residue = self.sequence.prefill(tokens[0, :end].tolist())
        record = self.sequence.last_prefill
        logger.info(
            "qwen38 prefill: %d tokens, %s %d reused, %d chunked rows, %d forced steps, %.3f s",
            record.prompt_tokens,
            record.reuse,
            record.prefix_reused,
            record.chunked_rows,
            record.forced_steps,
            record.seconds,
        )
        output = self._output(residue, greedy)
        self.timing.prefill_done(started)
        if self.mrope:
            return output, torch.zeros(1, dtype=torch.long)
        return output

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
    ) -> torch.Tensor:
        """One step for the token vLLM committed; returns the next greedy token as int32 ``[1, 1]`` (device sampling)
        or the next position's fp32 logits ``[1, 1, VOCAB]`` (host sampling)."""

        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract 1: reset_batch is not accepted")
        if kwargs.get("spec_mode") is not None or kwargs.get("num_valid_drafts") is not None:
            raise Qwen38VLLMError("speculative verify is not served by this class (MTP is task V7)")
        if kwargs.get("defer_device_sampling"):
            raise Qwen38VLLMError("deferred (grammar) device sampling is not declared")
        if not reload_inputs:
            # supports_async_decode is False: the plugin's host tokens are authoritative on every step
            raise Qwen38VLLMError("host tokens are authoritative on this adapter: reload_inputs must be True")
        if slot_remap is not None and [int(slot) for slot in slot_remap] != [0]:
            raise Qwen38VLLMError(f"one resident sequence: slot_remap must be None or [0], got {list(slot_remap)}")
        if tokens.dim() != 2 or tuple(tokens.shape) != (1, 1):
            raise Qwen38VLLMError(f"one resident sequence: decode tokens must be [1, 1], got {tuple(tokens.shape)}")
        if rope_deltas_all_users is not None and any(
            int(delta) != 0 for delta in torch.as_tensor(rope_deltas_all_users).reshape(-1)
        ):
            raise Qwen38VLLMError("nonzero rope deltas: image prompts are not served")
        position = _first(start_pos, "start_pos")
        if position < 0:
            raise Qwen38VLLMError("the one decode row is inactive (start_pos -1)")
        greedy = sampling_params is not None and device_greedy_row(sampling_params)
        self._note_trace_mode(enable_trace)
        started = self.timing.start()
        residue = self.sequence.step(int(tokens[0, 0]), position)
        output = self._output(residue, greedy)
        self.timing.step_done(started)
        return output

    def _output(self, residue: int, greedy: bool) -> torch.Tensor:
        if greedy:
            return torch.tensor([[self.sequence.read_token()]], dtype=torch.int32)
        return self.sequence.read_logits(residue)

    def _note_trace_mode(self, enable_trace: bool) -> None:
        if not self.trace_mode_logged:
            self.trace_mode_logged = True
            logger.info(
                "qwen38: tt.trace_mode is not used (enable_trace=%s): decode always replays the chain's own traces",
                enable_trace,
            )

    # -- warmup, request lifecycle, shutdown ----------------------------------------------------------------------------

    def warmup_model_prefill(
        self, *, enable_trace: bool = False, kv_cache: Any = None, can_sample_on_device: bool = False, **kwargs: Any
    ) -> None:
        """Nothing to compile: the chain open captured and warmed every form. Checks only."""

        self._require_open()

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
        """Once, in the serving process: a short prefill and one decode through both output paths, then a reset (the
        first request then pays no first-call cost of its own)."""

        self._require_open()
        if max_batch_size != 1:
            raise Qwen38VLLMError(f"one resident sequence: max_batch_size must be 1, got {max_batch_size}")
        if self.warmed:
            return
        self.warmed = True
        if self.settings is not None and not self.settings.warmup_smoke:
            return
        started = time.perf_counter()
        sequence = self.sequence
        residue = sequence.prefill(WARMUP_PROMPT_TOKEN_IDS)
        first = sequence.read_token()
        residue = sequence.step(first, len(WARMUP_PROMPT_TOKEN_IDS))
        sequence.read_logits(residue)
        sequence.reset()  # the smoke's state is not a prefix any request continues
        logger.info("qwen38 warmup smoke: %.2f s", time.perf_counter() - started)

    def release_request(self, slot: int) -> None:
        """The request's slot is free; the device state stays for a continuation (nothing runs)."""

        if int(slot) != 0:
            raise Qwen38VLLMError(f"one resident sequence: slot must be 0, got {slot}")
        self.sequence.release()
        if self.timing.last_return is not None:
            logger.info("qwen38 request timing: %s", self.timing.summary())
        self.timing = Qwen38StepTiming()

    def release_persistent_capture(self) -> None:
        """Worker shutdown while the mesh is open: the chain's release order, skipped after a failed device call."""

        if self.closed:
            return
        self.closed = True
        if self.sequence.failed:
            logger.warning("qwen38: a device call failed; the traces and states are left to the mesh close")
            return
        self.sequence.chain.close()

    def _require_open(self) -> None:
        if self.closed or getattr(self.sequence.chain, "closed", False):
            raise Qwen38ChatChainError("the chain is closed")
