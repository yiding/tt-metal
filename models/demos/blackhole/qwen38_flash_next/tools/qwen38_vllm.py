# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""vLLM adapter for the Qwen3.8-Flash-Next Blackhole port (M3 task V3): one resident sequence, TP1 and TP2.

vllm-tt-plugin (``main``, vLLM 0.31.0) constructs :class:`Qwen38ForCausalLM` through ``initialize_vllm_model`` on the
mesh its worker opened. The chain is built through ``qwen38_chain_build`` exactly as the chat server builds it (the
segmented decode traces with CPU-routed MoE, the streamed / chunk prefill selection by the streamed cutoff
(``QWEN38_STREAM_MIN_ROWS``, default 1024 rows with the chunk pipeline: ``streamed_prefill.resolve_stream_min_rows``),
the slab forms, the chunk pipeline switch) on the two command queues the plugin opened (``tt.num_command_queues`` 2;
any other count is refused). vLLM's paged KV is not used: the QSA caches and GDN states are the chain's resident ones,
so ``allocate_kv_cache`` allocates nothing.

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
* Sampling (task V5): the plugin routes a row to the device when its temperature is 0 or its ``top_k`` is in
  ``[1, max_device_top_k = 32]``, with no penalty (``supports_device_penalties`` False), no logprobs, no min_p and no
  other host-only control. Such a row is sampled exactly as the chat server samples it: greedy rows by the device
  argmax, sampled rows by the chain's device sampler (``fused/sampler_tail``) with the server's policy (temperature,
  top_k, top_p) and its splitmix64 draw stream seeded by the request's seed (a random seed when vLLM's is None), the
  draws written in the server's order (the first before the prompt's last TAIL, then one behind each HEAD). The
  adapter returns the token row's id as int32 ``[1, 1]``. A device-routed row the device sampler refuses (temperature
  above 4) takes the server's host loop (the candidate-row sampler with the request's torch generator). Every other
  row stays on vLLM's host sampler: those steps return fp32 ``[1, 1, VOCAB]`` logits (the eager full gather of the
  TAIL's logits, the LM head's padding rows at ``-inf``). The route is logged once per request.
* Blocking decode (``supports_async_decode`` False); one request at a time (``--max-num-seqs 1``). A launch with
  ``--max-num-seqs`` 2..4 and MTP off builds ``qwen38_vllm_batch.Qwen38BatchForCausalLM`` instead (M4 W15: prefill on
  this single stream, decode in the chain's plain batched lanes).
* Images (VS5, ``qwen38_vllm_vision``): the class is registered with vLLM's Qwen3-VL processor; ``prefill_forward``
  runs the host vision tower (CUDA when present, else the CPU: ``QWEN38_VLLM_VISION_DEVICE``) on the request's
  ``pixel_values`` and prefills the features through the chunk driver's splice with the prompt's MRoPE positions,
  returning its rope delta; the image spans (with vLLM's identifiers) are part of the prefix-reuse key.
* MTP (the chat server's default at TP1 / TP2) is on when the launch asks for vLLM's own speculative method:
  ``--speculative-config '{"method": "mtp", "num_speculative_tokens": 4}'``. This one registered class declares the
  speculative capabilities (``checkpoint_mtp``: the drafter is the checkpoint's own MTP layer, run by the chain) and
  ``initialize_vllm_model`` builds ``qwen38_vllm_mtp.Qwen38MTPForCausalLM`` on the server's MTP chain for such a
  launch (tasks V7 / V9), greedy and sampled rows alike; without a speculative config it builds this class on the
  MTP-off chain. :class:`Qwen38VLLMSequence` is the step driver the MTP class extends with verify / propose.

vLLM imports this module in its registry inspection, frontend, engine and worker processes: nothing here opens a
device or reads ``sys.argv`` at import. Configuration comes from the environment (:class:`Qwen38VLLMSettings`).
"""

from __future__ import annotations

import atexit
import functools
import logging
import os
import time
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy
import torch

from models.demos.blackhole.qwen38_flash_next import vision_splice
from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.config import DIMS, LAYER_PATTERN
from models.demos.blackhole.qwen38_flash_next.tools import device_idle_clock
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_prefix as vllm_prefix
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_vision as vllm_vision
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
    HYBRID_COMMAND_QUEUES,
    TWO_QUEUES_LAUNCH,
    Qwen38ChainConfig,
    Qwen38ChainPlan,
    cache_layout,
)
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
    CHUNK_PREFILL_MIN_ROWS,
    RESIDUE_CLASSES,
    LANES_IMAGE_BYTES_PER_DEVICE_SLOPE,
    Qwen38ChatChainError,
    Qwen38ChatSession,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_QSA_CACHE_CAPACITIES, Qwen38ResidentContext
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import FABRIC_CONFIG, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import MAX_TOP_K, Qwen38DeviceSamplerPolicy
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import MAX_SEED, Qwen38SamplingParameters
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged

# Under vLLM's logger tree: vLLM configures only the "vllm" logger (INFO, its own handler, no propagation to the
# root), so a module-named logger's INFO records (queue count, plan, prefill records) would be dropped.
logger = logging.getLogger("vllm.qwen38_flash_next")
# D28: the penalties the device-routed paths serve under QWEN38_DEVICE_PENALTIES (the plugin capability's names)
DEVICE_PENALTIES = ("presence_penalty", "frequency_penalty")

# the active model's (QWEN38_MODEL) checkpoint architecture; the plugin registers it as TT<arch> (one bundle per model)
ARCHITECTURE = DIMS.manifest.architectures[0]
OPTIMIZATIONS = (None, "performance", "accuracy")  # the plugin's tt.optimizations values; no effect on this chain
PROTOCOL_SHIM_MESSAGE = "Qwen38ForCausalLM runs on the device through prefill_forward and decode_forward"

# Environment (all optional; read in initialize_vllm_model, never at import)
CHECKPOINT_VARIABLE = "QWEN38_CHECKPOINT"  # default: the --model path vLLM was given
CACHE_ROOT_VARIABLE = "QWEN38_CACHE_ROOT"  # the chat server launcher's --cache-root layout
DEFAULT_CACHE_ROOT = "/data/models/qwen38-cache"
CACHE_LABEL_VARIABLE = "QWEN38_CACHE_LABEL"  # default c<allocated context>-<hardware profile>, the server's caches
HARDWARE_PROFILE_VARIABLE = "QWEN38_HARDWARE_PROFILE"  # default p150-x2-tp<TP>
VERIFY_ROUTE_VARIABLE = "QWEN38_VLLM_VERIFY_ROUTE"  # 1 (default): the mesh's physical order must be the profile route
PREFIX_REUSE_VARIABLE = "QWEN38_VLLM_PREFIX_REUSE"  # 1 (default): meet a continuation from the device state
DEVICE_SAMPLER_VARIABLE = "QWEN38_VLLM_DEVICE_SAMPLER"  # 1 (default): the chain's device sampler (the server's form)
WARMUP_SMOKE_VARIABLE = "QWEN38_VLLM_WARMUP_SMOKE"  # 1 (default): one short prefill + decode at warmup
# U21: the streamed prefill's cutoff (rows; 0: always stream), the chat server's knob; default 1024 / 512 (pipeline off)
STREAM_MIN_ROWS_VARIABLE = "QWEN38_STREAM_MIN_ROWS"
# The plugin option that opens the mesh with two command queues (plugin bookmark q38fn/cq2, 6779c741):
# --additional-config '{"tt": {"num_command_queues": 2}}'; absent = ttnn's default, one queue. Two are required (user
# decision 2026-11-21): the adapter refuses any other count (require_two_command_queues). The plugin does not pass the
# count to the model: launch_command_queues reads it from vLLM's current config when one is set, else the adapter
# probes the opened mesh (probe_command_queues).
PLUGIN_COMMAND_QUEUES_KEY = "num_command_queues"

# M4 W18: a long prompt's prefill interleaved with the other requests' decode. 1: the class declares chunked prefill and
# reads each prefill row's whole sequence (the plugin's prefill_reads_whole_sequence), so a chunk of a prompt runs the
# passes of the whole prompt's plan (Qwen38VLLMSequence.prefill_chunk); vLLM's --long-prefill-token-threshold sizes the
# chunks. 0: whole prompts only. qwen38_vllm_serve.sh decides it before vLLM starts (the plugin reads the class's
# capabilities before the model exists): on for --max-num-seqs 2 or more, off at 1, an explicit value kept; it exports
# the decision. Unset here (a launch without the script): off.
INTERLEAVE_VARIABLE = "QWEN38_VLLM_INTERLEAVE"


def interleave_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """``QWEN38_VLLM_INTERLEAVE``: chunked prefill whose chunks run the whole prompt's passes (unset: off; the serve
    script exports it, on for ``--max-num-seqs`` 2 or more)."""

    value = (os.environ if environ is None else environ).get(INTERLEAVE_VARIABLE, "0").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{INTERLEAVE_VARIABLE} must be 0 or 1, got {value!r}")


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


def require_active_model(checkpoint: Path) -> None:
    """The checkpoint is the model this process was built for (``QWEN38_MODEL``, read at import): the dims, caches and
    programs all follow that choice, so a checkpoint of another model is refused with the setting that serves it. A
    directory without a config.json is left to the chain build, which reads and checks the config itself."""

    import json

    from models.demos.blackhole.qwen38_flash_next.manifests import MODEL_ENV, manifest_for_document

    path = checkpoint / "config.json"
    if not path.is_file():
        return
    try:
        document = json.loads(path.read_text())
        manifest = manifest_for_document(document)
    except (OSError, ValueError) as error:
        raise Qwen38VLLMError(f"the checkpoint {checkpoint} is no model this port serves: {error}") from error
    if manifest.key != DIMS.manifest.key:
        raise Qwen38VLLMError(
            f"the checkpoint {checkpoint} is {manifest.display_name}, but this process serves "
            f"{DIMS.manifest.display_name}: set {MODEL_ENV}={manifest.key} (qwen38_vllm_serve.sh sets it from the "
            "checkpoint)"
        )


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
    prefix_reuse: bool
    device_sampler: bool
    warmup_smoke: bool
    stream_min_rows: int | None = None  # None: the chain's default (QWEN38_STREAM_MIN_ROWS unset)

    @classmethod
    def from_env(
        cls, hf_config: Any, max_seq_len: int, environ: Mapping[str, str] | None = None
    ) -> "Qwen38VLLMSettings":
        environ = os.environ if environ is None else environ
        checkpoint = environ.get(CHECKPOINT_VARIABLE) or getattr(hf_config, "_name_or_path", None) or ""
        if not checkpoint or not Path(checkpoint).is_dir():
            raise Qwen38VLLMError(
                f"the checkpoint must be a local directory: pass it as vLLM's --model or set {CHECKPOINT_VARIABLE} "
                f"(got {checkpoint!r})"
            )
        require_active_model(Path(checkpoint))
        allocated_context = allocated_context_for(max_seq_len)
        profile = environ.get(HARDWARE_PROFILE_VARIABLE) or f"p150-x2-tp{TP_SIZE}"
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
            prefix_reuse=_flag(environ, PREFIX_REUSE_VARIABLE, True),
            device_sampler=_flag(environ, DEVICE_SAMPLER_VARIABLE, True),
            warmup_smoke=_flag(environ, WARMUP_SMOKE_VARIABLE, True),
            stream_min_rows=stream_min_rows if stream_min_rows != "" else None,
        )

    def chain_config(self, *, command_queues: int = HYBRID_COMMAND_QUEUES, mtp: int | None = None) -> Qwen38ChainConfig:
        """The chain under vLLM: the server's TP1 / TP2 form (chunked prefill, candidate row, device sampler) on the
        mesh's two queues, MTP off; the lock proof off (EngineCore holds no inherited lock fd), the route check as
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


# M4 W16b (D2): the paged QSA pool vLLM's block ids address, in tokens. M4 W16c: sized from the launch, one full
# context per sequence (max_model_len x max_num_seqs), capped at TP2 by D2's shared pool (384k: two 262k conversations
# share it), never below one context. A pool the launch cannot fill costs resident expert layers: the documented 32k
# MTP 4 launch keeps 24 of its 31 resident layers with a 384k pool. QWEN38_QSA_POOL_TOKENS overrides the size (still at
# least one context).
PAGED_POOL_TOKENS_TP2 = 384_000
POOL_TOKENS_ENV = "QWEN38_QSA_POOL_TOKENS"
# Q3a: a model at other dims caps the TP2 pool from its own measurement instead of D2's: one dtype-default context per
# sequence, held to what the free bytes per card measured during decode of the 262,144 one-sequence build (Q2b) keep
# beside that build's own pool, after the dtype's workspace. Q6: for 1..POOL_MAX_SEQS sequences (the MTP lanes); the
# dtype-default context is 262,144 at bf4, and at bf8 262,144 for one sequence, 131,072 for two or more. At seqs 1 / 2
# the cap is Q3a's (bf4 2 x 262,144 at seqs 2; bf8 262,144), so the pools at seqs 1 / 2 are unchanged.
POOL_CONTEXT_BY_EXPERT_DTYPE = {"bf4": (262_144, 262_144), "bf8": (262_144, 131_072)}  # (one sequence, two or more)
POOL_MAX_SEQS = 4
# bf4: 19.466 GB re-measured on the padding-free expert layout (Q6b, model_device_eval at 262,144 on main f5079486;
# Q2b measured 17.841 on the K-padded layout); bf8: Q2b's.
POOL_FREE_BYTES_AT_262K_BY_EXPERT_DTYPE = {"bf4": 19_466_000_000, "bf8": 8_450_000_000}  # per card, TP2, seqs 1
POOL_WORKSPACE_BYTES_BY_EXPERT_DTYPE = {"bf4": 4 << 30, "bf8": 4 << 30}  # the launcher's dtype default workspace
POOL_MEASURED_CONTEXT = 262_144


def paged_pool_bytes_per_token() -> int:
    """The paged pool's bytes per token per device: every QSA layer's K/V row and its compressed index row, the MTP
    layers' QSA included (the chain's paged pools hold them too, ``qsa_paged.Qwen38QSAPagedChain``). Q6: the second
    model's 10 backbone QSA layers + 1 MTP layer x 1,088 B = 11,968 (Q3a counted the backbone only: 10,880)."""

    qsa_layers = LAYER_PATTERN.count("full_attention")
    return LANES_IMAGE_BYTES_PER_DEVICE_SLOPE // qsa_layers * (qsa_layers + DIMS.mtp_layers)


def pool_context(expert_dtype: str, seqs: int) -> int:
    """The dtype-default context per sequence the measured cap allows (see :data:`POOL_CONTEXT_BY_EXPERT_DTYPE`)."""

    one, more = POOL_CONTEXT_BY_EXPERT_DTYPE[expert_dtype]
    return one if int(seqs) <= 1 else more


def paged_pool_cap_tp2(expert_dtype: str | None = None, seqs: int = 2) -> int:
    """The TP2 pool cap: D2's 384k on the first model; elsewhere ``seqs`` dtype-default contexts, held to the
    measured free bytes (see :data:`POOL_CONTEXT_BY_EXPERT_DTYPE`)."""

    if DIMS.manifest.reference_dims:
        return PAGED_POOL_TOKENS_TP2
    from models.demos.blackhole.qwen38_flash_next.ttnn.model_experts import expert_dtype_from_env

    return measured_pool_cap(expert_dtype or expert_dtype_from_env().name, paged_pool_bytes_per_token(), seqs)


def measured_pool_cap(expert_dtype: str, bytes_per_token: int, seqs: int = 2) -> int:
    """``seqs`` (1..POOL_MAX_SEQS) dtype-default contexts, held to the measured free bytes beside the 262,144 build's
    own pool."""

    seqs = int(seqs)
    if not 1 <= seqs <= POOL_MAX_SEQS:
        raise Qwen38VLLMError(f"the measured pool cap serves 1..{POOL_MAX_SEQS} sequences, got {seqs}")
    wanted = seqs * pool_context(expert_dtype, seqs)
    spare = POOL_FREE_BYTES_AT_262K_BY_EXPERT_DTYPE[expert_dtype] - POOL_WORKSPACE_BYTES_BY_EXPERT_DTYPE[expert_dtype]
    held = POOL_MEASURED_CONTEXT + max(spare, 0) // int(bytes_per_token)
    return min(wanted, held)


def paged_pool_tokens(max_model_len: int, seqs: int) -> int:
    """The pool's tokens under paging: the launch's contexts (the TP2 cap, :func:`paged_pool_cap_tp2`), at least one
    full context."""

    context = int(max_model_len or 0)
    value = os.environ.get(POOL_TOKENS_ENV, "")
    if value:
        tokens = int(value)
    else:
        tokens = context * max(int(seqs), 1)
        if TP_SIZE == 2:
            tokens = min(tokens, paged_pool_cap_tp2(seqs=max(int(seqs), 1)))
    return max(tokens, context)


def launch_paged(max_num_seqs: int | None) -> bool:
    """The chain's QSA caches as vLLM-addressed pools: QWEN38_QSA_PAGED (default on).  A batched launch (W15's plain
    lanes) decodes its lanes on the same pools since M4 W14b (row u of the lanes' table = lane u's vLLM block ids) at
    TP1 / TP2; TP4's lanes stay flat (the wide indexer has no paged form)."""

    return qsa_paged.paged_from_env() and (max(int(max_num_seqs or 1), 1) == 1 or TP_SIZE != 4)


def launch_vllm_config() -> Any:
    """vLLM's config of this launch (None outside one)."""

    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    return get_current_vllm_config_or_none()


def check_interleave_launch(vllm_config: Any, environ: Mapping[str, str] | None = None) -> None:
    """``QWEN38_VLLM_INTERLEAVE=1`` (M4 W18) needs vLLM's chunked prefill and a step budget of one context: a prompt
    is split only where vLLM's ``--long-prefill-token-threshold`` splits it (while other requests run), never because
    the budget is short (a lone prompt prefills whole, as off)."""

    if vllm_config is None or not interleave_from_env(environ):
        return
    scheduler = vllm_config.scheduler_config
    if not getattr(scheduler, "enable_chunked_prefill", False):
        raise Qwen38VLLMError(f"{INTERLEAVE_VARIABLE}=1 needs --enable-chunked-prefill")
    budget = int(getattr(scheduler, "max_num_batched_tokens", 0) or 0)
    max_model_len = int(vllm_config.model_config.max_model_len)
    if budget < max_model_len:
        raise Qwen38VLLMError(
            f"{INTERLEAVE_VARIABLE}=1 needs --max-num-batched-tokens >= --max-model-len ({budget} < {max_model_len}): "
            "the chunks are --long-prefill-token-threshold's"
        )
    logger.info(
        "qwen38 interleave: chunks of %s tokens while other requests run (--long-prefill-token-threshold)",
        getattr(scheduler, "long_prefill_token_threshold", None) or "whole-prompt",
    )


def configure_paged_pool(mesh_device: Any) -> qsa_paged.Qwen38QSAPaging | None:
    """Under paging, the chain's pool geometry from vLLM's: block size = ``--block-size`` (a power of two in [128,
    4096]; 2048 recommended), block count = the plugin's pool (``get_num_available_blocks_tt``, the same query vLLM's
    KV config is sized from), exported through the chain's environment before the chain opens."""

    if not qsa_paged.paged_from_env():
        return None
    config = launch_vllm_config()
    if config is None:
        # outside a vLLM launch (no block table will arrive): the chain-owned pool, one context, its own block ids
        logger.warning("qwen38 paged QSA pool: no vLLM config in scope; the chain owns its pool")
        return None
    page_size = int(config.cache_config.block_size)
    try:
        qsa_paged.page_shift(page_size)
    except ValueError as error:
        raise Qwen38VLLMError(f"--block-size {page_size}: {error} (launch with --block-size 2048)") from error
    from vllm_tt_plugin.worker import get_num_available_blocks_tt

    num_pages = int(get_num_available_blocks_tt(config, mesh_device.get_num_devices()))
    os.environ[qsa_paged.PAGE_SIZE_ENV] = str(page_size)
    os.environ[qsa_paged.POOL_PAGES_ENV] = str(num_pages)
    logger.info("qwen38 paged QSA pool: %d blocks of %d tokens", num_pages, page_size)
    # the chain's allocated context (the resident build that holds max_model_len, a multiple of 128), not max_model_len
    allocated_context = allocated_context_for(int(config.model_config.max_model_len))
    return qsa_paged.paging_for(allocated_context, page_size=page_size, num_pages=num_pages)


def chain_paged_pools(chain: Any) -> Any:
    """The built chain's paged QSA caches (``qsa_paged.Qwen38QSAPagedChain``); None for the flat caches (and for a
    chain without a model, the adapter's test doubles)."""

    model = getattr(getattr(chain, "built_target", None), "model", None)
    return getattr(model, "paged_chain", None)


def intermediate_output(route: str) -> torch.Tensor:
    """The output of an intermediate prefill chunk (vLLM discards it): its route's shape."""

    if route == "vllm-host":
        return torch.zeros((1, 1, VOCAB_SIZE), dtype=torch.float32)
    return torch.zeros((1, 1), dtype=torch.int32)


def interleaved_sequence(
    tokens: torch.Tensor, sequence_lens: Any, row: int, end: int, mamba: Any = None, vision: Any = None
) -> list[int] | None:
    """Row ``row``'s whole sequence when its prefill runs interleaved (M4 W18: the plugin passed ``sequence_lens``,
    the row carries no state blocks and no ``vision``; T15: callers pass no vision when the runner streams images, so
    an image prompt interleaves too), else None (the row prefills as before)."""

    if sequence_lens is None or mamba is not None or vision is not None:
        return None
    total = int(row_values_of(sequence_lens)[row])
    if not end <= total <= tokens.shape[1]:
        raise Qwen38VLLMError(f"sequence length {total} outside the chunk end {end} and tokens {tuple(tokens.shape)}")
    return tokens[row, :total].tolist()


def _pads_before(tokens: Sequence[int], common: int) -> tuple[int, ...]:
    """``out[i]``: the image pads among ``tokens[common:common + i]`` (T15: a piece's slice of an image prompt's
    features, which hold the images from ``common``)."""

    out = [0]
    for token in tokens[common:]:
        out.append(out[-1] + (int(token) == vision_splice.IMAGE_TOKEN_ID))
    return tuple(out)


def row_values_of(values: Any) -> list[int]:
    if hasattr(values, "tolist"):
        values = values.tolist()
    return [int(value) for value in values]


def prefix_caching_launch() -> bool:
    """Prefix caching serves this launch: ``QWEN38_VLLM_PREFIX_CACHING=1`` and vLLM's prefix caching on."""

    if not vllm_prefix.prefix_caching_from_env():
        return False
    config = launch_vllm_config()
    return config is not None and bool(getattr(config.cache_config, "enable_prefix_caching", False))


def kv_connector_launch() -> bool:
    """Whether this launch configured a KV connector (``--kv-transfer-config``): the host swap opens with the chain
    (M4 W19; the plugin's ``TTHostSwapConnector`` drives it)."""

    config = launch_vllm_config()
    return getattr(config, "kv_transfer_config", None) is not None


def check_swap_launch(*, paged: bool, prefix_caching: bool) -> None:
    """The host swap's launch rules: the paged pools, prefix caching off (its state blocks and the swap's points are
    two answers to one question). MTP is served (B=1 and the MTP lanes): a save settles the request's last pass at the
    saved position first and drops its drafts, and a restored request bootstraps its pass loop again
    (``qwen38_vllm_swap.settle_pass``)."""

    if not paged:
        raise Qwen38VLLMError("the KV connector's host swap needs the paged QSA pools (QWEN38_QSA_PAGED=1, TP1 / TP2)")
    if prefix_caching:
        raise Qwen38VLLMError("the KV connector's host swap runs with prefix caching off (QWEN38_VLLM_PREFIX_CACHING=0)")


def _is_state_spec(entry: Any) -> bool:
    """A ``MambaSpec`` entry of ``per_layer_specs``: its shapes are a tuple of shapes (an attention entry's is one)."""

    shape = entry[0]
    return len(shape) > 0 and isinstance(shape[0], (tuple, list))


def request_block_ids(page_table: Any, paging: qsa_paged.Qwen38QSAPaging, row: int = 0) -> list[int] | None:
    """Row ``row`` of vLLM's block table as that request's ids (trailing null entries dropped; None without a
    table)."""

    if page_table is None:
        return None
    table = torch.as_tensor(page_table)
    table = table.reshape(-1, table.shape[-1])
    if not 0 <= row < table.shape[0]:
        raise Qwen38VLLMError(f"vLLM's block table has {table.shape[0]} rows, row {row} asked")
    row = table[row].tolist()
    while row and int(row[-1]) == qsa_paged.NULL_BLOCK:
        row.pop()
    if len(row) > paging.max_blocks:
        raise Qwen38VLLMError(f"vLLM's block table holds {len(row)} blocks, the page table {paging.max_blocks}")
    if any(not 0 <= int(b) < paging.num_pages for b in row):
        raise Qwen38VLLMError(f"vLLM block ids {row} outside the pool's {paging.num_pages} blocks")
    return [int(b) for b in row]


def launch_speculative_config() -> Any:
    """vLLM's ``speculative_config`` of this launch (None: no speculation, or no current config / vLLM not
    importable). The plugin's worker loads the model under its vLLM config (``set_current_vllm_config``, as
    upstream's GPU worker does), so ``initialize_vllm_model`` sees it."""

    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    config = get_current_vllm_config_or_none()
    return None if config is None else getattr(config, "speculative_config", None)


def serving_class(speculative_config: Any, max_batch_size: int = 1) -> type:
    """The class ``initialize_vllm_model`` builds for the launch: :class:`Qwen38ForCausalLM` (MTP off, one sequence)
    without a speculative config, ``qwen38_vllm_batch.Qwen38BatchForCausalLM`` for ``--max-num-seqs`` above 1 (MTP
    off, the plain lanes: M4 W15), the MTP class for vLLM's ``mtp`` method (its depth checked at config time by
    ``spec_plan``) at one sequence, ``qwen38_vllm_mtp_batch.Qwen38MTPBatchForCausalLM`` (the MTP lanes: M4 W20)
    above."""

    if speculative_config is None:
        if max_batch_size > 1:
            from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch

            return qwen38_vllm_batch.Qwen38BatchForCausalLM
        return Qwen38ForCausalLM
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp

    method = str(getattr(speculative_config, "method", None))
    depth = getattr(speculative_config, "num_speculative_tokens", None)
    if method != qwen38_vllm_mtp.SPEC_METHOD or depth != qwen38_vllm_mtp.MTP_DEPTH:
        raise Qwen38VLLMError(
            f"speculative method {method!r} with {depth} tokens: Qwen3.8 speculates with its own MTP layer only, "
            f"--speculative-config '{qwen38_vllm_mtp.SPECULATIVE_CONFIG}'"
        )
    if max_batch_size > 1:
        from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch

        return qwen38_vllm_mtp_batch.Qwen38MTPBatchForCausalLM
    return qwen38_vllm_mtp.Qwen38MTPForCausalLM


def mesh_command_queues(mesh: Any) -> int:
    """The launch config's count, else the probe."""

    queues = launch_command_queues()
    if queues is not None:
        logger.info("qwen38: %d command queue(s) from additional_config tt.%s", queues, PLUGIN_COMMAND_QUEUES_KEY)
        return queues
    queues = probe_command_queues(mesh)
    logger.info("qwen38: %d command queue(s) probed on the mesh", queues)
    return queues


def require_two_command_queues(queues: int) -> None:
    """Refuse a mesh opened with any queue count but two (the one-queue forms are not served)."""

    if queues != HYBRID_COMMAND_QUEUES:
        raise Qwen38VLLMError(
            f"Qwen3.8 under vLLM needs {HYBRID_COMMAND_QUEUES} command queues, the plugin opened the mesh with "
            f"{queues}: {TWO_QUEUES_LAUNCH}"
        )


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


def fp32_decimal(value: Any) -> float:
    """The shortest decimal that rounds to ``value`` in fp32. The plugin keeps the sampling parameters in fp32 tensors,
    so a request's temperature 0.7 reaches the adapter as 0.699999988...; the chat server builds its policy (the
    temperature's weight table, in float64) from the decimal the client sent. Every decimal with at most 7
    significant digits comes back unchanged."""

    return float(str(numpy.float32(float(value))))


@dataclass(frozen=True)
class Qwen38VLLMSamplingRow:
    """One row of the plugin's device-sampling parameters (``TTSamplingParams``, lists of one)."""

    temperature: float
    top_k: int
    top_p: float
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None
    logprobs: bool = False

    @classmethod
    def from_params(cls, sampling_params: Any) -> "Qwen38VLLMSamplingRow":
        def field_(name: str, default: Any) -> Any:
            return _row(getattr(sampling_params, name, default), name)

        seed = field_("seed", None)
        return cls(
            temperature=fp32_decimal(field_("temperature", 0.0)),
            top_k=int(field_("top_k", 0)),
            top_p=fp32_decimal(field_("top_p", 1.0)),
            presence_penalty=fp32_decimal(field_("presence_penalty", 0.0)),
            frequency_penalty=fp32_decimal(field_("frequency_penalty", 0.0)),
            repetition_penalty=fp32_decimal(field_("repetition_penalty", 1.0)),
            seed=None if seed is None else int(seed),
            logprobs=bool(field_("enable_log_probs", None)),
        )

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    @property
    def penalized(self) -> bool:
        """D28: a presence or frequency penalty (served on the device-routed paths under QWEN38_DEVICE_PENALTIES)."""

        return self.presence_penalty != 0.0 or self.frequency_penalty != 0.0

    def refusal(self) -> str | None:
        """What this adapter does not sample on the device path (the declared capabilities keep it on vLLM's host
        sampler, so reaching here means the plugin's routing changed): named, or None."""

        active = [
            name
            for name, value, neutral in (
                ("presence_penalty", self.presence_penalty, 0.0),
                ("frequency_penalty", self.frequency_penalty, 0.0),
                ("repetition_penalty", self.repetition_penalty, 1.0),
            )
            if value != neutral
        ]
        if active and not (sampling_step.device_penalties_from_env() and set(active) <= set(DEVICE_PENALTIES)):
            return f"device sampling with {active}: penalties are host-sampled (supports_device_penalties False)"
        if self.logprobs:
            return "device sampling with logprobs: logprobs are host-sampled on this mesh"
        if not self.greedy and not 1 <= self.top_k <= MAX_TOP_K:
            return f"device sampling with top_k {self.top_k}: max_device_top_k is {MAX_TOP_K}"
        return None


def request_seed(seed: int | None, draw: Any = None) -> int:
    """The request's sampler seed: vLLM's, folded into the server's range ``[0, 2**63)``; a fresh random one when vLLM
    has none (the server draws its own too)."""

    if seed is None:
        import secrets

        return int((draw or secrets.randbelow)(MAX_SEED + 1))
    return int(seed) % (MAX_SEED + 1)


def sampling_request(row: Qwen38VLLMSamplingRow, *, draw: Any = None) -> "sampling_step.Qwen38SamplingRequest | None":
    """The chat server's request object for a device-routed row (None for a greedy row): the same
    ``Qwen38SamplingParameters`` the server builds from ``temperature`` / ``top_k`` / ``top_p`` / ``seed`` (no min_p,
    no penalty: the plugin keeps those on the host). Refuses what the declared capabilities route to the host."""

    why = row.refusal()
    if why is not None:
        raise Qwen38VLLMError(why)
    if row.greedy and not row.penalized:
        return None
    # top_k 1 is the argmax whatever top_p: the plugin then forces top_p to 0 (its own sampler's workaround), which
    # the server's policy does not take
    top_p = 1.0 if row.top_k == 1 and row.top_p == 0.0 else row.top_p
    try:
        if row.penalized:
            # D28 (QWEN38_DEVICE_PENALTIES): vLLM's penalty arithmetic on the candidate rows; a greedy row is the
            # penalized argmax (top_k / top_p unused: 1 / 1.0 pass the candidate sampler's checks)
            parameters = Qwen38SamplingParameters(
                temperature=row.temperature,
                top_p=1.0 if row.greedy else top_p,
                top_k=1 if row.greedy else row.top_k,
                presence_penalty=row.presence_penalty,
                frequency_penalty=row.frequency_penalty,
                seed=request_seed(row.seed, draw),
                vllm_penalties=True,
            )
        else:
            parameters = Qwen38SamplingParameters(
                temperature=row.temperature,
                top_p=top_p,
                top_k=row.top_k,
                presence_penalty=0.0,
                seed=request_seed(row.seed, draw),
            )
    except (TypeError, ValueError) as error:
        raise Qwen38VLLMError(f"sampling parameters: {error}") from error
    return sampling_step.Qwen38SamplingRequest(parameters=parameters)


def output_start(position: int, output_tokens: Any, row: int = 0, *, last_token: int | None = None) -> int | None:
    """D28: where row ``row``'s output starts in its history, from vLLM's output tokens (the plugin's ``output_tokens``,
    -1 padded; the last committed token, at ``position``, is its last one): ``position + 1 - len(output)``. None when
    the plugin passed none (it builds them for a device-sampled step with a penalty only)."""

    if output_tokens is None:
        return None
    tokens = torch.as_tensor(output_tokens)
    if tokens.dim() == 1:
        tokens = tokens.reshape(1, -1)
    if tokens.dim() != 2 or row >= tokens.shape[0]:
        return None
    valid = tokens[row][tokens[row] >= 0]
    if last_token is not None and (not valid.numel() or int(valid[-1]) != int(last_token)):
        return None  # not this row's output (a row order this adapter does not know): keep the admission's start
    start = int(position) + 1 - int(valid.numel())
    return start if 0 <= start <= int(position) + 1 else None


def sync_output_start(
    request: Any, position: int, output_tokens: Any, row: int = 0, *, last_token: int | None = None
) -> None:
    """D28: a penalized request's output start (its penalties' history) from vLLM's own output tokens: exact after a
    route change mid-request (``begin_request`` starts the history at the current position) or a resumed request
    (re-prefilled with its outputs as prompt)."""

    if request is None or not request.parameters.vllm_penalties or not request.parameters.penalizes:
        return
    start = output_start(position, output_tokens, row, last_token=last_token)
    if start is not None and start != request.prompt_tokens:
        if request.prompt_tokens and not getattr(request, "_output_start_synced", False):
            logger.info("qwen38 penalties: output start %d -> %d (vLLM's output tokens)", request.prompt_tokens, start)
        request.prompt_tokens = start
    request._output_start_synced = True


# -- the step driver -------------------------------------------------------------------------------------------------


@dataclass
class Qwen38PrefillRecord:
    """What one ``prefill`` did, for the log and the tests."""

    prompt_tokens: int
    reuse: str  # "extends", "snapshot" or "reset"
    prefix_reused: int
    chunked_rows: int
    forced_steps: int
    seconds: float  # device work of the prefill (an interleaved prompt's: all its chunks')
    chunks: int = 1  # vLLM chunks the prompt came in (M4 W18)


@dataclass
class Qwen38PartialPrefill:
    """A prompt prefilled over several vLLM chunks (M4 W18), between them: the whole sequence, the end of the last
    chunk vLLM scheduled (the next chunk of the same request starts there), how the prompt met the device (``common``,
    ``reuse``: the whole prompt's reuse rule, decided at its first chunk) and the plan every piece runs, ``window =
    (origin, count)`` over the chunked rows (all but the last token), with the pass boundaries ``stops`` an
    intermediate chunk may stop at. ``chunked``: the rows run through the chunk prefill (else the prompt is forced
    steps, all in its last chunk). Under ``Qwen38VLLMSequence.defer_alignment`` a plan that starts with alignment
    steps (a reused prefix off the 32-row grid) has no stops: those forced steps' TAILs run the request's sampler
    policy, begun only in its last chunk, so the whole prompt runs there."""

    tokens: tuple[int, ...]
    chunk_end: int
    common: int
    reuse: str
    schedule: str
    window: tuple[int, int]
    stops: tuple[int, ...]
    chunked: bool
    block_ids: tuple[int, ...] | None = None
    # M4 W30: the reused prefix's pages still in the blocks the chain's table held (the old ids, page order) while
    # vLLM has not yet given the request a block for every one of them (its first chunk's list is shorter than the
    # reuse): they move, and the request's ids become the table, at the first chunk whose list covers them
    deferred: tuple[int, ...] | None = None
    chunks: int = 0
    chunked_rows: int = 0
    seconds: float = 0.0
    # T15: an image prompt's inputs (``qwen38_vllm_vision.Qwen38VLLMVisionInputs``) and the tower's features of its
    # images from ``common`` (``vision_splice.Qwen38VisionPrompt``, computed at the first chunk), or None (text);
    # ``pads_before[i]``: the image pads among ``tokens[common:common + i]`` (each piece's slice of the features)
    vision: Any = None
    prompt: Any = None
    pads_before: tuple[int, ...] = ()

    def target(self, limit: int) -> int:
        """Where an intermediate chunk ending at ``limit`` stops: the last pass boundary at or below it (the plan's
        origin when none is)."""

        return max((stop for stop in self.stops if stop <= limit), default=self.window[0])


@dataclass
class Qwen38VLLMSequence:
    """The one resident sequence, step by step, over a :class:`Qwen38ChatSession` (its committed ids, PLE context and
    prompt-end snapshot are the device state's host mirror).

    ``row_token`` is the id the device's token row is known to hold unconsumed (the greedy id read back after a
    TAIL), or None. ``failed`` marks a device call that raised: decodes are refused until a prefill resets.

    ``sampling_request`` is the request's sampler state (the chat server's ``Qwen38SamplingRequest``: policy, draw
    stream, generator) when its rows are device-routed and sampled, else None; ``device_draws`` is set when the device
    sampler serves it (one draw written behind each HEAD), clear when the server's host loop does (temperature above
    the device table's range). A decode step that verifies several rows (MTP, task V7) reuses the request: its
    ``parameters``, ``generator`` and ``stream`` are what the server's pass loop consumes.
    """

    session: Qwen38ChatSession
    prefix_reuse: bool = True
    row_token: int | None = None
    failed: bool = False
    active: bool = False  # a request owns the sequence (prefill done, release_request not yet called)
    last_prefill: Qwen38PrefillRecord | None = None
    sampling_request: Any = None
    device_draws: bool = False
    check_first_draw: bool = False  # the request's first device draw is checked against the host reference
    rope_delta: int = 0  # the resident request's MRoPE delta (0 for text): the device position carries -delta
    clock: Any = field(default=time.perf_counter)
    # M4 W17b prefix caching: the state blocks' store (None: off), and whether the resident state ends an
    # intermediate prefill chunk computed with its prompt's cold plan
    prefix_store: Any = None
    resident_cold: bool = False
    # M4 W18: the plan (window) of the resident state when it ends an intermediate chunk of an interleaved prefill
    resident_window: tuple[int, int] | None = None
    # M4 W18: a plan that opens with alignment steps runs whole in its prompt's last chunk (their TAILs draw under the
    # request's policy and mark its presence history). The batched classes clear it: a request with a presence
    # penalty is refused there, and the drawn token of a forced step is overwritten.
    defer_alignment: bool = True
    # M4 W18: the prompt whose chunks are under way on the chain (its state is the chain's), or None; ``stale``: a
    # dropped prompt's partial state is resident (its blocks may be vLLM's free blocks): the next prefill resets
    partial: Qwen38PartialPrefill | None = None
    stale: bool = False
    # M4 W19 host swap (``qwen38_vllm_swap``): the backend (None: no KV connector), and the swap's view of the request
    # the class is prefilling (its staged load and armed points), set around each row's prefill
    swap: Any = None
    swap_request: Any = None
    # M4 W29: this sequence is the pool's only user (B = 1): a rebind may park blocks in any block its request lacks
    pool_exclusive: bool = False

    @property
    def chain(self) -> Any:
        return self.session.chain

    @property
    def position(self) -> int:
        return len(self.session.committed)

    @property
    def streams_images(self) -> bool:
        """T15: the chain's prefill runner streams image prompts (``QWEN38_STREAMED_IMAGES``, default on; TP1 / TP2),
        so an image prompt has pass boundaries and its prefill interleaves like text's. Off (or a chain without the
        streamed runner): VS4's chunk driver, and an image prompt prefills whole in its last chunk."""

        runner = getattr(self.chain, "prefill_runner", None)
        return bool(getattr(runner, "stream_images", False))

    # -- prefill ----------------------------------------------------------------------------------------

    def prefill(
        self,
        token_ids: Sequence[int],
        request: Any = None,
        vision: Any = None,
        *,
        block_ids: Sequence[int] | None = None,
        mamba: Any = None,
        sequence_tokens: Sequence[int] | None = None,
    ) -> int:
        """Bring the device to ``token_ids`` (all consumed; the row then holds the next token) and return the residue
        of the last step's TAIL. ``request`` (a ``Qwen38SamplingRequest``, None for greedy or vLLM-host rows) is begun
        before the first step, as the chat server begins it: the last prompt TAIL samples its first token. ``vision``
        (``qwen38_vllm_vision.Qwen38VLLMVisionInputs``) carries an image prompt's positions and features: its spans
        join the reuse key, and the tower runs only for the images the prefill writes.

        ``mamba`` (``qwen38_vllm_prefix.Qwen38MambaRow``, prefix caching on): the row's state blocks -- a hit's start
        state, a checkpoint and an intermediate chunk's end (then ``token_ids`` ends at the chunk end and nothing is
        sampled; the residue is None). ``sequence_tokens`` (M4 W18, with ``mamba``): the row's whole sequence, of which
        ``token_ids`` is a chunk: the pieces run the whole prompt's plan."""

        token_ids = [int(value) for value in token_ids]
        whole = None if sequence_tokens is None or mamba is None else [int(value) for value in sequence_tokens]
        if whole is not None and whole[: len(token_ids)] != token_ids:
            raise Qwen38VLLMError("a chunk that is not a prefix of its sequence")
        if not token_ids:
            raise Qwen38VLLMError("an empty prompt")
        if min(token_ids) < 0 or max(token_ids) >= TOKENIZER_SIZE:
            raise Qwen38VLLMError(
                f"prompt ids must be in [0, {TOKENIZER_SIZE}), got {min(token_ids)}..{max(token_ids)}"
            )
        if vision is None and vision_splice.image_lanes(token_ids):
            raise Qwen38VLLMError("the prompt holds image pads but the request carries no image")
        if len(token_ids) > self.session.context_limit:
            raise Qwen38VLLMError(
                f"prompt of {len(token_ids)} tokens exceeds the context limit {self.session.context_limit}"
            )
        session = self.session
        started = self.clock()
        common, reuse = (0, "reset")
        spans = () if vision is None else vision.spans
        if self.prefix_reuse and not self.failed and not self.stale:
            common, reuse = session.reusable_prefix(token_ids, spans)
            if common and vision is not None and self._pads_in_single_steps(token_ids, common):
                common, reuse = (0, "reset")
        split = None
        total = None if whole is None else len(whole)
        if mamba is not None:
            split = self._plan_split(mamba, common, reuse, vision, total)
            if split.mode != "own":
                common, reuse = 0, "reset"
        swap_restore = mamba is None and vision is None and self._swap_wants(common, reuse, block_ids)
        if block_ids is not None and not swap_restore:
            common, reuse = self._rebind_blocks(common, reuse, block_ids)
            if split is not None and split.mode == "own" and reuse == "reset":
                # the resident prefix's blocks could not move
                split = self._plan_split(mamba, 0, "reset", vision, total)
        if vision is not None and len(token_ids) - 1 < CHUNK_PREFILL_MIN_ROWS:
            raise Qwen38VLLMError(f"an image prompt of {len(token_ids)} tokens is too short for the chunk prefill")
        # the features of the images this prefill writes (the host tower, before any device work)
        prefill_vision = None if vision is None else vision.prompt(common)
        snapshot_before = session.snapshot
        self.row_token = None
        restored = None
        try:
            if swap_restore:
                restored = self._swap_restore(token_ids, block_ids)
                common, reuse = (0, "reset") if restored is None else (restored[0], f"swap-{restored[1]}")
            elif reuse == "snapshot":
                session._restore_prompt_snapshot()
            elif reuse == "reset":
                session.reset()  # reset_and_seed: position 0, verified on the device
                if split is not None and split.mode == "restore":
                    split, common = self._restore_hit(mamba, split, token_ids, total)
            self.failed = False
            self.stale = False
            self.resident_cold = False
            self.resident_window = None
            # the device sampler's policy (greedy for None) and first draw, before the request's first TAIL
            self._begin(request, prompt_tokens=len(token_ids))
            suffix = token_ids[common:]
            if reuse == "reset" or common == 0:
                schedule = "chunked"
            elif reuse == "snapshot" and len(suffix) == 1:
                schedule = snapshot_before.schedule
            elif restored is not None and restored[1] == "snapshot" and len(suffix) == 1:
                schedule = restored[2]  # as the snapshot reuse it stands for
            else:
                schedule = "forced-tail"
            capture = self._swap_capture(schedule, vision)
            before_last = capture
            chunked_rows = 0
            session.committed_vision = spans  # the snapshot's reuse key (the chat session's order)
            if split is not None:
                chunked_rows = self._prefill_pieces(token_ids, mamba, split, prefill_vision, whole)
                suffix = token_ids[len(session.committed) :]
                if mamba.intermediate:
                    self.resident_cold = split.window[0] == 0
                    if whole is not None:
                        self.resident_window = split.window
                        suffix = []  # the rows past the plan's last boundary in the chunk: its next chunk's
                elif chunked_rows:
                    before_last = None
                    capture()
            elif session.chunk_prefill_rows(len(suffix) - 1) >= CHUNK_PREFILL_MIN_ROWS:
                result = session._prefill_chunked(suffix[:-1], suffix[-1], None, prefill_vision)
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
            if split is not None and mamba.intermediate:
                self.last_prefill = Qwen38PrefillRecord(
                    len(token_ids), reuse if split.mode == "own" else split.mode, common, chunked_rows, 0,
                    self.clock() - started,
                )
                if position != len(session.committed) or session.committed != token_ids[:position]:
                    raise Qwen38ChatChainError(f"intermediate chunk ended at {position} of {len(token_ids)}")
                if whole is None and position != len(token_ids):
                    raise Qwen38ChatChainError(f"intermediate chunk ended at {position} of {len(token_ids)}")
                return None
            if position != len(session.committed) or session.committed != token_ids:
                raise Qwen38ChatChainError(
                    f"device position {position} / committed {len(session.committed)} after a {len(token_ids)}-token "
                    "prefill"
                )
            self._swap_prompt_end(vision)
        except BaseException:
            self.failed = True
            raise
        self.active = True
        self.rope_delta = 0 if vision is None else vision.delta
        self.check_first_draw = self.device_draws
        self.last_prefill = Qwen38PrefillRecord(
            prompt_tokens=len(token_ids),
            reuse=reuse if split is None or split.mode == "own" else split.mode,
            prefix_reused=common,
            chunked_rows=chunked_rows,
            forced_steps=forced,
            seconds=self.clock() - started,
        )
        return (len(session.committed) - 1) % RESIDUE_CLASSES

    # -- interleaved prefill (M4 W18) -------------------------------------------------------------------

    def prefill_chunk(
        self,
        token_ids: Sequence[int],
        chunk_start: int,
        chunk_end: int,
        request: Any = None,
        *,
        block_ids: Sequence[int] | None = None,
        vision: Any = None,
    ) -> int | None:
        """One vLLM chunk ``[chunk_start, chunk_end)`` of the sequence ``token_ids`` (the whole of it: the plugin's
        ``prefill_reads_whole_sequence``). Returns the residue as :meth:`prefill` does for the chunk that ends the
        sequence, None for an intermediate one (vLLM samples nothing from it).

        Every piece runs the passes of the whole prompt's plan (``plan_passes(window=)``, the prefix cache's split
        form), so the prompt's tokens are the ones one unchunked :meth:`prefill` produces. A chunk computes up to the
        last pass boundary at or below its end and carries the rest over to the request's next chunk; the chunk that
        ends the sequence finishes it (the remaining passes, the prompt-end snapshot, the last token's step). The
        device sampler's request is begun there, before that chunk's work (an intermediate chunk carries no sampling
        parameters). Between chunks the prompt's state is the chain's own and nothing else may prefill on it: a chunk
        of another request while one is under way is deferred (it computes nothing: its own next chunk catches up
        from its plan's start), unless it ends its sequence, which then prefills and drops the other's progress (that
        request starts over at its next chunk). A prompt whose rows are not chunked (forced steps, or the chunk
        driver below the streamed cutoff: no pass boundary to stop at) computes everything in its last chunk.

        ``vision`` (T15, ``qwen38_vllm_vision.Qwen38VLLMVisionInputs`` of the whole sequence; only when
        :attr:`streams_images`): an image prompt interleaves like text. The tower runs at its first chunk (the images
        from the reuse point), each piece gets its slice of the features, and the last chunk sets the request's image
        spans and MRoPE delta."""

        tokens = tuple(int(value) for value in token_ids)
        total = len(tokens)
        if not 0 <= chunk_start < chunk_end <= total:
            raise Qwen38VLLMError(f"prefill chunk [{chunk_start}, {chunk_end}) outside a {total}-token sequence")
        partial = self.partial
        spans = () if vision is None else vision.spans
        own = (
            partial is not None
            and partial.tokens == tokens
            and partial.chunk_end == chunk_start
            and (() if partial.vision is None else partial.vision.spans) == spans
        )
        if chunk_end == total:
            if own:
                if vision is not None and partial.vision is not None and vision is not partial.vision:
                    # the tower ran at the first chunk: its time and image count are the request's (the logs)
                    vision.tower_s, vision.computed = partial.vision.tower_s, partial.vision.computed
                return self._finish_partial(partial, request, block_ids)
            if partial is not None:
                logger.info(
                    "qwen38 interleave: a prompt ending in this chunk prefills over the one under way "
                    "(%d of %d tokens computed): that one starts over at its next chunk",
                    len(self.session.committed),
                    len(partial.tokens),
                )
                self.partial = None  # its state is this prefill's prefix at most; its blocks still hold that prefix
            return self.prefill(list(tokens), request, vision, block_ids=block_ids)
        if not own and partial is not None:
            logger.info(
                "qwen38 interleave: chunk [%d, %d) of a %d-token prompt deferred behind the one under way",
                chunk_start,
                chunk_end,
                total,
            )
            return None
        started = self.clock()
        try:
            if partial is None:
                partial = self._begin_partial(tokens, chunk_end, block_ids, vision)
            else:
                self._grow_blocks(partial, block_ids)
            partial.chunk_end = chunk_end
            self._advance_partial(partial, partial.target(chunk_end))
        except BaseException:
            self.failed = True
            self.partial = None
            raise
        partial.chunks += 1
        partial.seconds += self.clock() - started
        logger.info(
            "qwen38 interleave: chunk [%d, %d) of %d: computed to %d (%s %d reused), %.3f s",
            chunk_start,
            chunk_end,
            total,
            len(self.session.committed),
            partial.reuse,
            partial.common,
            self.clock() - started,
        )
        return None

    def drop_partial(self) -> bool:
        """The request under way ended (released, aborted or preempted) before its last chunk: its progress is
        dropped and the chain's partial state is not reused (its blocks return to vLLM's free list). Returns whether
        one was under way."""

        if self.partial is None:
            return False
        self.partial = None
        self.stale = True
        return True

    def note_prefill_rows(self, rows: Sequence[tuple[Sequence[int], int]]) -> None:
        """A prefill step's rows, ``(sequence, chunk start)`` each, before any of them runs: the prompt under way is
        dropped when none of them continues it. vLLM schedules its running requests first, so a step without the
        request's next chunk means it ended or was preempted (a preempted request starts over at position 0)."""

        partial = self.partial
        if partial is None:
            return
        for token_ids, chunk_start in rows:
            if int(chunk_start) == partial.chunk_end and len(token_ids) == len(partial.tokens):
                if tuple(int(value) for value in token_ids) == partial.tokens:
                    return
        logger.info(
            "qwen38 interleave: the %d-token prompt under way (%d computed) is not in this step: dropped",
            len(partial.tokens),
            len(self.session.committed),
        )
        self.drop_partial()

    def _begin_partial(
        self, tokens: tuple[int, ...], chunk_end: int, block_ids: Sequence[int] | None, vision: Any = None
    ) -> Qwen38PartialPrefill:
        """The first chunk's setup, as :meth:`prefill` meets a whole prompt: the reuse rule on the whole sequence
        (an image prompt's spans in the key), the request's blocks into the chain's table, the host tower for the
        images from the reuse point (before any device work), the reset or snapshot restore."""

        session = self.session
        if len(tokens) > session.context_limit:
            raise Qwen38VLLMError(f"prompt of {len(tokens)} tokens exceeds the context limit {session.context_limit}")
        if min(tokens) < 0 or max(tokens) >= TOKENIZER_SIZE:
            raise Qwen38VLLMError(f"prompt ids must be in [0, {TOKENIZER_SIZE}), got {min(tokens)}..{max(tokens)}")
        if vision_splice.image_lanes(tokens) and (vision is None or not self.streams_images):
            if vision is None and self.streams_images:
                raise Qwen38VLLMError("the prompt holds image pads but the request carries no image")
            raise Qwen38VLLMError("an image prompt prefills in one chunk")
        if vision is not None and len(tokens) - 1 < CHUNK_PREFILL_MIN_ROWS:
            raise Qwen38VLLMError(f"an image prompt of {len(tokens)} tokens is too short for the chunk prefill")
        spans = () if vision is None else vision.spans
        common, reuse = (0, "reset")
        if self.prefix_reuse and not self.failed and not self.stale:
            common, reuse = session.reusable_prefix(tokens, spans)
            if common and vision is not None and self._pads_in_single_steps(tokens, common):
                common, reuse = (0, "reset")
        # M4 W19: the swap's key is the ids alone, so an image prompt never restores (as in :meth:`prefill`)
        swap_restore = vision is None and self._swap_wants(common, reuse, block_ids)
        deferred = None
        if block_ids is not None and not swap_restore:
            deferred = self._deferred_pages(common, reuse, block_ids)
            if deferred is None:
                common, reuse = self._rebind_blocks(common, reuse, block_ids)
        if vision is not None and self.session.chunk_prefill_rows(len(tokens) - common - 1) < CHUNK_PREFILL_MIN_ROWS:
            raise Qwen38VLLMError(f"an image prompt's {len(tokens) - common} new tokens are too few for the chunk prefill")
        # T15: the features of the images this prefill writes (the host tower, before any device work)
        prompt = None if vision is None else vision.prompt(common)
        snapshot_before = session.snapshot
        self.row_token = None
        restored = None
        if swap_restore:
            restored = self._swap_restore(tokens, block_ids)
            common, reuse = (0, "reset") if restored is None else (restored[0], f"swap-{restored[1]}")
        elif reuse == "snapshot":
            session._restore_prompt_snapshot()
        elif reuse == "reset":
            session.reset()
        self.failed = False
        self.stale = False
        self.resident_cold = False
        self.active = False
        session.committed_vision = ()
        suffix = len(tokens) - common
        if reuse == "reset" or common == 0:
            schedule = "chunked"
        elif reuse == "snapshot" and suffix == 1:
            schedule = snapshot_before.schedule
        elif restored is not None and restored[1] == "snapshot" and suffix == 1:
            schedule = restored[2]
        else:
            schedule = "forced-tail"
        window, stops, chunked = self._partial_plan(tokens, common)
        partial = Qwen38PartialPrefill(
            tokens=tokens,
            chunk_end=chunk_end,
            common=common,
            reuse=reuse,
            schedule=schedule,
            window=window,
            stops=stops,
            chunked=chunked,
            block_ids=None if block_ids is None else tuple(int(b) for b in block_ids),
            deferred=deferred,
            vision=vision,
            prompt=prompt,
            pads_before=_pads_before(tokens, common) if vision is not None else (),
        )
        self.partial = partial
        return partial

    def _partial_plan(self, tokens: tuple[int, ...], common: int) -> tuple[tuple[int, int], tuple[int, ...], bool]:
        """A partial prompt's plan from ``common``: its ``window``, the ``stops`` an intermediate chunk may stop at and
        whether its rows are ``chunked`` (:class:`Qwen38PartialPrefill`)."""

        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import alignment_steps

        suffix = len(tokens) - common
        chunked = self.session.chunk_prefill_rows(suffix - 1) >= CHUNK_PREFILL_MIN_ROWS
        window = (common, suffix - 1)
        stops: tuple[int, ...] = ()
        if chunked and (alignment_steps(*window) == 0 or not self.defer_alignment):
            stops = tuple(sorted(stop for stop in self._split_points(*window, None) if stop < len(tokens) - 1))
        return window, stops, chunked

    def _deferred_pages(self, common: int, reuse: str, block_ids: Sequence[int]) -> tuple[int, ...] | None:
        """M4 W30: the reused prefix's pages (the chain table's old ids) when the first chunk's block list does not
        cover them yet, so the move waits for the chunk whose list does (:meth:`_grow_blocks`); None when the move can
        run now (:meth:`_rebind_blocks`) or the prefix cannot be reused.  Nothing is computed meanwhile: every
        intermediate chunk ends below the reused prefix, and the batched adapters watch the old blocks (another
        request handed one of them clears ``prefix_reuse`` for the request's next chunk)."""

        chain = chain_paged_pools(self.chain)
        if chain is None or reuse == "reset" or self.prefix_store is not None:
            return None
        pages = -(-common // chain.paging.page_size)
        if pages <= len(block_ids):
            return None
        held = tuple(int(b) for b in chain.page_table.block_ids[:pages])
        if qsa_paged.rebind_passes(held, held, pages) is None:  # the old ids lack a page (or hold the null block)
            return None
        logger.info(
            "qwen38 paged pool: %d reused pages wait for the chunk that holds their blocks (%d given so far)",
            pages,
            len(block_ids),
        )
        return held

    def _grow_blocks(self, partial: Qwen38PartialPrefill, block_ids: Sequence[int] | None) -> None:
        """A later chunk's blocks: vLLM appends the new ones; the chain's table takes the longer list."""

        if block_ids is None:
            if partial.block_ids is not None:
                raise Qwen38VLLMError("a chunk without the block table its prompt's first chunk had")
            return
        ids = tuple(int(b) for b in block_ids)
        held = partial.block_ids or ()
        if ids[: len(held)] != held:
            raise Qwen38VLLMError(f"vLLM moved a prefilling request's blocks: {held} then {ids[: len(held)]}")
        partial.block_ids = ids
        chain = chain_paged_pools(self.chain)
        if partial.deferred is not None:
            if not self.prefix_reuse:
                self._restart_partial(partial)  # another request was handed one of the old blocks
            elif len(ids) >= len(partial.deferred):
                pages = len(partial.deferred)
                self._move_pages(qsa_paged.rebind_passes(partial.deferred, ids, pages), pages, ids)
                partial.deferred = None
            else:
                return  # the table keeps the old ids: nothing reads or writes the request's blocks yet
        if chain is not None:
            chain.write(ids)

    def _restart_partial(self, partial: Qwen38PartialPrefill) -> None:
        """M4 W30: a deferred prefix whose old blocks another request was handed: the prompt prefills from position 0
        (its plan re-made from there; nothing was computed under the reuse)."""

        logger.info(
            "qwen38 paged pool: a block of the %d reused pages was handed to another request; prefilling anew",
            len(partial.deferred or ()),
        )
        self.session.reset()
        partial.deferred = None
        partial.common, partial.reuse, partial.schedule = 0, "reset", "chunked"
        partial.window, partial.stops, partial.chunked = self._partial_plan(partial.tokens, 0)
        if partial.vision is not None:
            # T15: every image from position 0 (the encoder's cache serves those it already computed)
            partial.prompt = partial.vision.prompt(0)
            partial.pads_before = _pads_before(partial.tokens, 0)

    def _advance_partial(self, partial: Qwen38PartialPrefill, target: int) -> None:
        """The chunked rows from the committed position to ``target`` (a pass boundary of the plan, or its end)."""

        if not partial.chunked:
            return
        session = self.session
        position = len(session.committed)
        if target <= position:
            return
        if partial.deferred is not None:
            raise Qwen38ChatChainError(f"rows from {position} computed before the reused pages moved")
        tokens = partial.tokens
        result = session._prefill_chunked(
            tokens[position:target], tokens[target], None, self._piece_vision(partial, position, target),
            window=partial.window,
        )
        partial.chunked_rows += result.position - position - result.timing.alignment_steps
        if len(session.committed) != target or self.chain.position() != target:
            raise Qwen38ChatChainError(
                f"interleaved piece ended at {self.chain.position()} / committed {len(session.committed)}, "
                f"expected {target}"
            )

    @staticmethod
    def _piece_vision(partial: Qwen38PartialPrefill, position: int, target: int) -> Any:
        """T15: a piece's vision input: the whole prompt's rotary positions and the features of the pads in
        ``tokens[position:target]``, then the row of ``tokens[target]`` when it is a pad (the piece stops inside an
        image: the MTP layer's last row reads it). None for text."""

        if partial.prompt is None:
            return None
        base, pads = partial.common, partial.pads_before
        first = pads[position - base]
        last = pads[target - base] + int(partial.tokens[target] == vision_splice.IMAGE_TOKEN_ID)
        return replace(partial.prompt, features=partial.prompt.features[first:last])

    def _finish_partial(
        self, partial: Qwen38PartialPrefill, request: Any, block_ids: Sequence[int] | None
    ) -> int:
        """The chunk that ends the sequence: the device sampler's request, the rest of the chunked rows, the
        prompt-end snapshot and the last token's step (:meth:`prefill`'s order from its ``_begin``)."""

        session = self.session
        tokens = partial.tokens
        started = self.clock()
        vision = partial.vision
        try:
            self._grow_blocks(partial, block_ids)
            self._begin(request, prompt_tokens=len(tokens))
            capture = self._swap_capture(partial.schedule, vision)
            if vision is not None:
                session.committed_vision = vision.spans  # the snapshot's reuse key (the chat session's order)
            if partial.chunked:
                self._advance_partial(partial, len(tokens) - 1)
                capture()
                suffix, before_last = list(tokens[-1:]), None
            else:
                suffix, before_last = list(tokens[partial.common :]), capture
            forced = len(suffix)
            with self.chain.loop_guard():
                stopped = session._prefill(suffix, None, before_last)
            if stopped is not None:
                raise Qwen38ChatChainError(f"prefill stopped: {stopped}")
            position = self.chain.position()
            if position != len(session.committed) or tuple(session.committed) != tokens:
                raise Qwen38ChatChainError(
                    f"device position {position} / committed {len(session.committed)} after a {len(tokens)}-token "
                    "interleaved prefill"
                )
            self._swap_prompt_end(vision)
        except BaseException:
            self.failed = True
            self.partial = None
            raise
        self.partial = None
        self.active = True
        self.rope_delta = 0 if vision is None else vision.delta
        self.check_first_draw = self.device_draws
        partial.chunks += 1
        partial.seconds += self.clock() - started
        self.last_prefill = Qwen38PrefillRecord(
            prompt_tokens=len(tokens),
            reuse=partial.reuse,
            prefix_reused=partial.common,
            chunked_rows=partial.chunked_rows,
            forced_steps=forced,
            seconds=partial.seconds,
            chunks=partial.chunks,
        )
        return (len(session.committed) - 1) % RESIDUE_CLASSES

    # -- host swap (M4 W19) -----------------------------------------------------------------------------

    def _swap_wants(self, common: int, reuse: str, block_ids: Sequence[int] | None) -> bool:
        """Whether the request's staged load (if any) beats the resident reuse of ``common`` tokens (else the load is
        reported unused): the restore then runs in place of the reset / snapshot restore. A resident prefix whose
        blocks cannot move to the request's blocks (:meth:`_rebind_blocks` would prefill anew) does not win."""

        swap, request = self.swap, self.swap_request
        if swap is None or request is None or request.load is None:
            return False
        if common >= request.load.point.position and self._resident_movable(common, reuse, block_ids):
            swap.resident_wins(request, common)
            return False
        return True

    def _resident_movable(self, common: int, reuse: str, block_ids: Sequence[int] | None) -> bool:
        """Whether :meth:`_rebind_blocks` keeps the resident reuse of ``common`` tokens (M4 W29: any permutation moves;
        only a page the old ids lack does not)."""

        chain = chain_paged_pools(self.chain)
        if chain is None or block_ids is None or reuse == "reset":
            return True
        pages = -(-common // chain.paging.page_size)
        if pages > len(block_ids):  # M4 W30: a first chunk's shorter list: the move waits (:meth:`_deferred_pages`)
            if self.prefix_store is not None:
                return False
            held = chain.page_table.block_ids[:pages]
            return qsa_paged.rebind_passes(held, held, pages) is not None
        return not pages or qsa_paged.rebind_passes(chain.page_table.block_ids, block_ids, pages) is not None

    def _swap_restore(self, token_ids: Sequence[int], block_ids: Sequence[int] | None) -> tuple[int, str, str] | None:
        """The staged load onto the chain (its blocks, its state; the request's blocks become the table), else the
        reset: returns the swap's ``(position, kind, schedule)`` or None."""

        chain = chain_paged_pools(self.chain)
        restored = self.swap.restore(self.swap_request, self, token_ids, block_ids)
        if restored is None:
            if block_ids is not None:
                self._rebind_blocks(0, "reset", block_ids)
            self.session.reset()
            return None
        if chain is not None and block_ids is not None:
            chain.write(block_ids)
        self.failed = False
        self.stale = False
        return restored

    def _swap_capture(self, schedule: str, vision: Any) -> Callable[[], None]:
        """The prompt-end snapshot's capture, then (when the swap armed the request) its state saved as a point."""

        session = self.session

        def capture() -> None:
            session._capture_prompt_snapshot(schedule)
            snapshot = session.snapshot
            if self.swap is None or vision is not None or snapshot is None:
                return
            if snapshot.ids == tuple(session.committed):
                self.swap.prefill_point(self.swap_request, session, "snapshot", schedule)

        return capture

    def _swap_prompt_end(self, vision: Any) -> None:
        """The whole prompt consumed: the chain's state as an ``extends`` point (the batched lanes decode elsewhere,
        so the chain keeps it), and the request's unused armed entries back."""

        if self.swap is None:
            return
        if vision is None:
            self.swap.prefill_point(self.swap_request, self.session, "extends", "forced-tail")
        self.swap.prefill_done(self.swap_request)

    # -- prefix caching (M4 W17b) -----------------------------------------------------------------------

    def _plan_split(self, mamba: Any, common: int, reuse: str, vision: Any, total: int | None = None) -> Any:
        from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_prefix as prefix

        if self.prefix_store is None:
            raise Qwen38VLLMError("vLLM sent state blocks but prefix caching is off on this chain")
        if mamba.intermediate and total is None and getattr(self.chain, "mtp", None) is not None:
            # D9: the MTP class declares prefill_reads_whole_sequence with a prefix store, so a chunk has its total
            raise Qwen38VLLMError(
                "an MTP chain prefills a chunk of a prompt only with the whole sequence (prefill_reads_whole_sequence)"
            )
        if vision is not None and mamba.start:
            raise Qwen38VLLMError("an image prompt starts at position 0 (vLLM never serves it a prefix hit)")
        resident_cold = self.resident_cold and not self.failed
        return prefix.plan_prefill_split(
            mamba,
            common=common,
            reuse=reuse,
            resident_cold=resident_cold,
            boundaries=lambda origin, count: self._split_points(origin, count, vision),
            total=total,
            resident_window=None if self.failed or self.stale else self.resident_window,
        )

    def _split_points(self, origin: int, count: int, vision: Any) -> frozenset[int]:
        """Where a ``count``-token prefill from ``origin`` can stop without changing a token: its streamed passes'
        boundaries; only its ends when it runs as forced steps, the chunk driver or with image rows."""

        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import alignment_steps

        ends = frozenset((origin, origin + count))
        if count <= 0 or vision is not None or count - alignment_steps(origin, count) < CHUNK_PREFILL_MIN_ROWS:
            return ends
        runner = getattr(self.chain, "prefill_runner", None)
        boundaries = getattr(runner, "pass_boundaries", None)
        points = None if boundaries is None else boundaries(self.chain, origin, count)
        return ends if points is None else points

    def _restore_hit(
        self, mamba: Any, split: Any, token_ids: Sequence[int], total: int | None = None
    ) -> tuple[Any, int]:
        """The hit's state from vLLM's start blocks onto the reset chain (the headers checked first); on a refusal the
        prompt prefills from position 0 and its cuts are re-planned from there."""

        from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_prefix as prefix

        session, start = self.session, split.start
        if not self.prefix_store.restore(mamba.groups, mamba.start_blocks, token_ids=token_ids[:start]):
            row = replace(mamba, start=0, start_blocks=(0,) * len(mamba.start_blocks))
            return self._plan_split(row, 0, "reset", None, total), 0
        if start < 2:
            raise Qwen38VLLMError(f"a prefix hit at {start} tokens")
        session.committed = list(token_ids[:start])
        session.ple_context = (int(token_ids[start - 2]), int(token_ids[start - 1]))  # the n-gram history (c0, c1)
        return split, start

    def _prefill_pieces(
        self, token_ids: Sequence[int], mamba: Any, split: Any, vision: Any, whole: Sequence[int] | None = None
    ) -> int:
        """The chunked rows of a prefill with state blocks, piece by piece: each piece runs the passes of the split's
        plan, and the state is saved (or its blocks marked empty) at each cut.  Returns the chunked rows.  ``whole``
        (M4 W18): the row's whole sequence; an intermediate chunk then computes to the last boundary of the whole
        prompt's plan at or below its end (its end cut is valid only when its end is one)."""

        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import alignment_steps

        session, store = self.session, self.prefix_store
        origin, count = split.window
        end = mamba.end if mamba.intermediate else len(token_ids) - 1
        if whole is not None:
            if mamba.intermediate:
                stops = self._split_points(origin, count, vision)
                end = max((stop for stop in stops if stop <= mamba.end), default=len(session.committed))
                end = max(end, len(session.committed))
            token_ids = whole
        chunked = count - alignment_steps(origin, count) >= CHUNK_PREFILL_MIN_ROWS
        if not chunked and mamba.intermediate:
            raise Qwen38VLLMError(f"an intermediate chunk of {count} rows from {origin}")
        rows = 0
        for stop, blocks, valid in (*split.cuts, (end, None, True)):
            position = len(session.committed)
            if chunked and valid and stop > position:
                # forced steps (a prompt too short to chunk) run with the last token, after this loop
                piece = token_ids[position:stop]
                following = token_ids[stop] if stop < len(token_ids) else None
                result = session._prefill_chunked(piece, following, None, vision, window=split.window)
                rows += result.position - position - result.timing.alignment_steps
            if blocks is None:
                continue
            if valid and len(session.committed) == stop:
                store.save(mamba.groups, blocks, token_ids=token_ids[:stop])
            else:
                store.poison(mamba.groups, blocks, position=stop)
        return rows

    def _pads_in_single_steps(self, token_ids: Sequence[int], common: int) -> bool:
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import alignment_steps

        return vllm_vision.single_step_pads(
            token_ids, common, chunk_min_rows=CHUNK_PREFILL_MIN_ROWS, alignment_steps=alignment_steps
        )

    def _rebind_blocks(self, common: int, reuse: str, block_ids: Sequence[int]) -> tuple[int, str]:
        """M4 W16b: the request's vLLM block ids into the chain's page table, the reused prefix's pages copied from
        the blocks that hold them (every pool, before the table write).  M4 W29: any permutation of the blocks (vLLM
        hands a continuation its freed blocks back in reverse order), in :func:`qsa_paged.rebind_passes`' passes;
        the cycles' temporaries are the pool's other blocks when this sequence owns the whole pool
        (:attr:`pool_exclusive`, no prefix store), else the null block.  A prefix whose pages the old ids lack is not
        reused."""

        chain = chain_paged_pools(self.chain)
        if chain is None:
            return common, reuse
        pages = -(-common // chain.paging.page_size) if reuse != "reset" else 0
        passes: list | None = []
        if pages:
            spares: list[int] = []
            if self.pool_exclusive and self.prefix_store is None:
                taken = {int(b) for b in block_ids}
                spares = [b for b in range(1, int(chain.paging.num_pages)) if b not in taken]
            passes = qsa_paged.rebind_passes(chain.page_table.block_ids, block_ids, pages, spares=spares)
        if passes is None:
            logger.info("qwen38 paged pool: the reused prefix's pages are not all held; prefilling anew")
            common, reuse = 0, "reset"
            passes = []
        self._move_pages(passes, pages, block_ids)
        chain.write(block_ids)
        return common, reuse

    def _move_pages(self, passes: Sequence[Sequence[tuple[int, int]]], pages: int, block_ids: Sequence[int]) -> None:
        """:func:`qsa_paged.rebind_passes`' passes on every pool (the reused ``pages`` into the request's
        ``block_ids``), then the prefix store's deferred zeroing."""

        chain = chain_paged_pools(self.chain)
        if passes:
            started = self.clock()
            chain.copy_passes(passes)
            logger.info(
                "qwen38 paged pool: %d reused pages moved in %d pass(es), %.3f s",
                sum(1 for pairs in passes for src, _ in pairs if src != qsa_paged.ZERO_FILL),
                len(passes),
                self.clock() - started,
            )
        if self.prefix_store is not None:
            written = {dst for pairs in passes for _, dst in pairs}
            self.prefix_store.flush(written=[int(b) for b in block_ids[:pages] if int(b) in written])

    def _begin(self, request: Any, *, prompt_tokens: int) -> None:
        sampling = getattr(self.chain, "sampling", None)
        self.sampling_request = request
        self.device_draws = False
        self.check_first_draw = False
        if request is not None:
            request.prompt_tokens = prompt_tokens  # the request's output (the presence history) starts here
        if getattr(sampling, "sampler", None) is not None:
            sampling.begin_request(request)
            self.device_draws = request is not None and bool(request.uniforms)

    def begin_request(self, request: Any) -> None:
        """A sampled request whose rows reach the device only after its prefill (the plugin's route changed
        mid-request): its policy and first draw now, before the next step. Its first device token is not checked
        (the draw that chose the row in the device's token row is not the request's)."""

        if self.failed:
            raise Qwen38ChatChainError("a device call failed earlier; the next prefill resets the sequence")
        try:
            with self.chain.loop_guard():
                self._begin(request, prompt_tokens=len(self.session.committed))
        except BaseException:
            self.failed = True
            raise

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
                if self.device_draws:
                    # the step's draw behind HEAD(t), before TAIL(t) reads it (the server's device loop order)
                    self.chain.sampling.sampler.write_uniform(self.sampling_request.next_uniform())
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

    def sample(self, residue: int) -> int:
        """The token of a device-routed sampled row after TAIL(residue). Device sampler: the token row's draw (the
        request's first one checked against the host reference on the read candidate row, as the server checks it).
        Host loop: the server's candidate-row sampler with the request's generator (the full-vocabulary fallback over
        TAIL(residue)'s logits when the row cannot prove the draw); the next step writes the token into the row."""

        request = self.sampling_request
        if request is None:
            raise Qwen38ChatChainError("a sampled row without a sampling request")
        if self.device_draws:
            token_id = self.read_token()
            if self.check_first_draw:
                self.check_first_draw = False
                try:
                    with self.chain.loop_guard():
                        expected = sampling_step.device_sampler_reference_of(self.session, request, -1)
                except BaseException:
                    self.failed = True
                    raise
                if token_id != expected.token_id:
                    self.failed = True
                    raise Qwen38ChatChainError(
                        f"device sampler first token {token_id} vs host reference {expected.token_id} on the read "
                        f"row (u={request.uniforms[-1]}, policy={self.chain.sampling.device_policy_of(request)})"
                    )
            return token_id
        try:
            with self.chain.loop_guard():
                row = self.chain.sampling.read_candidate_row()  # blocking: completes TAIL(residue)
                sample = sampling_step.choose_token(
                    self.session, row, request, tail_residue=residue, prompt_tokens=request.prompt_tokens
                )
        except BaseException:
            self.failed = True
            raise
        request.samples.append(sample)
        if not 0 <= sample.token_id < TOKENIZER_SIZE:
            self.failed = True
            raise Qwen38ChatChainError(f"the sampled token {sample.token_id} is an LM-head padding row")
        self.row_token = None  # the row holds the device's greedy id; the next step writes the sampled token
        return sample.token_id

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
        self.sampling_request = None
        self.device_draws = False
        self.check_first_draw = False

    def reset(self) -> None:
        """Position 0 on the device (``reset_and_seed``), the host mirror and the snapshot record cleared."""

        self.row_token = None
        self.active = False
        self.rope_delta = 0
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


# PW2: the idle AI clock (device_idle_clock). Every model entry point the plugin calls runs inside the controller's step
# mark (a wake first when the cards were idled); the subclasses' overrides are marked by __init_subclass__.
IDLE_CLOCK_ENTRY_POINTS = (
    "prefill_forward",
    "decode_forward",
    "propose_draft_tokens",
    "release_request",
    "zero_kv_cache_blocks",
    "warmup_model_prefill",
    "warmup_model_decode",
)

# the host-swap backend's calls the plugin's KV connector makes itself (qwen38_vllm_swap.Qwen38VLLMSwap)
IDLE_CLOCK_SWAP_CALLS = ("save_request_state", "save_blocks", "pump", "free", "stage", "wait")


def idle_clock_armable(mesh_device: Any) -> bool:
    """The controller runs only on a real mesh (the no-device suites pass stand-ins) and never under the simulator."""

    if os.environ.get("TT_METAL_SIMULATOR"):
        return False
    return type(mesh_device).__module__.startswith("ttnn")


def idle_gddr_fence(mesh_device: Any, checksum: Any = None) -> None:
    """PW3 stage 2 fence: every command queue of the mesh finished (enqueued programs, reads, writes and the PU1b
    non-blocking uploads, which go through the queues). Runs on the controller thread with the tripwire armed (the
    controller's own allowance), so no other thread can enqueue after it."""

    import ttnn

    ttnn.synchronize_device(mesh_device)
    if checksum is not None:  # debug (QWEN38_IDLE_CHECKSUM): the retention baseline, after the fence
        checksum.before()


def installed_device_tripwire() -> Any:
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.tools.device_tripwire import DeviceTripwire, count_from_env

    tripwire = DeviceTripwire(count=count_from_env())
    tripwire.install(ttnn)
    return tripwire


def _idle_clock_marked(method: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(method, "_idle_clock_marked", False):
        return method
    name = method.__name__

    @functools.wraps(method)
    def marked(self: Any, *args: Any, **kwargs: Any) -> Any:
        controller = self.__dict__.get("idle_clock")
        outermost = self.__dict__.get("_idle_clock_depth", 0) == 0
        self._idle_clock_depth = self.__dict__.get("_idle_clock_depth", 0) + 1
        try:
            if controller is None:
                result = method(self, *args, **kwargs)
            else:
                controller.enter()
                try:
                    result = method(self, *args, **kwargs)
                finally:
                    controller.exit()
        finally:
            self._idle_clock_depth -= 1
        if outermost:
            if name == "warmup_model_decode":
                self._arm_idle_clock()
            elif name == "release_request" and controller is not None:
                controller.log_if_changed()
        return result

    marked._idle_clock_marked = True  # type: ignore[attr-defined]
    return marked


def _idle_clock_stops_first(method: Callable[..., Any]) -> Callable[..., Any]:
    """Shutdown: the controller stops (the thread joined, the cards parked at long idle) before the outermost release
    runs."""

    if getattr(method, "_idle_clock_marked", False):
        return method

    @functools.wraps(method)
    def stopping(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._stop_idle_clock()
        return method(self, *args, **kwargs)

    stopping._idle_clock_marked = True  # type: ignore[attr-defined]
    return stopping


class Qwen38ForCausalLM:
    """The vLLM adapter: one resident sequence on the traced chain (module docstring)."""

    model_capabilities = {
        "fabric_config": dict(FABRIC_CONFIG),
        # Off: the whole prompt in one call (the streamed prefill sees every row) and continuations met from the resident
        # state.  QWEN38_VLLM_PREFIX_CACHING=1 (M4 W17b): the GDN state as MambaSpec blocks (get_kv_cache_spec), so
        # vLLM's prefix cache serves hits; mode align needs chunked prefill (chunks end on block boundaries).
        # QWEN38_VLLM_INTERLEAVE=1 (M4 W18): chunks of any prompt, each reading the whole sequence (the plugin passes
        # its length) so that every chunk runs the passes of the whole prompt's plan.
        "supports_chunked_prefill": vllm_prefix.prefix_caching_from_env() or interleave_from_env(),
        "prefill_reads_whole_sequence": interleave_from_env(),
        "supports_prefix_caching": vllm_prefix.prefix_caching_from_env(),
        "supports_async_decode": False,  # blocking decode: the segmented traces service CPU MoE cuts mid-step
        "supports_sample_on_device": True,  # greedy and sampled rows: the token row's id
        # sampled rows with top_k in [1, 32] on the device sampler (top_k 0 / unset or above 32: vLLM's host sampler)
        "max_device_top_k": MAX_TOP_K,
        # every penalty samples on the host: the flag covers all three, and the device sampler serves only the
        # presence penalty (frequency and repetition need the counts and the prompt)
        "supports_device_penalties": False,
        # D28: QWEN38_DEVICE_PENALTIES on declares "device_penalties" (presence / frequency: the plugin keeps such a row
        # on the device route and passes its output tokens; repetition stays on vLLM's host sampler); set per instance
        # Speculation: vLLM's own "mtp" method, served by the chain's MTP layer (the checkpoint's), whose hidden-state
        # handoff never leaves the device. initialize_vllm_model builds the MTP class for such a launch; spec_plan
        # admits depth 4 only. Without a speculative config none of these is read.
        # M4 W19: the plugin's TTHostSwapConnector drives this model's host swap (kv_swap, attach_kv_swap); the
        # launch rules it needs (paged pools, prefix caching off) are checked when the chain opens (check_swap_launch)
        "supports_kv_host_swap": True,
        "supports_spec_decode": True,
        "spec_requirements": ["device_propose", "hidden_feed", "checkpoint_mtp"],
        "spec_hidden_handoff": ["on_device"],
        # The MTP class answers a device-sampled verify of a sampled row with the server's sampled pass decision
        # (the accepted drafts, then the correction drawn without the rejected draft): the plugin's id walk then
        # commits exactly that decision. Read only on a speculating launch.
        "spec_ids_are_sampled": True,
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
        vision_encoder: Any = None,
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
        if getattr(getattr(sequence.chain, "sampling", None), "sampler", None) is None:
            # no device sampler on this chain (QWEN38_VLLM_DEVICE_SAMPLER=0): sampled rows stay on the host
            self.model_capabilities["max_device_top_k"] = 0
        if sampling_step.device_penalties_from_env():
            self.model_capabilities["device_penalties"] = list(DEVICE_PENALTIES)
        self.warmed = False
        self.trace_mode_logged = False
        self.closed = False
        self.timing = Qwen38StepTiming()
        # The host vision tower (lazy: nothing loads before the first image); None: image input is off.
        self.vision_encoder = vision_encoder
        self.kv_swap = None  # M4 W19: the host swap (attach_kv_swap), on a KV connector launch
        # PW2: the idle clock, armed after the decode warm-up on a real mesh (initialize_vllm_model sets armable)
        self.idle_clock: device_idle_clock.IdleClockController | None = None
        self.idle_clock_armable = False
        self.idle_clock_mesh: Any = None
        self._idle_clock_depth = 0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in IDLE_CLOCK_ENTRY_POINTS:
            if name in cls.__dict__:
                setattr(cls, name, _idle_clock_marked(cls.__dict__[name]))
        if "release_persistent_capture" in cls.__dict__:
            setattr(cls, "release_persistent_capture", _idle_clock_stops_first(cls.__dict__["release_persistent_capture"]))

    def _arm_idle_clock(self) -> None:
        """Start the idle controller once the server is warm (QWEN38_IDLE_CLOCK_S; 0: off). Idempotent."""

        if not self.idle_clock_armable or self.idle_clock is not None or self.closed:
            return
        self.idle_clock_armable = False
        mesh = self.__dict__.get("idle_clock_mesh")
        checksum = None
        if mesh is not None and device_idle_clock.gddr_from_env():
            from models.demos.blackhole.qwen38_flash_next.tools import device_idle_checksum

            checksum = device_idle_checksum.checksum_from_env(self)
        controller = device_idle_clock.controller_from_env(
            fence=None if mesh is None else partial(idle_gddr_fence, mesh, checksum),
            tripwire_factory=installed_device_tripwire,
            after_wake=None if checksum is None else checksum.after,
        )
        if controller is None:
            return
        self.idle_clock = controller
        atexit.register(controller.stop)
        controller.start()

    def _stop_idle_clock(self) -> None:
        controller, self.idle_clock = self.idle_clock, None
        if controller is not None:
            controller.stop()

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
        """The plugin's KV block pool: one full context per sequence, so the scheduler never preempts (flat caches: the
        pool is unused; paged: the chain's QSA pools, :func:`paged_pool_tokens`); with speculation also the scheduler's
        lookahead (``k + 1`` per sequence: the plugin's model-owned reservation)."""

        seqs = max(int(max_num_seqs or 1), 1)
        speculative = launch_speculative_config()
        lookahead = 0 if speculative is None else (int(speculative.num_speculative_tokens) + 1) * seqs
        if launch_paged(seqs):
            # M4 W16b: the pool vLLM's block ids address is the chain's paged QSA pool (sized from the launch, D2 cap)
            return paged_pool_tokens(int(max_model_len or 0), seqs) + lookahead
        return int(max_model_len or 0) * seqs + lookahead

    @classmethod
    def get_kv_cache_spec(cls, vllm_config: Any) -> dict[str, Any] | None:
        """Prefix caching on (``QWEN38_VLLM_PREFIX_CACHING=1`` and vLLM's prefix caching): the QSA layers' paged pool
        spec and the GDN layers' ``MambaSpec`` (``qwen38_vllm_prefix.kv_cache_spec``); else None, vLLM's single
        attention spec as before."""

        try:
            return vllm_prefix.kv_cache_spec(vllm_config, layer_types=LAYER_PATTERN)
        except vllm_prefix.Qwen38PrefixCacheError as error:
            raise Qwen38VLLMError(str(error)) from error

    @classmethod
    def spec_plan(cls, vllm_config: Any, max_num_seqs: int, requested_k: int) -> Any:
        """The plugin's config-time admission (``vllm_tt_plugin.spec_admission``): the MTP class's plan (vLLM's ``mtp``
        method, depth 4, one sequence or the MTP lanes) or its refusal. The MTP lanes (``max_num_seqs`` > 1) also serve
        the ``logits`` accept mode (M4 W35: ``qwen38_vllm_mtp_batch``)."""

        from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp

        return qwen38_vllm_mtp.mtp_spec_plan(vllm_config, max_num_seqs, requested_k, logits=max_num_seqs > 1)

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
        """The chain on the mesh vLLM opened, built through ``qwen38_chain_build`` as the chat server builds it: the MTP
        chain and class when the launch speculates with vLLM's ``mtp`` method (:func:`serving_class`), else this one."""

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
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_batch import require_batch

        require_spawned_engine()
        speculative_config = launch_speculative_config()
        # one sequence, or 2..4 lanes: plain with MTP off (M4 W15), MTP lanes with vLLM's mtp method (M4 W20)
        require_batch(max_batch_size, tt_data_parallel, speculative_config is not None)
        check_interleave_launch(launch_vllm_config())
        if optimizations not in OPTIMIZATIONS:
            raise Qwen38VLLMError(f"optimizations must be one of {OPTIMIZATIONS}, got {optimizations!r}")
        settings = Qwen38VLLMSettings.from_env(hf_config, max_seq_len)
        try:
            vision_settings = vllm_vision.Qwen38VLLMVisionSettings.from_env()
        except vllm_vision.Qwen38VLLMVisionError as error:
            raise Qwen38VLLMError(str(error)) from error
        model_class = serving_class(speculative_config, max_batch_size)
        logger.info("qwen38: %s (MTP %s)", model_class.__name__, model_class.mtp_depth() or "off")
        started = time.perf_counter()

        def marker(phase: str) -> None:
            logger.info("qwen38 phase %s (%.1f s)", phase, time.perf_counter() - started)

        try:
            profile = hardware_profiles.resolve_hardware_profile(settings.hardware_profile)
        except hardware_profiles.HardwareProfileError as error:
            raise Qwen38VLLMError(f"{HARDWARE_PROFILE_VARIABLE}: {error}") from error
        queues = mesh_command_queues(mesh_device)
        require_two_command_queues(queues)  # before any file or device work: the launch fix in the message
        config = settings.chain_config(command_queues=queues, mtp=model_class.mtp_depth())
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
        if not launch_paged(max_batch_size) and qsa_paged.paged_from_env():
            # TP4's lanes (W15) keep flat per-lane caches (the paged lanes are TP1 / TP2, M4 W14b)
            logger.info("qwen38: %d sequences at TP4: the flat QSA caches", max_batch_size)
            os.environ[qsa_paged.PAGED_ENV] = "0"
        paging = configure_paged_pool(mesh_device)  # before the chain opens: its pools are sized from vLLM's
        # B > 1: the chain opens with the B plain lanes (allocated before the expert placement, captured after the
        # decode traces); B = 1 builds exactly the one-sequence chain
        lanes = model_class.lanes_extension(max_batch_size) if max_batch_size > 1 else None
        hooks: dict[str, Any] = {} if lanes is None else {"lanes": lanes}
        prefix_stores: list[Any] = []
        if prefix_caching_launch():
            if paging is None:
                raise Qwen38VLLMError("prefix caching needs the paged QSA pools (QWEN38_QSA_PAGED=1)")
            try:
                vllm_prefix.check_launch(
                    launch_vllm_config(), mtp=model_class.mtp_depth() is not None, max_num_seqs=max_batch_size
                )
            except vllm_prefix.Qwen38PrefixCacheError as error:
                raise Qwen38VLLMError(str(error)) from error

            def prefix_warm_hook(opened_chain: Any) -> None:
                # the store's scratch tensors and programs before the traces are captured
                store = vllm_prefix.Qwen38PrefixStore.open(opened_chain)
                store.warm()
                prefix_stores.append(store)

            hooks["warm_hook"] = prefix_warm_hook
        swap_devices: list[Any] = []
        if kv_connector_launch():
            check_swap_launch(paged=paging is not None, prefix_caching=prefix_caching_launch())
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_swap import Qwen38SwapDevice

            def swap_warm_hook(opened_chain: Any) -> None:
                # M4 W19: the host swap's staging and images, after the expert placement (they take nothing from the
                # resident layers: the workspace reserve holds them), and its programs, before the traces are captured
                device = Qwen38SwapDevice.open(opened_chain, lanes)
                device.warm()
                swap_devices.append(device)

            hooks["warm_hook"] = swap_warm_hook
        chain = build_chain(plan, prepared, mesh_device, marker=marker, **hooks)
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
        sequence = Qwen38VLLMSequence(
            session,
            prefix_reuse=settings.prefix_reuse,
            prefix_store=prefix_stores[0] if prefix_stores else None,
            pool_exclusive=lanes is None,
        )
        vision_encoder = None if not vision_settings.enabled else vision_settings.encoder(settings.checkpoint)
        logger.info("qwen38 vision: %s", vision_settings)
        model = model_class(
            sequence,
            settings=settings,
            plan=plan,
            mrope=uses_mrope(hf_config),
            mesh_record=mesh_record,
            vision_encoder=vision_encoder,
            **({} if lanes is None else {"lanes": lanes}),
        )
        model.idle_clock_armable = idle_clock_armable(mesh_device)
        model.idle_clock_mesh = mesh_device  # PW3: the stage 2 fence synchronizes every command queue of this mesh
        if swap_devices:
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_swap import Qwen38VLLMSwap

            model.attach_kv_swap(Qwen38VLLMSwap(model, swap_devices[0], batched=max_batch_size > 1))
        return model

    def attach_kv_swap(self, swap: Any) -> None:
        """M4 W19: the host-swap backend the plugin's TT host-swap KV connector drives (``kv_swap``)."""

        self.kv_swap = swap
        self.sequence.swap = swap
        self._mark_swap_calls(swap)

    def _mark_swap_calls(self, swap: Any) -> None:
        """PW2: the plugin's host-swap connector calls the backend directly (block gathers and loads outside the
        entry points, e.g. ``pump(idle=True)`` with no forward): those calls are idle-clock steps too."""

        for name in IDLE_CLOCK_SWAP_CALLS:
            method = getattr(swap, name, None)
            if callable(method):
                setattr(swap, name, self._idle_clock_call(method))

    def _idle_clock_call(self, method: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(method)
        def marked(*args: Any, **kwargs: Any) -> Any:
            controller = self.__dict__.get("idle_clock")
            if controller is None:
                return method(*args, **kwargs)
            with controller.step():
                return method(*args, **kwargs)

        return marked

    @property
    def paged_chain(self) -> Any:
        """The chain's paged QSA caches (``qsa_paged.Qwen38QSAPagedChain``), None for the flat caches."""

        return chain_paged_pools(self.sequence.chain)

    def allocate_kv_cache_per_layer(self, per_layer_specs: Sequence[Any]) -> list:
        """vLLM's per-layer KV specs against the chain's paged QSA pools (M4 W16b): the pools were allocated at open
        with vLLM's block count and size (``configure_paged_pool``); here they are checked and handed back, one entry
        per spec (the chain's own layer order; the adapter never reads them back).  Flat caches: nothing."""

        chain = self.paged_chain
        if chain is None:
            return self.allocate_kv_cache(per_layer_specs[0][0] if per_layer_specs else (), None, len(per_layer_specs))
        store = self.sequence.prefix_store
        if any(_is_state_spec(entry) for entry in per_layer_specs):
            return self._allocate_state_slots(chain, store, per_layer_specs)
        if store is not None:
            raise Qwen38VLLMError("prefix caching is on but vLLM declared no GDN state blocks (no MambaSpec groups)")
        for shape, _dtype, _index in per_layer_specs:
            blocks, block_size = int(shape[0]), int(shape[2])
            if block_size != chain.paging.page_size or blocks > chain.paging.num_pages:
                raise Qwen38VLLMError(
                    f"vLLM's KV spec {tuple(shape)} does not match the paged QSA pool ({chain.paging.num_pages} blocks "
                    f"of {chain.paging.page_size})"
                )
        pools = [pools for _, pools in chain.pools.values()]
        logger.info(
            "vLLM KV cache: %d layer specs on the chain's paged QSA pools (%d pools, %s bytes per device)",
            len(per_layer_specs),
            len(pools),
            chain.dram_bytes_per_device(),
        )
        return [(pools[i % len(pools)].kv, pools[i % len(pools)].index) for i in range(len(per_layer_specs))]

    def _allocate_state_slots(self, chain: Any, store: Any, per_layer_specs: Sequence[Any]) -> list:
        """Prefix caching (M4 W17b): the attention entries' ``tensor_idx`` j is the j-th QSA layer's pools, and each
        GDN layer's state lives in the pools of its ``tensor_idx`` (``qwen38_vllm_prefix``)."""

        if store is None:
            raise Qwen38VLLMError("vLLM declared GDN state blocks but the chain opened without prefix caching")
        for shape, _dtype, index in per_layer_specs:
            if _is_state_spec((shape, _dtype, index)):
                continue
            blocks, block_size = int(shape[0]), int(shape[2])
            if block_size != chain.paging.page_size or blocks > chain.paging.num_pages:
                raise Qwen38VLLMError(
                    f"vLLM's KV spec {tuple(shape)} does not match the paged QSA pool ({chain.paging.num_pages} blocks "
                    f"of {chain.paging.page_size})"
                )
        try:
            store.bind_slots(per_layer_specs)
        except vllm_prefix.Qwen38PrefixCacheError as error:
            raise Qwen38VLLMError(str(error)) from error
        logger.info(
            "vLLM KV cache: %d layer specs (%d GDN state layers) on the chain's %d paged QSA pool slots (%s bytes per "
            "device)",
            len(per_layer_specs),
            len(store.slot_of),
            len(store.slot_pools),
            chain.dram_bytes_per_device(),
        )
        return [(store.slot_pools[int(index)].kv, store.slot_pools[int(index)].index) for _, _, index in per_layer_specs]

    def zero_kv_cache_blocks(self, *, kv_cache: Any = None, block_ids: Sequence[int] = ()) -> None:
        """vLLM's newly allocated attention blocks zeroed in every slot's pools (they may hold GDN state bytes)."""

        del kv_cache
        store = self.sequence.prefix_store
        if store is None:
            raise Qwen38VLLMError("zero_kv_cache_blocks without prefix caching")
        # the chain table's blocks may be the source of the next prefill's prefix copies: zeroed after them
        store.zero(block_ids, hold=self.paged_chain.page_table.block_ids)

    def _sync_page_table(self, page_table: Any) -> None:
        """A decode step's block table into the chain's page table (a host copy outside any trace, only when the ids
        changed); the request's earlier blocks must not move under it."""

        chain = self.paged_chain
        ids = None if chain is None else request_block_ids(page_table, chain.paging)
        if ids is None:
            return
        held = chain.page_table.block_ids
        common = min(len(held), len(ids), -(-self.sequence.position // chain.paging.page_size))
        if tuple(ids[:common]) != tuple(held[:common]):
            raise Qwen38VLLMError(f"vLLM moved the live request's blocks: {list(held[:common])} -> {ids[:common]}")
        chain.write(ids)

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
        sampling) or the last position's logits, with the prompt's rope delta (0 for text) when the model uses mrope.
        An image request's multimodal kwargs (``pixel_values``, ``image_grid_thw``, ``mm_*``) go through the host
        tower (``qwen38_vllm_vision``)."""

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
        request = None
        if sampling_params is not None:
            request = sampling_request(Qwen38VLLMSamplingRow.from_params(sampling_params))
        history = tokens[0, :end].tolist()
        # T15: an interleaved image prompt (the runner streams images) is checked against its whole sequence (a chunk's
        # placeholders are the whole prompt's) and interleaves like text
        streamed_whole = None
        if self.sequence.streams_images and kwargs.get("mamba_state") is None:
            streamed_whole = interleaved_sequence(tokens, kwargs.get("sequence_lens"), 0, end)
        try:
            vision = vllm_vision.vision_inputs(
                history if streamed_whole is None else streamed_whole, kwargs, self.vision_encoder
            )
        except vllm_vision.Qwen38VLLMVisionError as error:
            raise Qwen38VLLMError(str(error)) from error
        self._note_trace_mode(enable_trace)
        self.timing = Qwen38StepTiming()
        started = self.timing.start()
        # The history from position 0 (vLLM sends it whole): the resident state meets it however much it holds.
        chain = self.paged_chain
        block_ids = None if chain is None else request_block_ids(page_table, chain.paging)
        mamba = None
        if kwargs.get("mamba_state") is not None:
            try:
                mamba = vllm_prefix.mamba_row(kwargs["mamba_state"], 0, start=start, end=end)
            except vllm_prefix.Qwen38PrefixCacheError as error:
                raise Qwen38VLLMError(str(error)) from error
        whole = interleaved_sequence(
            tokens, kwargs.get("sequence_lens"), 0, end, mamba, None if streamed_whole is not None else vision
        )
        swap = self.sequence.swap
        self.sequence.swap_request = None if swap is None else swap.request_for_slot(0)
        try:
            if whole is None:
                sequence_tokens = None  # prefix caching with the whole sequence (M4 W18): the whole prompt's plan
                if mamba is not None and vision is None and kwargs.get("sequence_lens") is not None:
                    sequence_tokens = interleaved_sequence(tokens, kwargs["sequence_lens"], 0, end)
                residue = self.sequence.prefill(
                    history, request, vision, block_ids=block_ids, mamba=mamba, sequence_tokens=sequence_tokens
                )
            else:
                self.sequence.note_prefill_rows([(whole, start)])
                residue = self.sequence.prefill_chunk(whole, start, end, request, block_ids=block_ids, vision=vision)
        except vllm_vision.Qwen38VLLMVisionError as error:
            raise Qwen38VLLMError(str(error)) from error
        finally:
            self.sequence.swap_request = None
        route = self._route(sampling_params)
        if whole is not None and residue is None:
            logger.info("qwen38 prefill chunk: [%d, %d) of a %d-token prompt", start, end, len(whole))
            output = intermediate_output(route)
            self.timing.prefill_done(started)
            return (output, torch.tensor([0], dtype=torch.long)) if self.mrope else output
        if mamba is not None and mamba.intermediate:
            # a chunk that ends before the prompt does: vLLM samples nothing from it
            logger.info("qwen38 prefill chunk: [%d, %d) of the prompt, %s", start, end, self.sequence.last_prefill)
            output = intermediate_output(route)
            self.timing.prefill_done(started)
            return (output, torch.tensor([0], dtype=torch.long)) if self.mrope else output
        self._log_route(route)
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
        if vision is not None:
            self._log_vision(history, vision, record)
        output = self._output(residue, route)
        self.timing.prefill_done(started)
        if self.mrope:
            return output, torch.tensor([self.sequence.rope_delta], dtype=torch.long)
        return output

    def _log_vision(self, history: list[int], vision: Any, record: Qwen38PrefillRecord) -> None:
        encoder = self.vision_encoder
        stats = getattr(encoder, "stats", None)
        logger.info(
            "qwen38 vision: %d image(s) %s, %d tokens, %d through the tower (%.3f s on %s, %d cache hits total), "
            "rope delta %d",
            len(vision.images),
            [image.grid.as_tuple() for image in vision.images],
            sum(image.tokens for image in vision.images),
            vision.computed,
            vision.tower_s,
            getattr(encoder, "device", None),
            getattr(stats, "hits", 0),
            vision.delta,
        )
        dump_dir = vllm_vision.Qwen38VLLMVisionSettings.from_env().dump_dir
        if dump_dir is not None:
            record_dict = {name: getattr(record, name) for name in record.__dataclass_fields__}
            vllm_vision.dump_request(dump_dir, history, vision, record_dict)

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
            raise Qwen38VLLMError(
                "a speculative verify on the MTP-off class: the model was built without a speculative config (the "
                "plugin's worker loads the model under its vLLM config)"
            )
        if kwargs.get("defer_device_sampling"):
            raise Qwen38VLLMError("deferred (grammar) device sampling is not declared")
        if not reload_inputs:
            # supports_async_decode is False: the plugin's host tokens are authoritative on every step
            raise Qwen38VLLMError("host tokens are authoritative on this adapter: reload_inputs must be True")
        if slot_remap is not None and [int(slot) for slot in slot_remap] != [0]:
            raise Qwen38VLLMError(f"one resident sequence: slot_remap must be None or [0], got {list(slot_remap)}")
        if tokens.dim() != 2 or tuple(tokens.shape) != (1, 1):
            raise Qwen38VLLMError(f"one resident sequence: decode tokens must be [1, 1], got {tuple(tokens.shape)}")
        try:
            vllm_vision.check_rope_deltas(rope_deltas_all_users, self.sequence.rope_delta)
        except vllm_vision.Qwen38VLLMVisionError as error:
            raise Qwen38VLLMError(str(error)) from error
        position = _first(start_pos, "start_pos")
        if position < 0:
            raise Qwen38VLLMError("the one decode row is inactive (start_pos -1)")
        self._begin_moved_request(sampling_params)
        sync_output_start(self.sequence.sampling_request, position, output_tokens, last_token=int(tokens[0, 0]))
        self._note_trace_mode(enable_trace)
        self._sync_page_table(page_table)
        started = self.timing.start()
        residue = self.sequence.step(int(tokens[0, 0]), position)
        output = self._output(residue, self._route(sampling_params))
        self.timing.step_done(started)
        return output

    def _begin_moved_request(self, sampling_params: Any) -> None:
        """A sampled row host-routed at its prefill and device-routed now (a host-only control such as min_tokens went
        inactive): its sampling request begins before this step."""

        if sampling_params is not None and self.sequence.sampling_request is None:
            request = sampling_request(Qwen38VLLMSamplingRow.from_params(sampling_params))
            if request is not None:
                self.sequence.begin_request(request)
                self._log_route(self._route(sampling_params), switched=True)

    def _route(self, sampling_params: Any) -> str:
        """How this step's row is sampled: ``vllm-host`` (logits to vLLM's sampler), ``greedy`` (device argmax),
        ``device`` (the device sampler) or ``host-loop`` (the server's host loop on a device-routed row)."""

        if sampling_params is None:
            return "vllm-host"
        if self.sequence.sampling_request is None:
            return "greedy"
        return "device" if self.sequence.device_draws else "host-loop"

    def _log_route(self, route: str, *, switched: bool = False) -> None:
        """Once per request (and when the plugin moves it to the device mid-request): where its rows are sampled."""

        request = self.sequence.sampling_request
        when = "from this step on" if switched else "request"
        if route == "vllm-host":
            logger.info(
                "qwen38 sampling (%s): vLLM's host sampler on the gathered logits (the plugin kept the row on the host: "
                "a nonzero temperature with top_k unset or above %d, a penalty, min_p, logprobs, logit_bias, "
                "allowed or bad words, min_tokens, structured output or seeded_sampling_policy host)",
                when,
                self.model_capabilities.get("max_device_top_k") or 0,
            )
        elif route == "greedy":
            logger.info("qwen38 sampling (%s): greedy, the device argmax", when)
        else:
            parameters = sampling_step.parameters_as_dict(request.parameters)
            if route == "device":
                logger.info("qwen38 sampling (%s): the device sampler, %s", when, parameters)
            else:
                logger.warning(
                    "qwen38 sampling (%s): the server's host loop (the device sampler refuses: %s), %s",
                    when,
                    self._host_loop_reason(request),
                    parameters,
                )

    def _host_loop_reason(self, request: Any) -> str:
        if request.parameters.vllm_penalties and request.parameters.penalizes:
            return "D28 penalties: vLLM's arithmetic on the candidate row"
        sampling = getattr(self.sequence.chain, "sampling", None)
        if getattr(sampling, "sampler", None) is None:
            return "no device sampler on this chain"
        presence = bool(getattr(sampling, "presence_on_device", False))
        return Qwen38DeviceSamplerPolicy.refusal(request.parameters, presence_on_device=presence) or "unknown"

    def _output(self, residue: int, route: str) -> torch.Tensor:
        if route == "greedy":
            return torch.tensor([[self.sequence.read_token()]], dtype=torch.int32)
        if route in ("device", "host-loop"):
            return torch.tensor([[self.sequence.sample(residue)]], dtype=torch.int32)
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
        self.sequence.drop_partial()  # a request released before its last chunk (aborted)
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


for _name in IDLE_CLOCK_ENTRY_POINTS:  # the base class's own entry points (subclasses: __init_subclass__)
    if _name in Qwen38ForCausalLM.__dict__:
        setattr(Qwen38ForCausalLM, _name, _idle_clock_marked(Qwen38ForCausalLM.__dict__[_name]))
Qwen38ForCausalLM.release_persistent_capture = _idle_clock_stops_first(Qwen38ForCausalLM.release_persistent_capture)

# Images (VS5): vLLM's Qwen3-VL processor with this port's caps; a no-op without vLLM (the no-device suites).
vllm_vision.register_multimodal(Qwen38ForCausalLM)


def host_top_k_top_p_without_triton() -> bool:
    """Keep vLLM's top-k / top-p on its PyTorch path for the plugin's host sampler; True when it had to be switched.

    The plugin's host sampler (``vllm_tt_plugin/host_sampler.py``) filters the TT logits on the host with vLLM's
    ``apply_top_k_top_p``, which takes the Triton kernel whenever ``topk_topp_sampler.HAS_TRITON`` holds. In the CUDA
    venv (the serve script's default since VS5, for the host vision tower) Triton is installed and the RTX 4090 is
    its one active driver, so ``HAS_TRITON`` is True and every sampled request with a top-k / top-p died in
    ``num_compute_units`` ("not implemented for the current platform": the TT platform), taking the EngineCore with
    it. The CPU venv has no Triton and always took ``apply_top_k_top_p_pytorch``. ``apply_top_k_top_p`` reads the
    module global at call time, so clearing it here gives the CUDA venv the CPU venv's exact path (the logits are host
    tensors either way). Nothing else on the TT platform reads that global. The plugin calling
    ``apply_top_k_top_p_pytorch`` itself would be the clean fix (a plugin change: out of this task's scope)."""

    try:
        from vllm.v1.sample.ops import topk_topp_sampler
    except ImportError:  # no vLLM (the no-device suites in python_env)
        return False
    if not getattr(topk_topp_sampler, "HAS_TRITON", False):
        return False
    topk_topp_sampler.HAS_TRITON = False
    logger.info("qwen38: vLLM's top-k / top-p kept on PyTorch for the host sampler (Triton present: the CUDA venv)")
    return True


host_top_k_top_p_without_triton()


def _install_batch_request_guard() -> None:
    """M4 W15: refuse what the batched lanes do not serve in vLLM's frontend (``qwen38_vllm_batch``)."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch

    if qwen38_vllm_batch.install_request_guard():
        logger.info("qwen38: the batched-launch request guard is installed on the platform's validate_request")


_install_batch_request_guard()
