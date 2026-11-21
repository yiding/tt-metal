# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Chain construction as a library call (M3 task V2): the serving chain from an explicit configuration.

The chat server (``qwen38_chat_server.py``) and the vLLM adapter (``qwen38_vllm.py``) both build the traced chain
through this module; neither argparse nor the ``tt-hw`` lock proof lives here.

* :class:`Qwen38ChainConfig` names everything the chain is built from: TP width, checkpoint and cache roots,
  allocated context, prefill mode and forms, sampling, MTP, the command queues the mesh has, and whether the lock /
  route checks run (on by default: the server keeps them; the adapter turns the lock proof off inside vLLM's
  EngineCore, whose process holds no inherited lock fd).
* :func:`chain_plan` derives, without a device, what the server derived inline before V2: the MTP verify forms,
  whether the MTP pass reads its early rows on the second queue, the streamed prefill and its upload queue, the slab
  forms and the queue count the mesh opens with. ``command_queues=None`` (the server) opens as many as the chain uses;
  an explicit count (vLLM, where the plugin opened the mesh) adapts the chain to it: one queue moves the streamed
  prefill's uploads onto queue 0 and turns off the MTP early read.
* :func:`prepare_chain_cpu`, :func:`open_chain_mesh`, :func:`adopt_mesh`, :func:`build_chain` and
  :func:`check_chain` are the device-side steps. The chunk pipeline (``QWEN38_CHUNK_PIPELINE``) and the other
  environment switches the chain reads at open are untouched: they stay environment switches read by
  ``Qwen38TracedChain.open``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
    DEFAULT_PREFILL_MODE,
    MTP_DRAFTS,
    MTP_GDN_ANCHORS,
    PREFILL_MODES,
    Qwen38ChatChainError,
    hybrid_slab_rows,
    mtp_verify_forms,
    streamed_prefill_wanted,
)
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_mtp_device_accept import SWITCH as DEVICE_ACCEPT_SWITCH
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import (
    RESIDENT_MAX_QSA_CACHE_CAPACITY,
    RESIDENT_QSA_CACHE_CAPACITIES,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, SLAB_ROWS_RULE, TP_SIZE, is_slab_rows

COMMAND_QUEUE_COUNTS = (1, 2)


class Qwen38ChainConfigError(ValueError):
    """A configuration the chain cannot be built from (refused before any device or file is touched)."""


@dataclass(frozen=True)
class Qwen38ChainConfig:
    """Everything the serving chain is built from.

    ``long_chunks`` and ``prefill_slab`` are the TP4 chain's chunk forms (the hybrid TP1 / TP2 chain always runs the
    128-row chunks and takes its slab forms from ``hybrid_slab_rows``). ``streamed_prefill`` / ``hybrid_slab_rows``
    ``None`` read the environment (``QWEN38_STREAMED_PREFILL``, ``QWEN38_HYBRID_SLAB_ROWS``) as the server always has.
    ``lanes`` marks the TP4 lane server (its MTP pass loop runs the one-queue form). ``stream_min_rows`` is the TP1 /
    TP2 streamed prefill's cutoff (prompts of fewer rows take the chunk driver; 0: always stream); ``None`` reads
    ``QWEN38_STREAM_MIN_ROWS`` (validated by :func:`chain_plan`), else the default for the chunk pipeline (1024 on,
    512 off: ``ttnn/streamed_prefill.resolve_stream_min_rows``, docs/PREFILL.md).
    """

    checkpoint: Path
    component_cache_root: Path
    routed_bf4_scratch_root: Path
    model_io_cache_root: Path
    tp: int = TP_SIZE
    allocated_context: int = RESIDENT_MAX_QSA_CACHE_CAPACITY
    prefill_mode: str = DEFAULT_PREFILL_MODE
    long_chunks: bool = False
    prefill_slab: int | None = None
    streamed_prefill: bool | None = None
    hybrid_slab_rows: tuple[int, ...] | None = None
    sampling: bool = False
    device_sampler: bool = False
    mtp: int | None = None
    mtp_gdn_anchor: str = "off"
    mtp_device_accept: bool = False
    lanes: bool = False
    command_queues: int | None = None
    bf4_stage_limit: int | None = None
    prepare_only: bool = False
    stream_min_rows: int | None = None
    verify_locks: bool = True
    verify_route: bool = True


@dataclass(frozen=True)
class Qwen38ChainPlan:
    """What :func:`chain_plan` derived from a :class:`Qwen38ChainConfig` (no device)."""

    config: Qwen38ChainConfig
    mtp_sampled: bool
    mtp_ple_early: bool
    streamed_prefill: bool
    hybrid_slabs: tuple[int, ...]
    command_queues: int
    streamed_prefill_cq: int | None
    verify_forms: tuple[str, ...]
    notes: tuple[str, ...] = field(default=())
    # U21: the streamed cutoff the config names or QWEN38_STREAM_MIN_ROWS sets (None: the chain's default at attach)
    stream_min_rows: int | None = None

    @property
    def chunked_prefill(self) -> bool:
        return self.config.prefill_mode == "chunked"

    @property
    def long_chunks(self) -> bool:
        """The 128-row chunks: the TP4 switch (or its slab), always on the hybrid TP1 / TP2 chain (its eager prefill is
        dispatch-bound: 2.2x the 32-row chunks' tokens per second at TP2)."""

        config = self.config
        return bool(config.long_chunks) or config.prefill_slab is not None or config.tp != 4

    @property
    def slab_rows(self) -> int | tuple[int, ...] | None:
        return self.config.prefill_slab if self.config.tp == 4 else (self.hybrid_slabs or None)

    def construct_kwargs(self) -> dict[str, Any]:
        """``construct_chain``'s keyword arguments (``marker`` and ``warm_hook`` are the caller's)."""

        config = self.config
        return {
            "chunked_prefill": self.chunked_prefill,
            "sampling": bool(config.sampling),
            "bf4_stage_limit": config.bf4_stage_limit,
            "long_chunks": self.long_chunks,
            "slab_rows": self.slab_rows,
            "mtp": config.mtp,
            "mtp_gdn_anchor": config.mtp_gdn_anchor,
            "device_sampler": bool(config.device_sampler),
            "mtp_sampled": self.mtp_sampled,
            "mtp_device_accept": bool(config.mtp_device_accept),
            "mtp_ple_early": self.mtp_ple_early,
            "streamed_prefill_cq": self.streamed_prefill_cq,
            "stream_min_rows": self.config.stream_min_rows,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "tp": self.config.tp,
            "allocated_context": self.config.allocated_context,
            "prefill_mode": self.config.prefill_mode,
            "command_queues": self.command_queues,
            "streamed_prefill": self.streamed_prefill,
            "streamed_prefill_cq": self.streamed_prefill_cq,
            "hybrid_slab_rows": list(self.hybrid_slabs),
            "stream_min_rows": self.stream_min_rows,
            "stream_min_rows_source": (
                None
                if self.stream_min_rows is None
                else ("config" if self.config.stream_min_rows is not None else "env QWEN38_STREAM_MIN_ROWS")
            ),
            "sampling": bool(self.config.sampling),
            "device_sampler": bool(self.config.device_sampler),
            "mtp": self.config.mtp,
            "mtp_sampled": self.mtp_sampled,
            "mtp_ple_early": self.mtp_ple_early,
            "verify_locks": self.config.verify_locks,
            "verify_route": self.config.verify_route,
            "notes": list(self.notes),
        }


def chain_plan(
    config: Qwen38ChainConfig,
    *,
    streamed_wanted: Callable[[], bool] = streamed_prefill_wanted,
    slab_rows_from_env: Callable[[], tuple[int, ...]] = hybrid_slab_rows,
    chunk_pipeline_on: Callable[[], bool] | None = None,
) -> Qwen38ChainPlan:
    """Validate ``config`` and derive the chain's form (the server's derivation before V2, unchanged)."""

    if config.tp != TP_SIZE:
        raise Qwen38ChainConfigError(
            f"this process runs TP{TP_SIZE} (QWEN38_TP, mesh {MESH_SHAPE}); the configuration asks for TP{config.tp}"
        )
    if config.allocated_context not in RESIDENT_QSA_CACHE_CAPACITIES:
        raise Qwen38ChainConfigError(
            f"allocated_context must be one of {RESIDENT_QSA_CACHE_CAPACITIES}, got {config.allocated_context!r}"
        )
    if config.prefill_mode not in PREFILL_MODES:
        raise Qwen38ChainConfigError(f"prefill_mode must be one of {PREFILL_MODES}, got {config.prefill_mode!r}")
    if config.mtp is not None and config.mtp not in MTP_DRAFTS:
        raise Qwen38ChainConfigError(f"mtp must be one of {MTP_DRAFTS} or None, got {config.mtp!r}")
    if config.mtp_gdn_anchor not in MTP_GDN_ANCHORS:
        raise Qwen38ChainConfigError(f"mtp_gdn_anchor must be one of {MTP_GDN_ANCHORS}, got {config.mtp_gdn_anchor!r}")
    if config.device_sampler and not config.sampling:
        raise Qwen38ChainConfigError("the device sampler needs sampling (the sampler reads the candidate row)")
    if config.prefill_slab is not None:
        if not is_slab_rows(config.prefill_slab):
            raise Qwen38ChainConfigError(f"prefill_slab takes {SLAB_ROWS_RULE}, got {config.prefill_slab}")
        if config.tp != 4:
            raise Qwen38ChainConfigError(
                f"prefill_slab is the TP4 chain's slab; TP{config.tp} takes its slab forms from QWEN38_HYBRID_SLAB_ROWS"
            )
    if config.lanes and config.tp != 4:
        raise Qwen38ChainConfigError(f"lanes run only on the TP4 (1x4) mesh, not TP{config.tp}")
    if config.command_queues is not None and config.command_queues not in COMMAND_QUEUE_COUNTS:
        raise Qwen38ChainConfigError(f"command_queues must be 1, 2 or None, got {config.command_queues!r}")
    if config.bf4_stage_limit is not None and config.bf4_stage_limit <= 0:
        raise Qwen38ChainConfigError(f"bf4_stage_limit must be positive, got {config.bf4_stage_limit}")
    # U21: the streamed cutoff, refused here (before any device) when the config or QWEN38_STREAM_MIN_ROWS is not an
    # integer >= 0; None keeps the chain's default, decided at attach from the chain's chunk pipeline
    from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import (
        parse_stream_min_rows,
        stream_min_rows_from_env,
    )

    try:
        if config.stream_min_rows is not None:
            stream_min_rows = parse_stream_min_rows(config.stream_min_rows, name="stream_min_rows")
        else:
            stream_min_rows = stream_min_rows_from_env()
    except ValueError as error:
        raise Qwen38ChainConfigError(str(error)) from error

    # --mtp --sampling captures the split verify beside the fused one: sampled requests draft through it by exact
    # speculative sampling, greedy requests keep the fused verify.
    mtp_sampled = config.mtp is not None and bool(config.sampling)
    if config.mtp_device_accept and not mtp_sampled:
        raise Qwen38ChainConfigError(f"{DEVICE_ACCEPT_SWITCH}=1 needs the split verify (--mtp and --sampling)")
    wanted = streamed_wanted() if config.streamed_prefill is None else bool(config.streamed_prefill)
    if config.tp == 4:
        wanted = False  # the TP4 chain has no streamed prefill
    # TP1 / TP2 with the streamed prefill: its slab forms (QWEN38_HYBRID_SLAB_ROWS, default 2048 + 512)
    if config.tp != 4 and wanted:
        hybrid_slabs = slab_rows_from_env() if config.hybrid_slab_rows is None else tuple(config.hybrid_slab_rows)
    else:
        hybrid_slabs = ()
    streamed = wanted and not config.prepare_only
    # With --mtp the mesh opens a second command queue: the fused and device-decided pass loops read the verify lanes
    # there while the draft runs, so the next pass's PLE rows 0-1 are looked up under the draft. The lanes run the
    # one-queue form: the second queue's early read has no lanes form.
    mtp_ple_early = config.mtp is not None and not config.lanes
    notes: list[str] = []
    if config.command_queues is None:
        command_queues = 2 if mtp_ple_early or streamed else 1
        streamed_prefill_cq = 1 if streamed else None
    else:
        command_queues = config.command_queues
        if command_queues == 1:
            if mtp_ple_early:
                notes.append("one command queue: the MTP pass reads its early rows on queue 0 (mtp_ple_early off)")
            mtp_ple_early = False
            # The streamed prefill is off on one queue: its queue-0 upload form (upload_cq=0) failed on hardware in
            # the chain open's warm pass (V4, TP2: "prefill streamer: layer ('backbone', 32)'s slots were reused by
            # ('backbone', 46)": with one queue the grouped prefetch does not wait for the holder's last pass). Every
            # prompt then takes the eager pass-major driver (the host-routed experts; no slabs), the form prompts
            # below STREAM_MIN_ROWS always take.
            streamed_prefill_cq = None
            if streamed:
                if chunk_pipeline_on is None:
                    from models.demos.blackhole.qwen38_flash_next.ttnn.chunk_pipeline import chunk_pipeline_from_env

                    chunk_pipeline_on = chunk_pipeline_from_env
                if chunk_pipeline_on():
                    # V4, TP2: with the streamed prefill off the chain open's warm pass failed in the chunk pipeline
                    # ("3 L1 block(s) ... alive at the cut 'moe layer 35'"); with QWEN38_CHUNK_PIPELINE=0 it served
                    raise Qwen38ChainConfigError(
                        "one command queue turns the streamed prefill off, and the eager prefill fails with the chunk "
                        "pipeline on: open the mesh with two command queues (vLLM: additional_config tt."
                        "num_command_queues 2) or set QWEN38_CHUNK_PIPELINE=0"
                    )
                notes.append(
                    "one command queue: the streamed prefill is off (its queue-0 upload form is not served); prompts "
                    "take the eager pass-major prefill, no slabs"
                )
                streamed = False
                hybrid_slabs = ()
        else:
            streamed_prefill_cq = 1 if streamed else None
    return Qwen38ChainPlan(
        config=config,
        mtp_sampled=mtp_sampled,
        mtp_ple_early=mtp_ple_early,
        streamed_prefill=streamed,
        hybrid_slabs=tuple(hybrid_slabs),
        command_queues=command_queues,
        streamed_prefill_cq=streamed_prefill_cq,
        verify_forms=mtp_verify_forms(mtp_sampled, bool(config.mtp_device_accept)),
        notes=tuple(notes),
        stream_min_rows=stream_min_rows,
    )


# -- the device-side steps ------------------------------------------------------------------------------------------


def prepare_chain_cpu(
    config: Qwen38ChainConfig,
    *,
    physical_ids: Sequence[int],
    identity: Mapping[str, Any],
    marker: Callable[[str], None],
) -> Any:
    """Bind the checkpoint and the cache roots (no mesh): ``prepare_live_decode`` keyed on the mesh's physical ids
    in its open order and the admitted runtime ``identity`` (``runtime_admission.checkout_identity`` or
    ``admit_runtime``)."""

    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode

    marker("before-cpu-preparation")
    prepared = prepare_live_decode(
        checkpoint_root=Path(config.checkpoint),
        component_cache_root=Path(config.component_cache_root),
        routed_bf4_scratch_root=Path(config.routed_bf4_scratch_root),
        model_io_cache_root=Path(config.model_io_cache_root),
        tt_metal_sha=identity["tt_metal_sha"],
        runtime_extension=Path(identity["extension"]),
        runtime_sha256=identity["extension_sha256"],
        allocated_context=config.allocated_context,
        physical_ids=tuple(int(value) for value in physical_ids),
        marker=marker,
    )
    marker("after-cpu-preparation")
    return prepared


def open_chain_mesh(plan: Qwen38ChainPlan, hardware_profile: Any, *, marker: Callable[[str], None]) -> tuple[Any, dict]:
    """Open the profile's mesh as the chain needs it (the server's path): ``open_partition_b_mesh`` with the plan's
    queue count, the lock proof only when ``config.verify_locks``."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import open_partition_b_mesh

    return open_partition_b_mesh(
        marker, hardware_profile, command_queues=plan.command_queues, verify_locks=plan.config.verify_locks
    )


def mesh_physical_ids(mesh: Any) -> tuple[int, ...]:
    """The open mesh's physical device ids in mesh-coordinate order (``MeshDevice.get_device_ids``)."""

    return tuple(int(device_id) for device_id in mesh.get_device_ids())


def adopt_mesh(
    config: Qwen38ChainConfig,
    mesh: Any,
    *,
    hardware_profile: Any = None,
    physical_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """A mesh someone else opened (vLLM's worker): shape and device count checked against the TP contract, physical
    ids read in open order, the program cache enabled. With ``config.verify_route`` and a ``hardware_profile`` the
    ids must be the profile's canonical route (derived from the cluster descriptor, as the server checks it): the
    component caches are keyed on that order."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import resolve_route
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract

    shape = tuple(int(value) for value in mesh.shape)
    if shape != MESH_SHAPE or int(mesh.get_num_devices()) != config.tp:
        raise Qwen38ChatChainError(
            f"Qwen3.8 TP{config.tp} needs a {MESH_SHAPE} mesh of {config.tp} devices, got {shape} with "
            f"{mesh.get_num_devices()} (set MESH_DEVICE / TT_VISIBLE_DEVICES and QWEN38_TP to agree)"
        )
    ids = tuple(int(value) for value in (physical_ids if physical_ids is not None else mesh_physical_ids(mesh)))
    Qwen38MeshContract(ids).validate_mesh(mesh)
    record: dict[str, Any] = {"physical_ids": list(ids), "route_verified": False}
    if config.verify_route and hardware_profile is not None:
        profile, derivation = resolve_route(hardware_profile)
        if tuple(profile.route) != ids:
            raise Qwen38ChatChainError(
                f"the mesh opened in physical order {list(ids)}, the profile {profile.lane} route is "
                f"{list(profile.route)}: the caches and the fabric line are keyed on the route (skip the check with "
                f"verify_route off only when the order is known to be equivalent)"
            )
        record.update(route_verified=True, route_derivation=derivation.get("route_derivation"))
    mesh.enable_program_cache()
    return record


def build_chain(
    plan: Qwen38ChainPlan,
    prepared: Any,
    mesh: Any,
    *,
    marker: Callable[[str], None],
    warm_hook: Callable[[Any], None] | None = None,
) -> Any:
    """``construct_chain`` with the plan's form: the live construction, then the chain open (captures, warm passes,
    the streamed prefill attach and the chunk pipeline when its switch is on)."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import construct_chain

    return construct_chain(prepared, mesh, marker=marker, warm_hook=warm_hook, **plan.construct_kwargs())


def check_chain(plan: Qwen38ChainPlan, chain: Any, session: Any) -> None:
    """The opened chain and its session against the plan (the server's post-open checks)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38ResidentContext

    config = plan.config
    if chain.allocated_context != config.allocated_context:
        raise Qwen38ChatChainError(
            f"chain allocated context {chain.allocated_context} vs requested {config.allocated_context}"
        )
    if session.prefill_mode != config.prefill_mode:
        raise Qwen38ChatChainError(f"session prefill mode {session.prefill_mode} vs requested {config.prefill_mode}")
    if (session.sampling is not None) != bool(config.sampling):
        raise Qwen38ChatChainError(f"session sampling {session.sampling is not None} vs requested {config.sampling}")
    if (getattr(session.sampling, "sampler", None) is not None) != bool(config.device_sampler):
        raise Qwen38ChatChainError(f"session device sampler vs requested {config.device_sampler}")
    if (session.mtp is not None) != (config.mtp is not None):
        raise Qwen38ChatChainError(f"session mtp {session.mtp is not None} vs requested {config.mtp}")
    if session.mtp is not None and session.mtp.sampled != plan.mtp_sampled:
        raise Qwen38ChatChainError(f"session mtp sampled {session.mtp.sampled} vs requested {plan.mtp_sampled}")
    if session.mtp is not None and session.mtp.device_accept != config.mtp_device_accept:
        raise Qwen38ChatChainError(
            f"session mtp device_accept {session.mtp.device_accept} vs requested {config.mtp_device_accept}"
        )
    limit = Qwen38ResidentContext(config.allocated_context).context_limit
    if session.context_limit != limit:
        raise Qwen38ChatChainError(f"session context limit {session.context_limit} vs the build's {limit}")


def cache_layout(cache_root: Path, label: str) -> dict[str, Path]:
    """The chat server launcher's cache layout under ``cache_root``: ``caches/<label>/{components,model-io}`` and the
    shared ``caches/bf4-experts`` (``label`` is ``c<context>-<profile>``)."""

    caches = Path(cache_root) / "caches"
    return {
        "component_cache_root": caches / label / "components",
        "routed_bf4_scratch_root": caches / "bf4-experts",
        "model_io_cache_root": caches / label / "model-io",
    }
