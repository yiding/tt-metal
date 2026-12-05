# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Routed experts of the hybrid TP1 / TP2 model: a per-layer residency map over the BF4 group cache.

Each backbone MoE layer is either **resident** (its ``4 / TP`` BF4 group slots per device live in DRAM: the
``moe_compute`` group calls) or **offloaded** (decode and the eager chunk prefill run its routed experts on the host CPU:
the device computes the routing and the shared expert, ``Qwen38CpuMoE`` the routed sum; ``Qwen38TTNNMoE``'s
host-routed form). The map is chosen once, after the dense build, from the free DRAM less a workspace reserve and the
two layer-sized streaming slots the streamed prefill (layer-major, double-buffered) owns. ``QWEN38_RESIDENT_EXPERT_LAYERS``
overrides it: a count (the lowest-numbered layers), ``all``, ``none``, or an explicit list such as ``0-11,20``.

With MTP drafting (U6) the MTP layer's MoE (flat MoE layer 48, ``bf4.moe_layer_number("mtp", 0)``) joins the map: it
runs ``k`` times per pass (the alignment rows and the ``k - 1`` draft rows) besides every decode step and prefill
chunk, so it takes the first resident slot of the budget (``QWEN38_RESIDENT_MTP_EXPERTS=0`` offloads it to the CPU);
the backbone layers fill the rest. The backbone override above names backbone layers only.

``Qwen38HybridExperts`` is the builder's ``expert_backend`` at TP1 / TP2 and the layers' shared ``expert_streamer``
(``layer(index, namespace=)``, the EP4 streamers' contract). TP4 keeps its EP4 BF4 cache (the validated release path).
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Sequence

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS, EXPERT_GROUP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
    Qwen38BF4GroupCache,
    Qwen38BF4GroupResidentSet,
    allocate_expert_slots,
    live_ring_size,
    moe_layer_key,
    moe_layer_number,
    routed_expert_cache,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    Qwen38ExpertCacheSlot,
    Qwen38HostRoutedExperts,
    expert_cache_mapping,
)

BACKBONE_MOE_LAYERS = DIMS.layers
# U6 (MTP): the MTP layer's flat MoE number (backbone 0..47, MTP 48) and its residency switch.
MTP_MOE_LAYER = BACKBONE_MOE_LAYERS
RESIDENT_MTP_ENV = "QWEN38_RESIDENT_MTP_EXPERTS"
EXPERT_GROUPS = DIMS.expert_groups
EXPERT_GROUP_EXPERTS = EXPERT_GROUP_SIZE
# One 128-expert group's BF4 bytes per device on an 8-bank die (first model: w0_w1 235,929,600 + w2 117,964,800 =
# 353,894,400; bf4 layout v2).
EXPERT_GROUP_BYTES = sum(bf4_pack.group_shard_bytes(ring_size=8).values())
RESIDENT_LAYERS_ENV = "QWEN38_RESIDENT_EXPERT_LAYERS"
WORKSPACE_ENV = "QWEN38_HYBRID_WORKSPACE_GIB"
CPU_THREADS_ENV = "QWEN38_CPU_MOE_THREADS"
# The hybrid chain's decode: "traced" (default: segmented traces cut at the offloaded layers, ttnn/segments.py) or
# "eager" (the M1 eager bodies).
DECODE_ENV = "QWEN38_HYBRID_DECODE"
DECODE_MODES = ("traced", "eager")
TRACE_RESERVE_ENV = "QWEN38_HYBRID_TRACE_RESERVE_MIB"
# The traced decode's overlap of each offloaded layer's shared expert with the host's read and routed sum (needs a
# second command queue for the reads): "1" (default) or "0".
DECODE_OVERLAP_ENV = "QWEN38_HYBRID_DECODE_OVERLAP"
# The traced decode chain's 32- and 128-row prefill chunks as segmented traces too (the short prompts' pass-major
# prefill, below the streamed prefill's threshold): "1" (default) or "0" (eager chunk bodies).
CHUNK_TRACES_ENV = "QWEN38_HYBRID_CHUNK_TRACES"
# DRAM per device kept free beyond the persistent allocations for the eager bodies' transients (decode, the 32- and
# 128-row chunks); see the lab note for the measured headroom.
DEFAULT_WORKSPACE_BYTES_PER_DEVICE = 2 << 30
# With the streamed prefill's slab forms (2048 / 512 rows): a slab pass's transients (the slab path's per-device
# activations are 2x / 4x TP4's at TP2 / TP1) and the layer-major prefill's held residual rows (20 KB / prompt row at
# TP1, 10 KB at TP2) -- the reserve the streamed slab runs were validated with (T6).
SLAB_WORKSPACE_BYTES_PER_DEVICE = 4 << 30
# The streamed prefill's double buffer: two slots of one layer's groups per device (allocated by the streamer).
STREAMING_SLOTS = 2
# Qwen38CpuMoE.routed rows per call (cpu.moe.MAX_ROWS): the 128-row prefill chunk is one kernel call, so each distinct
# expert's bytes are read once per chunk instead of once per 32-row block (U12).
CPU_MAX_ROWS = 128
# The segmented decode traces' DRAM per device (4 GDN residues x the whole step with the overlap's two cuts per
# offloaded layer; traces + readbacks), measured on the chain open with the fused GDN family (q38fn/main 26a7784e):
# TP2 (17 offloaded layers) 166 MB = 158 MiB, TP1 (37) 207 MB = 198 MiB (before it: 220 / 263 MB). Rounded up; every
# MiB here is taken from the expert budget, which at TP2 keeps 32 resident layers by only ~50 MB.
DECODE_TRACE_RESERVE_BYTES_PER_DEVICE = {1: 224 << 20, 2: 192 << 20, 4: 0}
# The 32- and 128-row chunk bodies' segmented traces (QWEN38_HYBRID_CHUNK_TRACES), on top: measured with the fused
# GDN TP2 148 MB = 141 MiB, TP1 171 MB = 163 MiB (before it: 160 / 182 MB).
CHUNK_TRACE_RESERVE_BYTES_PER_DEVICE = {1: 192 << 20, 2: 160 << 20, 4: 0}
# U6 (MTP): with ``--mtp k`` the segmented traces grow by the MTP pass loop's bodies, per verify form captured (``fused``:
# verify + commit + draft; ``split``: head + tail + draft; ``sampled``: the device-decided verify + draft), and by the
# MTP layer's rows the decode and chunk traces then carry (``rows``). Measured on the chain's open (k = 4, the MTP layer
# resident, all three forms; tests/test_mtp_hybrid_no_device.py MEASURED_MTP_TRACES): q38fn/main c61f4987 (U7's
# decode-matmul table) TP2 (19 offloaded) fused 44.8 MB = 42.7 MiB, split 52.9 MB = 50.4 MiB, sampled 44.5 MB = 42.5 MiB;
# TP1 (39 offloaded) 47.5 / 63.8 / 47.1 MB = 45.3 / 60.8 / 44.9 MiB; 234f3a4f (U4's fused kernels) smaller: TP2 26.4 /
# 34.5 / 26.2 MB, TP1 30.2 / 46.5 / 29.9 MB. The decode + chunk traces with MTP minus without: TP2 8.8 / 7.7 MB, TP1
# 9.5 / 8.4 MB (an upper bound: it also holds the cuts of the layers the MTP layer and its states moved to the CPU).
# Rounded up from the larger (the fused kernels can be switched off) like the decode and chunk terms.
# D39 ``sampled_head``: the split form's sampled-draft twins (its tail and draft again, on the drafter-only LM head;
# captured with QWEN38_MTP_DRAFT_LM_HEAD_DTYPE): an estimate until measured (the tail and draft are under two thirds of
# the split form's 34.5 / 46.5 MB at TP2 / TP1), the chain's open records the measured size
# (``mtp_split_sampled_head_traces``).
MTP_TRACE_RESERVE_BYTES_PER_DEVICE = {
    1: {"rows": 16 << 20, "fused": 56 << 20, "split": 68 << 20, "sampled": 56 << 20, "sampled_head": 32 << 20},
    2: {"rows": 16 << 20, "fused": 48 << 20, "split": 56 << 20, "sampled": 48 << 20, "sampled_head": 24 << 20},
    4: {"rows": 0, "fused": 0, "split": 0, "sampled": 0, "sampled_head": 0},
}
MTP_TRACE_FORMS = ("fused", "split", "sampled")


# M5 C1 (expert cache prototype; default off): ``QWEN38_EXPERT_CACHE_PROTO`` = ``layer:K[,layer:K...]`` gives those
# backbone layers (which must be offloaded by the residency plan) a static cache of their K hottest experts per card
# (home card, ``QWEN38_EXPERT_CACHE_SETS``: the hot-set ranking JSON of ``tools/expert_cache_scoping/fit_hotsets.py``).
# The device computes the cached experts, the CPU MoE the rest. Not bitwise vs the CPU-only layer.
EXPERT_CACHE_ENV = "QWEN38_EXPERT_CACHE_PROTO"
EXPERT_CACHE_SETS_ENV = "QWEN38_EXPERT_CACHE_SETS"
EXPERT_CACHE_WIDTHS = (32, 64, 128, 256)
# M5 C2: the dynamic cache's policy sees the decode passes' routing only (a prefill chunk's rows would flood the LRU)
EXPERT_CACHE_OBSERVE_ROWS = 32


def expert_cache_from_env(environ=None) -> dict[int, int]:
    """``QWEN38_EXPERT_CACHE_PROTO``: ``{flat layer: experts per card}`` (empty: off)."""

    environ = os.environ if environ is None else environ
    text = (environ.get(EXPERT_CACHE_ENV) or "").strip()
    if not text or text in ("0", "off", "none"):
        return {}
    result = {}
    for part in text.split(","):
        layer, _, width = part.strip().partition(":")
        layer, width = int(layer), int(width or 128)
        if not 0 <= layer < BACKBONE_MOE_LAYERS or width not in EXPERT_CACHE_WIDTHS:
            raise ValueError(
                f"{EXPERT_CACHE_ENV}: entries are backbone layer:K with K in {EXPERT_CACHE_WIDTHS}, got {part!r}"
            )
        result[layer] = width
    return result


EXPERT_CACHE_FALLBACK_ENV = "QWEN38_EXPERT_CACHE_FALLBACK"  # set by the launcher: why the requested cache is off


def expert_cache_config_from_env(environ=None):
    """M5 C2: the dynamic cache's configuration (``QWEN38_EXPERT_CACHE``; None: off, the default)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.expert_cache import config_from_env

    return config_from_env(environ)


def expert_cache_hot_sets(path, layer: int, width: int, tp_size: int = TP_SIZE) -> tuple[int, ...]:
    """The ``width`` hottest experts per card of ``layer`` (home cards), sorted, from the hot-set ranking file."""

    import json

    document = json.loads(open(path).read())
    ranks = document["rank"][str(layer)]
    per_device = 512 // tp_size
    chosen = []
    for device in range(tp_size):
        ranked = [int(e) for e in ranks if int(e) // per_device == device]
        if len(ranked) < width:
            raise ValueError(f"hot-set file {path}: layer {layer} ranks {len(ranked)} experts of card {device}")
        chosen += ranked[:width]
    return tuple(sorted(chosen))


def expert_layer_bytes_per_device(tp_size: int = TP_SIZE) -> int:
    """One MoE layer's BF4 groups on one device: ``4 / TP`` groups (TP2 0.708 GB, TP1 1.416 GB)."""

    return EXPERT_GROUP_BYTES * (EXPERT_GROUPS // tp_size)


def parse_resident_override(value: str | None, layers: int = BACKBONE_MOE_LAYERS) -> tuple[int, ...] | None:
    """``QWEN38_RESIDENT_EXPERT_LAYERS``: None (unset: the budget decides), a count N (layers 0..N-1), ``all``,
    ``none``, or comma-separated layers / ranges (``0-11,20``)."""

    if value is None or not value.strip():
        return None
    text = value.strip().lower()
    if text == "all":
        return tuple(range(layers))
    if text == "none":
        return ()
    if text.isdigit():
        count = int(text)
        if count > layers:
            raise ValueError(f"{RESIDENT_LAYERS_ENV}={value!r}: at most {layers} layers")
        return tuple(range(count))
    chosen: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(bound) for bound in part.split("-", 1))
            chosen.update(range(first, last + 1))
        elif part:
            chosen.add(int(part))
    if any(not 0 <= layer < layers for layer in chosen):
        raise ValueError(f"{RESIDENT_LAYERS_ENV}={value!r}: layers must lie in [0, {layers})")
    return tuple(sorted(chosen))


@dataclass(frozen=True)
class Qwen38ExpertResidencyPlan:
    """The residency map: flat MoE layer numbers (backbone 0..47) resident on device / offloaded to the CPU, and the
    numbers it was decided on (per device)."""

    resident: tuple[int, ...]
    offloaded: tuple[int, ...]
    source: str  # "budget" or "override:<value>"
    free_bytes_per_device: int
    workspace_bytes_per_device: int
    streaming_slot_bytes_per_device: int
    unallocated_state_bytes_per_device: int
    expert_budget_bytes_per_device: int
    expert_layer_bytes_per_device: int
    budget_layers: int  # what the budget alone admits
    trace_bytes_per_device: int = 0  # kept for the segmented decode traces (captured after the placement)
    mtp_layer: str = "none"  # U6: the MTP layer's MoE "resident" / "offloaded" / "none" (no MTP drafting)

    def summary(self) -> dict[str, Any]:
        data = asdict(self)
        data["resident_count"] = len(self.resident)
        data["offloaded_count"] = len(self.offloaded)
        return data


def dram_free_bytes_per_device(mesh_device) -> tuple[int, int, int]:
    """``(free bytes per device, banks, largest contiguous free bytes per bank)`` of the mesh's DRAM allocator."""

    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    banks = int(view.num_banks)
    return banks * int(view.total_bytes_free_per_bank), banks, int(view.largest_contiguous_bytes_free_per_bank)


def plan_residency(
    *,
    free_bytes_per_device: int,
    unallocated_state_bytes_per_device: int = 0,
    workspace_bytes_per_device: int | None = None,
    trace_bytes_per_device: int = 0,
    override: tuple[int, ...] | None = None,
    override_source: str | None = None,
    tp_size: int = TP_SIZE,
    layers: int = BACKBONE_MOE_LAYERS,
    mtp: bool = False,
    mtp_resident: bool | None = None,
) -> Qwen38ExpertResidencyPlan:
    """The lowest-numbered layers that fit ``free - state still to allocate - decode traces - workspace - 2 streaming
    slots``, or the override (refused when it does not fit the free DRAM less the workspace and the traces).

    ``mtp`` (U6): the MTP layer (flat 48) joins the map and takes the budget's first slot unless ``mtp_resident`` is
    False (default: ``QWEN38_RESIDENT_MTP_EXPERTS``, else resident); it is offloaded when not even one layer fits."""

    if workspace_bytes_per_device is None:
        workspace_bytes_per_device = workspace_bytes_from_env()
    layer_bytes = expert_layer_bytes_per_device(tp_size)
    slots = STREAMING_SLOTS * layer_bytes
    kept = unallocated_state_bytes_per_device + trace_bytes_per_device + workspace_bytes_per_device
    budget = max(0, free_bytes_per_device - kept - slots)
    budget_layers = min(layers + int(mtp), budget // layer_bytes)
    if mtp_resident is None:
        mtp_resident = mtp_resident_from_env()
    mtp_resident = bool(mtp and mtp_resident and budget_layers >= 1)
    if override is None:
        resident = tuple(range(min(layers, budget_layers - int(mtp_resident))))
        source = "budget"
    else:
        resident = tuple(override)
        source = f"override:{override_source}"
    mtp_part = (MTP_MOE_LAYER,) if mtp_resident else ()
    if override is not None:
        hard_limit = free_bytes_per_device - kept
        if (len(resident) + len(mtp_part)) * layer_bytes > hard_limit:
            raise RuntimeError(
                f"{RESIDENT_LAYERS_ENV}={override_source!r}: {len(resident)} resident layers need "
                f"{len(resident) * layer_bytes} B per device, {hard_limit} B are free beyond the workspace "
                f"({free_bytes_per_device} free, {unallocated_state_bytes_per_device} state to allocate, "
                f"{trace_bytes_per_device} decode traces, {workspace_bytes_per_device} workspace)"
                + (" with the MTP layer resident (QWEN38_RESIDENT_MTP_EXPERTS=0 offloads it)" if mtp_part else "")
            )
    offloaded = tuple(layer for layer in range(layers) if layer not in resident)
    return Qwen38ExpertResidencyPlan(
        resident=resident + mtp_part,
        offloaded=offloaded + ((MTP_MOE_LAYER,) if mtp and not mtp_resident else ()),
        source=source,
        free_bytes_per_device=free_bytes_per_device,
        workspace_bytes_per_device=workspace_bytes_per_device,
        streaming_slot_bytes_per_device=slots,
        unallocated_state_bytes_per_device=unallocated_state_bytes_per_device,
        trace_bytes_per_device=trace_bytes_per_device,
        expert_budget_bytes_per_device=budget,
        expert_layer_bytes_per_device=layer_bytes,
        budget_layers=budget_layers,
        mtp_layer="none" if not mtp else "resident" if mtp_resident else "offloaded",
    )


def mtp_resident_from_env() -> bool:
    """``QWEN38_RESIDENT_MTP_EXPERTS``: ``0`` offloads the MTP layer's MoE to the CPU; unset or ``1`` keeps it resident
    when the budget holds a layer."""

    value = os.environ.get(RESIDENT_MTP_ENV)
    if value is None or not value.strip():
        return True
    if value.strip() not in {"0", "1"}:
        raise ValueError(f"{RESIDENT_MTP_ENV} must be 0 or 1, got {value!r}")
    return value.strip() == "1"


def decode_traced_from_env() -> bool:
    """``QWEN38_HYBRID_DECODE``: ``traced`` (default) or ``eager``."""

    value = (os.environ.get(DECODE_ENV) or "traced").strip().lower()
    if value not in DECODE_MODES:
        raise ValueError(f"{DECODE_ENV} must be one of {DECODE_MODES}, got {value!r}")
    return value == "traced"


def decode_overlap_from_env() -> bool:
    """``QWEN38_HYBRID_DECODE_OVERLAP``: ``1`` (default) or ``0``."""

    value = (os.environ.get(DECODE_OVERLAP_ENV) or "1").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{DECODE_OVERLAP_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


# The streamed prefill's MTP rows of a slab in one pass of the MTP layer (the 128-row twin's whole-slab form,
# mtp_v2.Qwen38TTNNMTPChunkExtension.allocate_slab_layer_states, allocated by the chat chain beside the slab states):
# "1" (default) or "0" (the slab form's 128-row slices, U6's form).
MTP_WHOLE_SLAB_ENV = "QWEN38_MTP_WHOLE_SLAB"


def mtp_whole_slab_from_env() -> bool:
    value = os.environ.get(MTP_WHOLE_SLAB_ENV, "1").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{MTP_WHOLE_SLAB_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def chunk_traces_from_env() -> bool:
    """``QWEN38_HYBRID_CHUNK_TRACES``: ``1`` (default) or ``0``."""

    value = (os.environ.get(CHUNK_TRACES_ENV) or "1").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{CHUNK_TRACES_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def mtp_trace_reserve_bytes_per_device(
    tp_size: int = TP_SIZE, *, forms: tuple[str, ...] = (), sampled_head: bool = False
) -> int:
    """U6 (MTP): the traced MTP chain's extra trace DRAM per device for the verify ``forms`` captured (``fused`` always
    first; ``split`` with sampling; ``sampled`` with the device acceptance): the MTP layer's rows in the decode and chunk
    traces plus each form's bodies, plus (D39 ``sampled_head``, with ``split``) the split form's sampled-draft twins.
    0 without forms."""

    forms = tuple(forms)
    if not forms:
        return 0
    if forms[0] != "fused" or len(set(forms)) != len(forms) or any(form not in MTP_TRACE_FORMS for form in forms):
        raise ValueError(f"MTP verify forms must start with 'fused' and come from {MTP_TRACE_FORMS}, got {forms!r}")
    table = MTP_TRACE_RESERVE_BYTES_PER_DEVICE[tp_size]
    twins = table["sampled_head"] if sampled_head and "split" in forms else 0
    return table["rows"] + sum(table[form] for form in forms) + twins


def trace_reserve_bytes_per_device(
    tp_size: int = TP_SIZE,
    *,
    traced: bool | None = None,
    chunks: bool | None = None,
    mtp_forms: tuple[str, ...] = (),
    mtp_sampled_head: bool = False,
) -> int:
    """DRAM per device the segmented traces take after the placement (trace buffers, the readbacks, the retained HEAD
    handoffs): ``QWEN38_HYBRID_TRACE_RESERVE_MIB`` when set, else the measured composed-chain size at this TP (fused
    kernels only shrink it) of the decode traces and, with ``chunks`` (default: ``QWEN38_HYBRID_CHUNK_TRACES``), the
    32- / 128-row chunk traces, plus with ``mtp_forms`` (U6: ``--mtp k``) the MTP pass loop's bodies
    (:func:`mtp_trace_reserve_bytes_per_device`); 0 for the eager decode."""

    if traced is None:
        traced = decode_traced_from_env()
    if not traced:
        return 0
    value = os.environ.get(TRACE_RESERVE_ENV)
    if value is not None and value.strip():
        mib = float(value)
        if mib < 0:
            raise ValueError(f"{TRACE_RESERVE_ENV} must be non-negative, got {value!r}")
        return int(mib * (1 << 20))
    if chunks is None:
        chunks = chunk_traces_from_env()
    chunk_bytes = CHUNK_TRACE_RESERVE_BYTES_PER_DEVICE[tp_size] if chunks else 0
    mtp_bytes = mtp_trace_reserve_bytes_per_device(tp_size, forms=mtp_forms, sampled_head=mtp_sampled_head)
    return DECODE_TRACE_RESERVE_BYTES_PER_DEVICE[tp_size] + chunk_bytes + mtp_bytes


def workspace_bytes_from_env(default: int | None = None) -> int:
    """``QWEN38_HYBRID_WORKSPACE_GIB`` when set, else ``default`` (else the 2 GiB decode / chunk default)."""

    value = os.environ.get(WORKSPACE_ENV)
    if value is None or not value.strip():
        return DEFAULT_WORKSPACE_BYTES_PER_DEVICE if default is None else int(default)
    gib = float(value)
    if gib < 0:
        raise ValueError(f"{WORKSPACE_ENV} must be non-negative, got {value!r}")
    return int(gib * (1 << 30))


@dataclass
class Qwen38HybridCPUCounters:
    """What the offloaded layers cost on the host: CPU routed calls and their wall time."""

    calls: int = 0
    rows: int = 0
    ns: int = 0
    per_layer_ns: dict[int, int] = field(default_factory=dict)

    def reset(self) -> None:
        self.calls = self.rows = self.ns = 0
        self.per_layer_ns.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"calls": self.calls, "rows": self.rows, "ms": self.ns / 1e6}


class Qwen38HybridRoutedCPU:
    """The host-routed callable (``routed(layer, hidden, indices, scores) -> [R, 2560] fp32``): ``Qwen38CpuMoE`` in
    blocks of at most ``CPU_MAX_ROWS`` = 128 rows (the 128-row chunk is one call), timed."""

    def __init__(self, cpu) -> None:
        self.cpu = cpu
        self.counters = Qwen38HybridCPUCounters()

    def __call__(self, layer: int, hidden, indices, scores, out=None) -> torch.Tensor:
        started = time.perf_counter_ns()
        rows = int(hidden.shape[0])
        if rows <= CPU_MAX_ROWS:
            result = self.cpu.routed(layer, hidden, indices, scores, out=out)
        else:
            result = torch.empty((rows, hidden.shape[1]), dtype=torch.float32) if out is None else out
            for start in range(0, rows, CPU_MAX_ROWS):
                stop = min(rows, start + CPU_MAX_ROWS)
                self.cpu.routed(
                    layer,
                    hidden[start:stop],
                    indices[start:stop],
                    scores[start:stop],
                    out=result[start:stop],
                )
        elapsed = time.perf_counter_ns() - started
        counters = self.counters
        counters.calls += 1
        counters.rows += rows
        counters.ns += elapsed
        counters.per_layer_ns[layer] = counters.per_layer_ns.get(layer, 0) + elapsed
        return result

    def packed(self, layer: int, bits, rows: int, out, during=None) -> torch.Tensor:
        """The routed sum straight from a host-routed readback (``Qwen38CpuMoE.routed_packed``: no unpack; bitwise the
        same as ``self(layer, *unpack_host_routed_readback(bits, rows), out=out)``), timed like a call. ``during``: see
        ``Qwen38CpuMoE.routed_packed`` (called at most once while the workers compute)."""

        started = time.perf_counter_ns()
        result = self.cpu.routed_packed(layer, bits, out) if during is None else self.cpu.routed_packed(
            layer, bits, out, during=during
        )
        elapsed = time.perf_counter_ns() - started
        counters = self.counters
        counters.calls += 1
        counters.rows += rows
        counters.ns += elapsed
        counters.per_layer_ns[layer] = counters.per_layer_ns.get(layer, 0) + elapsed
        return result


def packed_host_routed(routed, layer: int, bits, rows: int, out, during=None):
    """The routed sum of a host-routed readback ``bits`` through ``routed``: its ``packed(layer, bits, rows, out)`` when
    it has one (the CPU MoE's no-unpack path), else ``routed(layer, *unpack_host_routed_readback(bits, rows), out=out)``
    (a wrapper or a torch fallback). Both give the same bits. ``during`` (D13) is passed on to ``packed`` (called at
    most once while the CPU MoE computes); the unpack path does not call it."""

    packed = getattr(routed, "packed", None)
    if packed is not None:
        return packed(layer, bits, rows, out) if during is None else packed(layer, bits, rows, out, during=during)
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import unpack_host_routed_readback

    hidden, indices, scores = unpack_host_routed_readback(bits, rows)
    return routed(layer, hidden, indices, scores, out=out)


def readback_expert_ids(bits, rows: int) -> torch.Tensor:
    """The ``[rows, 10]`` expert ids of a host-routed readback (as ``unpack_host_routed_readback`` returns them)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import HIDDEN_SIZE, TOP_K

    return bits.reshape(rows, -1)[:, HIDDEN_SIZE + TOP_K : HIDDEN_SIZE + 2 * TOP_K].to(torch.int64) & 0xFFFF


class Qwen38HybridHostRouted:
    """The offloaded layers' host-routed callable (``Qwen38HostRoutedExperts.routed``): ``owner.routed`` (the CPU MoE,
    or whatever a tool wrapped it in) looked up per call, plus ``packed`` (the segment replayer's no-unpack cut)."""

    def __init__(self, owner: "Qwen38HybridExperts") -> None:
        self.owner = owner

    def __call__(self, layer: int, hidden, indices, scores, out=None):
        cache = self.owner.expert_cache
        if cache is not None and int(indices.shape[0]) <= EXPERT_CACHE_OBSERVE_ROWS:
            cache.observe(layer, indices.numpy() if hasattr(indices, "numpy") else indices)
        result = self.owner._routed(layer, hidden, indices, scores, out=out)
        if cache is not None:
            cache.routed_done(layer)  # after the CPU kernel: the early decision's staging must not contend with it
        return result

    def packed(self, layer: int, bits, rows: int, out, during=None) -> torch.Tensor:
        routed = self.owner.routed
        if routed is None:
            raise RuntimeError(f"MoE layer {layer} is offloaded but no CPU MoE is mapped")
        cache = self.owner.expert_cache
        observe = cache is not None and rows <= EXPERT_CACHE_OBSERVE_ROWS
        defer = getattr(self.owner, "_defer", None)
        if observe and defer is not None:
            # D43: the observation and routed_done are bookkeeping nothing on the device waits for: the replayer runs
            # them once the next segment is enqueued (``Qwen38SegmentReplayer.defer``), not on the cut's critical path
            result = packed_host_routed(routed, layer, bits, rows, out, during=during)
            if defer(lambda: self._observe_done(cache, layer, bits, rows)):
                return result
            self._observe_done(cache, layer, bits, rows)
            return result
        if observe:
            # M5 C2: the pass's routed ids (original ids: the readback precedes the device's remap) feed the policy
            cache.observe(layer, readback_expert_ids(bits, rows).numpy())
        result = packed_host_routed(routed, layer, bits, rows, out, during=during)
        if cache is not None:
            cache.routed_done(layer)  # after the CPU kernel: the early decision's staging must not contend with it
        return result

    @staticmethod
    def _observe_done(cache, layer: int, bits, rows: int) -> None:
        cache.observe(layer, readback_expert_ids(bits, rows).numpy())
        cache.routed_done(layer)


class Qwen38HybridExperts:
    """The TP1 / TP2 routed-expert owner: the BF4 group cache, the resident group slots of the layers the residency map
    keeps on device, and one shared ``Qwen38CpuMoE`` for the offloaded layers.

    Construct it as the builder's ``expert_backend`` (:func:`hybrid_expert_backend`); it is placed once with
    :meth:`place` (the builder does it after the dense build, or the chat chain after its states are allocated, on the
    measured free DRAM)."""

    expert_cache = None  # M5 C2 dynamic cache (set by place(); the class default covers owners built without it)

    def __init__(self, cache: Qwen38BF4GroupCache, mesh_device, mesh_contract: Qwen38MeshContract) -> None:
        if TP_SIZE == 4:
            raise RuntimeError("the hybrid expert residency serves TP1 / TP2; TP4 keeps its EP4 BF4 cache")
        self.cache = cache
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.plan: Qwen38ExpertResidencyPlan | None = None
        self.cpu = None
        self.routed: Qwen38HybridRoutedCPU | None = None
        self.resident_set = Qwen38BF4GroupResidentSet(
            cache, mesh_device, mesh_contract, routed=Qwen38HybridHostRouted(self)
        )
        self.place_seconds: float | None = None
        self.closed = False
        self._probe_slots = None
        # The segmented trace capture in progress (``segmented``): offloaded layers then cut the capture at their
        # host-routed readback instead of reading the host.
        self._recorder = None
        # U6: the MTP layer's MoE (flat 48) joins the residency map (require_mtp_layer, before the placement)
        self.serve_mtp = False
        # M5 C1: the expert cache prototype's slots ({flat layer: Qwen38ExpertCacheSlot})
        self.caches: dict[int, Qwen38ExpertCacheSlot] = {}
        # M5 C2: the dynamic expert cache (``QWEN38_EXPERT_CACHE``; None: off)
        self.expert_cache = None
        # D43: the replayer's ``defer`` (attach_replayer; None: the cut's bookkeeping runs inline)
        self._defer = None
        # M5 C4: why a requested cache is off for this launch (``QWEN38_EXPERT_CACHE_FALLBACK``; None: not requested,
        # or on)
        self.expert_cache_fallback: str | None = None

    def _routed(self, layer: int, hidden, indices, scores, out=None):
        if self.routed is None:
            raise RuntimeError(f"MoE layer {layer} is offloaded but no CPU MoE is mapped")
        return self.routed(layer, hidden, indices, scores, out=out)

    # -- the residency ------------------------------------------------------------------------

    @property
    def placed(self) -> bool:
        return self.plan is not None

    @property
    def resident_layers(self) -> tuple[tuple[str, int], ...]:
        return self.resident_set.resident_layers

    def require_mtp_layer(self) -> None:
        """U6: serve the MTP layer's MoE (``layer(0, namespace="mtp")``, flat 48) too: it joins the residency map at the
        placement (first resident slot, or the CPU). Call before :meth:`place` (the chat chain defers the placement)."""

        if self.plan is not None and self.plan.mtp_layer == "none":
            raise RuntimeError(
                "the hybrid experts were placed without the MTP layer: build the MTP components before the placement "
                "(builder.defer_expert_placement)"
            )
        self.cache.verify_layer("mtp", 0)
        self.serve_mtp = True

    def place(self, plan: Qwen38ExpertResidencyPlan, *, cpu_threads: int | None = None) -> Qwen38ExpertResidencyPlan:
        """Upload the resident layers' groups and map the offloaded layers into the CPU kernel (once)."""

        if self.plan is not None:
            raise RuntimeError("the hybrid experts are already placed")
        if (plan.mtp_layer != "none") != self.serve_mtp:
            raise RuntimeError(f"residency plan MTP layer {plan.mtp_layer!r} vs serve_mtp={self.serve_mtp}")
        started = time.monotonic()
        for layer in plan.resident + plan.offloaded:
            self.cache.verify_layer(*moe_layer_key(layer))
        self.resident_set.preload(moe_layer_key(layer) for layer in plan.resident)
        for layer in plan.resident:
            # never uploaded again: drop the mmapped host tensors (and their pins); the offloaded layers keep none here
            self.cache.release_host(*moe_layer_key(layer))
        if plan.offloaded:
            from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE

            if cpu_threads is None and os.environ.get(CPU_THREADS_ENV):
                cpu_threads = int(os.environ[CPU_THREADS_ENV])
            self.cpu = Qwen38CpuMoE(self.cache.root, layers=plan.offloaded, threads=cpu_threads)
            self.routed = Qwen38HybridRoutedCPU(self.cpu)
        wanted = expert_cache_from_env()
        if wanted:
            self._place_expert_caches(plan, wanted)
        dynamic = expert_cache_config_from_env()
        # M5 C4: the launcher's fallback (an unsupported launch: the cache is off, the reason kept), or the chain's
        # own check of what it knows (the TP) when the launcher let the cache through
        self.expert_cache_fallback = os.environ.get(EXPERT_CACHE_FALLBACK_ENV) or None
        if dynamic is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn.expert_cache import launch_support

            why = launch_support(int(self.mesh_device.shape[1]))
            if why is not None:
                from loguru import logger

                logger.warning(f"qwen38: {why}")
                self.expert_cache_fallback, dynamic = why, None
        if dynamic is not None:
            if wanted:
                raise RuntimeError(f"{EXPERT_CACHE_ENV} (the C1 prototype) and the dynamic cache are exclusive")
            self._place_dynamic_cache(plan, dynamic)
        self.plan = plan
        self.place_seconds = time.monotonic() - started
        return plan

    def _place_expert_caches(self, plan, wanted: dict[int, int]) -> None:
        """M5 C1: upload each cached layer's hot experts into one weight slot per card and mask them in the CPU MoE."""

        path = os.environ.get(EXPERT_CACHE_SETS_ENV)
        if not path:
            raise RuntimeError(f"{EXPERT_CACHE_ENV} needs {EXPERT_CACHE_SETS_ENV} (the hot-set ranking JSON)")
        tp_size = int(self.mesh_device.shape[1])
        for layer, width in sorted(wanted.items()):
            if layer not in plan.offloaded:
                raise RuntimeError(
                    f"{EXPERT_CACHE_ENV}: layer {layer} is resident in this plan; offload it "
                    f"({RESIDENT_LAYERS_ENV}) to give it a cache"
                )
            cached = expert_cache_hot_sets(path, layer, width, tp_size)
            self.caches[layer] = build_expert_cache_slot(
                self.mesh_device, self.mesh_contract, self.cache, layer, cached, width
            )
            self.cpu.set_layer_mask(layer, cached)

    def _place_dynamic_cache(self, plan, config) -> None:
        """M5 C2: the dynamic cache on the offloaded backbone layers (or the configured ones, all offloaded)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.expert_cache import Qwen38ExpertCache

        offloaded = [l for l in plan.offloaded if l < BACKBONE_MOE_LAYERS]
        layers = offloaded if config.layers is None else list(config.layers)
        resident = [l for l in layers if l not in offloaded]
        if resident:
            raise RuntimeError(f"expert cache layers {resident} are resident in this plan")
        if not layers:
            return
        if self.cpu is None:
            raise RuntimeError("the expert cache needs the CPU MoE of the offloaded layers")
        self.expert_cache = Qwen38ExpertCache(
            self.mesh_device, self.mesh_contract, self.cache, self.cpu, layers, config
        )

    def attach_replayer(self, replayer) -> None:
        """M5 C2: the cache's pass boundary runs before each decode pass ``replayer`` replays; M5 C6: its pass tail when
        a driver calls ``replayer.pass_tail()``."""

        if self.expert_cache is not None and self.expert_cache.boundary not in replayer.pass_hooks:
            replayer.pass_hooks.append(self.expert_cache.boundary)
        # D43: the cuts' cache bookkeeping runs after the next segment's enqueue (QWEN38_HOST_CUT_DEFER, default on)
        # (0: None, so the cut runs exactly the pre-D43 order: observe, kernel, routed_done)
        self._defer = getattr(replayer, "defer", None) if getattr(replayer, "defer_bookkeeping", False) else None
        tail_hooks = getattr(replayer, "tail_hooks", None)
        if self.expert_cache is not None and tail_hooks is not None and self.expert_cache.pass_tail not in tail_hooks:
            # M5 C6: the pass tail's staging write goes on the replayer's read queue (None: one queue, the boundary
            # writes on queue 0 as before)
            tail_cq = getattr(replayer, "read_cq_id", None)
            self.expert_cache.tail_cq = None if tail_cq is None or tail_cq == getattr(replayer, "cq_id", 0) else tail_cq
            tail_hooks.append(self.expert_cache.pass_tail)

    def place_from_budget(
        self,
        *,
        unallocated_state_bytes_per_device: int = 0,
        workspace_bytes_per_device: int | None = None,
        trace_bytes_per_device: int = 0,
    ) -> Qwen38ExpertResidencyPlan:
        """Plan on the live allocator (or the ``QWEN38_RESIDENT_EXPERT_LAYERS`` override) and place."""

        override_text = os.environ.get(RESIDENT_LAYERS_ENV)
        free, _banks, _contiguous = dram_free_bytes_per_device(self.mesh_device)
        plan = plan_residency(
            free_bytes_per_device=free,
            unallocated_state_bytes_per_device=unallocated_state_bytes_per_device,
            workspace_bytes_per_device=workspace_bytes_per_device,
            trace_bytes_per_device=trace_bytes_per_device,
            override=parse_resident_override(override_text),
            override_source=override_text,
            mtp=self.serve_mtp,
        )
        return self.place(plan)

    def summary(self) -> dict[str, Any]:
        if self.plan is None:
            return {"placed": False}
        free, banks, contiguous = dram_free_bytes_per_device(self.mesh_device)
        return {
            "placed": True,
            "tp": TP_SIZE,
            **self.plan.summary(),
            "free_bytes_per_device_after_place": free,
            "largest_contiguous_bytes_per_bank_after_place": contiguous,
            "place_seconds": None if self.place_seconds is None else round(self.place_seconds, 2),
            "cpu_threads": None if self.cpu is None else self.cpu.threads,
            "expert_cache": {str(layer): slot.experts for layer, slot in sorted(getattr(self, "caches", {}).items())},
            "dynamic_expert_cache": None if self.expert_cache is None else self.expert_cache.summary(),
            "dynamic_expert_cache_fallback": getattr(self, "expert_cache_fallback", None),
            "cache_root": str(self.cache.root),
        }

    # -- the streamer contract ----------------------------------------------------------------

    @contextmanager
    def probe_before_placement(self):
        """Serve :meth:`layer` before the placement with one set of uninitialized group slots (the slab states'
        one-call admission probes ``moe_compute`` under a NO_DISPATCH capture with real tensors of the slot spec; the
        slab states are allocated before the placement so the residency budget sees them). Released on exit."""

        slots = allocate_expert_slots(self.mesh_device, self.mesh_contract, experts=self.resident_set.experts)
        self._probe_slots = slots
        try:
            yield
        finally:
            self._probe_slots = None
            for tensor in slots[0] + slots[1]:
                ttnn.deallocate(tensor)

    @contextmanager
    def layer(self, layer_index: int, *, namespace: str = "backbone"):
        if self.plan is None:
            if self._probe_slots is not None:
                yield self._probe_slots
                return
            raise RuntimeError("the hybrid experts are not placed yet (Qwen38HybridExperts.place)")
        if namespace != "backbone" and not (namespace == "mtp" and self.serve_mtp):
            raise RuntimeError(
                f"the hybrid model serves the backbone MoE layers (and the MTP layer when drafting), got {namespace!r}"
            )
        offloaded = moe_layer_number(namespace, layer_index) in self.plan.offloaded
        if self.cpu is not None and offloaded and self._recorder is None:
            self.cpu.wake()  # the workers spin again while the device runs up to this layer's readback
        with self.resident_set.layer(layer_index, namespace=namespace) as packed:
            slot = getattr(self, "caches", {}).get(moe_layer_number(namespace, layer_index))
            if slot is None and self.expert_cache is not None:
                slot = self.expert_cache.slot(moe_layer_number(namespace, layer_index))
            if slot is not None and isinstance(packed[0], Qwen38HostRoutedExperts):
                packed = (replace(packed[0], cache=slot), packed[1])
            if self._recorder is not None and isinstance(packed[0], Qwen38HostRoutedExperts):
                # a segmented capture: the layer's host-routed MoE ends the segment at its readback
                recorder = self._recorder
                packed = (
                    replace(
                        packed[0],
                        cut=recorder.host_routed_cut,
                        resume=recorder.host_routed_resume,
                        release_before_resume=bool(getattr(recorder, "release_before_resume", False)),
                    ),
                    packed[1],
                )
            yield packed

    @contextmanager
    def segmented(self, recorder):
        """While a segmented trace is captured (``segments.Qwen38SegmentRecorder``): the offloaded layers' host-routed
        MoE cuts the capture at its readback (``Qwen38HostRoutedExperts.cut``) instead of reading the host."""

        if self._recorder is not None:
            raise RuntimeError("a segmented capture is already recording through the hybrid experts")
        self._recorder = recorder
        try:
            yield recorder
        finally:
            self._recorder = None

    def wake(self) -> None:
        """Restart the CPU workers' spin ahead of a routed call (a segmented replay enqueued up to a readback)."""

        if self.cpu is not None:
            self.cpu.wake()

    def close(self) -> None:
        if self.closed:
            return
        for slot in getattr(self, "caches", {}).values():
            for tensor in (slot.w0_w1, slot.w2, slot.mapping, slot.owner):
                ttnn.deallocate(tensor)
        getattr(self, "caches", {}).clear()
        if getattr(self, "expert_cache", None) is not None:
            from loguru import logger

            logger.info(f"expert cache summary: {self.expert_cache.summary()}")
            self.expert_cache.close()
            self.expert_cache = None
        self.resident_set.close()
        if self.cpu is not None:
            self.cpu.close()
            self.cpu = None
        self.closed = True


def hybrid_group_cache(builder) -> Qwen38BF4GroupCache:
    """The BF4 expert cache next to the builder's routed-BF4 root in this topology's layout (U16): the pair cache
    ``<cache root>/caches/bf4-pairs/<key>`` for 256-expert calls (the TP1 / TP2 default), the group cache
    ``.../bf4-groups/<key>`` with ``QWEN38_MOE_EXPERTS_PER_CALL=128``."""

    return routed_expert_cache(builder.cache_roots.routed_bf4.parent, TP_SIZE, live_ring_size(builder.mesh_device))


def hybrid_expert_backend(builder) -> tuple[None, Qwen38HybridExperts]:
    """``Qwen38TTNNBuilder(expert_backend=hybrid_expert_backend)`` at TP1 / TP2: no builder BF4 cache, the hybrid
    owner as the expert streamer (placed after the dense build)."""

    cache = hybrid_group_cache(builder)
    missing = [layer for layer in range(BACKBONE_MOE_LAYERS) if cache.record("backbone", layer) is None]
    if missing:
        raise RuntimeError(
            f"the BF4 {cache.layout} cache {cache.root} lacks backbone layers {missing}: build it host-side with "
            f"`python -m models.demos.blackhole.qwen38_flash_next.tools.bf4_group_cache convert --all "
            f"--layout {cache.layout}`"
        )
    return None, Qwen38HybridExperts(cache, builder.mesh_device, builder.mesh_contract)


def streamer_mesh_contract(streamer) -> Qwen38MeshContract:
    """The mesh contract an expert streamer serves: its own (hybrid, group sets) or its EP4 cache's."""

    contract = getattr(streamer, "mesh_contract", None)
    return contract if contract is not None else streamer.cache.mesh_contract


__all__ = [
    "MTP_MOE_LAYER",
    "RESIDENT_MTP_ENV",
    "mtp_resident_from_env",
    "mtp_trace_reserve_bytes_per_device",
    "DECODE_ENV",
    "CHUNK_TRACE_RESERVE_BYTES_PER_DEVICE",
    "MTP_TRACE_FORMS",
    "MTP_TRACE_RESERVE_BYTES_PER_DEVICE",
    "DECODE_TRACE_RESERVE_BYTES_PER_DEVICE",
    "DEFAULT_WORKSPACE_BYTES_PER_DEVICE",
    "TRACE_RESERVE_ENV",
    "SLAB_WORKSPACE_BYTES_PER_DEVICE",
    "EXPERT_GROUP_BYTES",
    "RESIDENT_LAYERS_ENV",
    "STREAMING_SLOTS",
    "WORKSPACE_ENV",
    "Qwen38ExpertResidencyPlan",
    "Qwen38HybridExperts",
    "Qwen38HybridRoutedCPU",
    "chunk_traces_from_env",
    "decode_overlap_from_env",
    "decode_traced_from_env",
    "dram_free_bytes_per_device",
    "expert_layer_bytes_per_device",
    "hybrid_expert_backend",
    "hybrid_group_cache",
    "parse_resident_override",
    "plan_residency",
    "streamer_mesh_contract",
    "trace_reserve_bytes_per_device",
]


def build_expert_cache_slot(mesh_device, mesh_contract, cache, layer: int, cached, width: int):
    """M5 C1: one weight slot per card holding ``cached`` experts of flat MoE layer ``layer`` (each card the cached
    experts of its own home half, in id order, the rest of the slot zero), uploaded from the pair cache, and the
    mapping that marks only those experts local."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        _host_tensor_bytes,
        _readonly_bytes,
        _stamp_expert_sharded,
        expert_byte_runs,
        expert_run_bytes,
        expert_slot_shapes,
        expert_weight_memory_configs,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import replicate_tensor_2d_mesh_mapper

    tp_size = int(mesh_device.shape[1])
    ring = live_ring_size(mesh_device)
    runs = expert_run_bytes(ring_size=ring)
    namespace, index = moe_layer_key(layer)
    record = cache.verify_layer(namespace, index)
    shapes = expert_slot_shapes(ring_size=ring, experts=width)
    configs = expert_weight_memory_configs(mesh_device, width)
    per_device = 512 // tp_size
    if any(sum(1 for e in cached if e // per_device == d) > width for d in range(tp_size)):
        raise ValueError(f"layer {layer}: more cached experts on one card than the slot width {width}")
    tensors = {}
    for name, config in (("w0_w1", configs.w0_w1), ("w2", configs.w2)):
        source = _readonly_bytes(cache._mmap(namespace, index, name))
        offset = int(record.files[name]["data_offset"])
        run = runs[name]
        hosts = []
        for device in range(tp_size):
            experts = [e for e in cached if e // per_device == device]
            host = ttnn.from_torch(
                torch.zeros(shapes[name], dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT
            )
            target = _host_tensor_bytes(host)
            if target.numel() != ring * width * run:
                raise RuntimeError(f"cache slot host tensor is {target.numel()} bytes, expected {ring * width * run}")
            for local, expert in enumerate(experts):
                spans = expert_byte_runs(
                    expert, ring_size=ring, data_offset=offset, name=name, shard_experts=cache.shard_experts
                )
                for bank, (start, size) in enumerate(spans):
                    at = (bank * width + local) * run
                    target[at : at + size] = source[start : start + size]
            hosts.append(host)
        device_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh_device, config
        )
        _stamp_expert_sharded(device_tensor, mesh_device)
        ttnn.copy_host_to_device_tensor(ttnn.from_host_shards(hosts, ttnn.MeshShape(1, tp_size)), device_tensor)
        _stamp_expert_sharded(device_tensor, mesh_device)
        mesh_contract.validate_tensor(device_tensor, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
        tensors[name] = device_tensor
    mapping = ttnn.from_torch(
        expert_cache_mapping(cached, tp_size),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.uint16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import expert_cache_owner_rows

    owner = ttnn.from_torch(
        expert_cache_owner_rows(cached, tp_size),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.uint16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
    )
    mesh_contract.validate_tensor(owner, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=0)
    return Qwen38ExpertCacheSlot(
        layer=layer,
        experts=width,
        w0_w1=tensors["w0_w1"],
        w2=tensors["w2"],
        mapping=mapping,
        cached=tuple(cached),
        owner=owner,
    )
