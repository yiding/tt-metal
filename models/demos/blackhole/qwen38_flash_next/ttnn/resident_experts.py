# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""All-resident routed experts for a model at other than the reference dims (TP2).

Every routed expert of every MoE layer (the backbone layers and the MTP layer) lives in DRAM in the model's expert
cache dtype (``model_experts``: bf4 default, bf8 by option). There is no CPU MoE, no hybrid offload, no expert cache
and no streamed-prefill slot set: each of those is refused loudly when its switch asks for it (:func:`refuse_offload`).
The layer-major prefill (``ttnn/streamed_prefill.py``: slabs, row groups) runs on
:class:`Qwen38ResidentPrefillStreamer`, which streams nothing: every layer is resident.

:func:`card_budget` is the per-card DRAM plan (the q4a3b scoping note's section 5 terms; the expert term is the
packed bytes this module allocates, which include the ``moe_compute`` packer's K padding), and
:func:`plan_all_resident` the placement check on the live allocator: it refuses when the free DRAM less the context
state still to allocate, the traces and the workspace cannot hold every layer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.manifests import UnsupportedModelDims
from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid, model_experts
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

RESIDENT_TP_SIZES = (2,)
GB = 1e9

# ---------------------------------------------------------------- the switches this residency refuses


def _expert_cache_requested(environ) -> str | None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache

    text = (environ.get(expert_cache.CACHE_ENV) or "").strip().lower()
    return None if not text or text in ("0", "off", "none") else f"{expert_cache.CACHE_ENV}={text}"


def offload_requests(environ=None) -> tuple[str, ...]:
    """The set switches that ask for an offloaded, cached or streamed expert form (empty: none)."""

    environ = os.environ if environ is None else environ
    found = []
    layers = (environ.get(hybrid.RESIDENT_LAYERS_ENV) or "").strip().lower()
    if layers and layers != "all":
        found.append(f"{hybrid.RESIDENT_LAYERS_ENV}={layers}")
    if (environ.get(hybrid.RESIDENT_MTP_ENV) or "").strip() == "0":
        found.append(f"{hybrid.RESIDENT_MTP_ENV}=0")
    proto = (environ.get(hybrid.EXPERT_CACHE_ENV) or "").strip().lower()
    if proto and proto not in ("0", "off", "none"):
        found.append(f"{hybrid.EXPERT_CACHE_ENV}={proto}")
    cache = _expert_cache_requested(environ)
    if cache is not None:
        found.append(cache)
    return tuple(found)


def refuse_offload(environ=None) -> None:
    requests = offload_requests(environ)
    if requests:
        raise RuntimeError(
            f"{DIMS.manifest.display_name} serves every routed expert resident on device: no CPU MoE, expert cache or "
            f"streamed expert slots; unset {', '.join(requests)}"
        )


# ---------------------------------------------------------------- the per-card budget (scoping note section 5)

CARD_CAPACITY_BYTES = 8 * 4_272_341_376  # 34.18 GB: 8 banks free after open (p150)
NON_EXPERT_BYTES = int(3.2 * GB)  # dense + LM heads + embedding + vision tower (upper estimate 4.4 GB)
NON_EXPERT_BYTES_HIGH = int(4.4 * GB)
FIXED_BYTES = int(1.9 * GB)  # CCL / fabric buffers, persistent activations, chunk states, sampler, MTP buffers
TRACE_BYTES = {1: int(0.6 * GB), 2: int(0.9 * GB), 4: int(1.5 * GB)}  # by concurrent sequences (B=4 estimated)
WORKSPACE_BYTES = 4 << 30  # the slab-prefill workspace (hybrid.SLAB_WORKSPACE_BYTES_PER_DEVICE)
DECODE_WORKSPACE_BYTES = 2 << 30
SPARE_BYTES = int(0.5 * GB)  # "fits": at least this much left
QSA_LAYERS = sum(1 for kind in DIMS.text.layer_types if kind == "full_attention") + DIMS.mtp_layers
GDN_LAYERS = sum(1 for kind in DIMS.text.layer_types if kind == "linear_attention")
# per token per layer per card: one KV head's K and V rows (bf16 1,024 B / bf8 544 B) + 64 B of index rows
KV_BYTES_PER_TOKEN_LAYER = {"bf16": 1024 + 64, "bf8": 544 + 64}
# per sequence: value heads per card x 128 x 128 fp32 state + the conv history (32 KB) per GDN layer
GDN_STATE_BYTES = GDN_LAYERS * (
    DIMS.text.gdn_value_heads // 2 * DIMS.text.gdn_key_head_dim * DIMS.text.gdn_value_head_dim * 4 + (32 << 10)
)


def moe_layers() -> int:
    return len(model_experts.MOE_LAYER_KEYS)


def expert_layer_bytes_per_card(expert_dtype, *, tp_size: int = 2, ring_size: int = 8) -> int:
    """One MoE layer's packed weight slots on one card."""

    return model_experts.slots_per_device(tp_size) * model_experts.group_bytes_per_device(
        expert_dtype, ring_size=ring_size
    )


def expert_bytes_per_card(expert_dtype, *, tp_size: int = 2, ring_size: int = 8) -> int:
    return moe_layers() * expert_layer_bytes_per_card(expert_dtype, tp_size=tp_size, ring_size=ring_size)


def sequence_bytes(context: int, *, kv: str = "bf16") -> int:
    return context * QSA_LAYERS * KV_BYTES_PER_TOKEN_LAYER[kv] + GDN_STATE_BYTES


@dataclass(frozen=True)
class CardBudget:
    expert_dtype: str
    kv: str
    context: int
    seqs: int
    workspace_bytes: int
    experts: int
    non_expert: int
    fixed: int
    traces: int
    sequences: int

    @property
    def total(self) -> int:
        return self.experts + self.non_expert + self.fixed + self.traces + self.workspace_bytes + self.sequences

    @property
    def spare(self) -> int:
        return CARD_CAPACITY_BYTES - self.total

    @property
    def fits(self) -> bool:
        return self.spare >= SPARE_BYTES

    def summary(self) -> dict[str, Any]:
        return {
            "expert_dtype": self.expert_dtype,
            "kv": self.kv,
            "context": self.context,
            "seqs": self.seqs,
            **{
                f"{name}_gb": round(getattr(self, name) / GB, 2)
                for name in (
                    "experts",
                    "non_expert",
                    "fixed",
                    "traces",
                    "workspace_bytes",
                    "sequences",
                    "total",
                    "spare",
                )
            },
            "fits": self.fits,
        }


def card_budget(
    expert_dtype: str,
    context: int,
    seqs: int,
    *,
    kv: str = "bf16",
    workspace_bytes: int = WORKSPACE_BYTES,
    non_expert_bytes: int = NON_EXPERT_BYTES,
    ring_size: int = 8,
) -> CardBudget:
    """One TP2 card's DRAM at ``seqs`` concurrent sequences of ``context`` tokens."""

    if seqs not in TRACE_BYTES:
        raise ValueError(f"seqs must be one of {sorted(TRACE_BYTES)}, got {seqs}")
    return CardBudget(
        expert_dtype=expert_dtype,
        kv=kv,
        context=context,
        seqs=seqs,
        workspace_bytes=workspace_bytes,
        experts=expert_bytes_per_card(model_experts.EXPERT_DTYPES[expert_dtype], ring_size=ring_size),
        non_expert=non_expert_bytes,
        fixed=FIXED_BYTES,
        traces=TRACE_BYTES[seqs],
        sequences=seqs * sequence_bytes(context, kv=kv),
    )


def max_context(expert_dtype: str, seqs: int, *, kv: str = "bf16", step: int = 1024, **kwargs) -> int:
    """The longest context (a multiple of ``step``) at which ``seqs`` sequences fit (0: none)."""

    low, high = 0, 1 << 22
    while high - low > step:
        middle = (low + high) // 2 // step * step
        if middle <= low:
            break
        if card_budget(expert_dtype, middle, seqs, kv=kv, **kwargs).fits:
            low = middle
        else:
            high = middle
    return low


# ---------------------------------------------------------------- the placement


def plan_all_resident(
    *,
    free_bytes_per_device: int,
    layer_bytes_per_device: int,
    unallocated_state_bytes_per_device: int = 0,
    workspace_bytes_per_device: int | None = None,
    trace_bytes_per_device: int = 0,
    mtp: bool = False,
) -> hybrid.Qwen38ExpertResidencyPlan:
    """Every backbone layer (and the MTP layer with ``mtp``) resident, or a refusal naming the shortfall."""

    if workspace_bytes_per_device is None:
        workspace_bytes_per_device = hybrid.workspace_bytes_from_env()
    layers = DIMS.layers
    count = layers + int(mtp)
    kept = unallocated_state_bytes_per_device + trace_bytes_per_device + workspace_bytes_per_device
    need = count * layer_bytes_per_device
    budget = free_bytes_per_device - kept
    if need > budget:
        raise RuntimeError(
            f"{DIMS.manifest.display_name} keeps all {count} MoE layers resident: they need {need} B per card, "
            f"{budget} B are free beyond {unallocated_state_bytes_per_device} B of context state, "
            f"{trace_bytes_per_device} B of traces and {workspace_bytes_per_device} B of workspace "
            f"({free_bytes_per_device} B free); shorten the context or the sequences, or use the bf4 experts"
        )
    return hybrid.Qwen38ExpertResidencyPlan(
        resident=tuple(range(count)),
        offloaded=(),
        source="all-resident",
        free_bytes_per_device=free_bytes_per_device,
        workspace_bytes_per_device=workspace_bytes_per_device,
        streaming_slot_bytes_per_device=0,
        unallocated_state_bytes_per_device=unallocated_state_bytes_per_device,
        expert_budget_bytes_per_device=budget,
        expert_layer_bytes_per_device=layer_bytes_per_device,
        budget_layers=min(count, budget // layer_bytes_per_device),
        trace_bytes_per_device=trace_bytes_per_device,
        mtp_layer="resident" if mtp else "none",
    )


class Qwen38ResidentExperts(hybrid.Qwen38HybridExperts):
    """The builder's ``expert_backend`` owner for a model at other dims: the hybrid owner's interface (``place``,
    ``place_from_budget``, ``layer``, ``segmented``, ``require_mtp_layer``, ...) with every layer resident (no CPU MoE,
    no expert cache, no streaming). Flat MoE numbers are this model's (``model_experts.MOE_LAYER_KEYS``: the MTP
    layer is ``DIMS.layers``)."""

    all_resident = True

    def __init__(self, cache: model_experts.ModelExpertCache, mesh_device, mesh_contract) -> None:
        if TP_SIZE not in RESIDENT_TP_SIZES:
            raise UnsupportedModelDims(
                f"{DIMS.manifest.display_name}: the all-resident experts serve TP{RESIDENT_TP_SIZES}, not TP{TP_SIZE}"
            )
        refuse_offload()
        model_experts.require_op_support(cache.expert_dtype, TP_SIZE, ring_size=cache.identity.ring_size)
        self.cache = cache
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.plan = None
        self.cpu = None
        self.routed = None
        self.resident_set = model_experts.ModelExpertResidentSet(cache, mesh_device, mesh_contract)
        self.place_seconds = None
        self.closed = False
        self._probe_slots = None
        self._recorder = None
        self.serve_mtp = False
        self.caches = {}
        self.expert_cache = None
        self._defer = None
        self.expert_cache_fallback = None

    @property
    def expert_dtype(self) -> model_experts.ExpertDtype:
        return self.cache.expert_dtype

    def place(self, plan, *, cpu_threads: int | None = None):
        import time

        if self.plan is not None:
            raise RuntimeError("the resident experts are already placed")
        if plan.offloaded:
            raise RuntimeError(f"the all-resident experts offload nothing; the plan offloads {plan.offloaded}")
        if (plan.mtp_layer != "none") != self.serve_mtp:
            raise RuntimeError(f"residency plan MTP layer {plan.mtp_layer!r} vs serve_mtp={self.serve_mtp}")
        refuse_offload()
        started = time.monotonic()
        keys = [model_experts.moe_layer_key(layer) for layer in plan.resident]
        for key in keys:
            self.cache.verify_layer(*key)
        self.resident_set.preload(keys)
        for key in keys:
            self.cache.release_host(*key)
        self.plan = plan
        self.place_seconds = time.monotonic() - started
        return plan

    def place_from_budget(
        self,
        *,
        unallocated_state_bytes_per_device: int = 0,
        workspace_bytes_per_device: int | None = None,
        trace_bytes_per_device: int = 0,
    ):
        free, _banks, _contiguous = hybrid.dram_free_bytes_per_device(self.mesh_device)
        plan = plan_all_resident(
            free_bytes_per_device=free,
            layer_bytes_per_device=expert_layer_bytes_per_card(
                self.expert_dtype, tp_size=int(self.mesh_device.shape[1]), ring_size=self.cache.identity.ring_size
            ),
            unallocated_state_bytes_per_device=unallocated_state_bytes_per_device,
            workspace_bytes_per_device=workspace_bytes_per_device,
            trace_bytes_per_device=trace_bytes_per_device,
            mtp=self.serve_mtp,
        )
        return self.place(plan)

    def summary(self) -> dict[str, Any]:
        result = super().summary()
        if result.get("placed"):
            result["expert_dtype"] = self.expert_dtype.name
        return result

    def layer(self, layer_index: int, *, namespace: str = "backbone"):
        if self.plan is None and self._probe_slots is None:
            raise RuntimeError("the resident experts are not placed yet (Qwen38ResidentExperts.place)")
        if namespace == "mtp" and not self.serve_mtp:
            raise RuntimeError("the resident experts were placed without the MTP layer")
        if self.plan is None:
            return _yield(self._probe_slots)
        return self.resident_set.layer(layer_index, namespace=namespace)

    def probe_before_placement(self):
        from contextlib import contextmanager

        import ttnn

        @contextmanager
        def probe():
            slots = model_experts.allocate_slots(
                self.mesh_device, self.mesh_contract, self.expert_dtype, experts=self.resident_set.experts
            )
            self._probe_slots = slots
            try:
                yield
            finally:
                self._probe_slots = None
                for tensor in slots[0] + slots[1]:
                    ttnn.deallocate(tensor)

        return probe()

    def wake(self) -> None:
        return None

    def close(self) -> None:
        if self.closed:
            return
        self.resident_set.close()
        self.closed = True


class Qwen38ResidentPrefillStreamer:
    """The layer-major prefill's streamer contract (``bf4.Qwen38BF4PrefillStreamer``'s calls, which
    ``ttnn/streamed_prefill.py`` makes) over the all-resident owner: every layer is resident, so a group offloads
    nothing, no slot set is allocated and nothing is uploaded; ``layer(i)`` is the owner's resident slots."""

    upload_cq = 0
    slot_sets = ()

    def __init__(self, resident: Qwen38ResidentExperts) -> None:
        if not getattr(resident, "all_resident", False):
            raise ValueError("the resident prefill streamer serves the all-resident experts only")
        self.resident = resident
        self.uploads: list[Any] = []
        self.closed = False
        self._active = None

    def resident_keys(self) -> frozenset[tuple[str, int]]:
        plan = self.resident.plan
        if plan is None:
            raise RuntimeError("the resident experts are not placed yet")
        return frozenset(model_experts.moe_layer_key(layer) for layer in plan.resident)

    def is_resident(self, layer_index: int, namespace: str = "backbone") -> bool:
        return (namespace, layer_index) in self.resident_keys()

    def _require_open(self, operation: str) -> None:
        if self.closed:
            raise RuntimeError(f"resident prefill streamer {operation} after close")

    def begin(self, keys, *, first_set: int | None = None) -> tuple[tuple[str, int], ...]:
        del first_set
        self._require_open("begin")
        resident = self.resident_keys()
        missing = [tuple(key) for key in keys if tuple(key) not in resident]
        if missing:
            raise RuntimeError(f"the all-resident experts do not hold MoE layers {missing}")
        self.uploads = []
        return ()

    def slot_set_of(self, layer_index: int, *, namespace: str = "backbone") -> None:
        return None

    def stage(self, layer_index: int, *, namespace: str = "backbone") -> None:
        return None

    def layer(self, layer_index: int, *, namespace: str = "backbone"):
        self._require_open("layer")
        return self.resident.layer(layer_index, namespace=namespace)

    def layer_done(self, layer_index: int, *, namespace: str = "backbone") -> None:
        return None

    def prefetch(self, after_layer: int, *, namespace: str = "backbone") -> None:
        return None

    def end(self) -> tuple[()]:
        return ()

    def close(self) -> None:
        self.closed = True


def _yield(value):
    from contextlib import nullcontext

    return nullcontext(value)


def resident_expert_backend(builder) -> tuple[None, Qwen38ResidentExperts]:
    """``Qwen38TTNNBuilder(expert_backend=resident_expert_backend)``: the model's expert cache next to the builder's
    routed-BF4 root (``<cache root>/caches/expert-model-groups/<key>``), every layer resident after the dense build."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import live_ring_size

    ring_size = live_ring_size(builder.mesh_device)
    # before the cache lookup: a build that cannot read this dtype's layout is refused by name, not as a missing cache
    model_experts.require_op_support(model_experts.expert_dtype_from_env(), TP_SIZE, ring_size=ring_size)
    cache = model_experts.model_expert_cache(builder.cache_roots.routed_bf4.parent, ring_size)
    missing = cache.missing_layers()
    if missing:
        raise RuntimeError(
            f"the {cache.expert_dtype.name} expert cache {cache.root} lacks MoE layers {list(missing)}: convert them "
            "host-side first (model_experts.ModelExpertCache.convert_layer)"
        )
    return None, Qwen38ResidentExperts(cache, builder.mesh_device, builder.mesh_contract)
