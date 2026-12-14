# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fixed-row true-global Qwen4Exp MoE on a 1xTP Blackhole mesh (TP 1, 2 or 4: ``contracts.TP_SIZE``).

The fused all-to-all dispatch cannot represent one interactive token on EP4, so each coordinate runs its own BF4_B
experts on the replicated rows (``cluster_axis=0``), applies the normalized top-10 scores, adds the dynamically gated
shared-expert partial and reduce-scatters the sum over the expert-parallel axis (TP1: no collective at all).

The routed experts come in four groups of 128 (the BF4 cache's unit, ``bf4.Qwen38BF4GroupCache``): a device holds
``4 / TP`` of them (TP4 group d on device d; TP2 groups {2d, 2d+1}; TP1 all four) and runs one ``moe_compute`` call per
weight slot, each with a mapping that marks only that slot's experts as local, all accumulating into one combine buffer.
A slot holds one group (128 experts) or, off TP4, two consecutive groups (256 experts: one call per layer at TP2, two at
TP1; ``bf4.experts_per_call``); the width is read from the slots passed.
A layer's routed experts are passed per call: device group slots (resident or caller-streamed tensors), or a
``Qwen38HostRoutedExperts`` whose routed sum the host computes from the device's routing (CPU-offloaded layers).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import torch
from loguru import logger
from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim, effective_matmul_ring_size
from ttnn.operations.ccl import MoEActivationFunction

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import INDEX_SHA256, Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import DIMS, Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.ttnn import grids
from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROWS,
    LONG_CHUNK_ROWS,
    MAX_LANES,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    Qwen38SlabRefused,
    TensorPlacement,
    TPCollectives,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    same_buffer,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dense_dtype_tag,
    dense_math_fidelity_name,
    dense_weight_name,
    dram_sharded_matmul_configs,
    dram_sharded_row_tiles,
    dram_sharded_weight_memory_config,
    prefill_linear,
    prefill_matmul_program_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense as prefill_dense_module
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import (
    Qwen38TTNNPrefillDense,
    is_row_group_rows,
    row_group_program_config,
)
from models.ttt_compat.tt.ccl import tt_all_reduce

_tp = TPCollectives(globals())  # the row-group section's generic reduce-scatter (T1)

HIDDEN_SIZE = DIMS.hidden_size
INTERMEDIATE_SIZE = DIMS.expert_intermediate_size
if DIMS.shared_expert_intermediate_size != INTERMEDIATE_SIZE:
    raise ValueError("the MoE block assumes equal routed and shared expert intermediate sizes")
ROUTED_EXPERTS = DIMS.num_experts
# The topology-free expert groups: one BF4 cache shard and one moe_compute call each (moe_compute's L1 holds at most
# 128 experts per call); first model: four.
EXPERT_GROUPS = DIMS.expert_groups
EXPERTS_PER_CALL = ROUTED_EXPERTS // EXPERT_GROUPS
# Per device at this process's TP: the union of the experts it owns, the moe_compute calls (group slots) per layer,
# and its hidden / shared-intermediate widths.
EXPERTS_PER_DEVICE = ROUTED_EXPERTS // TP_SIZE
GROUP_CALLS = EXPERT_GROUPS // TP_SIZE
LOCAL_HIDDEN_SIZE = HIDDEN_SIZE // TP_SIZE
LOCAL_INTERMEDIATE_SIZE = INTERMEDIATE_SIZE // TP_SIZE
# The weight slot widths (experts per moe_compute call) an instance serves at this TP: a cache group, and off TP4 two
# consecutive groups (U14).
CALL_WIDTHS = tuple(width for width in (EXPERTS_PER_CALL, 2 * EXPERTS_PER_CALL) if width <= EXPERTS_PER_DEVICE)
# The routed experts' block-float dtypes: BFLOAT4_B (the op's default LoFi); off the reference dims also BFLOAT8_B,
# which runs at HiFi2 (ttnn/model_experts.py; needs a moe_compute build with BFLOAT8_B expert weights).
ROUTED_EXPERT_DTYPES = (ttnn.bfloat4_b,) if DIMS.manifest.reference_dims else (ttnn.bfloat4_b, ttnn.bfloat8_b)


def routed_fidelity_kwargs(packed_w0_w1) -> dict[str, Any]:
    """``moe_compute``'s arguments for the slot's dtype and packed layout (``model_experts.moe_compute_kwargs``):
    HiFi2 for BFLOAT8_B (none for BFLOAT4_B: the op's LoFi default), and the layout's ``weight_tiles_per_txn`` where it
    is not the op's shape rule (BFLOAT4_B at the second model's expert shape). The reference call is unchanged."""

    if DIMS.manifest.reference_dims:
        return {}  # BFLOAT4_B only: the reference call unchanged
    return dict(_slot_call_kwargs(getattr(packed_w0_w1, "dtype", None), _shape(packed_w0_w1)[0]))


@lru_cache(maxsize=None)
def _slot_call_kwargs(dtype, ring_size: int) -> tuple[tuple[str, Any], ...]:
    from models.demos.blackhole.qwen38_flash_next.ttnn import model_experts

    for expert_dtype in model_experts.EXPERT_DTYPES.values():
        if getattr(ttnn, expert_dtype.ttnn_dtype, None) == dtype:  # bfloat8_b is absent from the tests' stand-in ttnn
            return tuple(model_experts.moe_compute_kwargs(expert_dtype, ring_size=ring_size).items())
    return ()


def _memory_config_layout_kwargs(ring_size: int) -> dict[str, Any]:
    """``get_weight_mem_configs``'s layout argument for the run's expert dtype (``QWEN38_EXPERT_DTYPE``): the slots this
    layer is handed are packed in that dtype's layout (``model_experts.layout_kwargs``). None at the reference dims."""

    if DIMS.manifest.reference_dims:
        return {}
    from models.demos.blackhole.qwen38_flash_next.ttnn import model_experts

    return model_experts.layout_kwargs(model_experts.expert_dtype_from_env(), ring_size)


# A group call's mapping value for the experts it does not hold: never a device's linearized coordinate.
NOT_LOCAL_EXPERT = 0xFFFF
# The TP widths each fused MoE kernel is proven at in this module's call shapes; elsewhere its composed chain serves
# whatever the registry says (on top of registry.TP_ADMITTED). The router tail works on the replicated router logits
# (TP-free); the shared-expert kernels take 1 / 2 / 4 tiles per storage core at TP4 / TP2 / TP1; moe_post's owner rows
# are the group calls' union (TP-free). Proofs: tests/test_moe_fused_tp_device.py (bitwise the composed layer).
FUSED_MOE_TP_SIZES: dict[str, tuple[int, ...]] = {
    "router_tail": (1, 2, 4),
    "moe_post": (1, 2, 4),
    "shared_expert": (1, 2, 4),
    "moe_dense": (1, 2, 4),
    "moe_slab_reduce": (1, 2),
}


# Off TP4 the shared expert's concatenated ``[gate | up | scalar | 0]`` weight (ttnn/fused/shared_expert's layout) is its
# only gate / up / scalar copy: every form reads it (the fused programs, the composed chain's one linear cut into
# whole-tile slices, the slab's per-slab interleaved copy), and the separate gate / up / scalar weights are not uploaded
# (TP2: ~88 MB per device at bf8 over 48 layers, the 32nd resident expert layer). Each merged column is the separate
# linear's column bit for bit (the same K sequence and K-block points). TP4 keeps the separate weights, and the merged
# one beside them when the fused shared expert is on.
SHARED_MERGED_ONLY = TP_SIZE != 4
# T13: the K-block caps of the row-group dense linears' tuned configs (validation/dense-t13 sweep): the router 20, the
# narrow shared [gate | up | scalar] 40 (the shared down's K is 10 tiles: one block).
ROW_GROUP_ROUTER_K_CAP = 20
ROW_GROUP_K_CAP = 40


def moe_fused_admitted(name: str) -> bool:
    """Whether the fused MoE kernel ``name`` may serve at this process's TP width (``FUSED_MOE_TP_SIZES``)."""

    return TP_SIZE in FUSED_MOE_TP_SIZES[name]


TOP_K = DIMS.top_k
LOCAL_COMBINE_AXIS = 0
# The one-call slab's weighted reduce runs in blocks of this many rows: the fused reduce keeps one score table per
# row tile in L1 (512 rows is the largest block that fits), and the whole [10, rows, 2560] page set tilized at once
# would not.
SLAB_REDUCE_BLOCK_ROWS = 512
EP_AXIS = 1
TARGET_VERIFIER_ROWS = 5
PREFILL_CHUNK_ROWS = CHUNK_ROWS
LONG_PREFILL_CHUNK_ROWS = LONG_CHUNK_ROWS
SUPPORTED_ROWS = (
    *range(1, MAX_LANES + 1),
    LONG_PREFILL_CHUNK_ROWS,
)  # 1 = decode, 5 = MTP verify, 32 = chunk or B lanes, 128
# moe_compute accumulates in fp32 DEST (``fp32_dest_acc_en=True``; math fidelity stays the op's default LoFi): the
# user's decision (a) (notes: 2026-11-18 - q38fn numerics, "fp32 DEST in moe_compute"). The bf16 DEST call held the
# gate/up (K = 2560) and down (K = 640) partial sums in bf16: 6 % per-expert error, 0.9 % with fp32 DEST, the same
# plan, circular buffers and time.
# moe_compute's ring program processes the tokens of one expert in 32-token chunks and admits at most
# TOKEN_SIZE x num_data_parallel_cores x output_height_shard_dim tokens per call; num_data_parallel_cores is
# the largest d <= 4 dividing both the hidden tile count (80) and the live DRAM bank count (the matmul ring).
# Past that ring capacity only the expert rows path serves (Blackhole, SingleCluster): its outputs 1-2 move to DRAM
# and its double buffer is not written; output_height_shard_dim then sets only the placement program's cores
# (output_height_shard_dim x num_data_parallel_cores), not a token cap.
MOE_COMPUTE_TOKEN_SIZE = 32
MOE_COMPUTE_HIDDEN_TILES = HIDDEN_SIZE // 32
# A slab's one call places its rows on this many height shards at most (4 x 4 = 16 placement cores at d = 4): the
# placement program's time falls 2.5x from 1 to 4 shards (0.66 -> 0.27 ms at 128 experts, 2048 tokens), and the
# slab stays past the ring capacity so the call is the expert rows path's. Bitwise the same at every shard count.
SLAB_PLACEMENT_HEIGHT_SHARDS = 4


def moe_compute_data_parallel_cores(matmul_ring_size: int) -> int:
    return max(d for d in range(1, 5) if MOE_COMPUTE_HIDDEN_TILES % d == 0 and matmul_ring_size % d == 0)


def moe_compute_output_height_shard_dim(rows: int, *, matmul_ring_size: int) -> int:
    """The ``output_height_shard_dim`` of a ``rows``-token ``moe_compute`` call.

    Up to 128 rows: the smallest under which the ring program admits the rows. A slab: the most placement shards
    (at most ``SLAB_PLACEMENT_HEIGHT_SHARDS``) that keep the slab past the ring capacity, so its one call is the
    expert rows path's; whether the op takes the slab in one call is ``Qwen38TTNNMoE.admit_slab_call``'s to say."""

    per_shard = MOE_COMPUTE_TOKEN_SIZE * moe_compute_data_parallel_cores(matmul_ring_size)
    if is_slab_rows(rows):
        return max(1, min(SLAB_PLACEMENT_HEIGHT_SHARDS, (rows - 1) // per_shard))
    return -(-rows // per_shard)


# The multi-row counts share moe_compute's one code path past rows == 1; each was checked bitwise against the one-row
# calls on device.
ROWS5_HARDWARE_PROVEN = True
ROWS32_HARDWARE_PROVEN = True
ROWS128_HARDWARE_PROVEN = True
# The 128-row chunk's routed stream: one moe_compute call of 128 tokens, so the union of the chunk's experts
# streams from DRAM once instead of once per row tile.  32 selects the per-tile form (four calls of the 32-row
# program; the micro-tests' oracle).
LONG_CHUNK_ROUTED_TOKENS_PER_CALL = LONG_PREFILL_CHUNK_ROWS


def routed_tokens_per_call_for(rows: int) -> int:
    """The token count of one ``moe_compute`` call of a ``rows``-row instance by default: the rows up to 32,
    ``LONG_CHUNK_ROUTED_TOKENS_PER_CALL`` for the 128-row chunk, the whole slab for a slab. A slab whose one call the
    op refuses routes 128-row blocks instead (``Qwen38TTNNTextModel.allocate_chunk_state``)."""

    if is_slab_rows(rows):
        return rows
    if rows == LONG_PREFILL_CHUNK_ROWS:
        return LONG_CHUNK_ROUTED_TOKENS_PER_CALL
    return min(rows, CHUNK_ROWS)


BLACKHOLE_MOE_NUMERIC_ISSUE = "https://github.com/tenstorrent/tt-metal/issues/50038"
MOE_STAGE_FENCES = (
    "all-gather-hidden",
    "route",
    "shared-partial",
    "routed-partial",
    "local-add-mark",
    "final-all-reduce",
)
MOE_PHASE_STAGES = (
    "hidden-all-gather",
    "router-logits",
    "router-topk",
    "shared-partial",
    "routed-dispatch",
    "moe-compute-launch",
    "selective-reduce",
    "partial-combine",
    "output-reduce-scatter",
    "output-release",
)


class Qwen38TTNNMoESyncPolicy(str, Enum):
    """Host-drain policy for the six named MoE dependency boundaries.

    ``CORRECTNESS_FENCED`` (the default) drains at each boundary. ``RESIDENT_ASYNC`` (resident builder only) keeps the
    expert weights owned for the graph lifetime and releases each temporary only after its last same-queue consumer is
    enqueued.
    """

    CORRECTNESS_FENCED = "correctness-fenced"
    RESIDENT_ASYNC = "resident-async"


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    return (str(tensor.device()), int(tensor.tensor_id))


def _deallocate(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None:
            ttnn.deallocate(tensor)


def _ignore_phase(_phase: str) -> None:
    return None


@dataclass(frozen=True)
class Qwen38TTNNMoERowContract:
    """Exact logical shapes for ordinary decode (1 row), target verification (5) or a prefill chunk (32).

    ``admitted_rows`` widens ``SUPPORTED_ROWS`` for this instance alone (the prefill slab and MTP verify rows).
    """

    rows: int = 1
    admitted_rows: tuple[int, ...] = SUPPORTED_ROWS

    def __post_init__(self) -> None:
        if not isinstance(self.admitted_rows, tuple) or not self.admitted_rows:
            raise ValueError(f"MoE admitted rows must be a non-empty tuple, got {self.admitted_rows!r}")
        for count in self.admitted_rows:
            if (
                isinstance(count, bool)
                or type(count) is not int
                or not (1 <= count <= LONG_PREFILL_CHUNK_ROWS or is_slab_rows(count))
            ):
                raise ValueError(
                    f"MoE admitted rows must be ints in [1, {LONG_PREFILL_CHUNK_ROWS}] or a slab row count, "
                    f"got {self.admitted_rows!r}"
                )
        if type(self.rows) is not int or self.rows not in self.admitted_rows:
            raise ValueError(f"MoE rows must be exactly one of {self.admitted_rows}, got {self.rows!r}")

    @property
    def hidden_sharded(self) -> tuple[int, int, int, int]:
        return (1, 1, self.rows, LOCAL_HIDDEN_SIZE)

    @property
    def full_hidden(self) -> tuple[int, int, int, int]:
        return (1, 1, self.rows, HIDDEN_SIZE)

    @property
    def routing(self) -> tuple[int, int, int, int]:
        return (1, 1, self.rows, TOP_K)

    @property
    def moe_sparse_input(self) -> tuple[int, ...]:
        # One row keeps the rank-four layout; several rows go in dimension 1 because moe_compute counts dims 0 * 1.
        if self.rows == 1:
            return self.full_hidden
        return (1, self.rows, HIDDEN_SIZE)

    @property
    def moe_routing(self) -> tuple[int, int, int]:
        return (1, self.rows, TOP_K)

    @property
    def routing_shard(self) -> tuple[int, int]:
        return (self.rows, TOP_K)

    @property
    def local_combine(self) -> tuple[int, int, int]:
        return (TOP_K, self.rows, HIDDEN_SIZE)

    @property
    def fast_reduce_input(self) -> tuple[int, int, int, int]:
        return (TOP_K, 1, self.rows, HIDDEN_SIZE)

    @property
    def fast_reduce_scores(self) -> tuple[int, int, int, int]:
        # deepseek_moe_fast_reduce_nc_fused reads score dim 0 as tokens.
        return (self.rows, 1, 1, TOP_K)

    @property
    def output_sharded(self) -> tuple[int, int, int, int]:
        return self.hidden_sharded

    @property
    def row_tiles(self) -> int:
        """Row tiles per DRAM-sharded linear call: one up to 32 rows, four for the long prefill chunk."""

        return -(-self.rows // CHUNK_ROWS)


def allocate_local_combine_output(mesh_device, mesh_contract: Qwen38MeshContract, rows: int):
    """The ``[10, rows, 2560]`` ROW_MAJOR BF16 local-combine buffer ``moe_compute`` writes (replicated: every
    device combines its own experts); one per row instance, one shared by the 48 long-chunk instances, or the
    slab's whole page (``rows`` = the slab rows: admitted here the way the slab's layer instances admit them)."""

    contract = Qwen38TTNNMoERowContract(rows, admitted_rows=SUPPORTED_ROWS + ((rows,) if is_slab_rows(rows) else ()))
    tensor = ttnn.from_torch(
        torch.zeros(contract.local_combine, dtype=torch.bfloat16),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.LOCAL_PARTIAL)
    return tensor


def _expert_owner_mapping(tp_size: int = TP_SIZE) -> torch.Tensor:
    """Replicated ``[TP, 512]`` routing metadata: every row maps expert ``e`` to its owning device ``e // (512 / TP)``
    (the union of the device's group slots: what the weighted reduce keeps)."""

    per_device = ROUTED_EXPERTS // tp_size
    owners = torch.arange(ROUTED_EXPERTS, dtype=torch.int32) // per_device
    if tuple(torch.bincount(owners, minlength=tp_size).tolist()) != (per_device,) * tp_size:
        raise AssertionError(f"routed expert ownership must be exactly {per_device} experts per device")
    return owners.unsqueeze(0).repeat(tp_size, 1).contiguous()


def _expert_slot_mappings(tp_size: int = TP_SIZE, experts: int = EXPERTS_PER_CALL) -> tuple[torch.Tensor, ...]:
    """One ``[TP, 512]`` moe_compute mapping per weight slot ``j`` of ``experts`` experts: row ``d`` maps the experts
    ``[d * 512/TP + j * experts, +experts)`` (the groups ``bf4.slot_device_groups`` puts in that slot on device ``d``)
    to ``d`` and every other expert to ``NOT_LOCAL_EXPERT``, so each call computes exactly the experts its weight slot
    holds (moe_compute compares a device's own row with its linearized coordinate)."""

    per_device = ROUTED_EXPERTS // tp_size
    if experts not in (EXPERTS_PER_CALL, 2 * EXPERTS_PER_CALL) or experts > per_device:
        raise ValueError(f"TP{tp_size} has no {experts}-expert moe_compute call")
    calls = per_device // experts
    expert_ids = torch.arange(ROUTED_EXPERTS, dtype=torch.int32)
    mappings = []
    for slot in range(calls):
        rows = []
        for device in range(tp_size):
            first = device * per_device + slot * experts
            local = (expert_ids >= first) & (expert_ids < first + experts)
            rows.append(torch.where(local, device, NOT_LOCAL_EXPERT).to(torch.int32))
        mapping = torch.stack(rows)
        if any(int((row == device).sum()) != experts for device, row in enumerate(mapping)):
            raise AssertionError(f"a weight slot must hold exactly {experts} experts on every device")
        mappings.append(mapping.contiguous())
    return tuple(mappings)


def _expert_group_mappings(tp_size: int = TP_SIZE) -> tuple[torch.Tensor, ...]:
    """One ``[TP, 512]`` moe_compute mapping per 128-expert group slot ``j``: row ``d`` maps the experts of group
    ``d * 4/TP + j`` to ``d`` and every other expert to ``NOT_LOCAL_EXPERT``."""

    return _expert_slot_mappings(tp_size, EXPERTS_PER_CALL)


@dataclass(frozen=True)
class Qwen38HostRoutedExperts:
    """A CPU-offloaded layer's routed experts: ``routed(layer, hidden [R, 2560], indices [R, 10], scores [R, 10])``
    returns ``[R, 2560]`` fp32 = ``sum_k scores[:, k] * expert_{indices[:, k]}(hidden)`` (``Qwen38CpuMoE.routed``'s
    signature; ``bf4.Qwen38BF4TorchRoutedExperts`` is a torch fallback). ``layer`` is the flat MoE layer number
    (backbone 0..47, MTP 48)."""

    layer: int
    routed: Callable[..., Any]
    # A segmented trace capture's cut (``segments.Qwen38SegmentRecorder.host_routed_cut``): ``cut(moe, experts,
    # readback)`` is called in place of the host read; the segment ends at the readback and the host writes the routed
    # sum into ``moe.host_routed_input`` between the replays (``segments.Qwen38SegmentReplayer``).
    cut: Callable[..., Any] | None = None
    # With ``cut``: called as ``resume(moe, experts)`` right before the routed add (after the shared expert's gate and
    # reduce-scatter), so the shared expert can run between the host's read and its write.
    resume: Callable[..., Any] | None = None
    # U20 (the chunk pipeline's captures): release the gathered hidden and the routing before ``resume`` -- the device
    # reads neither after the reduce-scatter, and another chunk's segments run at that cut (no L1 tensor may live
    # across it). The add's shard mark then takes the persistent replicated ``host_routed_pad`` as its reference.
    release_before_resume: bool = False
    # M5 C1 / C2 (the expert cache): a :class:`Qwen38ExpertCacheSlot` of this layer's
    # hot experts on the device. The device computes their (row, k) entries (one ``moe_compute`` call on the slot, in
    # the segment after the cut, so it overlaps the host's read and CPU call) and adds them to the shared partial before
    # the all-reduce; the CPU MoE's mask drops them, so the host's sum holds the missed experts only.
    cache: Any = None


@dataclass(frozen=True)
class Qwen38ExpertCacheSlot:
    """M5 C1: one cached layer's device side. ``w0_w1`` / ``w2``: one weight slot of ``experts`` local experts per
    device (the hot experts of the device's home range, increasing id order: ``moe_compute``'s local slot index is an
    expert's rank among the ids its mapping row marks local). ``mapping``: ``[TP, 512]`` replicated uint16, every row
    ``expert -> home device`` for the cached experts and ``NOT_LOCAL_EXPERT`` for the rest; it is both the call's
    mapping and the composed weighted reduce's (so only the cached k slots are summed). ``owner``: device ``d``'s
    ``[1, 512]`` row marking its cached experts (``moe_post``'s owner row: the fused post form sums only those slots
    and adds the gated shared partial in the same program)."""

    layer: int
    experts: int
    w0_w1: Any
    w2: Any
    mapping: Any
    cached: tuple[int, ...] = ()
    owner: Any = None
    # M5 C2 (the dynamic cache, ``ttnn/expert_cache.py``): the ``[48, 512]`` remap table. With it, ``cached`` /
    # ``mapping`` / ``owner`` are in virtual ids (``d * 256 + slot``) and the routing indices are remapped on the device
    # (``fused.expert_cache.remap``) before ``moe_compute`` / ``moe_post`` read them; the host keeps the original ids.
    table: Any = None
    # assert mode: a persistent ``(1, 32, 10)`` DRAM copy of the layer's remapped indices (read by the host per pass)
    debug: Any = None


def expert_cache_remap_routing(routing, cache):
    """M5 C2: ``routing`` with its indices (and per-tile indices) remapped through ``cache.table``'s row of
    ``cache.layer``; returns ``(routing, owned tensors to free after the call)``. Scores pass through."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

    owned = []
    indices = kernels.remap(routing.indices, cache.table, cache.layer)
    owned.append(indices)
    if cache.debug is not None and kernels.remap_rows_of(routing.indices) <= int(cache.debug.shape[-2]):
        kernels.remap(routing.indices, cache.table, cache.layer, out=cache.debug)
    tiles = None
    if routing.tiles is not None:
        tiles = []
        for tile in routing.tiles:
            remapped = kernels.remap(tile.indices, cache.table, cache.layer)
            owned.append(remapped)
            tiles.append(Qwen38TTNNRouting(scores=tile.scores, indices=remapped, tiles=None))
        tiles = tuple(tiles)
    return Qwen38TTNNRouting(scores=routing.scores, indices=indices, tiles=tiles), owned


def expert_cache_fused_routing(routing, cache, remapped):
    """OM2: :func:`expert_cache_remap_routing`'s routing when the readback program already wrote the remapped indices
    (``remapped``, owned by the caller); the assert mode's debug copy is still written by its own remap."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

    if routing.tiles is not None:
        raise ValueError("the fused cache routing serves one row tile (no per-tile routing)")
    if cache.debug is not None and kernels.remap_rows_of(routing.indices) <= int(cache.debug.shape[-2]):
        kernels.remap(routing.indices, cache.table, cache.layer, out=cache.debug)
    return Qwen38TTNNRouting(scores=routing.scores, indices=remapped, tiles=None)


def expert_cache_owner_rows(cached: Sequence[int], tp_size: int = TP_SIZE) -> torch.Tensor:
    """M5 C1: ``[TP, 512]`` uint16 owner rows for ``moe_post``: row ``d`` marks the cached experts of device ``d``."""

    per_device = ROUTED_EXPERTS // tp_size
    rows = torch.zeros((tp_size, ROUTED_EXPERTS), dtype=torch.int16)
    for e in cached:
        rows[int(e) // per_device, int(e)] = 1
    return rows


def expert_cache_mapping(cached: Sequence[int], tp_size: int = TP_SIZE) -> torch.Tensor:
    """M5 C1: the cache slot's ``[TP, 512]`` mapping (identical rows): cached expert ``e`` -> ``e // (512 / TP)``."""

    per_device = ROUTED_EXPERTS // tp_size
    row = torch.full((ROUTED_EXPERTS,), NOT_LOCAL_EXPERT, dtype=torch.int32)
    ids = torch.as_tensor(sorted(int(e) for e in cached), dtype=torch.int64)
    row[ids] = (ids // per_device).to(torch.int32)
    return row.unsqueeze(0).repeat(tp_size, 1).contiguous()


# The host-routed readback row: the gathered hidden's bf16 bits, the 10 scores' bf16 bits, the 10 indices, zero padding.
HOST_ROUTED_READBACK_WIDTH = HIDDEN_SIZE + ttnn.TILE_SIZE
# ``_add_host_routed``'s routed argument when the host already wrote ``host_routed_input`` (a segmented replay).
HOST_ROUTED_WRITTEN = object()


def _topology_key(tensor) -> tuple[Any, Any]:
    """A tensor's mesh topology as comparable host values (distribution shape, mesh coordinates)."""

    topology = tensor.tensor_topology()
    return (str(topology.distribution_shape()), tuple(str(coord) for coord in topology.mesh_coords()))


def unpack_host_routed_readback(host: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(hidden [rows, 2560] bf16, indices [rows, 10] int64, scores [rows, 10] bf16)`` of a host-routed readback read
    to the host (``ttnn.to_torch`` of one replica: uint16, or int32 holding the uint16 values; or the replayer's staged
    storage view, int16 holding the same bits)."""

    host = host.reshape(rows, HOST_ROUTED_READBACK_WIDTH)
    if host.dtype == torch.int16:
        bits = host
    else:
        bits = host.view(torch.int16) if host.dtype == torch.uint16 else host.to(torch.int16)
    hidden = bits[:, :HIDDEN_SIZE].contiguous().view(torch.bfloat16)
    scores = bits[:, HIDDEN_SIZE : HIDDEN_SIZE + TOP_K].contiguous().view(torch.bfloat16)
    indices = bits[:, HIDDEN_SIZE + TOP_K : HIDDEN_SIZE + 2 * TOP_K].to(torch.int64) & 0xFFFF
    return hidden, indices, scores


def routed_host_sum(routed: Callable[..., Any], layer: int, hidden, indices, scores, *, rows: int, out=None):
    """The host's routed sum ``routed(layer, hidden, indices, scores[, out=])``, checked ``[rows, 2560]``."""

    result = routed(layer, hidden, indices, scores) if out is None else routed(layer, hidden, indices, scores, out=out)
    result = torch.as_tensor(result)
    if tuple(result.shape) != (rows, HIDDEN_SIZE):
        raise RuntimeError(f"host routed experts returned {tuple(result.shape)}, expected {(rows, HIDDEN_SIZE)}")
    return result


def host_routed_image(routed: torch.Tensor, rows: int, mapper):
    """The routed sum's host image for ``host_routed_input``: bf16 TILE, each device's hidden shard (``mapper``)."""

    return ttnn.from_torch(
        routed.to(torch.bfloat16).reshape(1, 1, rows, HIDDEN_SIZE),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=mapper,
    )


def _layer_cache_dir(
    root: str | Path,
    checkpoint: Qwen38Checkpoint,
    mesh_contract: Qwen38MeshContract,
    tt_metal_sha: str,
    namespace: str,
    layer_index: int,
) -> Path:
    if namespace not in {"backbone", "mtp"}:
        raise ValueError(f"unsupported MoE namespace {namespace!r}")
    if layer_index < 0:
        raise ValueError("layer index must be nonnegative")
    if len(tt_metal_sha) != 40 or any(character not in "0123456789abcdef" for character in tt_metal_sha):
        raise ValueError(f"tt_metal_sha must be a lowercase 40-hex revision, got {tt_metal_sha!r}")
    physical = "-".join(str(value) for value in mesh_contract.physical_ids)
    path = (
        Path(root).resolve()
        / "moe-small"
        / f"index-{INDEX_SHA256}"
        / f"config-{checkpoint.config.config_sha256}"
        / f"tt-metal-{tt_metal_sha}"
        / f"mesh-1x{TP_SIZE}-physical-{physical}"
        / namespace
        / f"layer-{layer_index:02d}"
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class Qwen38TTNNMoEWeights:
    """Small resident tensors; streamed routed BF4 tensors are separate."""

    router: Any
    shared_gate: Any  # None off TP4 (SHARED_MERGED_ONLY): shared_gate_up_scalar holds gate / up / scalar
    shared_up: Any
    shared_down: Any
    shared_scalar_gate: Any
    # [gate | up | scalar | 0] per device: off TP4 always, at TP4 only when the fused shared expert is on
    shared_gate_up_scalar: Any = None
    shared_dtype: Any = (
        ttnn.bfloat16
    )  # the shared expert weights' dtype (QWEN38_DENSE_WEIGHT_DTYPE); the router stays BF16

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: Qwen38Checkpoint,
        placement: Qwen38Placement,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        cache_root: str | Path,
        *,
        layer_index: int,
        namespace: str = "backbone",
        tt_metal_sha: str,
        shared_dtype=None,
    ) -> "Qwen38TTNNMoEWeights":
        mesh_contract.validate_mesh(mesh_device)
        if shared_dtype is None:
            shared_dtype = ttnn.bfloat16  # the production path
        dense_dtype_tag(shared_dtype)
        if namespace == "backbone":
            source = Qwen38MoEWeights(checkpoint, placement, layer_index=layer_index)
        elif namespace == "mtp":
            source = Qwen38MoEWeights(checkpoint, placement, mtp_layer_index=layer_index)
        else:
            raise ValueError(f"unsupported MoE namespace {namespace!r}")

        cache_dir = _layer_cache_dir(
            cache_root,
            checkpoint,
            mesh_contract,
            tt_metal_sha,
            namespace,
            layer_index,
        )
        output_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        input_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 2))
        replicate_mapper = replicate_tensor_2d_mesh_mapper(mesh_device)

        def upload(value: torch.Tensor, name: str, mapper, memory_config, dtype=ttnn.bfloat16):
            # a matmul weight of another dtype packs on the host (bf16 -> bfp8 / bfp4) into a tagged tensorbin
            return ttnn.as_tensor(
                value.to(torch.bfloat16).contiguous(),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=memory_config,
                mesh_mapper=mapper,
                cache_file_name=cache_dir / dense_weight_name(name, dtype),
            )

        # TTNN linear consumes [K,N]; checkpoint Linear weights are [N,K]. Weights are DRAM width-sharded for the decode
        # matmul program (tensorbin names distinct from the interleaved layout's). The router is replicated so every
        # device computes all 512 logits locally (no logits all-gather).
        local_intermediate = LOCAL_INTERMEDIATE_SIZE
        router = upload(
            source.router_weight.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, ROUTED_EXPERTS),
            "router_replicated_dram_sharded",
            replicate_mapper,
            dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, ROUTED_EXPERTS),
        )
        shared_gate = shared_up = shared_scalar_gate = None
        if not SHARED_MERGED_ONLY:
            shared_gate = upload(
                source.shared_gate_proj.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, INTERMEDIATE_SIZE),
                "shared_gate_dram_sharded",
                output_mapper,
                dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, local_intermediate),
                dtype=shared_dtype,
            )
            shared_up = upload(
                source.shared_up_proj.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, INTERMEDIATE_SIZE),
                "shared_up_dram_sharded",
                output_mapper,
                dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, local_intermediate),
                dtype=shared_dtype,
            )
        shared_down = upload(
            source.shared_down_proj.transpose(0, 1).reshape(1, 1, INTERMEDIATE_SIZE, HIDDEN_SIZE),
            "shared_down_dram_sharded",
            input_mapper,
            dram_sharded_weight_memory_config(mesh_device, local_intermediate, HIDDEN_SIZE),
            dtype=shared_dtype,
        )
        if not SHARED_MERGED_ONLY:
            shared_scalar_gate = upload(
                source.shared_scalar_gate.transpose(0, 1).reshape(1, 1, HIDDEN_SIZE, 1),
                "shared_scalar_gate_replicated_dram_sharded",
                replicate_mapper,
                dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, 1),
                dtype=shared_dtype,
            )

        mesh_contract.validate_tensor(router, placement=TensorPlacement.REPLICATED)
        mesh_contract.validate_tensor(shared_down, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=2)
        if not SHARED_MERGED_ONLY:
            mesh_contract.validate_tensor(shared_gate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
            mesh_contract.validate_tensor(shared_up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
            mesh_contract.validate_tensor(shared_scalar_gate, placement=TensorPlacement.REPLICATED)
        shared_gate_up_scalar = None
        if SHARED_MERGED_ONLY or (
            moe_fused_admitted("shared_expert")
            and fused.resolve("shared_expert") is fused.kernel("shared_expert").fused
        ):
            # ttnn/fused/shared_expert's concatenated weight: device d's [gate | up | scalar | 0]
            shared_gate_up_scalar = upload(
                fused.shared_expert.concat_shared_weights(
                    source.shared_gate_proj.transpose(0, 1),
                    source.shared_up_proj.transpose(0, 1),
                    source.shared_scalar_gate.transpose(0, 1),
                ).reshape(1, 1, HIDDEN_SIZE, MESH_SHAPE[1] * fused.shared_expert.CAT_WIDTH),
                "shared_gate_up_scalar_dram_sharded",
                output_mapper,
                dram_sharded_weight_memory_config(mesh_device, HIDDEN_SIZE, fused.shared_expert.CAT_WIDTH),
                dtype=shared_dtype,
            )
            mesh_contract.validate_tensor(
                shared_gate_up_scalar, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3
            )
        return cls(router, shared_gate, shared_up, shared_down, shared_scalar_gate, shared_gate_up_scalar, shared_dtype)


@dataclass(frozen=True)
class Qwen38TTNNRouting:
    """The ROW_MAJOR top-k scores (BF16) and indices (UINT16) ``[1,1,rows,10]``; ``tiles`` holds the same per
    32-row tile when the routed stream runs one ``moe_compute`` call per tile (the long chunk's oracle form)."""

    scores: Any
    indices: Any
    tiles: tuple["Qwen38TTNNRouting", ...] | None = None


@dataclass(frozen=True)
class Qwen38TTNNSharedPartial:
    """The fused shared expert's ungated down-linear shard and its column-broadcast sigmoid tile; ``moe_post``
    multiplies and adds them (ttnn/fused/shared_expert)."""

    partial: Any
    sigmoid: Any


@dataclass(frozen=True)
class Qwen38TTNNMoEResult:
    hidden_sharded: Any
    routing: Qwen38TTNNRouting | None = None


@dataclass(frozen=True)
class Qwen38TTNNRowGroupRouting:
    """A row group's routing (T1): the normalized top-10 scores (BF16, the values moe_compute reads) and the expert
    indices, TILE ``[1,1,R,10]`` replicated, rows in prompt order."""

    scores: Any
    indices: Any
    rows: int


@dataclass(frozen=True)
class Qwen38TTNNMoESlabCall:
    """One slab of a row group: the layer's slab MoE instance of the slab's form and the slab's first row in the
    group. ``rows`` is the instance's."""

    moe: Any
    start: int

    @property
    def rows(self) -> int:
        return int(self.moe.rows)


def routed_rows_moe_compute(moe, full_hidden, routing, packed_w0_w1, packed_w2, slabs):
    """The row-group MoE's routed seam, default form (T1): per slab, its rows of the gathered hidden and of the routing
    (whole-tile slices, the routing converted as ``_route`` converts a slab's) through the slab instance's own routed
    stream (``_routed_partial``: one ``moe_compute`` call into its combine buffer, the fused slab reduce), the slab
    partials concatenated on the rows.

    **The seam** (T2's grouped kernel plugs in here, ``register_routed_rows``): ``fn(moe, full_hidden, routing,
    packed_w0_w1, packed_w2, slabs) -> partial`` where ``moe`` is the layer's slab MoE instance (weights, expert
    mappings, ``expert_owner``, configs), ``full_hidden`` the replicated BF16 TILE ``[1,1,R,2560]`` rows,
    ``routing`` a :class:`Qwen38TTNNRowGroupRouting` (BF16 normalized scores and indices, TILE ``[1,1,R,10]``),
    ``packed_w0_w1`` / ``packed_w2`` the layer's routed expert slots as the streamer yields them (the BF4 ring layout),
    ``slabs`` the group's :class:`Qwen38TTNNMoESlabCall` (for forms that keep per-slab calls); it returns this
    device's routed partial, BF16 TILE ``[1,1,R,2560]`` DRAM interleaved: per row the ten slots' expert outputs of
    the experts this device owns, weighted by their scores and summed in slot order 0..9 (moe_slab_reduce's MAC
    chain), unowned slots contributing exact zeros. Inputs are borrowed (not freed); the result is the caller's."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    partials = []
    try:
        for call in slabs:
            hidden = ttnn.slice(
                full_hidden, (0, 0, call.start, 0), (1, 1, call.start + call.rows, HIDDEN_SIZE), memory_config=dram
            )
            slab_routing = moe.routing_rows_rm(routing, call.start, call.rows)
            try:
                partials.append(call.moe._routed_partial(hidden, slab_routing, packed_w0_w1, packed_w2))
            finally:
                _deallocate(hidden, slab_routing.scores, slab_routing.indices)
        partial = ttnn.concat(partials, dim=2, memory_config=dram)
    finally:
        _deallocate(*partials)
    moe.mesh_contract.mark_local_partial(
        partial, replicated_reference=full_hidden, expected_shape=(1, 1, routing.rows, HIDDEN_SIZE)
    )
    return partial


ROUTED_ROWS_ENV = "QWEN38_ROW_GROUP_ROUTED"
_ROUTED_ROWS: dict[str, Callable[..., Any]] = {"moe_compute": routed_rows_moe_compute}


def register_routed_rows(name: str, fn: Callable[..., Any]) -> None:
    """Register a routed-rows implementation (the seam of :func:`routed_rows_moe_compute`) under ``name``, selected
    with ``QWEN38_ROW_GROUP_ROUTED=name``."""

    if name in _ROUTED_ROWS:
        raise ValueError(f"routed rows implementation {name!r} is registered twice")
    _ROUTED_ROWS[name] = fn


def shared_rows_fused() -> bool:
    """T10: the row group's shared-expert eltwise glue as one program (``fused/moe_grouped/shared.py``, bitwise).
    Only at the reference dims (the program is not proven at another model's): elsewhere the op chain."""

    return bool(DIMS.manifest.reference_dims)


def add_gated_shared(moe, routed_partial, shared, full_hidden):
    """``routed_partial + partial * sig`` for ``shared`` = (the ungated shared partial, its ``[1,1,R,1]`` sigmoid):
    the row group's own ``ttnn.mul`` and ``ttnn.add`` (``forward_rows``' order: routed + shared). Frees
    ``routed_partial``; returns the local sum marked LOCAL_PARTIAL."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    partial, scalar_gate = shared
    gated = ttnn.mul(partial, scalar_gate, memory_config=dram)
    local_sum = ttnn.add(routed_partial, gated, memory_config=dram)
    _deallocate(gated, routed_partial)
    moe.mesh_contract.mark_local_partial(
        local_sum, replicated_reference=full_hidden, expected_shape=(1, 1, int(_shape(full_hidden)[2]), HIDDEN_SIZE)
    )
    return local_sum


def _routed_rows_grouped(moe, full_hidden, routing, packed_w0_w1, packed_w2, slabs, shared=None):
    """T2's grouped-GEMM form (``fused/moe_grouped``): the row group's experts each streamed once, bit for bit this
    seam's moe_compute form; groups under 4096 rows keep the moe_compute form. T10: with ``shared`` it returns the
    local sum (the combine's epilogue does the shared gate multiply and the add)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.moe_grouped import seam

    return seam.routed_rows(moe, full_hidden, routing, packed_w0_w1, packed_w2, slabs, shared=shared)


_routed_rows_grouped.fuses_shared = True  # forward_rows hands it the ungated shared partial (T10)
register_routed_rows("moe_grouped", _routed_rows_grouped)


# The default routed form per TP: TP2 (the speed target) the grouped form (T2, lab note "2026-11-25 - q38fn moe
# grouped"), bitwise the moe_compute form; others moe_compute. The second model's grouped form (8-core columns, Q3b:
# "2026-12-05 - q4a3b q3b prefill fused kernels") is bitwise its moe_compute form at TP2 on the simulator and the p150
# (BF4 slots; BF8 slots keep moe_compute in the seam).
ROUTED_ROWS_DEFAULT: dict[int, str] = {2: "moe_grouped"}


def routed_rows_impl(environ=None, *, tp: int | None = None) -> Callable[..., Any]:
    """The routed-rows implementation ``QWEN38_ROW_GROUP_ROUTED`` names (default ``ROUTED_ROWS_DEFAULT`` for ``tp``,
    else ``moe_compute``)."""

    environ = os.environ if environ is None else environ
    tp = TP_SIZE if tp is None else tp
    name = (environ.get(ROUTED_ROWS_ENV) or ROUTED_ROWS_DEFAULT.get(tp, "moe_compute")).strip()
    if name not in _ROUTED_ROWS:
        raise ValueError(f"{ROUTED_ROWS_ENV}={name!r} is not one of {sorted(_ROUTED_ROWS)}")
    if name == "moe_grouped" and not DIMS.manifest.reference_dims and tp != 2:
        # another model's core plan (8-core columns) is proven at TP2 only
        raise ValueError(f"{ROUTED_ROWS_ENV}={name} is proven at TP2 only for {DIMS.key}, not TP{tp}")
    return _ROUTED_ROWS[name]


class Qwen38TTNNMoE:
    """One exact fixed-row MoE layer with streamed BF4_B routed weights."""

    moe_post_fused = False
    slab_reduce_fused = False
    shared_expert_fused = False
    moe_dense_fused = False
    routing_in_l1 = False
    expert_owner = None
    # The per-weight-slot moe_compute mappings of every call width (``CALL_WIDTHS``), flat; None: the one owner mapping
    # serves the one call (TP4, and the bare instances of the no-device tests). ``call_mappings`` indexes them by width.
    group_mappings = None
    call_mappings: dict[int, tuple[Any, ...]] | None = None
    # The live ring's memory configs of one group slot; None skips the routed slots' memory-config check.
    # ``call_memory_configs``: the same per call width.
    expert_memory_configs = None
    call_memory_configs: dict[int, Any] | None = None
    # The host-routed form's persistent buffers (``prepare_host_routed``): the readback's zero padding, the routed
    # sum's device slot (this device's hidden shard, the host writes it each call) and the write's mesh mapper.
    host_routed_pad = None
    _host_routed_pack = None  # the readback's dispatch (fused or composed), resolved on first use
    host_routed_input = None
    _host_routed_mapper = None
    # The prefill slab's dense linears (ttnn/prefill_dense) for the shared expert; the router and every decode linear
    # never read it.
    prefill_dense: Qwen38TTNNPrefillDense | None = None
    # fp32 router logits (fused/router_tail.FP32_LOGITS, set per instance at build); the bare instances of the
    # no-device tests keep the bf16 router. ``_router_out``: the router linears' extra keyword arguments (read only).
    router_fp32_logits = False
    _router_out: Mapping[str, Any] = MappingProxyType({})

    def __init__(
        self,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        weights: Qwen38TTNNMoEWeights,
        *,
        tt_ccl,
        collective_topology=None,
        rows: int = 1,
        synchronization_policy: Qwen38TTNNMoESyncPolicy = Qwen38TTNNMoESyncPolicy.CORRECTNESS_FENCED,
        local_combine_output=None,
        routed_tokens_per_call: int | None = None,
        admitted_rows: tuple[int, ...] = SUPPORTED_ROWS,
        prefill_dense: Qwen38TTNNPrefillDense | None = None,
    ) -> None:
        """``routed_tokens_per_call`` is the token count of one ``moe_compute`` call: the rows up to 32; 128 (default)
        or 32 (four calls of the 32-row program, the micro-tests' oracle) for the 128-row form; the rows (default, one
        call) or 128 (one call per 128-row block) for a slab. ``local_combine_output`` lends a shared
        ``[10, routed_tokens_per_call, 2560]`` ROW_MAJOR BF16 combine buffer, which ``release_owned_buffers`` leaves to
        its owner."""

        if type(synchronization_policy) is not Qwen38TTNNMoESyncPolicy:
            raise TypeError(
                "MoE synchronization_policy must be an exact Qwen38TTNNMoESyncPolicy, "
                f"got {synchronization_policy!r}"
            )
        row_contract = Qwen38TTNNMoERowContract(rows, admitted_rows)
        mesh_contract.validate_mesh(mesh_device)
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.tt_ccl = tt_ccl
        # Resident router/shared weights are borrowed.  A rows=5 verifier or a
        # rows=32 prefill instance can therefore be constructed from an ordinary
        # layer's exact same ``weights`` object without another copy.
        self.weights = weights
        self.collective_topology = collective_topology or ttnn.Topology.Linear
        self.prefill_dense = Qwen38TTNNPrefillDense.resolve(prefill_dense, mesh_device)
        self.row_contract = row_contract
        self.rows = self.row_contract.rows
        self.routed_tokens = (
            routed_tokens_per_call_for(self.rows) if routed_tokens_per_call is None else routed_tokens_per_call
        )
        if (
            self.routed_tokens not in (self.rows, CHUNK_ROWS, LONG_PREFILL_CHUNK_ROWS)
            or self.rows % self.routed_tokens
            or (
                self.routed_tokens == LONG_PREFILL_CHUNK_ROWS and self.rows != LONG_PREFILL_CHUNK_ROWS and not self.slab
            )
            or (self.slab and self.routed_tokens == CHUNK_ROWS)
        ):
            raise ValueError(
                f"routed tokens per call must be the rows ({self.rows}), {CHUNK_ROWS} or {LONG_PREFILL_CHUNK_ROWS} "
                f"(a slab routes its rows in one call or in {LONG_PREFILL_CHUNK_ROWS}-row blocks), "
                f"got {routed_tokens_per_call!r}"
            )
        self.routed_calls = self.rows // self.routed_tokens
        # Every slab form keeps the one-call form's 512-row rule: the probe instance is built in that form.
        if self.slab and self.rows % SLAB_REDUCE_BLOCK_ROWS:
            raise Qwen38SlabRefused(
                f"a slab takes a multiple of {SLAB_REDUCE_BLOCK_ROWS} rows, the one-call form's reduce block, in either "
                f"form (the slab's admission probe is built in the one-call form); {self.rows} rows is not a multiple"
            )
        # The one-tile router tail (rows <= 32): the fused program (ttnn/fused/router_tail) by default, the composed
        # chain under QWEN38_FUSED_OFF=router_tail; the long chunk and the slab keep their inline chain. The fused MoE
        # kernels serve only at the TP widths they are proven at (FUSED_MOE_TP_SIZES); elsewhere the composed chains.
        self._route_tail = fused.resolve("router_tail") if self.row_contract.row_tiles == 1 else None
        # fused/router_tail.FP32_LOGITS (per model): the router linears output fp32 logits; every top-k
        # consumer below reads them as it reads the bf16 ones. Off, the linears take no dtype argument (unchanged).
        self.router_fp32_logits = fused.router_tail.FP32_LOGITS
        if self.router_fp32_logits:
            self._router_out = MappingProxyType({"dtype": ttnn.float32})
        if self._route_tail is not None and not moe_fused_admitted("router_tail"):
            self._route_tail = fused.kernel("router_tail").composed
        if self._route_tail is fused.kernel("router_tail").fused:
            fused.router_tail.router_tail_prepare(mesh_device)  # the constant index tiles, before any trace capture
        # One-tile rows only: the MoE post program (ttnn/fused/moe_post: fill, tilize, weighted reduce and partial add
        # as one program) and the fused shared expert (ttnn/fused/shared_expert: one concatenated linear, one eltwise
        # program, the down linear); with the fused tail the routing rows land in moe_compute's drain-core shards.
        one_tile = self.row_contract.row_tiles == 1
        self.moe_post_fused = (
            one_tile and moe_fused_admitted("moe_post") and fused.resolve("moe_post") is fused.kernel("moe_post").fused
        )
        # The prefill slab's weighted reduce (ttnn/fused/moe_slab_reduce: the per-512-row-block slices, tilizes, fused
        # reduces and the concat as one program).
        self.slab_reduce_fused = (
            self.slab
            and moe_fused_admitted("moe_slab_reduce")
            and fused.resolve("moe_slab_reduce") is fused.kernel("moe_slab_reduce").fused
        )
        self.shared_expert_fused = (
            one_tile
            and moe_fused_admitted("shared_expert")
            and fused.resolve("shared_expert") is fused.kernel("shared_expert").fused
        )
        self.routing_in_l1 = self.moe_post_fused and self._route_tail is fused.kernel("router_tail").fused
        if self.shared_expert_fused and weights.shared_gate_up_scalar is None:
            raise ValueError("the fused shared expert needs weights loaded with it on (shared_gate_up_scalar is None)")
        # The MoE dense composite (ttnn/fused/moe_dense): the fused top-k, the fused shared expert's eltwise and down
        # linear and the routed dispatch untilize as ONE program on disjoint cores (the shared work runs under the
        # top-k); it hosts those three fused forms, so it serves only with all of them on.
        self.moe_dense_fused = (
            self.routing_in_l1
            and self.shared_expert_fused
            and moe_fused_admitted("moe_dense")
            and fused.resolve("moe_dense") is fused.kernel("moe_dense").fused
        )
        # The host-routed (expert cache) layers' fused shared expert: its eltwise and down linear as one program (the
        # composite's G2 + G3, moe_dense.shared_down) wherever the composite is admitted and placed.
        self.shared_down_fused = (
            self.shared_expert_fused
            and moe_fused_admitted("moe_dense")
            and fused.resolve("moe_dense") is fused.kernel("moe_dense").fused
        )
        if self.moe_dense_fused or self.shared_down_fused:
            try:
                fused.moe_dense.plan_for(mesh_device)  # the core placement and the NoC map, before any trace capture
            except RuntimeError as error:
                # a die where the composite's groups do not fit beside the reserved cores, or whose devices map their
                # NoC differently, keeps the four programs (a production default never raises on such a mesh)
                warnings.warn(f"MoE dense composite not placed on this mesh; the four programs serve: {error}")
                self.moe_dense_fused = False
                self.shared_down_fused = False
        self.synchronization_policy = synchronization_policy
        self.expert_mapping = None
        self.local_combine_output = None
        # The 128-row-block slab's routed stream: the 128-row instance's call (moe_compute, tilize, weighted reduce)
        # once per 128-row block, through a worker sharing the combine buffer.
        self.block_instance: Qwen38TTNNMoE | None = None
        self._owns_local_combine_output = local_combine_output is None
        self._owned_buffers_released = False
        self._poisoned_error: BaseException | None = None
        self._poisoned_device_owners: list[Any] = []
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        # The shared-expert linears run the fidelity of their weight format (decode_matmul: HiFi4 for bf16, HiFi2 for
        # bf8, LoFi for bf4); the router and every other program keep compute_config.
        self.shared_compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, dense_math_fidelity_name(weights.shared_dtype)),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        ring_size = effective_matmul_ring_size(mesh_device)
        output_width_shard_dim = auto_output_width_shard_dim(HIDDEN_SIZE)
        self.output_height_shard_dim = moe_compute_output_height_shard_dim(
            self.routed_tokens, matmul_ring_size=ring_size
        )
        # The routing's L1 shard sits on the one-shard drain core at every height shard count: the ring program
        # (rows <= 128, one shard here) tilizes from it, the slab's expert rows path reads it through an accessor, and
        # the fused programs reserve that core (fused/placement.reserved_cores).
        drain = ttnn.experimental.get_moe_tilize_drain_core(
            mesh_device,
            1,
            output_width_shard_dim,
            HIDDEN_SIZE,
        )
        drain_cores = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
        self.routing_l1_memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(drain_cores, [self.routed_tokens, TOP_K], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # DRAM-sharded decode matmul configs. Every K=2560 linear reads the gathered hidden in the five-core
        # width-sharded layout the all-gather writes; the router's 16 logit tiles land four per core on four cores, and
        # the shared chain stays on that grid (the down input's 160-column K is one tile per core).
        local_intermediate = LOCAL_INTERMEDIATE_SIZE
        cores = grids.MOE_STORAGE_CORES  # the first model's five (x, 0) cores
        self.hidden_act_memory_config, self.router_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, ROUTED_EXPERTS, num_cores=cores
        )
        _, self.shared_gate_up_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, local_intermediate, num_cores=cores
        )
        self.shared_intermediate_memory_config, self.shared_down_program_config = dram_sharded_matmul_configs(
            mesh_device, local_intermediate, HIDDEN_SIZE, num_cores=cores
        )
        _, self.shared_scalar_program_config = dram_sharded_matmul_configs(mesh_device, HIDDEN_SIZE, 1, num_cores=cores)
        _, self.shared_gate_up_scalar_program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN_SIZE, fused.shared_expert.CAT_WIDTH, num_cores=cores
        )
        # The gathered hidden lands in the five-core shard the dense linears read; the long chunk gathers its four
        # row tiles interleaved and moves each tile into that shard per linear.
        self.hidden_gather_memory_config = (
            self.hidden_act_memory_config if self.row_contract.row_tiles == 1 else ttnn.DRAM_MEMORY_CONFIG
        )

        try:
            mapping = _expert_owner_mapping()
            self.expert_mapping = ttnn.from_torch(
                mapping,
                device=mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.uint16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            if GROUP_CALLS != 1:
                # one mapping per weight slot of every call width; the owner mapping above stays the weighted
                # reduce's (the union)
                self.group_mappings = ()
                self.call_mappings = {}
                for width in CALL_WIDTHS:
                    first = len(self.group_mappings)
                    for slot_mapping in _expert_slot_mappings(TP_SIZE, width):
                        self.group_mappings += (
                            ttnn.from_torch(
                                slot_mapping,
                                device=mesh_device,
                                layout=ttnn.ROW_MAJOR_LAYOUT,
                                dtype=ttnn.uint16,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
                            ),
                        )
                        mesh_contract.validate_tensor(self.group_mappings[-1], placement=TensorPlacement.REPLICATED)
                    self.call_mappings[width] = self.group_mappings[first:]
            # the slots' packed layout (model_experts.layout_kwargs: the padding-free transaction of BFLOAT4_B at the
            # second model's expert shape; nothing at the reference dims, whose call is unchanged)
            layout_kwargs = _memory_config_layout_kwargs(effective_matmul_ring_size(mesh_device))
            self.call_memory_configs = {
                width: ttnn.experimental.get_weight_mem_configs(
                    mesh_device,
                    num_layers=1,
                    experts_per_device=width,
                    hidden_size=HIDDEN_SIZE,
                    intermediate_size=INTERMEDIATE_SIZE,
                    has_bias=False,
                    **layout_kwargs,
                )
                for width in CALL_WIDTHS
            }
            self.expert_memory_configs = self.call_memory_configs[EXPERTS_PER_CALL]
            if local_combine_output is None:
                local_combine_output = allocate_local_combine_output(mesh_device, mesh_contract, self.routed_tokens)
            self.local_combine_output = local_combine_output
            if not self._owns_local_combine_output and (
                _shape(self.local_combine_output) != (TOP_K, self.routed_tokens, HIDDEN_SIZE)
                or self.local_combine_output.dtype != ttnn.bfloat16
                or self.local_combine_output.layout != ttnn.ROW_MAJOR_LAYOUT
            ):
                raise RuntimeError(
                    f"MoE local combine buffer must be ROW_MAJOR BF16 {(TOP_K, self.routed_tokens, HIDDEN_SIZE)}, got "
                    f"{self.local_combine_output.layout} {self.local_combine_output.dtype} "
                    f"{_shape(self.local_combine_output)}"
                )
            mesh_contract.validate_tensor(self.expert_mapping, placement=TensorPlacement.REPLICATED)
            mesh_contract.validate_tensor(self.local_combine_output, placement=TensorPlacement.LOCAL_PARTIAL)
            if self.moe_post_fused or self.slab_reduce_fused:
                # device d's [1, 512] expert owner row (the post / slab reduce programs have no mesh coordinate)
                self.expert_owner = ttnn.from_torch(
                    fused.moe_post.owner_rows(MESH_SHAPE[1]),
                    device=mesh_device,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    dtype=ttnn.uint16,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
                )
                mesh_contract.validate_tensor(self.expert_owner, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=0)
            if self.block_slab:
                self.block_instance = Qwen38TTNNMoE(
                    mesh_device,
                    mesh_contract,
                    weights,
                    tt_ccl=tt_ccl,
                    collective_topology=collective_topology,
                    rows=LONG_PREFILL_CHUNK_ROWS,
                    synchronization_policy=synchronization_policy,
                    local_combine_output=self.local_combine_output,
                    prefill_dense=self.prefill_dense,
                )
        except BaseException as initialization_error:
            try:
                self.release_owned_buffers()
            except BaseException as cleanup_error:
                raise RuntimeError(
                    f"MoE owned-buffer initialization failed and cleanup also failed: {cleanup_error}"
                ) from initialization_error
            raise

    def release_owned_buffers(self) -> None:
        """Retry-safe release of this row instance's two private buffers (router/shared weights are borrowed).

        Each successful release clears its attribute, so a later call retries only a still-owned tensor.
        """

        if self._poisoned_error is not None:
            raise RuntimeError(
                "cannot release MoE buffers after an asynchronous forward failure; "
                "live device owners are retained for process/mesh teardown"
            ) from self._poisoned_error

        failures: list[tuple[str, BaseException]] = []
        if getattr(self, "block_instance", None) is not None:
            try:
                self.block_instance.release_owned_buffers()
            except BaseException as error:
                failures.append(("block_instance", error))
            else:
                self.block_instance = None
        for name in ("host_routed_pad", "host_routed_input"):
            tensor = getattr(self, name, None)
            if tensor is None:
                continue
            try:
                ttnn.deallocate(tensor)
            except BaseException as error:
                failures.append((name, error))
            else:
                setattr(self, name, None)
        while self.group_mappings:
            try:
                ttnn.deallocate(self.group_mappings[-1])
            except BaseException as error:
                failures.append(("group_mappings", error))
                break
            self.group_mappings = self.group_mappings[:-1] or None
        if not self.group_mappings:
            self.call_mappings = None
        for name in ("expert_mapping", "local_combine_output", "expert_owner"):
            tensor = getattr(self, name, None)
            if tensor is None:
                continue
            try:
                if name != "local_combine_output" or self._owns_local_combine_output:
                    ttnn.deallocate(tensor)
            except BaseException as error:
                failures.append((name, error))
            else:
                setattr(self, name, None)
        self._owned_buffers_released = (
            self.expert_mapping is None
            and self.local_combine_output is None
            and self.expert_owner is None
            and not self.group_mappings
        )
        if failures:
            names = ", ".join(name for name, _error in failures)
            raise RuntimeError(f"failed to release MoE instance-owned buffer(s): {names}") from failures[0][1]

    def _require_owned_buffers(self) -> None:
        if self._poisoned_error is not None:
            raise RuntimeError(
                "MoE instance is poisoned after an asynchronous forward failure"
            ) from self._poisoned_error
        names = ("expert_mapping", "local_combine_output") + (
            ("expert_owner",) if self.moe_post_fused or self.slab_reduce_fused else ()
        )
        missing = tuple(name for name in names if getattr(self, name, None) is None)
        if self._owned_buffers_released or missing:
            raise RuntimeError(f"MoE instance-owned buffers are unavailable: {missing or 'released'}")

    def _synchronize_stage(self, stage: str) -> None:
        """Apply the configured policy at one named dependency boundary."""

        if stage not in MOE_STAGE_FENCES:
            raise ValueError(f"unknown production MoE stage fence {stage!r}")
        if self.synchronization_policy is Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC:
            return
        if self.synchronization_policy is Qwen38TTNNMoESyncPolicy.CORRECTNESS_FENCED:
            ttnn.synchronize_device(self.mesh_device)
            return
        raise RuntimeError(f"unknown MoE synchronization policy {self.synchronization_policy!r}")

    def _retain_async_failure_owners(self, error: BaseException, *owners: Any) -> None:
        """Poison the instance and retain every live wrapper through teardown."""

        if self._poisoned_error is None:
            self._poisoned_error = error
        retained_ids = {id(owner) for owner in self._poisoned_device_owners}
        for owner in owners:
            if owner is None or id(owner) in retained_ids:
                continue
            self._poisoned_device_owners.append(owner)
            retained_ids.add(id(owner))

    def fused_gather_memory_config(self, rows: int):
        """Where this module's gather of its ``rows`` input rows lands (one tile only): the fused GR read's
        ``gather_into`` fills it there (``_all_gather_hidden`` takes it)."""

        if TP_SIZE == 1 or self.row_contract.row_tiles != 1 or rows != self.row_contract.hidden_sharded[2]:
            return None
        return self.hidden_gather_memory_config

    def _all_gather_hidden(self, hidden_sharded):
        if _shape(hidden_sharded) != self.row_contract.hidden_sharded:
            raise ValueError(
                f"hidden_sharded must have local shape {self.row_contract.hidden_sharded} on every coordinate; "
                f"got {_shape(hidden_sharded)}"
            )
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        # Written in the dense linears' five-core layout; the routed untilize
        # reads the same shard, so the tensor stays allocated through the layer
        # (32 KB per core).  The long chunk's four row tiles are gathered
        # interleaved and moved into that layout one tile at a time per linear.
        if TP_SIZE == 1:
            # one device holds the whole hidden: no collective, a private copy in the gathered layout (forward frees
            # it) labelled replicated
            full_hidden = ttnn.to_memory_config(hidden_sharded, self.hidden_gather_memory_config)
            if same_buffer(full_hidden, hidden_sharded):
                full_hidden = ttnn.clone(hidden_sharded, memory_config=self.hidden_gather_memory_config)
            fused.program.stamp_topology(full_hidden, hidden_sharded)
        else:
            # the fused GR read that produced these rows may have gathered them already (fused/gr_read gather_into)
            full_hidden = fused.gr_read.take_gathered(hidden_sharded, self.hidden_gather_memory_config)
            if full_hidden is None:
                full_hidden = ttnn.all_gather(
                    hidden_sharded,
                    dim=3,
                    cluster_axis=EP_AXIS,
                    memory_config=self.hidden_gather_memory_config,
                )
        self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise RuntimeError(
                f"hidden all-gather produced {_shape(full_hidden)}, expected {self.row_contract.full_hidden}"
            )
        return full_hidden

    def _route(self, full_hidden, *, hidden_tiles=None, phase_observer=None) -> Qwen38TTNNRouting:
        if phase_observer is None:
            phase_observer = _ignore_phase
        # The router is a DRAM-sharded decode linear (one row tile per call). The long chunk runs it per row tile,
        # concatenates the four FP32 logit tiles and runs the softmax, top-k and normalization once on 128 rows; every
        # tail op is per row, so row j sees the 32-row form's programs on the same values.
        if self.slab:
            hidden_tiles = []
        elif self.row_contract.row_tiles == 1:
            hidden_tiles = [full_hidden]
        elif hidden_tiles is None or len(hidden_tiles) != self.row_contract.row_tiles:
            raise ValueError(f"the long chunk's router needs its {self.row_contract.row_tiles} hidden row tiles")
        phase_observer("before-router-logits")
        logits_tiles = []
        for hidden_tile in hidden_tiles:
            logits_ws = ttnn.linear(
                hidden_tile,
                self.weights.router,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.router_program_config,
                compute_kernel_config=self.compute_config,
                **self._router_out,
            )
            if self.routing_in_l1:
                return self._route_into_shards(logits_ws, phase_observer)
            # The reference evaluates the router softmax in FP32 although the projection is BF16: the drain of the
            # router's L1 shard widens the logits exactly, FP32 is kept through top-k renormalization, and only the
            # selected scores go back to BF16 for moe_compute.
            logits_tiles.append(ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.float32))
            _deallocate(logits_ws)
        expected_logits = (1, 1, self.rows, ROUTED_EXPERTS)
        logits = self._slab_router_logits(full_hidden) if self.slab else logits_tiles[0]
        if self.row_contract.row_tiles != 1:
            if not self.slab:  # the long chunk's four tiles; the slab's logits are one tensor already
                logits = ttnn.concat(logits_tiles, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                _deallocate(*logits_tiles)
        self.mesh_contract.validate_tensor(logits, placement=TensorPlacement.REPLICATED)
        if _shape(logits) != expected_logits or logits.dtype != ttnn.float32:
            raise RuntimeError(
                f"router produced {_shape(logits)} {logits.dtype}, expected {expected_logits} {ttnn.float32}"
            )
        phase_observer("after-router-logits")

        phase_observer("before-router-topk")
        if self._route_tail is not None:
            scores_rm, indices_rm = self._route_tail(logits, top_k=TOP_K, compute_kernel_config=self.compute_config)
            _deallocate(logits)
            if _shape(scores_rm) != self.row_contract.routing or _shape(indices_rm) != self.row_contract.routing:
                raise RuntimeError(
                    f"router tail shapes must be {self.row_contract.routing}, got scores={_shape(scores_rm)} "
                    f"indices={_shape(indices_rm)}"
                )
            self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
            self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
            phase_observer("after-router-topk")
            return Qwen38TTNNRouting(scores_rm, indices_rm, None)
        if fused.router_tail.TOPK_FIRST:
            # the top-k of the raw logits, then the softmax over the k winners (fused/router_tail.topk_softmax_chain:
            # the router tail's composed chain, so the long chunk and the slab route as the one-tile form does)
            normalized_fp32, indices = fused.router_tail.topk_softmax_chain(
                logits, top_k=TOP_K, compute_kernel_config=self.compute_config, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            _deallocate(logits)
        else:
            probabilities = ttnn.softmax(
                logits,
                dim=-1,
                numeric_stable=True,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            _deallocate(logits)
            scores, indices = ttnn.topk(
                probabilities,
                k=TOP_K,
                dim=-1,
                largest=True,
                sorted=True,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            _deallocate(probabilities)
            denominator = ttnn.sum(
                scores,
                dim=-1,
                keepdim=True,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                compute_kernel_config=self.compute_config,
            )
            normalized_fp32 = ttnn.div(scores, denominator, memory_config=ttnn.L1_MEMORY_CONFIG)
            _deallocate(scores, denominator)
        normalized = ttnn.typecast(normalized_fp32, ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        _deallocate(normalized_fp32)
        dram = ttnn.DRAM_MEMORY_CONFIG
        tiles = None
        if self.routed_calls != 1 and not self.slab:
            # The per-tile routed stream reads the 32-row program's ROW_MAJOR routing per tile: whole 32-row
            # tiles sliced from the TILE results (the same values; literal bounds), converted as the 32-row form
            # converts them.  The 128-row-block slab slices its ROW_MAJOR routing rows per block instead.
            tiles = tuple(
                self._routing_rows(normalized_tile, indices_tile)
                for normalized_tile, indices_tile in zip(
                    dram_sharded_row_tiles(normalized, None), dram_sharded_row_tiles(indices, None)
                )
            )
        scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        _deallocate(normalized, indices)
        if indices_rm.dtype != ttnn.uint16:
            converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=dram)
            _deallocate(indices_rm)
            indices_rm = converted
        if _shape(scores_rm) != self.row_contract.routing or _shape(indices_rm) != self.row_contract.routing:
            raise RuntimeError(
                f"router top-k shapes must be {self.row_contract.routing}, got scores={_shape(scores_rm)} "
                f"indices={_shape(indices_rm)}"
            )
        self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        return Qwen38TTNNRouting(scores_rm, indices_rm, tiles)

    def _expert_slots(self, packed_w0_w1, packed_w2) -> tuple[tuple[Any, Any], ...]:
        """The layer's routed weights as ``512 / TP / width`` (w0_w1, w2) weight slots of one call width (128, or 256
        off TP4; read from the slots), validated: a tensor pair (one slot) or two equal-length tuples; each slot
        EXPERT_SHARDED on dim 2 with ``width`` local experts, BF4, the live ring's memory config of that width (a
        caller-streamed slot must have the resident spec: moe_compute's cached program keeps the bank table of its first
        call), and no buffer in two input slots."""

        if isinstance(packed_w0_w1, (tuple, list)) or isinstance(packed_w2, (tuple, list)):
            if (
                not isinstance(packed_w0_w1, (tuple, list))
                or not isinstance(packed_w2, (tuple, list))
                or len(packed_w0_w1) != len(packed_w2)
            ):
                raise ValueError(
                    "routed experts must be one (w0_w1, w2) pair or two equal-length tuples of group slots"
                )
            slots = tuple(zip(packed_w0_w1, packed_w2))
        else:
            slots = ((packed_w0_w1, packed_w2),)
        first_shape = _shape(slots[0][0])
        width = first_shape[2] if len(first_shape) >= 3 else None
        if width not in CALL_WIDTHS:
            raise RuntimeError(
                f"packed_w0_w1 slot 0 must expose {' or '.join(map(str, CALL_WIDTHS))} local experts with dimension 2 "
                f"sharded across the mesh, got {first_shape}"
            )
        calls = EXPERTS_PER_DEVICE // width
        if len(slots) != calls:
            raise ValueError(
                f"TP{TP_SIZE} runs {calls} moe_compute call(s) of {width} experts per layer; got {len(slots)} weight "
                "slot(s)"
            )
        tensors = []
        for slot, (w0_w1, w2) in enumerate(slots):
            for name, tensor in (("packed_w0_w1", w0_w1), ("packed_w2", w2)):
                self.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
                shape = _shape(tensor)
                # A TTNN mesh tensor exposes its coordinate-local logical shape; topology supplies the global
                # composition.  Requiring the width here plus PlacementShard(dim=2) proves one slot's experts per
                # device and rejects a replicated 512-expert cache.
                if len(shape) < 3 or shape[2] != width:
                    raise RuntimeError(
                        f"{name} slot {slot} must expose exactly {width} local experts with dimension 2 "
                        f"sharded across the mesh, got {shape}"
                    )
                if tensor.dtype not in ROUTED_EXPERT_DTYPES:
                    raise RuntimeError(
                        f"routed expert tensors must be {' or '.join(map(str, ROUTED_EXPERT_DTYPES))}, got {tensor.dtype}"
                    )
                expected = None
                configs = (
                    self.call_memory_configs.get(width)
                    if self.call_memory_configs is not None
                    else self.expert_memory_configs if width == EXPERTS_PER_CALL else None
                )
                if configs is not None:
                    expected = getattr(configs, "w0_w1" if name == "packed_w0_w1" else "w2")
                if expected is not None and tensor.memory_config() != expected:
                    raise RuntimeError(
                        f"{name} slot {slot} memory config differs from the live ring's {width}-expert spec"
                    )
                tensors.append(tensor)
        for index, tensor in enumerate(tensors):
            if any(same_buffer(tensor, other) for other in tensors[:index]):
                raise RuntimeError("one routed weight buffer is passed in two moe_compute input slots")
        return slots

    def _call_mappings(self, slots) -> tuple[Any, ...]:
        """The moe_compute mappings of these weight slots' call width (the owner mapping for TP4's one call)."""

        if not self.group_mappings:
            return (self.expert_mapping,)
        shape = _shape(slots[0][0])
        width = shape[2] if len(shape) >= 3 else None
        if self.call_mappings is None or width not in self.call_mappings:
            raise RuntimeError(f"no moe_compute mappings for {width}-expert weight slots at TP{TP_SIZE}")
        return self.call_mappings[width]

    def _moe_compute(self, sparse_input, indices_l1, scores_l1, packed_w0_w1, packed_w2, *, mappings=None):
        """This instance's moe_compute calls on the local output path, one per weight slot (each with its slot's
        mapping, all into the one combine buffer): returns the combine buffer (slot 5 of the six outputs) and frees
        the other slots. ``mappings`` (M5 C1's cache slot): the calls' mappings instead of the width's."""

        if isinstance(packed_w0_w1, (tuple, list)):
            slots = tuple(zip(packed_w0_w1, packed_w2))
        else:
            slots = ((packed_w0_w1, packed_w2),)
        if mappings is None:
            mappings = self._call_mappings(slots)
        if len(slots) != len(mappings):
            raise RuntimeError(f"{len(slots)} routed weight slot(s) for {len(mappings)} group mapping(s)")
        combine = None
        for mapping, (slot_w0_w1, slot_w2) in zip(mappings, slots):
            combine = self._moe_compute_call(sparse_input, indices_l1, scores_l1, mapping, slot_w0_w1, slot_w2)
        return combine

    def _moe_compute_call(self, sparse_input, indices_l1, scores_l1, expert_mapping, packed_w0_w1, packed_w2):
        outputs = ttnn.experimental.moe_compute(
            sparse_input,
            indices_l1,
            scores_l1,
            expert_mapping,
            packed_w0_w1,
            packed_w2,
            layer_id=0,
            output_height_shard_dim=self.output_height_shard_dim,
            intermediate_size=INTERMEDIATE_SIZE,
            has_bias=False,
            cluster_axis=LOCAL_COMBINE_AXIS,
            topology=None,
            num_links=None,
            mux_core_range_set=None,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            optional_output_tensor=self.local_combine_output,
            optional_cross_device_semaphore=None,
            activation_type=MoEActivationFunction.SILU,
            compute_only=False,
            num_shared_experts_per_device=0,
            fp32_dest_acc_en=True,
            **routed_fidelity_kwargs(packed_w0_w1),
            # only the combine output (slot 5) is read: the expert rows path skips writing slots 0-4
            placement_outputs=False,
        )
        # Slot 5 matched by buffer: while a graph capture runs, ttnn gives an op's outputs new tensor ids.
        if len(outputs) != 6 or not same_buffer(outputs[5], self.local_combine_output):
            raise RuntimeError("local moe_compute did not return the persistent six-slot output")
        # Slots 3/4 alias one L1 backing buffer; freeing slot 4 releases it.
        _deallocate(outputs[0], outputs[1], outputs[2], outputs[4])
        if TP_SIZE != 4:
            # off the 1x4 line the op labels its output with the weights' expert sharding; the combine buffer is a
            # per-device partial with replicated metadata, as allocated
            fused.program.stamp_topology(outputs[5], self.local_combine_output)
        return outputs[5]

    def admit_slab_call(self, packed_w0_w1, packed_w2) -> bool:
        """Whether moe_compute takes this slab's rows in one call, asked before any slab work.

        Runs the slab's own call on stand-in inputs under a NO_DISPATCH graph capture so the op's validation decides;
        the answer and a refusal's reason are logged with the slab form they select (one call per layer, or 128-row
        blocks). The capture is process-global: no other thread may run ttnn work meanwhile."""

        if not self.slab or self.block_slab:
            raise ValueError(
                f"the one-call admission is a one-call slab instance's, not a {self.rows}-row instance's of "
                f"{self.routed_tokens} tokens per call"
            )
        if ttnn.graph.is_graph_capture_active():
            raise RuntimeError(
                "the slab call admission cannot run inside another graph capture: the outer capture's run mode, not "
                "NO_DISPATCH, would decide whether moe_compute dispatches"
            )
        logger.info(
            f"asking moe_compute whether it takes the {self.rows}-row slab in one call (tt-metal logs a refusal at "
            "critical level)"
        )
        mesh, routing_shape = self.mesh_device, ttnn.Shape(list(self.row_contract.moe_routing))
        refusal = None
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        try:
            inputs = (
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(self.row_contract.moe_sparse_input)),
                    ttnn.bfloat16,
                    ttnn.ROW_MAJOR_LAYOUT,
                    mesh,
                    ttnn.DRAM_MEMORY_CONFIG,
                ),
                ttnn.allocate_tensor_on_device(
                    routing_shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, self.routing_l1_memory_config
                ),
                ttnn.allocate_tensor_on_device(
                    routing_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, self.routing_l1_memory_config
                ),
            )
            for tensor in inputs:
                fused.program.stamp_topology(tensor, self.local_combine_output)  # replicated, as the slab's are
            try:
                self._moe_compute(*inputs, packed_w0_w1, packed_w2)
            except RuntimeError as error:
                if not str(error).startswith(("TT_FATAL @ ", "TT_THROW @ ")):
                    raise  # not the op's refusal: the model's own checks and binding errors stay errors
                refusal = error
            _deallocate(*inputs)
        finally:
            ttnn.graph.end_graph_capture()
        if refusal is None:
            logger.info(f"the {self.rows}-row prefill slab routes its experts in one moe_compute call per layer")
            return True
        text = str(refusal)
        reason = text.partition("info:\n")[2].partition("\n")[0] or text.partition("\n")[0]  # a TT_FATAL's info
        calls = self.rows // LONG_PREFILL_CHUNK_ROWS
        logger.warning(
            f"the {self.rows}-row prefill slab routes its experts in {calls} moe_compute calls of "
            f"{LONG_PREFILL_CHUNK_ROWS} tokens per layer: moe_compute refuses its one {self.rows}-token call ({reason})"
        )
        return False

    def _routed_partial(
        self,
        full_hidden,
        routing: Qwen38TTNNRouting,
        packed_w0_w1,
        packed_w2,
        *,
        phase_observer=None,
        cache: "Qwen38ExpertCacheSlot | None" = None,
    ):
        """``cache`` (M5 C1): ``packed_w0_w1`` / ``packed_w2`` are its slot; its mapping drives the call and the
        weighted reduce, and the combine is always cleared (only the cached k slots are written)."""
        if phase_observer is None:
            phase_observer = _ignore_phase
        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise ValueError(f"routed MoE input must be {self.row_contract.full_hidden}, got {_shape(full_hidden)}")
        if _shape(routing.indices) != self.row_contract.routing or _shape(routing.scores) != self.row_contract.routing:
            raise ValueError(
                f"routing must retain external shape {self.row_contract.routing}, got "
                f"scores={_shape(routing.scores)} indices={_shape(routing.indices)}"
            )
        if cache is None:
            self._expert_slots(packed_w0_w1, packed_w2)
        elif self.slab:
            raise ValueError("the expert cache prototype serves the decode and chunk forms, not a slab")

        if self.block_slab:
            return self._routed_partial_blocks(full_hidden, routing, packed_w0_w1, packed_w2, phase_observer)
        if self.routed_calls != 1:
            return self._routed_partial_tiles(
                full_hidden, routing, packed_w0_w1, packed_w2, phase_observer, cache=cache
            )
        phase_observer("before-routed-dispatch")
        # One row keeps the rank-four input; a multi-row instance exposes its rows in dim 1 (moe_compute derives
        # total_tokens from sparse_input.shape[0:2]). The rows are untilized first and reshaped ROW_MAJOR (same bytes).
        sparse_input = ttnn.to_layout(
            full_hidden,
            ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if self.rows != 1:
            # A ROW_MAJOR reshape is a zero-cost view: a new tensor id over the same buffer, so freeing the source would
            # free the rows the view still reads. The source is freed only when the reshape produced its own buffer.
            untilized_rows = sparse_input
            sparse_input = ttnn.reshape(untilized_rows, self.row_contract.moe_sparse_input)
            if not same_buffer(sparse_input, untilized_rows):
                _deallocate(untilized_rows)
        if _shape(sparse_input) != self.row_contract.moe_sparse_input:
            raise RuntimeError(
                f"moe_compute sparse input must be {self.row_contract.moe_sparse_input}, got {_shape(sparse_input)}"
            )
        self.mesh_contract.validate_tensor(sparse_input, placement=TensorPlacement.REPLICATED)

        indices_rank3 = ttnn.reshape(routing.indices, self.row_contract.moe_routing)
        scores_rank3 = ttnn.reshape(routing.scores, self.row_contract.moe_routing)
        indices_l1 = ttnn.to_memory_config(indices_rank3, self.routing_l1_memory_config)
        scores_l1 = ttnn.to_memory_config(scores_rank3, self.routing_l1_memory_config)
        if _shape(indices_l1) != self.row_contract.moe_routing or _shape(scores_l1) != self.row_contract.moe_routing:
            raise RuntimeError(
                f"moe_compute routing must be {self.row_contract.moe_routing}, got "
                f"scores={_shape(scores_l1)} indices={_shape(indices_l1)}"
            )
        if (
            indices_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or indices_l1.dtype != ttnn.uint16
            or indices_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute indices are not RM UINT16 on the exact L1 drain-core shard")
        if (
            scores_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or scores_l1.dtype != ttnn.bfloat16
            or scores_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute scores are not RM BF16 on the exact L1 drain-core shard")
        self.mesh_contract.validate_tensor(indices_l1, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(scores_l1, placement=TensorPlacement.REPLICATED)
        phase_observer("after-routed-dispatch")

        # Local combine writes only owned k slots; clear every invocation so a masked 0 * uninitialized NaN cannot
        # poison fast-reduce. The long chunk's shared buffer and the slab's buffer are zero at allocation and only ever
        # hold finite expert outputs (unowned slots are multiplied by an exact 0), so they skip the fill.
        if (self.rows != LONG_PREFILL_CHUNK_ROWS and not self.slab) or cache is not None:
            zeroed = ttnn.fill(self.local_combine_output, 0.0, output_tensor=self.local_combine_output)
            if zeroed.tensor_id != self.local_combine_output.tensor_id:
                raise RuntimeError("ttnn.fill did not update the persistent local-combine buffer in place")

        phase_observer("before-moe-compute-launch")
        combine = self._moe_compute(
            sparse_input,
            indices_l1,
            scores_l1,
            packed_w0_w1,
            packed_w2,
            mappings=None if cache is None else (cache.mapping,),
        )
        phase_observer("after-moe-compute-launch")
        self.mesh_contract.validate_tensor(combine, placement=TensorPlacement.LOCAL_PARTIAL)
        if _shape(combine) != self.row_contract.local_combine:
            raise RuntimeError(f"local combine produced {_shape(combine)}, expected {self.row_contract.local_combine}")

        _deallocate(sparse_input, indices_l1, scores_l1)
        if self.slab:
            return self._weighted_reduce_slab_blocks(combine, full_hidden, routing, phase_observer)
        phase_observer("before-selective-reduce")
        local_stack = ttnn.unsqueeze(combine, dim=1)
        if _shape(local_stack) != self.row_contract.fast_reduce_input:
            raise RuntimeError(
                f"weighted-reduce input must be {self.row_contract.fast_reduce_input}, got {_shape(local_stack)}"
            )
        if self.rows == LONG_PREFILL_CHUNK_ROWS:
            # The combine tilized as one [1280, 2560] tile grid (the tilize spreads its 40 tile rows over the grid) and
            # viewed back as the reduce's [10, 1, 128, 2560] (the same tile order; the view owns the buffer).
            combine_flat = ttnn.to_layout(
                ttnn.reshape(combine, (TOP_K * self.rows, HIDDEN_SIZE)),
                ttnn.TILE_LAYOUT,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                pad_value=0.0,
            )
            local_stack_tiled = ttnn.experimental.view(combine_flat, self.row_contract.fast_reduce_input)
        else:
            local_stack_tiled = ttnn.to_layout(
                local_stack, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
            )
        # Preserve the externally visible [1,1,rows,10] routing tensor.  The
        # fused reducer independently treats score dim 0 as the token count.
        fast_reduce_scores = routing.scores
        if self.rows != 1:
            fast_reduce_scores = ttnn.reshape(routing.scores, self.row_contract.fast_reduce_scores)
        if _shape(fast_reduce_scores) != self.row_contract.fast_reduce_scores:
            raise RuntimeError(
                f"fast-reduce scores must be {self.row_contract.fast_reduce_scores}, "
                f"got {_shape(fast_reduce_scores)}"
            )
        fast_outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
            local_stack_tiled,
            routing.indices,
            self.expert_mapping if cache is None else cache.mapping,
            reduce_dim=0,
            split_size=HIDDEN_SIZE,
            cluster_axis=LOCAL_COMBINE_AXIS,
            output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
            scores_tensor=fast_reduce_scores,
            num_shared_experts=0,
            shared_expert_scale=1.0,
            compute_kernel_config=self.compute_config,
        )
        _deallocate(local_stack_tiled)
        if len(fast_outputs) != 1 or _shape(fast_outputs[0]) != self.row_contract.full_hidden:
            raise RuntimeError(
                f"weighted routed reduce must return one {self.row_contract.full_hidden} partial, got "
                f"{tuple(_shape(item) for item in fast_outputs)}"
            )
        self.mesh_contract.validate_tensor(fast_outputs[0], placement=TensorPlacement.LOCAL_PARTIAL)
        phase_observer("after-selective-reduce")
        return fast_outputs[0]

    def _weighted_reduce_slab_blocks(self, combine, full_hidden, routing: Qwen38TTNNRouting, phase_observer):
        """The slab's weighted reduce, ``SLAB_REDUCE_BLOCK_ROWS`` rows at a time: each block's pages (a
        k-strided ROW_MAJOR slice of the ``[10, rows, 2560]`` buffer) tilized and viewed as the reduce's
        ``[10, 1, block, 2560]``, with the block's scores and indices; the partials concatenated."""

        phase_observer("before-selective-reduce")
        if self.slab_reduce_fused and fused.moe_slab_reduce.admits(combine, routing.scores, routing.indices):
            partial = fused.moe_slab_reduce.moe_slab_reduce(
                combine, routing.scores, routing.indices, owner=self.expert_owner
            )
            self.mesh_contract.mark_local_partial(
                partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
            )
            phase_observer("after-selective-reduce")
            return partial
        dram = ttnn.DRAM_MEMORY_CONFIG
        block = SLAB_REDUCE_BLOCK_ROWS
        # A slab of exactly one block has no sub-range: ``ttnn.slice`` over the full extent and ``ttnn.concat`` of one
        # tensor return their input, so the block's pages are the persistent combine buffer and its scores / indices
        # the routing's own tensors; only what this method created is released.
        one_block = self.rows == block
        partials = []
        for start in range(0, self.rows, block):
            pages = (
                combine
                if one_block
                else ttnn.slice(combine, (0, start, 0), (TOP_K, start + block, HIDDEN_SIZE), memory_config=dram)
            )
            stack = ttnn.experimental.view(
                ttnn.to_layout(
                    ttnn.reshape(pages, (TOP_K * block, HIDDEN_SIZE)),
                    ttnn.TILE_LAYOUT,
                    memory_config=dram,
                    pad_value=0.0,
                ),
                (TOP_K, 1, block, HIDDEN_SIZE),
            )
            scores = (
                routing.scores
                if one_block
                else ttnn.slice(routing.scores, (0, 0, start, 0), (1, 1, start + block, TOP_K), memory_config=dram)
            )
            indices = (
                routing.indices
                if one_block
                else ttnn.slice(routing.indices, (0, 0, start, 0), (1, 1, start + block, TOP_K), memory_config=dram)
            )
            fast_outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
                stack,
                indices,
                self.expert_mapping,
                reduce_dim=0,
                split_size=HIDDEN_SIZE,
                cluster_axis=LOCAL_COMBINE_AXIS,
                output_memory_config=dram,
                scores_tensor=ttnn.reshape(scores, (block, 1, 1, TOP_K)),
                num_shared_experts=0,
                shared_expert_scale=1.0,
                compute_kernel_config=self.compute_config,
            )
            _deallocate(stack, *(() if one_block else (pages, scores, indices)))
            if len(fast_outputs) != 1 or _shape(fast_outputs[0]) != (1, 1, block, HIDDEN_SIZE):
                raise RuntimeError(
                    f"weighted routed reduce of a {block}-row block must return one (1, 1, {block}, {HIDDEN_SIZE}) "
                    f"partial, got {tuple(_shape(item) for item in fast_outputs)}"
                )
            partials.append(fast_outputs[0])
        if one_block:
            partial = partials[0]  # ttnn.concat of one tensor would return it (an alias): the partial IS the result
        else:
            partial = ttnn.concat(partials, dim=2, memory_config=dram)
            _deallocate(*partials)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("after-selective-reduce")
        return partial

    def _routed_local_sum(
        self,
        full_hidden,
        routing: Qwen38TTNNRouting,
        packed_w0_w1,
        packed_w2,
        shared,
        *,
        phase_observer,
        sparse_rows=None,
        cache: "Qwen38ExpertCacheSlot | None" = None,
    ):
        """The fused post form (``moe_post``, a default): ``moe_compute`` on the routing rows (in the drain-core
        shards already when the fused tail wrote them there), then one program for the weighted reduce of the owned
        slots, the shared partial's ``x sigmoid`` (a ``Qwen38TTNNSharedPartial``) and the partial add; no fill, no
        tilize, no copies.  Returns the layer's local sum ``[1, 1, rows, 2560]``."""

        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise ValueError(f"routed MoE input must be {self.row_contract.full_hidden}, got {_shape(full_hidden)}")
        routing_shape = self.row_contract.moe_routing if self.routing_in_l1 else self.row_contract.routing
        if _shape(routing.indices) != routing_shape or _shape(routing.scores) != routing_shape:
            raise ValueError(
                f"routing must retain shape {routing_shape}, got scores={_shape(routing.scores)} "
                f"indices={_shape(routing.indices)}"
            )
        if cache is None:
            self._expert_slots(packed_w0_w1, packed_w2)
        phase_observer("before-routed-dispatch")
        # The untilize reads the width-sharded hidden at any row count; several rows then take the ROW_MAJOR view
        # moe_compute counts (dims 0 x 1), with no un-sharding of the tiles first.
        if sparse_rows is None:
            sparse_input = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        else:
            sparse_input = sparse_rows  # the MoE dense composite's untilize (the same rows, one program earlier)
        if self.rows != 1:
            sparse_input = ttnn.reshape(sparse_input, self.row_contract.moe_sparse_input)
        if _shape(sparse_input) != self.row_contract.moe_sparse_input:
            raise RuntimeError(
                f"moe_compute sparse input must be {self.row_contract.moe_sparse_input}, got {_shape(sparse_input)}"
            )
        self.mesh_contract.validate_tensor(sparse_input, placement=TensorPlacement.REPLICATED)
        if self.routing_in_l1:
            indices_l1, scores_l1 = routing.indices, routing.scores
        else:
            indices_l1 = ttnn.to_memory_config(
                ttnn.reshape(routing.indices, self.row_contract.moe_routing), self.routing_l1_memory_config
            )
            scores_l1 = ttnn.to_memory_config(
                ttnn.reshape(routing.scores, self.row_contract.moe_routing), self.routing_l1_memory_config
            )
        self._check_routing_shards(indices_l1, scores_l1)
        phase_observer("after-routed-dispatch")
        phase_observer("before-moe-compute-launch")
        combine = self._moe_compute(
            sparse_input,
            indices_l1,
            scores_l1,
            packed_w0_w1,
            packed_w2,
            mappings=None if cache is None else (cache.mapping,),
        )
        phase_observer("after-moe-compute-launch")
        self.mesh_contract.validate_tensor(combine, placement=TensorPlacement.LOCAL_PARTIAL)
        if _shape(combine) != self.row_contract.local_combine:
            raise RuntimeError(f"local combine produced {_shape(combine)}, expected {self.row_contract.local_combine}")
        if sparse_rows is None or not same_buffer(sparse_input, sparse_rows):
            # own rows or a copying reshape; a view of the caller's rows shares their buffer and the caller frees it
            _deallocate(sparse_input)
        if not self.routing_in_l1:
            _deallocate(indices_l1, scores_l1)
        phase_observer("before-selective-reduce")
        if isinstance(shared, Qwen38TTNNSharedPartial):
            shared_partial, sigmoid = shared.partial, shared.sigmoid
        else:
            shared_partial, sigmoid = shared, None
        local_sum = fused.moe_post.moe_post(
            combine,
            routing.scores,
            routing.indices,
            self.expert_owner if cache is None else cache.owner,
            shared_partial,
            sigmoid=sigmoid,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if _shape(local_sum) != self.row_contract.full_hidden:
            raise RuntimeError(
                f"MoE post program produced {_shape(local_sum)}, expected {self.row_contract.full_hidden}"
            )
        phase_observer("after-selective-reduce")
        return local_sum

    def _dense_composite(self, full_hidden, phase_observer):
        """The MoE dense composite (``moe_dense`` in the registry): the router linear and its fp32 drain, the shared
        ``[gate | up | scalar]`` linear, then ONE program for the top-k (into the drain-core shards), the shared
        eltwise + down linear and the routed dispatch untilize.  Returns the routing, the shared partial (ungated, with
        its sigmoid tile, for ``moe_post``) and ``moe_compute``'s ROW_MAJOR rows."""

        l1_ws = ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG
        phase_observer("before-router-logits")
        logits_ws = ttnn.linear(
            full_hidden,
            self.weights.router,
            memory_config=l1_ws,
            program_config=self.router_program_config,
            compute_kernel_config=self.compute_config,
            **self._router_out,
        )
        # no fp32 drain: the top-k reads the router's L1 width shard (bf16, or fp32 with router_fp32_logits) by NoC
        # address (fused/router_tail)
        logits = logits_ws
        phase_observer("after-router-logits")
        phase_observer("before-shared-partial")
        gate_up_scalar_ws = ttnn.linear(
            full_hidden,
            self.weights.shared_gate_up_scalar,
            memory_config=l1_ws,
            program_config=self.shared_gate_up_scalar_program_config,
            compute_kernel_config=self.shared_compute_config,
        )
        if _shape(gate_up_scalar_ws) != (1, 1, self.rows, fused.shared_expert.CAT_WIDTH):
            raise RuntimeError(
                f"concatenated shared linear produced {_shape(gate_up_scalar_ws)}, expected "
                f"[1, 1, {self.rows}, {fused.shared_expert.CAT_WIDTH}]"
            )
        phase_observer("before-router-topk")
        routing_shape = ttnn.Shape(list(self.row_contract.moe_routing))
        scores_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        indices_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        fused.program.stamp_topology(scores_l1, full_hidden)
        fused.program.stamp_topology(indices_l1, full_hidden)
        try:
            scores_l1, indices_l1, partial, sigmoid, sparse_rows = fused.moe_dense.moe_dense(
                logits,
                gate_up_scalar_ws,
                self.weights.shared_down,
                full_hidden,
                scores=scores_l1,
                indices=indices_l1,
                top_k=TOP_K,
                compute_kernel_config=self.shared_compute_config,
                partial_memory_config=self.hidden_act_memory_config,
            )
        except BaseException:
            _deallocate(logits, gate_up_scalar_ws, scores_l1, indices_l1)
            raise
        _deallocate(logits, gate_up_scalar_ws)
        self._check_routing_shards(indices_l1, scores_l1)
        self.mesh_contract.validate_tensor(scores_l1, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_l1, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("after-shared-partial")
        return Qwen38TTNNRouting(scores_l1, indices_l1, None), Qwen38TTNNSharedPartial(partial, sigmoid), sparse_rows

    def _check_routing_shards(self, indices_l1, scores_l1) -> None:
        if _shape(indices_l1) != self.row_contract.moe_routing or _shape(scores_l1) != self.row_contract.moe_routing:
            raise RuntimeError(
                f"moe_compute routing must be {self.row_contract.moe_routing}, got "
                f"scores={_shape(scores_l1)} indices={_shape(indices_l1)}"
            )
        if (
            indices_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or indices_l1.dtype != ttnn.uint16
            or indices_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute indices are not RM UINT16 on the exact L1 drain-core shard")
        if (
            scores_l1.layout != ttnn.ROW_MAJOR_LAYOUT
            or scores_l1.dtype != ttnn.bfloat16
            or scores_l1.memory_config() != self.routing_l1_memory_config
        ):
            raise RuntimeError("moe_compute scores are not RM BF16 on the exact L1 drain-core shard")

    def _route_into_shards(self, logits_ws, phase_observer) -> Qwen38TTNNRouting:
        """The fused tail on the router's bf16 L1 width shard, writing its rows into the drain-core shards moe_compute
        reads.

        No fp32 drain: the tail reads the shard by NoC address (a TensorAccessor misreads its upper tiles), and a bf16
        logit unpacks exactly as the drain's widened fp32 copy of it."""

        logits = logits_ws
        phase_observer("after-router-logits")
        phase_observer("before-router-topk")
        routing_shape = ttnn.Shape(list(self.row_contract.moe_routing))
        scores_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        indices_l1 = ttnn.allocate_tensor_on_device(
            routing_shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, self.mesh_device, self.routing_l1_memory_config
        )
        fused.program.stamp_topology(scores_l1, logits_ws)
        fused.program.stamp_topology(indices_l1, logits_ws)
        fused.router_tail.router_tail_into(logits, scores_l1, indices_l1, top_k=TOP_K)
        _deallocate(logits)
        self._check_routing_shards(indices_l1, scores_l1)
        self.mesh_contract.validate_tensor(scores_l1, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_l1, placement=TensorPlacement.REPLICATED)
        phase_observer("after-router-topk")
        return Qwen38TTNNRouting(scores_l1, indices_l1, None)

    def _routing_rows(self, normalized, indices) -> Qwen38TTNNRouting:
        """One row tile's top-k as the 32-row program's ROW_MAJOR BF16 scores and UINT16 indices ``[1,1,32,10]``."""

        scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(normalized, indices)
        if indices_rm.dtype != ttnn.uint16:
            converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(indices_rm)
            indices_rm = converted
        expected = (1, 1, CHUNK_ROWS, TOP_K)
        if _shape(scores_rm) != expected or _shape(indices_rm) != expected:
            raise RuntimeError(
                f"router top-k tile shapes must be {expected}, got scores={_shape(scores_rm)} indices={_shape(indices_rm)}"
            )
        self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
        return Qwen38TTNNRouting(scores_rm, indices_rm)

    @property
    def slab(self) -> bool:
        """A prefill-slab instance (a multiple of 512 rows up to 2048): 2D-multicast dense linears, one routed call on
        the op's local output path with no zero fill (the buffer is zero at allocation and holds only finite expert
        outputs, which the reduce multiplies by an exact 0 where unowned), the reduce in 512-row blocks; or, at 128
        routed tokens per call, one 128-row worker call per 128-row block."""

        return is_slab_rows(self.rows)

    @property
    def block_slab(self) -> bool:
        """A slab that routes its experts one 128-row block per ``moe_compute`` call, through ``block_instance``."""

        return self.slab and self.routed_calls != 1

    def _slab_router_logits(self, full_hidden, rows: int | None = None):
        """The slab's router logits: one 2D-multicast matmul over every row (bf16 out, as the decode linear), widened
        to fp32 for the softmax exactly as the drain of the L1 shard widens them (``router_fp32_logits``: fp32 out of
        the matmul, no widening). ``rows``: a row group's (default the instance's)."""

        # EXACT: the logits pick the ten experts, so the router never takes the prefill dense wide grid
        # (decode_matmul's config, the module's HiFi4 + fp32 config, the per-slab weight copy).
        router_bf16 = prefill_linear(
            full_hidden,
            self.weights.router,
            self._slab_program_config(HIDDEN_SIZE, ROUTED_EXPERTS, exact=True, rows=rows),
            compute_kernel_config=self.compute_config,
            **self._router_out,
        )
        if self.router_fp32_logits:
            return router_bf16  # the linear's fp32 output already (fused/router_tail.FP32_LOGITS): no widening
        widened = ttnn.typecast(router_bf16, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(router_bf16)
        return widened

    def _slab_program_config(self, k: int, n: int, *, exact: bool = False, rows: int | None = None):
        """The slab's 2D-multicast matmul config for one dense linear, built once per (k, n): decode_matmul's config for
        the exact set (``exact=True``: the router), else the prefill dense wide grid. ``rows`` (default the instance's)
        past a slab: a row group's config, the slab's K blocking (prefill_dense.row_group_program_config)."""

        rows = self.rows if rows is None else rows
        configs = self.__dict__.setdefault("_slab_program_configs", {})
        key = (k, n, exact, rows, prefill_dense_module.ROW_GROUP_TUNED)
        if key not in configs:
            if exact:
                config = row_group_program_config(prefill_matmul_program_config, self.mesh_device, rows, k, n)
            else:
                config = self.prefill_dense.program_config(rows, k, n)
            # T13: a row group's config with the tuned K / M blocks (prefill_dense.tuned_row_group_config; the router's
            # compute_config and the shared linears' shared_compute_config have fp32 DEST and no L1 acc: bitwise)
            configs[key] = prefill_dense_module.tuned_row_group_config(
                self.mesh_device,
                config,
                rows,
                k,
                k_cap=ROW_GROUP_ROUTER_K_CAP if exact else ROW_GROUP_K_CAP,
                weight_dtype=self.weights.router.dtype if exact else self.weights.shared_dtype,
                out_dtype=self._router_out.get("dtype") if exact else None,  # fp32 router logits: 4 KB output tiles
            )
        return configs[key]

    def _routed_partial_blocks(self, full_hidden, routing: Qwen38TTNNRouting, packed_w0_w1, packed_w2, phase_observer):
        """The 128-row-block slab's routed stream: the 128-row instance's call (``moe_compute`` on 128 tokens, the
        tilize, the weighted reduce) once per 128-row block of the slab, on the block's rows (a whole-tile slice) and
        its ROW_MAJOR routing rows, through the worker sharing the combine buffer; the partials concatenated."""

        if self.block_instance is None:
            raise RuntimeError("the 128-row-block slab MoE instance has no 128-row worker")
        phase_observer("before-routed-dispatch")
        dram = ttnn.DRAM_MEMORY_CONFIG
        block = LONG_PREFILL_CHUNK_ROWS
        partials = []
        for start in range(0, self.rows, block):
            rows = ttnn.slice(full_hidden, (0, 0, start, 0), (1, 1, start + block, HIDDEN_SIZE), memory_config=dram)
            scores = ttnn.slice(routing.scores, (0, 0, start, 0), (1, 1, start + block, TOP_K), memory_config=dram)
            indices = ttnn.slice(routing.indices, (0, 0, start, 0), (1, 1, start + block, TOP_K), memory_config=dram)
            self.mesh_contract.validate_tensor(rows, placement=TensorPlacement.REPLICATED)
            self.mesh_contract.validate_tensor(scores, placement=TensorPlacement.REPLICATED)
            self.mesh_contract.validate_tensor(indices, placement=TensorPlacement.REPLICATED)
            partials.append(
                self.block_instance._routed_partial(rows, Qwen38TTNNRouting(scores, indices), packed_w0_w1, packed_w2)
            )
            _deallocate(rows, scores, indices)
        phase_observer("after-routed-dispatch")
        partial = ttnn.concat(partials, dim=2, memory_config=dram)
        _deallocate(*partials)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("before-selective-reduce")
        phase_observer("after-selective-reduce")
        return partial

    def _routed_partial_tiles(
        self, full_hidden, routing: Qwen38TTNNRouting, packed_w0_w1, packed_w2, phase_observer, *, cache=None
    ):
        """The routed stream one 32-row tile at a time: the 32-row instance's ``moe_compute`` and weighted reduce
        on each tile (its rows and its ROW_MAJOR routing), the partials concatenated; bitwise the 32-row chunk."""

        if routing.tiles is None or len(routing.tiles) != self.routed_calls:
            raise ValueError(f"the per-tile routed stream needs {self.routed_calls} routing tiles")
        phase_observer("before-routed-dispatch")
        tile_rows = (1, 1, self.routed_tokens, HIDDEN_SIZE)
        sparse_shape = (1, self.routed_tokens, HIDDEN_SIZE)
        routing_shape = (1, self.routed_tokens, TOP_K)
        combine_shape = (TOP_K, self.routed_tokens, HIDDEN_SIZE)
        partials = []
        for rows, tile_routing in zip(dram_sharded_row_tiles(full_hidden, None), routing.tiles):
            if _shape(rows) != tile_rows:
                raise RuntimeError(f"routed tile rows are {_shape(rows)}, expected {tile_rows}")
            sparse_input = ttnn.to_layout(
                ttnn.reshape(rows, sparse_shape), ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            _deallocate(rows)
            if _shape(sparse_input) != sparse_shape:
                raise RuntimeError(f"moe_compute sparse input must be {sparse_shape}, got {_shape(sparse_input)}")
            indices_l1 = ttnn.to_memory_config(
                ttnn.reshape(tile_routing.indices, routing_shape), self.routing_l1_memory_config
            )
            scores_l1 = ttnn.to_memory_config(
                ttnn.reshape(tile_routing.scores, routing_shape), self.routing_l1_memory_config
            )
            if (
                _shape(indices_l1) != routing_shape
                or indices_l1.layout != ttnn.ROW_MAJOR_LAYOUT
                or indices_l1.dtype != ttnn.uint16
                or _shape(scores_l1) != routing_shape
                or scores_l1.layout != ttnn.ROW_MAJOR_LAYOUT
                or scores_l1.dtype != ttnn.bfloat16
            ):
                raise RuntimeError("moe_compute tile routing is not RM UINT16 / BF16 on the exact L1 drain-core shard")
            zeroed = ttnn.fill(self.local_combine_output, 0.0, output_tensor=self.local_combine_output)
            if zeroed.tensor_id != self.local_combine_output.tensor_id:
                raise RuntimeError("ttnn.fill did not update the persistent local-combine buffer in place")
            phase_observer("before-moe-compute-launch")
            combine = self._moe_compute(
                sparse_input,
                indices_l1,
                scores_l1,
                packed_w0_w1,
                packed_w2,
                mappings=None if cache is None else (cache.mapping,),
            )
            phase_observer("after-moe-compute-launch")
            if _shape(combine) != combine_shape:
                raise RuntimeError(f"local combine produced {_shape(combine)}, expected {combine_shape}")
            _deallocate(sparse_input, indices_l1, scores_l1)
            local_stack_tiled = ttnn.to_layout(
                ttnn.unsqueeze(combine, dim=1), ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, pad_value=0.0
            )
            fast_outputs = ttnn.experimental.deepseek_moe_fast_reduce_nc_fused(
                local_stack_tiled,
                tile_routing.indices,
                self.expert_mapping if cache is None else cache.mapping,
                reduce_dim=0,
                split_size=HIDDEN_SIZE,
                cluster_axis=LOCAL_COMBINE_AXIS,
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                scores_tensor=ttnn.reshape(tile_routing.scores, (self.routed_tokens, 1, 1, TOP_K)),
                num_shared_experts=0,
                shared_expert_scale=1.0,
                compute_kernel_config=self.compute_config,
            )
            _deallocate(local_stack_tiled)
            if len(fast_outputs) != 1 or _shape(fast_outputs[0]) != tile_rows:
                raise RuntimeError(
                    f"weighted routed reduce must return one {tile_rows} partial, got "
                    f"{tuple(_shape(item) for item in fast_outputs)}"
                )
            partials.append(fast_outputs[0])
        phase_observer("after-routed-dispatch")
        partial = ttnn.concat(partials, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(*partials)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
        )
        phase_observer("before-selective-reduce")
        phase_observer("after-selective-reduce")
        return partial

    def _shared_partial_slab(self, full_hidden, rows: int | None = None, *, gated: bool = True):
        """The shared-expert chain over every slab row: the linears as 2D-multicast matmuls on interleaved weight
        copies, the activations interleaved (the same element arithmetic as the per-tile form); gate and up run as one
        [gate | up] linear on the resident prefill weight, cut into two whole-tile slices (off TP4: one
        [gate | up | scalar | 0] linear on the decode weight's per-slab copy, cut into gate, up and the scalar).
        ``rows``: a row group's rows (default the instance's). ``gated=False`` (T10) stops before the gate multiply and
        returns (the ungated partial, its ``[1,1,R,1]`` sigmoid gate) for a consumer that multiplies them itself."""

        rows = self.rows if rows is None else rows
        full_hidden_shape = (1, 1, rows, HIDDEN_SIZE)
        dram = ttnn.DRAM_MEMORY_CONFIG
        local_intermediate = LOCAL_INTERMEDIATE_SIZE
        dense = self.prefill_dense
        scalar = None
        if SHARED_MERGED_ONLY:
            # Off TP4: the decode [gate | up | scalar | 0] weight's per-slab interleaved copy, one linear cut into the
            # gate and up slices and the scalar column (no resident prefill sibling, no separate scalar weight).
            gate_up = prefill_linear(
                full_hidden,
                self.weights.shared_gate_up_scalar,
                self._slab_program_config(HIDDEN_SIZE, fused.shared_expert.CAT_WIDTH, rows=rows),
                compute_kernel_config=self.shared_compute_config,
            )
            gate_tiles = local_intermediate // 32
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused.moe_grouped import shared as grouped_shared

            if not gated and shared_rows_fused() and grouped_shared.admits(gate_up, gate_tiles):
                # T10: the slices, silu, multiply and sigmoid as one program (the same instruction sequences)
                intermediate, scalar_gate = grouped_shared.shared_rows(gate_up, gate_tiles=gate_tiles)
                _deallocate(gate_up)
                dense.retag_sharded(intermediate, reference=full_hidden, shard_dim=3)
                fused.program.stamp_topology(scalar_gate, full_hidden)
                partial = prefill_linear(
                    intermediate,
                    self.weights.shared_down,
                    self._slab_program_config(local_intermediate, HIDDEN_SIZE, rows=rows),
                    compute_kernel_config=self.shared_compute_config,
                )
                _deallocate(intermediate)
                self.mesh_contract.mark_local_partial(
                    partial, replicated_reference=full_hidden, expected_shape=full_hidden_shape
                )
                return partial, scalar_gate
            scalar = ttnn.slice(
                gate_up,
                (0, 0, 0, 2 * local_intermediate),
                (1, 1, rows, 2 * local_intermediate + 1),
                memory_config=dram,
            )
            fused.program.stamp_topology(scalar, full_hidden)
        elif dense.resident("shared_gate_up") is None:
            raise RuntimeError(
                "the slab's shared expert needs the resident [gate | up] prefill weight, which the builder attaches "
                "to a target built with enable_prefill_slab"
            )
        else:
            gate_up = dense.fused_linear(
                full_hidden, "shared_gate_up", rows, compute_kernel_config=self.shared_compute_config
            )
        # Literal slice bounds: the captured body admits no host-integer shape op.
        gate = ttnn.slice(gate_up, (0, 0, 0, 0), (1, 1, rows, local_intermediate), memory_config=dram)
        up = ttnn.slice(
            gate_up, (0, 0, 0, local_intermediate), (1, 1, rows, 2 * local_intermediate), memory_config=dram
        )
        _deallocate(gate_up)
        dense.retag_sharded(gate, up, reference=full_hidden, shard_dim=3)
        self.mesh_contract.validate_tensor(gate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        gate_activated = ttnn.silu(gate, memory_config=dram)
        intermediate = ttnn.mul(gate_activated, up, memory_config=dram)
        _deallocate(gate, gate_activated, up)
        partial = prefill_linear(
            intermediate,
            self.weights.shared_down,
            self._slab_program_config(local_intermediate, HIDDEN_SIZE, rows=rows),
            compute_kernel_config=self.shared_compute_config,
        )
        _deallocate(intermediate)
        self.mesh_contract.mark_local_partial(
            partial, replicated_reference=full_hidden, expected_shape=full_hidden_shape
        )
        if scalar is None:
            scalar = prefill_linear(
                full_hidden,
                self.weights.shared_scalar_gate,
                self._slab_program_config(HIDDEN_SIZE, 1, rows=rows),
                compute_kernel_config=self.shared_compute_config,
            )
        self.mesh_contract.validate_tensor(scalar, placement=TensorPlacement.REPLICATED)
        scalar_gate = ttnn.sigmoid(scalar, memory_config=dram)
        if not gated:
            _deallocate(scalar)
            return partial, scalar_gate
        gated_partial = ttnn.mul(partial, scalar_gate, memory_config=dram)
        _deallocate(partial, scalar, scalar_gate)
        self.mesh_contract.mark_local_partial(
            gated_partial, replicated_reference=full_hidden, expected_shape=full_hidden_shape
        )
        return gated_partial

    def _shared_tile_merged(self, hidden_tile, full_hidden, tile_shape):
        """The composed shared chain of one row tile off TP4 (``SHARED_MERGED_ONLY``): the concatenated
        ``[gate | up | scalar | 0]`` linear (the fused form's, the same program config) cut into its whole-tile gate and
        up slices and the scalar column, then the chain's own silu, multiply, down linear, sigmoid and gating multiply
        on them: the gated ``[1, 1, rows, 2560]`` partial in DRAM, bit for bit the separate linears' chain."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        local_intermediate = LOCAL_INTERMEDIATE_SIZE
        rows = tile_shape[2]  # the instance's literal tile rows (the row contract's), not the tensor's shape
        gate_up_scalar_ws = ttnn.linear(
            hidden_tile,
            self.weights.shared_gate_up_scalar,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.shared_gate_up_scalar_program_config,
            compute_kernel_config=self.shared_compute_config,
        )
        # Literal slice bounds per instance (rows, the TP's widths): no host-integer shape op in a captured body.
        gate = ttnn.slice(gate_up_scalar_ws, (0, 0, 0, 0), (1, 1, rows, local_intermediate), memory_config=dram)
        up = ttnn.slice(
            gate_up_scalar_ws, (0, 0, 0, local_intermediate), (1, 1, rows, 2 * local_intermediate), memory_config=dram
        )
        scalar = ttnn.slice(
            gate_up_scalar_ws,
            (0, 0, 0, 2 * local_intermediate),
            (1, 1, rows, 2 * local_intermediate + 1),
            memory_config=dram,
        )
        _deallocate(gate_up_scalar_ws)
        fused.program.stamp_topology(gate, full_hidden, 3)
        fused.program.stamp_topology(up, full_hidden, 3)
        fused.program.stamp_topology(scalar, full_hidden)
        self.mesh_contract.validate_tensor(gate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
        self.mesh_contract.validate_tensor(scalar, placement=TensorPlacement.REPLICATED)
        gate_activated = ttnn.silu(gate, memory_config=dram)
        intermediate_dram = ttnn.mul(gate_activated, up, memory_config=dram)
        _deallocate(gate, gate_activated, up)
        intermediate = ttnn.to_memory_config(intermediate_dram, self.shared_intermediate_memory_config)
        _deallocate(intermediate_dram)
        partial = ttnn.linear(
            intermediate,
            self.weights.shared_down,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.shared_down_program_config,
            compute_kernel_config=self.shared_compute_config,
        )
        _deallocate(intermediate)
        self.mesh_contract.mark_local_partial(partial, replicated_reference=full_hidden, expected_shape=tile_shape)
        scalar_gate = ttnn.sigmoid(scalar, memory_config=dram)
        gated = ttnn.mul(partial, scalar_gate, memory_config=dram)
        _deallocate(partial, scalar, scalar_gate)
        return gated

    def _shared_partial(self, hidden_sharded, full_hidden, hidden_tiles=None):
        if _shape(hidden_sharded) != self.row_contract.hidden_sharded:
            raise ValueError(
                f"shared-expert hidden shard must be {self.row_contract.hidden_sharded}, got {_shape(hidden_sharded)}"
            )
        if _shape(full_hidden) != self.row_contract.full_hidden:
            raise ValueError(
                f"shared-expert full hidden must be {self.row_contract.full_hidden}, got {_shape(full_hidden)}"
            )
        # The four shared-expert linears are DRAM-sharded decode linears (one row tile per call): the long
        # chunk runs the whole shared chain per row tile (``hidden_tiles``: the router's tiles, moved into the
        # activation shard once per layer) and concatenates the gated partials.
        tile_shape = self.row_contract.full_hidden
        if self.slab:
            return self._shared_partial_slab(full_hidden)
        if self.shared_expert_fused:
            partial, sigmoid = fused.shared_expert.shared_expert(
                full_hidden,
                self.weights.shared_gate_up_scalar,
                self.weights.shared_down,
                gate_up_scalar_program_config=self.shared_gate_up_scalar_program_config,
                down_program_config=self.shared_down_program_config,
                intermediate_memory_config=self.shared_intermediate_memory_config,
                compute_kernel_config=self.shared_compute_config,
                partial_memory_config=self.hidden_act_memory_config if self.shared_down_fused else None,
            )
            self.mesh_contract.mark_local_partial(
                partial, replicated_reference=full_hidden, expected_shape=self.row_contract.full_hidden
            )
            return Qwen38TTNNSharedPartial(partial, sigmoid)
        if self.row_contract.row_tiles == 1:
            hidden_tiles = [full_hidden]
        elif hidden_tiles is None or len(hidden_tiles) != self.row_contract.row_tiles:
            raise ValueError(f"the long chunk's shared experts need its {self.row_contract.row_tiles} hidden row tiles")
        else:
            tile_shape = (1, 1, CHUNK_ROWS, HIDDEN_SIZE)
        gated_partials = []
        for hidden_tile in hidden_tiles:
            if SHARED_MERGED_ONLY:
                gated_partials.append(self._shared_tile_merged(hidden_tile, full_hidden, tile_shape))
                continue
            gate = ttnn.linear(
                hidden_tile,
                self.weights.shared_gate,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_gate_up_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            up = ttnn.linear(
                hidden_tile,
                self.weights.shared_up,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_gate_up_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            self.mesh_contract.validate_tensor(gate, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
            self.mesh_contract.validate_tensor(up, placement=TensorPlacement.INTERMEDIATE_SHARDED, shard_dim=3)
            gate_activated = ttnn.silu(gate, memory_config=self.shared_intermediate_memory_config)
            intermediate = ttnn.mul(gate_activated, up, memory_config=self.shared_intermediate_memory_config)
            _deallocate(gate, gate_activated, up)
            partial = ttnn.linear(
                intermediate,
                self.weights.shared_down,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_down_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            _deallocate(intermediate)
            self.mesh_contract.mark_local_partial(
                partial,
                replicated_reference=full_hidden,
                expected_shape=tile_shape,
            )

            scalar_ws = ttnn.linear(
                hidden_tile,
                self.weights.shared_scalar_gate,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=self.shared_scalar_program_config,
                compute_kernel_config=self.shared_compute_config,
            )
            scalar = ttnn.to_memory_config(scalar_ws, ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(scalar_ws)
            self.mesh_contract.validate_tensor(scalar, placement=TensorPlacement.REPLICATED)
            scalar_gate = ttnn.sigmoid(scalar, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # The five-core partial is read in place; the scalar gate broadcasts
            # from DRAM and the product lands interleaved for the branch add.
            gated_partials.append(ttnn.mul(partial, scalar_gate, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            _deallocate(partial, scalar, scalar_gate)
        gated_partial = gated_partials[0]
        if self.row_contract.row_tiles != 1:
            gated_partial = ttnn.concat(gated_partials, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _deallocate(*gated_partials)
        self.mesh_contract.mark_local_partial(
            gated_partial,
            replicated_reference=full_hidden,
            expected_shape=self.row_contract.full_hidden,
        )
        return gated_partial

    # ------------------------------------------------------------------ T1: the MoE section over a row group

    def forward_rows(
        self,
        hidden_sharded,
        packed_w0_w1,
        packed_w2,
        *,
        slabs: "tuple[Qwen38TTNNMoESlabCall, ...]",
        routed: "Callable[..., Any] | None" = None,
    ):
        """The MoE section over a row group's ``[1,1,R,H/TP]`` rows (T1, the streamed prefill's row-group schedule):
        the hidden all-gather, the router (softmax, top-10, normalize), the shared expert, the reduce of the routed
        experts' partial with it and the output reduce-scatter run **once over the R rows**; the routed experts run
        through the seam ``routed`` (default :func:`routed_rows_moe_compute`: each slab's own one-call ``moe_compute``
        and slab reduce, as the slab path runs them). ``self`` is a slab instance of the layer (its weights, configs and
        prefill dense); ``slabs`` names the slab instance and first row of every slab of the group, in row order,
        covering the R rows. Returns the ``[1,1,R,H/TP]`` output rows.

        Bitwise the slabs' own ``forward``: every op is per row (the linears on the slab's K blocking,
        ``prefill_dense.row_group_program_config``), the routed partial of a row is its slab's, and the local sum's
        reduce-scatter is the generic ``ttnn.reduce_scatter`` (design decision 5: device 0 + device 1 of the same two
        bf16 partials, the same sum as the slab's ``reduce_scatter_minimal_async``)."""

        if not self.slab:
            raise ValueError(f"the row-group MoE section runs on a slab instance, not a {self.rows}-row one")
        rows = int(_shape(hidden_sharded)[2])
        if not is_row_group_rows(rows) or _shape(hidden_sharded) != (1, 1, rows, LOCAL_HIDDEN_SIZE):
            raise ValueError(f"row-group MoE input must be [1,1,R,{LOCAL_HIDDEN_SIZE}] over a row group, got {_shape(hidden_sharded)}")
        covered = 0
        for call in slabs:
            if call.start != covered or not call.moe.slab or call.moe.weights is not self.weights:
                raise ValueError("the row group's slab calls must be this layer's slab instances covering its rows in order")
            covered += call.rows
        if covered != rows:
            raise ValueError(f"the row group's slab calls cover {covered} of its {rows} rows")
        self.mesh_contract.validate_tensor(hidden_sharded, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        self._require_owned_buffers()
        routed = routed_rows_impl() if routed is None else routed
        dram = ttnn.DRAM_MEMORY_CONFIG
        full_shape = (1, 1, rows, HIDDEN_SIZE)
        owned: list[Any] = []
        try:
            if TP_SIZE == 1:
                full_hidden = ttnn.to_memory_config(hidden_sharded, dram)
                if same_buffer(full_hidden, hidden_sharded):
                    full_hidden = ttnn.clone(hidden_sharded, memory_config=dram)
                fused.program.stamp_topology(full_hidden, hidden_sharded)
            else:
                # T7: the MLP GR read's lowrank_gate gathered the rows over the fabric while it computed
                full_hidden = fused.gr_rows.take_gathered(hidden_sharded)
                if full_hidden is None:
                    full_hidden = ttnn.all_gather(hidden_sharded, dim=3, cluster_axis=EP_AXIS, memory_config=dram)
            owned.append(full_hidden)
            self.mesh_contract.validate_tensor(full_hidden, placement=TensorPlacement.REPLICATED)
            if _shape(full_hidden) != full_shape:
                raise RuntimeError(f"row-group hidden all-gather produced {_shape(full_hidden)}, expected {full_shape}")
            self._synchronize_stage("all-gather-hidden")
            routing = self._route_rows(full_hidden, rows)
            owned += [routing.scores, routing.indices]
            self._synchronize_stage("route")
            if getattr(routed, "fuses_shared", False):
                # T10: the routed form takes the ungated shared partial and its sigmoid and returns the local sum
                # (routed + partial * sig with the chain's multiply and add, the slab's order)
                shared_pair = self._shared_partial_slab(full_hidden, rows, gated=False)
                owned.extend(shared_pair)
                self._synchronize_stage("shared-partial")
                local_sum = routed(self, full_hidden, routing, packed_w0_w1, packed_w2, slabs, shared=shared_pair)
                owned.append(local_sum)
                self._synchronize_stage("routed-partial")
                self.mesh_contract.validate_tensor(local_sum, placement=TensorPlacement.LOCAL_PARTIAL)
                if _shape(local_sum) != full_shape:
                    raise RuntimeError(f"the routed rows returned {_shape(local_sum)}, expected {full_shape}")
                for tensor in shared_pair:
                    owned[:] = [kept for kept in owned if kept is not tensor]  # identity: Tensor.__eq__ is ttnn.eq
                    ttnn.deallocate(tensor)
            else:
                shared = self._shared_partial_slab(full_hidden, rows)
                owned.append(shared)
                self._synchronize_stage("shared-partial")
                routed_partial = routed(self, full_hidden, routing, packed_w0_w1, packed_w2, slabs)
                owned.append(routed_partial)
                self._synchronize_stage("routed-partial")
                self.mesh_contract.validate_tensor(routed_partial, placement=TensorPlacement.LOCAL_PARTIAL)
                if _shape(routed_partial) != full_shape:
                    raise RuntimeError(f"the routed rows returned {_shape(routed_partial)}, expected {full_shape}")
                local_sum = ttnn.add(routed_partial, shared, memory_config=dram)  # the slab's order: routed + shared
                owned.append(local_sum)
                for tensor in (routed_partial, shared):
                    owned[:] = [kept for kept in owned if kept is not tensor]  # identity: Tensor.__eq__ is ttnn.eq
                    ttnn.deallocate(tensor)
            self.mesh_contract.mark_local_partial(local_sum, replicated_reference=full_hidden, expected_shape=full_shape)
            self._synchronize_stage("local-add-mark")
            if TP_SIZE == 1:
                output = local_sum
                owned[:] = [kept for kept in owned if kept is not local_sum]
            else:
                output = _tp.reduce_scatter(local_sum, dim=3, memory_config=dram)
                self.mesh_contract.mark_collective_shard(
                    output,
                    replicated_reference=full_hidden,
                    shard_dim=3,
                    expected_local_shape=(1, 1, rows, LOCAL_HIDDEN_SIZE),
                )
            if _shape(output) != (1, 1, rows, LOCAL_HIDDEN_SIZE):
                raise RuntimeError(f"row-group MoE reduce-scatter produced {_shape(output)}")
            self._synchronize_stage("final-all-reduce")
            return output
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)

    def _route_rows(self, full_hidden, rows: int) -> "Qwen38TTNNRowGroupRouting":
        """The slab router's chain (``_route``'s slab branch) over a row group's rows, up to the bf16 normalized scores
        and the indices in TILE layout (each slab's ROW_MAJOR routing is converted from its rows by the routed stage).
        The fp32 tensors stay in DRAM: the per-row arithmetic is the slab's (``router_tail.TOPK_FIRST``: the top-k of
        the raw logits, then the softmax over the k winners; otherwise 16 MB of softmax at 8192 rows, then the top-k)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        logits = self._slab_router_logits(full_hidden, rows)
        self.mesh_contract.validate_tensor(logits, placement=TensorPlacement.REPLICATED)
        if _shape(logits) != (1, 1, rows, ROUTED_EXPERTS) or logits.dtype != ttnn.float32:
            raise RuntimeError(f"row-group router produced {_shape(logits)} {logits.dtype}")
        if fused.router_tail.TOPK_FIRST:
            normalized_fp32, indices = fused.router_tail.topk_softmax_chain(
                logits, top_k=TOP_K, compute_kernel_config=self.compute_config, memory_config=dram
            )
            _deallocate(logits)
        else:
            probabilities = ttnn.softmax(
                logits, dim=-1, numeric_stable=True, memory_config=dram, compute_kernel_config=self.compute_config
            )
            _deallocate(logits)
            scores, indices = ttnn.topk(probabilities, k=TOP_K, dim=-1, largest=True, sorted=True, memory_config=dram)
            _deallocate(probabilities)
            denominator = ttnn.sum(
                scores, dim=-1, keepdim=True, memory_config=dram, compute_kernel_config=self.compute_config
            )
            normalized_fp32 = ttnn.div(scores, denominator, memory_config=dram)
            _deallocate(scores, denominator)
        normalized = ttnn.typecast(normalized_fp32, ttnn.bfloat16, memory_config=dram)
        _deallocate(normalized_fp32)
        return Qwen38TTNNRowGroupRouting(normalized, indices, rows)

    def routing_rows_rm(self, routing: "Qwen38TTNNRowGroupRouting", start: int, rows: int) -> Qwen38TTNNRouting:
        """Rows ``[start, start + rows)`` of a row group's routing as the slab's ROW_MAJOR ``[1,1,rows,10]`` BF16 scores
        and UINT16 indices (``_route``'s conversion on those rows: whole-tile slices, then the layout change)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        bounds = ((0, 0, start, 0), (1, 1, start + rows, TOP_K))
        normalized = ttnn.slice(routing.scores, *bounds, memory_config=dram)
        indices = ttnn.slice(routing.indices, *bounds, memory_config=dram)
        scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        _deallocate(normalized, indices)
        if indices_rm.dtype != ttnn.uint16:
            converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=dram)
            _deallocate(indices_rm)
            indices_rm = converted
        if _shape(scores_rm) != (1, 1, rows, TOP_K) or _shape(indices_rm) != (1, 1, rows, TOP_K):
            raise RuntimeError(f"slab routing rows are {_shape(scores_rm)} / {_shape(indices_rm)}")
        self.mesh_contract.validate_tensor(scores_rm, placement=TensorPlacement.REPLICATED)
        self.mesh_contract.validate_tensor(indices_rm, placement=TensorPlacement.REPLICATED)
        return Qwen38TTNNRouting(scores_rm, indices_rm)

    def prepare_host_routed(self) -> None:
        """Allocate the host-routed form's persistent buffers (idempotent; forward calls it on first use). Call it
        before a trace capture that contains the device side of a host-routed layer: the routed sum's device slot then
        has a fixed address the host rewrites between replays."""

        if self.host_routed_input is not None:
            return
        self._host_routed_mapper = ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3))
        self.host_routed_pad = ttnn.from_torch(
            torch.zeros((1, 1, self.rows, ttnn.TILE_SIZE - 2 * TOP_K), dtype=torch.int32),
            device=self.mesh_device,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(self.mesh_device),
        )
        self.host_routed_input = ttnn.from_torch(
            torch.zeros((1, 1, self.rows, HIDDEN_SIZE), dtype=torch.bfloat16),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self._host_routed_mapper,
        )
        self.mesh_contract.validate_tensor(
            self.host_routed_input, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3
        )

    def _host_routed_readback(self, full_hidden, routing: Qwen38TTNNRouting):
        """One device tensor holding what the host needs, read in one transfer: ``[1, 1, rows, 2560 + 32]`` UINT16
        ROW_MAJOR = the gathered hidden's bf16 bits, the 10 scores' bf16 bits, the 10 indices, zero padding. The bits
        travel as UINT16 because a bf16 view of the indices would be flushed as denormals (indices < 128).

        W32: one program (``fused/host_routed_pack``, the chain's bits) where it admits the tensors, else the chain
        (``_host_routed_readback_composed``; ``QWEN38_FUSED_OFF=host_routed_pack``)."""

        if self._host_routed_pack is None:
            self._host_routed_pack = fused.resolve_admitted("host_routed_pack")
        self.prepare_host_routed()
        return self._host_routed_pack(self, full_hidden, routing)

    def _cache_glue_fused(self, host_routed, full_hidden, routing) -> bool:
        """OM2: a cached layer (M5 C2's remap table, the fused post form) whose readback is the fused program on one
        row tile: :meth:`_host_routed_readback_for_cache` serves its remap and untilize."""

        if host_routed is None or host_routed.cache is None:
            return False
        cache = host_routed.cache
        if cache.table is None or cache.owner is None or not self.moe_post_fused or routing.tiles is not None:
            return False
        if self._host_routed_pack is None:
            self._host_routed_pack = fused.resolve_admitted("host_routed_pack")
        step = self._host_routed_pack
        # the readback's own dispatch: the fused program where it admits the tensors (else the chain, no fusion here)
        return isinstance(step, fused.AdmittedStep) and bool(step.admits(self, full_hidden, routing))

    def _host_routed_readback_for_cache(self, full_hidden, routing: Qwen38TTNNRouting, cache):
        """OM2: :meth:`_host_routed_readback` (the fused program) for a cached layer, returning
        ``(readback, hidden rows, remapped indices)``: the cache's ``moe_compute`` reads the untilized hidden and the
        indices remapped through ``cache.table`` (``expert_cache_remap_routing``'s bits) from the same two programs."""

        self.prepare_host_routed()
        return fused.host_routed_pack.pack_for_cache(self, full_hidden, routing, cache.table, cache.layer)

    def _host_routed_readback_composed(self, full_hidden, routing: Qwen38TTNNRouting):
        """The readback as the ttnn chain: to_layout + bitcast of the hidden, the routing rows moved to DRAM (the
        scores bit-cast), a four-way concat with the zero pad."""

        rows = self.rows
        dram = ttnn.DRAM_MEMORY_CONFIG
        hidden_rm = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        hidden_bits = ttnn.bitcast(hidden_rm, ttnn.uint16)
        scores = ttnn.to_memory_config(ttnn.reshape(routing.scores, (1, 1, rows, TOP_K)), dram)
        score_bits = ttnn.bitcast(scores, ttnn.uint16)
        indices = ttnn.to_memory_config(ttnn.reshape(routing.indices, (1, 1, rows, TOP_K)), dram)
        self.prepare_host_routed()
        packed = ttnn.concat([hidden_bits, score_bits, indices, self.host_routed_pad], dim=3, memory_config=dram)
        for tensor in (hidden_rm, hidden_bits, scores, score_bits, indices):
            if not any(same_buffer(tensor, keep) for keep in (packed, full_hidden, routing.scores, routing.indices)):
                ttnn.deallocate(tensor)
        expected = (1, 1, rows, HOST_ROUTED_READBACK_WIDTH)
        if _shape(packed) != expected:
            raise RuntimeError(f"host-routed readback is {_shape(packed)}, expected {expected}")
        return packed

    def _host_routed_sum(self, readback, experts: Qwen38HostRoutedExperts) -> torch.Tensor:
        """Read the packed hidden/routing (device 0's replica: every device holds the same rows) and run the host's
        routed experts; returns ``[rows, 2560]`` fp32."""

        host = ttnn.to_torch(ttnn.get_device_tensors(readback)[0])
        hidden, indices, scores = unpack_host_routed_readback(host, self.rows)
        return routed_host_sum(experts.routed, experts.layer, hidden, indices, scores, rows=self.rows)

    def _add_host_routed(self, output, routed: torch.Tensor, full_hidden):
        """``output`` (this device's hidden shard of the reduced sum) plus the same shard of the host's routed sum.
        ``routed`` is ``HOST_ROUTED_WRITTEN`` in a segmented capture: the host writes ``host_routed_input`` between the
        replays (``segments.Qwen38SegmentReplayer``), the segment only adds it."""

        self.prepare_host_routed()
        if routed is not HOST_ROUTED_WRITTEN:
            host = host_routed_image(routed, self.rows, self._host_routed_mapper)
            ttnn.copy_host_to_device_tensor(host, self.host_routed_input)
        summed = ttnn.add(output, self.host_routed_input, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.mesh_contract.mark_collective_shard(
            summed,
            replicated_reference=full_hidden,
            shard_dim=3,
            expected_local_shape=self.row_contract.output_sharded,
        )
        return summed

    def forward(
        self,
        hidden_sharded,
        packed_w0_w1,
        packed_w2=None,
        *,
        return_routing: bool = False,
        phase_observer=None,
    ) -> Qwen38TTNNMoEResult:
        """Execute the exact MoE at this instance's row count (1-row decode, 5-row verifier, 32-row prefill chunk).

        The routed experts are either device weights -- one (w0_w1, w2) pair at TP4, or the weight slots of one call width as
        two tuples (resident, or caller-owned streaming slots with the resident spec) -- or a
        ``Qwen38HostRoutedExperts`` (``packed_w2`` None): the device computes the routing and the shared expert, the
        host reads the gathered hidden and the routing back in one read, computes the routed sum, and the device adds
        its hidden shard of it after the reduce-scatter (once, whatever the TP)."""

        if phase_observer is not None and not callable(phase_observer):
            raise TypeError("MoE phase observer must be callable")
        host_routed = packed_w0_w1 if isinstance(packed_w0_w1, Qwen38HostRoutedExperts) else None
        if host_routed is not None and (packed_w2 is not None or self.slab):
            raise ValueError("host-routed experts take no packed_w2 and serve the decode and chunk forms, not a slab")
        self._require_owned_buffers()
        deferred_phase_errors: list[BaseException] = []

        def observe(phase: str) -> None:
            boundary, separator, stage = phase.partition("-")
            if separator != "-" or boundary not in {"before", "after"} or stage not in MOE_PHASE_STAGES:
                raise RuntimeError(f"invalid internal MoE phase {phase!r}")
            if phase_observer is None:
                return
            try:
                phase_observer(phase)
            except BaseException as error:
                deferred_phase_errors.append(error)

        def raise_deferred_phase_error() -> None:
            if deferred_phase_errors:
                raise deferred_phase_errors[0]

        routing = None
        temporaries = {
            "full_hidden": None,
            "hidden_tiles": None,
            "routing_scores": None,
            "routing_indices": None,
            "routing_tiles": None,
            "shared_partial": None,
            "gated_shared_partial": None,
            "sparse_rows": None,
            "routed_partial": None,
            "local_sum": None,
            "output": None,
            "host_readback": None,
            "cache_partial": None,
            "cache_rows": None,
            "cache_indices": None,
        }

        def release(name: str) -> None:
            tensor = temporaries[name]
            if tensor is None:
                return
            if name == "routing_tiles":
                for tile in tensor:
                    ttnn.deallocate(tile.scores)
                    ttnn.deallocate(tile.indices)
            elif name == "hidden_tiles":
                for tile in tensor:
                    ttnn.deallocate(tile)
            elif isinstance(tensor, Qwen38TTNNSharedPartial):
                ttnn.deallocate(tensor.partial)
                ttnn.deallocate(tensor.sigmoid)
            else:
                ttnn.deallocate(tensor)
            # Clear immediately after each successful release so a later
            # release failure never retries an already-freed device owner.
            temporaries[name] = None

        def release_many(*names: str) -> None:
            for name in names:
                release(name)

        try:
            # The six dependency boundaries stay explicit: fenced construction drains at each; a resident graph visits
            # them without a host call, keeping each producer owned until its last same-CQ consumer is enqueued.
            observe("before-hidden-all-gather")
            raise_deferred_phase_error()
            temporaries["full_hidden"] = self._all_gather_hidden(hidden_sharded)
            self._synchronize_stage("all-gather-hidden")
            observe("after-hidden-all-gather")
            raise_deferred_phase_error()

            # The gathered width-sharded hidden feeds the router, every shared-expert linear and the routed untilize;
            # it is owned until the reduce-scatter enqueue returns. The long chunk moves its four row tiles into the
            # dense linears' shard once and lets them go before the expert stream.
            if self.row_contract.row_tiles != 1:
                if not self.slab:  # the slab's linears take the interleaved rows whole
                    temporaries["hidden_tiles"] = dram_sharded_row_tiles(
                        temporaries["full_hidden"], self.hidden_act_memory_config
                    )
            if self.moe_dense_fused and host_routed is None:
                # the MoE dense composite: the router linear and drain, the shared [gate | up | scalar] linear, then
                # one program for the top-k, the shared eltwise + down linear and the routed dispatch untilize
                routing, shared, sparse_rows = self._dense_composite(temporaries["full_hidden"], observe)
                temporaries["shared_partial"], temporaries["sparse_rows"] = shared, sparse_rows
            else:
                routing = self._route(
                    temporaries["full_hidden"], hidden_tiles=temporaries["hidden_tiles"], phase_observer=observe
                )
            temporaries["routing_scores"] = routing.scores
            temporaries["routing_indices"] = routing.indices
            temporaries["routing_tiles"] = routing.tiles
            self._synchronize_stage("route")
            raise_deferred_phase_error()

            routed_host = None
            # OM2: a cached layer's readback program also writes the remapped indices, and its untilized hidden is the
            # cache's moe_compute rows (no separate remap and untilize programs; the same bits)
            cache_glue = self._cache_glue_fused(host_routed, temporaries["full_hidden"], routing)

            def readback():
                if not cache_glue:
                    return self._host_routed_readback(temporaries["full_hidden"], routing)
                packed, temporaries["cache_rows"], temporaries["cache_indices"] = self._host_routed_readback_for_cache(
                    temporaries["full_hidden"], routing, host_routed.cache
                )
                return packed

            if host_routed is not None and host_routed.cut is not None:
                # a segmented capture: the readback first and the segment ends there (the readback kept at its
                # captured address for the host's read between the replays); the shared expert, its gate and the
                # reduce-scatter follow, so a replay runs them while the host computes the routed sum, which it
                # writes into host_routed_input before the segment that adds it (``resume`` cuts right before the add)
                observe("before-routed-dispatch")
                temporaries["host_readback"] = readback()
                observe("after-routed-dispatch")
                observe("before-moe-compute-launch")
                host_routed.cut(self, host_routed, temporaries["host_readback"])
                temporaries["host_readback"] = None
                routed_host = HOST_ROUTED_WRITTEN
                observe("after-moe-compute-launch")
                observe("before-selective-reduce")
                observe("after-selective-reduce")

            composite = self.moe_dense_fused and host_routed is None
            if not composite:
                observe("before-shared-partial")
                raise_deferred_phase_error()
                temporaries["shared_partial"] = self._shared_partial(
                    hidden_sharded, temporaries["full_hidden"], temporaries["hidden_tiles"]
                )
            release("hidden_tiles")
            self._synchronize_stage("shared-partial")
            if not composite:
                observe("after-shared-partial")
            raise_deferred_phase_error()

            if host_routed is not None and host_routed.cache is not None:
                # M5 C1: the cached experts on the device. In a segmented capture this runs in the segment after the
                # cut, i.e. while the host reads the readback and computes the missed experts.
                # The fused post form (moe_post with the cache's owner rows) returns shared (gated) + cached hits.
                cache = host_routed.cache
                cache_routing, remapped = routing, []
                if cache_glue and routed_host is None:
                    # the readback ahead of the cached experts (the host still reads it after them, as before)
                    temporaries["host_readback"] = readback()
                if cache_glue:
                    cache_routing = expert_cache_fused_routing(routing, cache, temporaries["cache_indices"])
                elif cache.table is not None:
                    # M5 C2: the routing in virtual ids (the readback above kept the original ids for the host)
                    cache_routing, remapped = expert_cache_remap_routing(routing, cache)
                if self.moe_post_fused and cache.owner is not None:
                    temporaries["local_sum"] = self._routed_local_sum(
                        temporaries["full_hidden"],
                        cache_routing,
                        cache.w0_w1,
                        cache.w2,
                        temporaries["shared_partial"],
                        phase_observer=_ignore_phase,
                        sparse_rows=temporaries["cache_rows"],
                        cache=cache,
                    )
                    release_many("shared_partial", "cache_rows", "cache_indices")
                else:
                    temporaries["cache_partial"] = self._routed_partial(
                        temporaries["full_hidden"], cache_routing, cache.w0_w1, cache.w2, phase_observer=None, cache=cache
                    )
                _deallocate(*remapped)
            if host_routed is not None:
                if routed_host is None:
                    # one device->host read of the gathered hidden and the routing, the host's routed sum
                    observe("before-routed-dispatch")
                    if temporaries["host_readback"] is None:
                        temporaries["host_readback"] = self._host_routed_readback(temporaries["full_hidden"], routing)
                    observe("after-routed-dispatch")
                    observe("before-moe-compute-launch")
                    routed_host = self._host_routed_sum(temporaries["host_readback"], host_routed)
                    release("host_readback")
                    observe("after-moe-compute-launch")
                    observe("before-selective-reduce")
                    observe("after-selective-reduce")
            elif self.moe_post_fused:
                # the fused post program returns the local sum (routed + shared) itself
                temporaries["local_sum"] = self._routed_local_sum(
                    temporaries["full_hidden"],
                    routing,
                    packed_w0_w1,
                    packed_w2,
                    temporaries["shared_partial"],
                    phase_observer=observe,
                    sparse_rows=temporaries[
                        "sparse_rows"
                    ],  # the composite's rows: owned here until moe_compute has them
                )
                release("sparse_rows")
            else:
                temporaries["routed_partial"] = self._routed_partial(
                    temporaries["full_hidden"],
                    routing,
                    packed_w0_w1,
                    packed_w2,
                    phase_observer=observe,
                )
            self._synchronize_stage("routed-partial")
            raise_deferred_phase_error()

            observe("before-partial-combine")
            raise_deferred_phase_error()
            if host_routed is not None and temporaries["local_sum"] is not None:
                pass  # M5 C1: the fused post form already summed the gated shared partial and the cached hits
            elif host_routed is not None:
                # the local sum is the gated shared partial alone; the routed sum is added after the collective
                shared = temporaries["shared_partial"]
                if isinstance(shared, Qwen38TTNNSharedPartial):
                    temporaries["gated_shared_partial"] = fused.shared_expert.gate_partial(
                        shared.partial, shared.sigmoid, self.rows
                    )
                    release("shared_partial")
                    temporaries["local_sum"], temporaries["gated_shared_partial"] = (
                        temporaries["gated_shared_partial"],
                        None,
                    )
                else:
                    temporaries["local_sum"], temporaries["shared_partial"] = shared, None
                if temporaries["cache_partial"] is not None:
                    # M5 C1: the cached experts' partial joins the local sum (the all-reduce combines the cards)
                    summed_local = ttnn.add(
                        temporaries["local_sum"], temporaries["cache_partial"], memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    release_many("local_sum", "cache_partial")
                    temporaries["local_sum"] = summed_local
            elif self.moe_post_fused:
                release("shared_partial")
            else:
                shared = temporaries["shared_partial"]
                if isinstance(shared, Qwen38TTNNSharedPartial):
                    # the fused shared expert leaves the x sigmoid to moe_post: the composed sum gates it here
                    temporaries["gated_shared_partial"] = fused.shared_expert.gate_partial(
                        shared.partial, shared.sigmoid, self.rows
                    )
                    release("shared_partial")
                    shared = temporaries["gated_shared_partial"]
                temporaries["local_sum"] = ttnn.add(
                    temporaries["routed_partial"],
                    shared,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                release_many("routed_partial", "shared_partial", "gated_shared_partial")
            self.mesh_contract.mark_local_partial(
                temporaries["local_sum"],
                replicated_reference=temporaries["full_hidden"],
                expected_shape=self.row_contract.full_hidden,
            )
            self._synchronize_stage("local-add-mark")
            observe("after-partial-combine")
            raise_deferred_phase_error()

            # cluster_axis=0 on (1,4) selects the whole-line minimal reduce-scatter with the model-scoped, cyclic
            # TT_CCL semaphore pool (the Qwen3.6 TP4 line-mesh path). Its link count would default to axis 0's (one on
            # (1,4)), so the call names the line's.
            observe("before-output-reduce-scatter")
            raise_deferred_phase_error()
            if TP_SIZE == 1:
                # one device: the local sum is the output (no collective; tt_all_reduce would return it as is)
                temporaries["output"], temporaries["local_sum"] = temporaries["local_sum"], None
            else:
                temporaries["output"] = tt_all_reduce(
                    temporaries["local_sum"],
                    self.mesh_device,
                    self.tt_ccl,
                    cluster_axis=0,
                    dim=3,
                    num_reduce_scatter_links=self.tt_ccl.get_num_links(EP_AXIS),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    topology=self.collective_topology,
                )
            self.mesh_contract.mark_collective_shard(
                temporaries["output"],
                replicated_reference=temporaries["full_hidden"],
                shard_dim=3,
                expected_local_shape=self.row_contract.output_sharded,
            )
            if _shape(temporaries["output"]) != self.row_contract.output_sharded:
                raise RuntimeError(
                    f"MoE reduce-scatter produced {_shape(temporaries['output'])}, "
                    f"expected {self.row_contract.output_sharded}"
                )
            if routed_host is not None:
                reference = temporaries["full_hidden"]
                if routed_host is HOST_ROUTED_WRITTEN and host_routed.resume is not None:
                    if host_routed.release_before_resume:
                        reference = self.host_routed_pad
                        if _topology_key(reference) != _topology_key(temporaries["full_hidden"]):
                            raise RuntimeError(
                                "the host-routed pad's topology differs from the gathered hidden's: it cannot stand in "
                                "as the add's replicated reference"
                            )
                        release_many("full_hidden", "routing_tiles", "routing_scores", "routing_indices")
                    host_routed.resume(self, host_routed)  # the segment that adds the host-written sum starts here
                # each device adds its own hidden slice of the host's routed sum: added once over the mesh
                summed = self._add_host_routed(temporaries["output"], routed_host, reference)
                release("output")
                temporaries["output"] = summed
            self._synchronize_stage("final-all-reduce")
            observe("after-output-reduce-scatter")
            raise_deferred_phase_error()

            # The reduce-scatter is asynchronous.  Retain its direct input and
            # replicated reference through the final boundary.  In resident
            # async mode, successful reduce-scatter enqueue is the legal
            # same-CQ ownership boundary; fenced mode additionally drains.
            observe("before-output-release")
            raise_deferred_phase_error()
            release_many("local_sum", "full_hidden", "routing_tiles")

            if return_routing:
                # The long chunk's routing tiles are released above; the caller reads scores/indices.
                result = Qwen38TTNNMoEResult(temporaries["output"], routing)
                temporaries["output"] = None
                temporaries["routing_scores"] = None
                temporaries["routing_indices"] = None
                observe("after-output-release")
                if deferred_phase_errors:
                    temporaries["output"] = result.hidden_sharded
                    temporaries["routing_scores"] = routing.scores
                    temporaries["routing_indices"] = routing.indices
                    raise_deferred_phase_error()
                return result
            release_many("routing_scores", "routing_indices")
            routing = None
            result = Qwen38TTNNMoEResult(temporaries["output"])
            temporaries["output"] = None
            observe("after-output-release")
            if deferred_phase_errors:
                temporaries["output"] = result.hidden_sharded
                raise_deferred_phase_error()
            return result
        except BaseException as forward_error:
            if self.synchronization_policy is Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC:
                # No host drain has established completion.  Retain borrowed
                # producers and every still-live result instead of submitting
                # cleanup to a queue whose ownership is now ambiguous.  The
                # enclosing model also poisons itself; recovery is teardown.
                self._retain_async_failure_owners(
                    forward_error,
                    hidden_sharded,
                    packed_w0_w1,
                    packed_w2,
                    *temporaries.values(),
                )
                raise RuntimeError(
                    "asynchronous MoE forward failed; live device owners retained and cleanup skipped"
                ) from forward_error
            cleanup_failures: list[tuple[str, BaseException]] = []
            for name in (
                "host_readback",
                "cache_partial",
                "cache_rows",
                "cache_indices",
                "output",
                "local_sum",
                "routed_partial",
                "shared_partial",
                "gated_shared_partial",
                "sparse_rows",
                "hidden_tiles",
                "full_hidden",
                "routing_scores",
                "routing_indices",
                "routing_tiles",
            ):
                try:
                    release(name)
                except BaseException as cleanup_error:
                    cleanup_failures.append((name, cleanup_error))
            if cleanup_failures:
                failed = ", ".join(name for name, _error in cleanup_failures)
                raise RuntimeError(f"MoE forward failed and temporary cleanup also failed: {failed}") from forward_error
            raise
