# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP v2: the traced (k + 1)-row verify pass of the speculative decode.

One pass at device position ``P`` runs the R = k + 1 rows ``[t_P, d_1 .. d_k]`` through all 48 layers on 32-row tiles
(rows R .. 31 are zero embedding rows), resolves the R greedy ids on device, accepts the longest matching draft prefix
``a``, runs the MTP alignment layer on the target roots and predictions, and ends with ``P <- P + a + 1``. No
snapshots: GDN, PLE and QSA raw histories commit at the start of the next pass from the device accept count
(``catch_up=True``); QSA KV rows and compressed blocks past the accepted prefix are finite garbage that the next pass
rewrites before any sparse row or indexer mask can expose them.
"""

from __future__ import annotations

import dataclasses
import os
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

import torch
from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

import ttnn
from models.demos.blackhole.qwen38_flash_next import vision_splice
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROW_COUNTS,
    CHUNK_ROWS,
    LONG_CHUNK_ROWS,
    MESH_SHAPE,
    Qwen38MeshContract,
    TensorPlacement,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
    same_buffer,
    tensor_metadata,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    SAMPLING_CANDIDATE_ROW_SHAPE,
    TOKEN_ROW_SHAPE,
    ZERO_EMBEDDING_TOKEN,
    Qwen38TTNNSamplingCandidateConstants,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.final_mixer import Qwen38TTNNFinalMixer
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_accept as mtp_accept_module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as fused_gr_read
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_head_topk
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fused_program
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as spec_accept_module
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDN, Qwen38TTNNGDNRowsState
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import (
    BACKBONE_LAYERS,
    LOCAL_HIDDEN_SIZE,
    PLE_CHECKPOINT_LAYER,
    RESIDUAL_BRANCHES,
    Qwen38TTNNDecoderLayer,
    Qwen38TTNNDecoderLayerGenericState,
    Qwen38TTNNLayerNamespace,
    Qwen38TTNNLayerType,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.model import (
    Qwen38TTNNRoPEInputs,
    Qwen38TTNNTextModel,
    Qwen38TTNNTextModelGenericState,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import SUPPORTED_ROWS, TARGET_VERIFIER_ROWS, Qwen38TTNNMoE
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp import Qwen38TTNNMTPInput
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as draft_sampling_module
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import (
    Qwen38TTNNPLE,
    Qwen38TTNNPLERowsPreparedInput,
    Qwen38TTNNPLERowsState,
)

# k = 3 and 4 run the 5-row verify MoE form, k = 5 its own (``moe_rows_for``). The QSA verify path admits
# k + 1 <= qsa.VERIFY_MAX_ROWS = 6 rows per pass (two compressed blocks completed, two KV blocks spanned, so the op
# sequence never depends on P), which caps k at 5.
SUPPORTED_DRAFTS = (3, 4, 5)
DEFAULT_DRAFTS = 4
RESIDUAL_ROWS_SHAPE = (1, RESIDUAL_BRANCHES, CHUNK_ROWS, LOCAL_HIDDEN_SIZE)
BLOCK_ROWS_SHAPE = (1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE)
MTP_RESIDUAL_SHAPE = (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE)
# The verify readback row: accept count, next token, first draft of the next pass, then the 32 verify argmaxes.
READBACK_FIXED_LANES = ("accepted", "next_token", "first_draft")
READBACK_WIDTH = len(READBACK_FIXED_LANES) + CHUNK_ROWS
# The pass row (the one host readback per pass, landed by the draft body): the verify readback row, then the next
# pass's verify tokens ``[t', d_1 .. d_k, ZERO_EMBEDDING_TOKEN ...]`` on CHUNK_ROWS lanes.
PASS_ROW_WIDTH = READBACK_WIDTH + CHUNK_ROWS
# The split verify's head readback: the device accept count and next token, the 32 verify argmaxes, then the
# candidates rows (per verify row the 1-row candidate row: ``[values(32) ids(32)]`` per shard, 256 lanes).
HEAD_READBACK_FIXED_LANES = ("accepted", "next_token")
CANDIDATE_LANES_PER_ROW = SAMPLING_CANDIDATE_ROW_SHAPE[3]


def head_readback_width(rows: int) -> int:
    return len(HEAD_READBACK_FIXED_LANES) + CHUNK_ROWS + rows * CANDIDATE_LANES_PER_ROW


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(item) for item in tensor.shape)


def _tensor_key(tensor) -> tuple[str, int]:
    return (str(tensor.device()), int(tensor.tensor_id))


def _deallocate(*tensors) -> None:
    seen: set[tuple[str, int]] = set()
    for tensor in tensors:
        if tensor is None:
            continue
        key = _tensor_key(tensor)
        if key not in seen:
            seen.add(key)
            ttnn.deallocate(tensor)


def _run_cleanup(label: str, actions: list[tuple[str, Callable[[], Any]]], *, primary: BaseException | None = None):
    errors: list[BaseException] = []
    for name, action in actions:
        try:
            action()
        except BaseException as error:  # noqa: BLE001 - every cleanup step must run
            errors.append(RuntimeError(f"{label}: {name} cleanup failed: {error}"))
    if errors:
        raise RuntimeError(f"{label}: {len(errors)} cleanup step(s) failed: {errors}") from (primary or errors[0])


def _upload_replicated(
    mesh_device, mesh_contract: Qwen38MeshContract, host: torch.Tensor, dtype, layout, *, label: str
):
    tensor = ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    if _shape(tensor) != tuple(host.shape) or tensor.dtype != dtype or tensor.layout != layout:
        raise RuntimeError(f"{label} must be {dtype} {layout} {list(host.shape)}, got {tensor_metadata(tensor)}")
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
    return tensor


def _allocate_hidden_sharded_zeros(
    mesh_device, mesh_contract: Qwen38MeshContract, local_shape: tuple[int, ...], *, label: str
):
    """A zero BF16 TILE buffer hidden-sharded on dim 3 (global width TP x local)."""

    global_shape = (*local_shape[:-1], local_shape[-1] * MESH_SHAPE[1])
    tensor = ttnn.from_torch(
        torch.zeros(global_shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )
    if _shape(tensor) != tuple(local_shape):
        raise RuntimeError(f"{label} must have local shape {list(local_shape)}, got {tensor_metadata(tensor)}")
    mesh_contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    return tensor


def _pad_rows(tensor, rows: int, *, label: str):
    """Rows ``rows .. 31`` of the tile zeroed in place; the result is a view of ``tensor`` (never deallocate it)."""

    shape = _shape(tensor)
    if shape[2] != rows:
        raise RuntimeError(f"{label} has {shape[2]} rows, expected {rows} before the pad")
    padded = ttnn.pad(
        tensor, [(0, 0), (0, 0), (0, CHUNK_ROWS - rows), (0, 0)], 0.0, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    padded.update_tensor_topology(tensor.tensor_topology())
    if _shape(padded) != (*shape[:2], CHUNK_ROWS, shape[3]):
        raise RuntimeError(f"{label} pad produced {_shape(padded)}, expected {(*shape[:2], CHUNK_ROWS, shape[3])}")
    return padded


def _moe_rows_view(block, rows: int, *, label: str):
    """The block's first ``rows`` rows as the MoE input: a view of ``block`` (the same buffer; logical ``rows`` rows,
    tile-padded to 32), not a copy.  Only under the live-rows hint (the verify / draft / batch passes): their block's
    rows ``rows .. 31`` are zero there, so the view is byte-identical to the slice into a zeroed ``rows``-row buffer it
    replaces (the fused read's gather stays keyed by the same address).  Never deallocate the view."""

    if _shape(block) != (1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE) or tuple(block.padded_shape)[2] != CHUNK_ROWS:
        raise RuntimeError(f"{label} block must be one tile row [1,1,32,H], got {tensor_metadata(block)}")
    if not 1 <= rows < CHUNK_ROWS:
        raise ValueError(f"{label} view must take 1..{CHUNK_ROWS - 1} rows, got {rows}")
    view = ttnn.reshape(
        block, ttnn.Shape([1, 1, rows, LOCAL_HIDDEN_SIZE]), ttnn.Shape([1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE])
    )
    if view.buffer_address() != block.buffer_address():
        raise RuntimeError(f"{label} view is not a view of its block")
    view.update_tensor_topology(block.tensor_topology())
    return view


def _block_rows_view(tensor, rows: int, *, label: str):
    """The MoE's ``rows``-row output as the 32-row tile: a view of ``tensor`` (same buffer), in place of the pad
    (``_pad_rows``) that zeroed its rows ``rows .. 31``.  Only under the live-rows hint: the MoE leaves those rows zero
    over its view input's zero padding rows (``_moe_rows_view``), so the view is byte-identical to the pad.  Never
    deallocate the view."""

    if _shape(tensor) != (1, 1, rows, LOCAL_HIDDEN_SIZE) or tuple(tensor.padded_shape)[2] != CHUNK_ROWS:
        raise RuntimeError(f"{label} must be one tile row of {rows} rows, got {tensor_metadata(tensor)}")
    full = ttnn.Shape([1, 1, CHUNK_ROWS, LOCAL_HIDDEN_SIZE])
    view = ttnn.reshape(tensor, full, full)
    if view.buffer_address() != tensor.buffer_address():
        raise RuntimeError(f"{label} view is not a view of the MoE output")
    view.update_tensor_topology(tensor.tensor_topology())
    return view


# --------------------------------------------------------------------------- device accept


@dataclass(frozen=True)
class Qwen38TTNNAcceptConstants:
    """Replicated constants of the accept logic for one draft count ``k``.

    ``prefix_upper`` FP32 TILE ``[1,1,32,32]`` (``U[i, j] = 1`` for ``i <= j``) turns the match flags into
    running counts with one matmul (0/1 terms, sums <= 32: exact through the FPU); ``arange_plus_one`` FP32
    TILE ``[1,1,1,32]`` (lane j = j + 1) marks the lanes whose every earlier flag was 1; ``arange_col`` FP32
    TILE ``[1,1,32,1]`` builds the one-hot row select of the alignment residual; ``sentinel_tail`` FP32
    ROW_MAJOR ``[1,1,1,31-k]`` and ``sentinel_lane`` ``[1,1,1,1]`` hold ``ZERO_EMBEDDING_TOKEN``.
    """

    drafts: int
    prefix_upper: Any
    arange_plus_one: Any
    arange_col: Any
    sentinel_tail: Any
    sentinel_lane: Any
    compute_config: Any

    @classmethod
    def build(cls, mesh_device, mesh_contract: Qwen38MeshContract, *, drafts: int) -> "Qwen38TTNNAcceptConstants":
        if drafts not in SUPPORTED_DRAFTS:
            raise ValueError(f"MTP v2 verify admits k in {SUPPORTED_DRAFTS}, got {drafts!r}")
        mesh_contract.validate_mesh(mesh_device)
        lane = torch.arange(CHUNK_ROWS, dtype=torch.float32)
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, layout, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, ttnn.float32, layout, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            return cls(
                drafts=drafts,
                prefix_upper=upload(
                    (lane.reshape(CHUNK_ROWS, 1) <= lane.reshape(1, CHUNK_ROWS))
                    .float()
                    .reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS),
                    ttnn.TILE_LAYOUT,
                    "accept prefix matrix",
                ),
                arange_plus_one=upload(
                    (lane + 1.0).reshape(1, 1, 1, CHUNK_ROWS), ttnn.TILE_LAYOUT, "accept lane counts"
                ),
                arange_col=upload(lane.reshape(1, 1, CHUNK_ROWS, 1), ttnn.TILE_LAYOUT, "accept row index column"),
                sentinel_tail=upload(
                    torch.full((1, 1, 1, CHUNK_ROWS - 1 - drafts), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.ROW_MAJOR_LAYOUT,
                    "alignment sentinel tail",
                ),
                sentinel_lane=upload(
                    torch.full((1, 1, 1, 1), float(ZERO_EMBEDDING_TOKEN)), ttnn.ROW_MAJOR_LAYOUT, "sentinel lane"
                ),
                compute_config=ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(self.prefix_upper, self.arange_plus_one, self.arange_col, self.sentinel_tail, self.sentinel_lane)


@dataclass(frozen=True)
class Qwen38TTNNAcceptResult:
    """``accepted_tile`` FP32 TILE ``[1,1,1,1]`` (the GDN/PLE selectors' input), ``accepted_lane`` the same value
    ROW_MAJOR, ``accepted_index`` UINT32 ROW_MAJOR (the gather index and the position increment), ``next_token``
    FP32 ROW_MAJOR ``[1,1,1,1]`` = verify argmax ``a``."""

    accepted_tile: Any
    accepted_lane: Any
    accepted_index: Any
    next_token: Any

    def deallocate(self) -> None:
        _deallocate(self.accepted_tile, self.accepted_lane, self.accepted_index, self.next_token)


def accept_rows(argmax_lanes, draft_lanes, constants: Qwen38TTNNAcceptConstants) -> Qwen38TTNNAcceptResult:
    """The accept count and the next token from the verify argmaxes and the uploaded drafts, exact integers.

    ``argmax_lanes`` and ``draft_lanes`` are FP32 ROW_MAJOR ``[1,1,1,32]``; ``a`` is the sum of the lanes whose match
    prefix is all ones. The next token is a 32-bit ``ttnn.gather`` copy of lane ``a``: no id enters an FPU or reduce
    stage (TF32 would round ids >= 2048).
    """

    for name, lanes in (("verify argmax lanes", argmax_lanes), ("draft lanes", draft_lanes)):
        if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    flags = ttnn.eq(argmax_lanes, draft_lanes, dtype=ttnn.float32, memory_config=dram)
    flags_tile = ttnn.to_layout(flags, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(flags)
    running = ttnn.matmul(
        flags_tile, constants.prefix_upper, memory_config=dram, compute_kernel_config=constants.compute_config
    )
    _deallocate(flags_tile)
    prefix = ttnn.eq(running, constants.arange_plus_one, dtype=ttnn.float32, memory_config=dram)
    _deallocate(running)
    accepted_tile = ttnn.sum(prefix, dim=3, keepdim=True, memory_config=dram)
    _deallocate(prefix)
    if _shape(accepted_tile) != (1, 1, 1, 1) or accepted_tile.dtype != ttnn.float32:
        raise RuntimeError(f"accept count must be FP32 [1,1,1,1], got {tensor_metadata(accepted_tile)}")
    accepted_lane = ttnn.to_layout(accepted_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    accepted_index = ttnn.typecast(accepted_lane, ttnn.uint32, memory_config=dram)
    next_token = ttnn.gather(argmax_lanes, 3, accepted_index, memory_config=dram)
    if (
        _shape(next_token) != (1, 1, 1, 1)
        or next_token.dtype != ttnn.float32
        or next_token.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise RuntimeError(f"next-token select must be FP32 ROW_MAJOR [1,1,1,1], got {tensor_metadata(next_token)}")
    return Qwen38TTNNAcceptResult(accepted_tile, accepted_lane, accepted_index, next_token)


def select_residual_row(residual_rows, accepted_tile, constants: Qwen38TTNNAcceptConstants, *, output) -> None:
    """``output <- residual_rows[:, :, a]`` for the branch-major ``[1,4,32,640]`` BF16 rows: a one-hot row multiply
    and a sum over the rows.  Exact: every output element is one bf16 value plus exact zeros, whatever the
    reduce reads its sources as (the integer-id rule does not apply to bf16 activations)."""

    if _shape(residual_rows) != RESIDUAL_ROWS_SHAPE or residual_rows.dtype != ttnn.bfloat16:
        raise RuntimeError(f"residual rows must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(residual_rows)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    onehot = ttnn.eq(constants.arange_col, accepted_tile, dtype=ttnn.bfloat16, memory_config=dram)
    picked = ttnn.multiply(residual_rows, onehot, memory_config=dram)
    _deallocate(onehot)
    row = ttnn.sum(picked, dim=2, keepdim=True, memory_config=dram)
    _deallocate(picked)
    if _shape(row) != MTP_RESIDUAL_SHAPE:
        raise RuntimeError(f"selected residual row has shape {_shape(row)}, expected {MTP_RESIDUAL_SHAPE}")
    landed = ttnn.copy(row, output)
    if landed is not None and _tensor_key(landed) != _tensor_key(output):
        raise RuntimeError("selected residual row did not land in its persistent buffer")
    _deallocate(row)


# --------------------------------------------------------------------------- verify state


@dataclass(frozen=True)
class Qwen38TTNNVerifyLayerState:
    """One layer's verify buffers: the GDN rows state or the QSA verify state, the PLE rows state (layer 1), and
    the MoE instance at the verify state's MoE row count (its input is a view of the block's first rows,
    ``_moe_rows_view``).  ``gdn_step_anchor`` (GDN layers only): the layer's commits run
    the committed rows through the 1-row FP32 step recurrence instead of the chunk kernel (the state re-anchor,
    ``Qwen38TTNNGDN.commit_rows(step_committed_rows=True)``)."""

    namespace: Qwen38TTNNLayerNamespace
    layer_index: int
    rows: int
    attention: Any
    ple: Qwen38TTNNPLERowsState | None
    moe: Qwen38TTNNMoE
    gdn_step_anchor: bool = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyAlignment:
    """The MTP alignment rows' components and state: the MTP decoder layer with its own generic and verify
    state, the input and final mixers, and ``residual`` ``[1,4,1,640]`` = row ``a`` of the alignment residuals
    (the next draft trace's start)."""

    layer: Qwen38TTNNDecoderLayer
    input_mixer: Qwen38TTNNMTPInput
    final_mixer: Qwen38TTNNFinalMixer
    generic_state: Qwen38TTNNDecoderLayerGenericState
    verify_state: Qwen38TTNNVerifyLayerState
    residual: Any


@dataclass(frozen=True)
class Qwen38TTNNVerifySplit:
    """The split verify's buffers beside the verify state.

    Host-written between the head and the tail (:func:`write_verify_decision`): ``accept_tile`` / ``accept_index``
    (``a*``), ``next_token`` (``x*``) and ``alignment_tokens`` (``[d_1 .. d_a*, x*, ZERO_EMBEDDING_TOKEN ...]``).
    Device-written: ``candidates_readback`` ``[1,1,rows,256]`` by the head, and ``statistics`` ``[1,1,1,16]`` by the
    accept program of :func:`forward_verify_sampled` (read once per pass for the ledger).
    """

    candidates_constants: Qwen38TTNNSamplingCandidateConstants
    candidates_readback: Any
    accept_tile: Any
    accept_index: Any
    next_token: Any
    alignment_tokens: Any
    statistics: Any
    # D21 (QWEN38_MTP_SAMPLED_DRAFTS, default on; =0 off): the split tail's and draft's device draft sampler; None: argmax drafts
    draft_sampler: Any = None
    # D26 (QWEN38_MTP_SPEC_DEVICE_ACCEPT, default on since D31, =0 off; needs the draft sampler): the host-written
    # control row fp32 ``[1,1,1,32]`` of ``fused.mtp_spec_accept`` (the device decides the split pass; it writes the
    # decision buffers above, ``statistics`` and the draft sampler's uniforms / q_index); None: the host decides every
    # split pass
    spec_control: Any = None
    # D32 (default on since D34; QWEN38_FUSED_OFF=candidate_row off): the candidate rows from the greedy_tail scan,
    # not ttnn.topk
    fused_candidates: bool = False
    # D37 item 2 (QWEN38_FUSED_OFF=sampler_greedy_from_row turns it off; needs the draft sampler and fused_candidates):
    # the split traces run no greedy chain; every draw's greedy id comes from its canonical candidate row
    greedy_from_row: bool = False
    # HT2 (QWEN38_FUSED_OFF=mtp_head_greedy_from_rows turns it off; needs fused_candidates): the split head runs no rows
    # greedy chain; its argmaxes come from its canonical candidate rows (greedy_tail.rows_greedy), its retained logits
    # are the LM head's chunks (D37 item 3a's form, when mtp_lm_head_chunks is on)
    head_greedy_from_rows: bool = False
    # D37 item 7a (QWEN38_FUSED_OFF=mtp_tail_reuse_inputs turns it off): the head's position inputs for the tail
    # (:class:`Qwen38TTNNSplitPrologueSlot`, filled before the head's capture); None: the tail derives its own
    prologue_slot: Any = None

    @classmethod
    def allocate(
        cls,
        mesh_device,
        mesh_contract: Qwen38MeshContract,
        candidates_constants: Qwen38TTNNSamplingCandidateConstants,
        *,
        rows: int,
        draft_sampler: Any = None,
        spec_control: bool = False,
        fused_candidates: bool = False,
        greedy_from_row: bool | None = None,
        reuse_prologue: bool | None = None,
        head_greedy_from_rows: bool | None = None,
    ) -> "Qwen38TTNNVerifySplit":
        candidates_constants.validate(mesh_contract)
        if greedy_from_row is None:
            greedy_from_row = greedy_from_row_resolved(draft_sampler=draft_sampler, fused_candidates=fused_candidates)
        elif greedy_from_row and (draft_sampler is None or not fused_candidates):
            raise ValueError("the greedy id from the candidate row (D37) needs the draft sampler and fused_candidates")
        if fused_candidates:
            from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels
            from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail as fused_greedy_tail

            if not fused_kernels.enabled(fused_greedy_tail.CANDIDATE_ROW):
                raise ValueError(
                    "fused_candidates needs the greedy_tail scan's candidate row (QWEN38_FUSED_OFF names it)"
                )
        if head_greedy_from_rows is None:
            head_greedy_from_rows = head_greedy_from_rows_resolved(fused_candidates=fused_candidates)
        elif head_greedy_from_rows and not fused_candidates:
            raise ValueError("the head's greedy ids from its candidate rows (HT2) need fused_candidates")
        if spec_control and draft_sampler is None:
            raise ValueError("the device speculative accept (D26) needs the split's draft sampler (D21)")
        if draft_sampler is not None:  # D37 item 8: its rows are canonical exactly when they are the scan's
            draft_sampler.sorted_rows = sampler_merge_resolved(fused_candidates=fused_candidates)
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, dtype, layout, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, dtype, layout, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            return cls(
                candidates_constants=candidates_constants,
                candidates_readback=upload(
                    torch.zeros((1, 1, rows, CANDIDATE_LANES_PER_ROW)),
                    ttnn.float32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    "verify candidates readback",
                ),
                accept_tile=upload(torch.zeros((1, 1, 1, 1)), ttnn.float32, ttnn.TILE_LAYOUT, "host accept tile"),
                accept_index=upload(
                    torch.zeros((1, 1, 1, 1), dtype=torch.int32),
                    ttnn.uint32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    "host accept index",
                ),
                next_token=upload(torch.zeros((1, 1, 1, 1)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "host next token"),
                alignment_tokens=upload(
                    torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    ttnn.ROW_MAJOR_LAYOUT,
                    "host alignment tokens",
                ),
                statistics=upload(
                    torch.zeros(mtp_accept_module.STATS_SHAPE), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "accept statistics"
                ),
                draft_sampler=draft_sampler,
                spec_control=(
                    upload(
                        torch.zeros(spec_accept_module.CONTROL_SHAPE),
                        ttnn.float32,
                        ttnn.ROW_MAJOR_LAYOUT,
                        "spec accept control row",
                    )
                    if spec_control
                    else None
                ),
                fused_candidates=bool(fused_candidates),
                greedy_from_row=bool(greedy_from_row),
                head_greedy_from_rows=bool(head_greedy_from_rows),
                prologue_slot=(
                    Qwen38TTNNSplitPrologueSlot()
                    if (tail_reuse_inputs_enabled() if reuse_prologue is None else reuse_prologue)
                    else None
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def host_written(self) -> tuple[Any, ...]:
        own = (self.accept_tile, self.accept_index, self.next_token, self.alignment_tokens)
        if self.spec_control is not None:
            own += (self.spec_control,)
        return own if self.draft_sampler is None else own + self.draft_sampler.host_written()

    def device_written(self) -> tuple[Any, ...]:
        own = (self.candidates_readback, self.statistics)
        return own if self.draft_sampler is None else own + self.draft_sampler.device_written()

    def deallocate(self) -> None:
        _deallocate(
            self.candidates_readback,
            self.statistics,
            self.accept_tile,
            self.accept_index,
            self.next_token,
            self.alignment_tokens,
        )
        if self.spec_control is not None:
            _deallocate(self.spec_control)
        if self.prologue_slot is not None:
            self.prologue_slot.release()
        if self.draft_sampler is not None:
            self.draft_sampler.release()


@dataclass(frozen=True)
class Qwen38TTNNVerifyState:
    """Fixed-address buffers of the verify body, allocated beside the generic state before any capture.

    Host-written per pass: ``token_row`` (``[t_P, d_1 .. d_k]``, then ``ZERO_EMBEDDING_TOKEN``), ``draft_lanes``
    (``d_{j+1}`` for j < k) and ``ple_rows``. Device-written: ``accepted``, read by the next pass's commits. ``split``
    holds the split verify's buffers when the chain decides its passes on the host, else None.
    """

    drafts: int
    rows: int
    rows_constants: gdn_module.Qwen38TTNNGDNRowsConstants
    qsa_chunk_constants: qsa_module.Qwen38TTNNQSAChunkConstants
    qsa_verify_constants: qsa_module.Qwen38TTNNQSAVerifyConstants
    accept_constants: Qwen38TTNNAcceptConstants
    layers: tuple[Qwen38TTNNVerifyLayerState, ...]
    token_row: Any
    draft_lanes: Any
    ple_rows: Qwen38TTNNPLERowsPreparedInput
    accepted: Any
    alignment: Qwen38TTNNVerifyAlignment | None
    moe_rows: int
    gdn_step_anchor_layers: frozenset[int]
    split: Qwen38TTNNVerifySplit | None
    _owner: object = field(repr=False, compare=False)


@dataclass
class Qwen38TTNNVerifyOutput:
    """The one readback row of a pass: FP32 ROW_MAJOR ``[1,1,1,READBACK_WIDTH]`` at a trace-stable address."""

    readback: Any
    active: bool = True

    def release_tensors(self) -> None:
        if not self.active:
            raise RuntimeError("verify output tensors were already released")
        _deallocate(self.readback)
        self.active = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyReadback:
    accepted: int
    next_token: int
    first_draft: int | None
    argmaxes: tuple[int, ...]


# The 6-row verify MoE form (k = 5) was checked bitwise against six 1-row steps on device.
ROWS6_HARDWARE_PROVEN = True


def moe_rows_for(rows: int) -> int:
    """The smallest admitted MoE row count that holds ``rows`` (5 for k = 3 and 4, 6 for k = 5, 32 for 7..32).

    A verify pass is one 32-row tile, so the 128-row prefill form is not a candidate."""

    # The verify forms proven on silicon: 5, 6 (behind ROWS6_HARDWARE_PROVEN) and 32 rows.  SUPPORTED_ROWS also admits
    # the batched lanes' 1..32, which are not verify candidates (the choice is pinned by the MTP tables).
    proven = (TARGET_VERIFIER_ROWS, *((TARGET_VERIFIER_ROWS + 1,) if ROWS6_HARDWARE_PROVEN else ()), CHUNK_ROWS)
    candidates = tuple(count for count in proven if count in SUPPORTED_ROWS)
    admitted = [count for count in candidates if rows <= count <= CHUNK_ROWS]
    if not admitted:
        raise ValueError(f"no admitted MoE row count holds {rows} rows (candidates {candidates})")
    return min(admitted)


def resolve_moe_rows(rows: int, moe_rows: int | None) -> int:
    """The verify MoE row count: ``moe_rows_for(rows)``, or an explicit override in ``rows .. 32`` (a runner-level
    argument, e.g. 32 rows for k = 5 instead of the admitted 6; ``SUPPORTED_ROWS`` and the proof flags are not
    consulted for an override, so its instance is constructed with its own admitted set)."""

    if moe_rows is None:
        return moe_rows_for(rows)
    if isinstance(moe_rows, bool) or type(moe_rows) is not int or not rows <= moe_rows <= CHUNK_ROWS:
        raise ValueError(f"MoE rows override must be an int in [{rows}, {CHUNK_ROWS}], got {moe_rows!r}")
    return moe_rows


def _allocate_layer_verify_state(
    layer: Qwen38TTNNDecoderLayer,
    rows: int,
    rows_constants: gdn_module.Qwen38TTNNGDNRowsConstants,
    *,
    moe_rows: int,
    gdn_step_anchor: bool = False,
) -> Qwen38TTNNVerifyLayerState:
    if gdn_step_anchor and not isinstance(layer.attention, Qwen38TTNNGDN):
        raise ValueError(f"layer {layer.layer_index} is not a GDN layer; the state re-anchor has no commit there")
    attention = (
        layer.attention.allocate_rows_state(rows_constants)
        if isinstance(layer.attention, Qwen38TTNNGDN)
        else layer.attention.allocate_verify_state()
    )
    ple = None
    moe = None
    try:
        ple = None if layer.ple is None else layer.ple.allocate_rows_state(rows)
        moe = Qwen38TTNNMoE(
            layer.mlp.mesh_device,
            layer.mlp.mesh_contract,
            layer.mlp.weights,
            tt_ccl=layer.mlp.tt_ccl,
            collective_topology=layer.mlp.collective_topology,
            rows=moe_rows,
            synchronization_policy=layer.mlp.synchronization_policy,
            admitted_rows=SUPPORTED_ROWS if moe_rows in SUPPORTED_ROWS else (moe_rows,),
        )
        return Qwen38TTNNVerifyLayerState(layer.namespace, layer.layer_index, rows, attention, ple, moe, gdn_step_anchor)
    except BaseException as error:
        actions: list[tuple[str, Callable[[], Any]]] = []
        if moe is not None:
            actions.append(("verify MoE buffers", moe.release_owned_buffers))
        if ple is not None:
            actions.append(("PLE rows state", ple.deallocate))
        actions.append(("verify attention state", lambda: _release_layer_attention(layer, attention)))
        _run_cleanup("decoder-layer verify state allocation", actions, primary=error)
        raise


def _release_layer_attention(layer: Qwen38TTNNDecoderLayer, attention) -> None:
    if isinstance(layer.attention, Qwen38TTNNGDN):
        attention.deallocate()
    else:
        layer.attention.release_verify_state(attention)


def _release_layer_verify_state(layer: Qwen38TTNNDecoderLayer, state: Qwen38TTNNVerifyLayerState) -> None:
    actions: list[tuple[str, Callable[[], Any]]] = [("verify MoE buffers", state.moe.release_owned_buffers)]
    if state.ple is not None:
        actions.append(("PLE rows state", state.ple.deallocate))
    actions.append(("verify attention state", lambda: _release_layer_attention(layer, state.attention)))
    _run_cleanup("decoder-layer verify state", actions)


def _validate_layer_verify_state(
    layer: Qwen38TTNNDecoderLayer,
    state: Qwen38TTNNVerifyLayerState,
    rows: int,
    moe_rows: int,
    *,
    gdn_step_anchor: bool = False,
) -> None:
    if state.namespace is not layer.namespace or state.layer_index != layer.layer_index or state.rows != rows:
        raise ValueError(
            f"verify layer state identity {(state.namespace, state.layer_index, state.rows)} does not match "
            f"{(layer.namespace, layer.layer_index, rows)}"
        )
    if isinstance(layer.attention, Qwen38TTNNGDN) != isinstance(state.attention, Qwen38TTNNGDNRowsState):
        raise TypeError(f"layer {layer.layer_index} verify attention state is {type(state.attention).__name__}")
    if (layer.ple is None) != (state.ple is None):
        raise ValueError("PLE rows state must be present exactly on the PLE layer")
    if state.moe.weights is not layer.mlp.weights or state.moe.rows != moe_rows:
        raise ValueError(
            f"verify MoE must be a rows-{moe_rows} instance over this layer's weights, got rows-{state.moe.rows}"
        )
    if state.gdn_step_anchor is not gdn_step_anchor:
        raise ValueError(
            f"layer {layer.layer_index} verify state gdn_step_anchor is {state.gdn_step_anchor}, expected {gdn_step_anchor}"
        )


def _validate_verify_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> None:
    if not isinstance(verify, Qwen38TTNNVerifyState) or verify._owner is not model._state_owner:
        raise ValueError("verify state was not allocated by this model owner")
    if verify.drafts not in SUPPORTED_DRAFTS or verify.rows != verify.drafts + 1:
        raise ValueError(f"verify state has k={verify.drafts} rows={verify.rows}")
    if len(verify.layers) != BACKBONE_LAYERS or verify.rows_constants.rows != verify.rows:
        raise ValueError(f"verify state must hold {BACKBONE_LAYERS} layer states over the {verify.rows}-row constants")
    if verify.qsa_verify_constants.rows != verify.rows or verify.accept_constants.drafts != verify.drafts:
        raise ValueError("verify constants were built for another row count")
    if verify.moe_rows != resolve_moe_rows(verify.rows, verify.moe_rows):
        raise ValueError(f"verify MoE row count {verify.moe_rows} is not admitted for {verify.rows} rows")
    gdn_layers = {layer.layer_index for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN)}
    if not verify.gdn_step_anchor_layers <= gdn_layers:
        raise ValueError(
            f"GDN step anchor layers {sorted(verify.gdn_step_anchor_layers - gdn_layers)} are not GDN layers"
        )
    for layer, layer_state in zip(model.layers, verify.layers):
        _validate_layer_verify_state(
            layer,
            layer_state,
            verify.rows,
            verify.moe_rows,
            gdn_step_anchor=layer.layer_index in verify.gdn_step_anchor_layers,
        )
    model.model_io.embedding.validate_token_row(verify.token_row, label="verify token row")
    if _shape(verify.draft_lanes) != TOKEN_ROW_SHAPE or verify.draft_lanes.dtype != ttnn.float32:
        raise RuntimeError(
            f"verify draft lanes must be FP32 {TOKEN_ROW_SHAPE}, got {tensor_metadata(verify.draft_lanes)}"
        )
    if _shape(verify.accepted) != (1, 1, 1, 1) or verify.accepted.dtype != ttnn.float32:
        raise RuntimeError(f"verify accept scalar must be FP32 [1,1,1,1], got {tensor_metadata(verify.accepted)}")
    if not verify.ple_rows.active:
        raise RuntimeError("verify PLE rows were released")
    if verify.alignment is not None:
        _validate_layer_verify_state(
            verify.alignment.layer, verify.alignment.verify_state, verify.rows, verify.moe_rows
        )
        if _shape(verify.alignment.residual) != MTP_RESIDUAL_SHAPE:
            raise RuntimeError(
                f"alignment residual must be {MTP_RESIDUAL_SHAPE}, got {tensor_metadata(verify.alignment.residual)}"
            )
    if verify.split is not None:
        split = verify.split
        if not isinstance(split, Qwen38TTNNVerifySplit):
            raise TypeError("verify split must be a Qwen38TTNNVerifySplit")
        for name, tensor, shape, dtype, layout in (
            (
                "candidates readback",
                split.candidates_readback,
                (1, 1, verify.rows, CANDIDATE_LANES_PER_ROW),
                ttnn.float32,
                ttnn.ROW_MAJOR_LAYOUT,
            ),
            ("host accept tile", split.accept_tile, (1, 1, 1, 1), ttnn.float32, ttnn.TILE_LAYOUT),
            ("host accept index", split.accept_index, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            ("host next token", split.next_token, (1, 1, 1, 1), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            ("host alignment tokens", split.alignment_tokens, TOKEN_ROW_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
            ("accept statistics", split.statistics, mtp_accept_module.STATS_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
        ):
            if _shape(tensor) != shape or tensor.dtype != dtype or tensor.layout != layout:
                raise RuntimeError(
                    f"verify split {name} must be {dtype} {layout} {shape}, got {tensor_metadata(tensor)}"
                )


def _validate_mtp_components(model: Qwen38TTNNTextModel, mtp_components) -> tuple[Any, Any, Any]:
    layer, input_mixer, final_mixer = (
        mtp_components.decoder_layer,
        mtp_components.input_mixer,
        mtp_components.final_mixer,
    )
    if not isinstance(layer, Qwen38TTNNDecoderLayer) or layer.namespace is not Qwen38TTNNLayerNamespace.MTP:
        raise TypeError("MTP components must carry the MTP-namespace decoder layer")
    if layer.layer_type is not Qwen38TTNNLayerType.QSA:
        raise TypeError("the MTP decoder layer must be the QSA layer")
    if not isinstance(input_mixer, Qwen38TTNNMTPInput) or not isinstance(final_mixer, Qwen38TTNNFinalMixer):
        raise TypeError("MTP components must carry the exact input and final mixers")
    if final_mixer.weights.namespace != Qwen38TTNNLayerNamespace.MTP.value:
        raise ValueError("the MTP alignment needs the MTP-namespace final mixer")
    for name, component in (("MTP layer", layer), ("MTP input mixer", input_mixer), ("MTP final mixer", final_mixer)):
        if component.mesh_contract != model.mesh_contract:
            raise ValueError(f"{name} belongs to a different physical mesh contract")
    if layer.attention.allocated_context != model.allocated_context:
        raise ValueError("the MTP QSA layer must share the target's cache capacity")
    return layer, input_mixer, final_mixer


def allocate_verify_state(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    *,
    drafts: int = DEFAULT_DRAFTS,
    mtp_components=None,
    gdn_step_anchor_layers: Sequence[int] = (),
    candidates_constants: Qwen38TTNNSamplingCandidateConstants | None = None,
    draft_sampling: bool | None = None,
    spec_accept: bool | None = None,
    fused_candidates: bool | None = None,
) -> Qwen38TTNNVerifyState:
    """Allocate the verify constants and every layer's verify buffers beside ``state`` (before any capture).

    ``mtp_components`` (the builder's) enables the alignment rows; without it the pass reports ``first_draft = None``.
    ``gdn_step_anchor_layers`` names the GDN layers whose commits use the 1-row FP32 step recurrence;
    ``candidates_constants`` adds the split verify's buffers (:class:`Qwen38TTNNVerifySplit`); with them and the
    alignment rows, ``draft_sampling`` (None: ``QWEN38_MTP_SAMPLED_DRAFTS``) adds the D21 device draft sampler, and with
    it ``spec_accept`` (None: ``QWEN38_MTP_SPEC_DEVICE_ACCEPT``) the D26 device accept's control row;
    ``fused_candidates`` (None: :func:`fused_candidates_resolved`, the ``candidate_row`` fused kernel) builds the
    split's candidate rows from the scan (D32).
    """

    if drafts not in SUPPORTED_DRAFTS:
        raise ValueError(f"MTP v2 verify admits k in {SUPPORTED_DRAFTS}, got {drafts!r}")
    if not isinstance(state, Qwen38TTNNTextModelGenericState) or state._owner is not model._state_owner:
        raise ValueError("generic text-model state was not allocated by this model owner")
    if model.rope_table is None or model.qsa_position_constants is None:
        raise RuntimeError("generic constants are missing; allocate the generic state through this owner")
    rows = drafts + 1
    moe_rows = moe_rows_for(rows)
    anchor_layers = frozenset(int(index) for index in gdn_step_anchor_layers)
    gdn_layers = {layer.layer_index for layer in model.layers if isinstance(layer.attention, Qwen38TTNNGDN)}
    if any(isinstance(index, bool) or type(index) is not int for index in gdn_step_anchor_layers) or not (
        anchor_layers <= gdn_layers
    ):
        raise ValueError(f"GDN step anchor layers must be GDN layer indices, got {list(gdn_step_anchor_layers)!r}")
    mtp = None if mtp_components is None else _validate_mtp_components(model, mtp_components)
    gdn = next(layer.attention for layer in model.layers if layer.layer_type is Qwen38TTNNLayerType.GDN)
    qsa = next(layer.attention for layer in model.layers if layer.layer_type is Qwen38TTNNLayerType.QSA)
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    actions: list[tuple[str, Callable[[], Any]]] = []
    try:
        rows_constants = gdn.allocate_rows_constants(rows)
        actions.append(("GDN rows constants", rows_constants.deallocate))
        chunk_constants = qsa_module.Qwen38TTNNQSAChunkConstants.build(
            mesh_device, mesh_contract, qsa.allocated_compressed_blocks
        )
        actions.append(("QSA chunk constants", chunk_constants.deallocate))
        verify_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, chunk_constants, rows=rows
        )
        actions.append(("QSA verify constants", verify_constants.deallocate))
        accept_constants = Qwen38TTNNAcceptConstants.build(mesh_device, mesh_contract, drafts=drafts)
        actions.append(("accept constants", accept_constants.deallocate))
        layers: list[Qwen38TTNNVerifyLayerState] = []
        for layer in model.layers:
            layer_state = _allocate_layer_verify_state(
                layer,
                rows,
                rows_constants,
                moe_rows=moe_rows,
                gdn_step_anchor=layer.layer_index in anchor_layers,
            )
            layers.append(layer_state)
            actions.append(
                (
                    f"layer {layer.layer_index} verify state",
                    lambda layer=layer, layer_state=layer_state: _release_layer_verify_state(layer, layer_state),
                )
            )
        token_row = model.model_io.embedding.upload_token_row(0)
        actions.append(("verify token row", lambda: _deallocate(token_row)))
        draft_lanes = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="verify draft lanes",
        )
        actions.append(("verify draft lanes", lambda: _deallocate(draft_lanes)))
        accepted = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full((1, 1, 1, 1), float(rows - 1)),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            label="verify accept scalar",
        )
        actions.append(("verify accept scalar", lambda: _deallocate(accepted)))
        ple_layer, ple_state = model.layers[PLE_CHECKPOINT_LAYER], layers[PLE_CHECKPOINT_LAYER].ple
        if ple_layer.ple is None or ple_state is None:
            raise RuntimeError("checkpoint layer 1 PLE owner/rows state is unavailable")
        ple_rows = ple_layer.ple.prepare_rows_input([0] * rows, ple_state)
        actions.append(("verify PLE rows", ple_rows.release))
        alignment = None
        if mtp is not None:
            mtp_layer, input_mixer, final_mixer = mtp
            generic_state = mtp_layer.allocate_generic_state(model.paged_chain)
            actions.append(("MTP layer generic state", lambda: mtp_layer.release_generic_state(generic_state)))
            mtp_verify = _allocate_layer_verify_state(mtp_layer, rows, rows_constants, moe_rows=moe_rows)
            actions.append(("MTP layer verify state", lambda: _release_layer_verify_state(mtp_layer, mtp_verify)))
            residual = _allocate_hidden_sharded_zeros(
                mesh_device, mesh_contract, MTP_RESIDUAL_SHAPE, label="MTP alignment residual"
            )
            actions.append(("MTP alignment residual", lambda: _deallocate(residual)))
            alignment = Qwen38TTNNVerifyAlignment(
                mtp_layer,
                input_mixer,
                final_mixer,
                generic_state,
                mtp_verify,
                residual,
            )
        split = None
        if candidates_constants is not None:
            if draft_sampling is None:
                draft_sampling = draft_sampling_module.sampled_drafts_from_env()
            sampler = None
            if draft_sampling and alignment is not None:
                sampler = draft_sampling_module.Qwen38TTNNDraftSampler.allocate(
                    mesh_device, drafts=drafts, pass_row_width=PASS_ROW_WIDTH
                )
                actions.append(("draft sampler", sampler.release))
            split = Qwen38TTNNVerifySplit.allocate(
                mesh_device,
                mesh_contract,
                candidates_constants,
                rows=rows,
                draft_sampler=sampler,
                spec_control=sampler is not None
                and (spec_device_accept_from_env() if spec_accept is None else bool(spec_accept)),
                fused_candidates=fused_candidates_resolved() if fused_candidates is None else bool(fused_candidates),
            )
            if sampler is not None:
                actions.pop()  # the split's deallocate releases it
            actions.append(("verify split buffers", split.deallocate))
        verify = Qwen38TTNNVerifyState(
            drafts=drafts,
            rows=rows,
            rows_constants=rows_constants,
            qsa_chunk_constants=chunk_constants,
            qsa_verify_constants=verify_constants,
            accept_constants=accept_constants,
            layers=tuple(layers),
            token_row=token_row,
            draft_lanes=draft_lanes,
            ple_rows=ple_rows,
            accepted=accepted,
            alignment=alignment,
            moe_rows=moe_rows,
            gdn_step_anchor_layers=anchor_layers,
            split=split,
            _owner=model._state_owner,
        )
        _validate_verify_state(model, verify)
        return verify
    except BaseException as error:
        _run_cleanup("verify state allocation", list(reversed(actions)), primary=error)
        raise


def release_verify_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> None:
    _validate_verify_state(model, verify)
    actions: list[tuple[str, Callable[[], Any]]] = []
    if verify.split is not None:
        actions.append(("verify split buffers", verify.split.deallocate))
    if verify.alignment is not None:
        alignment = verify.alignment
        actions.append(("MTP alignment residual", lambda: _deallocate(alignment.residual)))
        actions.append(
            ("MTP layer verify state", lambda: _release_layer_verify_state(alignment.layer, alignment.verify_state))
        )
        actions.append(
            ("MTP layer generic state", lambda: alignment.layer.release_generic_state(alignment.generic_state))
        )
    actions.append(("verify PLE rows", verify.ple_rows.release))
    actions.append(("verify accept scalar", lambda: _deallocate(verify.accepted)))
    actions.append(("verify draft lanes", lambda: _deallocate(verify.draft_lanes)))
    actions.append(("verify token row", lambda: _deallocate(verify.token_row)))
    for layer, layer_state in reversed(tuple(zip(model.layers, verify.layers))):
        actions.append(
            (
                f"layer {layer.layer_index} verify state",
                lambda layer=layer, layer_state=layer_state: _release_layer_verify_state(layer, layer_state),
            )
        )
    actions.append(("accept constants", verify.accept_constants.deallocate))
    actions.append(("QSA verify constants", verify.qsa_verify_constants.deallocate))
    actions.append(("QSA chunk constants", verify.qsa_chunk_constants.deallocate))
    actions.append(("GDN rows constants", verify.rows_constants.deallocate))
    _run_cleanup("verify state", actions)


def seed_verify_state_inplace(
    model: Qwen38TTNNTextModel, state: Qwen38TTNNTextModelGenericState, verify: Qwen38TTNNVerifyState, *, position: int
) -> None:
    """Eager mode switch (1-row generic decode at host-known ``P`` -> verify): the GDN FIR histories from the
    rings, the PLE history and n-gram context from the nine slots, the QSA raw histories from the raw-key rings
    (the alignment layer's from its own generic state, which the caller advanced to ``P`` as well).  The first
    pass afterwards runs with ``catch_up=False``; ``accepted`` is set to ``rows - 1`` for the record."""

    _validate_verify_state(model, verify)
    if isinstance(position, bool) or type(position) is not int or position < 0:
        raise ValueError(f"verify seed needs a non-negative int position, got {position!r}")
    if state.position.read() != position:
        raise RuntimeError(f"device position is {state.position.read()}, the caller says {position}")
    for layer, layer_state, layer_verify in zip(model.layers, state.layers, verify.layers):
        _seed_layer(layer, layer_state, layer_verify, position=position)
    if verify.alignment is not None:
        _seed_layer(
            verify.alignment.layer, verify.alignment.generic_state, verify.alignment.verify_state, position=position
        )
    write_verify_accepted(model, verify, verify.rows - 1)


def _seed_layer(layer, generic_state, layer_verify: Qwen38TTNNVerifyLayerState, *, position: int) -> None:
    if isinstance(layer.attention, Qwen38TTNNGDN):
        layer.attention.sync_rows_history_from_state(generic_state.attention, layer_verify.attention)
    else:
        layer.attention.sync_verify_raw_history_from_ring(
            generic_state.attention, layer_verify.attention, position=position
        )
    if layer_verify.ple is not None:
        layer_verify.ple.load_from_state(generic_state.ple)


def write_verify_accepted(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, accepted: int) -> None:
    """Host write of the accept scalar (outside any trace)."""

    if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < verify.rows:
        raise ValueError(f"accept count must be an int in [0,{verify.rows}), got {accepted!r}")
    host = ttnn.from_torch(
        torch.full((1, 1, 1, 1), float(accepted)),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
    )
    ttnn.copy_host_to_device_tensor(host, verify.accepted)


def write_verify_inputs(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, tokens: Sequence[int]
) -> tuple[tuple[int, int] | None, ...]:
    """Host writes of one pass's inputs (outside any trace): the R tokens ``[t_P, d_1 .. d_k]`` into the token row,
    the k drafts into the draft lanes, and their n-gram rows (looked up from the PLE rows state's committed
    context) into the persistent PLE rows.  Returns the R + 1 contexts (``contexts[c]`` after committing c rows)."""

    _validate_verify_state(model, verify)
    tokens = [int(token) for token in tokens]
    if len(tokens) != verify.rows:
        raise ValueError(f"a k={verify.drafts} verify pass takes {verify.rows} tokens, got {len(tokens)}")
    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    if ple is None or ple_state is None:
        raise RuntimeError("checkpoint layer 1 PLE owner/rows state is unavailable")
    replicate = replicate_tensor_2d_mesh_mapper(model.mesh_device)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(
            model.model_io.embedding.host_verify_token_rows(tokens),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=replicate,
        ),
        verify.token_row,
    )
    drafts = torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN))
    drafts[..., : verify.drafts] = torch.tensor(tokens[1:], dtype=torch.float32)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(drafts, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate),
        verify.draft_lanes,
    )
    return write_verify_ple_rows(model, verify, tokens)


@dataclass(frozen=True)
class Qwen38TTNNPLEEarlyRows:
    """The NEXT pass's first two PLE rows, looked up under the draft: ``tokens`` = ``(t', d_1)`` from the verify
    readback row's fixed lanes (:class:`Qwen38TTNNEarlyRowsReader`), ``rows`` BF16 ``[1,1,2,2560]``, ``contexts`` the
    three n-gram contexts (``contexts[0]`` = the context the pass commits to, ``contexts[2]`` = the one rows 2..k
    continue from).  :func:`write_verify_ple_rows` takes them beside the pass's tokens."""

    tokens: tuple[int, int]
    rows: torch.Tensor
    contexts: tuple[tuple[int, int] | None, ...]


def lookup_verify_ple_rows_early(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, *, accepted: int, next_token: int, first_draft: int
) -> Qwen38TTNNPLEEarlyRows | None:
    """Rows 0-1 of the next pass from this pass's verify lanes ``(a, t', d_1)``, before its pass row: the context
    they chain from is ``verify.ple_rows.contexts[a + 1]`` (what :func:`commit_verify_host` sets after the row).
    None when the lanes carry no first draft (the chain refuses such a pass at the row)."""

    if first_draft == ZERO_EMBEDDING_TOKEN or next_token == ZERO_EMBEDDING_TOKEN:
        return None
    contexts = verify.ple_rows.contexts
    if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < verify.rows:
        raise RuntimeError(f"early rows need 0 <= accepted < {verify.rows}, got {accepted!r}")
    if len(contexts) != verify.rows + 1:
        raise RuntimeError(f"early rows need this pass's {verify.rows + 1} PLE contexts, got {len(contexts)}")
    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    if ple is None:
        raise RuntimeError("checkpoint layer 1 PLE owner is unavailable")
    tokens = (int(next_token), int(first_draft))
    rows, early_contexts = ple.host_rows(list(tokens), contexts[accepted + 1])
    return Qwen38TTNNPLEEarlyRows(tokens, rows, early_contexts)


def write_verify_ple_rows(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    tokens: Sequence[int],
    *,
    early: Qwen38TTNNPLEEarlyRows | None = None,
) -> tuple[tuple[int, int] | None, ...]:
    """The per-pass host segment of a traced chain: only the PLE n-gram rows of the R tokens (the token row and
    the draft lanes were assembled on device by the draft body).  Looked up sequentially from the PLE rows state's
    committed context; returns the R + 1 contexts.  With ``early`` (rows 0-1 looked up under the previous draft,
    :func:`lookup_verify_ple_rows_early`) only rows 2..k are looked up, from ``early.contexts[2]``: the same rows,
    the same contexts, row for row, as the whole lookup."""

    _validate_verify_state(model, verify)
    tokens = [int(token) for token in tokens]
    if len(tokens) != verify.rows:
        raise ValueError(f"a k={verify.drafts} verify pass takes {verify.rows} tokens, got {len(tokens)}")
    ple = model.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    if ple is None or ple_state is None:
        raise RuntimeError("checkpoint layer 1 PLE owner/rows state is unavailable")
    if early is None:
        rows, contexts = ple.host_rows(tokens, ple_state.token_context)
    else:
        if early.tokens != tuple(tokens[:2]) or early.contexts[0] != ple_state.token_context:
            raise RuntimeError(
                f"early PLE rows were looked up for {early.tokens} from {early.contexts[0]}, the pass takes "
                f"{tuple(tokens[:2])} from {ple_state.token_context}"
            )
        tail_rows, tail_contexts = ple.host_rows(tokens[2:], early.contexts[2])
        rows, contexts = torch.cat([early.rows, tail_rows], dim=2), early.contexts + tail_contexts[1:]
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(
            rows.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(model.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        ),
        verify.ple_rows.embedding_rows,
    )
    verify.ple_rows.tokens = tuple(tokens)
    verify.ple_rows.contexts = contexts
    return contexts


def commit_verify_host(verify: Qwen38TTNNVerifyState, accepted: int) -> None:
    """Host bookkeeping after the readback: the PLE rows state's n-gram context moves to ``contexts[a + 1]``."""

    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    if ple_state is None:
        raise RuntimeError("checkpoint layer 1 PLE rows state is unavailable")
    Qwen38TTNNPLE.commit_rows_host(ple_state, verify.ple_rows, accepted)


def _verify_readback(values, *, rows: int) -> Qwen38TTNNVerifyReadback:
    if values.numel() != READBACK_WIDTH:
        raise RuntimeError(f"verify readback has {values.numel()} lanes, expected {READBACK_WIDTH}")
    first_draft = int(values[2].item())
    return Qwen38TTNNVerifyReadback(
        accepted=int(values[0].item()),
        next_token=int(values[1].item()),
        first_draft=None if first_draft == ZERO_EMBEDDING_TOKEN else first_draft,
        argmaxes=tuple(int(value) for value in values[len(READBACK_FIXED_LANES) : len(READBACK_FIXED_LANES) + rows]),
    )


def read_verify_output(output: Qwen38TTNNVerifyOutput, *, rows: int) -> Qwen38TTNNVerifyReadback:
    """Host readback (outside any trace) of the verify row from coordinate 0 (the eager warm; a traced pass reads
    :func:`read_pass_row`)."""

    if not output.active:
        raise RuntimeError("verify output tensors were released")
    return _verify_readback(ttnn.to_torch(ttnn.get_device_tensors(output.readback)[0]).reshape(-1), rows=rows)


# --------------------------------------------------------------------------- the body


def _forward_layer_verify(
    layer: Qwen38TTNNDecoderLayer,
    residual,
    generic_state: Qwen38TTNNDecoderLayerGenericState,
    layer_verify: Qwen38TTNNVerifyLayerState,
    *,
    prepared_ple_rows: Qwen38TTNNPLERowsPreparedInput | None,
    rope_rows,
    qsa_verify: qsa_module.Qwen38TTNNQSAVerifyInputs,
    qsa_chunk_constants: qsa_module.Qwen38TTNNQSAChunkConstants,
    selectors: gdn_module.Qwen38TTNNRowsSelectors | None,
):
    """One layer of the verify pass on the 32-row tile; the input rows are consumed.

    With ``selectors`` (``catch_up=True``) the PLE, GDN and QSA raw history first commit the previous pass's accepted
    prefix out of their persistent buffers, then the new rows run. PLE and the MoE run on sliced real rows and come
    back to the tile through an in-place pad whose result is a view (never deallocated; the owner is).
    """

    rows = layer_verify.rows
    if _shape(residual) != RESIDUAL_ROWS_SHAPE or residual.dtype != ttnn.bfloat16:
        raise RuntimeError(f"verify residual rows must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(residual)}")
    dram = ttnn.DRAM_MEMORY_CONFIG
    if layer.ple is not None:
        if prepared_ple_rows is None:
            raise ValueError("the PLE layer's verify pass needs its prepared persistent PLE rows")
        if selectors is not None:
            layer.ple.commit_rows(layer_verify.ple, selectors)
        generic_state.ple.token_context = None
        head = ttnn.slice(residual, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
        head.update_tensor_topology(residual.tensor_topology())
        injected = layer.ple.inject_rows(head, prepared_ple_rows, layer_verify.ple)  # consumes head
        _deallocate(residual)
        residual = _pad_rows(injected, rows, label="PLE-injected verify rows")
        residual_owner = injected
    else:
        if prepared_ple_rows is not None:
            raise ValueError("prepared PLE rows were supplied outside checkpoint layer 1")
        residual_owner = residual

    # the read also fills the mixer's hidden all-gather (fused/gr_read gather_into; the mixer takes it)
    with fused_program.live_rows_hint(layer_verify.rows), fused_gr_read.gather_into(layer.attention):
        attention_input, attention_gr_state = layer.attention_gr.read_rows(residual, flat_views=True)
    if isinstance(layer.attention, Qwen38TTNNGDN):
        if selectors is not None:
            layer.attention.commit_rows(
                generic_state.attention,
                layer_verify.attention,
                selectors,
                step_committed_rows=layer_verify.gdn_step_anchor,
            )
        result = layer.attention.forward_rows(
            attention_input, generic_state.attention, layer_verify.attention, full_tile=True
        )
        _deallocate(result.final_state)
        attention_hidden = result.hidden_rows  # the 32-row output tile, rows past R exact zeros
        attention_owner = attention_hidden
    else:
        if selectors is not None:
            layer.attention.commit_verify(layer_verify.attention, selectors)
        attention_hidden = layer.attention.forward_verify_generic(
            attention_input,
            generic_state.attention,
            layer_verify.attention,
            cos=rope_rows.cos,
            sin=rope_rows.sin,
            block_start_cos=rope_rows.block_start_cos,
            block_start_sin=rope_rows.block_start_sin,
            verify=qsa_verify,
            constants=qsa_chunk_constants,
        )
        attention_owner = attention_hidden
    _deallocate(attention_input)
    if _shape(attention_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"verify attention output has shape {_shape(attention_hidden)}, expected {BLOCK_ROWS_SHAPE}")

    with fused_program.live_rows_hint(layer_verify.rows):  # the tile's live rows (GR SFPU ops skip the padding)
        residual = layer.attention_gr.write_rows(attention_hidden, attention_gr_state)
    # residual_owner owns the buffer the GR state's residual reads (the PLE layer's pad result is a view of it).
    _deallocate(attention_owner, residual_owner, attention_gr_state.injection)

    # the read also fills the MoE's hidden all-gather of its input rows (the MoE input is a view of the block's first
    # moe_rows rows at the block's address, so the gathered entry serves it as it is)
    moe_rows = layer_verify.moe.rows
    gather_rows = None if moe_rows == CHUNK_ROWS else moe_rows
    with fused_program.live_rows_hint(layer_verify.rows), fused_gr_read.gather_into(layer_verify.moe, gather_rows):
        mlp_input, mlp_gr_state = layer.mlp_gr.read_rows(residual, flat_views=True)
    if moe_rows == CHUNK_ROWS:
        moe_input = mlp_input
    else:  # under the live-rows hint the block's rows [moe_rows, 32) are zero: the view is the old slice bitwise
        moe_input = _moe_rows_view(mlp_input, moe_rows, label="verify MoE input rows")
    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed_experts:
        if not isinstance(packed_experts, tuple) or len(packed_experts) != 2:
            raise RuntimeError("BF4 streamer must yield exactly (packed_w0_w1, packed_w2)")
        mlp_result = layer_verify.moe.forward(moe_input, packed_experts[0], packed_experts[1])
    _deallocate(mlp_input)
    moe_hidden = mlp_result.hidden_sharded
    if moe_rows != CHUNK_ROWS:  # its padding rows are zero over the view input's: the view is the old pad bitwise
        moe_hidden = _block_rows_view(moe_hidden, moe_rows, label="verify MoE output rows")
    if _shape(moe_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"verify MoE output has shape {_shape(moe_hidden)}, expected {BLOCK_ROWS_SHAPE}")
    with fused_program.live_rows_hint(layer_verify.rows):  # the tile's live rows (GR SFPU ops skip the padding)
        residual = layer.mlp_gr.write_rows(moe_hidden, mlp_gr_state)
    _deallocate(mlp_result.hidden_sharded, mlp_gr_state.residual, mlp_gr_state.injection)
    if _shape(residual) != RESIDUAL_ROWS_SHAPE:
        raise RuntimeError(f"verify layer output has shape {_shape(residual)}, expected {RESIDUAL_ROWS_SHAPE}")
    return residual


def _embed_rows(model: Qwen38TTNNTextModel, token_row):
    hidden = model.model_io.embedding.embed_device_token_rows(token_row)
    if _shape(hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"verify embedding rows have shape {_shape(hidden)}, expected {BLOCK_ROWS_SHAPE}")
    residual = ttnn.repeat_interleave(hidden, repeats=RESIDUAL_BRANCHES, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _deallocate(hidden)
    if _shape(residual) != RESIDUAL_ROWS_SHAPE:
        raise RuntimeError(f"verify residual rows have shape {_shape(residual)}, expected {RESIDUAL_ROWS_SHAPE}")
    model.mesh_contract.validate_tensor(residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    return residual


def drafter_lm_head(model):
    """The head the MTP drafter's calls run (the tail's alignment head, the draft rows). D39: the verify head
    (``model_io.lm_head``) everywhere except inside :func:`sampled_draft_head`, the capture of the sampled-draft twins,
    where it is the drafter-only copy the builder attached (``model_io.draft_lm_head``, QWEN38_MTP_DRAFT_LM_HEAD_DTYPE;
    the verify head itself when none was)."""

    model_io = model.model_io
    if getattr(model_io, "draft_head_sampled", False):
        return getattr(model_io, "draft_lm_head", model_io.lm_head)
    return model_io.lm_head


def has_drafter_head_copy(model) -> bool:
    """D39: whether the builder attached a drafter-only LM head (a copy distinct from the verify head)."""

    model_io = model.model_io
    return getattr(model_io, "draft_lm_head", model_io.lm_head) is not model_io.lm_head


def sampled_head_forms_supported(split: Any = None, environ: Mapping[str, str] | None = None) -> bool:
    """D39: whether the sampled split pass runs the drafter's head only in the 1-row (B-row) forms that
    :func:`warm_sampled_head_programs` compiles without a model pass: D37 item 7b (the row-a head) and item 2 (the draws
    take their greedy id from the candidate row), both default on. With either off the tail runs the R-row head (and a
    greedy chain on the drafter's logits), so no drafter-only copy is used. ``split``: its ``greedy_from_row`` (else the
    switch)."""

    if not tail_row_a_enabled(environ):
        return False
    if split is not None:
        return bool(getattr(split, "greedy_from_row", False))
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as fused_sampler_tail

    return fused_sampler_tail.greedy_from_row_enabled(environ)


def sampled_head_twins_wanted(model, draft_sampler, split: Any = None) -> bool:
    """D39: whether a split capture also captures the sampled-draft twins of its tail and draft (the drafter-only head):
    a draft sampler (the drafts can be sampled at all), a drafter-only copy and the supported head forms
    (:func:`sampled_head_forms_supported`)."""

    return draft_sampler is not None and has_drafter_head_copy(model) and sampled_head_forms_supported(split)


class sampled_draft_head(AbstractContextManager):
    """D39: inside, :func:`drafter_lm_head` is the drafter-only copy (the capture of the sampled-draft twins: the split
    tail's alignment head and the draft rows). Outside, every drafter call runs the verify head."""

    def __init__(self, model) -> None:
        self.model_io = model.model_io
        if not has_drafter_head_copy(model):
            raise ValueError("the sampled-draft head needs a drafter-only LM head copy (QWEN38_MTP_DRAFT_LM_HEAD_DTYPE)")

    def __enter__(self):
        if getattr(self.model_io, "draft_head_sampled", False):
            raise RuntimeError("the sampled-draft head is already selected")
        self.model_io.draft_head_sampled = True
        return self

    def __exit__(self, *_exc) -> None:
        self.model_io.draft_head_sampled = False


# D39: process-wide counts of the passes that replayed the sampled-draft twins (B=1 split passes, batch passes), for the
# serve log's per-request line (cumulative; ``sampled_head_counts``)
SAMPLED_HEAD_PASSES = {"passes": 0, "batch_passes": 0}


def sampled_head_counts() -> dict[str, int]:
    return dict(SAMPLED_HEAD_PASSES)


def draws_sampled(policy) -> bool:
    """D39: whether a pass's next drafts are sampled draws (a draft policy that is not greedy); the sampled-draft twins
    (the drafter-only head) serve exactly these passes, the argmax drafts keep the verify head."""

    return policy is not None and not getattr(policy, "greedy", True)


def _resolve_rows(
    model: Qwen38TTNNTextModel,
    hidden_rows,
    *,
    rows: int,
    sentinel_tail,
    retain: list | None = None,
    lm_head=None,
):
    """Final-mixer output rows -> the ``rows`` real rows -> LM head -> the FP32 ROW_MAJOR ``[1,1,1,32]`` row of
    per-row global greedy ids (lanes past ``rows`` hold ``ZERO_EMBEDDING_TOKEN``).

    The head runs on the real rows alone, bitwise the 32-row forms' first rows. ``retain`` (a list) receives the
    sharded logits instead of their release (the split verify's head keeps them). ``lm_head`` (default the verify head):
    the drafter's calls pass :func:`drafter_lm_head`.
    """

    drafter = lm_head is not None  # HT3: only the drafter's heads (explicit lm_head) take the fused head
    if lm_head is None:
        lm_head = model.model_io.lm_head
    dram = ttnn.DRAM_MEMORY_CONFIG
    if rows == CHUNK_ROWS:
        head_rows = hidden_rows
    else:
        head_rows = ttnn.slice(hidden_rows, (0, 0, 0, 0), (1, 1, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
        head_rows.update_tensor_topology(hidden_rows.tensor_topology())
    # HT3: with lm_head_topk on, the drafter's 1..4-row heads run the fused head (its pairs feed greedy_candidates'
    # merge; retained logits are read for candidate rows next, so the head runs its lists form, which writes both)
    fused_head = drafter and lm_head_topk.serves(
        getattr(lm_head, "fused_head_geometry", None), rows, lists=retain is not None
    )
    logits = lm_head.logit_chunks(head_rows, lists=retain is not None) if fused_head else lm_head(head_rows)
    if fused_head and retain is not None:
        logits.tensor.prefer_lists = True
    candidates = lm_head.greedy_candidates(logits, values_by_gather=True)
    if retain is None:
        release_logits(logits)
    else:
        retain.append(logits)
    lanes = lm_head.resolve_greedy_rows_on_device(candidates)
    _deallocate(candidates.local_indices, candidates.local_values)
    if rows != CHUNK_ROWS:
        _deallocate(head_rows)
        padded = ttnn.concat([lanes, sentinel_tail], dim=3, memory_config=dram)
        _deallocate(lanes)
        lanes = padded
    if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(
            f"resolved verify lanes must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}"
        )
    return lanes


def _forward_alignment(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    roots,
    accept: Qwen38TTNNAcceptResult,
    argmax_lanes,
    *,
    rope_rows,
    qsa_verify,
    selectors,
    draft_sampler: Any = None,
):
    """The R alignment rows at P .. P + k: row j takes the target root at P + j and the target's prediction there,
    ``argmax_j``; returns ``d_1'`` (lane ``a`` of its argmaxes) and lands row ``a`` of its residuals in
    ``alignment.residual``.

    The tokens must be the argmaxes, not the shifted verify tokens ``[d_1 .. d_k, t']``: that form gives row a the
    rejected draft ``d_{a+1}`` whenever a < k. Rows past a are speculative and rewritten by the next pass.

    ``draft_sampler`` (D21): ``d_1'`` is drawn by the device sampler from row ``a``'s candidate row (the host-written
    ``q_index``) under the host-written policy (greedy: the argmax, bitwise); that row lands in ``first_row``.
    """

    alignment = verify.alignment
    constants = verify.accept_constants
    dram = ttnn.DRAM_MEMORY_CONFIG
    predicted = ttnn.slice(argmax_lanes, (0, 0, 0, 0), (1, 1, 1, verify.rows), memory_config=dram)
    shifted = ttnn.concat([predicted, constants.sentinel_tail], dim=3, memory_config=dram)
    _deallocate(predicted)
    if _shape(shifted) != TOKEN_ROW_SHAPE:
        raise RuntimeError(f"shifted alignment tokens have shape {_shape(shifted)}, expected {TOKEN_ROW_SHAPE}")
    shifted_tile = ttnn.to_layout(shifted, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(shifted)
    embedding_rows = model.model_io.embedding.embed_device_token_rows(shifted_tile)
    _deallocate(shifted_tile)
    mixed = alignment.input_mixer.rows(embedding_rows, roots, live_rows=verify.rows)
    _deallocate(embedding_rows)
    residual = _forward_layer_verify(
        alignment.layer,
        mixed,
        alignment.generic_state,
        alignment.verify_state,
        prepared_ple_rows=None,
        rope_rows=rope_rows,
        qsa_verify=qsa_verify,
        qsa_chunk_constants=verify.qsa_chunk_constants,
        selectors=selectors,
    )
    if tail_row_a_enabled() and (draft_sampler is None or verify.split.greedy_from_row):
        # D37 item 7b: row a's residual first, then the 1-row head on it (row a of the R-row head, bitwise)
        select_residual_row(residual, accept.accepted_tile, constants, output=alignment.residual)
        _deallocate(residual)
        return _alignment_row_a_head(model, verify, draft_sampler)
    hidden = alignment.final_mixer.rows(residual, flat_views=True)
    # D37 item 2 without 7b: the R-row head keeps its greedy chain. Its draw 0 reads row a through the host-written
    # q_index, which a greedy-policy pass does not write (its draw copies the greedy tile gathered at the device's
    # accepted_index), so the greedy id must not come from that row. 7b (above) selects row a on device instead.
    retained: list[Any] | None = None if draft_sampler is None else []
    lanes = _resolve_rows(
        model,
        hidden,
        rows=verify.rows,
        sentinel_tail=constants.sentinel_tail,
        retain=retained,
        lm_head=drafter_lm_head(model),
    )
    _deallocate(hidden)
    first_draft = ttnn.gather(lanes, 3, accept.accepted_index, memory_config=dram)
    _deallocate(lanes)
    if draft_sampler is not None:
        (logits,) = retained
        first_draft = _sample_alignment_draft(model, verify, draft_sampler, logits, first_draft)
    select_residual_row(residual, accept.accepted_tile, constants, output=alignment.residual)
    _deallocate(residual)
    return first_draft


def tail_row_a_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """D37 item 7b: whether the alignment head runs on row a alone (``QWEN38_FUSED_OFF`` naming ``mtp_tail_row_a``
    keeps the R-row head and the gather)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

    return drafter_switches.switch_on(drafter_switches.MTP_TAIL_ROW_A, environ)


def _alignment_row_a_head(model, verify, draft_sampler):
    """D37 item 7b: ``d_1'`` from ``alignment.residual`` (row a, landed): the 1-row final mixer and LM head, then the
    greedy draft (the one-row resolve) or, with the draft sampler (greedy_from_row), draw 0 from row a's candidate
    row, which lands in ``first_row``. The R-row head computes each row independently (per-row norms, one-tile DS
    matmuls, per-row scans and resolves), so row a's values are its."""

    alignment = verify.alignment
    lm_head = drafter_lm_head(model)
    dram = ttnn.DRAM_MEMORY_CONFIG
    hidden = alignment.final_mixer(alignment.residual)
    logits = drafter_logits(lm_head, hidden, chunks=draft_step_chunks(lm_head, verify.split, sampled=draft_sampler is not None))
    _deallocate(hidden)
    if draft_sampler is not None:
        row = split_candidate_rows(lm_head, logits, verify.split, into=draft_sampler.first_row)
        release_logits(logits)
        drawn = draft_sampler.draw(row, None, 0)
        if not same_buffer(row, draft_sampler.first_row):
            _deallocate(row)
        return drawn
    candidates = lm_head.greedy_candidates(logits, values_by_gather=True)
    release_logits(logits)
    resolved = lm_head.resolve_greedy_on_device(candidates)  # FP32 TILE token row, column 0 = the id
    _deallocate(candidates.local_indices, candidates.local_values)
    resolved_lanes = ttnn.to_layout(resolved, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    _deallocate(resolved)
    first_draft = _lane(resolved_lanes, 0)
    _deallocate(resolved_lanes)
    return first_draft


def _sample_alignment_draft(model, verify, draft_sampler, logits, greedy_lane):
    """D21: the alignment rows' candidate rows, row ``a``'s gathered and landed in ``draft_sampler.first_row``, and
    draw 0 from it beside the greedy ``d_1'`` lane; returns the drawn lane (the greedy lane and the logits released)."""

    lm_head = drafter_lm_head(model)
    candidates = split_candidate_rows(lm_head, logits, verify.split, into=draft_sampler.alignment_candidates)
    release_logits(logits)
    row = draft_sampler.alignment_row(candidates)
    if not same_buffer(candidates, draft_sampler.alignment_candidates):
        _deallocate(candidates)
    _land(row, draft_sampler.first_row, label="draft sampler first row")
    greedy_tile = draft_sampler.greedy_tile(greedy_lane)
    drawn = draft_sampler.draw(row, greedy_tile, 0)
    _deallocate(row, greedy_tile, greedy_lane)
    return drawn


def forward_verify(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
    hidden_observer: Callable[[Any], Any] | None = None,
) -> Qwen38TTNNVerifyOutput:
    """One verify pass at the device position: fixed op sequence, fixed shapes, no host ints, no host I/O.

    ``catch_up=True`` commits the previous pass's accepted prefix first; the first pass after
    :func:`seed_verify_state_inplace` uses ``catch_up=False``. ``P <- P + a + 1`` is the last op. Any failure poisons
    the model owner (the in-place state cannot be rolled back). ``observer`` / ``hidden_observer`` are eager only.
    """

    _validate_verify_state(model, verify)
    if not isinstance(catch_up, bool):
        raise TypeError(f"catch_up must be a bool, got {catch_up!r}")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    dram = ttnn.DRAM_MEMORY_CONFIG
    chunk_constants = verify.qsa_chunk_constants
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify:{name}")

    try:
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants) if catch_up else None
        if verify_derive_pass(model, verify, state):  # DQ1: the one-program form
            ((rope, qsa_verify),) = verify_derive_lanes(model, [(verify, state, _chain_paged(model))])
        else:
            index_row = state.position.index_row()
            # The RoPE rows read the table at the rows' positions less the sequence's rotary shift (0 for text).
            rope_index_row = state.position.rope_index_row(index_row)
            index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
            block_start_row = state.position.rope_block_start_index_row(index_row)
            block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
            rope = model.rope_table.rows_chunk(index_rows, block_start_rows)
            _deallocate(index_row, rope_index_row, index_rows, block_start_row, block_start_rows)
            qsa_verify = qsa_module.derive_qsa_verify_inputs(
                state.position.scalar,
                model.qsa_position_constants,
                verify.qsa_verify_constants,
                **qsa_paged.derive_kwargs(getattr(model, "paged_chain", None)),
            )
        residual = _embed_rows(model, verify.token_row)
        stage("prologue")
        for layer_index in range(BACKBONE_LAYERS):
            residual = _forward_layer_verify(
                model.layers[layer_index],
                residual,
                state.layers[layer_index],
                verify.layers[layer_index],
                prepared_ple_rows=verify.ple_rows if layer_index == PLE_CHECKPOINT_LAYER else None,
                rope_rows=rope,
                qsa_verify=qsa_verify,
                qsa_chunk_constants=chunk_constants,
                selectors=selectors,
            )
            processed_layers += 1
            stage(f"layer-{layer_index}")
        hidden = model.final_mixer.rows(residual, flat_views=True)
        if hidden_observer is not None:
            hidden_observer(hidden)
        argmax_lanes = _resolve_rows(
            model, hidden, rows=verify.rows, sentinel_tail=verify.accept_constants.sentinel_tail
        )
        _deallocate(hidden)
        stage("head")
        accept = accept_rows(argmax_lanes, verify.draft_lanes, verify.accept_constants)
        stage("accept")
        if verify.alignment is None:
            first_draft = verify.accept_constants.sentinel_lane
        else:
            first_draft = _forward_alignment(
                model,
                verify,
                residual,
                accept,
                argmax_lanes,
                rope_rows=rope,
                qsa_verify=qsa_verify,
                selectors=selectors,
            )
        stage("alignment")
        _deallocate(residual)
        readback = ttnn.concat(
            [accept.accepted_lane, accept.next_token, first_draft, argmax_lanes], dim=3, memory_config=dram
        )
        if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
            raise RuntimeError(
                f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}"
            )
        if verify.alignment is not None:
            _deallocate(first_draft)
        _deallocate(argmax_lanes)
        landed = ttnn.copy(accept.accepted_tile, verify.accepted)
        if landed is not None and _tensor_key(landed) != _tensor_key(verify.accepted):
            raise RuntimeError("verify accept count did not land in its persistent buffer")
        # P <- P + a + 1: exact UINT32 adds into the resident scalar, the body's last op.
        key = _tensor_key(state.position.scalar)
        advanced = ttnn.add(state.position.scalar, accept.accepted_index, memory_config=dram)
        advanced_next = ttnn.add(advanced, 1, memory_config=dram)
        copied = ttnn.copy(advanced_next, state.position.scalar)
        if _tensor_key(state.position.scalar) != key or (copied is not None and _tensor_key(copied) != key):
            raise RuntimeError("verify position advance did not write the resident scalar in place")
        _deallocate(advanced, advanced_next)
        accept.deallocate()
        qsa_verify.deallocate()
        rope.deallocate()
        if selectors is not None:
            selectors.deallocate()
        stage("epilogue")
        return Qwen38TTNNVerifyOutput(readback)
    except BaseException as error:
        model._mark_poisoned("forward_verify", processed_layers, error)


def _capture_trace(
    mesh_device, cq_id: int, body: Callable[[], Any], *, recorder: Any = None, label: str = "mtp body"
) -> tuple[Any, Any]:
    """One trace capture around ``body`` on ``cq_id``; returns the trace id and the body's result.

    When the body raises, the capture is ended and the trace released before the error propagates: a mesh closed with
    a capture still open never returns.

    ``recorder`` (``segments.Qwen38SegmentRecorder``, the hybrid TP1 / TP2 chain): the body is captured as one segmented
    trace instead, cut at every offloaded layer's host-routed MoE (the caller routes the expert owner's host-routed
    layers to the recorder: ``Qwen38HybridExperts.segmented``); the trace id is then the ``Qwen38SegmentedTrace`` (the
    recorder releases every segment of a failed capture)."""

    if recorder is not None:
        if recorder.cq_id != cq_id:
            raise ValueError(f"the segment recorder captures on cq {recorder.cq_id}, not {cq_id}")
        result = None
        with recorder.capture(label) as segmented:
            result = body()
        return segmented, result
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=cq_id)
    try:
        result = body()
    except BaseException:
        try:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=cq_id)
        finally:
            try:
                ttnn.release_trace(mesh_device, trace_id)
            except Exception:  # the trace is the lesser loss: the primary error is the one to raise
                pass
        raise
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=cq_id)
    return trace_id, result


def capture_verify(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
) -> tuple[Any, Qwen38TTNNVerifyOutput]:
    """Capture one verify body (``catch_up`` False for the first pass after a seed, True after); returns the trace id
    and the output whose readback address every replay rewrites. Capture records without executing."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify capture catch_up={catch_up}"):
                return forward_verify(model, verify, state, catch_up=catch_up)

        trace_id, output = _capture_trace(
            model.mesh_device, cq_id, _body, recorder=recorder, label=f"mtp verify catch_up={catch_up}"
        )
    return trace_id, output


# --------------------------------------------------------------------------- the split verify (the host decides)


@dataclass
class Qwen38TTNNVerifyHeadOutput:
    """The head's retained tensors, at trace-stable addresses: ``readback`` FP32 ROW_MAJOR
    ``[1,1,1,head_readback_width(rows)]`` (the host's one read between the head and the tail), ``roots`` the
    layer-47 residual rows ``[1,4,32,640]`` BF16 (the tail's alignment input), ``logits`` the verify rows' sharded
    logits (the host's full-row fallback reads them eagerly)."""

    readback: Any
    roots: Any
    logits: Any
    active: bool = True

    def release_tensors(self) -> None:
        if not self.active:
            raise RuntimeError("verify head tensors were already released")
        _deallocate(self.readback, self.roots, *logit_buffers(self.logits))
        self.active = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyHeadReadback:
    """The parsed head readback: the device's accept count and next token (its greedy verdict), the ``rows``
    verify argmaxes, and ``candidate_rows`` fp32 ``[rows, 256]`` (row j: the 1-row candidate row of verify row j,
    ``Qwen38CandidateRow.from_host_row`` parses one)."""

    accepted: int
    next_token: int
    argmaxes: tuple[int, ...]
    candidate_rows: torch.Tensor
    # D21: the chain's draft proposal of this pass's drafts (``mtp_draft_sampling.Qwen38DraftProposal``; None: argmax
    # drafts) and whether this pass's tail and draft can sample the next drafts (a draft sampler on the form)
    draft_proposal: Any = None
    drafts_samplable: bool = False


@dataclass(frozen=True)
class Qwen38TTNNVerifyDecision:
    """The host's verdict on one split pass: ``accepted`` drafts ``a*``, the token ``x*`` emitted after them, the
    alignment rows' tokens (``rows`` lanes: ``[d_1 .. d_a*, x*, ZERO_EMBEDDING_TOKEN ...]``; the argmax lanes on
    the greedy path), and the statistics the pass record carries."""

    accepted: int
    next_token: int
    alignment_tokens: tuple[int, ...]
    statistics: Mapping[str, Any] = field(default_factory=dict)
    # D21: the next drafts' policy and uniforms (a device draft sampler draws them); None: the argmax drafts
    draft_policy: Any = None
    draft_uniforms: tuple[float, ...] | None = None


def _split_prologue(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, state, *, catch_up: bool):
    """The verify body's position inputs (RoPE rows, QSA verify inputs) and, with ``catch_up``, the selectors of the
    previous pass's accept; the head and the tail each derive them from the position scalar, which the head leaves
    where it found it."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    chunk_constants = verify.qsa_chunk_constants
    selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants) if catch_up else None
    if verify_derive_pass(model, verify, state):  # DQ1: the one-program form
        ((rope, qsa_verify),) = verify_derive_lanes(model, [(verify, state, _chain_paged(model))])
        return selectors, rope, qsa_verify
    index_row = state.position.index_row()
    # The RoPE rows read the table at the rows' positions less the sequence's rotary shift (0 for text).
    rope_index_row = state.position.rope_index_row(index_row)
    index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
    block_start_row = state.position.rope_block_start_index_row(index_row)
    block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
    rope = model.rope_table.rows_chunk(index_rows, block_start_rows)
    _deallocate(index_row, rope_index_row, index_rows, block_start_row, block_start_rows)
    qsa_verify = qsa_module.derive_qsa_verify_inputs(
        state.position.scalar,
        model.qsa_position_constants,
        verify.qsa_verify_constants,
        **qsa_paged.derive_kwargs(getattr(model, "paged_chain", None)),
    )
    return selectors, rope, qsa_verify


VERIFY_DERIVE_PASS = "mtp_verify_derive"  # DQ1's kill switch: QWEN38_FUSED_OFF=mtp_verify_derive


def _chain_paged(model) -> bool:
    return getattr(model, "paged_chain", None) is not None


def verify_derive_pass(model, verify, state, environ: Mapping[str, str] | None = None) -> bool:
    """DQ1 ([[2026-12-09 - q38fn qsa lanes batching]]): whether a verify pass derives its position inputs (RoPE rows,
    QSA verify inputs) with one ``mtp_verify_derive`` program for every lane (default on at TP2). The program leaves
    out the op-chain KV write's staging inputs, so every QSA layer the inputs reach (the 48 layers' and the alignment
    layer's) must run the fused rows main tail and the fused index tail at the pass's R rows."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry

    env = os.environ if environ is None else environ
    if not registry.enabled(VERIFY_DERIVE_PASS, env):
        return False
    rows = verify.qsa_verify_constants.rows
    layers = [(layer, state.layers[index].attention) for index, layer in enumerate(model.layers[:BACKBONE_LAYERS])]
    alignment = getattr(verify, "alignment", None)
    if alignment is not None:
        layers.append((alignment.layer, alignment.generic_state.attention))
    for layer, layer_state in layers:
        attention = layer.attention
        if isinstance(attention, Qwen38TTNNGDN):
            continue
        if getattr(attention, "_index_tail_rows", None) is None or not attention.verify_rows_main_tail(rows, layer_state):
            return False
    return True


def verify_derive_lanes(model, lanes, *, into=None) -> list[tuple[Any, Any]]:
    """DQ1: every lane's ``(rope, qsa_verify)`` for ``lanes`` ``[(verify, state, paged), ...]`` (one R) from one
    ``mtp_verify_derive`` program; bitwise :func:`_split_prologue`'s chain (without its op-chain staging inputs).
    ``into`` (per lane a dict of preallocated outputs or None): the lanes' prologue slots."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import draft_derive as fused_derive

    rows = lanes[0][0].qsa_verify_constants.rows
    if any(verify.qsa_verify_constants.rows != rows for verify, _, _ in lanes):
        raise ValueError("the lanes' verify derive takes one live row count R")
    outs = fused_derive.verify_derive(
        [state.position.scalar for _, state, _ in lanes],
        [state.position.shift for _, state, _ in lanes],
        model.rope_table.cos_table,
        model.rope_table.sin_table,
        blocks=model.qsa_position_constants.allocated_compressed_blocks,
        rows=rows,
        live=qsa_module.live_neg_mask_applies(rows),
        into=into,
    )
    result = []
    for (verify, state, paged), lane_outs in zip(lanes, outs):
        for tensor in lane_outs.values():
            model.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        result.append(
            fused_derive.verify_inputs(lane_outs, verify.qsa_verify_constants, position=state.position.scalar, paged=paged)
        )
    return result


def verify_derive_prologues(model, lanes, *, catch_up: bool, slots: bool) -> list[tuple[Any, Any, Any, bool]]:
    """DQ1: each lane's ``(selectors, rope, qsa_verify, owned)`` for ``lanes`` ``[(verify, state, paged), ...]`` from
    one program. ``slots`` (a split head): a lane whose split holds a ready prologue slot of this form gets its inputs
    written straight into the slot (``owned`` False, the slot landed: no landing copies)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import draft_derive as fused_derive

    held, into = [], []
    for verify, _state, _paged in lanes:
        slot = getattr(getattr(verify, "split", None), "prologue_slot", None) if slots else None
        outs = None
        if slot is not None and slot.ready:
            outs = fused_derive.verify_outputs_of(slot.rope, slot.qsa_verify)
        held.append(None if outs is None else slot)
        into.append(outs)
    derived = verify_derive_lanes(model, lanes, into=into if any(o is not None for o in into) else None)
    result = []
    for (verify, _state, _paged), slot, (rope, qsa_verify) in zip(lanes, held, derived):
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants) if catch_up else None
        if slot is None:
            result.append((selectors, rope, qsa_verify, True))
        else:  # the wrappers above name the slot's own tensors
            slot.landed = True
            result.append((selectors, slot.rope, slot.qsa_verify, False))
    return result


def _head_prologue(model, verify, state, *, catch_up: bool):
    """A split head's ``(selectors, rope, qsa_verify, owned)``: DQ1's program into the split's prologue slot when it
    serves, else :func:`_split_prologue` and the landing copies (D37 item 7a)."""

    if verify_derive_pass(model, verify, state):
        ((selectors, rope, qsa_verify, owned),) = verify_derive_prologues(
            model, [(verify, state, _chain_paged(model))], catch_up=catch_up, slots=True
        )
        if not owned:
            return selectors, rope, qsa_verify, owned
    else:
        selectors, rope, qsa_verify = _split_prologue(model, verify, state, catch_up=catch_up)
    _land_head_prologue(verify, rope, qsa_verify)
    return selectors, rope, qsa_verify, True


def tail_reuse_inputs_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """D37 item 7a: whether new splits carry a prologue slot (``QWEN38_FUSED_OFF`` naming ``mtp_tail_reuse_inputs``
    turns it off)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

    return drafter_switches.switch_on(drafter_switches.MTP_TAIL_REUSE_INPUTS, environ)


# Fields of the QSA verify inputs that reference the caller's tensors (the position scalar, a constant row); neither
# side owns them, so the slot never writes them.
_PROLOGUE_REFERENCE_FIELDS = frozenset({"position", "rows_u32"})


def _prologue_leaves(value, path: str):
    """``(path, leaf)`` over a prologue object's owned fields in declaration order: device tensors and the host values
    (ints, bools, None) that fix its form. Private fields (``_owned_tensors``) and references are skipped."""

    if value is None or isinstance(value, (bool, int, float, str)):
        yield path, value
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for item in dataclasses.fields(value):
            if item.name.startswith("_") or item.name in _PROLOGUE_REFERENCE_FIELDS or item.name == "active":
                continue
            yield from _prologue_leaves(getattr(value, item.name), f"{path}.{item.name}")
    elif isinstance(value, (tuple, list)):
        yield path, len(value)
        for index, item in enumerate(value):
            yield from _prologue_leaves(item, f"{path}[{index}]")
    else:
        yield path, value  # a device tensor


def _is_host_leaf(value) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


class Qwen38TTNNSplitPrologueSlot:
    """D37 item 7a: the split head's RoPE rows and QSA verify inputs kept for its tail.

    The head and the tail run at the same P (the head leaves the position where it found it) on the same constants
    and page table, so the tail's :func:`_split_prologue` re-derived the head's bytes (~85 small ops a lane). With a
    slot, :meth:`fill` derives one set into buffers allocated before any capture (the D15 rule: a tensor allocated
    inside one capture lands where other traces keep their intermediates), the head copies its fresh inputs into them
    (:meth:`land`, ~20 ``ttnn.copy`` ops, views and shared references deduplicated by buffer), and the tail reads
    them (:meth:`inputs`) and frees nothing. The catch-up selectors stay per body (the split traces run catch_up
    False). The tail reads the slot only once a head body ran with it ready (``landed``)."""

    def __init__(self) -> None:
        self.rope = None
        self.qsa_verify = None
        self.landed = False

    @property
    def ready(self) -> bool:
        return self.rope is not None

    def fill(self, model, verify, state) -> None:
        """Allocate the slot (idempotent; outside any capture, under the paged view the bodies run in)."""

        if self.ready:
            return
        _selectors, rope, qsa_verify = _split_prologue(model, verify, state, catch_up=False)
        self.rope, self.qsa_verify = rope, qsa_verify

    def land(self, rope, qsa_verify) -> None:
        """Copy the head's fresh inputs into the slot (the caller still frees the fresh ones)."""

        if not self.ready:
            raise RuntimeError("the split prologue slot is not allocated")
        fresh = list(_prologue_leaves(rope, "rope")) + list(_prologue_leaves(qsa_verify, "qsa_verify"))
        held = list(_prologue_leaves(self.rope, "rope")) + list(_prologue_leaves(self.qsa_verify, "qsa_verify"))
        if [path for path, _ in fresh] != [path for path, _ in held]:
            raise RuntimeError("the split prologue slot's form differs from the head's inputs")
        written: list[Any] = []
        for (path, source), (_, target) in zip(fresh, held):
            if _is_host_leaf(source) or _is_host_leaf(target):
                if source != target:
                    raise RuntimeError(f"split prologue {path}: the head's {source!r}, the slot's {target!r}")
                continue
            if source is target or same_buffer(source, target):
                continue  # a reference both sides share (a constant): nothing to copy
            if any(same_buffer(target, done) for done in written):
                continue  # a view of a buffer already written
            if (
                _shape(source) != _shape(target)
                or source.dtype != target.dtype
                or source.layout != target.layout
            ):
                raise RuntimeError(
                    f"split prologue {path}: slot {tensor_metadata(target)} does not hold {tensor_metadata(source)}"
                )
            copied = ttnn.copy(source, target)
            if copied is not None and _tensor_key(copied) != _tensor_key(target):
                raise RuntimeError(f"split prologue {path} did not land in its slot")
            written.append(target)
        self.landed = True

    def inputs(self):
        """``(rope, qsa_verify)`` for the tail, or None while no head landed in the slot."""

        if not (self.ready and self.landed):
            return None
        return self.rope, self.qsa_verify

    def release(self) -> None:
        if self.qsa_verify is not None:
            self.qsa_verify.deallocate()
        if self.rope is not None:
            self.rope.deallocate()
        self.rope = self.qsa_verify = None
        self.landed = False


def fill_prologue_slot(model, verify, state) -> bool:
    """D37 item 7a: allocate ``verify``'s split prologue slot if it has one (before the head's capture); returns
    whether a slot is ready."""

    slot = getattr(getattr(verify, "split", None), "prologue_slot", None)
    if slot is None:
        return False
    slot.fill(model, verify, state)
    return True


def _tail_prologue(model, verify, state, *, catch_up: bool):
    """The tail's ``(selectors, rope, qsa_verify, owned)``: the head's inputs from the split's slot when a head landed
    them (``owned`` False: the tail frees only its selectors), else its own derivation."""

    slot = getattr(verify.split, "prologue_slot", None)
    reused = None if slot is None else slot.inputs()
    if reused is None:
        selectors, rope, qsa_verify = _split_prologue(model, verify, state, catch_up=catch_up)
        return selectors, rope, qsa_verify, True
    selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants) if catch_up else None
    return selectors, reused[0], reused[1], False


def _land_head_prologue(verify, rope, qsa_verify) -> None:
    slot = getattr(verify.split, "prologue_slot", None)
    if slot is not None and slot.ready:
        slot.land(rope, qsa_verify)


def forward_verify_head(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
    roots_into: Any = None,
) -> Qwen38TTNNVerifyHeadOutput:
    """The verify body up to and including the device accept, for a pass the host decides.

    Runs the 48 layers, the final mixer, the per-row argmaxes, ``accept_rows`` and the candidates epilogue, and lands
    the readback row ``[a, t', argmax_0 .. argmax_31 | candidates rows]``. No alignment, no position update: the
    layer-47 residual rows and the sharded logits stay allocated for the tail. Same contract as :func:`forward_verify`.

    ``roots_into`` (D15): a buffer allocated before any capture that the roots are copied into (the output's ``roots``
    is then that buffer). A root tensor allocated inside the capture lands where an earlier-captured trace keeps its
    intermediates, so replaying that trace between this head and its tail overwrites the tail's input.
    """

    _validate_verify_state(model, verify)
    if verify.split is None:
        raise ValueError("the split verify needs the verify state's split buffers (candidates_constants)")
    if not isinstance(catch_up, bool):
        raise TypeError(f"catch_up must be a bool, got {catch_up!r}")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    split = verify.split
    dram = ttnn.DRAM_MEMORY_CONFIG
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_head:{name}")

    try:
        # D37 item 7a: an eager head (the warm, before any capture) allocates the slot first, so the landing copies
        # compile there; a capture fills it before capturing (a no-op here then)
        fill_prologue_slot(model, verify, state)
        # D37 item 7a: the tail's inputs, before any layer reads them (DQ1: derived straight into the slot)
        selectors, rope, qsa_verify, owned = _head_prologue(model, verify, state, catch_up=catch_up)
        residual = _embed_rows(model, verify.token_row)
        stage("prologue")
        for layer_index in range(BACKBONE_LAYERS):
            residual = _forward_layer_verify(
                model.layers[layer_index],
                residual,
                state.layers[layer_index],
                verify.layers[layer_index],
                prepared_ple_rows=verify.ple_rows if layer_index == PLE_CHECKPOINT_LAYER else None,
                rope_rows=rope,
                qsa_verify=qsa_verify,
                qsa_chunk_constants=verify.qsa_chunk_constants,
                selectors=selectors,
            )
            processed_layers += 1
            stage(f"layer-{layer_index}")
        hidden = model.final_mixer.rows(residual, flat_views=True)
        if split.head_greedy_from_rows:  # HT2: the argmaxes from the candidate rows, no rows greedy chain
            argmax_lanes, logits, candidates = split_head_rows(
                model, hidden, rows=verify.rows, split=split, into=split.candidates_readback
            )
            _deallocate(hidden)
            stage("head")
        else:
            retained: list[Any] = []
            argmax_lanes = _resolve_rows(
                model, hidden, rows=verify.rows, sentinel_tail=verify.accept_constants.sentinel_tail, retain=retained
            )
            _deallocate(hidden)
            (logits,) = retained
            stage("head")
        accept = accept_rows(argmax_lanes, verify.draft_lanes, verify.accept_constants)
        stage("accept")
        if not split.head_greedy_from_rows:
            candidates = split_candidate_rows(model.model_io.lm_head, logits, split, into=split.candidates_readback)
        flat = ttnn.reshape(candidates, (1, 1, 1, verify.rows * CANDIDATE_LANES_PER_ROW))
        if not same_buffer(flat, candidates):  # never free a view's source
            _deallocate(candidates)
        readback = ttnn.concat([accept.accepted_lane, accept.next_token, argmax_lanes, flat], dim=3, memory_config=dram)
        width = head_readback_width(verify.rows)
        if _shape(readback) != (1, 1, 1, width) or readback.dtype != ttnn.float32:
            raise RuntimeError(f"verify head readback must be FP32 [1,1,1,{width}], got {tensor_metadata(readback)}")
        _deallocate(flat, argmax_lanes)
        accept.deallocate()
        if owned:
            qsa_verify.deallocate()
            rope.deallocate()
        if selectors is not None:
            selectors.deallocate()
        if roots_into is not None:
            residual = land_roots(residual, roots_into)
        stage("epilogue")
        return Qwen38TTNNVerifyHeadOutput(readback, residual, logits)
    except BaseException as error:
        model._mark_poisoned("forward_verify_head", processed_layers, error)


def allocate_head_roots(model: Qwen38TTNNTextModel, *, label: str = "verify head roots"):
    """D15: a split head's roots buffer ``[1,4,32,640]`` BF16 hidden-sharded (the layer-47 residual rows' form), to be
    allocated before any trace capture (``forward_verify_head``'s ``roots_into``)."""

    return _allocate_hidden_sharded_zeros(model.mesh_device, model.mesh_contract, RESIDUAL_ROWS_SHAPE, label=label)


def land_roots(residual, roots_into):
    """``residual`` copied into the persistent ``roots_into`` (the head's last op on them); returns ``roots_into``."""

    if _shape(roots_into) != _shape(residual) or roots_into.dtype != residual.dtype:
        raise RuntimeError(f"head roots buffer {tensor_metadata(roots_into)} does not hold {tensor_metadata(residual)}")
    landed = ttnn.copy(residual, roots_into)
    if landed is not None and _tensor_key(landed) != _tensor_key(roots_into):
        raise RuntimeError("verify head roots did not land in their persistent buffer")
    _deallocate(residual)
    return roots_into


def forward_verify_tail(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    head: Qwen38TTNNVerifyHeadOutput,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
    draft_sampler: Any = None,
) -> Qwen38TTNNVerifyOutput:
    """The rest of a split pass once the host wrote its decision (:func:`write_verify_decision`): the alignment rows on
    the head's roots with the host's tokens, the readback row ``[a*, x*, d_1', alignment tokens]``, the accept scalar
    for the next commit, then ``P <- P + a* + 1`` as the last op. ``draft_sampler`` (D21, the split's): ``d_1'`` is
    the device sampler's draw (:func:`_forward_alignment`)."""

    _validate_verify_state(model, verify)
    if verify.split is None:
        raise ValueError("the split verify needs the verify state's split buffers (candidates_constants)")
    if not isinstance(head, Qwen38TTNNVerifyHeadOutput) or not head.active:
        raise ValueError("the verify tail needs the live head output whose roots it reads")
    if _shape(head.roots) != RESIDUAL_ROWS_SHAPE or head.roots.dtype != ttnn.bfloat16:
        raise RuntimeError(f"verify head roots must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(head.roots)}")
    if not isinstance(catch_up, bool):
        raise TypeError(f"catch_up must be a bool, got {catch_up!r}")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    split = verify.split
    dram = ttnn.DRAM_MEMORY_CONFIG

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_tail:{name}")

    try:
        selectors, rope, qsa_verify, owned = _tail_prologue(model, verify, state, catch_up=catch_up)
        accepted_lane = ttnn.to_layout(split.accept_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        accept = Qwen38TTNNAcceptResult(split.accept_tile, accepted_lane, split.accept_index, split.next_token)
        stage("prologue")
        if verify.alignment is None:
            first_draft = verify.accept_constants.sentinel_lane
        else:
            first_draft = _forward_alignment(
                model,
                verify,
                head.roots,
                accept,
                split.alignment_tokens,
                rope_rows=rope,
                qsa_verify=qsa_verify,
                selectors=selectors,
                draft_sampler=draft_sampler,
            )
        stage("alignment")
        readback = ttnn.concat(
            [accept.accepted_lane, accept.next_token, first_draft, split.alignment_tokens], dim=3, memory_config=dram
        )
        if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
            raise RuntimeError(
                f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}"
            )
        if verify.alignment is not None:
            _deallocate(first_draft)
        landed = ttnn.copy(accept.accepted_tile, verify.accepted)
        if landed is not None and _tensor_key(landed) != _tensor_key(verify.accepted):
            raise RuntimeError("verify accept count did not land in its persistent buffer")
        # P <- P + a* + 1: exact UINT32 adds into the resident scalar, the body's last op.
        key = _tensor_key(state.position.scalar)
        advanced = ttnn.add(state.position.scalar, accept.accepted_index, memory_config=dram)
        advanced_next = ttnn.add(advanced, 1, memory_config=dram)
        copied = ttnn.copy(advanced_next, state.position.scalar)
        if _tensor_key(state.position.scalar) != key or (copied is not None and _tensor_key(copied) != key):
            raise RuntimeError("verify position advance did not write the resident scalar in place")
        _deallocate(advanced, advanced_next, accepted_lane)  # the host-written scalars stay
        if owned:  # else the split's slot holds them (D37 item 7a)
            qsa_verify.deallocate()
            rope.deallocate()
        if selectors is not None:
            selectors.deallocate()
        stage("epilogue")
        return Qwen38TTNNVerifyOutput(readback)
    except BaseException as error:
        model._mark_poisoned("forward_verify_tail", 0, error)


def capture_verify_head(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
    roots_into: Any = None,
) -> tuple[Any, Qwen38TTNNVerifyHeadOutput]:
    fill_prologue_slot(model, verify, state)  # D37 item 7a: the tail's inputs, allocated before the capture
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify head capture catch_up={catch_up}"):
                return forward_verify_head(model, verify, state, catch_up=catch_up, roots_into=roots_into)

        trace_id, output = _capture_trace(
            model.mesh_device, cq_id, _body, recorder=recorder, label=f"mtp verify head catch_up={catch_up}"
        )
    return trace_id, output


def capture_verify_tail(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    head: Qwen38TTNNVerifyHeadOutput,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
    draft_sampler: Any = None,
) -> tuple[Any, Qwen38TTNNVerifyOutput]:
    """Capture the tail after the head whose roots it reads; the draft body is captured after this tail's output."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify tail capture catch_up={catch_up}"):
                return forward_verify_tail(
                    model, verify, state, head, catch_up=catch_up, draft_sampler=draft_sampler
                )

        trace_id, output = _capture_trace(
            model.mesh_device, cq_id, _body, recorder=recorder, label=f"mtp verify tail catch_up={catch_up}"
        )
    return trace_id, output


def _verify_head_readback(values: torch.Tensor, *, rows: int) -> Qwen38TTNNVerifyHeadReadback:
    width = head_readback_width(rows)
    if values.numel() != width:
        raise RuntimeError(f"verify head readback has {values.numel()} lanes, expected {width}")
    fixed = len(HEAD_READBACK_FIXED_LANES)
    candidates = values[fixed + CHUNK_ROWS :].reshape(rows, CANDIDATE_LANES_PER_ROW)
    return Qwen38TTNNVerifyHeadReadback(
        accepted=int(values[0].item()),
        next_token=int(values[1].item()),
        argmaxes=tuple(int(value) for value in values[fixed : fixed + rows]),
        candidate_rows=candidates.clone(),
    )


def read_verify_head(head: Qwen38TTNNVerifyHeadOutput, *, rows: int) -> Qwen38TTNNVerifyHeadReadback:
    """Host readback (outside any trace, after a head replay) of the head row from coordinate 0: blocking, it
    completes the head; the host decides on it and writes before the tail is launched."""

    if not head.active:
        raise RuntimeError("verify head tensors were released")
    return _verify_head_readback(ttnn.to_torch(ttnn.get_device_tensors(head.readback)[0]).reshape(-1), rows=rows)


def decide_greedy(tokens: Sequence[int], head: Qwen38TTNNVerifyHeadReadback) -> Qwen38TTNNVerifyDecision:
    """The greedy path's decision: the device's ``(a, t')`` written back (bitwise the fused body: the alignment
    tokens are the argmax lanes), recomputed on the host from the argmaxes and the drafts ``tokens[1:]`` (the longest
    prefix of drafts equal to their targets, then that row's argmax) and required to agree lane for lane."""

    drafts = [int(token) for token in tokens[1:]]
    if len(drafts) + 1 != len(head.argmaxes):
        raise ValueError(f"{len(drafts)} drafts against {len(head.argmaxes)} verify rows")
    accepted = 0
    while accepted < len(drafts) and head.argmaxes[accepted] == drafts[accepted]:
        accepted += 1
    next_token = head.argmaxes[accepted]
    if (accepted, next_token) != (head.accepted, head.next_token):
        raise RuntimeError(
            f"host greedy accept ({accepted}, {next_token}) vs the device's ({head.accepted}, {head.next_token}) "
            f"on argmaxes {head.argmaxes} and drafts {drafts}"
        )
    return Qwen38TTNNVerifyDecision(accepted, next_token, tuple(head.argmaxes), {"accept_checks": 1})


def write_verify_decision(
    model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, decision: Qwen38TTNNVerifyDecision
) -> None:
    """Host writes of one pass's decision (outside any trace, between the head and the tail): the accept scalars,
    the next token and the alignment tokens (``rows`` lanes, then ``ZERO_EMBEDDING_TOKEN``)."""

    split = verify.split
    if split is None:
        raise ValueError("the verify state has no split buffers")
    accepted, next_token = decision.accepted, decision.next_token
    if isinstance(accepted, bool) or type(accepted) is not int or not 0 <= accepted < verify.rows:
        raise ValueError(f"accept count must be an int in [0,{verify.rows}), got {accepted!r}")
    if isinstance(next_token, bool) or type(next_token) is not int or next_token < 0:
        raise ValueError(f"next token must be a non-negative int, got {next_token!r}")
    tokens = [int(token) for token in decision.alignment_tokens]
    if len(tokens) != verify.rows or any(token < ZERO_EMBEDDING_TOKEN for token in tokens):
        raise ValueError(f"alignment tokens must be {verify.rows} ids (or the zero-embedding sentinel), got {tokens}")
    if tokens[accepted] != next_token:
        raise ValueError(f"alignment token {tokens[accepted]} at row {accepted} is not the next token {next_token}")
    lanes = torch.full(TOKEN_ROW_SHAPE, float(ZERO_EMBEDDING_TOKEN))
    lanes[..., : verify.rows] = torch.tensor(tokens, dtype=torch.float32)
    replicate = replicate_tensor_2d_mesh_mapper(model.mesh_device)
    for target, host, layout in (
        (split.accept_tile, torch.full((1, 1, 1, 1), float(accepted)), ttnn.TILE_LAYOUT),
        (split.accept_index, torch.full((1, 1, 1, 1), accepted, dtype=torch.int32), ttnn.ROW_MAJOR_LAYOUT),
        (split.next_token, torch.full((1, 1, 1, 1), float(next_token)), ttnn.ROW_MAJOR_LAYOUT),
        (split.alignment_tokens, lanes, ttnn.ROW_MAJOR_LAYOUT),
    ):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(host, dtype=target.dtype, layout=layout, mesh_mapper=replicate), target
        )
    if split.draft_sampler is not None:
        # D21: the next drafts' policy (greedy unless the decision samples them) and, sampled, their uniforms and the
        # alignment row index
        split.draft_sampler.write_decision(accepted, decision.draft_policy, decision.draft_uniforms)


# --------------------------------------------------------------------------- D26: the split pass decided on device

SPEC_DEVICE_ACCEPT_ENV = "QWEN38_MTP_SPEC_DEVICE_ACCEPT"


def spec_device_accept_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """``QWEN38_MTP_SPEC_DEVICE_ACCEPT``: 1 / unset / empty (the default since D31) lets ``fused.mtp_spec_accept``
    decide the split passes of the requests its planner admits (D26: speculative sampling over D21's device-sampled
    drafts, the device-theta law); 0 keeps every split pass host-decided, bitwise the pre-D26 forms. Any other value is
    an error (as ``QWEN38_MTP_SAMPLED_DRAFTS``). Needs the D21 draft sampler: with ``QWEN38_MTP_SAMPLED_DRAFTS=0`` the
    split carries no accept program."""

    env = os.environ if environ is None else environ
    raw = env.get(SPEC_DEVICE_ACCEPT_ENV, "1").strip()
    if raw not in ("0", "1", ""):
        raise ValueError(f"{SPEC_DEVICE_ACCEPT_ENV} must be 0 or 1, got {raw!r}")
    return raw != "0"


def fused_candidates_resolved(environ: Mapping[str, str] | None = None) -> bool:
    """The split's ``fused_candidates`` (D32; the default since D34): the split verify's candidate rows (head, tail,
    draft) from the ``greedy_tail`` scan's per-core candidate lists instead of ``ttnn.topk``, wherever the
    ``candidate_row`` fused kernel the rows need is enabled (``QWEN38_FUSED_OFF`` naming it keeps the topk chain). The
    scan gives the chain's values lane for lane and the ids in (value desc, id asc) order; ttnn.topk leaves a tie
    group's ids unordered, and at a tie across a shard's 32nd place the scan keeps the lowest ids. Every consumer orders
    a row by (value desc, id asc) first (``device_sampler_reference``, ``mtp_accept.row_kept_set``, the host's
    ``_candidate_scores``)."""

    env = os.environ if environ is None else environ
    from models.demos.blackhole.qwen38_flash_next.ttnn import fused as fused_kernels
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail as fused_greedy_tail

    return fused_kernels.enabled(fused_greedy_tail.CANDIDATE_ROW, env)


def sampler_merge_resolved(*, fused_candidates: bool, environ: Mapping[str, str] | None = None) -> bool:
    """D37 item 8: whether a split's draft sampler merges the shard lists (``sampler_tail``'s ``sorted_rows``): only on
    canonical rows (``fused_candidates``); ``QWEN38_FUSED_OFF`` naming ``mtp_sampler_merge`` keeps the selection."""

    if not fused_candidates:
        return False
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

    return drafter_switches.switch_on(drafter_switches.MTP_SAMPLER_MERGE, environ)


def greedy_from_row_resolved(
    *, draft_sampler: Any, fused_candidates: bool, environ: Mapping[str, str] | None = None
) -> bool:
    """D37 item 2: whether a split drops its greedy chain and lets every draw take the greedy id from its candidate row.
    Only canonical rows qualify (``fused_candidates``: the greedy_tail scan's (value desc, id asc) lists; ttnn.topk
    leaves tie groups unordered), and only a split with a draft sampler draws. ``QWEN38_FUSED_OFF`` naming
    ``sampler_greedy_from_row`` keeps the chain."""

    if draft_sampler is None or not fused_candidates:
        return False
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as fused_sampler_tail

    return fused_sampler_tail.greedy_from_row_enabled(environ)


def head_greedy_from_rows_resolved(*, fused_candidates: bool, environ: Mapping[str, str] | None = None) -> bool:
    """HT2: whether a split's verify head takes its greedy ids from its candidate rows (no rows greedy chain). Only
    canonical rows qualify (``fused_candidates``, as D37 item 2); ``QWEN38_FUSED_OFF`` naming
    ``mtp_head_greedy_from_rows`` keeps the chain."""

    if not fused_candidates:
        return False
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail as fused_greedy_tail

    return fused_greedy_tail.head_greedy_from_rows_enabled(environ)


def split_head_rows(model: Qwen38TTNNTextModel, hidden_rows, *, rows: int, split, into):
    """HT2: the split verify head's LM head, candidate rows and greedy ids without the rows greedy chain.

    The ``rows`` real rows' sharded logits on the verify head (the LM head's chunks under ``mtp_lm_head_chunks``, else
    the concat), their canonical candidate rows (:func:`split_candidate_rows`, landed in ``into``) and from those the
    FP32 ROW_MAJOR ``[1,1,1,32]`` row of per-row global greedy ids, lanes past ``rows`` = ``ZERO_EMBEDDING_TOKEN``
    (``greedy_tail.rows_greedy``): bitwise :func:`_resolve_rows`' lanes. Returns ``(lanes, logits, candidates)``;
    ``logits`` stay allocated (release with :func:`release_logits`), ``candidates`` is the gathered rows tensor."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail as fused_greedy_tail

    if not split.head_greedy_from_rows:
        raise ValueError("split_head_rows needs a split with head_greedy_from_rows")
    lm_head = model.model_io.lm_head
    dram = ttnn.DRAM_MEMORY_CONFIG
    if rows == CHUNK_ROWS:
        head_rows = hidden_rows
    else:
        head_rows = ttnn.slice(hidden_rows, (0, 0, 0, 0), (1, 1, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
        head_rows.update_tensor_topology(hidden_rows.tensor_topology())
    logits = drafter_logits(lm_head, head_rows, chunks=logit_chunks_enabled(), fused=False)  # its host fallback reads them
    if rows != CHUNK_ROWS:
        _deallocate(head_rows)
    candidates = split_candidate_rows(lm_head, logits, split, into=into)
    lanes = fused_greedy_tail.rows_greedy(
        candidates, lm_head.weights.token_row.owner_tie_break, sentinel=ZERO_EMBEDDING_TOKEN
    )
    if _shape(lanes) != TOKEN_ROW_SHAPE or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"resolved verify lanes must be FP32 ROW_MAJOR {TOKEN_ROW_SHAPE}, got {tensor_metadata(lanes)}")
    return lanes, logits, candidates


def logit_buffers(logits) -> tuple[Any, ...]:
    """The device tensors of sharded logits: the tensor, or each of its chunks (:class:`LogitChunks`)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.greedy_tail import LogitChunks

    tensor = logits.tensor
    if getattr(tensor, "fused_head_form", False):  # HT3: lm_head_topk's live forms and its input
        return tensor.buffers()
    return tuple(tensor.tensors) if isinstance(tensor, LogitChunks) else (tensor,)


def head_logits_rows(model: Qwen38TTNNTextModel, hidden_rows, *, rows: int, chunks: bool | None = None):
    """D37 item 2: :func:`_resolve_rows`' LM head without its greedy chain: the ``rows`` real rows' sharded logits,
    read only by the candidate rows' scan; with ``chunks`` (item 3a; None: ``logit_chunks_enabled``) the LM head's
    chunks unconcatenated. Release them with :func:`release_logits`. The drafter's head (:func:`drafter_lm_head`)."""

    lm_head = drafter_lm_head(model)
    if chunks is None:
        chunks = logit_chunks_enabled()
    if rows == CHUNK_ROWS:
        return drafter_logits(lm_head, hidden_rows, chunks=chunks)
    head_rows = ttnn.slice(hidden_rows, (0, 0, 0, 0), (1, 1, rows, LOCAL_HIDDEN_SIZE), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    head_rows.update_tensor_topology(hidden_rows.tensor_topology())
    logits = drafter_logits(lm_head, head_rows, chunks=chunks)
    _deallocate(head_rows)
    return logits


def logit_chunks_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """D37 item 3a: whether the drafter's scan-only LM-head reads take the chunks (``QWEN38_FUSED_OFF`` naming
    ``mtp_lm_head_chunks`` keeps the concat)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

    return drafter_switches.switch_on(drafter_switches.MTP_LM_HEAD_CHUNKS, environ)


def drafter_logits(lm_head, hidden, *, chunks: bool, fused: bool = True):
    """The LM head's sharded logits of ``hidden``; with ``chunks`` (D37 item 3a) its column chunks unconcatenated
    (``Qwen38TTNNLMHead.logit_chunks``), for callers whose every reader is a greedy_tail scan. ``fused`` (HT3): the
    drafter's reads may take lm_head_topk's form (no logits); the verify head's split keeps the chunks."""

    if chunks and hasattr(lm_head, "logit_chunks"):
        return lm_head.logit_chunks(hidden, fused=fused)
    return lm_head(hidden)


def draft_step_chunks(lm_head, split, *, sampled: bool) -> bool:
    """D37 item 3a: whether a draft step's logits can stay chunks: its greedy read is the one-row scan (greedy_tail
    bound at the LM head) and, when it samples, its candidate row is the scan's (``split.fused_candidates``)."""

    if not logit_chunks_enabled() or not getattr(lm_head, "greedy_tail_fused", False) or not hasattr(lm_head, "logit_chunks"):
        return False
    return not sampled or bool(getattr(split, "fused_candidates", False))


def fused_form_warm_needed(lm_head, environ: Mapping[str, str] | None = None, *, split: Any = None) -> bool:
    """D37 items 3a and 2: whether the MTP warm compiles the fused form's 1-row greedy chain
    (:func:`warm_fused_chunk_programs`). A sampled chain's warm runs the split forms only, and on main their sampled
    drafts also ran the fused draft's greedy chain (D32: the captured greedy draft shares its programs). Two D37 items
    break that sharing:

    - 3a: with the drafter's chunk reads on, the fused form's greedy scan on the chunks (its draft steps, item 7b's
      row-a head) is a program the split drafts never run (they take the candidate-row scan).
    - 2: with ``split.greedy_from_row`` the split drafts drop their greedy chain altogether.

    Both off (``QWEN38_FUSED_OFF`` naming ``mtp_lm_head_chunks`` and ``sampler_greedy_from_row``): main's warm."""

    if bool(getattr(split, "greedy_from_row", False)):
        return True
    if not getattr(lm_head, "greedy_tail_fused", False) or not hasattr(lm_head, "logit_chunks"):
        return False
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches

    return drafter_switches.switch_on(drafter_switches.MTP_LM_HEAD_CHUNKS, environ)


def warm_fused_chunk_programs(model, verify) -> bool:
    """D37 items 3a and 2: compile the fused draft's 1-row greedy chain (final mixer, the LM head on the logits form the
    fused draft reads (chunks under 3a, else the concat), scan, merge, resolve, the lane) on ``alignment.residual``
    without a model pass: no MoE layer runs, so the expert cache, the KV pages and the position are untouched (an extra
    warm pass would move the cache's state away from main's). Before any capture, misses allowed. Returns whether it
    ran."""

    lm_head = model.model_io.lm_head
    if not fused_form_warm_needed(lm_head, split=getattr(verify, "split", None)):
        return False
    dram = ttnn.DRAM_MEMORY_CONFIG
    chunked = draft_step_chunks(lm_head, getattr(verify, "split", None), sampled=False)  # the fused draft's form
    hidden = verify.alignment.final_mixer(verify.alignment.residual)
    logits = lm_head.logit_chunks(hidden) if chunked else lm_head(hidden)  # forward_draft's literal form
    _deallocate(hidden)
    candidates = lm_head.greedy_candidates(logits, values_by_gather=True)
    release_logits(logits)
    resolved = lm_head.resolve_greedy_on_device(candidates)
    _deallocate(candidates.local_indices, candidates.local_values)
    resolved_lanes = ttnn.to_layout(resolved, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    _deallocate(resolved)
    lane = _lane(resolved_lanes, 0)
    _deallocate(resolved_lanes, lane)
    return True


def warm_verify_chain_programs(model, verify) -> bool:
    """HT2: compile the fused verify's rows greedy chain (:func:`_resolve_rows` at the verify rows: the LM head's concat,
    to_layout, argmax, the gather, the resolve and the sentinel concat) without a model pass, when the split head no
    longer runs it (``split.head_greedy_from_rows``): a sampled chain's warm runs the split forms only, whose head
    compiled these programs for the fused verify's capture on main. Final mixer rows on a zero roots buffer, then the
    chain; no MoE layer runs (the expert cache, the KV pages and the position stay main's). Before any capture, misses
    allowed. Returns whether it ran."""

    split = getattr(verify, "split", None)
    if not bool(getattr(split, "head_greedy_from_rows", False)):
        return False
    roots = allocate_head_roots(model, label="verify chain warm rows")
    hidden = model.final_mixer.rows(roots, flat_views=True)
    lanes = _resolve_rows(model, hidden, rows=verify.rows, sentinel_tail=verify.accept_constants.sentinel_tail)
    _deallocate(hidden, lanes, roots)
    return True


def warm_sampled_head_programs(model, verify) -> bool:
    """D39: compile the sampled-draft twins' programs on the drafter-only head (the 1-row form: final mixer, the head on
    the logits form a sampled draft reads, the candidate-row scan into the first row (the row-a head) and the scratch
    row (a draft step)) on ``alignment.residual`` without a model pass: no MoE layer runs, so the expert cache, the KV
    pages and the position are untouched (D37's lesson: an extra warm pass moves the cache's state at serve start and
    greedy requests drift). Before any capture, misses allowed. Returns whether it ran."""

    split = getattr(verify, "split", None)
    sampler = getattr(split, "draft_sampler", None)
    if not sampled_head_twins_wanted(model, sampler, split):
        return False
    alignment = verify.alignment
    with sampled_draft_head(model):
        lm_head = drafter_lm_head(model)
        chunked = draft_step_chunks(lm_head, split, sampled=True)
        hidden = alignment.final_mixer(alignment.residual)
        for into in (sampler.first_row, sampler.scratch_row):
            logits = drafter_logits(lm_head, hidden, chunks=chunked)
            row = split_candidate_rows(lm_head, logits, split, into=into)
            release_logits(logits)
            if not same_buffer(row, into):
                _deallocate(row)
        _deallocate(hidden)
    return True


def release_logits(logits) -> None:
    """Free sharded logits from :func:`drafter_logits`: the tensor, or each of its chunks."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.greedy_tail import LogitChunks

    tensor = logits.tensor
    if getattr(tensor, "fused_head_form", False):  # HT3: the fused head's forms and its input
        tensor.release()
        return
    _deallocate(*(tensor.tensors if isinstance(tensor, LogitChunks) else (tensor,)))


def split_candidate_rows(lm_head, logits, split, *, into):
    """The split verify's candidate rows of ``logits`` (1..32 rows) landed in ``into``: the topk chain
    (``lm_head.sampling_candidates``), or with ``split.fused_candidates`` (D32) the greedy_tail scan's rows."""

    if split.fused_candidates:
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail as fused_greedy_tail

        return fused_greedy_tail.sampling_candidates_rows_fused(lm_head, logits, split.candidates_constants, into=into)
    return lm_head.sampling_candidates(logits, split.candidates_constants, into=into)


@dataclass(frozen=True)
class Qwen38TTNNSpecPlan:
    """The host's plan of one device-decided split pass (D26): the control row's ``mode`` (``mtp_spec_accept``'s
    0 greedy copy, 1 point mass, 2 / 3 speculative with q from the lane's own / the batch's wide row), its k + 1
    acceptance uniforms, the k uniforms the incoming drafts were drawn with, and the next drafts' policy and uniforms
    (None: greedy, the argmax drafts). ``sampled``: a sampled request's pass."""

    mode: int
    accept_uniforms: tuple[float, ...] = ()
    previous_uniforms: tuple[float, ...] = ()
    draft_policy: Any = None
    draft_uniforms: tuple[float, ...] | None = None
    sampled: bool = False

    def control_row(self, drafts: int) -> torch.Tensor:
        return spec_accept_module.control_row(
            self.mode,
            drafts=drafts,
            accept_uniforms=self.accept_uniforms,
            previous_uniforms=self.previous_uniforms,
            next_uniforms=() if self.draft_uniforms is None else self.draft_uniforms,
        )


GREEDY_SPEC_PLAN = Qwen38TTNNSpecPlan(spec_accept_module.MODE_GREEDY)


@dataclass(frozen=True)
class Qwen38TTNNSpecStatistics:
    """``mtp_spec_accept``'s statistics row parsed: the rule that decided (``mode``; a speculative request whose drafts
    missed their q rows reads 1) and the one requested, a* and x*, whether x* came from a residual / the bonus draw,
    the miss and guard masks, the drawing row's kept lanes, the per-row acceptance ratios min(1, p/q) of the evaluated
    rows (point mass: p(d)), and the uniforms consumed."""

    row: tuple[float, ...]
    mode: int
    requested: int
    accepted: int
    token: int
    resampled: bool
    miss_mask: int
    guard_mask: int
    kept: int
    ratios: tuple[float, ...]
    draws: int

    @property
    def draft_mismatch(self) -> bool:
        return self.requested in (spec_accept_module.MODE_SPEC_A, spec_accept_module.MODE_SPEC_B) and bool(
            self.miss_mask
        )


def parse_spec_statistics(values: torch.Tensor) -> Qwen38TTNNSpecStatistics:
    sa = spec_accept_module
    lanes = values.reshape(-1).to(torch.float32)
    if lanes.numel() != sa.STATS_LANES:
        raise RuntimeError(f"spec accept statistics row has {lanes.numel()} lanes, expected {sa.STATS_LANES}")
    row = tuple(float(value) for value in lanes.tolist())
    return Qwen38TTNNSpecStatistics(
        row=row,
        mode=int(row[sa.STAT_MODE]),
        requested=int(row[sa.STAT_REQUESTED]),
        accepted=int(row[sa.STAT_ACCEPTED]),
        token=int(row[sa.STAT_TOKEN]),
        resampled=bool(row[sa.STAT_RESAMPLED]),
        miss_mask=int(row[sa.STAT_MISS]),
        guard_mask=int(row[sa.STAT_GUARD]),
        kept=int(row[sa.STAT_KEPT]),
        ratios=tuple(value for value in row[sa.STAT_RATIO : sa.STAT_DRAWS] if value >= 0),
        draws=int(row[sa.STAT_DRAWS]),
    )


def read_spec_statistics(verify: Qwen38TTNNVerifyState) -> Qwen38TTNNSpecStatistics:
    """Host readback (after a device-decided split pass) of the statistics row the accept program wrote."""

    if verify.split is None or verify.split.spec_control is None:
        raise ValueError("the verify state has no device speculative accept")
    return parse_spec_statistics(ttnn.to_torch(ttnn.get_device_tensors(verify.split.statistics)[0]))


def spec_accept_ready(verify: Qwen38TTNNVerifyState | None) -> bool:
    split = getattr(verify, "split", None)
    return (
        split is not None
        and getattr(split, "spec_control", None) is not None
        and getattr(split, "draft_sampler", None) is not None
    )


def spec_accept_lane(
    verify: Qwen38TTNNVerifyState, head_readback, *, head_offset: int = 0, q_b: Any = None, q_b_offset: int = 0
):
    """One lane's ``mtp_spec_accept`` inputs: the head row (at ``head_offset``), the lane's draft lanes, its draft
    sampler (q source A: its own wide row; its policy, table, uniforms and q_index) and split buffers; q source B
    (the batch wide row) defaults to source A."""

    if not spec_accept_ready(verify):
        raise ValueError("the device speculative accept needs the split's control row and its draft sampler")
    split = verify.split
    sampler = split.draft_sampler
    if q_b is None:
        q_b, q_b_offset = sampler.wide_row, sampler.pass_row_width
    return spec_accept_module.SpecAcceptLane(
        head=head_readback,
        head_offset=head_offset,
        draft_lanes=verify.draft_lanes,
        q_a=sampler.wide_row,
        q_a_offset=sampler.pass_row_width,
        q_b=q_b,
        q_b_offset=q_b_offset,
        policy_row=sampler.constants.policy_row,
        weight_table=sampler.constants.weight_table,
        control=split.spec_control,
        accept_tile=split.accept_tile,
        accept_index=split.accept_index,
        next_token=split.next_token,
        alignment_tokens=split.alignment_tokens,
        statistics=split.statistics,
        sampler_uniforms=sampler.uniforms,
        q_index=sampler.q_index,
    )


SPEC_LANES = CANDIDATE_LANES_PER_ROW // 2  # one candidate row: [values | ids] of this many lanes


def forward_spec_accept(
    verify: Qwen38TTNNVerifyState, head: Qwen38TTNNVerifyHeadOutput, *, q_b: Any = None, q_b_offset: int = 0
):
    """The accept program between the split head and tail (B=1): decides the pass into the split's buffers. ``q_b``
    (a B=2 lane's own pass): the lane's segment of the batch wide row, where a batch pass landed its next drafts' q
    rows (source B), so the first own pass after a batch pass stays speculative; unset, source B is source A."""

    if not isinstance(head, Qwen38TTNNVerifyHeadOutput) or not head.active:
        raise ValueError("the device accept reads the live split head's readback row")
    statistics = spec_accept_module.mtp_spec_accept(
        [spec_accept_lane(verify, head.readback, q_b=q_b, q_b_offset=q_b_offset)], rows=verify.rows, lanes=SPEC_LANES
    )
    if _tensor_key(statistics) != _tensor_key(verify.split.statistics):
        raise RuntimeError("the spec accept statistics did not land in the split's statistics row")
    return statistics


def capture_spec_accept(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    head: Qwen38TTNNVerifyHeadOutput,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
    q_b: Any = None,
    q_b_offset: int = 0,
) -> tuple[Any, None]:
    """Capture the accept program alone (no MoE: one segment on the hybrid chain), after the head it reads
    (``q_b``: :func:`forward_spec_accept`)."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard("verify spec accept capture"):
                forward_spec_accept(verify, head, q_b=q_b, q_b_offset=q_b_offset)

        trace_id, _ = _capture_trace(model.mesh_device, cq_id, _body, recorder=recorder, label="mtp verify spec accept")
    return trace_id, None


def write_spec_control(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, plan: Qwen38TTNNSpecPlan) -> None:
    """Host writes of a device-decided pass (before its head): the control row, and the draft sampler's policy when it
    changes. The device writes q_index and the uniforms row on the sampled modes, so the sampler's cached q_index is
    forgotten."""

    if not spec_accept_ready(verify):
        raise ValueError("the verify state has no device speculative accept")
    sampler = verify.split.draft_sampler
    host = plan.control_row(verify.drafts)
    replicate = replicate_tensor_2d_mesh_mapper(model.mesh_device) if model.mesh_device.get_num_devices() > 1 else None
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(host, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate),
        verify.split.spec_control,
    )
    policy = plan.draft_policy
    sampler.write_policy(policy if policy is not None and not policy.greedy else None)
    if plan.mode != spec_accept_module.MODE_GREEDY:
        sampler.written_accept = -1  # the device wrote q_index
    if policy is not None and not policy.greedy:
        sampler.passes_sampled += 1


def spec_decision(
    plan: Qwen38TTNNSpecPlan, readback: Qwen38TTNNVerifyReadback, statistics: Qwen38TTNNSpecStatistics
) -> Qwen38TTNNVerifyDecision:
    """The decision record of a device-decided pass (what the device wrote; checked against the pass row)."""

    if (readback.accepted, readback.next_token) != (statistics.accepted, statistics.token):
        raise RuntimeError(
            f"pass row ({readback.accepted}, {readback.next_token}) is not the device decision "
            f"({statistics.accepted}, {statistics.token})"
        )
    if statistics.requested != plan.mode:
        raise RuntimeError(f"the accept program ran mode {statistics.requested}, the host planned {plan.mode}")
    record: dict[str, Any] = {"device_spec": True, "mode": statistics.mode}
    if plan.sampled:
        record.update(
            sampled=True,
            draws=statistics.draws,
            fallbacks=0,
            resampled=statistics.resampled,
            acceptance_probabilities=list(statistics.ratios),
            draft_mismatch=statistics.draft_mismatch,
            guard_deviations=bin(statistics.guard_mask).count("1"),
        )
        if statistics.mode in (spec_accept_module.MODE_SPEC_A, spec_accept_module.MODE_SPEC_B):
            record["speculative"] = True
    return Qwen38TTNNVerifyDecision(
        statistics.accepted,
        statistics.token,
        tuple(readback.argmaxes),
        record,
        draft_policy=plan.draft_policy,
        draft_uniforms=plan.draft_uniforms,
    )


# --------------------------------------------------------------------------- the device-decided sampled form

DEVICE_ACCEPT_ARITHMETIC = "device-theta"  # the accept program's law: the sampler tail's table weights, fp32 products


@dataclass(frozen=True)
class Qwen38TTNNAcceptStatistics:
    """The accept program's statistics row parsed (``fused.mtp_accept``'s lanes): ``weights[j]`` = w_j(d_{j+1}) and
    ``totals[j]`` = S_j per evaluated row (the rows up to the first rejection), ``guard_mask`` (bit j: row j's kept
    minimum did not clear the shard floor), ``resampled`` (a draft was rejected and x* drawn from its row), the
    device's ``accepted`` a* and ``token`` x*, ``theta`` (the draw's fp32 product) and ``kept`` (the drawing row's
    kept lanes).  ``row`` is the 16 lanes as read: the pass record's ``statistics``."""

    row: tuple[float, ...]
    weights: tuple[int, ...]
    totals: tuple[int, ...]
    guard_mask: int
    resampled: bool
    accepted: int
    token: int
    theta: float
    kept: int

    @property
    def guard_deviations(self) -> int:
        return bin(self.guard_mask).count("1")


def parse_accept_statistics(values: torch.Tensor) -> Qwen38TTNNAcceptStatistics:
    """The 16-lane row (as ``AcceptReference.statistics_row`` lays it out) parsed; -1 in a total marks an unevaluated
    row."""

    ma = mtp_accept_module
    lanes = values.reshape(-1).to(torch.float32)
    if lanes.numel() != ma.STATS_LANES:
        raise RuntimeError(f"accept statistics row has {lanes.numel()} lanes, expected {ma.STATS_LANES}")
    row = tuple(float(value) for value in lanes.tolist())
    evaluated = [j for j in range(ma.STAT_TOTAL - ma.STAT_WEIGHT) if row[ma.STAT_TOTAL + j] >= 0]
    return Qwen38TTNNAcceptStatistics(
        row=row,
        weights=tuple(int(row[ma.STAT_WEIGHT + j]) for j in evaluated),
        totals=tuple(int(row[ma.STAT_TOTAL + j]) for j in evaluated),
        guard_mask=int(row[ma.STAT_GUARD]),
        resampled=bool(row[ma.STAT_RESAMPLED]),
        accepted=int(row[ma.STAT_ACCEPTED]),
        token=int(row[ma.STAT_TOKEN]),
        theta=row[ma.STAT_THETA],
        kept=int(row[ma.STAT_KEPT]),
    )


def read_accept_statistics(verify: Qwen38TTNNVerifyState) -> Qwen38TTNNAcceptStatistics:
    """Host readback (outside any trace, after a device-decided pass and the draft that followed it) of the accept
    program's statistics row from coordinate 0."""

    if verify.split is None:
        raise ValueError("the verify state has no split buffers")
    return parse_accept_statistics(ttnn.to_torch(ttnn.get_device_tensors(verify.split.statistics)[0]))


def read_candidate_rows(verify: Qwen38TTNNVerifyState) -> torch.Tensor:
    """Host readback (outside any trace) of the rows' candidate rows the head landed, fp32 ``[rows, 256]`` from
    coordinate 0: what the device decided on (a ledger's record, or the warm's reference input)."""

    if verify.split is None:
        raise ValueError("the verify state has no split buffers")
    values = ttnn.to_torch(ttnn.get_device_tensors(verify.split.candidates_readback)[0])
    return values.reshape(verify.rows, CANDIDATE_LANES_PER_ROW).to(torch.float32).clone()


def forward_verify_sampled(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    constants: Any,
    *,
    catch_up: bool,
    observer: Callable[[str], Any] | None = None,
) -> Qwen38TTNNVerifyOutput:
    """The device-decided sampled pass, one body: :func:`forward_verify_head`, then ``fused.mtp_accept`` deciding the
    pass on device into the split's decision buffers (as :func:`write_verify_decision` writes them) and
    ``split.statistics``, then :func:`forward_verify_tail`. Same contract as :func:`forward_verify`. The eager warm must
    run this very function: a program the warm did not compile cannot be loaded inside a capture."""

    if verify.split is None:
        raise ValueError("the device-decided sampled pass needs the verify state's split buffers")
    for name in ("policy_row", "uniforms", "weight_table"):
        if not hasattr(constants, name):
            raise TypeError(f"constants need the sampler tail's {name} (Qwen38TTNNSamplerTailConstants, rows = k + 1)")
    split = verify.split
    head = forward_verify_head(model, verify, state, catch_up=catch_up, observer=observer)
    try:
        statistics = mtp_accept_module.mtp_accept(
            split.candidates_readback,
            verify.draft_lanes,
            constants,
            accept_tile=split.accept_tile,
            accept_index=split.accept_index,
            next_token=split.next_token,
            alignment_tokens=split.alignment_tokens,
            statistics=split.statistics,
        )
        if _tensor_key(statistics) != _tensor_key(split.statistics):
            raise RuntimeError("the accept statistics did not land in the split's statistics row")
        if observer is not None:
            observer("verify_sampled:accept")
    except BaseException as error:
        head.release_tensors()
        model._mark_poisoned("forward_verify_sampled", BACKBONE_LAYERS, error)
    output = forward_verify_tail(model, verify, state, head, catch_up=catch_up, observer=observer)
    head.release_tensors()
    return output


def capture_verify_sampled(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    constants: Any,
    *,
    catch_up: bool,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
) -> tuple[Any, Qwen38TTNNVerifyOutput]:
    """Capture the device-decided sampled pass as one trace; the draft body is captured after its output (the row it
    lands), the policy and the uniforms the program reads are host-written before every replay."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"verify sampled capture catch_up={catch_up}"):
                return forward_verify_sampled(model, verify, state, constants, catch_up=catch_up)

        trace_id, output = _capture_trace(
            model.mesh_device, cq_id, _body, recorder=recorder, label=f"mtp verify sampled catch_up={catch_up}"
        )
    return trace_id, output


# --------------------------------------------------------------------------- the commit body (split form)


def forward_commit(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    observer: Callable[[str], Any] | None = None,
    gdn_committed: bool = False,
):
    """The commits of one pass as their own body: every layer's PLE / GDN / QSA commit of the previous pass's
    accepted prefix, then the MTP alignment layer's raw-history commit. ``gdn_committed`` (dg11: the batch's
    :func:`commit_gdn_lanes` already ran this lane's GDN commits) skips the GDN layers' commits.

    Lets a pass run ``draft -> commit -> forward_verify(catch_up=False)`` so the commit replay overlaps the host's PLE
    lookup. No host tensor, no position change.
    """

    _validate_verify_state(model, verify)
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    processed_layers = 0

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"commit:{name}")

    try:
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants)
        stage("selectors")
        for layer, generic_state, layer_verify in zip(model.layers, state.layers, verify.layers):
            if layer.ple is not None:
                layer.ple.commit_rows(layer_verify.ple, selectors)
                generic_state.ple.token_context = None
            if isinstance(layer.attention, Qwen38TTNNGDN):
                if not gdn_committed:
                    layer.attention.commit_rows(
                        generic_state.attention,
                        layer_verify.attention,
                        selectors,
                        step_committed_rows=layer_verify.gdn_step_anchor,
                    )
            else:
                layer.attention.commit_verify(layer_verify.attention, selectors)
            processed_layers += 1
            stage(f"layer-{layer.layer_index}")
        if verify.alignment is not None:
            verify.alignment.layer.attention.commit_verify(verify.alignment.verify_state.attention, selectors)
        stage("alignment")
        selectors.deallocate()
    except BaseException as error:
        model._mark_poisoned("forward_commit", processed_layers, error)


def commit_gdn_lanes(model: Qwen38TTNNTextModel, lanes) -> bool:
    """dg11: every GDN layer's commit of two or more lanes (``lanes``: each lane's ``(verify, state)``), one program
    per layer for all lanes (``Qwen38TTNNGDN.commit_rows_batch``). All or nothing: returns False with nothing run
    unless every GDN layer serves it for every lane; then each lane's ``forward_commit`` runs with
    ``gdn_committed=True``. Each lane's GDN states are bitwise its own ``forward_commit``'s (the lanes' states are
    disjoint and the GDN commits are independent of the layers' other commits)."""

    if len(lanes) < 2 or model.poisoned:
        return False
    for verify, _ in lanes:
        _validate_verify_state(model, verify)
    plan = []
    for index, layer in enumerate(model.layers):
        if not isinstance(layer.attention, Qwen38TTNNGDN):
            continue
        entries = [
            (state.layers[index].attention, verify.layers[index].attention, verify.accepted, verify.layers[index].gdn_step_anchor)
            for verify, state in lanes
        ]
        if not layer.attention.commit_rows_batch_admits(entries):
            return False
        plan.append((layer, entries))
    processed_layers = 0
    try:
        for layer, entries in plan:
            if not layer.attention.commit_rows_batch(entries):
                raise RuntimeError(f"the batched GDN commit stopped serving layer {layer.layer_index}")
            processed_layers += 1
    except BaseException as error:
        model._mark_poisoned("commit_gdn_lanes", processed_layers, error)
    return True


def capture_commit(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    state: Qwen38TTNNTextModelGenericState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
) -> Any:
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard("commit capture"):
                forward_commit(model, verify, state)

        trace_id, _ = _capture_trace(model.mesh_device, cq_id, _body, recorder=recorder, label="mtp commit")
    return trace_id


# --------------------------------------------------------------------------- the draft body


@dataclass(frozen=True)
class Qwen38TTNNDraftState:
    """Fixed-address buffers of the draft body: the MTP layer at one real row on the verify path's 32-row operands.

    ``qsa_state`` is the MTP layer's own draft raw history (the alignment state keeps its window for the pass's real
    commit); ``advance_selectors`` are the constant a = 0 selectors (the previous draft row joins the history);
    ``pass_row`` is the verify readback row this draft followed, then the next pass's ``[t', d_1 .. d_k, -1 ...]``.
    """

    drafts: int
    qsa_state: Any
    qsa_constants: qsa_module.Qwen38TTNNQSAVerifyConstants
    layer_state: Qwen38TTNNVerifyLayerState
    zero_accept: Any
    advance_selectors: gdn_module.Qwen38TTNNRowsSelectors
    sentinel_rest: Any
    pass_row: Any
    _owner: object = field(repr=False, compare=False)
    # D19: a UINT32 ROW_MAJOR [1,1,1,32] zero row when the draft rows derive their QSA inputs through the
    # position_derive lanes program (draft_derive_fused); None keeps the op chain.
    zero_row: Any = None


def draft_derive_fused(model) -> bool:
    """D19 ([[2026-11-28 - q38fn d19 mtp draft tt]]): whether the draft rows take
    ``qsa.derive_qsa_single_row_chunk`` (bitwise the chain): wherever the model runs the fused position derive."""

    return getattr(model, "_position_derive", None) is not None


def _validate_draft_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState):
    _validate_verify_state(model, verify)
    if verify.alignment is None:
        raise ValueError("the draft body needs the verify state's MTP alignment components")
    if not isinstance(draft, Qwen38TTNNDraftState) or draft._owner is not model._state_owner:
        raise ValueError("draft state was not allocated by this model owner")
    if draft.drafts != verify.drafts or draft.qsa_constants.rows != 1 or draft.advance_selectors.rows != verify.rows:
        raise ValueError(f"draft state (k={draft.drafts}) does not match the verify state (k={verify.drafts})")
    if draft.qsa_constants.chunk is not verify.qsa_chunk_constants:
        raise ValueError("draft QSA constants must sit beside the verify state's chunk constants")
    _validate_layer_verify_state(verify.alignment.layer, draft.layer_state, 1, 1)
    if draft.layer_state.attention is not draft.qsa_state or draft.layer_state.moe is not verify.alignment.layer.mlp:
        raise ValueError("draft layer state must run the draft QSA state through the MTP layer's own rows-1 MoE")
    for name, tensor, shape in (
        ("draft sentinel rest", draft.sentinel_rest, (1, 1, 1, CHUNK_ROWS - 1)),
        ("draft pass row", draft.pass_row, (1, 1, 1, PASS_ROW_WIDTH)),
    ):
        if _shape(tensor) != shape or tensor.dtype != ttnn.float32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(tensor)}")
    if _shape(draft.zero_accept) != (1, 1, 1, 1) or draft.zero_accept.dtype != ttnn.float32:
        raise RuntimeError(f"draft zero accept must be FP32 [1,1,1,1], got {tensor_metadata(draft.zero_accept)}")


def allocate_draft_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState) -> Qwen38TTNNDraftState:
    """Allocate the draft body's buffers beside ``verify`` (before any capture); needs the alignment components."""

    _validate_verify_state(model, verify)
    if verify.alignment is None:
        raise ValueError("the draft body needs the verify state's MTP alignment components")
    layer = verify.alignment.layer
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    actions: list[tuple[str, Callable[[], Any]]] = []
    try:
        qsa_state = layer.attention.allocate_verify_state()
        actions.append(("draft QSA state", lambda: layer.attention.release_verify_state(qsa_state)))
        qsa_constants = qsa_module.Qwen38TTNNQSAVerifyConstants.build(
            mesh_device, mesh_contract, verify.qsa_chunk_constants, rows=1
        )
        actions.append(("draft QSA constants", qsa_constants.deallocate))
        layer_state = Qwen38TTNNVerifyLayerState(layer.namespace, layer.layer_index, 1, qsa_state, None, layer.mlp)
        zero_accept = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.zeros((1, 1, 1, 1)),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            label="draft zero accept",
        )
        actions.append(("draft zero accept", lambda: _deallocate(zero_accept)))
        advance_selectors = gdn_module.build_rows_selectors(zero_accept, verify.rows_constants)
        actions.append(("draft advance selectors", advance_selectors.deallocate))
        sentinel_rest = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full((1, 1, 1, CHUNK_ROWS - 1), float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="draft sentinel rest",
        )
        actions.append(("draft sentinel rest", lambda: _deallocate(sentinel_rest)))
        pass_row = _upload_replicated(
            mesh_device,
            mesh_contract,
            torch.full((1, 1, 1, PASS_ROW_WIDTH), float(ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            label="draft pass row",
        )
        actions.append(("draft pass row", lambda: _deallocate(pass_row)))
        zero_row = None
        if draft_derive_fused(model):
            zero_row = qsa_module._upload_uint32(
                mesh_device, mesh_contract, torch.zeros((1, 1, 1, CHUNK_ROWS)), layout=ttnn.ROW_MAJOR_LAYOUT
            )
            actions.append(("draft zero row", lambda: _deallocate(zero_row)))
        draft = Qwen38TTNNDraftState(
            drafts=verify.drafts,
            qsa_state=qsa_state,
            qsa_constants=qsa_constants,
            layer_state=layer_state,
            zero_accept=zero_accept,
            advance_selectors=advance_selectors,
            sentinel_rest=sentinel_rest,
            pass_row=pass_row,
            _owner=model._state_owner,
            zero_row=zero_row,
        )
        _validate_draft_state(model, verify, draft)
        return draft
    except BaseException as error:
        _run_cleanup("draft state allocation", list(reversed(actions)), primary=error)
        raise


def release_draft_state(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState):
    """Release the draft buffers; the MTP layer's own MoE is not owned here and stays."""

    _validate_draft_state(model, verify, draft)
    layer = verify.alignment.layer
    _run_cleanup(
        "draft state",
        [
            ("draft pass row", lambda: _deallocate(draft.pass_row)),
            ("draft zero row", lambda: _deallocate(draft.zero_row)),
            ("draft sentinel rest", lambda: _deallocate(draft.sentinel_rest)),
            ("draft advance selectors", draft.advance_selectors.deallocate),
            ("draft zero accept", lambda: _deallocate(draft.zero_accept)),
            ("draft QSA constants", draft.qsa_constants.deallocate),
            ("draft QSA state", lambda: layer.attention.release_verify_state(draft.qsa_state)),
        ],
    )


def _token_row_from_lane(model: Qwen38TTNNTextModel, lane, sentinel_rest):
    """The FP32 TILE ``[1,1,1,32]`` token row of one device id: lane 0 = the id, lanes 1..31 the zero-embedding
    sentinel (a concat and a relayout: the id is copied, never computed)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    lanes = ttnn.concat([lane, sentinel_rest], dim=3, memory_config=dram)
    token_row = ttnn.to_layout(lanes, ttnn.TILE_LAYOUT, memory_config=dram)
    _deallocate(lanes)
    model.model_io.embedding.validate_token_row(token_row, label="draft token row")
    return token_row


def _lane(tensor, index: int):
    """A 32-bit copy of lane ``index`` of an FP32 ROW_MAJOR ``[1,1,1,W]`` row as ``[1,1,1,1]``."""

    lane = ttnn.slice(tensor, (0, 0, 0, index), (1, 1, 1, index + 1), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if _shape(lane) != (1, 1, 1, 1) or lane.dtype != ttnn.float32 or lane.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(f"lane {index} slice must be FP32 ROW_MAJOR [1,1,1,1], got {tensor_metadata(lane)}")
    return lane


def _land(source, target, *, label: str) -> None:
    landed = ttnn.copy(source, target)
    if landed is not None and _tensor_key(landed) != _tensor_key(target):
        raise RuntimeError(f"{label} did not land in its persistent buffer")


def forward_draft_history(model: Qwen38TTNNTextModel, verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState):
    """The draft body's first op: the MTP layer's draft raw history <- the alignment window selected with the
    previous pass's accept count (the alignment state is read only).  As its own trace (``derive_history=False``
    on the draft body) it ends the draft's only read of a buffer the commit body rewrites, so a commit on a second
    command queue can start right behind it while the draft rows run (:class:`Qwen38TTNNCommitQueue`)."""

    _validate_draft_state(model, verify, draft)
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    alignment = verify.alignment
    try:
        selectors = gdn_module.build_rows_selectors(verify.accepted, verify.rows_constants)
        alignment.layer.attention.commit_verify(alignment.verify_state.attention, selectors, target=draft.qsa_state)
        selectors.deallocate()
    except BaseException as error:
        model._mark_poisoned("forward_draft_history", 0, error)


def capture_draft_history(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
) -> Any:
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"draft history capture k={verify.drafts}"):
                forward_draft_history(model, verify, draft)

        trace_id, _ = _capture_trace(
            model.mesh_device, cq_id, _body, recorder=recorder, label=f"mtp draft history k={verify.drafts}"
        )
    return trace_id


def draft_row_inputs_chain(model: Qwen38TTNNTextModel, state, draft: Qwen38TTNNDraftState, chunk_constants, row: int):
    """One draft row's ``(position, rope, qsa_inputs)`` at ``P + row`` by the op chain (the RoPE index rows, the four
    lookups, D19's lanes program where ``draft.zero_row`` is set, ``derive_qsa_verify_inputs(single_row=True)``)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    position = ttnn.add(state.position.scalar, row, memory_config=dram)
    index_row = ttnn.multiply(state.position.ones_row, position, memory_config=dram)
    rope_index_row = state.position.rope_index_row(index_row)
    block_start_row = state.position.rope_block_start_index_row(index_row)
    index_rows = ttnn.add(rope_index_row, chunk_constants.arange32_lanes, memory_config=dram)
    block_start_rows = ttnn.add(block_start_row, chunk_constants.block_start_lanes, memory_config=dram)
    rope = model.rope_table.rows_chunk(index_rows, block_start_rows)
    single_row_chunk = None
    if draft.zero_row is not None:  # D19: index_row is P in all 32 lanes, the lanes program's position row
        single_row_chunk = qsa_module.derive_qsa_single_row_chunk(
            position,
            index_row,
            model.qsa_position_constants,
            draft.qsa_constants,
            zero_row=draft.zero_row,
            cos_table=model.rope_table.cos_table,
            sin_table=model.rope_table.sin_table,
        )
    _deallocate(index_row, rope_index_row, block_start_row, index_rows, block_start_rows)
    qsa_inputs = qsa_module.derive_qsa_verify_inputs(
        position,
        model.qsa_position_constants,
        draft.qsa_constants,
        single_row=True,
        chunk=single_row_chunk,
        **qsa_paged.derive_kwargs(getattr(model, "paged_chain", None)),
    )
    return position, rope, qsa_inputs


DRAFT_DERIVE_PASS = "mtp_draft_derive"  # D44's kill switch: QWEN38_FUSED_OFF=mtp_draft_derive


def draft_derive_pass(
    model: Qwen38TTNNTextModel, verify, draft: Qwen38TTNNDraftState, environ: Mapping[str, str] | None = None
) -> bool:
    """D44 ([[2026-12-04 - q38fn d44 draft position derive]]): whether the draft pass derives every row's position
    inputs in one ``mtp_draft_derive`` program up front (default on at TP2). It needs the one-row draft constants and the
    MTP QSA layer on the fused rows main tail at one row (the program leaves out the op-chain KV write's staging
    inputs)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry

    env = os.environ if environ is None else environ
    if not registry.enabled(DRAFT_DERIVE_PASS, env) or draft.qsa_constants.rows != 1:
        return False
    return verify.alignment.layer.attention.verify_rows_main_tail(draft.qsa_constants.rows)


def draft_derive_rows(model: Qwen38TTNNTextModel, lanes, steps: int) -> list[list[tuple]]:
    """D44: every draft row's ``(position, rope, qsa_inputs)`` for the lanes ``[(state, draft), ...]`` at
    ``P_lane + row`` (row < ``steps``), from one ``mtp_draft_derive`` program; bitwise :func:`draft_row_inputs_chain`'s
    (without its op-chain staging inputs)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import draft_derive as fused_draft_derive

    outs = fused_draft_derive.draft_derive(
        [state.position.scalar for state, _ in lanes],
        [state.position.shift for state, _ in lanes],
        model.rope_table.cos_table,
        model.rope_table.sin_table,
        steps=steps,
        blocks=model.qsa_position_constants.allocated_compressed_blocks,
        verify_rows=lanes[0][1].qsa_constants.rows,
    )
    paged = getattr(model, "paged_chain", None) is not None
    result = []
    for (state, draft), lane_outs in zip(lanes, outs):
        rows = []
        for set_outs in lane_outs:
            for tensor in set_outs.values():
                model.mesh_contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
            inputs = fused_draft_derive.row_inputs(set_outs, draft.qsa_constants, paged=paged)
            rows.append((inputs.position, inputs.rope, inputs.qsa_inputs))
        result.append(rows)
    return result


def forward_draft(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    state: Qwen38TTNNTextModelGenericState,
    verify_output: Qwen38TTNNVerifyOutput,
    *,
    derive_history: bool = True,
    observer: Callable[[str], Any] | None = None,
    draft_sampler: Any = None,
) -> None:
    """The k - 1 draft rows of one pass at the device position ``P`` (after the previous verify's ``P <- P + a + 1``).

    Row i embeds ``d_i`` from the device token chain, mixes it with the previous MTP residual, runs the MTP QSA layer
    at MTP position ``P + i - 1`` (writes by absolute position), the rows-1 MoE, final mixer, LM head and on-device
    resolve, and emits ``d_{i+1}``. Afterwards the next verify pass's ``token_row``, ``draft_lanes`` and
    ``draft.pass_row`` are assembled on device. No host tensor, no position change, no id through an FPU or reduce
    stage. ``derive_history=False`` leaves the history derivation to :func:`forward_draft_history`.

    ``draft_sampler`` (D21, after the split tail that drew ``d_1``): each row's ``d_{i+1}`` is the device sampler's
    draw from its candidate row (greedy policy: the argmax, bitwise), and the wide row ``[pass row | the k rows the
    draws read]`` lands in ``draft_sampler.wide_row`` beside the pass row.
    """

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"draft:{name}")

    _validate_draft_state(model, verify, draft)
    if not isinstance(derive_history, bool):
        raise TypeError(f"derive_history must be a bool, got {derive_history!r}")
    if not isinstance(verify_output, Qwen38TTNNVerifyOutput) or not verify_output.active:
        raise ValueError("the draft body needs the live verify output whose readback row it reads")
    if _shape(verify_output.readback) != (1, 1, 1, READBACK_WIDTH) or verify_output.readback.dtype != ttnn.float32:
        raise RuntimeError(
            f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(verify_output.readback)}"
        )
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")
    alignment = verify.alignment
    qsa = alignment.layer.attention
    lm_head = drafter_lm_head(model)
    constants = verify.accept_constants
    chunk_constants = verify.qsa_chunk_constants
    dram = ttnn.DRAM_MEMORY_CONFIG
    processed_rows = 0
    try:
        if draft_sampler is not None and (verify.split is None or verify.split.draft_sampler is not draft_sampler):
            raise ValueError("the draft sampler must be the verify state's split's")
        if derive_history:
            forward_draft_history(model, verify, draft)
        chunked = draft_step_chunks(lm_head, getattr(verify, "split", None), sampled=draft_sampler is not None)  # D37 3a
        draw_rows: list[Any] = []
        next_token = _lane(verify_output.readback, READBACK_FIXED_LANES.index("next_token"))
        drafts = [_lane(verify_output.readback, READBACK_FIXED_LANES.index("first_draft"))]
        # One real row per draft step: the mixers, the LM head and the resolve run their 1-row forms (row 0 of the
        # rows forms bitwise), the MTP layer its 32-row verify form on the row padded in place; only the layer's
        # input tile and its output are 32 rows.
        residual_row = alignment.residual  # the persistent row: never deallocated here
        hoisted = None  # D44: every row's position inputs from one program up front
        if draft_derive_pass(model, verify, draft):
            hoisted = draft_derive_rows(model, [(state, draft)], verify.drafts - 1)[0]
        stage("history")
        for row in range(verify.drafts - 1):
            if row:
                qsa.commit_verify(draft.qsa_state, draft.advance_selectors)  # the previous draft row joins the history
            if hoisted is not None:  # D44: this row's slice of the pass's one derive program
                position, rope, qsa_inputs = hoisted[row]
            else:
                position, rope, qsa_inputs = draft_row_inputs_chain(model, state, draft, chunk_constants, row)
            stage(f"row-{row}:inputs")
            token_row = _token_row_from_lane(model, drafts[-1], draft.sentinel_rest)
            embedding = model.model_io.embedding.embed_device_token(token_row)
            _deallocate(token_row)
            mixed_row = alignment.input_mixer(embedding, residual_row)
            _deallocate(embedding)
            if residual_row is not alignment.residual:
                _deallocate(residual_row)
            # The layer consumes its input tile: the pad is a view of mixed_row, so the layer's release of the view
            # is the one release of that buffer (mixed_row itself is never deallocated).
            mixed = _pad_rows(mixed_row, 1, label="MTP draft mixed row")
            stage(f"row-{row}:embed-mixer")
            residual = _forward_layer_verify(
                alignment.layer,
                mixed,
                alignment.generic_state,
                draft.layer_state,
                prepared_ple_rows=None,
                rope_rows=rope,
                qsa_verify=qsa_inputs,
                qsa_chunk_constants=chunk_constants,
                selectors=None,
            )
            stage(f"row-{row}:layer")
            residual_row = ttnn.slice(
                residual, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, 1, LOCAL_HIDDEN_SIZE), memory_config=dram
            )  # row 0: a copy on this runtime (the PLE layer's slice form)
            residual_row.update_tensor_topology(residual.tensor_topology())
            _deallocate(residual)
            if _shape(residual_row) != MTP_RESIDUAL_SHAPE:
                raise RuntimeError(
                    f"draft residual row has shape {_shape(residual_row)}, expected {MTP_RESIDUAL_SHAPE}"
                )
            hidden = alignment.final_mixer(residual_row)
            logits = lm_head.logit_chunks(hidden) if chunked else lm_head(hidden)  # D37 item 3a: chunks for the scans
            if draft_sampler is not None and verify.split.greedy_from_row:
                # D37 item 2: no greedy chain; the draw takes the greedy id from its candidate row
                _deallocate(hidden)
                draw_row = split_candidate_rows(lm_head, logits, verify.split, into=draft_sampler.scratch_row)
                release_logits(logits)
                drafts.append(draft_sampler.draw(draw_row, None, row + 1))
                draw_rows.append(draw_row)
                _deallocate(position)
                qsa_inputs.deallocate()
                rope.deallocate()
                processed_rows += 1
                stage(f"row-{row}:head")
                continue
            candidates = lm_head.greedy_candidates(logits, values_by_gather=True)
            if draft_sampler is None:
                release_logits(logits)
                _deallocate(hidden)
                resolved = lm_head.resolve_greedy_on_device(candidates)  # FP32 TILE token row, column 0 = the id
                _deallocate(candidates.local_indices, candidates.local_values)
                resolved_lanes = ttnn.to_layout(resolved, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
                _deallocate(resolved)
                drafts.append(_lane(resolved_lanes, 0))
                _deallocate(resolved_lanes, position)
            else:
                _deallocate(hidden)
                resolved = lm_head.resolve_greedy_on_device(candidates)
                _deallocate(candidates.local_indices, candidates.local_values)
                # D32: the greedy scan stays the greedy form's (the captured greedy draft shares its programs)
                draw_row = split_candidate_rows(lm_head, logits, verify.split, into=draft_sampler.scratch_row)
                release_logits(logits)
                drafts.append(draft_sampler.draw(draw_row, resolved, row + 1))
                draw_rows.append(draw_row)
                _deallocate(resolved, position)
            qsa_inputs.deallocate()
            rope.deallocate()
            processed_rows += 1
            stage(f"row-{row}:head")
        if residual_row is not alignment.residual:
            _deallocate(residual_row)
        token_lanes = ttnn.concat([next_token, *drafts, constants.sentinel_tail], dim=3, memory_config=dram)
        draft_lanes = ttnn.concat(
            [*drafts, constants.sentinel_tail, constants.sentinel_lane], dim=3, memory_config=dram
        )
        pass_row = ttnn.concat([verify_output.readback, token_lanes], dim=3, memory_config=dram)
        for name, lanes, shape in (
            ("assembled verify token lanes", token_lanes, TOKEN_ROW_SHAPE),
            ("assembled draft lanes", draft_lanes, TOKEN_ROW_SHAPE),
            ("assembled pass row", pass_row, (1, 1, 1, PASS_ROW_WIDTH)),
        ):
            if _shape(lanes) != shape or lanes.dtype != ttnn.float32 or lanes.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise RuntimeError(f"{name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(lanes)}")
        _land(pass_row, draft.pass_row, label="assembled pass row")
        if draft_sampler is not None:
            draft_sampler.land_wide_row(pass_row, draw_rows)
        token_tile = ttnn.to_layout(token_lanes, ttnn.TILE_LAYOUT, memory_config=dram)
        model.model_io.embedding.validate_token_row(token_tile, label="assembled verify token row")
        _land(token_tile, verify.token_row, label="assembled verify token row")
        _land(draft_lanes, verify.draft_lanes, label="assembled draft lanes")
        _deallocate(token_lanes, token_tile, draft_lanes, pass_row, next_token, *drafts)
        stage("assemble")
    except BaseException as error:
        model._mark_poisoned("forward_draft", processed_rows, error)


def capture_draft(
    model: Qwen38TTNNTextModel,
    verify: Qwen38TTNNVerifyState,
    draft: Qwen38TTNNDraftState,
    state: Qwen38TTNNTextModelGenericState,
    verify_output: Qwen38TTNNVerifyOutput,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
    derive_history: bool = True,
    draft_sampler: Any = None,
) -> Any:
    """Capture the draft body (after the verify body whose readback address it reads); returns the trace id."""

    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(f"draft capture k={verify.drafts}"):
                forward_draft(
                    model,
                    verify,
                    draft,
                    state,
                    verify_output,
                    derive_history=derive_history,
                    draft_sampler=draft_sampler,
                )

        trace_id, _ = _capture_trace(
            model.mesh_device, cq_id, _body, recorder=recorder, label=f"mtp draft k={verify.drafts}"
        )
    return trace_id


def read_pass_row(
    verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState
) -> tuple[Qwen38TTNNVerifyReadback, tuple[int, ...]]:
    """Host readback (outside any trace, after a verify and the draft that followed it) of the pass row from
    coordinate 0: the verify's ``[a, t', d_1', argmaxes]`` and the assembled next verify tokens ``[t', d_1 .. d_k]``
    (whose first two lanes must be the verify's ``t'`` and ``d_1'``: the device token chain starts there)."""

    values = ttnn.to_torch(ttnn.get_device_tensors(draft.pass_row)[0]).reshape(-1)
    if values.numel() != PASS_ROW_WIDTH:
        raise RuntimeError(f"pass row readback has {values.numel()} lanes, expected {PASS_ROW_WIDTH}")
    readback = _verify_readback(values[:READBACK_WIDTH], rows=verify.rows)
    lanes = values[READBACK_WIDTH:]
    tokens = tuple(int(value) for value in lanes[: verify.rows])
    if any(token < 0 for token in tokens) or any(int(value) != ZERO_EMBEDDING_TOKEN for value in lanes[verify.rows :]):
        raise RuntimeError(f"pass row token lanes hold {lanes.tolist()}, expected {verify.rows} ids then the sentinel")
    if tokens[0] != readback.next_token or tokens[1] != readback.first_draft:
        expected = (readback.next_token, readback.first_draft)
        raise RuntimeError(f"pass row token lanes start {tokens[:2]}, its verify row says {expected}")
    return readback, tokens


def read_pass_row_sampled(
    verify: Qwen38TTNNVerifyState, draft: Qwen38TTNNDraftState
) -> tuple[Qwen38TTNNVerifyReadback, tuple[int, ...], torch.Tensor]:
    """D21: :func:`read_pass_row` from the draft sampler's wide row (one read): also the k candidate rows the draws
    read (fp32 ``[k, ROW_WIDTH]``)."""

    sampler = verify.split.draft_sampler
    values, rows = sampler.read_wide_row()
    readback, tokens = parse_pass_row_values(values, rows=verify.rows)
    return readback, tokens, rows


def parse_pass_row_values(values: torch.Tensor, *, rows: int) -> tuple[Qwen38TTNNVerifyReadback, tuple[int, ...]]:
    """:func:`read_pass_row`'s parse and checks of a pass row's ``PASS_ROW_WIDTH`` lanes."""

    values = values.reshape(-1)
    if values.numel() != PASS_ROW_WIDTH:
        raise RuntimeError(f"pass row readback has {values.numel()} lanes, expected {PASS_ROW_WIDTH}")
    readback = _verify_readback(values[:READBACK_WIDTH], rows=rows)
    lanes = values[READBACK_WIDTH:]
    tokens = tuple(int(value) for value in lanes[:rows])
    if any(token < 0 for token in tokens) or any(int(value) != ZERO_EMBEDDING_TOKEN for value in lanes[rows:]):
        raise RuntimeError(f"pass row token lanes hold {lanes.tolist()}, expected {rows} ids then the sentinel")
    if tokens[0] != readback.next_token or tokens[1] != readback.first_draft:
        expected = (readback.next_token, readback.first_draft)
        raise RuntimeError(f"pass row token lanes start {tokens[:2]}, its verify row says {expected}")
    return readback, tokens


def verify_pass_fits(position: int, allocated_context: int) -> bool:
    """The verify path writes the KV block at ``P & ~31`` and the next one; both must exist."""

    return (position & ~(CHUNK_ROWS - 1)) + 2 * CHUNK_ROWS <= allocated_context


# --------------------------------------------------------------------------- the pass loop


@dataclass(frozen=True)
class Qwen38TTNNMTPTraces:
    """The captured traces of one chain; exactly one of ``verify_catch_up`` (``draft -> verify_catch_up``) or
    ``commit`` (``draft -> commit -> verify_first``) is set.

    ``draft_history`` is the history derivation captured on its own (the two-command-queue form's fence point).
    ``verify_head`` / ``verify_tail`` or ``verify_sampled`` replace ``verify_first`` and need the commit form. One
    object holds one verify form (``form``)."""

    verify_first: int | None
    draft: int
    verify_catch_up: int | None = None
    commit: int | None = None
    draft_history: int | None = None
    verify_head: int | None = None
    verify_tail: int | None = None
    verify_sampled: int | None = None
    # D26: the split form's device accept program (``mtp_spec_accept``), replayed between head and tail when the
    # chain's planner decides a pass on device
    verify_accept: Any = None
    # D39: the split form's sampled-draft twins of its tail and draft, captured on the drafter-only LM head
    # (``sampled_draft_head``); a pass replays them when its next drafts are sampled draws (``tail_and_draft``)
    verify_tail_sampled_head: Any = None
    draft_sampled_head: Any = None

    def __post_init__(self) -> None:
        if (self.verify_catch_up is None) == (self.commit is None):
            raise ValueError("exactly one of verify_catch_up / commit must be captured")
        if (self.verify_head is None) != (self.verify_tail is None):
            raise ValueError("the split verify captures its head and its tail together")
        if (self.verify_tail_sampled_head is None) != (self.draft_sampled_head is None):
            raise ValueError("the sampled-draft twins capture the tail and the draft together")
        if self.verify_tail_sampled_head is not None and self.verify_head is None:
            raise ValueError("the sampled-draft twins belong to the split verify")
        forms = [
            name
            for name, captured in (
                ("fused", self.verify_first is not None),
                ("split", self.verify_head is not None),
                ("sampled", self.verify_sampled is not None),
            )
            if captured
        ]
        if len(forms) != 1:
            raise ValueError(
                "exactly one verify form: the fused verify_first, the split verify_head / verify_tail, or the "
                "device-decided verify_sampled"
            )
        if forms[0] != "fused" and self.commit is None:
            raise ValueError("the split verify and the device-decided form run the commit form")
        if self.verify_accept is not None and forms[0] != "split":
            raise ValueError("the device speculative accept runs between the split head and tail")

    @property
    def split(self) -> bool:
        return self.verify_head is not None

    @property
    def device_sampled(self) -> bool:
        return self.verify_sampled is not None

    @property
    def form(self) -> str:
        return "split" if self.split else "sampled" if self.device_sampled else "fused"

    @property
    def sampled_head(self) -> bool:
        """D39: whether the sampled-draft twins (the drafter-only head) were captured."""

        return self.draft_sampled_head is not None

    def tail_and_draft(self, sampled_draws: bool) -> tuple[Any, Any, bool]:
        """D39: the split tail and draft a pass replays: the sampled-draft twins when its next drafts are sampled draws
        and they were captured, else the verify head's; and whether the twins were chosen."""

        if sampled_draws and self.sampled_head:
            return self.verify_tail_sampled_head, self.draft_sampled_head, True
        return self.verify_tail, self.draft, False

    def ids(self) -> list[int]:
        """Every captured trace id, for release and the pre-replay allocation check."""

        return [
            trace_id
            for trace_id in (
                self.verify_first,
                self.verify_head,
                self.verify_tail,
                self.verify_accept,
                self.verify_sampled,
                self.verify_catch_up,
                self.commit,
                self.draft_history,
                self.draft,
                self.verify_tail_sampled_head,
                self.draft_sampled_head,
            )
            if trace_id is not None
        ]


class Qwen38TTNNCommitQueue:
    """The commit trace on its own command queue, overlapping the draft rows on the main queue.

    Two fences: the commit waits for ``history_derived`` (the draft has read the alignment window the commit
    rewrites), and the next verify waits for ``wait_committed``. After the derivation the two touch disjoint buffers,
    but the traces' capture-time transient buffers may still share addresses, so this form is only as exact as the
    run's exactness gates show.
    """

    def __init__(self, mesh_device, *, cq_id: int = 1, main_cq_id: int = 0) -> None:
        if not (isinstance(cq_id, int) and isinstance(main_cq_id, int)) or cq_id == main_cq_id:
            raise ValueError(f"the commit queue needs two distinct command queue ids, got {cq_id} and {main_cq_id}")
        self.mesh_device, self.cq_id, self.main_cq_id = mesh_device, cq_id, main_cq_id
        self._history_event = None
        self._committed_event = None

    def history_derived(self) -> None:
        self._history_event = ttnn.record_event(self.mesh_device, cq_id=self.main_cq_id)

    def enqueue_commit(self, trace_id: int) -> None:
        if self._history_event is None:
            raise RuntimeError("the draft history must be derived (and its event recorded) before the commit")
        ttnn.wait_for_event(self.cq_id, self._history_event)
        ttnn._ttnn_execute_trace(self.mesh_device, trace_id, cq_id=self.cq_id, blocking=False)
        self._committed_event = ttnn.record_event(self.mesh_device, cq_id=self.cq_id)
        self._history_event = None

    def replay_commit(self, trace_id: int) -> None:
        """The blocking form (the segment-measuring probe): the commit on its queue, the host waiting."""

        ttnn._ttnn_execute_trace(self.mesh_device, trace_id, cq_id=self.cq_id, blocking=True)
        self._history_event = None

    def wait_committed(self) -> None:
        if self._committed_event is not None:
            ttnn.wait_for_event(self.main_cq_id, self._committed_event)
            self._committed_event = None


class Qwen38TTNNEarlyRowsReader:
    """The verify readback row's fixed lanes read on a second command queue as soon as the verify is done, while the
    main queue runs the draft.

    The host gets ``(a, t', d_1)`` a draft's length before the pass row and looks up the next pass's PLE rows 0-1
    meanwhile (:func:`lookup_verify_ple_rows_early`). The second queue carries only this buffer read: a program or
    trace there would take the sub-device's workers from the main queue.
    """

    def __init__(self, mesh_device, readback, *, cq_id: int = 1, main_cq_id: int = 0) -> None:
        if not (isinstance(cq_id, int) and isinstance(main_cq_id, int)) or cq_id == main_cq_id:
            raise ValueError(
                f"the early rows reader needs two distinct command queue ids, got {cq_id} and {main_cq_id}"
            )
        if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
            raise RuntimeError(
                f"verify readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}"
            )
        self.mesh_device, self.readback, self.cq_id, self.main_cq_id = mesh_device, readback, cq_id, main_cq_id
        self._event = None

    def verify_launched(self) -> None:
        self._event = ttnn.record_event(self.mesh_device, cq_id=self.main_cq_id)

    def read_fixed_lanes(self) -> tuple[int, int, int]:
        if self._event is None:
            raise RuntimeError("the verify must be launched (its event recorded) before the early read")
        ttnn.wait_for_event(self.cq_id, self._event)
        self._event = None
        values = ttnn.to_torch(ttnn.get_device_tensors(self.readback)[0], cq_id=self.cq_id).reshape(-1)
        if values.numel() != READBACK_WIDTH:
            raise RuntimeError(f"verify readback has {values.numel()} lanes, expected {READBACK_WIDTH}")
        accepted, next_token, first_draft = (int(values[lane].item()) for lane in range(len(READBACK_FIXED_LANES)))
        return accepted, next_token, first_draft


@dataclass(frozen=True)
class Qwen38TTNNMTPPassRecord:
    """One pass: its host-mirrored start position, the R verify tokens, the accept count, the a + 1 committed ids
    (cut at the first EOS), the 32 argmaxes, and the wall time of every host segment in ns."""

    index: int
    position: int
    tokens: tuple[int, ...]
    accepted: int
    committed: tuple[int, ...]
    argmaxes: tuple[int, ...]
    next_token: int
    first_draft: int
    finished: bool
    segments_ns: dict[str, int]
    decision: Qwen38TTNNVerifyDecision | None = None  # the split verify's host verdict (its statistics)
    # The device-decided sampled form (``traces.verify_sampled``): the accept program's 16 statistics lanes, its
    # arithmetic (``DEVICE_ACCEPT_ARITHMETIC``), the guard deviations (rows whose kept minimum did not clear the shard
    # floor) and, when the chain records them (QWEN38_MTP_DEVICE_ACCEPT_DUMP), the candidate rows the device decided
    # on (fp32 ``[rows, 256]``); None on the other forms.
    statistics: tuple[float, ...] | None = None
    arithmetic: str | None = None
    guard_deviations: int | None = None
    candidate_rows: Any | None = None


class Qwen38TTNNMTPChain:
    """The pass loop over the captured traces: ``replay(trace_id)`` is the caller's raw blocking replay,
    ``enqueue(trace_id)`` its non-blocking form.

    Pipelined (``enqueue`` given): the commit trace enqueued non-blocking, the pass's R PLE rows looked up and uploaded
    behind it, the verify and the next pass's draft enqueued, then one blocking readback of the pass row; without
    ``enqueue`` every trace replays blocking. ``commit_queue`` runs the commit on its own command queue; the split
    verify adds a host decision between head and tail; the device-decided form runs head, accept program and tail in
    one launch; ``early_reader`` reads the verify lanes on a second queue to look up the next rows 0-1 under the draft.
    ``observer(segment)`` is called before every segment. ``pass_tail`` (M5 C6: the segment replayer's, the expert
    cache's tail work) is called once the pass's last trace is enqueued (after the early rows), before the readback.
    """

    def __init__(
        self,
        model: Qwen38TTNNTextModel,
        verify: Qwen38TTNNVerifyState,
        draft: Qwen38TTNNDraftState,
        traces: Qwen38TTNNMTPTraces,
        verify_output: Qwen38TTNNVerifyOutput,
        *,
        replay: Callable[[int], Any],
        position: int,
        eos_token_ids: Sequence[int] = (),
        clock_ns: Callable[[], int] = time.monotonic_ns,
        enqueue: Callable[[int], Any] | None = None,
        observer: Callable[[str], Any] | None = None,
        commit_queue: Qwen38TTNNCommitQueue | None = None,
        head_output: Qwen38TTNNVerifyHeadOutput | None = None,
        decide: Callable[[Sequence[int], Qwen38TTNNVerifyHeadReadback], Qwen38TTNNVerifyDecision] = decide_greedy,
        before_verify_sampled: Callable[[list[int]], Any] | None = None,
        record_candidate_rows: bool = False,
        early_reader: Qwen38TTNNEarlyRowsReader | None = None,
        spec_planner: Any = None,
        pass_tail: Callable[[], Any] | None = None,
    ) -> None:
        _validate_draft_state(model, verify, draft)
        if pass_tail is not None and not callable(pass_tail):
            raise TypeError("pass_tail must be a callable or None")
        if not isinstance(traces, Qwen38TTNNMTPTraces) or not callable(replay):
            raise TypeError("the chain needs the captured traces and a replay callable")
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"the chain needs a non-negative int start position, got {position!r}")
        if (enqueue is not None and not callable(enqueue)) or (observer is not None and not callable(observer)):
            raise TypeError("enqueue and observer must be callables or None")
        if commit_queue is not None and (
            not isinstance(commit_queue, Qwen38TTNNCommitQueue) or traces.commit is None or traces.draft_history is None
        ):
            raise ValueError("a commit queue needs the split form with the draft history captured on its own")
        if traces.split != (head_output is not None) or (traces.split and verify.split is None):
            raise ValueError("the split verify needs its head output and the verify state's split buffers")
        if not callable(decide):
            raise TypeError("decide must be a callable")
        if traces.device_sampled and verify.split is None:
            raise ValueError("the device-decided sampled form needs the verify state's split buffers (its statistics)")
        if before_verify_sampled is not None and (not callable(before_verify_sampled) or not traces.device_sampled):
            raise ValueError("before_verify_sampled is the device-decided sampled form's hook, a callable")
        if type(record_candidate_rows) is not bool or (record_candidate_rows and not traces.device_sampled):
            raise ValueError("record_candidate_rows is the device-decided sampled form's option")
        if early_reader is not None:
            if not isinstance(early_reader, Qwen38TTNNEarlyRowsReader):
                raise TypeError("early_reader must be a Qwen38TTNNEarlyRowsReader")
            if traces.split:
                # The host-decided split form's head readback already blocks the host before the tail, so (a, t') are
                # known before the draft anyway and d_1 only lands with the tail.
                raise ValueError("the early rows reader serves the fused and the device-decided forms, not the split")
        if spec_planner is not None and (traces.verify_accept is None or not spec_accept_ready(verify)):
            raise ValueError("a device accept planner needs the split form's accept trace and the split's control row")
        # D26: ``spec_planner.plan(tokens, proposal, source)`` -> Qwen38TTNNSpecPlan (the device decides the pass) or
        # None (the host decides it, ``decide``); ``spec_planner.record(plan, statistics)`` after the pass
        self.spec_planner = spec_planner
        self.q_source = spec_accept_module.MODE_SPEC_A  # where the last draft landed its q rows (A: own, B: batch)
        self.spec_passes = 0
        self.early_reader = early_reader
        self.pass_tail = pass_tail
        self._early_rows: Qwen38TTNNPLEEarlyRows | None = None
        self.before_verify_sampled, self.record_candidate_rows = before_verify_sampled, record_candidate_rows
        self.model, self.verify, self.draft, self.traces = model, verify, draft, traces
        self.verify_output, self.replay, self.clock_ns = verify_output, replay, clock_ns
        self.enqueue, self.observer, self.commit_queue = enqueue, observer, commit_queue
        self.head_output, self.decide = head_output, decide
        self.position = position
        self.eos_token_ids = frozenset(int(token) for token in eos_token_ids)
        self.records: list[Qwen38TTNNMTPPassRecord] = []
        self.next_token: int | None = None
        self.first_draft: int | None = None
        self.next_tokens: tuple[int, ...] | None = None  # the next pass's verify tokens, assembled by the draft
        self.finished = False
        # D21: the split form's device draft sampler (QWEN38_MTP_SAMPLED_DRAFTS) and the proposal of next_tokens' drafts
        # (None: argmax drafts, decided by the point-mass acceptance)
        self.draft_sampler = verify.split.draft_sampler if traces.split and verify.split is not None else None
        self.draft_proposal: Any = None
        self.draft_mismatches = 0  # sampled drafts the host law did not predict (never expected)
        # D42: the next pass prelaunched (``prelaunch``): (tokens, segments, form, plan, pending cut); ``step`` resumes it
        self._prelaunched: tuple[Any, ...] | None = None
        self.sampled_head_passes = 0  # D39: split passes that replayed the sampled-draft twins (the drafter-only head)

    def _require_room(self) -> None:
        if self.finished:
            raise RuntimeError("the chain is finished (EOS)")
        if not verify_pass_fits(self.position, self.model.allocated_context):
            raise RuntimeError(
                f"position {self.position} has no room for a verify pass in {self.model.allocated_context} rows"
            )

    def _timed(self, segments: dict[str, int], name: str, action: Callable[[], Any]):
        if self.observer is not None:
            self.observer(name)
        started = self.clock_ns()
        result = action()
        segments[name] = self.clock_ns() - started
        return result

    def decide_pass(self, tokens: Sequence[int], head: Qwen38TTNNVerifyHeadReadback) -> Qwen38TTNNVerifyDecision:
        """``decide`` on a split head, with the drafts' proposal (D21: the q rows, policy and uniforms they were drawn
        with) and whether the tail can sample the next drafts."""

        if self.draft_sampler is not None:
            head = dataclasses.replace(head, draft_proposal=self.draft_proposal, drafts_samplable=True)
        return self.decide(tokens, head)

    def forget_proposal(self) -> None:
        """Host-written drafts follow (a restart, a half pass): the next pass's drafts are not the sampler's."""

        self.draft_proposal = None

    def _finish_pass(
        self, tokens: Sequence[int], segments: dict[str, int], resumed: tuple[str, Any, Any] | None = None
    ) -> Qwen38TTNNMTPPassRecord:
        """The pass from its verify launch on. ``resumed`` (D42, ``prelaunch``): ``(form, plan, pending)``, the verify (or
        head) already launched up to its first host-routed cut (and the plan / control row written): the cut is serviced,
        the launch completed, and the pass goes on from there."""

        launch, form = (self.replay, "replay") if self.enqueue is None else (self.enqueue, "enqueue")
        decision = plan = None
        early_reader = self.early_reader
        if resumed is not None:
            from models.demos.blackhole.qwen38_flash_next.ttnn import early_pass

            resumed_form, plan, pending = resumed
            self._timed(segments, f"{resumed_form}_resume", lambda: early_pass.resume_prefix(pending))
            if resumed_form == "verify":
                if early_reader is not None:
                    early_reader.verify_launched()
            elif plan is not None:
                # D39: the twins by the plan's draft policy, as the unprelaunched device-decided pass picks them
                tail, draft, chosen = self.traces.tail_and_draft(draws_sampled(plan.draft_policy))
                self._timed(segments, f"verify_accept_{form}", lambda: launch(self.traces.verify_accept))
                self._timed(segments, f"verify_tail_{form}", lambda: launch(tail))
            else:
                head = self._timed(
                    segments, "head_readback", lambda: read_verify_head(self.head_output, rows=self.verify.rows)
                )
                decision = self._timed(segments, "decision", lambda: self.decide_pass(tokens, head))
                tail, draft, chosen = self.traces.tail_and_draft(draws_sampled(decision.draft_policy))
                self._timed(segments, "decision_write", lambda: write_verify_decision(self.model, self.verify, decision))
                self._timed(segments, f"verify_tail_{form}", lambda: launch(tail))
        elif self.traces.device_sampled:
            # The device decides: the hook writes the pass's uniforms, one launch runs the head, the accept program
            # and the tail; no host stop, no decision writes (the program wrote the split's buffers).
            if self.before_verify_sampled is not None:
                self._timed(segments, "uniforms", lambda: self.before_verify_sampled(list(tokens)))
            self._timed(segments, f"verify_sampled_{form}", lambda: launch(self.traces.verify_sampled))
            if early_reader is not None:
                early_reader.verify_launched()  # the main queue's event the second queue's read waits for
        elif not self.traces.split:
            verify_trace = (
                self.traces.verify_catch_up if self.records and self.traces.commit is None else self.traces.verify_first
            )
            self._timed(segments, f"verify_{form}", lambda: launch(verify_trace))
            if early_reader is not None:
                early_reader.verify_launched()
        elif (
            plan := (
                None
                if self.spec_planner is None
                else self._timed(
                    segments, "plan", lambda: self.spec_planner.plan(list(tokens), self.draft_proposal, self.q_source)
                )
            )
        ) is not None:
            # D26: the device decides: the control row, then head, accept program and tail back to back (no host stop)
            tail, draft, chosen = self.traces.tail_and_draft(draws_sampled(plan.draft_policy))
            self._timed(segments, "control_write", lambda: write_spec_control(self.model, self.verify, plan))
            self._timed(segments, f"verify_head_{form}", lambda: launch(self.traces.verify_head))
            self._timed(segments, f"verify_accept_{form}", lambda: launch(self.traces.verify_accept))
            self._timed(segments, f"verify_tail_{form}", lambda: launch(tail))
        else:
            # The head, the one blocking read of its row, the host's verdict, its four writes, the tail.
            self._timed(segments, f"verify_head_{form}", lambda: launch(self.traces.verify_head))
            head = self._timed(
                segments, "head_readback", lambda: read_verify_head(self.head_output, rows=self.verify.rows)
            )
            decision = self._timed(segments, "decision", lambda: self.decide_pass(tokens, head))
            tail, draft, chosen = self.traces.tail_and_draft(draws_sampled(decision.draft_policy))
            self._timed(segments, "decision_write", lambda: write_verify_decision(self.model, self.verify, decision))
            self._timed(segments, f"verify_tail_{form}", lambda: launch(tail))
        if self.traces.draft_history is not None:
            self._timed(segments, f"draft_history_{form}", lambda: launch(self.traces.draft_history))
            if self.commit_queue is not None:
                self.commit_queue.history_derived()  # the commit of this pass may start here, on its own queue
        if self.traces.split:
            self.sampled_head_passes += int(chosen)
            SAMPLED_HEAD_PASSES["passes"] += int(chosen)
        else:
            draft = self.traces.draft
        self._timed(segments, f"draft_{form}", lambda: launch(draft))
        early_rows = lanes = None
        if early_reader is not None:
            # The verify lanes on the second queue while the draft runs, then the next pass's rows 0-1.
            lanes = self._timed(segments, "early_readback", early_reader.read_fixed_lanes)
            early_rows = self._timed(
                segments,
                "ple_rows_early",
                lambda: lookup_verify_ple_rows_early(
                    self.model, self.verify, accepted=lanes[0], next_token=lanes[1], first_draft=lanes[2]
                ),
            )
        if self.pass_tail is not None:
            self._timed(segments, "cache_tail", self.pass_tail)
        draw_rows = None
        if self.draft_sampler is not None:
            readback, next_tokens, draw_rows = self._timed(
                segments, "readback", lambda: read_pass_row_sampled(self.verify, self.draft)
            )
        else:
            readback, next_tokens = self._timed(segments, "readback", lambda: read_pass_row(self.verify, self.draft))
        if lanes is not None and lanes != (
            readback.accepted,
            readback.next_token,
            ZERO_EMBEDDING_TOKEN if readback.first_draft is None else readback.first_draft,
        ):
            raise RuntimeError(f"the early verify lanes {lanes} are not the pass row's verify lanes")
        return self.complete_pass(
            tokens,
            segments,
            readback,
            next_tokens,
            decision,
            early_rows=early_rows,
            draw_rows=draw_rows,
            spec_plan=plan if self.traces.split else None,
        )

    def complete_pass(
        self,
        tokens: Sequence[int],
        segments: dict[str, int],
        readback: Qwen38TTNNVerifyReadback,
        next_tokens: Sequence[int],
        decision: Qwen38TTNNVerifyDecision | None,
        *,
        early_rows: Qwen38TTNNPLEEarlyRows | None = None,
        draw_rows: torch.Tensor | None = None,
        spec_plan: Qwen38TTNNSpecPlan | None = None,
        q_source: int = spec_accept_module.MODE_SPEC_A,
    ) -> Qwen38TTNNMTPPassRecord:
        """The host side of a pass after its pass row was read: the checks, the PLE context commit, the record and
        the loop's position (also a batch pass's per-lane completion, ``mtp_batch``). ``draw_rows`` (D21): the
        candidate rows the next drafts were drawn from (the wide row's). ``spec_plan`` (D26): the device decided the pass
        on this plan (its statistics are read here and become the decision); ``q_source`` where this pass's draft
        landed the next drafts' q rows."""

        if spec_plan is not None:
            if decision is not None:
                raise ValueError("a device-decided pass has no host decision")
            statistics_row = self._timed(segments, "spec_statistics", lambda: read_spec_statistics(self.verify))
            decision = spec_decision(spec_plan, readback, statistics_row)
            self.spec_passes += 1
            self.spec_planner.record(spec_plan, statistics_row)
        self.q_source = q_source
        self.next_tokens = tuple(int(value) for value in next_tokens)
        self.draft_proposal = draft_sampling_module.proposal_for(self.draft_sampler, draw_rows, decision)
        if readback.first_draft is None:
            raise RuntimeError("the verify readback carries no first draft; the chain needs the alignment rows")
        if decision is not None and (readback.accepted, readback.next_token) != (
            decision.accepted,
            decision.next_token,
        ):
            raise RuntimeError(
                f"pass row ({readback.accepted}, {readback.next_token}) is not the host decision "
                f"({decision.accepted}, {decision.next_token})"
            )
        statistics = candidate_rows = None
        if self.traces.device_sampled:
            statistics = self._timed(segments, "statistics", lambda: read_accept_statistics(self.verify))
            if (readback.accepted, readback.next_token) != (statistics.accepted, statistics.token):
                raise RuntimeError(
                    f"pass row ({readback.accepted}, {readback.next_token}) is not the device decision "
                    f"({statistics.accepted}, {statistics.token})"
                )
            if self.record_candidate_rows:
                candidate_rows = self._timed(segments, "candidate_rows", lambda: read_candidate_rows(self.verify))
        commit_verify_host(self.verify, readback.accepted)
        committed = list(readback.argmaxes[: readback.accepted + 1])
        first_eos = next((i for i, token in enumerate(committed) if token in self.eos_token_ids), None)
        if first_eos is not None:
            committed = committed[: first_eos + 1]
            self.finished = True
        if committed[-1] != readback.next_token and first_eos is None:
            raise RuntimeError(f"verify readback next token {readback.next_token} is not argmax {readback.accepted}")
        record = Qwen38TTNNMTPPassRecord(
            index=len(self.records),
            position=self.position,
            tokens=tuple(tokens),
            accepted=readback.accepted,
            committed=tuple(committed),
            argmaxes=readback.argmaxes,
            next_token=readback.next_token,
            first_draft=readback.first_draft,
            finished=self.finished,
            segments_ns=segments,
            decision=decision,
            statistics=None if statistics is None else statistics.row,
            arithmetic=None if statistics is None else DEVICE_ACCEPT_ARITHMETIC,
            guard_deviations=None if statistics is None else statistics.guard_deviations,
            candidate_rows=candidate_rows,
        )
        self.records.append(record)
        self.position += readback.accepted + 1
        self.next_token, self.first_draft = readback.next_token, readback.first_draft
        self._early_rows = early_rows  # the next step's rows 0-1 (None: it looks every row up)
        return record

    def bootstrap(self, tokens: Sequence[int]) -> Qwen38TTNNMTPPassRecord:
        """The first traced pass after :func:`seed_verify_state_inplace`: host-written ``[t_P, d_1 .. d_k]`` (the
        caller's drafts, any exact ids), ``forward_verify(catch_up=False)``, then the draft of the next pass."""

        if self.records:
            raise RuntimeError("the chain was already bootstrapped")
        self._require_room()
        segments: dict[str, int] = {}
        self._timed(segments, "host_inputs", lambda: write_verify_inputs(self.model, self.verify, tokens))
        return self._finish_pass(tokens, segments)

    def step(self) -> Qwen38TTNNMTPPassRecord:
        """One traced pass on the tokens the previous pass read: [commit], PLE rows, verify, draft, readback (with
        the early rows reader: [commit], PLE rows 2..k + upload, verify, draft, the lanes, PLE rows 0-1, readback)."""

        if not self.records:
            raise RuntimeError("bootstrap the chain first")
        if self._prelaunched is not None:
            return self._resume_prelaunched()
        self._require_room()
        segments: dict[str, int] = {}
        tokens = self.next_tokens
        early_rows, self._early_rows = self._early_rows, None
        if self.traces.commit is not None and self.commit_queue is not None and self.enqueue is not None:
            self._timed(segments, "commit_enqueue", lambda: self.commit_queue.enqueue_commit(self.traces.commit))
        elif self.traces.commit is not None and self.commit_queue is not None:
            self._timed(segments, "commit_replay", lambda: self.commit_queue.replay_commit(self.traces.commit))
        elif self.traces.commit is not None and self.enqueue is not None:
            self._timed(segments, "commit_enqueue", lambda: self.enqueue(self.traces.commit))
        elif self.traces.commit is not None:
            self._timed(segments, "commit_replay", lambda: self.replay(self.traces.commit))
        if early_rows is not None:
            self._timed(
                segments,
                "ple_rows_late",
                lambda: write_verify_ple_rows(self.model, self.verify, tokens, early=early_rows),
            )
        else:
            self._timed(segments, "ple_rows", lambda: write_verify_ple_rows(self.model, self.verify, tokens))
        if self.commit_queue is not None:
            self._timed(segments, "commit_wait", self.commit_queue.wait_committed)  # the verify's fence
        return self._finish_pass(tokens, segments)

    def _resume_prelaunched(self) -> Qwen38TTNNMTPPassRecord:
        """D42: :meth:`step` after :meth:`prelaunch`: the rest of the pass from the prelaunched launch's cut."""

        tokens, segments, resumed_form, plan, pending = self._prelaunched
        self._prelaunched = None
        return self._finish_pass(tokens, segments, resumed=(resumed_form, plan, pending))

    @property
    def prelaunched(self) -> bool:
        """D42: the next pass was prelaunched and :meth:`step` resumes it."""

        return self._prelaunched is not None

    def prelaunch_refusal(self) -> str | None:
        """Why :meth:`prelaunch` would not run (None: it can): the forms it serves are the pipelined fused verify and
        the split verify (device- or host-decided), without the commit queue or the early rows reader."""

        if not self.records:
            return "not bootstrapped"
        if self._prelaunched is not None:
            return "already prelaunched"
        if self.finished:
            return "finished"
        if self.enqueue is None:
            return "not pipelined"
        if self.commit_queue is not None or self.early_reader is not None:
            return "commit queue or early rows reader"
        if self.traces.device_sampled:
            return "device-sampled form"
        if self.traces.commit is None:
            return "no commit trace"
        if not verify_pass_fits(self.position, self.model.allocated_context):
            return "no room"
        return None

    def prelaunch(self) -> None:
        """D42: the first part of the next :meth:`step` now: the commit enqueued, the PLE rows written, the plan and its
        control row (the device-decided split), and the verify (fused) or head (split) launched up to its first
        host-routed cut (``early_pass.launch_prefix``: the replayer's pass boundary first). The same host and device
        work in the same order as :meth:`step`'s; the next :meth:`step` resumes from the cut."""

        from models.demos.blackhole.qwen38_flash_next.ttnn import early_pass

        why = self.prelaunch_refusal()
        if why is not None:
            raise RuntimeError(f"the next pass cannot be prelaunched: {why}")
        segments: dict[str, int] = {}
        tokens = self.next_tokens
        self._early_rows = None
        self._timed(segments, "commit_enqueue", lambda: self.enqueue(self.traces.commit))
        self._timed(segments, "ple_rows", lambda: write_verify_ple_rows(self.model, self.verify, tokens))
        plan = None
        if not self.traces.split:
            form = "verify"
            trace = self.traces.verify_catch_up if self.traces.commit is None else self.traces.verify_first
        else:
            form = "verify_head"
            trace = self.traces.verify_head
            if self.spec_planner is not None:
                plan = self._timed(
                    segments, "plan", lambda: self.spec_planner.plan(list(tokens), self.draft_proposal, self.q_source)
                )
            if plan is not None:
                self._timed(segments, "control_write", lambda: write_spec_control(self.model, self.verify, plan))
        pending = self._timed(segments, f"{form}_prefix", lambda: early_pass.launch_prefix(trace, self.enqueue))
        self._prelaunched = (tokens, segments, form, plan, pending)

    def run(self, max_new_tokens: int, *, bootstrap_drafts: Sequence[int]) -> list[int]:
        """Bootstrap, then pass after pass until ``max_new_tokens`` ids are emitted, EOS, or the cache is full."""

        if isinstance(max_new_tokens, bool) or type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be a positive int, got {max_new_tokens!r}")
        emitted: list[int] = []
        record = self.bootstrap(bootstrap_drafts)
        emitted.extend(record.committed)
        while len(emitted) < max_new_tokens and not self.finished:
            if not verify_pass_fits(self.position, self.model.allocated_context):
                break
            emitted.extend(self.step().committed)
        return emitted[:max_new_tokens]


# --------------------------------------------------------------------------- the eager pass loop (hybrid TP1 / TP2)
# The hybrid chain's offloaded MoE layers read the routing back and add the CPU's routed sum mid-body, so its bodies
# cannot be one trace (U1's segmented traces are the follow-up). The pass loop runs the very bodies the traces capture,
# eagerly, behind Qwen38TTNNMTPChain's ``replay(trace_id)`` contract: pseudo trace ids name the bodies. The outputs a
# capture would hold at fixed addresses are held by mutable stand-ins whose tensors each body run replaces.

EAGER_VERIFY_FIRST = -101  # forward_verify(catch_up=False): the commit form's verify (after forward_commit)
EAGER_VERIFY_CATCH_UP = -102  # forward_verify(catch_up=True)
EAGER_COMMIT = -103  # forward_commit
EAGER_DRAFT = -104  # forward_draft on the last verify's readback row (derive_history=True)
EAGER_VERIFY_HEAD = -105  # forward_verify_head (the host-decided split form)
EAGER_VERIFY_TAIL = -106  # forward_verify_tail on the live head
EAGER_VERIFY_SAMPLED = -107  # forward_verify_sampled (the device-decided form)
EAGER_BODY_NAMES = {
    EAGER_VERIFY_FIRST: "verify_first",
    EAGER_VERIFY_CATCH_UP: "verify_catch_up",
    EAGER_COMMIT: "commit",
    EAGER_DRAFT: "draft",
    EAGER_VERIFY_HEAD: "verify_head",
    EAGER_VERIFY_TAIL: "verify_tail",
    EAGER_VERIFY_SAMPLED: "verify_sampled",
}


class Qwen38TTNNMTPEagerBodies:
    """The pass loop's bodies run eagerly for :class:`Qwen38TTNNMTPChain` (``replay=bodies.replay``, no ``enqueue``,
    no early rows reader: the second queue carries the streamed prefill's uploads on the hybrid chain).

    ``traces`` (fused: commit, verify, draft), ``split_traces`` (with the verify state's split buffers: commit, head,
    host decision, tail, draft) and ``sampled_traces`` (with ``accept_constants``: commit, head + device accept + tail,
    draft) hold pseudo ids; ``verify_output`` / ``head_output`` are the stand-ins the chain and the session read (their
    tensors are the last body run's: a verify's readback row lives until the draft that reads it, a head's tensors until
    its tail). ``timings_ns`` accumulates the wall time per body for the lab numbers.
    """

    def __init__(
        self,
        model: Qwen38TTNNTextModel,
        verify: Qwen38TTNNVerifyState,
        draft: Qwen38TTNNDraftState,
        state: Qwen38TTNNTextModelGenericState,
        *,
        accept_constants: Any = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        _validate_draft_state(model, verify, draft)
        if accept_constants is not None and verify.split is None:
            raise ValueError("the device-decided sampled form needs the verify state's split buffers")
        self.model, self.verify, self.draft, self.state = model, verify, draft, state
        self.accept_constants = accept_constants
        self.clock_ns = clock_ns
        self.verify_output = Qwen38TTNNVerifyOutput(readback=None, active=False)
        self.head_output = None if verify.split is None else Qwen38TTNNVerifyHeadOutput(None, None, None, active=False)
        self.traces = Qwen38TTNNMTPTraces(verify_first=EAGER_VERIFY_FIRST, draft=EAGER_DRAFT, commit=EAGER_COMMIT)
        self.split_traces = (
            None
            if verify.split is None
            else Qwen38TTNNMTPTraces(
                verify_first=None,
                draft=EAGER_DRAFT,
                commit=EAGER_COMMIT,
                verify_head=EAGER_VERIFY_HEAD,
                verify_tail=EAGER_VERIFY_TAIL,
            )
        )
        self.sampled_traces = (
            None
            if accept_constants is None
            else Qwen38TTNNMTPTraces(
                verify_first=None, draft=EAGER_DRAFT, commit=EAGER_COMMIT, verify_sampled=EAGER_VERIFY_SAMPLED
            )
        )
        self.timings_ns: dict[str, int] = {name: 0 for name in EAGER_BODY_NAMES.values()}
        self.runs: dict[str, int] = {name: 0 for name in EAGER_BODY_NAMES.values()}
        # D21: the split tail and its draft take the split's draft sampler (the fused and device-decided forms do not)
        self.draft_sampler = None if verify.split is None else verify.split.draft_sampler
        self._tail_ran = False

    def _land_verify(self, output: Qwen38TTNNVerifyOutput) -> None:
        if self.verify_output.active:
            raise RuntimeError("an eager verify ran before the draft read the previous verify's readback row")
        self.verify_output.readback, self.verify_output.active = output.readback, True

    def _release_head(self) -> None:
        if self.head_output is not None and self.head_output.active:
            self.head_output.release_tensors()

    def replay(self, trace_id: int) -> None:
        """Run the body ``trace_id`` names (eagerly: its device ops are enqueued, nothing is synchronized)."""

        name = EAGER_BODY_NAMES.get(trace_id)
        if name is None:
            raise ValueError(f"no eager MTP body has the pseudo trace id {trace_id!r}")
        started = self.clock_ns()
        model, verify, state = self.model, self.verify, self.state
        if trace_id == EAGER_VERIFY_FIRST or trace_id == EAGER_VERIFY_CATCH_UP:
            self._tail_ran = False
            self._land_verify(forward_verify(model, verify, state, catch_up=trace_id == EAGER_VERIFY_CATCH_UP))
        elif trace_id == EAGER_COMMIT:
            forward_commit(model, verify, state)
        elif trace_id == EAGER_DRAFT:
            if not self.verify_output.active:
                raise RuntimeError("the eager draft needs the verify body's readback row")
            sampler, self._tail_ran = (self.draft_sampler if self._tail_ran else None), False
            sampled = {} if sampler is None else {"draft_sampler": sampler}  # switch off: main's call
            forward_draft(model, verify, self.draft, state, self.verify_output, **sampled)
            # the draft landed the verify row in the pass row: the readback buffer is free
            self.verify_output.release_tensors()
        elif trace_id == EAGER_VERIFY_HEAD:
            if self.head_output is None:
                raise RuntimeError("the split verify needs the verify state's split buffers")
            self._release_head()
            head = forward_verify_head(model, verify, state, catch_up=False)
            self.head_output.readback, self.head_output.roots = head.readback, head.roots
            self.head_output.logits, self.head_output.active = head.logits, True
        elif trace_id == EAGER_VERIFY_TAIL:
            if self.head_output is None or not self.head_output.active:
                raise RuntimeError("the eager verify tail needs the live head output")
            sampled = {} if self.draft_sampler is None else {"draft_sampler": self.draft_sampler}
            self._land_verify(forward_verify_tail(model, verify, state, self.head_output, catch_up=False, **sampled))
            self._tail_ran = True
            self._release_head()
        else:  # EAGER_VERIFY_SAMPLED
            if self.accept_constants is None:
                raise RuntimeError("the device-decided sampled form needs the accept constants")
            self._tail_ran = False
            self._land_verify(forward_verify_sampled(model, verify, state, self.accept_constants, catch_up=False))
        self.timings_ns[name] += self.clock_ns() - started
        self.runs[name] += 1

    def commit(self) -> None:
        """The leave's commit (``leave_verify_mode(commit=...)``)."""

        self.replay(EAGER_COMMIT)

    def release(self) -> None:
        """Release the stand-ins' live tensors (a pass loop left mid-pass, the chain's close)."""

        if self.verify_output.active:
            self.verify_output.release_tensors()
        self._release_head()

    def summary(self) -> dict[str, Any]:
        return {
            name: {"runs": self.runs[name], "ms": round(self.timings_ns[name] / 1e6, 1)}
            for name in EAGER_BODY_NAMES.values()
            if self.runs[name]
        }


# --------------------------------------------------------------------------- the served chain
# A chat server drafting with MTP runs the 1-row decode traces for prefill and the verify / draft / commit traces for
# generation. The MTP layer must have consumed every position the target consumed before a pass can align at P: the
# 1-row TAIL carries the MTP layer's row at P and the prefill chunk its 32 rows. enter_verify_mode / leave_verify_mode
# are the eager switches between the modes. A sampled step and a turn's consumed EOS feed the MTP layer the step's
# argmax (draft quality there is approximate; the committed stream stays exact).


@dataclass(frozen=True)
class Qwen38TTNNMTPStepInputs:
    """The MTP layer's host-written operands of one 1-row decode step (fixed addresses): ``host_lane`` FP32
    ROW_MAJOR ``[1,1,1,1]`` holds the token at P + 1 when the host knows it, ``select_index`` UINT32 ``[1,1,1,1]``
    picks it (0) or the step's resolved argmax (1) with a 32-bit gather (no id enters an FPU or reduce stage);
    ``sentinel_tail`` / ``sentinel_rest`` fill the 32-lane rows with ``ZERO_EMBEDDING_TOKEN``."""

    host_lane: Any
    select_index: Any
    sentinel_tail: Any
    sentinel_rest: Any
    mesh_device: Any = field(repr=False, compare=False)

    @classmethod
    def allocate(cls, mesh_device, mesh_contract: Qwen38MeshContract) -> "Qwen38TTNNMTPStepInputs":
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, dtype, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, dtype, ttnn.ROW_MAJOR_LAYOUT, label=label)
            uploaded.append(tensor)
            return tensor

        lanes = TOKEN_ROW_SHAPE[3]
        try:
            return cls(
                host_lane=upload(torch.zeros((1, 1, 1, 1)), ttnn.float32, "MTP step host lane"),
                select_index=upload(torch.ones((1, 1, 1, 1), dtype=torch.int32), ttnn.uint32, "MTP step select index"),
                sentinel_tail=upload(
                    torch.full((1, 1, 1, lanes - 2), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    "MTP step sentinel tail",
                ),
                sentinel_rest=upload(
                    torch.full((1, 1, 1, lanes - 1), float(ZERO_EMBEDDING_TOKEN)),
                    ttnn.float32,
                    "MTP step sentinel rest",
                ),
                mesh_device=mesh_device,
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def write_next_token(self, next_token: int | None) -> None:
        """Host writes before a step's TAIL: the token at P + 1 (a prompt token) or ``None`` for the step's argmax."""

        if next_token is not None and (isinstance(next_token, bool) or type(next_token) is not int or next_token < 0):
            raise ValueError(f"MTP step next token must be a non-negative int or None, got {next_token!r}")
        replicate = replicate_tensor_2d_mesh_mapper(self.mesh_device)
        for target, host in (
            (self.host_lane, torch.full((1, 1, 1, 1), 0.0 if next_token is None else float(next_token))),
            (self.select_index, torch.full((1, 1, 1, 1), 1 if next_token is None else 0, dtype=torch.int32)),
        ):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(host, dtype=target.dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate), target
            )

    def deallocate(self) -> None:
        _deallocate(self.host_lane, self.select_index, self.sentinel_tail, self.sentinel_rest)


def forward_mtp_step_row(
    model: Qwen38TTNNTextModel,
    alignment: Qwen38TTNNVerifyAlignment,
    inputs: Qwen38TTNNMTPStepInputs,
    residual,
    resolved_row,
    *,
    rope,
    qsa_position,
) -> None:
    """The MTP layer's row at the position of one 1-row decode step (inside its TAIL, after the greedy resolve).

    ``residual`` is the target's layer-47 residual at P (the alignment root), ``resolved_row`` the step's FP32 TILE
    token row (column 0 = the argmax), ``rope`` / ``qsa_position`` the step's own position inputs; the MTP layer's
    generic state advances in place.  Nothing here is consumed: the caller releases the retained step tensors.
    """

    dram = ttnn.DRAM_MEMORY_CONFIG
    model.model_io.embedding.validate_token_row(resolved_row, label="MTP step resolved token row")
    resolved_lanes = ttnn.to_layout(resolved_row, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    resolved_lane = _lane(resolved_lanes, 0)
    _deallocate(resolved_lanes)
    select_row = ttnn.concat([inputs.host_lane, resolved_lane, inputs.sentinel_tail], dim=3, memory_config=dram)
    _deallocate(resolved_lane)
    if _shape(select_row) != TOKEN_ROW_SHAPE or select_row.dtype != ttnn.float32:
        raise RuntimeError(f"MTP step select row must be FP32 {TOKEN_ROW_SHAPE}, got {tensor_metadata(select_row)}")
    selected = ttnn.gather(select_row, 3, inputs.select_index, memory_config=dram)
    _deallocate(select_row)
    token_row = _token_row_from_lane(model, selected, inputs.sentinel_rest)
    _deallocate(selected)
    embedding = model.model_io.embedding.embed_device_token(token_row)
    _deallocate(token_row)
    mixed = alignment.input_mixer(embedding, residual)
    _deallocate(embedding)
    out = alignment.layer.forward_decode_generic(
        mixed, alignment.generic_state, prepared_ple=None, rope=rope, qsa_position=qsa_position
    )
    _deallocate(out)


@dataclass(frozen=True)
class Qwen38TTNNMTPChunkExtension:
    """The MTP layer's rows of a prefill chunk (the model's ``mtp`` keyword) in the chunk state's form, 32 or 128 rows.

    ``token_row`` holds the tokens at P + j + 1 (host-written per chunk) and the roots are the chunk's layer-47 residual
    rows. ``feature_rows`` carry the vision feature rows one position ahead; text lanes hold -0.0, so a text prompt's
    rows are bitwise the plain embedding. The 32-row twin owns the chunk buffers and the hand-off; the 128-row twin is
    allocated ``base=`` it and refuses ``finish_chunk``.
    """

    alignment: Qwen38TTNNVerifyAlignment
    layer_chunk_state: Any
    token_row: Any
    rows: int = CHUNK_ROWS
    feature_rows: Any = None  # Qwen38TTNNChunkFeatureRows: the tower's rows at the pad lanes of the tokens ahead
    # The slab form of the 128-row twin: the MTP rows of a slab run as ``slab_rows / 128`` slices, each exactly the
    # 128-row form (inputs derived at ``P + 128 i``; tokens from one ``slab_token_rows`` tile per slice).
    # ``slab_position_offsets`` are the UINT32 ``[1,1,1,1]`` scalars 128 i for i >= 1. Empty without slabs.
    slab_rows: int = 0
    slab_token_rows: tuple = ()
    slab_feature_rows: tuple = ()  # one feature-rows buffer per 128-row slice (the slab form's ``feature_rows``)
    slab_position_offsets: tuple = ()
    qsa_chunk_constants: Any = None
    # The whole-slab form (TP1 / TP2, the streamed prefill): the MTP layer's chunk state at each slab form's rows,
    # keyed by rows (:meth:`allocate_slab_layer_states`), so a slab's MTP rows run as one pass of the layer
    # (:meth:`forward_slab`) on the slab state's token row, constants and combine buffer instead of 128-row slices.
    slab_layer_states: dict = field(default_factory=dict)

    @classmethod
    def allocate(
        cls,
        model: Qwen38TTNNTextModel,
        verify: Qwen38TTNNVerifyState,
        chunk_state,
        *,
        base: "Qwen38TTNNMTPChunkExtension | None" = None,
        slab_rows: int | None = None,
    ) -> "Qwen38TTNNMTPChunkExtension":
        """The extension of ``chunk_state``'s form: the 32-row chunk state takes no ``base``; the 128-row chunk state
        needs ``base``, the chain's 32-row extension (the hand-off form), and lends its shared MoE combine buffer.
        ``slab_rows`` (the 128-row twin only) adds the slab form: the slab's MTP token tiles and position offsets."""

        _validate_verify_state(model, verify)
        if slab_rows is not None and (not is_slab_rows(slab_rows) or int(chunk_state.rows) != LONG_CHUNK_ROWS):
            raise ValueError(
                f"the slab form belongs to the {LONG_CHUNK_ROWS}-row twin and takes a slab row count, "
                f"got {slab_rows!r} on a {chunk_state.rows}-row chunk state"
            )
        if verify.alignment is None:
            raise ValueError("the MTP chunk extension needs the verify state's MTP alignment components")
        rows = int(chunk_state.rows)
        if rows not in CHUNK_ROW_COUNTS:
            raise ValueError(f"the MTP chunk extension takes a {CHUNK_ROW_COUNTS}-row chunk state, got {rows} rows")
        if (base is None) != (rows == CHUNK_ROWS):
            raise ValueError(
                f"the {rows}-row MTP chunk extension {'needs' if rows != CHUNK_ROWS else 'takes no'} base 32-row extension"
            )
        if base is not None and (base.rows != CHUNK_ROWS or base.alignment is not verify.alignment):
            raise ValueError("the base must be this verify state's 32-row MTP chunk extension")
        if (chunk_state.local_combine_output is None) != (rows == CHUNK_ROWS):
            raise ValueError(
                f"the {rows}-row chunk state's shared MoE combine buffer is {chunk_state.local_combine_output}"
            )
        layer_chunk_state = verify.alignment.layer.allocate_chunk_state(
            chunk_state.rows_constants,
            base=None if base is None else base.layer_chunk_state,
            local_combine_output=chunk_state.local_combine_output,
        )
        allocated: list[Any] = []
        try:
            token_row = model.model_io.embedding.upload_token_rows(rows)
            allocated.append(token_row)
            feature_rows = model._allocate_chunk_feature_rows(rows)
            allocated.append(feature_rows.tensor)
            slab_token_rows: list[Any] = []
            slab_feature_rows: list[Any] = []
            slab_position_offsets: list[Any] = []
            if slab_rows is not None:
                for index in range(slab_rows // LONG_CHUNK_ROWS):
                    slab_token_rows.append(model.model_io.embedding.upload_token_rows(LONG_CHUNK_ROWS))
                    allocated.append(slab_token_rows[-1])
                    slab_feature_rows.append(model._allocate_chunk_feature_rows(LONG_CHUNK_ROWS))
                    allocated.append(slab_feature_rows[-1].tensor)
                    if index:
                        offset = ttnn.from_torch(
                            torch.full((1, 1, 1, 1), index * LONG_CHUNK_ROWS, dtype=torch.int64).to(torch.uint32),
                            dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=model.mesh_device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
                        )
                        slab_position_offsets.append(offset)
                        allocated.append(offset)
        except BaseException:
            _deallocate(*allocated)
            verify.alignment.layer.release_chunk_state(layer_chunk_state)
            raise
        return cls(
            verify.alignment,
            layer_chunk_state,
            token_row,
            rows,
            feature_rows=feature_rows,
            slab_rows=0 if slab_rows is None else int(slab_rows),
            slab_token_rows=tuple(slab_token_rows),
            slab_feature_rows=tuple(slab_feature_rows),
            slab_position_offsets=tuple(slab_position_offsets),
            qsa_chunk_constants=chunk_state.qsa_chunk_constants if slab_rows is not None else None,
        )

    def allocate_slab_layer_states(
        self, slab_states: Sequence[Any], *, base: "Qwen38TTNNMTPChunkExtension"
    ) -> None:
        """The whole-slab form: the MTP layer's chunk state at every slab state's rows (QSA kept rows and a slab MoE
        instance over the layer's weights, sharing the slab state's combine buffer), allocated against the slab
        state's own constants. Only the 128-row twin takes it; ``base`` is its 32-row extension (the layer's
        histories), as for the twin itself."""

        if self.rows != LONG_CHUNK_ROWS or not self.slab_rows:
            raise ValueError("the whole-slab form belongs to the 128-row MTP chunk extension allocated with slab_rows")
        if base is None or base.rows != CHUNK_ROWS or base.alignment is not self.alignment:
            raise ValueError("the whole-slab form's base must be this verify state's 32-row MTP chunk extension")
        if self.slab_layer_states:
            raise ValueError(f"the whole-slab form is already allocated for {sorted(self.slab_layer_states)} rows")
        layer = self.alignment.layer
        allocated: dict[int, Any] = {}
        try:
            for slab_state in slab_states:
                rows = int(slab_state.rows)
                if not is_slab_rows(rows) or rows in allocated or rows > self.slab_rows:
                    raise ValueError(
                        f"whole-slab MTP states take distinct slab row counts up to {self.slab_rows}, got {rows!r}"
                    )
                allocated[rows] = layer.allocate_chunk_state(
                    slab_state.rows_constants,
                    base=base.layer_chunk_state,
                    local_combine_output=slab_state.local_combine_output,
                    routed_tokens_per_call=slab_state.routed_tokens_per_call,
                )
        except BaseException:
            for state in allocated.values():
                layer.release_chunk_state(state)
            raise
        self.slab_layer_states.update(allocated)

    def has_slab_layer_state(self, rows: int) -> bool:
        return int(rows) in self.slab_layer_states

    def release(self) -> None:
        layer = self.alignment.layer
        _run_cleanup(
            "MTP chunk extension",
            [
                *(
                    (f"MTP layer {rows}-row slab state", lambda state=state: layer.release_chunk_state(state))
                    for rows, state in sorted(self.slab_layer_states.items())
                ),
                ("MTP chunk token row", lambda: _deallocate(self.token_row)),
                ("MTP chunk feature rows", lambda: _deallocate(self.feature_rows.tensor)),
                ("MTP slab token rows", lambda: _deallocate(*self.slab_token_rows)),
                ("MTP slab feature rows", lambda: _deallocate(*(rows.tensor for rows in self.slab_feature_rows))),
                ("MTP slab position offsets", lambda: _deallocate(*self.slab_position_offsets)),
                ("MTP layer chunk state", lambda: self.alignment.layer.release_chunk_state(self.layer_chunk_state)),
            ],
        )

    def reset_chunk(self) -> None:
        self.alignment.layer.reset_chunk_state_inplace(self.layer_chunk_state, self.alignment.generic_state)
        for state in self.slab_layer_states.values():
            self.alignment.layer.reset_chunk_state_inplace(state, self.alignment.generic_state)

    def _write_rows(self, model: Qwen38TTNNTextModel, token_ids: list[int], features, token_row, feature_rows) -> None:
        """One tile's worth of MTP tokens with their feature rows: the token row with the zero sentinel at the image
        lanes, the feature rows with the tower's rows there (``features``: one row per pad of ``token_ids`` in
        order, None for text) or the clean image when an earlier chunk left its rows."""

        lanes = vision_splice.image_lanes(token_ids)
        image = vision_splice.feature_rows_image(token_ids, features, hidden=vision_splice.HIDDEN_SIZE)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                vision_splice.sentinel_token_rows(model.model_io.embedding.host_token_rows(token_ids), lanes),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
            ),
            token_row,
        )
        model.write_chunk_feature_rows(feature_rows, None if image is None else model.host_chunk_feature_rows(image))

    def write_tokens(self, model: Qwen38TTNNTextModel, token_ids: Sequence[int], features=None) -> None:
        """Host write of the chunk's ``rows`` MTP tokens (the tokens at P + 1 .. P + rows) into the token row, and of
        their feature rows: ``features`` (BF16 ``[n, 2560]``) holds the tower's row of every image pad among them in
        order (the backbone chunk's features one position ahead), None for text."""

        token_ids = [int(token) for token in token_ids]
        if len(token_ids) != self.rows:
            raise ValueError(f"a {self.rows}-row MTP chunk takes {self.rows} tokens, got {len(token_ids)}")
        self._write_rows(model, token_ids, features, self.token_row, self.feature_rows)

    def write_slab_tokens(self, model: Qwen38TTNNTextModel, token_ids: Sequence[int], features=None) -> None:
        """Host write of a slab's ``slab_rows`` MTP tokens (the tokens at P + 1 .. P + slab_rows) into the slab token
        tiles, 128 per slice, with their feature rows (the slab form of :meth:`write_tokens`).

        A smaller slab (a multiple of 128 rows, the hybrid chain's several slab forms) fills the leading tiles."""

        if not self.slab_rows:
            raise ValueError("this MTP chunk extension has no slab form (allocate it with slab_rows)")
        token_ids = [int(token) for token in token_ids]
        if not 0 < len(token_ids) <= self.slab_rows or len(token_ids) % LONG_CHUNK_ROWS:
            raise ValueError(
                f"a {self.slab_rows}-row MTP slab form takes a multiple of {LONG_CHUNK_ROWS} tokens up to "
                f"{self.slab_rows}, got {len(token_ids)}"
            )
        cursor = 0
        slices = len(token_ids) // LONG_CHUNK_ROWS
        for index, (tile, feature_rows) in enumerate(zip(self.slab_token_rows[:slices], self.slab_feature_rows)):
            slice_ids = token_ids[index * LONG_CHUNK_ROWS : (index + 1) * LONG_CHUNK_ROWS]
            slice_features, cursor = vision_splice.split_features(slice_ids, features, cursor)
            self._write_rows(model, slice_ids, slice_features, tile, feature_rows)

    def forward_slab_rows(
        self, model: Qwen38TTNNTextModel, residual_rows, *, rope_rows, position_scalar, real_rows: int | None = None
    ):
        """The MTP layer's rows of a slab, inside the slab body after layer 47: ``slab_rows / 128`` slices, each
        exactly the 128-row form of :meth:`forward_chunk_rows` on its cut of the layer-47 residual and ``rope_rows``,
        so the MTP layer's KV rows land where the 128-row chunks would write them.

        A smaller slab (the hybrid chain's several slab forms, ``residual_rows`` a multiple of 128 rows up to
        ``slab_rows``) runs its leading slices (:meth:`write_slab_tokens` filled their tiles).  A padded slab (the
        streamed prefill, ``real_rows`` below the slab's rows) runs only the slices holding real rows: the MTP layer is
        a QSA layer, whose pad rows would only write cache rows past the prompt."""

        if self.rows != LONG_CHUNK_ROWS or not self.slab_rows:
            raise ValueError("the slab form runs on the 128-row MTP chunk extension allocated with slab_rows")
        slab_rows = _shape(residual_rows)[2]
        residual_shape = (1, RESIDUAL_BRANCHES, slab_rows, LOCAL_HIDDEN_SIZE)
        if (
            _shape(residual_rows) != residual_shape
            or not 0 < slab_rows <= self.slab_rows
            or slab_rows % LONG_CHUNK_ROWS
        ):
            raise RuntimeError(
                f"MTP slab roots must be {(1, RESIDUAL_BRANCHES, self.slab_rows, LOCAL_HIDDEN_SIZE)} (or a multiple "
                f"of {LONG_CHUNK_ROWS} rows below), got {tensor_metadata(residual_rows)}"
            )
        slices = slab_rows // LONG_CHUNK_ROWS
        if real_rows is not None:
            if isinstance(real_rows, bool) or type(real_rows) is not int or not 0 < real_rows <= slab_rows:
                raise ValueError(f"real rows of a {slab_rows}-row MTP slab must be in (0, {slab_rows}], got {real_rows!r}")
            run_slices = -(-real_rows // LONG_CHUNK_ROWS)
        else:
            run_slices = slices
        blocks_per_slice = LONG_CHUNK_ROWS // qsa_module.COMPRESS_RATIO
        rows_shape = (1, 1, slab_rows, qsa_module.ROPE_DIM)
        block_shape = (1, 1, slices * blocks_per_slice, qsa_module.ROPE_DIM)
        for name, tensor, shape in (
            ("cos", rope_rows.cos, rows_shape),
            ("sin", rope_rows.sin, rows_shape),
            ("block-start cos", rope_rows.block_start_cos, block_shape),
            ("block-start sin", rope_rows.block_start_sin, block_shape),
        ):
            if _shape(tensor) != shape:
                raise RuntimeError(f"MTP slab RoPE {name} rows must be {shape}, got {tensor_metadata(tensor)}")
        dram = ttnn.DRAM_MEMORY_CONFIG
        for index in range(run_slices):
            first_row = index * LONG_CHUNK_ROWS
            residual_slice = ttnn.slice(
                residual_rows,
                (0, 0, first_row, 0),
                (1, RESIDUAL_BRANCHES, first_row + LONG_CHUNK_ROWS, LOCAL_HIDDEN_SIZE),
                memory_config=dram,
            )
            first_block = index * blocks_per_slice
            rope_slices = [
                ttnn.slice(tensor, (0, 0, start, 0), (1, 1, start + count, qsa_module.ROPE_DIM), memory_config=dram)
                for tensor, start, count in (
                    (rope_rows.cos, first_row, LONG_CHUNK_ROWS),
                    (rope_rows.sin, first_row, LONG_CHUNK_ROWS),
                    (rope_rows.block_start_cos, first_block, blocks_per_slice),
                    (rope_rows.block_start_sin, first_block, blocks_per_slice),
                )
            ]
            scalar = (
                position_scalar
                if index == 0
                else ttnn.add(position_scalar, self.slab_position_offsets[index - 1], memory_config=dram)
            )
            rope_slice = Qwen38TTNNRoPEInputs(None, *rope_slices)
            qsa_chunk = qsa_module.derive_qsa_chunk_inputs(
                scalar, model.qsa_position_constants, self.qsa_chunk_constants
            )
            self.forward_chunk_rows(
                model,
                residual_slice,
                rope_rows=rope_slice,
                qsa_chunk=qsa_chunk,
                qsa_chunk_constants=self.qsa_chunk_constants,
                selectors=None,
                token_row=self.slab_token_rows[index],
                feature_rows=self.slab_feature_rows[index],
            )
            qsa_chunk.deallocate()
            rope_slice.deallocate()
            _deallocate(residual_slice)
            if index:
                _deallocate(scalar)

    def write_whole_slab_tokens(
        self, model: Qwen38TTNNTextModel, slab_state, token_ids: Sequence[int], features=None
    ) -> None:
        """Host write of a slab's MTP tokens (the tokens at P + 1 .. P + rows, pads past the real rows) into the slab
        state's own token row, with its feature rows (``features``: the tower's row of every image pad among them in
        order, T14; None: cleared, text).

        The streamed prefill embedded the slab's backbone rows from that token row at the start of the group, before
        layer 0; the MTP layer runs after layer 47, and the next group rewrites the row before it reads it."""

        rows = int(slab_state.rows)
        if not self.has_slab_layer_state(rows):
            raise ValueError(f"no whole-slab MTP state for {rows} rows (allocate_slab_layer_states)")
        token_ids = [int(token) for token in token_ids]
        if len(token_ids) != rows:
            raise ValueError(f"a {rows}-row MTP slab takes {rows} tokens, got {len(token_ids)}")
        self._write_rows(model, token_ids, features, slab_state.token_row, slab_state.feature_rows)

    def forward_slab(
        self,
        model: Qwen38TTNNTextModel,
        residual_rows,
        *,
        slab_state,
        rope_rows,
        position_scalar,
        padding=None,
        score_blocks: int | None = None,
        kv_valid_rows: int | None = None,
    ):
        """The MTP layer's rows of a whole slab in one pass of the layer (the whole-slab form): the slab state's token
        row (:meth:`write_whole_slab_tokens`) embedded, mixed with the slab's layer-47 residual rows (not consumed),
        through the layer's slab body with its slab chunk state, the slab's RoPE rows and QSA inputs derived from its
        position scalar. ``padding`` (a padded slab) is the backbone's; the QSA layer ignores it (its pad rows only
        write cache rows past the prompt, as the backbone's QSA layers do). ``score_blocks``: the slab's QSA score width
        (``qsa.slab_score_blocks`` of its host position; None: the allocated row). ``kv_valid_rows``: the slab's host
        end P + rows, the sparse_sdpa L1 staging hint the backbone's QSA layers get for the same pass (D2: without it
        the call at the allocated width, ``score_blocks`` None, had no window end and ran an unstaged slab program on a
        paged pool or a cache past the window, which no warm compiles: a program cache miss after the captures)."""

        rows = int(slab_state.rows)
        if not self.has_slab_layer_state(rows):
            raise ValueError(f"no whole-slab MTP state for {rows} rows (allocate_slab_layer_states)")
        residual_shape = (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != residual_shape:
            raise RuntimeError(f"MTP slab roots must be {residual_shape}, got {tensor_metadata(residual_rows)}")
        dram = ttnn.DRAM_MEMORY_CONFIG
        embedding_rows = model.model_io.embedding.embed_device_token_rows(slab_state.token_row)
        spliced = ttnn.add(embedding_rows, slab_state.feature_rows.tensor, memory_config=dram)
        _deallocate(embedding_rows)
        mixed = self.alignment.input_mixer.rows(spliced, residual_rows)
        _deallocate(spliced)
        constants = slab_state.qsa_chunk_constants
        qsa_chunk = qsa_module.derive_qsa_chunk_inputs(
            position_scalar,
            model.qsa_position_constants,
            constants,
            score_blocks=score_blocks,
            kv_valid_rows=kv_valid_rows,
        )
        try:
            out = self.alignment.layer.forward_chunk_generic(
                mixed,
                self.alignment.generic_state,
                self.slab_layer_states[rows],
                prepared_ple_rows=None,
                rope_rows=rope_rows,
                qsa_chunk=qsa_chunk,
                qsa_chunk_constants=constants,
                selectors=None,
                padding=padding,
            )
            _deallocate(out)
        finally:
            qsa_chunk.deallocate()

    def forward_chunk_rows(
        self,
        model: Qwen38TTNNTextModel,
        residual_rows,
        *,
        rope_rows,
        qsa_chunk,
        qsa_chunk_constants,
        selectors,
        token_row=None,
        feature_rows=None,
    ):
        """The MTP layer's rows at the chunk's positions: the token rows' embedding plus their vision feature rows,
        mixed with the chunk's layer-47 residual rows (not consumed), through the layer's chunk body.

        ``selectors`` is the chunk's (None at 128 rows); ``token_row`` / ``feature_rows`` name a slab slice's tiles.
        """

        residual_shape = (1, RESIDUAL_BRANCHES, self.rows, LOCAL_HIDDEN_SIZE)
        embedding_shape = (1, 1, self.rows, LOCAL_HIDDEN_SIZE)
        if _shape(residual_rows) != residual_shape:
            raise RuntimeError(f"MTP chunk roots must be {residual_shape}, got {tensor_metadata(residual_rows)}")
        embedding_rows = model.model_io.embedding.embed_device_token_rows(
            self.token_row if token_row is None else token_row
        )
        if _shape(embedding_rows) != embedding_shape:
            raise RuntimeError(f"MTP chunk embedding rows must be {embedding_shape}, got {_shape(embedding_rows)}")
        features = (self.feature_rows if feature_rows is None else feature_rows).tensor
        if _shape(features) != embedding_shape:
            raise RuntimeError(f"MTP chunk feature rows must be {embedding_shape}, got {tensor_metadata(features)}")
        spliced = ttnn.add(embedding_rows, features, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _deallocate(embedding_rows)
        embedding_rows = spliced
        mixed = self.alignment.input_mixer.rows(embedding_rows, residual_rows)
        _deallocate(embedding_rows)
        out = self.alignment.layer.forward_chunk_generic(
            mixed,
            self.alignment.generic_state,
            self.layer_chunk_state,
            prepared_ple_rows=None,
            rope_rows=rope_rows,
            qsa_chunk=qsa_chunk,
            qsa_chunk_constants=qsa_chunk_constants,
            selectors=selectors,
        )
        _deallocate(out)

    def finish_chunk(self, model: Qwen38TTNNTextModel, *, prefilled: int) -> None:
        """The MTP layer's hand-off after the last chunk (the model's ``finish_prefill`` form for one layer): the
        32-row twin's, whatever chunk forms the prefill ran."""

        if self.rows != CHUNK_ROWS:
            raise ValueError(f"the MTP hand-off reads the {CHUNK_ROWS}-row chunk extension, got {self.rows} rows")
        ring_select = ttnn.from_torch(
            qsa_module.chunk_handoff_ring_select_rows(prefilled),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=model.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(model.mesh_device),
        )
        try:
            self.alignment.layer.finish_chunk_state_inplace(
                self.layer_chunk_state, self.alignment.generic_state, prefilled=prefilled, qsa_ring_select=ring_select
            )
        finally:
            _deallocate(ring_select)


def enter_verify_mode(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    *,
    position: int,
    ple_context: tuple[int, int] | None,
    seed: Callable[[int], Any] | None = None,
) -> None:
    """The served chain's eager switch 1-row -> verify at host-known ``P`` (after traced replays): the GDN ring
    phase and the PLE n-gram context onto the host bookkeeping the seed reads, then :func:`seed_verify_state_inplace`.
    The next pass runs with ``catch_up=False``.

    ``seed`` (U18, :class:`Qwen38TTNNModeSwitchTraces`): enqueues the captured seed of ring residue ``P % 4`` in
    place of the eager per-layer ops (the same programs on the same buffers); the host bookkeeping and the accept
    scalar are written here as the eager seed writes them. The caller vouches for ``P`` (no device read)."""

    _validate_verify_state(model, verify)
    for layer, layer_state in zip(model.layers, state.layers):
        if isinstance(layer.attention, Qwen38TTNNGDN):
            layer_state.attention.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
    ple_state = state.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state.token_context = None if ple_context is None else torch.tensor([list(ple_context)], dtype=torch.long)
    if seed is None:
        seed_verify_state_inplace(model, state, verify, position=position)
    else:
        if isinstance(position, bool) or type(position) is not int or position < 0:
            raise ValueError(f"verify seed needs a non-negative int position, got {position!r}")
        for _layer, generic_state, layer_verify in _switch_layers(model, state, verify):
            if layer_verify.ple is not None:  # load_from_state's host half
                context = generic_state.ple.token_context
                layer_verify.ple.token_context = None if context is None else tuple(int(v) for v in context[0])
        seed(position % SWITCH_RESIDUES)
        write_verify_accepted(model, verify, verify.rows - 1)
    expected = None if ple_context is None else tuple(int(value) for value in ple_context)
    actual = verify.layers[PLE_CHECKPOINT_LAYER].ple.token_context
    if actual != expected:
        raise RuntimeError(f"verify PLE context after the seed is {actual}, expected {expected}")


def leave_verify_mode(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    *,
    position: int,
    committed_rows: int,
    commit: Callable[[], Any],
    store: Callable[[int], Any] | None = None,
    handoff_inputs: qsa_module.Qwen38TTNNQSAHandoffInputs | None = None,
) -> tuple[int, int] | None:
    """The served chain's eager switch verify -> 1-row after the last pass.

    Commits ``committed_rows`` of that pass's rows (fewer than accepted roll the state back to them), sets
    ``P <- position`` and rebuilds every layer's 1-row buffers from the verify buffers. Returns the committed stream's
    n-gram context; synchronizes the device.

    ``store`` (U18, :class:`Qwen38TTNNModeSwitchTraces`): enqueues the captured store of ring residue ``P % 4`` in
    place of the eager per-layer ops, after the host writes ``P``'s QSA hand-off inputs into ``handoff_inputs``;
    the host bookkeeping (GDN ring phases, PLE contexts) is set here as the eager store sets it.
    """

    _validate_verify_state(model, verify)
    if isinstance(committed_rows, bool) or type(committed_rows) is not int or not 1 <= committed_rows <= verify.rows:
        raise ValueError(f"committed rows must be an int in [1,{verify.rows}], got {committed_rows!r}")
    if isinstance(position, bool) or type(position) is not int or position < committed_rows:
        raise ValueError(f"position must be an int >= {committed_rows}, got {position!r}")
    contexts = verify.ple_rows.contexts
    if len(contexts) != verify.rows + 1:
        raise RuntimeError(f"verify PLE rows carry {len(contexts)} contexts, expected {verify.rows + 1}")
    write_verify_accepted(model, verify, committed_rows - 1)
    commit()
    state.position.reset(position)
    ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
    ple_state.token_context = contexts[committed_rows]
    if store is None:
        for layer, layer_state, layer_verify in _switch_layers(model, state, verify):
            _store_layer(layer, layer_state, layer_verify, position=position)
    else:
        if handoff_inputs is None:
            raise ValueError("a captured store reads the QSA hand-off inputs: pass handoff_inputs")
        handoff_inputs.write(model.mesh_device, position)
        store(position % SWITCH_RESIDUES)
        for layer, layer_state, layer_verify in _switch_layers(model, state, verify):
            if isinstance(layer.attention, Qwen38TTNNGDN):
                layer_state.attention.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
            if layer_verify.ple is not None:
                layer_state.ple.token_context = None  # the eager store's net host effect (store_to_state, then None)
    ttnn.synchronize_device(model.mesh_device)
    actual = state.position.read()
    if actual != position:
        raise RuntimeError(f"device position after the verify hand-off is {actual}, expected {position}")
    return ple_state.token_context


def _switch_layers(model: Qwen38TTNNTextModel, state, verify: Qwen38TTNNVerifyState):
    """(layer, generic layer state, verify layer state) of every layer a mode switch touches: the backbone's 48,
    then the alignment (MTP) layer when the verify state carries one."""

    layers = list(zip(model.layers, state.layers, verify.layers))
    if verify.alignment is not None:
        alignment = verify.alignment
        layers.append((alignment.layer, alignment.generic_state, alignment.verify_state))
    return layers


def _store_layer(
    layer,
    generic_state,
    layer_verify: Qwen38TTNNVerifyLayerState,
    *,
    position: int,
    handoff_inputs: qsa_module.Qwen38TTNNQSAHandoffInputs | None = None,
) -> None:
    if isinstance(layer.attention, Qwen38TTNNGDN):
        # The next token lands in slot P % 4; the history rows are the three before it, oldest first.
        generic_state.attention.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
        layer.attention.sync_state_from_rows_history(layer_verify.attention, generic_state.attention)
    else:
        layer.attention.handoff_verify_state(
            generic_state.attention, layer_verify.attention, position=position, inputs=handoff_inputs
        )
    if layer_verify.ple is not None:
        layer_verify.ple.store_to_state(generic_state.ple)
        generic_state.ple.token_context = None  # the generic body's caller owns the n-gram context


# --------------------------------------------------------------------------- U18: the mode switches captured

# Every position-dependent choice of the eager switches is P mod 4: the GDN ring phase (CONV_KERNEL_SIZE) and the QSA
# raw-key ring slot (COMPRESS_RATIO); the hand-off's P-dependent inputs are host-written device tensors.
SWITCH_RESIDUES = gdn_module.CONV_KERNEL_SIZE
if qsa_module.COMPRESS_RATIO != SWITCH_RESIDUES:
    raise RuntimeError("the captured mode switches assume the GDN ring and the QSA raw-key ring share their period")


@dataclass
class Qwen38TTNNModeSwitchTraces:
    """U18: the eager mode switches' device ops captured once per ring residue ``P % 4``: ``seed[r]`` is
    :func:`seed_verify_state_inplace`'s per-layer copies (1-row -> verify), ``store[r]`` the per-layer stores of
    :func:`leave_verify_mode` (verify -> 1-row) reading ``handoff_inputs``. Each replays the very programs of the eager
    switch on the same buffers (bitwise the eager switch); the host bookkeeping stays with the callers.

    The handles are trace ids, or ``segments.Qwen38SegmentedReplay`` handles on the traced hybrid chain (one segment
    each: no MoE)."""

    seed: tuple[Any, ...]
    store: tuple[Any, ...]
    handoff_inputs: qsa_module.Qwen38TTNNQSAHandoffInputs

    def __post_init__(self) -> None:
        if len(self.seed) != SWITCH_RESIDUES or len(self.store) != SWITCH_RESIDUES:
            raise ValueError(f"mode switch traces need {SWITCH_RESIDUES} seeds and stores")

    def ids(self) -> tuple[Any, ...]:
        return (*self.seed, *self.store)


def capture_mode_switches(
    model: Qwen38TTNNTextModel,
    state: Qwen38TTNNTextModelGenericState,
    verify: Qwen38TTNNVerifyState,
    *,
    guard: Callable[[str], AbstractContextManager[Any]],
    cq_id: int = 0,
    recorder: Any = None,
    handoff_inputs: qsa_module.Qwen38TTNNQSAHandoffInputs | None = None,
) -> Qwen38TTNNModeSwitchTraces:
    """Capture the seed and the store at every ring residue (records without executing; every program was compiled by
    the warm's switches at every residue). ``handoff_inputs`` (allocated here when None) must exist before the
    captures; the host rewrites them before every store replay. The GDN ring phases and the PLE host contexts the
    bodies set are restored afterwards."""

    _validate_verify_state(model, verify)
    if handoff_inputs is None:
        handoff_inputs = qsa_module.Qwen38TTNNQSAHandoffInputs.allocate(
            model.mesh_device, qsa_paged.handoff_table(getattr(model, "paged_chain", None))
        )
    layers = _switch_layers(model, state, verify)
    gdn_states = [generic.attention for layer, generic, _ in layers if isinstance(layer.attention, Qwen38TTNNGDN)]
    phases = [gdn_state.conv_phase for gdn_state in gdn_states]
    contexts = [
        (generic.ple, generic.ple.token_context, layer_verify.ple, layer_verify.ple.token_context)
        for _, generic, layer_verify in layers
        if layer_verify.ple is not None
    ]

    def seed_body(residue: int) -> None:
        with guard(f"mode switch seed capture r={residue}"):
            for layer, generic, layer_verify in layers:
                _seed_layer(layer, generic, layer_verify, position=residue)

    def store_body(residue: int) -> None:
        with guard(f"mode switch store capture r={residue}"):
            for layer, generic, layer_verify in layers:
                _store_layer(layer, generic, layer_verify, position=residue, handoff_inputs=handoff_inputs)

    seeds: list[Any] = []
    stores: list[Any] = []
    try:
        with corruptible_allocation_scope(model.mesh_device):
            for residue in range(SWITCH_RESIDUES):
                # The bodies read P only mod 4 (ring phases and slots); position ``residue`` stands for its class.
                for gdn_state in gdn_states:
                    gdn_state.conv_phase = residue
                handle, _ = _capture_trace(
                    model.mesh_device,
                    cq_id,
                    lambda residue=residue: seed_body(residue),
                    recorder=recorder,
                    label=f"mtp seed r{residue}",
                )
                seeds.append(handle)
                handle, _ = _capture_trace(
                    model.mesh_device,
                    cq_id,
                    lambda residue=residue: store_body(residue),
                    recorder=recorder,
                    label=f"mtp store r{residue}",
                )
                stores.append(handle)
    finally:
        for gdn_state, phase in zip(gdn_states, phases):
            gdn_state.conv_phase = phase
        for generic_ple, generic_context, verify_ple, verify_context in contexts:
            generic_ple.token_context = generic_context
            verify_ple.token_context = verify_context
    return Qwen38TTNNModeSwitchTraces(seed=tuple(seeds), store=tuple(stores), handoff_inputs=handoff_inputs)


__all__ = [
    "fused_candidates_resolved",
    "split_candidate_rows",
    "accept_rows",
    "allocate_draft_state",
    "allocate_verify_state",
    "CANDIDATE_LANES_PER_ROW",
    "capture_commit",
    "capture_draft",
    "capture_draft_history",
    "capture_mode_switches",
    "capture_verify",
    "capture_verify_head",
    "drafter_logits",
    "fused_form_warm_needed",
    "warm_fused_chunk_programs",
    "sampled_head_forms_supported",
    "warm_sampled_head_programs",
    "warm_verify_chain_programs",
    "logit_chunks_enabled",
    "release_logits",
    "fill_prologue_slot",
    "Qwen38TTNNSplitPrologueSlot",
    "tail_reuse_inputs_enabled",
    "capture_verify_sampled",
    "capture_verify_tail",
    "commit_verify_host",
    "decide_greedy",
    "DEVICE_ACCEPT_ARITHMETIC",
    "DEFAULT_DRAFTS",
    "EAGER_BODY_NAMES",
    "enter_verify_mode",
    "forward_commit",
    "forward_draft",
    "forward_draft_history",
    "forward_mtp_step_row",
    "forward_verify",
    "forward_verify_head",
    "forward_verify_sampled",
    "forward_verify_tail",
    "head_readback_width",
    "HEAD_READBACK_FIXED_LANES",
    "leave_verify_mode",
    "lookup_verify_ple_rows_early",
    "moe_rows_for",
    "Qwen38TTNNAcceptConstants",
    "Qwen38TTNNAcceptResult",
    "Qwen38TTNNCommitQueue",
    "Qwen38TTNNDraftState",
    "Qwen38TTNNEarlyRowsReader",
    "parse_accept_statistics",
    "Qwen38TTNNAcceptStatistics",
    "Qwen38TTNNModeSwitchTraces",
    "Qwen38TTNNMTPChain",
    "Qwen38TTNNMTPChunkExtension",
    "Qwen38TTNNMTPEagerBodies",
    "Qwen38TTNNMTPPassRecord",
    "Qwen38TTNNMTPStepInputs",
    "Qwen38TTNNMTPTraces",
    "Qwen38TTNNPLEEarlyRows",
    "Qwen38TTNNVerifyAlignment",
    "Qwen38TTNNVerifyDecision",
    "Qwen38TTNNVerifyHeadOutput",
    "Qwen38TTNNVerifyHeadReadback",
    "Qwen38TTNNVerifyLayerState",
    "Qwen38TTNNVerifyOutput",
    "Qwen38TTNNVerifyReadback",
    "Qwen38TTNNVerifySplit",
    "Qwen38TTNNVerifyState",
    "PASS_ROW_WIDTH",
    "read_accept_statistics",
    "read_candidate_rows",
    "read_pass_row",
    "read_pass_row_sampled",
    "parse_pass_row_values",
    "read_verify_head",
    "read_verify_output",
    "READBACK_WIDTH",
    "release_draft_state",
    "release_verify_state",
    "resolve_moe_rows",
    "seed_verify_state_inplace",
    "select_residual_row",
    "SUPPORTED_DRAFTS",
    "SWITCH_RESIDUES",
    "verify_pass_fits",
    "write_verify_accepted",
    "write_verify_decision",
    "write_verify_inputs",
    "write_verify_ple_rows",
]
