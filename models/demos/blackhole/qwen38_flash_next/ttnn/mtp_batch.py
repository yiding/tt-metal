# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MTP batch (M4 W20 stage 2): one MTP pass over B lanes' rows, each lane's state work through its own B=1 forms.

B lanes (each a B=1 MTP sequence with its own generic, verify and draft state: ``tools/qwen38_chain_mtp_lanes``) take
one verify pass together. The lanes' R = k + 1 rows sit lane-major in one 32-row tile (row ``u*R + j`` = lane u's row
j, rows ``B*R .. 31`` zero) wherever an op is row-wise: the embedding, the GR residual mixing, the MoE (one instance
of ``B*R`` rows per layer, device or host routed: one readback per offloaded layer for every lane), the final mixer,
the LM head and its resolve, the MTP input and final mixers. Everything that reads or writes a lane's state runs the
B=1 op on that lane's rows alone, moved into rows ``0 .. R-1`` of a tile of their own: the GDN rows recurrence, the QSA
verify (KV, index, selection, sparse attention), the PLE rows injection, the commits, the accept and the alignment
row select. The moves are exact 0/1 selection matmuls (HiFi4, fp32 accumulation: one bf16 value times 1.0 plus exact
zeros), so each lane's rows meet exactly the values and programs of a B=1 pass: the batch is bitwise the lanes served
alone wherever the row-wise ops are row-independent (the MoE and the CPU-routed sum are; the rest are row-for-row
forms of 32-row tiles).

Bodies: :func:`forward_commit_batch` (every lane's B=1 commit), :func:`forward_verify_batch` (the fused greedy verify),
:func:`forward_verify_head_batch` / :func:`forward_verify_tail_batch` (the host-decided split verify) and
:func:`forward_draft_batch` (the k - 1 draft rows of every lane, one shared MoE / LM-head pass per row). Each lane keeps
its own readback rows (B=1 layout); the draft also lands one batched pass row ``[pass row of lane 0 | lane 1 | ...]``
so the host reads every lane in one transfer.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any

import torch
from ttnn.tools.trace_allocation_tracker import corruptible_allocation_scope

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as spec_accept_module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read as fused_gr_read
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fused_program
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, TensorPlacement, tensor_metadata
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import TOKEN_ROW_SHAPE, ZERO_EMBEDDING_TOKEN
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDN
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import (
    BACKBONE_LAYERS,
    LOCAL_HIDDEN_SIZE,
    PLE_CHECKPOINT_LAYER,
    RESIDUAL_BRANCHES,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import SUPPORTED_ROWS, Qwen38TTNNMoE
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2 import (
    BLOCK_ROWS_SHAPE,
    CANDIDATE_LANES_PER_ROW,
    MTP_RESIDUAL_SHAPE,
    PASS_ROW_WIDTH,
    READBACK_FIXED_LANES,
    READBACK_WIDTH,
    RESIDUAL_ROWS_SHAPE,
    Qwen38TTNNAcceptResult,
    Qwen38TTNNVerifyOutput,
    _allocate_hidden_sharded_zeros,
    _deallocate,
    _land,
    _lane,
    _pad_rows,
    _resolve_rows,
    _run_cleanup,
    _shape,
    _split_prologue,
    _tensor_key,
    _upload_replicated,
    accept_rows,
    head_readback_width,
)

MAX_BATCH_LANES = 4
WARM_TOKENS = (785, 3974, 13876, 38835, 34208, 11, 13, 220)  # the warm's verify tokens (any ids)


class Qwen38MTPBatchError(RuntimeError):
    pass


def batch_rows(lanes: int, rows: int) -> int:
    total = int(lanes) * int(rows)
    if not 1 <= total <= CHUNK_ROWS:
        raise Qwen38MTPBatchError(f"{lanes} lanes of {rows} rows do not fit one {CHUNK_ROWS}-row tile")
    return total


def extract_matrix(lanes: int, rows: int, lane: int) -> torch.Tensor:
    """``E[j, lane*rows + j] = 1`` for ``j < rows``: lane ``lane``'s rows to rows ``0 .. rows-1`` (the rest zero)."""

    matrix = torch.zeros(CHUNK_ROWS, CHUNK_ROWS)
    for j in range(rows):
        matrix[j, lane * rows + j] = 1.0
    return matrix


def merge_matrix(lanes: int, rows: int) -> torch.Tensor:
    """``C[u*rows + j, u*32 + j] = 1``: rows ``0 .. rows-1`` of lane u's tile (block u of the lanes' tiles stacked on
    the rows) to rows ``u*rows ..`` of the batch tile (rows past ``lanes*rows`` zero)."""

    batch_rows(lanes, rows)
    matrix = torch.zeros(CHUNK_ROWS, lanes * CHUNK_ROWS)
    for u in range(lanes):
        for j in range(rows):
            matrix[u * rows + j, u * CHUNK_ROWS + j] = 1.0
    return matrix


def lane_row_matrix(lanes: int, rows: int) -> tuple[tuple[int, ...], ...]:
    """The batch rows of every lane (host bookkeeping and tests)."""

    batch_rows(lanes, rows)
    return tuple(tuple(u * rows + j for j in range(rows)) for u in range(lanes))


@dataclass(frozen=True)
class Qwen38TTNNBatchMoves:
    """The 0/1 move constants of one row count per lane (``rows``: R for the verify, 1 for the draft), BF16 TILE:
    ``extract[u]`` ``[1,1,32,32]`` and ``extract_residual[u]`` ``[1,4,32,32]`` (lane u's rows to rows 0 ..), ``merge``
    ``[1,1,32,B*32]`` and ``merge_residual`` ``[1,4,32,B*32]`` (rows 0 .. of the lanes' stacked tiles back)."""

    lanes: int
    rows: int
    extract: tuple[Any, ...]
    extract_residual: tuple[Any, ...]
    merge: Any
    merge_residual: Any

    @classmethod
    def build(cls, mesh_device, mesh_contract, *, lanes: int, rows: int) -> "Qwen38TTNNBatchMoves":
        uploaded: list[Any] = []

        def upload(host: torch.Tensor, label: str):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, ttnn.bfloat16, ttnn.TILE_LAYOUT, label=label)
            uploaded.append(tensor)
            return tensor

        try:
            extract, extract_residual = [], []
            for u in range(lanes):
                matrix = extract_matrix(lanes, rows, u)
                extract.append(upload(matrix.reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS), f"batch extract lane {u}"))
                extract_residual.append(
                    upload(
                        matrix.reshape(1, 1, CHUNK_ROWS, CHUNK_ROWS).expand(1, RESIDUAL_BRANCHES, -1, -1).contiguous(),
                        f"batch residual extract lane {u}",
                    )
                )
            merge = merge_matrix(lanes, rows)
            return cls(
                lanes=lanes,
                rows=rows,
                extract=tuple(extract),
                extract_residual=tuple(extract_residual),
                merge=upload(merge.reshape(1, 1, CHUNK_ROWS, -1), "batch merge"),
                merge_residual=upload(
                    merge.reshape(1, 1, CHUNK_ROWS, -1).expand(1, RESIDUAL_BRANCHES, -1, -1).contiguous(),
                    "batch residual merge",
                ),
            )
        except BaseException:
            _deallocate(*uploaded)
            raise

    def deallocate(self) -> None:
        _deallocate(*self.extract, *self.extract_residual, self.merge, self.merge_residual)


@dataclass(frozen=True)
class Qwen38TTNNBatchLane:
    """One lane of the batch: its generic state, verify and draft states (the lane's own, shared with its B=1
    traces) and its paged view (None: flat caches); ``arange_col`` FP32 TILE ``[1,1,32,1]`` = ``i - u*R`` (the
    alignment row select of lane u's row ``a`` in the batch tile)."""

    index: int
    state: Any
    verify: mtp_v2.Qwen38TTNNVerifyState
    draft: mtp_v2.Qwen38TTNNDraftState
    view: Any
    arange_col: Any


@dataclass(frozen=True)
class Qwen38TTNNBatchLayer:
    """A layer's batched MoE: the instance of ``rows`` rows and its persistent input slice."""

    moe: Qwen38TTNNMoE
    moe_input: Any
    rows: int


@dataclass(frozen=True)
class Qwen38TTNNMTPBatchState:
    """Fixed-address buffers of the batched bodies beside the lanes' own states (allocated before any capture).

    ``layers`` the 48 backbone layers' MoE at ``B*R`` rows, ``alignment_moe`` the MTP layer's at ``B*R`` rows and
    ``draft_moe`` at B rows; ``verify_moves`` / ``draft_moves`` the row moves; ``sentinel_tail`` / ``draft_sentinel``
    FP32 ROW_MAJOR ``ZERO_EMBEDDING_TOKEN`` lanes past ``B*R`` / B; ``candidates`` the head's ``[1,1,B*R,128]``
    candidate rows; ``pass_row`` the batched pass row ``[1,1,1,B*PASS_ROW_WIDTH]``; ``alignment_tokens`` the split
    tail's batch token row (assembled on device from the lanes' host-written rows).

    D21 (``draft_samplers``: every lane's verify split carries a draft sampler): ``sampler_rows`` ``[1,1,B*R,128]``
    the tail's alignment candidate rows, ``draft_rows`` ``[1,1,B,128]`` a draft row's, and ``wide_row`` the lanes'
    wide rows ``[1,1,1,B*(PASS_ROW_WIDTH + k*128)]`` (one read: each lane's pass row and the k rows its draws read)."""

    lanes: tuple[Qwen38TTNNBatchLane, ...]
    drafts: int
    rows: int
    total_rows: int
    layers: tuple[Qwen38TTNNBatchLayer, ...]
    alignment_moe: Qwen38TTNNBatchLayer
    draft_moe: Qwen38TTNNBatchLayer
    verify_moves: Qwen38TTNNBatchMoves
    draft_moves: Qwen38TTNNBatchMoves
    sentinel_tail: Any
    draft_sentinel: Any
    candidates: Any | None
    pass_row: Any
    compute_config: Any
    sampled: bool
    _owner: object = field(repr=False, compare=False)
    draft_samplers: tuple[Any, ...] | None = None
    sampler_rows: Any = None
    draft_rows: Any = None
    wide_row: Any = None

    @property
    def batch(self) -> int:
        return len(self.lanes)

    def moe_instances(self) -> list[Qwen38TTNNMoE]:
        return [layer.moe for layer in (*self.layers, self.alignment_moe, self.draft_moe)]

    @property
    def wide_width(self) -> int:
        return PASS_ROW_WIDTH + self.drafts * CANDIDATE_LANES_PER_ROW

    def sampler_written(self) -> tuple[Any, ...]:
        """D21: the batch's device-written draft sampler buffers (none without samplers)."""

        if self.draft_samplers is None:
            return ()
        return (self.sampler_rows, self.draft_rows, self.wide_row)


def _make_batch_moe(layer, rows: int, *, label: str) -> Qwen38TTNNBatchLayer:
    mlp = layer.mlp
    moe = Qwen38TTNNMoE(
        mlp.mesh_device,
        mlp.mesh_contract,
        mlp.weights,
        tt_ccl=mlp.tt_ccl,
        collective_topology=mlp.collective_topology,
        rows=rows,
        synchronization_policy=mlp.synchronization_policy,
        admitted_rows=SUPPORTED_ROWS if rows in SUPPORTED_ROWS else (rows,),
    )
    try:
        moe_input = None
        if rows != CHUNK_ROWS:
            moe_input = _allocate_hidden_sharded_zeros(
                mlp.mesh_device, mlp.mesh_contract, (1, 1, rows, LOCAL_HIDDEN_SIZE), label=label
            )
        return Qwen38TTNNBatchLayer(moe, moe_input, rows)
    except BaseException:
        moe.release_owned_buffers()
        raise


def allocate_batch_state(
    model,
    lanes: Sequence[tuple[Any, Any, Any, Any]],
    *,
    sampled: bool,
    paged_view: Callable[[Any], AbstractContextManager[Any]],
) -> Qwen38TTNNMTPBatchState:
    """The batch buffers for ``lanes`` = ``(state, verify, draft, view)`` per lane (the lanes' B=1 states, k equal).

    ``paged_view(view)`` is the context the lane's own allocations ran under (``qwen38_chain_mtp_lanes.paged_view_of``
    bound to the model); nothing here is per lane except the alignment select column."""

    if not 2 <= len(lanes) <= MAX_BATCH_LANES:
        raise Qwen38MTPBatchError(f"a batch takes 2..{MAX_BATCH_LANES} lanes, got {len(lanes)}")
    drafts = {verify.drafts for _, verify, _, _ in lanes}
    if len(drafts) != 1:
        raise Qwen38MTPBatchError(f"the lanes draft different k: {sorted(drafts)}")
    (k,) = drafts
    rows = k + 1
    total = batch_rows(len(lanes), rows)
    mesh_device, mesh_contract = model.mesh_device, model.mesh_contract
    alignment_layer = lanes[0][1].alignment.layer
    actions: list[tuple[str, Callable[[], Any]]] = []
    try:
        batch_lanes = []
        for index, (state, verify, draft, view) in enumerate(lanes):
            if verify.alignment is None or verify.alignment.layer is not alignment_layer:
                raise Qwen38MTPBatchError(f"lane {index} has no MTP alignment layer (or another one)")
            column = (torch.arange(CHUNK_ROWS, dtype=torch.float32) - index * rows).reshape(1, 1, CHUNK_ROWS, 1)
            arange_col = _upload_replicated(
                mesh_device, mesh_contract, column, ttnn.float32, ttnn.TILE_LAYOUT, label=f"lane {index} row column"
            )
            actions.append((f"lane {index} row column", lambda t=arange_col: _deallocate(t)))
            batch_lanes.append(Qwen38TTNNBatchLane(index, state, verify, draft, view, arange_col))
        layers = []
        for layer in model.layers[:BACKBONE_LAYERS]:
            made = _make_batch_moe(layer, total, label=f"layer {layer.layer_index} batch MoE input")
            actions.append((f"layer {layer.layer_index} batch MoE", lambda m=made: _release_batch_moe(m)))
            layers.append(made)
        alignment_moe = _make_batch_moe(alignment_layer, total, label="alignment batch MoE input")
        actions.append(("alignment batch MoE", lambda: _release_batch_moe(alignment_moe)))
        draft_moe = _make_batch_moe(alignment_layer, len(lanes), label="draft batch MoE input")
        actions.append(("draft batch MoE", lambda: _release_batch_moe(draft_moe)))
        verify_moves = Qwen38TTNNBatchMoves.build(mesh_device, mesh_contract, lanes=len(lanes), rows=rows)
        actions.append(("verify moves", verify_moves.deallocate))
        draft_moves = Qwen38TTNNBatchMoves.build(mesh_device, mesh_contract, lanes=len(lanes), rows=1)
        actions.append(("draft moves", draft_moves.deallocate))
        uploaded: list[Any] = []

        def upload(host, dtype, layout, label):
            tensor = _upload_replicated(mesh_device, mesh_contract, host, dtype, layout, label=label)
            uploaded.append(tensor)
            actions.append((label, lambda t=tensor: _deallocate(t)))
            return tensor

        sentinel = float(ZERO_EMBEDDING_TOKEN)
        sentinel_tail = None
        if total < CHUNK_ROWS:
            sentinel_tail = upload(
                torch.full((1, 1, 1, CHUNK_ROWS - total), sentinel), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "batch sentinel"
            )
        draft_sentinel = upload(
            torch.full((1, 1, 1, CHUNK_ROWS - len(lanes)), sentinel),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            "draft batch sentinel",
        )
        candidates = None
        if sampled:
            candidates = upload(
                torch.zeros((1, 1, total, CANDIDATE_LANES_PER_ROW)),
                ttnn.float32,
                ttnn.ROW_MAJOR_LAYOUT,
                "batch candidates",
            )
        pass_row = upload(
            torch.full((1, 1, 1, len(lanes) * PASS_ROW_WIDTH), sentinel),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
            "batch pass row",
        )
        samplers = [None if verify.split is None else verify.split.draft_sampler for _, verify, _, _ in lanes]
        draft_samplers = sampler_rows = draft_rows = wide_row = None
        if sampled and any(sampler is not None for sampler in samplers):
            if any(sampler is None for sampler in samplers):
                raise Qwen38MTPBatchError("D21: either every lane's verify split has a draft sampler or none has")
            draft_samplers = tuple(samplers)
            sampler_rows = upload(
                torch.zeros((1, 1, total, CANDIDATE_LANES_PER_ROW)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                "batch sampler candidate rows",
            )  # fmt: skip
            draft_rows = upload(
                torch.zeros((1, 1, len(lanes), CANDIDATE_LANES_PER_ROW)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
                "batch draft candidate rows",
            )  # fmt: skip
            wide_row = upload(
                torch.zeros((1, 1, 1, len(lanes) * (PASS_ROW_WIDTH + k * CANDIDATE_LANES_PER_ROW))),
                ttnn.float32,
                ttnn.ROW_MAJOR_LAYOUT,
                "batch wide row",
            )
        return Qwen38TTNNMTPBatchState(
            lanes=tuple(batch_lanes),
            drafts=k,
            rows=rows,
            total_rows=total,
            layers=tuple(layers),
            alignment_moe=alignment_moe,
            draft_moe=draft_moe,
            verify_moves=verify_moves,
            draft_moves=draft_moves,
            sentinel_tail=sentinel_tail,
            draft_sentinel=draft_sentinel,
            candidates=candidates,
            pass_row=pass_row,
            compute_config=ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            ),
            sampled=bool(sampled),
            _owner=model._state_owner,
            draft_samplers=draft_samplers,
            sampler_rows=sampler_rows,
            draft_rows=draft_rows,
            wide_row=wide_row,
        )
    except BaseException as error:
        _run_cleanup("MTP batch state allocation", list(reversed(actions)), primary=error)
        raise


def _release_batch_moe(layer: Qwen38TTNNBatchLayer) -> None:
    if layer.moe_input is not None:
        _deallocate(layer.moe_input)
    layer.moe.release_owned_buffers()


def release_batch_state(batch: Qwen38TTNNMTPBatchState) -> None:
    actions: list[tuple[str, Callable[[], Any]]] = [
        ("batch pass row", lambda: _deallocate(batch.pass_row)),
        ("draft batch sentinel", lambda: _deallocate(batch.draft_sentinel)),
        ("draft moves", batch.draft_moves.deallocate),
        ("verify moves", batch.verify_moves.deallocate),
        ("draft batch MoE", lambda: _release_batch_moe(batch.draft_moe)),
        ("alignment batch MoE", lambda: _release_batch_moe(batch.alignment_moe)),
    ]
    if batch.candidates is not None:
        actions.append(("batch candidates", lambda: _deallocate(batch.candidates)))
    for name, tensor in (("batch sampler rows", batch.sampler_rows), ("batch draft rows", batch.draft_rows),
                         ("batch wide row", batch.wide_row)):  # fmt: skip
        if tensor is not None:
            actions.append((name, lambda t=tensor: _deallocate(t)))
    if batch.sentinel_tail is not None:
        actions.append(("batch sentinel", lambda: _deallocate(batch.sentinel_tail)))
    for layer in batch.layers:
        actions.append(("layer batch MoE", lambda m=layer: _release_batch_moe(m)))
    for lane in batch.lanes:
        actions.append((f"lane {lane.index} row column", lambda t=lane.arange_col: _deallocate(t)))
    _run_cleanup("MTP batch state", actions)


# --------------------------------------------------------------------------- row moves


def _move(batch: Qwen38TTNNMTPBatchState, matrix, source, memory_config=ttnn.DRAM_MEMORY_CONFIG, output_tensor=None):
    """``matrix @ source`` (exact 0/1 rows), the source's mesh topology kept (hidden-sharded on dim 3); with
    ``output_tensor`` into that buffer (in its memory config)."""

    moved = ttnn.matmul(
        matrix,
        source,
        memory_config=memory_config if output_tensor is None else output_tensor.memory_config(),
        dtype=ttnn.bfloat16,
        compute_kernel_config=batch.compute_config,
        optional_output_tensor=output_tensor,
    )
    moved.update_tensor_topology(source.tensor_topology())
    return moved


def _extract(batch, moves: Qwen38TTNNBatchMoves, source, lane: int):
    residual = _shape(source)[1] == RESIDUAL_BRANCHES
    return _move(batch, (moves.extract_residual if residual else moves.extract)[lane], source)


def _merge(batch, moves: Qwen38TTNNBatchMoves, tiles: Sequence[Any], memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """Rows ``0 .. rows-1`` of each lane's 32-row tile to its rows of one batch tile (the tiles stay the caller's)."""

    residual = _shape(tiles[0])[1] == RESIDUAL_BRANCHES
    stacked = ttnn.concat(list(tiles), dim=2, memory_config=memory_config)
    stacked.update_tensor_topology(tiles[0].tensor_topology())
    merged = _move(batch, moves.merge_residual if residual else moves.merge, stacked, memory_config)
    _deallocate(stacked)
    return merged


def _lane_lanes(batch: Qwen38TTNNMTPBatchState, lanes_row, lane: int, rows: int, sentinel_tail):
    """Lane ``lane``'s ``rows`` lanes of a batch FP32 ROW_MAJOR ``[1,1,1,32]`` row as its own B=1 row (the lanes
    then ``sentinel_tail``): 32-bit copies, no id through an FPU."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    own = ttnn.slice(lanes_row, (0, 0, 0, lane * rows), (1, 1, 1, (lane + 1) * rows), memory_config=dram)
    if sentinel_tail is None:
        return own
    padded = ttnn.concat([own, sentinel_tail], dim=3, memory_config=dram)
    _deallocate(own)
    return padded


# --------------------------------------------------------------------------- the layer


@dataclass
class _LaneInputs:
    """One lane's per-pass position inputs (derived from its own position scalar under its paged view)."""

    rope: Any
    qsa_verify: Any
    selectors: Any = None
    owned: bool = True  # False: the lane split's prologue slot holds rope / qsa_verify (D37 item 7a)

    def deallocate(self) -> None:
        if self.owned:
            self.qsa_verify.deallocate()
            self.rope.deallocate()
        if self.selectors is not None:
            self.selectors.deallocate()


def _shared_admits(layer, lane_states, inputs, qsa_chunk_constants) -> bool:
    """Whether the layer's lanes run the shared attention body (``_gdn_layer_shared`` / ``_qsa_layer_shared``: one
    gather of the batch tile) rather than the per-lane loop."""

    if isinstance(layer.attention, Qwen38TTNNGDN):
        lanes = [(generic_state.attention, layer_verify.attention) for generic_state, layer_verify in lane_states]
        return bool(layer.attention.rows_shared_admits(lanes))
    lanes = [
        (generic_state.attention, layer_verify.attention, lane_inputs.rope, lane_inputs.qsa_verify, chunk_constants)
        for (generic_state, layer_verify), lane_inputs, chunk_constants in zip(lane_states, inputs, qsa_chunk_constants)
    ]
    return bool(layer.attention.verify_shared_admits(lanes))


def _gdn_layer_shared(batch, layer, attention_input, lane_states, moves, inputs, paged_view):
    """G2: the GDN layer's lanes around one gather, one in-projection, one out-projection and one reduce-scatter on the
    batch tile (``Qwen38TTNNGDN.forward_rows_shared``), each lane's scan and commit on its own B=1 state. Every
    lane's commit of the previous pass runs first (as in the per-lane loop: the lanes' states are disjoint, so the
    order across lanes is immaterial). Returns the lane-major attention output tile, or None where the shared body
    does not serve (nothing has run then: the per-lane loop commits and runs each lane)."""

    lanes = [(generic_state.attention, layer_verify.attention) for generic_state, layer_verify in lane_states]
    if not layer.attention.rows_shared_admits(lanes):
        return None
    # dg11: the lanes' commits as one program where it serves
    commits = [
        (generic_state.attention, layer_verify.attention, getattr(lane_inputs.selectors, "accepted", None), layer_verify.gdn_step_anchor)
        for (generic_state, layer_verify), lane_inputs in zip(lane_states, inputs)
        if lane_inputs.selectors is not None
    ]
    batched = layer.attention.commit_rows_batch(commits)
    for lane, (generic_state, layer_verify), lane_inputs in zip(batch.lanes, lane_states, inputs):
        if lane_inputs.selectors is not None and not batched:
            with paged_view(lane.view):
                layer.attention.commit_rows(
                    generic_state.attention,
                    layer_verify.attention,
                    lane_inputs.selectors,
                    step_committed_rows=layer_verify.gdn_step_anchor,
                )
    l1 = ttnn.L1_MEMORY_CONFIG
    return layer.attention.forward_rows_shared(
        attention_input,
        lanes,
        extract=lambda source, u, output_tensor=None: _move(
            batch, moves.extract[batch.lanes[u].index], source, l1, output_tensor
        ),
        merge=lambda tiles: _merge(batch, moves, tiles, l1),
    )


def _qsa_layer_shared(batch, layer, attention_input, lane_states, moves, inputs, paged_view, qsa_chunk_constants):
    """DQ1: the QSA layer's lanes around one gather, one set of projections, one out-projection and one reduce-scatter
    on the batch tile (``Qwen38TTNNQSA.forward_verify_shared``), each lane's tails on its own B=1 state under its
    paged view; every lane's commit of the previous pass runs first. Returns the lane-major attention output tile, or
    None where the shared body does not serve (nothing has run then)."""

    lanes = [
        (generic_state.attention, layer_verify.attention, lane_inputs.rope, lane_inputs.qsa_verify, chunk_constants)
        for (generic_state, layer_verify), lane_inputs, chunk_constants in zip(lane_states, inputs, qsa_chunk_constants)
    ]
    if not layer.attention.verify_shared_admits(lanes):
        return None
    for lane, (_generic_state, layer_verify), lane_inputs in zip(batch.lanes, lane_states, inputs):
        if lane_inputs.selectors is not None:
            with paged_view(lane.view):
                layer.attention.commit_verify(layer_verify.attention, lane_inputs.selectors)
    l1 = ttnn.L1_MEMORY_CONFIG
    return layer.attention.forward_verify_shared(
        attention_input,
        lanes,
        extract=lambda source, u: _move(batch, moves.extract[batch.lanes[u].index], source, l1),
        merge=lambda tiles: _merge(batch, moves, tiles),
        lane_context=lambda u: paged_view(batch.lanes[u].view),
    )


def _ple_layer_shared(batch, layer, residual, lane_states, inputs, ple_rows, paged_view):
    """BP1: the PLE layer's injection as one pass over the lanes' rows (``Qwen38TTNNPLE.inject_rows_batch``) instead of
    each lane's B=1 rows pass on its own extracted tile: every lane's commit of the previous pass first (as the
    per-lane loop), then rows ``0 .. B*R-1`` of the batch tile in, the injected rows out with rows ``B*R ..`` zero
    (the merge's zeros). Each lane's rows and states are bitwise its own pass's. Returns ``(residual view, owner)``:
    the padded tile is a view of the owner (free the owner); the input tile is consumed."""

    total = batch.total_rows
    for lane, (generic_state, layer_verify), lane_inputs in zip(batch.lanes, lane_states, inputs):
        if lane_inputs.selectors is not None:
            with paged_view(lane.view):
                layer.ple.commit_rows(layer_verify.ple, lane_inputs.selectors)
        generic_state.ple.token_context = None
    head = ttnn.slice(
        residual, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, total, LOCAL_HIDDEN_SIZE), memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    head.update_tensor_topology(residual.tensor_topology())
    _deallocate(residual)
    injected = layer.ple.inject_rows_batch(head, ple_rows, [layer_verify.ple for _, layer_verify in lane_states])
    return _pad_rows(injected, total, label="PLE-injected batch rows"), injected


def _forward_layer_batch(
    batch: Qwen38TTNNMTPBatchState,
    layer,
    residual,
    lane_states: Sequence[tuple[Any, Any]],
    moe: Qwen38TTNNBatchLayer,
    moves: Qwen38TTNNBatchMoves,
    inputs: Sequence[_LaneInputs],
    *,
    paged_view: Callable[[Any], AbstractContextManager[Any]],
    ple_rows: Sequence[Any] | None,
    qsa_chunk_constants: Sequence[Any],
):
    """``mtp_v2._forward_layer_verify`` for the batch tile (consumed): the PLE injection and the attention per lane
    on its own rows (``lane_states[u]`` = ``(generic layer state, layer verify state)``), the GR mixing and the MoE
    on the batch rows. Returns the layer's batch residual rows."""

    rows = moves.rows
    dram = ttnn.DRAM_MEMORY_CONFIG
    if _shape(residual) != RESIDUAL_ROWS_SHAPE or residual.dtype != ttnn.bfloat16:
        raise RuntimeError(f"batch residual rows must be BF16 {RESIDUAL_ROWS_SHAPE}, got {tensor_metadata(residual)}")
    residual_owner = None
    if layer.ple is not None and ple_rows is not None and layer.ple.inject_rows_batch_admits(
        ple_rows, [layer_verify.ple for _, layer_verify in lane_states]
    ):
        residual, residual_owner = _ple_layer_shared(batch, layer, residual, lane_states, inputs, ple_rows, paged_view)
    elif layer.ple is not None:
        if ple_rows is None:
            raise ValueError("the PLE layer's batch pass needs every lane's prepared persistent PLE rows")
        tiles, owners = [], []
        for lane, (generic_state, layer_verify), lane_inputs, prepared in zip(
            batch.lanes, lane_states, inputs, ple_rows
        ):
            with paged_view(lane.view):
                if lane_inputs.selectors is not None:
                    layer.ple.commit_rows(layer_verify.ple, lane_inputs.selectors)
                generic_state.ple.token_context = None
                own = _extract(batch, moves, residual, lane.index)
                head = ttnn.slice(own, (0, 0, 0, 0), (1, RESIDUAL_BRANCHES, rows, LOCAL_HIDDEN_SIZE), memory_config=dram)
                head.update_tensor_topology(own.tensor_topology())
                _deallocate(own)
                injected = layer.ple.inject_rows(head, prepared, layer_verify.ple)  # consumes head
                owners.append(injected)
                tiles.append(_pad_rows(injected, rows, label="PLE-injected batch lane rows"))
        _deallocate(residual)
        residual = _merge(batch, moves, tiles)
        _deallocate(*owners)  # the pads are views of these
    elif ple_rows is not None:
        raise ValueError("prepared PLE rows were supplied outside checkpoint layer 1")
    residual_owner = residual if residual_owner is None else residual_owner  # BP1: the padded view's owner

    # the read also fills the shared body's hidden all-gather (fused/gr_read gather_into); the per-lane fallback
    # gathers each lane's extracted rows, so it asks for none
    consumer = layer.attention if _shared_admits(layer, lane_states, inputs, qsa_chunk_constants) else None
    with fused_program.live_rows_hint(moe.rows), fused_gr_read.gather_into(consumer):
        attention_input, attention_gr_state = layer.attention_gr.read_rows(residual, flat_views=True)
    attention_hidden = None
    if isinstance(layer.attention, Qwen38TTNNGDN):
        attention_hidden = _gdn_layer_shared(batch, layer, attention_input, lane_states, moves, inputs, paged_view)
    else:
        attention_hidden = _qsa_layer_shared(
            batch, layer, attention_input, lane_states, moves, inputs, paged_view, qsa_chunk_constants
        )
    outputs = []
    for lane, (generic_state, layer_verify), lane_inputs, chunk_constants in zip(
        batch.lanes, lane_states, inputs, qsa_chunk_constants
    ):
        if attention_hidden is not None:
            break
        with paged_view(lane.view):
            lane_input = _extract(batch, moves, attention_input, lane.index)
            if isinstance(layer.attention, Qwen38TTNNGDN):
                if lane_inputs.selectors is not None:
                    layer.attention.commit_rows(
                        generic_state.attention,
                        layer_verify.attention,
                        lane_inputs.selectors,
                        step_committed_rows=layer_verify.gdn_step_anchor,
                    )
                result = layer.attention.forward_rows(
                    lane_input, generic_state.attention, layer_verify.attention, full_tile=True
                )
                _deallocate(result.final_state)
                hidden = result.hidden_rows
            else:
                if lane_inputs.selectors is not None:
                    layer.attention.commit_verify(layer_verify.attention, lane_inputs.selectors)
                hidden = layer.attention.forward_verify_generic(
                    lane_input,
                    generic_state.attention,
                    layer_verify.attention,
                    cos=lane_inputs.rope.cos,
                    sin=lane_inputs.rope.sin,
                    block_start_cos=lane_inputs.rope.block_start_cos,
                    block_start_sin=lane_inputs.rope.block_start_sin,
                    verify=lane_inputs.qsa_verify,
                    constants=chunk_constants,
                )
            _deallocate(lane_input)
            if _shape(hidden) != BLOCK_ROWS_SHAPE:
                raise RuntimeError(f"batch lane attention output has shape {_shape(hidden)}, expected {BLOCK_ROWS_SHAPE}")
            outputs.append(hidden)
    _deallocate(attention_input)
    if attention_hidden is None:
        attention_hidden = _merge(batch, moves, outputs)
        _deallocate(*outputs)

    with fused_program.live_rows_hint(moe.rows):  # the tile's live rows (GR SFPU ops skip the padding)
        residual = layer.attention_gr.write_rows(attention_hidden, attention_gr_state)
    _deallocate(attention_hidden, residual_owner, attention_gr_state.injection)

    # the read also fills the MoE's hidden all-gather of its input rows (as the verify layer's: rekey_gathered)
    gather_rows = None if moe.moe_input is None else int(moe.moe_input.shape[2])
    with fused_program.live_rows_hint(moe.rows), fused_gr_read.gather_into(moe.moe, gather_rows):
        mlp_input, mlp_gr_state = layer.mlp_gr.read_rows(residual, flat_views=True)
    if moe.moe_input is None:
        moe_input = mlp_input
    else:
        landed = ttnn.slice(
            mlp_input, (0, 0, 0, 0), (1, 1, moe.rows, LOCAL_HIDDEN_SIZE), output_tensor=moe.moe_input
        )
        if landed is not None and _tensor_key(landed) != _tensor_key(moe.moe_input):
            raise RuntimeError("batch MoE input slice did not land in its persistent buffer")
        moe_input = moe.moe_input
        moe_input.update_tensor_topology(mlp_input.tensor_topology())
        fused_gr_read.rekey_gathered(mlp_input, moe_input)
    with layer.expert_streamer.layer(layer.layer_index, namespace=layer.namespace.value) as packed_experts:
        if not isinstance(packed_experts, tuple) or len(packed_experts) != 2:
            raise RuntimeError("BF4 streamer must yield exactly (packed_w0_w1, packed_w2)")
        mlp_result = moe.moe.forward(moe_input, packed_experts[0], packed_experts[1])
    _deallocate(mlp_input)
    moe_hidden = mlp_result.hidden_sharded
    if moe.moe_input is not None:
        moe_hidden = _pad_rows(moe_hidden, moe.rows, label="batch MoE output rows")
    if _shape(moe_hidden) != BLOCK_ROWS_SHAPE:
        raise RuntimeError(f"batch MoE output has shape {_shape(moe_hidden)}, expected {BLOCK_ROWS_SHAPE}")
    with fused_program.live_rows_hint(moe.rows):  # the tile's live rows (GR SFPU ops skip the padding)
        residual = layer.mlp_gr.write_rows(moe_hidden, mlp_gr_state)
    _deallocate(mlp_result.hidden_sharded, mlp_gr_state.residual, mlp_gr_state.injection)
    if _shape(residual) != RESIDUAL_ROWS_SHAPE:
        raise RuntimeError(f"batch layer output has shape {_shape(residual)}, expected {RESIDUAL_ROWS_SHAPE}")
    return residual


# --------------------------------------------------------------------------- the verify bodies


def _validate(model, batch: Qwen38TTNNMTPBatchState) -> None:
    if not isinstance(batch, Qwen38TTNNMTPBatchState) or batch._owner is not model._state_owner:
        raise ValueError("MTP batch state was not allocated by this model owner")
    if model.poisoned:
        raise RuntimeError("the text model is poisoned")


def _prologues(model, batch, paged_view, *, catch_up: bool, slots: bool = False) -> list[_LaneInputs]:
    lead = batch.lanes[0]
    if mtp_v2.verify_derive_pass(model, lead.verify, lead.state):  # DQ1: every lane's inputs from one program
        lanes = []
        for lane in batch.lanes:
            with paged_view(lane.view):
                lanes.append((lane.verify, lane.state, mtp_v2._chain_paged(model)))
        derived = mtp_v2.verify_derive_prologues(model, lanes, catch_up=catch_up, slots=slots)
        return [_LaneInputs(rope, qsa_verify, selectors, owned) for selectors, rope, qsa_verify, owned in derived]
    inputs = []
    for lane in batch.lanes:
        with paged_view(lane.view):
            selectors, rope, qsa_verify = _split_prologue(model, lane.verify, lane.state, catch_up=catch_up)
        inputs.append(_LaneInputs(rope, qsa_verify, selectors))
    return inputs


def _tail_prologues(model, batch, paged_view) -> list[_LaneInputs]:
    """The tail's lane inputs: each lane's head inputs from its split's prologue slot (D37 item 7a) when a head
    landed them, else its own derivation (as :func:`_prologues`)."""

    inputs = []
    for lane in batch.lanes:
        with paged_view(lane.view):
            selectors, rope, qsa_verify, owned = mtp_v2._tail_prologue(model, lane.verify, lane.state, catch_up=False)
        inputs.append(_LaneInputs(rope, qsa_verify, selectors, owned))
    return inputs


def _backbone(model, batch, inputs, paged_view, stage):
    """Embedding of every lane's token row (merged into the batch tile) and the 48 layers; returns the residual."""

    tiles = []
    for lane in batch.lanes:
        tiles.append(mtp_v2._embed_rows(model, lane.verify.token_row))
    residual = _merge(batch, batch.verify_moves, tiles)
    _deallocate(*tiles)
    stage("prologue")
    for layer_index in range(BACKBONE_LAYERS):
        residual = _forward_layer_batch(
            batch,
            model.layers[layer_index],
            residual,
            [(lane.state.layers[layer_index], lane.verify.layers[layer_index]) for lane in batch.lanes],
            batch.layers[layer_index],
            batch.verify_moves,
            inputs,
            paged_view=paged_view,
            ple_rows=[lane.verify.ple_rows for lane in batch.lanes] if layer_index == PLE_CHECKPOINT_LAYER else None,
            qsa_chunk_constants=[lane.verify.qsa_chunk_constants for lane in batch.lanes],
        )
        stage(f"layer-{layer_index}")
    return residual


def _lane_argmaxes(batch, lanes_row) -> list[Any]:
    return [
        _lane_lanes(batch, lanes_row, lane.index, batch.rows, lane.verify.accept_constants.sentinel_tail)
        for lane in batch.lanes
    ]


def _select_alignment_rows(batch, residual, accepts) -> None:
    """``alignment_u.residual <- residual[:, :, u*R + a_u]`` per lane (``mtp_v2.select_residual_row`` with the lane's
    row column)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    for lane, accept in zip(batch.lanes, accepts):
        onehot = ttnn.eq(lane.arange_col, accept.accepted_tile, dtype=ttnn.bfloat16, memory_config=dram)
        picked = ttnn.multiply(residual, onehot, memory_config=dram)
        _deallocate(onehot)
        row = ttnn.sum(picked, dim=2, keepdim=True, memory_config=dram)
        _deallocate(picked)
        if _shape(row) != MTP_RESIDUAL_SHAPE:
            raise RuntimeError(f"selected batch residual row has shape {_shape(row)}, expected {MTP_RESIDUAL_SHAPE}")
        _land(row, lane.verify.alignment.residual, label=f"lane {lane.index} alignment residual row")
        _deallocate(row)


def _forward_alignment_batch(
    model, batch, roots, accepts, tokens_row, inputs, paged_view, *, draft_samplers: Sequence[Any] | None = None
) -> list[Any]:
    """``mtp_v2._forward_alignment`` for every lane at once: the batch row ``tokens_row`` (FP32 ROW_MAJOR
    ``[1,1,1,32]``, lane u's R tokens at ``u*R ..``, the sentinel past ``B*R``) through the MTP layer on the batch
    tile; returns ``d_1'`` per lane and lands lane u's row ``a_u`` of the alignment residuals in its
    ``alignment.residual``. ``draft_samplers`` (D21, the split tail): each lane's ``d_1'`` is its sampler's draw 0
    from its row ``a_u``'s candidate row (``mtp_v2._sample_alignment_draft`` per lane; a greedy-policy lane's draw is
    a copy of its argmax)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    alignment = batch.lanes[0].verify.alignment
    shifted_tile = ttnn.to_layout(tokens_row, ttnn.TILE_LAYOUT, memory_config=dram)
    embedding_rows = model.model_io.embedding.embed_device_token_rows(shifted_tile)
    _deallocate(shifted_tile)
    mixed = alignment.input_mixer.rows(embedding_rows, roots, live_rows=batch.total_rows)
    _deallocate(embedding_rows)
    residual = _forward_layer_batch(
        batch,
        alignment.layer,
        mixed,
        [(lane.verify.alignment.generic_state, lane.verify.alignment.verify_state) for lane in batch.lanes],
        batch.alignment_moe,
        batch.verify_moves,
        inputs,
        paged_view=paged_view,
        ple_rows=None,
        qsa_chunk_constants=[lane.verify.qsa_chunk_constants for lane in batch.lanes],
    )
    if mtp_v2.tail_row_a_enabled() and (draft_samplers is None or batch.lanes[0].verify.split.greedy_from_row):
        # D37 item 7b: each lane's row a_u first (its alignment residual), then the B-row head on them
        _select_alignment_rows(batch, residual, accepts)
        _deallocate(residual)
        return _alignment_rows_a_head(model, batch, draft_samplers)
    hidden = alignment.final_mixer.rows(residual, flat_views=True)
    # D37 item 2 without 7b: the B*R-row head keeps its greedy chain (row a_u is read through the host-written q_index,
    # which a greedy-policy pass does not write; see mtp_v2._forward_alignment)
    retained: list[Any] | None = None if draft_samplers is None else []
    lanes_row = _resolve_rows(
        model,
        hidden,
        rows=batch.total_rows,
        sentinel_tail=batch.sentinel_tail,
        retain=retained,
        lm_head=mtp_v2.drafter_lm_head(model),
    )
    _deallocate(hidden)
    first_drafts = []
    for lane, accept, own in zip(batch.lanes, accepts, _lane_argmaxes(batch, lanes_row)):
        first_drafts.append(ttnn.gather(own, 3, accept.accepted_index, memory_config=dram))
        _deallocate(own)
    _deallocate(lanes_row)
    if draft_samplers is not None:
        (logits,) = retained
        first_drafts = _sample_alignment_drafts(model, batch, draft_samplers, logits, first_drafts)
    _select_alignment_rows(batch, residual, accepts)
    _deallocate(residual)
    return first_drafts


def _alignment_rows_a_head(model, batch, draft_samplers) -> list[Any]:
    """D37 item 7b: ``d_1'`` per lane from the lanes' landed alignment residuals (row u = lane u's row a_u): the B-row
    final mixer and LM head, then the rows greedy (lane u of its id row) or, with the draft samplers
    (greedy_from_row), each lane's draw 0 from its row of the B candidate rows, landed in its ``first_row``. Every op
    of the B*R-row head is row-independent, so each row's values are its row a_u's there."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    alignment = batch.lanes[0].verify.alignment
    lanes = batch.batch
    rows_in = ttnn.concat([lane.verify.alignment.residual for lane in batch.lanes], dim=2, memory_config=dram)
    rows_in.update_tensor_topology(alignment.residual.tensor_topology())
    hidden = alignment.final_mixer.rows(rows_in, flat_views=True)
    _deallocate(rows_in)
    if draft_samplers is None:
        lanes_row = _resolve_rows(
            model, hidden, rows=lanes, sentinel_tail=batch.draft_sentinel, lm_head=mtp_v2.drafter_lm_head(model)
        )
        _deallocate(hidden)
        first_drafts = [_lane(lanes_row, lane.index) for lane in batch.lanes]
        _deallocate(lanes_row)
        return first_drafts
    logits = mtp_v2.head_logits_rows(model, hidden, rows=lanes)
    _deallocate(hidden)
    candidates = mtp_v2.split_candidate_rows(
        mtp_v2.drafter_lm_head(model), logits, batch.lanes[0].verify.split, into=batch.draft_rows
    )
    mtp_v2.release_logits(logits)
    drawn = []
    for lane, sampler in zip(batch.lanes, draft_samplers):
        own = ttnn.slice(
            candidates, (0, 0, lane.index, 0), (1, 1, lane.index + 1, CANDIDATE_LANES_PER_ROW), memory_config=dram
        )
        _land(own, sampler.first_row, label=f"lane {lane.index} draft sampler first row")
        drawn.append(sampler.draw(own, None, 0))
        _deallocate(own)
    if not mtp_v2.same_buffer(candidates, batch.draft_rows):
        _deallocate(candidates)
    return drawn


def _sample_alignment_drafts(model, batch, draft_samplers, logits, greedy_lanes) -> list[Any]:
    """D21: the batch alignment rows' candidate rows (one ``sampling_candidates`` over ``B*R`` rows), then per lane
    its R rows, row ``a_u`` gathered (its sampler's ``q_index``) into its ``first_row`` and draw 0 beside its greedy
    ``d_1'``; returns the drawn lanes (the greedy lanes and the logits released)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    candidates = mtp_v2.split_candidate_rows(
        mtp_v2.drafter_lm_head(model), logits, batch.lanes[0].verify.split, into=batch.sampler_rows
    )
    mtp_v2.release_logits(logits)
    rows, width = batch.rows, CANDIDATE_LANES_PER_ROW
    drawn = []
    for lane, sampler, greedy_lane in zip(batch.lanes, draft_samplers, greedy_lanes):
        own = ttnn.slice(
            candidates, (0, 0, lane.index * rows, 0), (1, 1, (lane.index + 1) * rows, width), memory_config=dram
        )
        row = sampler.alignment_row(own)
        _deallocate(own)
        _land(row, sampler.first_row, label=f"lane {lane.index} draft sampler first row")
        greedy_tile = sampler.greedy_tile(greedy_lane)
        drawn.append(sampler.draw(row, greedy_tile, 0))
        _deallocate(row, greedy_tile, greedy_lane)
    if not mtp_v2.same_buffer(candidates, batch.sampler_rows):
        _deallocate(candidates)
    return drawn


def _shifted_tokens(batch, argmax_row):
    """The alignment tokens of the fused form: the batch argmax row's ``B*R`` lanes, then the sentinel."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    predicted = ttnn.slice(argmax_row, (0, 0, 0, 0), (1, 1, 1, batch.total_rows), memory_config=dram)
    if batch.sentinel_tail is None:
        return predicted
    shifted = ttnn.concat([predicted, batch.sentinel_tail], dim=3, memory_config=dram)
    _deallocate(predicted)
    return shifted


def _advance(lane, accept) -> None:
    """``accepted`` into the lane's persistent buffer and ``P <- P + a + 1`` (the B=1 epilogue)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    _land(accept.accepted_tile, lane.verify.accepted, label=f"lane {lane.index} accept count")
    scalar = lane.state.position.scalar
    key = _tensor_key(scalar)
    advanced = ttnn.add(scalar, accept.accepted_index, memory_config=dram)
    advanced_next = ttnn.add(advanced, 1, memory_config=dram)
    copied = ttnn.copy(advanced_next, scalar)
    if _tensor_key(scalar) != key or (copied is not None and _tensor_key(copied) != key):
        raise RuntimeError(f"lane {lane.index} position advance did not write the resident scalar in place")
    _deallocate(advanced, advanced_next)


@dataclass
class Qwen38TTNNBatchVerifyOutput:
    """The batch verify's per-lane readback rows (B=1 layout, ``mtp_v2.Qwen38TTNNVerifyOutput`` each)."""

    lanes: tuple[Qwen38TTNNVerifyOutput, ...]
    active: bool = True

    def release_tensors(self) -> None:
        for output in self.lanes:
            if output.active:
                output.release_tensors()
        self.active = False


def forward_verify_batch(
    model, batch: Qwen38TTNNMTPBatchState, *, paged_view, observer: Callable[[str], Any] | None = None
) -> Qwen38TTNNBatchVerifyOutput:
    """The fused greedy verify of every lane (the commit form's ``forward_verify(catch_up=False)``)."""

    _validate(model, batch)
    dram = ttnn.DRAM_MEMORY_CONFIG

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_batch:{name}")

    try:
        inputs = _prologues(model, batch, paged_view, catch_up=False)
        residual = _backbone(model, batch, inputs, paged_view, stage)
        hidden = model.final_mixer.rows(residual, flat_views=True)
        argmax_row = _resolve_rows(model, hidden, rows=batch.total_rows, sentinel_tail=batch.sentinel_tail)
        _deallocate(hidden)
        stage("head")
        argmaxes = _lane_argmaxes(batch, argmax_row)
        accepts = [
            accept_rows(own, lane.verify.draft_lanes, lane.verify.accept_constants)
            for lane, own in zip(batch.lanes, argmaxes)
        ]
        stage("accept")
        shifted = _shifted_tokens(batch, argmax_row)
        first_drafts = _forward_alignment_batch(model, batch, residual, accepts, shifted, inputs, paged_view)
        _deallocate(shifted, argmax_row, residual)
        stage("alignment")
        outputs = []
        for lane, accept, own, first_draft in zip(batch.lanes, accepts, argmaxes, first_drafts):
            readback = ttnn.concat(
                [accept.accepted_lane, accept.next_token, first_draft, own], dim=3, memory_config=dram
            )
            if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
                raise RuntimeError(f"lane readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}")
            _deallocate(first_draft, own)
            _advance(lane, accept)
            accept.deallocate()
            outputs.append(Qwen38TTNNVerifyOutput(readback))
        for lane_inputs in inputs:
            lane_inputs.deallocate()
        stage("epilogue")
        return Qwen38TTNNBatchVerifyOutput(tuple(outputs))
    except BaseException as error:
        model._mark_poisoned("forward_verify_batch", 0, error)


@dataclass
class Qwen38TTNNBatchHeadOutput:
    """The batch head's retained tensors: ``readback`` FP32 ROW_MAJOR ``[1,1,1,B*head_readback_width(R)]`` (lane u's
    B=1 head row at ``u*W``), ``roots`` the batch layer-47 residual rows, ``logits`` the ``B*R`` rows' sharded
    logits (lane u's at rows ``u*R ..``)."""

    readback: Any
    roots: Any
    logits: Any
    active: bool = True

    def release_tensors(self) -> None:
        _deallocate(self.readback, self.roots, self.logits.tensor)
        self.active = False


def forward_verify_head_batch(
    model,
    batch: Qwen38TTNNMTPBatchState,
    *,
    paged_view,
    observer: Callable[[str], Any] | None = None,
    roots_into: Any = None,
) -> Qwen38TTNNBatchHeadOutput:
    """``mtp_v2.forward_verify_head(catch_up=False)`` for every lane: the 48 layers, the argmaxes, each lane's
    accept and candidate rows, one readback row of every lane's B=1 head row."""

    _validate(model, batch)
    if batch.candidates is None:
        raise ValueError("the batch split verify needs the batch state's candidate rows (sampled)")
    dram = ttnn.DRAM_MEMORY_CONFIG

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_head_batch:{name}")

    try:
        for lane in batch.lanes:  # D37 item 7a: the tail's inputs, before the layers
            with paged_view(lane.view):  # an eager head (the warm) allocates the slot: the copies compile there
                mtp_v2.fill_prologue_slot(model, lane.verify, lane.state)
        inputs = _prologues(model, batch, paged_view, catch_up=False, slots=True)  # DQ1: into the slots
        for lane, lane_inputs in zip(batch.lanes, inputs):
            if lane_inputs.owned:
                mtp_v2._land_head_prologue(lane.verify, lane_inputs.rope, lane_inputs.qsa_verify)
        residual = _backbone(model, batch, inputs, paged_view, stage)
        hidden = model.final_mixer.rows(residual, flat_views=True)
        retained: list[Any] = []
        argmax_row = _resolve_rows(
            model, hidden, rows=batch.total_rows, sentinel_tail=batch.sentinel_tail, retain=retained
        )
        _deallocate(hidden)
        (logits,) = retained
        stage("head")
        candidates = mtp_v2.split_candidate_rows(
            model.model_io.lm_head, logits, batch.lanes[0].verify.split, into=batch.candidates
        )
        rows, width = batch.rows, CANDIDATE_LANES_PER_ROW
        pieces = []
        for lane, own in zip(batch.lanes, _lane_argmaxes(batch, argmax_row)):
            accept = accept_rows(own, lane.verify.draft_lanes, lane.verify.accept_constants)
            lane_candidates = ttnn.slice(
                candidates, (0, 0, lane.index * rows, 0), (1, 1, (lane.index + 1) * rows, width), memory_config=dram
            )
            flat = ttnn.reshape(lane_candidates, (1, 1, 1, rows * width))
            pieces.append((accept, own, flat, lane_candidates))
        stage("accept")
        row = ttnn.concat(
            [part for accept, own, flat, _ in pieces for part in (accept.accepted_lane, accept.next_token, own, flat)],
            dim=3,
            memory_config=dram,
        )
        width_total = batch.batch * head_readback_width(rows)
        if _shape(row) != (1, 1, 1, width_total) or row.dtype != ttnn.float32:
            raise RuntimeError(f"batch head readback must be FP32 [1,1,1,{width_total}], got {tensor_metadata(row)}")
        for accept, own, flat, lane_candidates in pieces:
            _deallocate(own)
            if not mtp_v2.same_buffer(flat, lane_candidates):
                _deallocate(lane_candidates)
            _deallocate(flat)
            accept.deallocate()
        if not mtp_v2.same_buffer(candidates, batch.candidates):
            _deallocate(candidates)
        _deallocate(argmax_row)
        for lane_inputs in inputs:
            lane_inputs.deallocate()
        if roots_into is not None:  # D15: the roots in a buffer allocated before any capture
            residual = mtp_v2.land_roots(residual, roots_into)
        stage("epilogue")
        return Qwen38TTNNBatchHeadOutput(row, residual, logits)
    except BaseException as error:
        model._mark_poisoned("forward_verify_head_batch", 0, error)


def forward_verify_tail_batch(
    model,
    batch: Qwen38TTNNMTPBatchState,
    head: Qwen38TTNNBatchHeadOutput,
    *,
    paged_view,
    observer: Callable[[str], Any] | None = None,
    draft_samplers: Sequence[Any] | None = None,
) -> Qwen38TTNNBatchVerifyOutput:
    """``mtp_v2.forward_verify_tail(catch_up=False)`` for every lane on its host-written decision (the split
    buffers of its verify state): the alignment rows on the head's roots, each lane's readback row and advance.
    ``draft_samplers`` (D21, ``batch.draft_samplers``): each lane's ``d_1'`` is its sampler's draw."""

    _validate(model, batch)
    _check_samplers(batch, draft_samplers)
    if not isinstance(head, Qwen38TTNNBatchHeadOutput) or not head.active:
        raise ValueError("the batch verify tail needs the live batch head output whose roots it reads")
    dram = ttnn.DRAM_MEMORY_CONFIG

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"verify_tail_batch:{name}")

    try:
        inputs = _tail_prologues(model, batch, paged_view)
        accepts, accepted_lanes, token_parts = [], [], []
        for lane in batch.lanes:
            split = lane.verify.split
            accepted_lane = ttnn.to_layout(split.accept_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
            accepted_lanes.append(accepted_lane)
            accepts.append(Qwen38TTNNAcceptResult(split.accept_tile, accepted_lane, split.accept_index, split.next_token))
            token_parts.append(
                ttnn.slice(split.alignment_tokens, (0, 0, 0, 0), (1, 1, 1, batch.rows), memory_config=dram)
            )
        if batch.sentinel_tail is not None:
            token_parts.append(batch.sentinel_tail)
        tokens_row = ttnn.concat(token_parts, dim=3, memory_config=dram)
        _deallocate(*token_parts[: batch.batch])
        stage("prologue")
        first_drafts = _forward_alignment_batch(
            model, batch, head.roots, accepts, tokens_row, inputs, paged_view, draft_samplers=draft_samplers
        )
        _deallocate(tokens_row)
        stage("alignment")
        outputs = []
        for lane, accept, first_draft in zip(batch.lanes, accepts, first_drafts):
            readback = ttnn.concat(
                [accept.accepted_lane, accept.next_token, first_draft, lane.verify.split.alignment_tokens],
                dim=3,
                memory_config=dram,
            )
            if _shape(readback) != (1, 1, 1, READBACK_WIDTH) or readback.dtype != ttnn.float32:
                raise RuntimeError(f"lane readback must be FP32 [1,1,1,{READBACK_WIDTH}], got {tensor_metadata(readback)}")
            _deallocate(first_draft)
            _advance(lane, accept)
            outputs.append(Qwen38TTNNVerifyOutput(readback))
        _deallocate(*accepted_lanes)  # the host-written scalars stay
        for lane_inputs in inputs:
            lane_inputs.deallocate()
        stage("epilogue")
        return Qwen38TTNNBatchVerifyOutput(tuple(outputs))
    except BaseException as error:
        model._mark_poisoned("forward_verify_tail_batch", 0, error)


def spec_accept_batch_ready(batch: Qwen38TTNNMTPBatchState) -> bool:
    """D26: every lane's split carries the device accept's control row (QWEN38_MTP_SPEC_DEVICE_ACCEPT on) and its draft
    sampler is the batch's."""

    return (
        batch.sampled
        and batch.draft_samplers is not None
        and all(mtp_v2.spec_accept_ready(lane.verify) for lane in batch.lanes)
    )


def lane_q_source_b(batch: Qwen38TTNNMTPBatchState, u: int) -> dict[str, Any]:
    """D26: lane u's q source B, its segment of the batch wide row (where a batch pass lands its next drafts' q rows),
    as ``capture_spec_accept`` / ``spec_accept_lane`` keywords; empty when the batch draws no sampled drafts."""

    if batch.wide_row is None:
        return {}
    return dict(q_b=batch.wide_row, q_b_offset=u * batch.wide_width + PASS_ROW_WIDTH)


def warm_lane_spec_accept(model, batch: Qwen38TTNNMTPBatchState) -> list[bool]:
    """D26: compile every lane's own (B=1) accept program in its batch-bound form (q source B = the lane's segment of
    the batch wide row, :func:`lane_q_source_b`; one program variant per lane, compile-time offsets) before the
    captures, which may not miss. Mode 0 on a zero head row of the head readback's spec: True per lane when the copy
    is the zero head's verdict (0 accepted, token 0). Writes only the lane's split decision buffers (scratch here)."""

    width = head_readback_width(batch.rows)
    readback = mtp_v2._upload_replicated(
        model.mesh_device, model.mesh_contract, torch.zeros((1, 1, 1, width)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT,
        label="lane spec accept warm head row",
    )  # fmt: skip
    copies = []
    try:
        head = mtp_v2.Qwen38TTNNVerifyHeadOutput(readback, None, None)
        for u, lane in enumerate(batch.lanes):
            mtp_v2.write_spec_control(model, lane.verify, mtp_v2.GREEDY_SPEC_PLAN)
            mtp_v2.forward_spec_accept(lane.verify, head, **lane_q_source_b(batch, u))
            ttnn.synchronize_device(model.mesh_device)
            spec = mtp_v2.read_spec_statistics(lane.verify)
            copies.append((spec.mode, spec.accepted, spec.token) == (0, 0, 0))
    finally:
        ttnn.deallocate(readback)
    return copies


def forward_spec_accept_batch(batch: Qwen38TTNNMTPBatchState, head: Qwen38TTNNBatchHeadOutput):
    """D26: the accept program of every lane (lane u on core ``(u, 0)`` of one program) between the batch split head
    and tail: lane u reads its B=1 head row at ``u * head_readback_width(R)`` of the batch head row, q source A its own
    wide row (its last draft was a B=1 pass), q source B its segment of the batch wide row (a batch pass)."""

    if not spec_accept_batch_ready(batch):
        raise ValueError("the batch device accept needs every lane's control row and the batch draft samplers")
    if not isinstance(head, Qwen38TTNNBatchHeadOutput) or not head.active:
        raise ValueError("the batch device accept reads the live batch head row")
    width = head_readback_width(batch.rows)
    lanes = [
        mtp_v2.spec_accept_lane(lane.verify, head.readback, head_offset=u * width, **lane_q_source_b(batch, u))
        for u, lane in enumerate(batch.lanes)
    ]
    return spec_accept_module.mtp_spec_accept(lanes, rows=batch.rows, lanes=mtp_v2.SPEC_LANES)


def _check_samplers(batch, draft_samplers) -> None:
    if draft_samplers is None:
        return
    if batch.draft_samplers is None or tuple(draft_samplers) != batch.draft_samplers:
        raise ValueError("D21: the batch bodies draw only with the batch state's own lane draft samplers")


def forward_commit_batch(model, batch: Qwen38TTNNMTPBatchState, *, paged_view) -> None:
    """Every lane's B=1 commit body (``mtp_v2.forward_commit``) in one body."""

    _validate(model, batch)
    # dg11: every lane's GDN commits as one program per layer where it serves (else each lane's own, below)
    gdn_committed = mtp_v2.commit_gdn_lanes(model, [(lane.verify, lane.state) for lane in batch.lanes])
    for lane in batch.lanes:
        with paged_view(lane.view):
            mtp_v2.forward_commit(model, lane.verify, lane.state, gdn_committed=gdn_committed)


# --------------------------------------------------------------------------- the draft


def forward_draft_batch(
    model,
    batch: Qwen38TTNNMTPBatchState,
    verify_output: Qwen38TTNNBatchVerifyOutput,
    *,
    paged_view,
    observer: Callable[[str], Any] | None = None,
    draft_samplers: Sequence[Any] | None = None,
) -> None:
    """``mtp_v2.forward_draft`` for every lane: per draft row the lanes' rows (row u = lane u) through one MTP-layer
    pass (the QSA rows per lane on its own state and position, the mixers, the MoE and the LM head on the batch
    rows); then each lane's next verify inputs and pass row (B=1 layout, landed in the lane's buffers) and the batch
    pass row. ``draft_samplers`` (D21, after the sampled split tail): each lane's ``d_{i+1}`` is its sampler's draw i
    from its row of the batch candidate rows (a greedy-policy lane's draw copies its argmax), and the batch wide row
    ``[lane 0 pass row, its first row, its draw rows | lane 1 ...]`` lands beside the batch pass row."""

    def stage(name: str) -> None:
        if observer is not None:
            observer(f"draft_batch:{name}")

    _validate(model, batch)
    _check_samplers(batch, draft_samplers)
    if not isinstance(verify_output, Qwen38TTNNBatchVerifyOutput) or not verify_output.active:
        raise ValueError("the batch draft needs the live batch verify output whose readback rows it reads")
    dram = ttnn.DRAM_MEMORY_CONFIG
    lanes = batch.lanes
    alignment = lanes[0].verify.alignment
    qsa = alignment.layer.attention
    moves = batch.draft_moves
    processed_rows = 0
    draw_rows: list[list[Any]] = [[] for _ in lanes]
    try:
        for lane in lanes:
            with paged_view(lane.view):
                mtp_v2.forward_draft_history(model, lane.verify, lane.draft)
        next_tokens = [
            _lane(output.readback, READBACK_FIXED_LANES.index("next_token")) for output in verify_output.lanes
        ]
        drafts = [[_lane(output.readback, READBACK_FIXED_LANES.index("first_draft"))] for output in verify_output.lanes]
        # The lanes' alignment rows (each lane's verify landed row a_u in its alignment.residual) into rows 0 .. B-1.
        views = [_pad_rows(lane.verify.alignment.residual, 1, label="batch draft alignment row") for lane in lanes]
        residual = _merge(batch, moves, views)  # the pads are views of the persistent rows: never freed
        hoisted = None  # D44: every lane's rows' position inputs from one program up front
        if mtp_v2.draft_derive_pass(model, lanes[0].verify, lanes[0].draft):
            hoisted = mtp_v2.draft_derive_rows(model, [(lane.state, lane.draft) for lane in lanes], batch.drafts - 1)
        stage("history")
        for row in range(batch.drafts - 1):
            inputs: list[_LaneInputs] = []
            positions = []
            for index, lane in enumerate(lanes):
                with paged_view(lane.view):
                    if row:
                        qsa.commit_verify(lane.draft.qsa_state, lane.draft.advance_selectors)
                    if hoisted is not None:  # D44: this lane's row from the pass's one derive program
                        position, rope, qsa_inputs = hoisted[index][row]
                    else:
                        position, rope, qsa_inputs = mtp_v2.draft_row_inputs_chain(
                            model, lane.state, lane.draft, lane.verify.qsa_chunk_constants, row
                        )
                inputs.append(_LaneInputs(rope, qsa_inputs))
                positions.append(position)
            stage(f"row-{row}:inputs")
            tokens_row = ttnn.concat([lane_drafts[-1] for lane_drafts in drafts] + [batch.draft_sentinel], dim=3,
                                     memory_config=dram)  # fmt: skip
            token_tile = ttnn.to_layout(tokens_row, ttnn.TILE_LAYOUT, memory_config=dram)
            _deallocate(tokens_row)
            embedding_rows = model.model_io.embedding.embed_device_token_rows(token_tile)
            _deallocate(token_tile)
            mixed = alignment.input_mixer.rows(embedding_rows, residual, live_rows=len(lanes))
            _deallocate(embedding_rows, residual)
            stage(f"row-{row}:embed-mixer")
            residual = _forward_layer_batch(
                batch,
                alignment.layer,
                mixed,
                [(lane.verify.alignment.generic_state, lane.draft.layer_state) for lane in lanes],
                batch.draft_moe,
                moves,
                inputs,
                paged_view=paged_view,
                ple_rows=None,
                qsa_chunk_constants=[lane.verify.qsa_chunk_constants for lane in lanes],
            )
            stage(f"row-{row}:layer")
            hidden = alignment.final_mixer.rows(residual, flat_views=True)
            from_row = draft_samplers is not None and lanes[0].verify.split.greedy_from_row
            retained: list[Any] | None = None if draft_samplers is None else []
            if from_row:  # D37 item 2: no greedy chain; each draw takes the greedy id from its candidate row
                retained.append(mtp_v2.head_logits_rows(model, hidden, rows=batch.batch))
                resolved = None
            else:
                resolved = _resolve_rows(
                    model,
                    hidden,
                    rows=batch.batch,
                    sentinel_tail=batch.draft_sentinel,
                    retain=retained,
                    lm_head=mtp_v2.drafter_lm_head(model),
                )
            _deallocate(hidden)
            if draft_samplers is None:
                for lane_drafts, lane in zip(drafts, lanes):
                    lane_drafts.append(_lane(resolved, lane.index))
            else:
                (logits,) = retained
                candidates = mtp_v2.split_candidate_rows(
                    mtp_v2.drafter_lm_head(model), logits, lanes[0].verify.split, into=batch.draft_rows
                )
                mtp_v2.release_logits(logits)
                width = CANDIDATE_LANES_PER_ROW
                for lane_drafts, lane, sampler, lane_rows in zip(drafts, lanes, draft_samplers, draw_rows):
                    own = ttnn.slice(candidates, (0, 0, lane.index, 0), (1, 1, lane.index + 1, width), memory_config=dram)
                    if from_row:
                        lane_drafts.append(sampler.draw(own, None, row + 1))
                        lane_rows.append(own)
                        continue
                    greedy_lane = _lane(resolved, lane.index)
                    greedy_tile = sampler.greedy_tile(greedy_lane)
                    lane_drafts.append(sampler.draw(own, greedy_tile, row + 1))
                    lane_rows.append(own)
                    _deallocate(greedy_lane, greedy_tile)
                if not mtp_v2.same_buffer(candidates, batch.draft_rows):
                    _deallocate(candidates)
            _deallocate(*(() if resolved is None else (resolved,)), *positions)
            for lane_inputs in inputs:
                lane_inputs.deallocate()
            processed_rows += 1
            stage(f"row-{row}:head")
        _deallocate(residual)
        pass_rows = []
        for lane, output, next_token, lane_drafts in zip(lanes, verify_output.lanes, next_tokens, drafts):
            constants = lane.verify.accept_constants
            token_lanes = ttnn.concat([next_token, *lane_drafts, constants.sentinel_tail], dim=3, memory_config=dram)
            draft_lanes = ttnn.concat(
                [*lane_drafts, constants.sentinel_tail, constants.sentinel_lane], dim=3, memory_config=dram
            )
            pass_row = ttnn.concat([output.readback, token_lanes], dim=3, memory_config=dram)
            for name, tensor, shape in (
                ("assembled verify token lanes", token_lanes, TOKEN_ROW_SHAPE),
                ("assembled draft lanes", draft_lanes, TOKEN_ROW_SHAPE),
                ("assembled pass row", pass_row, (1, 1, 1, PASS_ROW_WIDTH)),
            ):
                if _shape(tensor) != shape or tensor.dtype != ttnn.float32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
                    raise RuntimeError(f"lane {lane.index} {name} must be FP32 ROW_MAJOR {shape}, got {tensor_metadata(tensor)}")
            _land(pass_row, lane.draft.pass_row, label=f"lane {lane.index} assembled pass row")
            token_tile = ttnn.to_layout(token_lanes, ttnn.TILE_LAYOUT, memory_config=dram)
            model.model_io.embedding.validate_token_row(token_tile, label="assembled verify token row")
            _land(token_tile, lane.verify.token_row, label=f"lane {lane.index} assembled verify token row")
            _land(draft_lanes, lane.verify.draft_lanes, label=f"lane {lane.index} assembled draft lanes")
            _deallocate(token_lanes, token_tile, draft_lanes, next_token, *lane_drafts)
            pass_rows.append(pass_row)
        batch_row = ttnn.concat(pass_rows, dim=3, memory_config=dram)
        _land(batch_row, batch.pass_row, label="batch pass row")
        _deallocate(batch_row)
        if draft_samplers is not None:
            parts = [
                part
                for pass_row, sampler, lane_rows in zip(pass_rows, draft_samplers, draw_rows)
                for part in (pass_row, sampler.first_row, *lane_rows)
            ]
            wide = ttnn.concat(parts, dim=3, memory_config=dram)
            _land(wide, batch.wide_row, label="batch wide row")
            _deallocate(wide)
            for lane_rows in draw_rows:
                _deallocate(*lane_rows)
        _deallocate(*pass_rows)
        stage("assemble")
    except BaseException as error:
        model._mark_poisoned("forward_draft_batch", processed_rows, error)


# --------------------------------------------------------------------------- the eager warm


def _pass_summary(readback, lane_tokens, rows: int) -> list[Any]:
    """One lane's pass row as the warm compares it: accept count, next token, first draft, the ``rows`` argmaxes and
    the token lanes."""

    return [readback.accepted, readback.next_token, readback.first_draft, list(readback.argmaxes[:rows]), list(lane_tokens)]


def head_reference_equal(own, reference) -> bool:
    """Two verify head readbacks bitwise equal (accept count, next token, argmaxes, the candidate rows' bits)."""

    return (
        own.accepted == reference.accepted
        and own.next_token == reference.next_token
        and tuple(own.argmaxes) == tuple(reference.argmaxes)
        and bool(torch.equal(own.candidate_rows.view(torch.int32), reference.candidate_rows.view(torch.int32)))
    )


def b1_references(
    model, lanes: Sequence[Any], *, rows: int, sampled: bool, paged_view, restart: Callable[[], None]
) -> tuple[list[list[Any]], list[Any]]:
    """The warm's B=1 references of ``lanes`` (batch lanes: ``state``, ``verify``, ``draft``, ``view``), lane by
    lane: after ``restart()`` (the lanes' positions and verify inputs) the B=1 fused verify + draft, whose pass row is
    the reference, and (``sampled``) after another ``restart()`` the B=1 verify head. Returns the pass row summaries
    and the head readbacks (empty unless ``sampled``)."""

    mesh = model.mesh_device
    references, head_references = [], []
    for lane in lanes:
        restart()
        with paged_view(lane.view):
            output = mtp_v2.forward_verify(model, lane.verify, lane.state, catch_up=False)
            mtp_v2.forward_draft(model, lane.verify, lane.draft, lane.state, output)
        ttnn.synchronize_device(mesh)
        references.append(_pass_summary(*mtp_v2.read_pass_row(lane.verify, lane.draft), rows))
        output.release_tensors()
        if sampled:
            restart()
            with paged_view(lane.view):
                head = mtp_v2.forward_verify_head(model, lane.verify, lane.state, catch_up=False)
            ttnn.synchronize_device(mesh)
            head_references.append(mtp_v2.read_verify_head(head, rows=rows))
            head.release_tensors()
    return references, head_references


def restart_lane(model, lane, *, position: int = 0, tokens: Sequence[int] | None = None) -> None:
    """One lane's warm restart: its position back to ``position`` (no rotary shift) and the warm's verify tokens."""

    lane.state.position.reset(int(position), 0)
    mtp_v2.write_verify_inputs(model, lane.verify, list(WARM_TOKENS[: lane.verify.rows] if tokens is None else tokens))


def warm_batch(
    model,
    batch: Qwen38TTNNMTPBatchState,
    *,
    paged_view,
    sampling: Any = None,
    references: tuple[Sequence[Any], Sequence[Any]] | None = None,
) -> dict[str, Any]:
    """Every batch body eagerly once (program-cache misses allowed: the captures that follow may not miss), checked
    against the lanes' B=1 forms on the same states: per lane the B=1 fused verify + draft (its pass row is the
    reference), then the batch fused verify + draft (each lane's pass row must equal its reference), (sampled) the
    batch split head (each lane's head row against its B=1 head row, its candidate rows against the eager full
    logits rows of its block), the greedy decisions, the tail and the draft (pass rows again equal to the references),
    and last the batch commit (scratch: nothing reads it). The lanes are imported states at P 0, each pass restarts
    from there; their states are scratch afterwards (every admission imports). Returns the comparison report;
    ``report["equal"]`` is False on any mismatch (the caller decides whether that is fatal).

    ``references`` (SU3): the lanes' B=1 references (:func:`b1_references`' pair, in the batch's lane order) computed
    earlier on the very state the lanes hold now (the subset families' canonical lane state); the B=1 passes are then
    not rerun here, every batch pass is still compared against them."""

    rows = batch.rows
    tokens = list(WARM_TOKENS[:rows])
    report: dict[str, Any] = {"equal": True}
    mesh = model.mesh_device
    positions = [int(lane.state.position.read()) for lane in batch.lanes]

    def restart() -> None:
        for lane, position in zip(batch.lanes, positions):
            lane.state.position.reset(position, 0)
            mtp_v2.write_verify_inputs(model, lane.verify, tokens)

    def summary(readback, lane_tokens) -> list[Any]:
        return _pass_summary(readback, lane_tokens, rows)

    # the B=1 references
    if references is None:
        references, head_references = b1_references(
            model, batch.lanes, rows=rows, sampled=batch.sampled, paged_view=paged_view, restart=restart
        )
    else:
        references, head_references = list(references[0]), list(references[1])
        if len(references) != len(batch.lanes) or len(head_references) != (len(batch.lanes) if batch.sampled else 0):
            raise Qwen38MTPBatchError(
                f"{len(references)} pass references and {len(head_references)} head references for "
                f"{len(batch.lanes)} lanes (sampled {batch.sampled})"
            )
        report["b1_reused"] = True
    report["b1"] = references

    restart()
    output = forward_verify_batch(model, batch, paged_view=paged_view)
    forward_draft_batch(model, batch, output, paged_view=paged_view)
    ttnn.synchronize_device(mesh)
    fused = [summary(*row) for row in read_batch_pass_rows(batch)]
    output.release_tensors()
    report["fused"] = fused
    report["fused_equal"] = [own == reference for own, reference in zip(fused, references)]
    report["equal"] &= all(report["fused_equal"])
    if batch.sampled:
        restart()
        head = forward_verify_head_batch(model, batch, paged_view=paged_view)
        ttnn.synchronize_device(mesh)
        heads = read_batch_head(head, batch)
        head_equal = [head_reference_equal(lane_head, reference) for lane_head, reference in zip(heads, head_references)]
        report["head_equal"] = head_equal
        report["equal"] &= all(head_equal)
        if sampling is not None:
            full = sampling.read_full_logits_rows(head.logits)  # the fallback gather of the batch rows compiles here
            report["full_nonfinite_rows"] = [int((~torch.isfinite(row)).sum()) for row in full[: batch.total_rows]]
        for lane, lane_head in zip(batch.lanes, heads):
            mtp_v2.write_verify_decision(model, lane.verify, mtp_v2.decide_greedy(tokens, lane_head))
        if spec_accept_batch_ready(batch):
            # D26: the batch accept program compiles here; its greedy copies must be the host verdicts just written
            for lane in batch.lanes:
                mtp_v2.write_spec_control(model, lane.verify, mtp_v2.GREEDY_SPEC_PLAN)
            forward_spec_accept_batch(batch, head)
            ttnn.synchronize_device(mesh)
            spec_equal = []
            for lane, lane_head in zip(batch.lanes, heads):
                spec = mtp_v2.read_spec_statistics(lane.verify)
                greedy = mtp_v2.decide_greedy(tokens, lane_head)
                spec_equal.append((spec.mode, spec.accepted, spec.token) == (0, greedy.accepted, greedy.next_token))
            report["spec_equal"] = spec_equal
            report["equal"] &= all(spec_equal)
        samplers = batch.draft_samplers
        split = forward_verify_tail_batch(model, batch, head, paged_view=paged_view, draft_samplers=samplers)
        forward_draft_batch(model, batch, split, paged_view=paged_view, draft_samplers=samplers)
        ttnn.synchronize_device(mesh)
        split_rows = [summary(*row) for row in read_batch_pass_rows(batch)]
        if samplers is not None:  # D21: the wide row's pass rows are the pass row's (greedy policy: the argmaxes)
            wide = [summary(*row[:2]) for row in read_batch_pass_rows_sampled(batch)]
            report["wide_equal"] = [own == reference for own, reference in zip(wide, split_rows)]
            report["equal"] &= all(report["wide_equal"])
        split.release_tensors()
        head.release_tensors()
        report["split"] = split_rows
        report["split_equal"] = [own == reference for own, reference in zip(split_rows, references)]
        report["equal"] &= all(report["split_equal"])
        if mtp_v2.sampled_head_twins_wanted(model, samplers, batch.lanes[0].verify.split):
            # D39: the sampled-draft twins' programs (the drafter-only head's B-row forms) without a model pass, so the
            # expert cache's state at serve start stays the verify head's (D37's lesson)
            report["sampled_head"] = warm_batch_sampled_head_programs(model, batch)
    forward_commit_batch(model, batch, paged_view=paged_view)
    ttnn.synchronize_device(mesh)
    if spec_accept_batch_ready(batch):
        # D26, last (after the tail and the commit read the decisions): it overwrites every lane's split decision
        # buffers, scratch from here (every admission imports, every pass writes them)
        report["spec_lane_copy"] = warm_lane_spec_accept(model, batch)
        report["equal"] &= all(report["spec_lane_copy"])
    for lane, position in zip(batch.lanes, positions):
        lane.state.position.reset(position, 0)
    return report


def warm_batch_sampled_head_programs(model, batch) -> bool:
    """D39: compile the batch sampled-draft twins' programs on the drafter-only head without a model pass: the B-row
    final mixer on the lanes' alignment residuals, the head on the B rows (:func:`mtp_v2.head_logits_rows`, the form
    the row-a heads and every draft step read) and the candidate-row scan into ``batch.draft_rows``. No MoE layer
    runs: the expert cache, the KV pages and the positions are untouched. Returns whether it ran."""

    split = batch.lanes[0].verify.split
    if not mtp_v2.sampled_head_twins_wanted(model, batch.draft_samplers, split):
        return False
    dram = ttnn.DRAM_MEMORY_CONFIG
    alignment = batch.lanes[0].verify.alignment
    with mtp_v2.sampled_draft_head(model):
        rows_in = ttnn.concat([lane.verify.alignment.residual for lane in batch.lanes], dim=2, memory_config=dram)
        rows_in.update_tensor_topology(alignment.residual.tensor_topology())
        hidden = alignment.final_mixer.rows(rows_in, flat_views=True)
        _deallocate(rows_in)
        logits = mtp_v2.head_logits_rows(model, hidden, rows=batch.batch)
        _deallocate(hidden)
        candidates = mtp_v2.split_candidate_rows(mtp_v2.drafter_lm_head(model), logits, split, into=batch.draft_rows)
        mtp_v2.release_logits(logits)
        if not mtp_v2.same_buffer(candidates, batch.draft_rows):
            _deallocate(candidates)
    return True


# --------------------------------------------------------------------------- captures


def _capture(model, body: Callable[[], Any], *, guard, cq_id: int, recorder: Any, label: str):
    with corruptible_allocation_scope(model.mesh_device):

        def _body():
            with guard(label):
                return body()

        return mtp_v2._capture_trace(model.mesh_device, cq_id, _body, recorder=recorder, label=label)


@dataclass
class Qwen38TTNNMTPBatchTraces:
    """The batch's captured bodies (segmented on the hybrid chain): the commit, the fused verify and its draft, and
    (sampled) the split head / tail and its draft."""

    commit: Any
    verify: Any
    draft: Any
    verify_output: Qwen38TTNNBatchVerifyOutput
    verify_head: Any = None
    verify_tail: Any = None
    split_draft: Any = None
    head_output: Qwen38TTNNBatchHeadOutput | None = None
    split_output: Qwen38TTNNBatchVerifyOutput | None = None
    verify_accept: Any = None  # D26: the batch device accept program (QWEN38_MTP_SPEC_DEVICE_ACCEPT on)
    # D39: the split tail's and draft's sampled-draft twins on the drafter-only LM head (``mtp_v2.sampled_draft_head``)
    # and the twin tail's output (the twin draft's input); a batch pass replays them when every live lane's next drafts
    # are sampled draws (``tail_and_draft``)
    verify_tail_sampled_head: Any = None
    split_draft_sampled_head: Any = None
    split_output_sampled_head: Qwen38TTNNBatchVerifyOutput | None = None

    @property
    def sampled_head(self) -> bool:
        return self.split_draft_sampled_head is not None

    def tail_and_draft(self, sampled_draws: bool) -> tuple[Any, Any, bool]:
        """D39: the split tail and draft of a batch pass: the sampled-draft twins when ``sampled_draws`` (every live
        lane's next drafts are sampled draws) and they were captured, else the verify head's; and whether the twins
        were chosen."""

        if sampled_draws and self.sampled_head:
            return self.verify_tail_sampled_head, self.split_draft_sampled_head, True
        return self.verify_tail, self.split_draft, False

    def handles(self) -> list[Any]:
        return [
            handle
            for handle in (
                self.commit,
                self.verify,
                self.draft,
                self.verify_head,
                self.verify_tail,
                self.split_draft,
                self.verify_accept,
                self.verify_tail_sampled_head,
                self.split_draft_sampled_head,
            )
            if handle is not None
        ]

    def outputs(self) -> list[Any]:
        return [
            output
            for output in (self.verify_output, self.head_output, self.split_output, self.split_output_sampled_head)
            if output is not None
        ]


def capture_batch(
    model,
    batch: Qwen38TTNNMTPBatchState,
    *,
    paged_view,
    guard: Callable[[str], AbstractContextManager[Any]],
    recorder: Any = None,
    wrap: Callable[[str, Callable[[], tuple[Any, Any]]], tuple[Any, Any]] | None = None,
    cq_id: int = 0,
    head_roots: Any = None,
) -> Qwen38TTNNMTPBatchTraces:
    """Capture the batch bodies in order (commit, verify, draft; sampled: head, tail, split draft). ``wrap(name,
    capture)`` wraps each capture (the chain's segmented-expert scope and replay handle); it returns
    ``(handle, output)``."""

    if wrap is None:
        wrap = lambda name, capture: capture()  # noqa: E731

    def captured(name, body):
        return wrap(name, lambda: _capture(model, body, guard=guard, cq_id=cq_id, recorder=recorder, label=f"mtp batch {name}"))

    commit, _ = captured("commit", lambda: forward_commit_batch(model, batch, paged_view=paged_view))
    verify, verify_output = captured("verify", lambda: forward_verify_batch(model, batch, paged_view=paged_view))
    draft, _ = captured("draft", lambda: forward_draft_batch(model, batch, verify_output, paged_view=paged_view))
    traces = Qwen38TTNNMTPBatchTraces(commit=commit, verify=verify, draft=draft, verify_output=verify_output)
    if batch.sampled:
        for lane in batch.lanes:  # D37 item 7a: each lane's tail inputs, allocated before the head's capture
            with paged_view(lane.view):
                mtp_v2.fill_prologue_slot(model, lane.verify, lane.state)
        head, head_output = captured(
            "verify_head",
            lambda: forward_verify_head_batch(model, batch, paged_view=paged_view, roots_into=head_roots),
        )
        samplers = batch.draft_samplers
        tail, split_output = captured(
            "verify_tail",
            lambda: forward_verify_tail_batch(
                model, batch, head_output, paged_view=paged_view, draft_samplers=samplers
            ),
        )
        split_draft, _ = captured(
            "split_draft",
            lambda: forward_draft_batch(model, batch, split_output, paged_view=paged_view, draft_samplers=samplers),
        )
        traces.verify_head, traces.verify_tail, traces.split_draft = head, tail, split_draft
        traces.head_output, traces.split_output = head_output, split_output
        if mtp_v2.sampled_head_twins_wanted(model, samplers):
            # D39: the tail and its draft again on the drafter-only head, for the all-sampled batch passes
            with mtp_v2.sampled_draft_head(model):
                tail_s, split_output_s = captured(
                    "verify_tail_sampled_head",
                    lambda: forward_verify_tail_batch(
                        model, batch, head_output, paged_view=paged_view, draft_samplers=samplers
                    ),
                )
                split_draft_s, _ = captured(
                    "split_draft_sampled_head",
                    lambda: forward_draft_batch(
                        model, batch, split_output_s, paged_view=paged_view, draft_samplers=samplers
                    ),
                )
            traces.verify_tail_sampled_head, traces.split_draft_sampled_head = tail_s, split_draft_s
            traces.split_output_sampled_head = split_output_s
        if spec_accept_batch_ready(batch):
            # D26: the accept program alone (no MoE: one segment), replayed between the head and the tail
            traces.verify_accept, _ = captured("verify_accept", lambda: forward_spec_accept_batch(batch, head_output))
    return traces


# --------------------------------------------------------------------------- host readbacks


def read_batch_pass_rows(batch: Qwen38TTNNMTPBatchState) -> list[tuple[mtp_v2.Qwen38TTNNVerifyReadback, tuple[int, ...]]]:
    """One read of the batch pass row; per lane ``mtp_v2.read_pass_row``'s result (the same checks)."""

    values = ttnn.to_torch(ttnn.get_device_tensors(batch.pass_row)[0]).reshape(-1)
    if values.numel() != batch.batch * PASS_ROW_WIDTH:
        raise RuntimeError(f"batch pass row has {values.numel()} lanes, expected {batch.batch * PASS_ROW_WIDTH}")
    return [parse_pass_row(values[u * PASS_ROW_WIDTH : (u + 1) * PASS_ROW_WIDTH], rows=batch.rows) for u in range(batch.batch)]


def read_batch_pass_rows_sampled(
    batch: Qwen38TTNNMTPBatchState,
) -> list[tuple[mtp_v2.Qwen38TTNNVerifyReadback, tuple[int, ...], torch.Tensor]]:
    """D21: one read of the batch wide row; per lane ``mtp_v2.read_pass_row_sampled``'s result (readback, tokens and
    the k candidate rows its draws read, fp32 ``[k, 128]``)."""

    if batch.draft_samplers is None:
        raise RuntimeError("the batch has no draft samplers (no wide row)")
    values = ttnn.to_torch(ttnn.get_device_tensors(batch.wide_row)[0]).reshape(-1)
    width = batch.wide_width
    if values.numel() != batch.batch * width:
        raise RuntimeError(f"batch wide row has {values.numel()} lanes, expected {batch.batch * width}")
    result = []
    for u, sampler in enumerate(batch.draft_samplers):
        pass_values, rows = sampler.parse_wide_row(values[u * width : (u + 1) * width])
        result.append((*parse_pass_row(pass_values, rows=batch.rows), rows))
    return result


def parse_pass_row(values: torch.Tensor, *, rows: int):
    readback = mtp_v2._verify_readback(values[:READBACK_WIDTH], rows=rows)
    lanes = values[READBACK_WIDTH:]
    tokens = tuple(int(value) for value in lanes[:rows])
    if any(token < 0 for token in tokens) or any(int(value) != ZERO_EMBEDDING_TOKEN for value in lanes[rows:]):
        raise RuntimeError(f"pass row token lanes hold {lanes.tolist()}, expected {rows} ids then the sentinel")
    if tokens[0] != readback.next_token or tokens[1] != readback.first_draft:
        raise RuntimeError(
            f"pass row token lanes start {tokens[:2]}, its verify row says {(readback.next_token, readback.first_draft)}"
        )
    return readback, tokens


def read_batch_head(head: Qwen38TTNNBatchHeadOutput, batch: Qwen38TTNNMTPBatchState) -> list[mtp_v2.Qwen38TTNNVerifyHeadReadback]:
    if not head.active:
        raise RuntimeError("batch head tensors were released")
    values = ttnn.to_torch(ttnn.get_device_tensors(head.readback)[0]).reshape(-1)
    width = head_readback_width(batch.rows)
    if values.numel() != batch.batch * width:
        raise RuntimeError(f"batch head readback has {values.numel()} lanes, expected {batch.batch * width}")
    return [mtp_v2._verify_head_readback(values[u * width : (u + 1) * width], rows=batch.rows) for u in range(batch.batch)]


def null_view(view: Any) -> AbstractContextManager[Any]:
    """The flat lanes' (and the tests') paged view: nothing to swap."""

    return contextlib.nullcontext()
