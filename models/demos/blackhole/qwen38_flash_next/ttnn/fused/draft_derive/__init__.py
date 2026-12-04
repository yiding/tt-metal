# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mtp_draft_derive`` (D44, lab note "2026-12-04 - q38fn d44 draft position derive"): every position input of one
MTP draft pass as one program.

A draft pass runs ``steps`` draft rows per lane at ``Q = P + s`` (``P`` the lane's device position, unchanged by the
draft). The chain derives each row's inputs inside its step (``mtp_v2.forward_draft``: seven integer eltwise ops,
``rope_table.rows_chunk``'s four lookups, ``position_derive_lanes`` and ``derive_qsa_verify_inputs(single_row=True)``:
~130 us per row at TP2). All of them are functions of ``Q``, ``Q % 4``, ``Q & ~31`` and the rotary shift ``S``, so one
program at the start of the pass writes every row's set: ``Q``, ``Q & ~31``, ``Q >> 2``, the top-k bound, the 32-row
mask / keep / fill rows, the live mask row, the pool select (a resident table of the four ``Q % 4`` relayouts) and the
four RoPE row tiles. Integer and copy work only: bitwise the chain (``tests/test_d44_draft_derive_device.py``).

Not produced: the chain-only staging inputs (``kv_read_indices``, ``stage_keep``, ``stage_a_select``), which only the
op-chain KV write reads; the draft takes this program only where its QSA layer runs the fused rows main tail
(``Qwen38TTNNQSA.verify_rows_main_tail``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import ttnn

from .. import program as fp
from .. import position_derive as pd
from ..registry import BITWISE, FusedKernel, register

NAME = "mtp_draft_derive"
TILE = fp.TILE
ROPE_DIM = pd.ROPE_DIM
KERNEL = fp.kernel_source("draft_derive", "draft_derive.cpp")
CB_STAGE = 0
ROLE_LEADER = 1
ROLE_TABLES = (2, 4, 8, 16)  # cos, sin, block-start cos, block-start sin
# the output kinds in the kernel's argument order (7 .. 19)
OUTPUTS = (
    "position",
    "kv_block_start",
    "block_index_i32",
    "topk_valid_length",
    "indexer_neg_mask",
    "live_neg_mask",
    "row_keep_bits",
    "row_fill",
    "pool_select",
    "cos",
    "sin",
    "block_start_cos",
    "block_start_sin",
)
_POOL_TILES: dict[tuple, Any] = {}
_ZERO_SHIFT: dict[int, Any] = {}


def _qsa():
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

    return qsa_module


def _contracts():
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts

    return contracts


def stage_bytes(blocks: int) -> int:
    """draft_derive.cpp's staging layout: mask buffers, the keep and fill rows, 32 RoPE table rows, the RoPE and pool
    tile pairs, six 64-byte scalar slots."""

    qsa = _qsa()
    u32_row = (qsa.SPARSE_INDEX_CAPACITY * 4 + 63) & ~63
    return (
        pd.mask_staging_bytes(blocks)
        + 2 * u32_row
        + TILE * ROPE_DIM * 2
        + 2 * (ROPE_DIM // TILE) * 2048
        + 6 * 64
    )


def pool_select_host(rows: int, blocks: int):
    """The four pool-select relayouts ``[1, 1, 4 * 32, 64]`` (float): tile pair r = row r of the verify constants'
    ``pool_select_stack`` reshaped to ``[32, 64]`` (what the chain's one-hot matmul and reshape produce at Q % 4 = r)."""

    qsa = _qsa()
    stack = qsa.qsa_verify_constant_rows(rows, blocks)["pool_select_stack"]
    width = qsa.RAW_WINDOW_TILE_ROWS
    return stack.reshape(qsa.CHUNK_ROWS, qsa.CHUNK_ROWS, width)[: qsa.COMPRESS_RATIO].reshape(
        1, 1, qsa.COMPRESS_RATIO * qsa.CHUNK_ROWS, width
    )


def pool_select_tiles(mesh, rows: int, blocks: int):
    """``pool_select_host`` uploaded once per mesh (BF16 TILE, replicated; the values are 0 / 0.25, exact in BF16)."""

    import torch

    key = (id(mesh), rows, blocks)
    if key not in _POOL_TILES:
        _POOL_TILES[key] = ttnn.from_torch(
            pool_select_host(rows, blocks).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
    return _POOL_TILES[key]


def zero_shift(mesh):
    """A replicated uint32 ``[1,1,1,1]`` zero: the rotary shift of a position without one."""

    import torch

    if id(mesh) not in _ZERO_SHIFT:
        _ZERO_SHIFT[id(mesh)] = ttnn.from_torch(
            torch.zeros((1, 1, 1, 1), dtype=torch.int64).to(torch.uint32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
    return _ZERO_SHIFT[id(mesh)]


def set_outputs(mesh, blocks: int) -> dict:
    """One set's fresh output tensors in the chain's shapes, dtypes and layouts."""

    qsa = _qsa()
    slots = qsa.SPARSE_INDEX_CAPACITY
    rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    spec = {
        "position": ((1, 1, 1, 1), ttnn.uint32, rm),
        "kv_block_start": ((1, 1, 1, 1), ttnn.uint32, rm),
        "block_index_i32": ((1,), ttnn.int32, rm),
        "topk_valid_length": ((1, 1, 1, 1), ttnn.uint32, rm),
        "indexer_neg_mask": ((1, 1, TILE, blocks), ttnn.bfloat16, rm),
        "live_neg_mask": ((1, 1, 1, blocks), ttnn.bfloat16, rm),
        "row_keep_bits": ((1, 1, TILE, slots), ttnn.uint32, rm),
        "row_fill": ((1, 1, TILE, slots), ttnn.uint32, rm),
        "pool_select": ((1, 1, TILE, qsa.RAW_WINDOW_TILE_ROWS), ttnn.bfloat16, tile),
        "cos": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "sin": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "block_start_cos": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "block_start_sin": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
    }
    return {name: fp.allocate(shape, dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG) for name, (shape, dtype, layout) in spec.items()}


def cores_per_set(sets: int, grid) -> int:
    """The largest power of two <= 32 whose ``sets`` groups fit the grid."""

    available = int(grid.x) * int(grid.y)
    count = TILE
    while count > 1 and sets * count > available:
        count //= 2
    if sets * count > available:
        raise ValueError(f"mtp_draft_derive: {sets} sets do not fit a {grid.x} x {grid.y} grid")
    return count


def core_plan(sets: int, per_set: int) -> list[tuple[int, int, int, int, int]]:
    """Per core ``(linear index, set, first row, end row, roles)``: set g's cores take its 32 rows in equal ranges;
    the first is the leader, the next four (wrapping) build the RoPE tiles."""

    rows_each = TILE // per_set
    plan = []
    for g in range(sets):
        for c in range(per_set):
            roles = ROLE_LEADER if c == 0 else 0
            for k, role in enumerate(ROLE_TABLES):
                if (1 + k) % per_set == c:
                    roles |= role
            plan.append((g * per_set + c, g, c * rows_each, (c + 1) * rows_each, roles))
    return plan


def draft_derive(
    positions: Sequence[Any],
    shifts: Sequence[Any | None],
    cos_table,
    sin_table,
    *,
    steps: int,
    blocks: int,
    verify_rows: int = 1,
) -> list[list[dict]]:
    """Every draft row's position inputs: ``out[lane][step]`` is the dict ``OUTPUTS`` at ``Q = P_lane + step``.

    ``positions`` are the lanes' uint32 ``[1,1,1,1]`` device positions, ``shifts`` their rotary shifts (None: 0)."""

    qsa, contracts = _qsa(), _contracts()
    if not positions or len(shifts) != len(positions):
        raise ValueError("mtp_draft_derive needs one rotary shift (or None) per lane position")
    if isinstance(steps, bool) or type(steps) is not int or steps < 1:
        raise ValueError(f"mtp_draft_derive steps must be a positive int, got {steps!r}")
    for p in positions:
        pd._expect(p, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "draft position")
    for name, table in (("cos table", cos_table), ("sin table", sin_table)):
        if table.dtype != ttnn.bfloat16 or table.layout != ttnn.ROW_MAJOR_LAYOUT or int(table.shape[-1]) != ROPE_DIM:
            raise ValueError(f"mtp_draft_derive {name} must be bf16 ROW_MAJOR [1,1,ctx,{ROPE_DIM}]")
    mesh = positions[0].device()
    shifts = [zero_shift(mesh) if s is None else s for s in shifts]
    for s in shifts:
        pd._expect(s, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "draft rotary shift")
    bf16_tpl, u32_tpl, _ = pd.prepare(mesh, blocks)
    pool = pool_select_tiles(mesh, verify_rows, blocks)
    sets = [(lane, step) for lane in range(len(positions)) for step in range(steps)]
    outs = [set_outputs(mesh, blocks) for _ in sets]
    grid = mesh.compute_with_storage_grid_size()
    per_set = cores_per_set(len(sets), grid)
    plan = core_plan(len(sets), per_set)
    columns = int(grid.x)
    coords = [ttnn.CoreCoord(index % columns, index // columns) for index, *_ in plan]
    ranges = []
    full_rows, rest = divmod(len(plan), columns)
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(columns - 1, full_rows - 1)))
    if rest:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rest - 1, full_rows)))
    grid_set = ttnn.CoreRangeSet(ranges)
    # set 0's tensors give each kind's accessor args; every set's tensor of a kind has the same layout
    kinds = [positions[0], shifts[0], bf16_tpl, u32_tpl, cos_table, sin_table, pool] + [outs[0][n] for n in OUTPUTS]
    compile_args = [a for t in kinds for a in fp.accessor_args(t)]
    for lane in range(len(positions)):
        if fp.accessor_args(positions[lane]) != fp.accessor_args(positions[0]) or fp.accessor_args(
            shifts[lane]
        ) != fp.accessor_args(shifts[0]):
            raise ValueError("mtp_draft_derive: the lanes' position / shift tensors differ in layout")
    runtime = []
    for (index, g, first, end, roles), core in zip(plan, coords):
        lane, step = sets[g]
        addresses = [
            positions[lane].buffer_address(),
            shifts[lane].buffer_address(),
            bf16_tpl.buffer_address(),
            u32_tpl.buffer_address(),
            cos_table.buffer_address(),
            sin_table.buffer_address(),
            pool.buffer_address(),
        ] + [outs[g][n].buffer_address() for n in OUTPUTS]
        runtime.append((core, addresses + [step, first, end, roles]))
    pages = pd.stage_pages(stage_bytes(blocks))
    capacity = pd.check_stage("draft_derive", stage_bytes(blocks), pages)
    cbs = [fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, pd.STAGE_PAGE_BYTES, pages, grid_set)]
    named = {
        "blocks": blocks,
        "slots": qsa.SPARSE_INDEX_CAPACITY,
        "block_topk": qsa.BLOCK_TOPK,
        "ring_mask": qsa.COMPRESS_RATIO - 1,
        "kv_block_start_mask": qsa.KV_BLOCK_START_MASK,
        "lane_block_mask": contracts.BLOCK_START_LANE_MASK,
        "all_ones": qsa.ALL_ONES_U32,
        "rope_dim": ROPE_DIM,
        "block_count": qsa.chunk_blocks(qsa.CHUNK_ROWS),
        "pool_width": qsa.RAW_WINDOW_TILE_ROWS,
        "cb_stage": CB_STAGE,
        "mask_chunk_limit": pd.MASK_CHUNK_BYTES,
        "stage_capacity": capacity,
    }
    reader = fp.reader_kernel(KERNEL, grid_set, compile_args, runtime, named=named)
    inputs = [*positions, *shifts, bf16_tpl, u32_tpl, cos_table, sin_table, pool]
    written = [t for o in outs for t in o.values()]
    meta = fp.program_meta(NAME, f"sets{len(sets)}", outputs=tuple((t, None) for t in written))
    fp.run_program(_unique(inputs) + written, fp.program_descriptor([reader], cbs=cbs), meta=meta)
    return [[outs[lane * steps + step] for step in range(steps)] for lane in range(len(positions))]


def _unique(tensors):
    seen, out = set(), []
    for t in tensors:
        key = t.buffer_address()
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


@dataclass(frozen=True)
class DraftRowInputs:
    """One draft row's inputs as the chain hands them to the MTP layer."""

    position: Any
    rope: Any  # Qwen38TTNNRoPEInputs
    qsa_inputs: Any  # Qwen38TTNNQSAVerifyInputs


def row_inputs(outs: dict, verify_constants, *, paged: bool) -> DraftRowInputs:
    """Wrap one set's tensors as the draft row's ``(position, rope, qsa_inputs)``: the chunk inputs as
    ``derive_qsa_single_row_chunk`` gives them, the verify inputs as ``derive_qsa_verify_inputs(single_row=True)``
    without the chain-only staging inputs (None), and ``live_neg_mask`` where the chain cuts one (else released)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs

    qsa = _qsa()
    chunk = qsa.Qwen38TTNNQSAChunkInputs(
        rows=qsa.CHUNK_ROWS,
        kv_block_start=outs["kv_block_start"],
        block_index_i32=(outs["block_index_i32"],),
        indexer_neg_mask=outs["indexer_neg_mask"],
        row_keep_bits=outs["row_keep_bits"],
        row_fill=outs["row_fill"],
        topk_valid_length=outs["topk_valid_length"],
    )
    live = outs["live_neg_mask"]
    if not qsa.live_neg_mask_applies(verify_constants.rows):
        ttnn.deallocate(live)
        live = None
    inputs = qsa.Qwen38TTNNQSAVerifyInputs(
        chunk=chunk,
        kv_block_start_next=None,
        kv_read_indices=None,
        kv_read_row=None,
        stage_keep=None,
        stage_a_select=None,
        stage_b_select=None,
        pool_select=outs["pool_select"],
        single_row=True,
        position=outs["position"],
        rows_u32=verify_constants.rows_u32,
        rows=verify_constants.rows,
        paged=paged,
        live_neg_mask=live,
    )
    rope = Qwen38TTNNRoPEInputs(None, outs["cos"], outs["sin"], outs["block_start_cos"], outs["block_start_sin"])
    return DraftRowInputs(outs["position"], rope, inputs)


def _switch_only(*_args, **_kwargs):
    raise RuntimeError("mtp_draft_derive is called by the MTP draft directly, never dispatched")


register(
    FusedKernel(
        name=NAME,
        replaces="the MTP draft rows' per-row position chain (the position adds and index rows, rows_chunk's four RoPE "
        "lookups, position_derive_lanes, the single-row chunk scalars and derive_qsa_verify_inputs' masks, one-hot "
        "matmul and pool-select relayout): one program per draft pass for every lane and row",
        tolerance=BITWISE,
        fused=_switch_only,
        composed=_switch_only,
    )
)
