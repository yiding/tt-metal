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

DQ1 ([[2026-12-09 - q38fn qsa lanes batching]]): the same program in its verify form (:func:`verify_derive`) derives
a verify pass's inputs for every lane at once: one set per lane at its P with the R-row clamp of the verify templates
(row j at ``P + min(j, R - 1)``), the R-row live mask, the last row's top-k bound and the two verify scalars
``(P & ~31) + 32`` and ``(P >> 2) + 1``, in place of ``mtp_v2._split_prologue``'s ~85 small ops per lane.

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
# the output kinds in the kernel's argument order (7 .. 19, then the verify form's 20, 21)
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
VERIFY_EXTRA = ("kv_block_start_next", "block_index_next")
# the verify form writes no position (its inputs reference the lane's own scalar)
VERIFY_OUTPUTS = tuple(name for name in OUTPUTS if name != "position") + VERIFY_EXTRA
_POOL_TILES = fp.MeshCache()
_ZERO_SHIFT = fp.MeshCache()


def _qsa():
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

    return qsa_module


def _contracts():
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts

    return contracts


def stage_bytes(blocks: int) -> int:
    """draft_derive.cpp's staging layout: mask buffers, the keep and fill rows, 32 RoPE table rows, the RoPE and pool
    tile pairs, eight 64-byte scalar slots, then (MT1) the pristine MASK chunk and all_ones row the rows are built
    from."""

    qsa = _qsa()
    u32_row = (qsa.SPARSE_INDEX_CAPACITY * 4 + 63) & ~63
    return (
        pd.mask_staging_bytes(blocks)
        + 2 * u32_row
        + TILE * ROPE_DIM * 2
        + 2 * (ROPE_DIM // TILE) * 2048
        + 8 * 64
        + min(2 * blocks, pd.MASK_CHUNK_BYTES)
        + u32_row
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

    cached = _POOL_TILES.get(mesh, rows, blocks)
    if cached is None:
        value = ttnn.from_torch(
            pool_select_host(rows, blocks).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        cached = _POOL_TILES.put(mesh, value, rows, blocks)
    return cached


def zero_shift(mesh):
    """A replicated uint32 ``[1,1,1,1]`` zero: the rotary shift of a position without one."""

    import torch

    cached = _ZERO_SHIFT.get(mesh)
    if cached is None:
        value = ttnn.from_torch(
            torch.zeros((1, 1, 1, 1), dtype=torch.int64).to(torch.uint32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        cached = _ZERO_SHIFT.put(mesh, value)
    return cached


def set_spec(blocks: int, *, verify_rows: int | None = None, live: bool = True) -> dict:
    """One set's output ``{name: (shape, dtype, layout)}`` in the chain's forms: the draft's, or (``verify_rows`` R)
    the verify form's (R live mask rows unless ``live`` is False, the two verify scalars, no position)."""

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
    if verify_rows is None:
        return spec
    del spec["position"]
    if live:
        spec["live_neg_mask"] = ((1, 1, verify_rows, blocks), ttnn.bfloat16, rm)
    else:
        del spec["live_neg_mask"]
    spec["kv_block_start_next"] = ((1, 1, 1, 1), ttnn.uint32, rm)
    spec["block_index_next"] = ((1,), ttnn.int32, rm)
    return spec


def set_outputs(mesh, blocks: int, *, verify_rows: int | None = None, live: bool = True) -> dict:
    """One set's fresh output tensors in the chain's shapes, dtypes and layouts (:func:`set_spec`)."""

    spec = set_spec(blocks, verify_rows=verify_rows, live=live)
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

    return _derive(positions, shifts, cos_table, sin_table, steps=steps, blocks=blocks, verify_rows=verify_rows)


def verify_derive(
    positions: Sequence[Any],
    shifts: Sequence[Any | None],
    cos_table,
    sin_table,
    *,
    blocks: int,
    rows: int,
    live: bool,
    into: Sequence[dict | None] | None = None,
) -> list[dict]:
    """DQ1: every lane's verify-pass position inputs, ``out[lane]`` the dict ``VERIFY_OUTPUTS`` at the lane's P with
    ``rows`` (R) live rows (``live``: with the R-row live mask; else none is written). ``into[lane]`` (or None) is a
    dict of that lane's preallocated outputs of the same forms (a split's prologue slot): the program writes there
    instead of fresh tensors."""

    if isinstance(rows, bool) or type(rows) is not int or not 1 <= rows <= TILE:
        raise ValueError(f"the verify derive takes 1..{TILE} live rows, got {rows!r}")
    outs = _derive(
        positions,
        shifts,
        cos_table,
        sin_table,
        steps=1,
        blocks=blocks,
        verify_rows=rows,
        verify_form=True,
        live=live,
        into=into,
    )
    return [lane_outs[0] for lane_outs in outs]


def _derive(
    positions, shifts, cos_table, sin_table, *, steps, blocks, verify_rows, verify_form=False, live=True, into=None
) -> list[list[dict]]:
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
    form_rows = verify_rows if verify_form else None
    if into is not None and (not verify_form or len(into) != len(positions)):
        raise ValueError("preallocated outputs serve the verify form, one entry (or None) per lane")
    outs = []
    for lane, _step in sets:
        given = None if into is None else into[lane]
        if given is None:
            outs.append(set_outputs(mesh, blocks, verify_rows=form_rows, live=live))
            continue
        for name, (shape, dtype, layout) in set_spec(blocks, verify_rows=form_rows, live=live).items():
            t = given.get(name)
            if t is None or tuple(t.shape) != shape or t.dtype != dtype or t.layout != layout:
                raise ValueError(f"mtp verify derive: the preallocated {name} is not {dtype} {layout} {list(shape)}")
        outs.append(dict(given))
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
    # the verify form's position kind is the lane position's (an accessor never used: no position is written)
    out_kinds = [outs[0][n] if n in outs[0] else positions[0] for n in OUTPUTS]
    if verify_form:
        out_kinds += [outs[0][n] for n in VERIFY_EXTRA]
    kinds = [positions[0], shifts[0], bf16_tpl, u32_tpl, cos_table, sin_table, pool] + out_kinds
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
        ] + [0 if n not in outs[g] else outs[g][n].buffer_address() for n in OUTPUTS]
        addresses += [outs[g][n].buffer_address() for n in VERIFY_EXTRA] if verify_form else [0, 0]
        # the clamp and the live rows: R for a verify set (no live rows without its live mask); the draft's one row
        clamp = verify_rows if verify_form else 1
        live_rows = clamp if "live_neg_mask" in outs[g] else 0
        runtime.append((core, addresses + [step, first, end, roles, clamp, live_rows]))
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
        "verify_form": int(verify_form),
        "cache_write_rows": qsa.CACHE_WRITE_ROWS,
    }
    reader = fp.reader_kernel(KERNEL, grid_set, compile_args, runtime, named=named)
    inputs = [*positions, *shifts, bf16_tpl, u32_tpl, cos_table, sin_table, pool]
    written = [t for o in outs for t in o.values()]
    form = f"verify{verify_rows}_" if verify_form else ""
    meta = fp.program_meta(NAME, f"{form}sets{len(sets)}", outputs=tuple((t, None) for t in written))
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


def verify_inputs(outs: dict, verify_constants, *, position, paged: bool) -> tuple[Any, Any]:
    """Wrap one lane's verify-form tensors as ``(rope, qsa_verify)`` as ``mtp_v2._split_prologue`` returns them: the
    chunk inputs of ``derive_qsa_chunk_inputs`` on the clamped templates (both block indices), the verify inputs of
    ``derive_qsa_verify_inputs`` without the chain-only staging inputs (None), ``position`` the lane's own scalar (a
    reference, as the chain's)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs

    qsa = _qsa()
    chunk = qsa.Qwen38TTNNQSAChunkInputs(
        rows=qsa.CHUNK_ROWS,
        kv_block_start=outs["kv_block_start"],
        block_index_i32=(outs["block_index_i32"], outs["block_index_next"]),
        indexer_neg_mask=outs["indexer_neg_mask"],
        row_keep_bits=outs["row_keep_bits"],
        row_fill=outs["row_fill"],
        topk_valid_length=outs["topk_valid_length"],
    )
    inputs = qsa.Qwen38TTNNQSAVerifyInputs(
        chunk=chunk,
        kv_block_start_next=outs["kv_block_start_next"],
        kv_read_indices=None,
        kv_read_row=None,
        stage_keep=None,
        stage_a_select=None,
        stage_b_select=None,
        pool_select=outs["pool_select"],
        single_row=False,
        position=position,
        rows_u32=verify_constants.rows_u32,
        rows=verify_constants.rows,
        paged=paged,
        live_neg_mask=outs.get("live_neg_mask"),
    )
    rope = Qwen38TTNNRoPEInputs(None, outs["cos"], outs["sin"], outs["block_start_cos"], outs["block_start_sin"])
    return rope, inputs


def verify_outputs_of(rope, qsa_verify) -> dict | None:
    """The verify-form output dict that :func:`verify_inputs` wrapped (a prologue slot's tensors, for ``into``), or None
    when ``qsa_verify`` is not of the verify form (the chain's: it carries the staging inputs)."""

    if qsa_verify.kv_read_indices is not None or qsa_verify.single_row or len(qsa_verify.chunk.block_index_i32) != 2:
        return None
    chunk = qsa_verify.chunk
    outs = {
        "kv_block_start": chunk.kv_block_start,
        "block_index_i32": chunk.block_index_i32[0],
        "block_index_next": chunk.block_index_i32[1],
        "topk_valid_length": chunk.topk_valid_length,
        "indexer_neg_mask": chunk.indexer_neg_mask,
        "row_keep_bits": chunk.row_keep_bits,
        "row_fill": chunk.row_fill,
        "pool_select": qsa_verify.pool_select,
        "kv_block_start_next": qsa_verify.kv_block_start_next,
        "cos": rope.cos,
        "sin": rope.sin,
        "block_start_cos": rope.block_start_cos,
        "block_start_sin": rope.block_start_sin,
    }
    if qsa_verify.live_neg_mask is not None:
        outs["live_neg_mask"] = qsa_verify.live_neg_mask
    return outs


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


VERIFY_NAME = "mtp_verify_derive"  # DQ1's kill switch: QWEN38_FUSED_OFF=mtp_verify_derive

register(
    FusedKernel(
        name=VERIFY_NAME,
        replaces="the verify pass's per-lane position chain (mtp_v2._split_prologue: the RoPE index adds and rows_chunk's "
        "four lookups, derive_qsa_chunk_inputs' mask / keep / fill chains on the clamped templates, the block scalars, "
        "the pool-select one-hot matmul and relayout, the live-mask slice; ~85 programs a lane): the mtp_draft_derive "
        "program in its verify form, one program per pass for every lane",
        tolerance=BITWISE,
        fused=_switch_only,
        composed=_switch_only,
    )
)
