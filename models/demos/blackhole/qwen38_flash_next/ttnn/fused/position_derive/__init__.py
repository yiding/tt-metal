# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``position_derive``: the decode step's position-derived tensors as one program.

From the uint32 position ``P`` and rotary shift ``S`` (``[1,1,1,1]`` ROW_MAJOR, ``S <= P`` by the host's check): the
index rows, the four RoPE rows (table rows ``P - S`` and ``(P & ~3) - S``) and the QSA inputs of
``derive_qsa_position_inputs``. The kernel assembles each row in L1 from constant template rows by NoC reads (integer
and copy work only, so bitwise). Tile padding differs from the op chain: the one-hot tiles are zero outside column 0
and the RoPE tiles hold the table row in row 0 only; every consumer reads only column 0 / the one logical row.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "position_derive"
TILE = fp.TILE
ROPE_DIM = 64
KERNEL = fp.kernel_source(NAME, "derive.cpp")
LANES_KERNEL = fp.kernel_source(NAME, "derive_lanes.cpp")
LANE_COLUMNS = 8  # lane u's core: column u % 8, core row u // 8
CB_STAGE = 0
STAGE_PAGE_BYTES = 2048
# The bf16 mask row (blocks * 2 bytes, 128 KB at a 262144-token allocation) streams through at most two buffers of this
# many bytes (one buffer when the row fits in it: the 32k build's 16 KB row and below), so the staging CB stays under
# 48 KB at every allocation. The CB is sized from the kernels' layout (``stage_bytes`` / ``lanes_stage_bytes``, mirrors
# of derive.cpp / derive_lanes.cpp), and the kernels static_assert it against the CB size they are given.
MASK_CHUNK_BYTES = 16384
ONE_BF16 = 0x3F80
RUNTIME_ARGS = (
    "position",
    "bf16_templates",
    "u32_templates",
    "tile_templates",
    "cos_table",
    "sin_table",
    "kv_block_start",
    "kv_row_hit",
    "kv_row_keep",
    "ring_hit",
    "ring_keep",
    "block_index_i32",
    "indexer_neg_mask",
    "row_keep_bits",
    "row_fill",
    "index_row",
    "block_start_row",
    "cos",
    "sin",
    "block_start_cos",
    "block_start_sin",
    "rope_shift",  # the last input: appended so the output addresses keep their argument numbers
    "topk_valid_length",  # appended after it for the same reason: the block top-k's search bound
)
QSA_OUTPUTS = RUNTIME_ARGS[6:15] + ("topk_valid_length",)
OUTPUT_ARGS = RUNTIME_ARGS[6:21] + ("topk_valid_length",)
LANES_RUNTIME_ARGS = (
    "position_row",
    "lane_offsets",
    "bf16_templates",
    "u32_templates",
    "tile_templates",
    "cos_table",
    "sin_table",
    "kv_block_start",
    "kv_row_hit",
    "indexer_neg_mask",
    "row_keep_bits",
    "row_fill",
    "index_row",
    "block_start_row",
    "cos",
    "sin",
    "block_start_cos",
    "block_start_sin",
    "rope_shift_row",  # the last input (lane u's shift S_u): appended as above
    # then the two per-core scalars (lane, lane count), then the block top-k's search bound (written by lane 0's core)
    "topk_valid_length",
)
LANES_QSA_OUTPUTS = LANES_RUNTIME_ARGS[7:12] + ("topk_valid_length",)  # the fused QSA lane body's position inputs
LANES_OUTPUT_ARGS = LANES_RUNTIME_ARGS[7:18] + ("topk_valid_length",)
_TEMPLATES = fp.MeshCache()


def mask_staging_bytes(blocks: int) -> int:
    """The mask row's staging: one chunk-sized buffer, or two when the row takes more than one chunk."""

    row = 2 * blocks
    if blocks <= 0 or row % 64:
        raise ValueError(f"position_derive needs a positive whole-64-byte mask row, got {blocks} blocks")
    chunk = min(row, MASK_CHUNK_BYTES)
    return (2 if row > chunk else 1) * chunk


def _u32_row_staging() -> int:
    return (_qsa().SPARSE_INDEX_CAPACITY * 4 + 63) & ~63


def stage_bytes(blocks: int) -> int:
    """derive.cpp's staging layout size: mask buffers, the uint32 row, two tiles, four RoPE rows, two index rows,
    the scalars' and the shift's 64-byte slots."""

    return mask_staging_bytes(blocks) + _u32_row_staging() + 2 * 2048 + 4 * ROPE_DIM * 2 + 2 * 128 + 64 + 64


def lanes_stage_bytes(blocks: int) -> int:
    """derive_lanes.cpp's staging layout size: mask buffers, the uint32 row, a tile, four RoPE rows, six 32-lane
    rows and the search bound's 64-byte slot."""

    return mask_staging_bytes(blocks) + _u32_row_staging() + 2048 + 4 * ROPE_DIM * 2 + 6 * 128 + 64


def stage_pages(needed: int) -> int:
    return -(-needed // STAGE_PAGE_BYTES)


def check_stage(label: str, needed: int, pages: int) -> int:
    """Refuse a staging CB of ``pages`` pages that cannot hold the ``needed`` bytes the kernel writes; its size."""

    capacity = pages * STAGE_PAGE_BYTES
    if needed > capacity:
        raise ValueError(
            f"position_derive {label}: staging CB of {pages} x {STAGE_PAGE_BYTES} B = {capacity} B cannot hold the "
            f"{needed} B the kernel stages"
        )
    return capacity


def _stage(label: str, needed: int, grid) -> tuple[list, dict]:
    """The staging CB sized from the kernel's layout, and the named args that let the kernel check it."""

    pages = stage_pages(needed)
    capacity = check_stage(label, needed, pages)
    cbs = [fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, STAGE_PAGE_BYTES, pages, grid)]
    return cbs, {"mask_chunk_limit": MASK_CHUNK_BYTES, "stage_capacity": capacity}


def _qsa():
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module

    return qsa_module


def _contracts():
    from models.demos.blackhole.qwen38_flash_next.ttnn import contracts

    return contracts


def prepare(mesh, blocks: int):
    """The constant templates for ``blocks`` compressed blocks, uploaded once per mesh before trace capture.

    bf16 ``[1,1,1,2*blocks]`` = zeros | INDEXER_MASK_VALUE, uint32 ``[1,1,1,2*slots]`` = zeros | ALL_ONES, bf16 TILE
    ``[1,1,32,64]`` = a zero tile then a tile with 1.0 in column 0."""

    import torch

    cached = _TEMPLATES.get(mesh, blocks)
    if cached is None:
        qsa = _qsa()
        slots = qsa.SPARSE_INDEX_CAPACITY
        bf16_row = torch.cat([torch.zeros(blocks), torch.full((blocks,), qsa.INDEXER_MASK_VALUE)]).to(torch.bfloat16)
        u32_row = torch.cat(
            [torch.zeros(slots, dtype=torch.int64), torch.full((slots,), qsa.ALL_ONES_U32, dtype=torch.int64)]
        )
        tiles = torch.zeros(TILE, 2 * TILE, dtype=torch.bfloat16)
        tiles[:, TILE] = 1.0
        upload = lambda host, dtype, layout: ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        value = (
            upload(bf16_row.reshape(1, 1, 1, 2 * blocks), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
            upload(u32_row.reshape(1, 1, 1, 2 * slots), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            upload(tiles.reshape(1, 1, TILE, 2 * TILE), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )
        cached = _TEMPLATES.put(mesh, value, blocks)
    return cached


def _expect(tensor, shape, dtype, layout, label):
    got = tuple(int(v) for v in tensor.shape)
    if got != tuple(shape) or tensor.dtype != dtype or tensor.layout != layout:
        raise ValueError(
            f"position_derive {label} must be {dtype} {layout} {list(shape)}, got {tensor.dtype} {tensor.layout} {list(got)}"
        )


def outputs(mesh, blocks: int, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> dict:
    """Fresh output tensors in the op chain's shapes, dtypes and layouts."""

    slots = _qsa().SPARSE_INDEX_CAPACITY
    rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    spec = {
        "kv_block_start": ((1, 1, 1, 1), ttnn.uint32, rm),
        "kv_row_hit": ((1, 1, TILE, 1), ttnn.bfloat16, tile),
        "kv_row_keep": ((1, 1, TILE, 1), ttnn.bfloat16, tile),
        "ring_hit": ((1, 1, TILE, 1), ttnn.bfloat16, tile),
        "ring_keep": ((1, 1, TILE, 1), ttnn.bfloat16, tile),
        "block_index_i32": ((1,), ttnn.int32, rm),
        "indexer_neg_mask": ((1, 1, 1, blocks), ttnn.bfloat16, rm),
        "row_keep_bits": ((1, 1, 1, slots), ttnn.uint32, rm),
        "row_fill": ((1, 1, 1, slots), ttnn.uint32, rm),
        "index_row": ((1, 1, 1, TILE), ttnn.uint32, rm),
        "block_start_row": ((1, 1, 1, TILE), ttnn.uint32, rm),
        "cos": ((1, 1, 1, ROPE_DIM), ttnn.bfloat16, tile),
        "sin": ((1, 1, 1, ROPE_DIM), ttnn.bfloat16, tile),
        "block_start_cos": ((1, 1, 1, ROPE_DIM), ttnn.bfloat16, tile),
        "block_start_sin": ((1, 1, 1, ROPE_DIM), ttnn.bfloat16, tile),
        "topk_valid_length": ((1, 1, 1, 1), ttnn.uint32, rm),
    }
    return {
        name: fp.allocate(shape, dtype, layout, mesh, memory_config) for name, (shape, dtype, layout) in spec.items()
    }


def position_derive(
    position, cos_table, sin_table, *, blocks: int, rope_shift, memory_config=ttnn.DRAM_MEMORY_CONFIG
) -> dict:
    """All sixteen position-derived tensors of one decode step, by name (``OUTPUT_ARGS``); ``rope_shift`` is the
    uint32 ``[1,1,1,1]`` rotary shift the four RoPE table reads subtract from ``P`` and ``P & ~3``."""

    qsa, contracts = _qsa(), _contracts()
    _expect(position, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "position")
    _expect(rope_shift, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "rotary shift")
    for name, table in (("cos table", cos_table), ("sin table", sin_table)):
        if table.dtype != ttnn.bfloat16 or table.layout != ttnn.ROW_MAJOR_LAYOUT or int(table.shape[-1]) != ROPE_DIM:
            raise ValueError(f"position_derive {name} must be bf16 ROW_MAJOR [1,1,ctx,{ROPE_DIM}]")
    mesh = position.device()
    bf16_tpl, u32_tpl, tile_tpl = prepare(mesh, blocks)
    outs = outputs(mesh, blocks, memory_config)
    tensors = (
        [position, bf16_tpl, u32_tpl, tile_tpl, cos_table, sin_table]
        + [outs[name] for name in RUNTIME_ARGS[6:21]]
        + [rope_shift, outs["topk_valid_length"]]
    )
    core = ttnn.CoreCoord(0, 0)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    named = {
        "blocks": blocks,
        "slots": qsa.SPARSE_INDEX_CAPACITY,
        "block_topk": qsa.BLOCK_TOPK,
        "kv_row_mask": qsa.KV_ROW_MASK,
        "ring_mask": qsa.COMPRESS_RATIO - 1,
        "kv_block_start_mask": qsa.KV_BLOCK_START_MASK,
        "lane_block_mask": contracts.BLOCK_START_LANE_MASK,
        "all_ones": qsa.ALL_ONES_U32,
        "one_bf16": ONE_BF16,
        "rope_dim": ROPE_DIM,
        "cb_stage": CB_STAGE,
    }
    cbs, stage_named = _stage("derive", stage_bytes(blocks), grid)
    named.update(stage_named)
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    reader = fp.reader_kernel(KERNEL, grid, compile_args, [(core, [t.buffer_address() for t in tensors])], named=named)
    meta = fp.program_meta(
        NAME,
        "derive",
        outputs=tuple((tensor, position) for tensor in outs.values()),  # replicated, as the position is
    )
    fp.run_program(tensors, fp.program_descriptor([reader], cbs=cbs), meta=meta)
    return outs


def lanes_outputs(mesh, blocks: int, lanes: int, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> dict:
    """Fresh lane-derive output tensors: 32 lane rows, and kv_row_hit tiles for the ``lanes`` active lanes."""

    slots = _qsa().SPARSE_INDEX_CAPACITY
    rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
    spec = {
        "kv_block_start": ((1, 1, 1, TILE), ttnn.uint32, rm),
        "kv_row_hit": ((1, lanes, TILE, 1), ttnn.bfloat16, tile),
        "indexer_neg_mask": ((1, 1, TILE, blocks), ttnn.bfloat16, rm),
        "row_keep_bits": ((1, 1, TILE, slots), ttnn.uint32, rm),
        "row_fill": ((1, 1, TILE, slots), ttnn.uint32, rm),
        "index_row": ((1, 1, 1, TILE), ttnn.uint32, rm),
        "block_start_row": ((1, 1, 1, TILE), ttnn.uint32, rm),
        "cos": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "sin": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "block_start_cos": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "block_start_sin": ((1, 1, TILE, ROPE_DIM), ttnn.bfloat16, tile),
        "topk_valid_length": ((1, 1, 1, 1), ttnn.uint32, rm),
    }
    return {
        name: fp.allocate(shape, dtype, layout, mesh, memory_config) for name, (shape, dtype, layout) in spec.items()
    }


def position_derive_lanes(
    position_row,
    lane_offsets,
    cos_table,
    sin_table,
    *,
    blocks: int,
    lanes: int,
    rope_shift_row,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
) -> dict:
    """The lane body's position-derived tensors from the uint32 position row ``[1,1,1,32]``, one core per lane row.

    Row u of every row tensor is the 1-row derive at P_u, with lane u's KV region start ``lane_offsets[u]`` in the
    fill's tail ids; the RoPE tiles hold row u at P_u - S_u and the block-start RoPE tiles at (P_u & ~3) - S_u;
    ``topk_valid_length`` is the block top-k's search bound for the largest P_u of the row (all 32 lanes; the pad
    lanes repeat lane 0's). Returned by name (``LANES_OUTPUT_ARGS``)."""

    qsa, contracts = _qsa(), _contracts()
    lanes = contracts.require_lane_count(lanes, label="position derive lanes")
    _expect(position_row, (1, 1, 1, TILE), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "position row")
    _expect(lane_offsets, (1, 1, 1, TILE), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "lane offsets row")
    _expect(rope_shift_row, (1, 1, 1, TILE), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "rotary shift row")
    for name, table in (("cos table", cos_table), ("sin table", sin_table)):
        if table.dtype != ttnn.bfloat16 or table.layout != ttnn.ROW_MAJOR_LAYOUT or int(table.shape[-1]) != ROPE_DIM:
            raise ValueError(f"position_derive {name} must be bf16 ROW_MAJOR [1,1,ctx,{ROPE_DIM}]")
    mesh = position_row.device()
    grid = mesh.compute_with_storage_grid_size()
    if grid.x < LANE_COLUMNS or grid.y < TILE // LANE_COLUMNS:
        raise ValueError(f"position_derive lanes needs an {LANE_COLUMNS} x {TILE // LANE_COLUMNS} core grid")
    bf16_tpl, u32_tpl, tile_tpl = prepare(mesh, blocks)
    outs = lanes_outputs(mesh, blocks, lanes, memory_config)
    tensors = (
        [position_row, lane_offsets, bf16_tpl, u32_tpl, tile_tpl, cos_table, sin_table]
        + [outs[name] for name in LANES_RUNTIME_ARGS[7:18]]
        + [rope_shift_row, outs["topk_valid_length"]]
    )
    cores = [ttnn.CoreCoord(u % LANE_COLUMNS, u // LANE_COLUMNS) for u in range(TILE)]
    grid_set = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(LANE_COLUMNS - 1, TILE // LANE_COLUMNS - 1))]
    )
    named = {
        "blocks": blocks,
        "slots": qsa.SPARSE_INDEX_CAPACITY,
        "block_topk": qsa.BLOCK_TOPK,
        "kv_row_mask": qsa.KV_ROW_MASK,
        "ring_mask": qsa.COMPRESS_RATIO - 1,
        "kv_block_start_mask": qsa.KV_BLOCK_START_MASK,
        "lane_block_mask": contracts.BLOCK_START_LANE_MASK,
        "all_ones": qsa.ALL_ONES_U32,
        "one_bf16": ONE_BF16,
        "rope_dim": ROPE_DIM,
        "cb_stage": CB_STAGE,
    }
    cbs, stage_named = _stage("derive_lanes", lanes_stage_bytes(blocks), grid_set)
    named.update(stage_named)
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    reader = fp.reader_kernel(
        LANES_KERNEL,
        grid_set,
        compile_args,
        # tensor addresses 0..18, the lane and lane count (19, 20), then the search bound's address (21)
        [
            (core, [t.buffer_address() for t in tensors[:-1]] + [u, lanes, tensors[-1].buffer_address()])
            for u, core in enumerate(cores)
        ],
        named=named,
    )
    meta = fp.program_meta(
        NAME,
        "derive_lanes",
        outputs=tuple((tensor, position_row) for tensor in outs.values()),  # replicated, as the position row is
    )
    fp.run_program(tensors, fp.program_descriptor([reader], cbs=cbs), meta=meta)
    return outs


def derive_lanes_fused(model, state):
    """The lane body's fused position derive: ``(Qwen38TTNNRoPEInputs, Qwen38TTNNQSAFusedLaneInputs)``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs

    qsa = _qsa()
    outs = position_derive_lanes(
        state.position.row,
        state.qsa_lane_constants.kv_offsets_row,
        model.rope_table.cos_table,
        model.rope_table.sin_table,
        blocks=model.qsa_position_constants.allocated_compressed_blocks,
        lanes=state.lanes,
        rope_shift_row=state.position.shift_row,
    )
    for name in LANES_OUTPUT_ARGS:
        model.mesh_contract.validate_tensor(outs[name], placement=TensorPlacement.REPLICATED)
    ttnn.deallocate(outs["index_row"])
    ttnn.deallocate(outs["block_start_row"])
    rope = Qwen38TTNNRoPEInputs(None, outs["cos"], outs["sin"], outs["block_start_cos"], outs["block_start_sin"])
    return rope, qsa.Qwen38TTNNQSAFusedLaneInputs(**{name: outs[name] for name in LANES_QSA_OUTPUTS})


def derive_lanes_composed(model, state):
    """The lane body's unfused op chain (model.py ``forward_decode_lanes``)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.model import _deallocate_unique

    index_row = state.position.index_row()
    rope_index_row = state.position.rope_index_row(index_row)
    rope_block_start_row = state.position.rope_block_start_index_row(index_row)
    rope = model.rope_table.rows_chunk(rope_index_row, rope_block_start_row)
    _deallocate_unique(index_row, rope_index_row, rope_block_start_row)
    return rope, _qsa().derive_qsa_lane_inputs(
        state.position.row, model.qsa_position_constants, state.qsa_chunk_constants, state.qsa_lane_constants
    )


_COMPOSED_CONSTANTS = fp.MeshCache()


def composed_constants(mesh, blocks: int):
    """The op chain's resident constants, uploaded once per mesh so the composed chain is trace-capturable."""

    from types import SimpleNamespace

    import torch

    cached = _COMPOSED_CONSTANTS.get(mesh, blocks)
    if cached is None:
        qsa, contracts = _qsa(), _contracts()
        dram = ttnn.DRAM_MEMORY_CONFIG

        def u32(host, layout=ttnn.ROW_MAJOR_LAYOUT):
            return ttnn.from_torch(host, dtype=ttnn.uint32, layout=layout, device=mesh, memory_config=dram)

        slots = qsa.SPARSE_INDEX_CAPACITY
        value = (
            u32(torch.ones(1, 1, 1, TILE, dtype=torch.int64)),
            u32(torch.full((1, 1, 1, TILE), contracts.BLOCK_START_LANE_MASK, dtype=torch.int64)),
            SimpleNamespace(
                allocated_compressed_blocks=blocks,
                arange32_col=u32(torch.arange(TILE, dtype=torch.int64).reshape(1, 1, TILE, 1), ttnn.TILE_LAYOUT),
                arange_blocks=u32(torch.arange(blocks, dtype=torch.int64).reshape(1, 1, 1, blocks)),
                arange_row=u32(torch.arange(slots, dtype=torch.int64).reshape(1, 1, 1, slots)),
                all_ones=u32(torch.full((1, 1, 1, 1), qsa.ALL_ONES_U32, dtype=torch.int64)),
                high27_mask=u32(torch.full((1, 1, 1, 1), qsa.KV_BLOCK_START_MASK, dtype=torch.int64)),
            ),
        )
        cached = _COMPOSED_CONSTANTS.put(mesh, value, blocks)
    return cached


def position_derive_composed(
    position, cos_table, sin_table, *, blocks: int, rope_shift, memory_config=ttnn.DRAM_MEMORY_CONFIG
) -> dict:
    """The unfused op chain on the same tensors, with resident constants (``composed_constants``)."""

    qsa = _qsa()
    dram = ttnn.DRAM_MEMORY_CONFIG
    ones_row, mask_row, constants = composed_constants(position.device(), blocks)
    index_row = ttnn.multiply(ones_row, position, memory_config=dram)
    block_start_row = ttnn.bitwise_and(index_row, mask_row, memory_config=dram)
    rope_index_row = ttnn.subtract(index_row, rope_shift, memory_config=dram)
    rope_block_start_row = ttnn.subtract(block_start_row, rope_shift, memory_config=dram)
    indices = ttnn.reshape(rope_index_row, (1, 1, TILE))
    block_indices = ttnn.reshape(rope_block_start_row, (1, 1, TILE))
    padded = ttnn.Shape((1, 1, TILE, ROPE_DIM))

    def lookup(table_indices, table):
        rows = ttnn.embedding(table_indices, table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=dram)
        rows = ttnn.unsqueeze_to_4D(rows) if len(rows.shape) == 3 else rows
        return ttnn.reshape(rows, ttnn.Shape((1, 1, 1, ROPE_DIM)), padded)

    outs = {
        "index_row": index_row,
        "block_start_row": block_start_row,
        "cos": lookup(indices, cos_table),
        "sin": lookup(indices, sin_table),
        "block_start_cos": lookup(block_indices, cos_table),
        "block_start_sin": lookup(block_indices, sin_table),
    }
    ttnn.deallocate(rope_index_row)
    ttnn.deallocate(rope_block_start_row)
    derived = qsa.derive_qsa_position_inputs(position, constants)
    outs.update({name: getattr(derived, name) for name in QSA_OUTPUTS})
    return outs


def derive_fused(model, state):
    """The decode body's fused position derive: ``(Qwen38TTNNRoPEInputs, Qwen38TTNNQSAPositionInputs)``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement
    from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs

    qsa = _qsa()
    outs = position_derive(
        state.position.scalar,
        model.rope_table.cos_table,
        model.rope_table.sin_table,
        blocks=model.qsa_position_constants.allocated_compressed_blocks,
        rope_shift=state.position.shift,
    )
    for name in (
        "cos",
        "sin",
        "block_start_cos",
        "block_start_sin",
        "kv_block_start",
        "indexer_neg_mask",
        "row_keep_bits",
        "row_fill",
        "topk_valid_length",
    ):
        model.mesh_contract.validate_tensor(outs[name], placement=TensorPlacement.REPLICATED)
    ttnn.deallocate(outs["index_row"])
    ttnn.deallocate(outs["block_start_row"])
    rope = Qwen38TTNNRoPEInputs(None, outs["cos"], outs["sin"], outs["block_start_cos"], outs["block_start_sin"])
    return rope, qsa.Qwen38TTNNQSAPositionInputs(**{name: outs[name] for name in QSA_OUTPUTS})


def derive_composed(model, state):
    """The decode body's unfused op chain (model.py)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.model import _deallocate_unique

    index_row = state.position.index_row()
    rope_index_row = state.position.rope_index_row(index_row)
    rope_block_start_row = state.position.rope_block_start_index_row(index_row)
    rope = model.rope_table.rows(rope_index_row, rope_block_start_row)
    _deallocate_unique(index_row, rope_index_row, rope_block_start_row)
    return rope, _qsa().derive_qsa_position_inputs(state.position.scalar, model.qsa_position_constants)


register(
    FusedKernel(
        name=NAME,
        replaces="index_row, block_start_index_row, the rotary-shift subtracts, the four RoPE embedding gathers and derive_qsa_position_inputs (42 programs per step); "
        "the lanes' index rows, RoPE row tiles and derive_qsa_lane_inputs (the fused QSA lane body's five inputs) as one program",
        tolerance=BITWISE,
        fused=derive_fused,
        composed=derive_composed,
        gate=None,  # the device test against emulate_qsa_position_inputs is the component gate
    )
)
