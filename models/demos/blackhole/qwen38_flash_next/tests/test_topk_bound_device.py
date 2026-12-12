# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The position-bounded block top-k (``qsa._topk_bound``) on the process's mesh (``MESH_SHAPE``).

1. Selection parity, op level: ``topk_large_indices(row, k=512, valid_length_tensor=bound)`` keeps the same slots in
   the same order as the served whole-row call, over the slots the selection row keeps (the first ``min(n_r, 512)`` of
   row r), ties included. Rows are shaped like the model's masked block scores: the first ``n_r`` columns ReLU-like
   bf16 scores with many exact ties (``levels`` distinct values; ``levels = 1`` makes every valid score 0.0), the rest
   ``INDEXER_MASK_VALUE``. ``n_r`` grows by one block every four rows (the chunk / verify rows) or is drawn per row
   (lanes), and the bound is the model's: ``topk_bound_value`` of the call's largest position, so rows below the
   largest search some of their own masked columns. Widths: the 8k / 32k / 262k builds' block rows (2048, 8192,
   65536; the 32k row takes the op's fused two-core body, the 262k row its single-core Classic body); rows 1 (decode),
   5 (an MTP 4 verify), 32 (padded verify / lanes) and 512 (a slab score block). This is the W2 check
   (``tools/m4/topk_bound_check.py``) over every form the model bounds.
2. The bound derivations on the device (exact uint32 ops) against ``topk_bound_value``, replayed in a trace while the
   position grows (one capture serves every position), including positions whose rows pass the allocation (the clamp).
3. The fused lane derive's ``topk_valid_length`` (lane 0's core: the largest of the 32 lane positions).

Hardware only (``QWEN38_FUSED_DEVICE_TEST=1`` under the hardware lock); TP-free (replicated rows): the same at every
width.
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

K = qsa.BLOCK_TOPK
TIE_LEVELS = (0, 64, 8, 2, 1)


def _upload(mesh, host: torch.Tensor, dtype):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _u32(mesh, values):
    return _upload(mesh, torch.tensor(values, dtype=torch.int64).reshape(1, 1, 1, -1), ttnn.uint32)


def _shards_i64(tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(shard).to(torch.int64) & 0xFFFFFFFF for shard in ttnn.get_device_tensors(tensor)]


def _score_rows(width: int, valid: list[int], levels: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    rows = torch.full((len(valid), width), qsa.INDEXER_MASK_VALUE, dtype=torch.float32)
    for row, count in enumerate(valid):
        if levels > 0:
            scores = torch.randint(0, levels, (count,), generator=generator).float() / levels * 4.0
        else:
            scores = torch.relu(torch.randn(count, generator=generator)) * 3.0
        rows[row, :count] = scores
    return rows.to(torch.bfloat16).reshape(1, 1, len(valid), width)


def _valid_counts(width: int, rows: int, first: int, pattern: str, seed: int) -> list[int]:
    """Complete blocks per row: one more every four rows from ``first`` (chunk / verify rows) or drawn (lanes)."""

    if pattern == "rows":
        return [min(width, first + (row + 1) // 4) for row in range(rows)]
    generator = torch.Generator().manual_seed(seed)
    return [int(v) for v in torch.randint(1, first + 1, (rows,), generator=generator)]


CASES = [
    (width, rows)
    for width in (2048, 8192, 65536)
    for rows in (1, 5, 32, 512)
    if not (rows == 512 and width == 2048)
]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(("width", "rows"), CASES)
def test_bounded_topk_keeps_the_selection_slots_in_order(mesh_device, width: int, rows: int) -> None:
    firsts = sorted({1, 100, 511, 512, 513, 1000, 2047, 4096, width // 3, width // 2 - 3, width - rows // 4 - 1})
    checked = 0
    for pattern in ("rows", "lanes") if rows > 1 else ("rows",):
        for levels in TIE_LEVELS:
            for first in firsts:
                if first < 1 or first + rows // 4 > width:
                    continue
                seed = width * 7 + rows * 131 + levels * 17 + first + (pattern == "lanes") * 99991
                valid = _valid_counts(width, rows, first, pattern, seed)
                bound = qsa.topk_bound_value(4 * max(valid) - 1, width)  # the largest row's position (P + 1) // 4
                assert bound >= max(max(valid), K) or bound == width
                scores = _upload(mesh_device, _score_rows(width, valid, levels, seed), ttnn.bfloat16)
                bound_tensor = _u32(mesh_device, [bound])
                served = ttnn.experimental.topk_large_indices(scores, k=K)
                bounded = ttnn.experimental.topk_large_indices(scores, k=K, valid_length_tensor=bound_tensor)
                for device, (want, got) in enumerate(zip(_shards_i64(served), _shards_i64(bounded))):
                    want, got = want.reshape(rows, K), got.reshape(rows, K)
                    for row, count in enumerate(valid):
                        keep = min(count, K)
                        label = (pattern, levels, first, row, device)
                        assert bool((want[row, :keep] < count).all()), ("served prefix not the valid blocks", label)
                        assert torch.equal(got[row, :keep], want[row, :keep]), ("slot order differs", label)
                for tensor in (scores, bound_tensor, served, bounded):
                    ttnn.deallocate(tensor)
                checked += 1
    assert checked >= len(TIE_LEVELS) * 5


BOUND_BLOCKS = 2048  # an 8k build: positions past the allocation exercise the clamp


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_bound_derivations_follow_the_position_in_one_trace(mesh_device) -> None:
    blocks = BOUND_BLOCKS
    lane_rows = 5  # the lane verify's rows per lane (row r = P_u + d_r)

    def derive(scalar, row):
        return {
            "decode": qsa.topk_search_bound(scalar, blocks=blocks),
            "verify5": qsa.topk_search_bound(scalar, blocks=blocks, rows=5),
            "chunk128": qsa.topk_search_bound(scalar, blocks=blocks, rows=128),
            "slab_block3": qsa.topk_search_bound(scalar, blocks=blocks, rows=4 * qsa.SLAB_SCORE_BLOCK_ROWS),
            "lanes": qsa.topk_search_bound_row(row, blocks=blocks),
        }

    def expected(position: int, row_values: list[int]) -> dict[str, int]:
        return {
            "decode": qsa.topk_bound_value(position, blocks),
            "verify5": qsa.topk_bound_value(position + 4, blocks),
            "chunk128": qsa.topk_bound_value(position + 127, blocks),
            "slab_block3": qsa.topk_bound_value(position + 4 * qsa.SLAB_SCORE_BLOCK_ROWS - 1, blocks),
            "lanes": qsa.topk_bound_value(max(row_values), blocks),
        }

    def lanes_of(position: int) -> list[int]:
        values = [position // (u + 1) + (u % lane_rows) for u in range(32)]
        values[7] = position  # the largest lane sits anywhere in the row
        return values

    scalar, row = _u32(mesh_device, [0]), _u32(mesh_device, lanes_of(0))
    eager_positions = (0, 2, 3, 2046, 2047, 2048, 4095, 8188, blocks * 4 - 1)
    for position in eager_positions:
        ttnn.copy_host_to_device_tensor(_host_u32(mesh_device, [position]), scalar)
        ttnn.copy_host_to_device_tensor(_host_u32(mesh_device, lanes_of(position)), row)
        got = derive(scalar, row)
        for name, value in expected(position, lanes_of(position)).items():
            assert [int(s.reshape(-1)[0]) for s in _shards_i64(got[name])] == [value] * len(
                ttnn.get_device_tensors(got[name])
            ), (name, position)
            ttnn.deallocate(got[name])
    derive(scalar, row)  # warm (outputs leak with the test's mesh)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        traced = derive(scalar, row)
    finally:
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        for position in (1, 2047, 2048, 6000, 8190, blocks * 4 - 1):
            ttnn.copy_host_to_device_tensor(_host_u32(mesh_device, [position]), scalar)
            ttnn.copy_host_to_device_tensor(_host_u32(mesh_device, lanes_of(position)), row)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            for name, value in expected(position, lanes_of(position)).items():
                assert {int(s.reshape(-1)[0]) for s in _shards_i64(traced[name])} == {value}, (name, position)
    finally:
        ttnn.release_trace(mesh_device, trace)


def _host_u32(mesh, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int64).reshape(1, 1, 1, -1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_fused_derives_write_the_search_bound(mesh_device) -> None:
    context = 8192
    blocks = context // 4
    generator = torch.Generator().manual_seed(4100)
    tables = [
        _upload(mesh_device, torch.randn((1, 1, context, pd.ROPE_DIM), generator=generator).to(torch.bfloat16), ttnn.bfloat16)
        for _ in range(2)
    ]
    zero = _u32(mesh_device, [0])
    for position in (0, 5, 2047, 2048, 2051, 4000, context - 1):
        p = _u32(mesh_device, [position])
        outs = pd.position_derive(p, *tables, blocks=blocks, rope_shift=zero)
        assert {int(s.reshape(-1)[0]) for s in _shards_i64(outs["topk_valid_length"])} == {
            qsa.topk_bound_value(position, blocks)
        }, position
        for tensor in {id(t): t for t in outs.values()}.values():
            ttnn.deallocate(tensor)
        ttnn.deallocate(p)
    lanes = 4
    offsets = _u32(mesh_device, [u * context if u < lanes else 0 for u in range(32)])
    shifts = _u32(mesh_device, [0] * 32)
    for values in ([3, 7, 2047, 31], [4000, 10, 9, 8], [1, 1, 1, 1], [context - 1, 0, 0, 0]):
        row_values = values + [values[0]] * (32 - lanes)  # pad lanes repeat lane 0's position
        row = _u32(mesh_device, row_values)
        outs = pd.position_derive_lanes(row, offsets, *tables, blocks=blocks, lanes=lanes, rope_shift_row=shifts)
        assert {int(s.reshape(-1)[0]) for s in _shards_i64(outs["topk_valid_length"])} == {
            qsa.topk_bound_value(max(row_values), blocks)
        }, values
        for tensor in {id(t): t for t in outs.values()}.values():
            ttnn.deallocate(tensor)
        ttnn.deallocate(row)
