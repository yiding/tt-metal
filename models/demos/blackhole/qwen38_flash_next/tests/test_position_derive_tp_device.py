# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused position derive (``ttnn/fused/position_derive``) on the process's mesh (``MESH_SHAPE``) against its op
chain: the fifteen position-derived tensors at positions over block boundaries and with a rotary shift, compared on
their logical extent (the tiles' padding differs by design; consumers read column 0 / the one logical row), equal on
every device, with trace reuse. TP-free (replicated position tensors): the same at every width.
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

CONTEXT = 4096
BLOCKS = CONTEXT // 4


def _scalar(mesh, value: int):
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _local(tensor) -> list[torch.Tensor]:
    return [
        ttnn.to_torch(shard).to(torch.int64) if tensor.dtype in (ttnn.uint32, ttnn.int32) else ttnn.to_torch(shard)
        for shard in ttnn.get_device_tensors(tensor)
    ]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_position_derive_against_chain(mesh_device):
    generator = torch.Generator().manual_seed(7900)
    tables = [
        ttnn.from_torch(
            torch.randn((1, 1, CONTEXT, pd.ROPE_DIM), generator=generator).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        for _ in range(2)
    ]
    for position, shift in ((0, 0), (3, 0), (4, 0), (517, 0), (1023, 5), (2050, 2047), (4095, 0)):
        p, s = _scalar(mesh_device, position), _scalar(mesh_device, shift)
        want = pd.position_derive_composed(p, *tables, blocks=BLOCKS, rope_shift=s)
        got = pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)
        for name in pd.OUTPUT_ARGS:
            for device, (g, w) in enumerate(zip(_local(got[name]), _local(want[name]))):
                assert g.shape == w.shape and torch.equal(g, w), f"P={position} S={shift}: {name} on device {device}"
        for outs in (got, want):
            for tensor in {id(t): t for t in outs.values()}.values():
                ttnn.deallocate(tensor)
        ttnn.deallocate(p)
        ttnn.deallocate(s)
    # trace reuse: the host rewrites the position between replays
    p, s = _scalar(mesh_device, 9), _scalar(mesh_device, 0)
    pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)  # warm (outputs leak with the test's mesh)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        traced = pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)
    finally:
        ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        for position in (10, 11, 12, 300):
            host = ttnn.from_torch(
                torch.tensor([[[[position]]]], dtype=torch.int64).to(torch.uint32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )
            ttnn.copy_host_to_device_tensor(host, p)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            want = pd.position_derive_composed(p, *tables, blocks=BLOCKS, rope_shift=s)
            for name in pd.OUTPUT_ARGS:
                for g, w in zip(_local(traced[name]), _local(want[name])):
                    assert torch.equal(g, w), f"traced P={position}: {name}"
    finally:
        ttnn.release_trace(mesh_device, trace)


# M4 W6 ([[2026-11-21 - q38fn derive l1]]): the 262k build's mask row (65,536 blocks, 128 KB) streams through two
# 16 KB staging buffers. Positions put complete_blocks on and around the chunk (8,192-block) and 64-byte grain
# (32-block) boundaries, and at both ends of the row.
CONTEXT_262K = 262144
BLOCKS_262K = CONTEXT_262K // 4
POSITIONS_262K = (0, 3, 517, 32763, 32767, 32771, 32895, 32899, 65535, 131071, 200003, 262139, 262143)


def _tables(mesh, context, seed):
    generator = torch.Generator().manual_seed(seed)
    return [
        ttnn.from_torch(
            torch.randn((1, 1, context, pd.ROPE_DIM), generator=generator).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        for _ in range(2)
    ]


def _row(mesh, values):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int64).reshape(1, 1, 1, -1).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16) if tensor.dtype == torch.bfloat16 else tensor & 0xFFFFFFFF


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_position_derive_262k_against_chain_and_reference(mesh_device):
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    tables = _tables(mesh_device, CONTEXT_262K, 7901)
    for position in POSITIONS_262K:
        shift = min(position & 7, position & ~3)  # both RoPE rows stay in the table: S <= P & ~3
        p, s = _scalar(mesh_device, position), _scalar(mesh_device, shift)
        want = pd.position_derive_composed(p, *tables, blocks=BLOCKS_262K, rope_shift=s)
        got = pd.position_derive(p, *tables, blocks=BLOCKS_262K, rope_shift=s)
        for name in pd.OUTPUT_ARGS:
            for device, (g, w) in enumerate(zip(_local(got[name]), _local(want[name]))):
                assert g.shape == w.shape and torch.equal(g, w), f"P={position}: {name} on device {device}"
        reference = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=BLOCKS_262K)
        for name in ("indexer_neg_mask", "row_keep_bits", "row_fill"):
            for device, g in enumerate(_local(got[name])):
                assert torch.equal(_bits(g), _bits(reference[name])), f"P={position}: {name} on device {device} (ref)"
        for outs in (got, want):
            for tensor in {id(t): t for t in outs.values()}.values():
                ttnn.deallocate(tensor)
        ttnn.deallocate(p)
        ttnn.deallocate(s)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_position_derive_lanes_262k_rows_are_the_reference(mesh_device):
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    tables = _tables(mesh_device, CONTEXT_262K, 7902)
    lanes = 4
    offsets_values = [u * CONTEXT_262K if u < lanes else 0 for u in range(32)]
    offsets, shifts = _row(mesh_device, offsets_values), _row(mesh_device, [0] * 32)
    for start in range(0, len(POSITIONS_262K), lanes):
        values = list(POSITIONS_262K[start : start + lanes])
        values += [values[0]] * (lanes - len(values))
        row_values = values + [values[0]] * (32 - lanes)  # pad lanes repeat lane 0's position
        row = _row(mesh_device, row_values)
        outs = pd.position_derive_lanes(
            row, offsets, *tables, blocks=BLOCKS_262K, lanes=lanes, rope_shift_row=shifts
        )
        local = {name: _local(outs[name]) for name in ("indexer_neg_mask", "row_keep_bits", "row_fill")}
        for u, position in enumerate(row_values):
            reference = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=BLOCKS_262K)
            geometry = qsa.qsa_selection_geometry(position + 1)
            lo, hi = geometry.complete_token_count, geometry.complete_token_count + geometry.tail_count
            slots = torch.arange(qsa.SPARSE_INDEX_CAPACITY)
            fill = reference["row_fill"].reshape(-1) + offsets_values[u] * ((slots >= lo) & (slots < hi)).to(torch.int64)
            want = {
                "indexer_neg_mask": reference["indexer_neg_mask"].reshape(-1),
                "row_keep_bits": reference["row_keep_bits"].reshape(-1),
                "row_fill": fill,
            }
            for name, shards in local.items():
                for device, g in enumerate(shards):
                    assert torch.equal(_bits(g[0, 0, u]), _bits(want[name])), f"lane {u} P={position}: {name} dev {device}"
        for tensor in {id(t): t for t in outs.values()}.values():
            ttnn.deallocate(tensor)
        ttnn.deallocate(row)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_position_derive_kernel_refuses_a_short_staging_cb(mesh_device, monkeypatch):
    """The kernel's static_assert is the backstop for a host mirror that undercounts: a CB two pages short fails at
    program build (kernel compile), before anything runs."""

    tables = _tables(mesh_device, CONTEXT, 7903)
    p, s = _scalar(mesh_device, 9), _scalar(mesh_device, 0)
    real = pd.stage_bytes
    monkeypatch.setattr(pd, "stage_bytes", lambda blocks: real(blocks) - 2 * pd.STAGE_PAGE_BYTES)
    with pytest.raises(Exception):
        pd.position_derive(p, *tables, blocks=BLOCKS, rope_shift=s)
