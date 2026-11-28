# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D19: the MTP draft row's QSA inputs through ``qsa.derive_qsa_single_row_chunk`` (one ``position_derive_lanes``
program) against the op chain ``derive_qsa_verify_inputs(single_row=True)``: every field bitwise, on every device, at
positions over block / tile / chunk boundaries of the 32k and the 262k allocation, plus trace reuse. ``D19_TIMING=1``
prints traced times of both forms.

    QWEN38_FUSED_DEVICE_TEST=1 pytest tests/test_d19_draft_derive_device.py
"""

import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, assert_tensors_equal
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, Qwen38MeshContract

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

ROPE_DIM = 64



def _u32(mesh, host):
    return ttnn.from_torch(
        host.to(torch.int64).to(torch.uint32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _local(tensor):
    out = []
    for shard in ttnn.get_device_tensors(tensor):
        t = ttnn.to_torch(shard)
        out.append(t.to(torch.int64) & 0xFFFFFFFF if tensor.dtype in (ttnn.uint32, ttnn.int32) else t)
    return out


FIELDS = ("kv_block_start", "indexer_neg_mask", "row_keep_bits", "row_fill", "topk_valid_length")
VERIFY_FIELDS = ("kv_read_row", "stage_keep", "stage_a_select", "pool_select")


def _compare(got, want, label):
    for name in FIELDS:
        for d, (g, w) in enumerate(zip(_local(getattr(got.chunk, name)), _local(getattr(want.chunk, name)))):
            assert_tensors_equal(g, w, f"{label}: chunk.{name} device {d}")
    assert len(got.chunk.block_index_i32) == len(want.chunk.block_index_i32) == 1
    for d, (g, w) in enumerate(zip(_local(got.chunk.block_index_i32[0]), _local(want.chunk.block_index_i32[0]))):
        assert_tensors_equal(g, w, f"{label}: block_index_i32 device {d}")
    for name in VERIFY_FIELDS:
        for d, (g, w) in enumerate(zip(_local(getattr(got, name)), _local(getattr(want, name)))):
            assert_tensors_equal(g, w, f"{label}: {name} device {d}")


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
@pytest.mark.parametrize("context", [32768, 262144])
def test_d19_draft_derive(mesh_device, context):
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    blocks = context // 4
    pos_c = qsa.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_c = qsa.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    verify_c = qsa.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_c, rows=1)
    gen = torch.Generator().manual_seed(1919)
    tables = [
        ttnn.from_torch(torch.randn((1, 1, context, ROPE_DIM), generator=gen).to(torch.bfloat16), dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for _ in range(2)
    ]
    zero_row = _u32(mesh, torch.zeros(1, 1, 1, 32))
    ones_row = _u32(mesh, torch.ones(1, 1, 1, 32))

    def new(p):
        row = ttnn.multiply(ones_row, p, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        chunk = qsa.derive_qsa_single_row_chunk(p, row, pos_c, verify_c, zero_row=zero_row, cos_table=tables[0],
                                                sin_table=tables[1])
        ttnn.deallocate(row)
        return qsa.derive_qsa_verify_inputs(p, pos_c, verify_c, single_row=True, chunk=chunk)

    def old(p):
        return qsa.derive_qsa_verify_inputs(p, pos_c, verify_c, single_row=True)

    positions = [0, 1, 3, 4, 5, 31, 32, 33, 127, 128, 2047, 2048, 2051, 8191, 8192, 8195, 20001, context - 2,
                 context - 1]
    for position in positions:
        p = _u32(mesh, torch.tensor([[[[position]]]]))
        got, want = new(p), old(p)
        _compare(got, want, f"ctx {context} P={position}")
        got.deallocate()
        want.deallocate()
        ttnn.deallocate(p)
    # trace reuse: the host rewrites P between replays
    p = _u32(mesh, torch.tensor([[[[9]]]]))
    new(p)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    traced = new(p)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    for position in (10, 11, 12, 300, context - 3):
        host = ttnn.from_torch(torch.tensor([[[[position]]]], dtype=torch.int64).to(torch.uint32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(host, p)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        want = old(p)
        _compare(traced, want, f"traced ctx {context} P={position}")
        want.deallocate()
    ttnn.release_trace(mesh, tid)
    if os.environ.get("D19_TIMING") == "1":
        for name, fn in (("chain", old), ("lanes", new)):
            reps = 8
            fn(p)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for _ in range(reps):
                fn(p).deallocate()
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ts = []
            for _ in range(20):
                t = time.perf_counter()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                ts.append((time.perf_counter() - t) * 1e6 / reps)
            ttnn.release_trace(mesh, tid)
            ts.sort()
            print(f"\nD19DERIVE ctx {context} {name} {ts[len(ts) // 2]:.1f} us/row load "
                  f"{open('/proc/loadavg').read().split()[:3]}")
