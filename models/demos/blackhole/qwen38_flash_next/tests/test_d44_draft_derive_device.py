# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D44: the MTP draft pass's position inputs from one ``mtp_draft_derive`` program (``mtp_v2.draft_derive_rows``)
against the per-row op chain (``mtp_v2.draft_row_inputs_chain``: the position adds, ``rows_chunk``'s RoPE lookups,
D19's lanes program, ``derive_qsa_verify_inputs(single_row=True)``): every tensor the draft row hands the MTP layer,
whole (all 32 rows of every row tensor and tile), bitwise on every device. Coverage: every ``P % 32`` residue with the
three draft steps (so each row crosses the KV block end from P % 32 = 30), the 4-position compressed-block and the
2048-row page boundaries, two lanes (B=2) at different positions and rotary shifts, and trace replay with the host
rewriting both lanes' positions. ``D44_TIMING=1`` prints traced times of both forms per pass.

    QWEN38_FUSED_DEVICE_TEST=1 pytest tests/test_d44_draft_derive_device.py
"""

import dataclasses
import os
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, assert_tensors_equal
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2, qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38MeshContract,
    Qwen38TTNNDevicePosition,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

ROPE_DIM = 64
STEPS = 3  # MTP4: three draft rows per pass
CHUNK_FIELDS = ("kv_block_start", "indexer_neg_mask", "row_keep_bits", "row_fill", "topk_valid_length")
VERIFY_FIELDS = ("pool_select", "position", "rows_u32", "live_neg_mask")
ROPE_FIELDS = ("cos", "sin", "block_start_cos", "block_start_sin")


def _local(tensor):
    out = []
    for shard in ttnn.get_device_tensors(tensor):
        t = ttnn.to_torch(shard)
        out.append(t.to(torch.int64) & 0xFFFFFFFF if tensor.dtype in (ttnn.uint32, ttnn.int32) else t)
    return out


def _equal(got, want, label):
    assert (got is None) == (want is None), f"{label}: presence differs"
    if got is None:
        return
    assert tuple(got.shape) == tuple(want.shape) and got.dtype == want.dtype and got.layout == want.layout, (
        f"{label}: {got.dtype} {got.layout} {tuple(got.shape)} vs {want.dtype} {want.layout} {tuple(want.shape)}"
    )
    for d, (g, w) in enumerate(zip(_local(got), _local(want))):
        if g.dtype == torch.bfloat16:  # bitwise, signed zeros included
            g, w = g.view(torch.int16), w.view(torch.int16)
        assert_tensors_equal(g, w, f"{label} device {d}")


def _compare(got, want, label):
    g_pos, g_rope, g_in = got
    w_pos, w_rope, w_in = want
    _equal(g_pos, w_pos, f"{label}: position")
    for name in ROPE_FIELDS:
        _equal(getattr(g_rope, name), getattr(w_rope, name), f"{label}: rope.{name}")
    for name in CHUNK_FIELDS:
        _equal(getattr(g_in.chunk, name), getattr(w_in.chunk, name), f"{label}: chunk.{name}")
    assert len(g_in.chunk.block_index_i32) == len(w_in.chunk.block_index_i32) == 1
    _equal(g_in.chunk.block_index_i32[0], w_in.chunk.block_index_i32[0], f"{label}: block_index_i32")
    for name in VERIFY_FIELDS:
        _equal(getattr(g_in, name), getattr(w_in, name), f"{label}: {name}")
    assert (g_in.single_row, g_in.rows, g_in.paged) == (w_in.single_row, w_in.rows, w_in.paged), label
    assert g_in.kv_block_start_next is None and g_in.stage_b_select is None


def _release(rows):
    for position, rope, inputs in rows:
        ttnn.deallocate(position)
        rope.deallocate() if hasattr(rope, "deallocate") else None
        inputs.deallocate()


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
@pytest.mark.parametrize("context", [32768, 262144])
def test_d44_draft_derive(mesh_device, context):
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    blocks = context // 4
    pos_c = qsa.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_c = qsa.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    verify_c = qsa.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_c, rows=1)
    gen = torch.Generator().manual_seed(4444)
    tables = [
        ttnn.from_torch(torch.randn((1, 1, context, ROPE_DIM), generator=gen).to(torch.bfloat16), dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for _ in range(2)
    ]
    rope_table = Qwen38TTNNRoPETable(tables[0], tables[1], context, inverse_frequency=None, mesh_contract=contract)
    zero_row = ttnn.from_torch(torch.zeros((1, 1, 1, 32), dtype=torch.int64).to(torch.uint32), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
    model = SimpleNamespace(rope_table=rope_table, qsa_position_constants=pos_c, paged_chain=None,
                            mesh_contract=contract)
    draft = SimpleNamespace(zero_row=zero_row, qsa_constants=verify_c)
    # lane 0 without a rotary shift tensor, lane 1 with an image-style shift
    lane_positions = [Qwen38TTNNDevicePosition.allocate(mesh, contract, position=0, rope_shift=0) for _ in range(2)]

    def states(values):
        out = []
        for lane, (p, s) in enumerate(values):
            lane_positions[lane].reset(p, s)
            position = lane_positions[lane]
            if lane == 0:  # no rotary shift tensor: the plain rows (the program reads a zero shift)
                position = dataclasses.replace(position, shift=None, rope_shift=0)
            out.append(SimpleNamespace(position=position))
        return out

    def old(lane_states):
        return [[mtp_v2.draft_row_inputs_chain(model, st, draft, chunk_c, row) for row in range(STEPS)]
                for st in lane_states]

    def new(lane_states):
        return mtp_v2.draft_derive_rows(model, [(st, draft) for st in lane_states], STEPS)

    def check(lane_states, label):
        got, want = new(lane_states), old(lane_states)
        for lane, (g_rows, w_rows) in enumerate(zip(got, want)):
            for row, (g, w) in enumerate(zip(g_rows, w_rows)):
                _compare(g, w, f"{label} lane {lane} row {row}")
            _release(g_rows)
            _release(w_rows)

    base = 4096 + 32 * 5
    top = context - 40  # the chain reads RoPE rows Q .. Q + 31 (inside the table)
    pairs = []
    # B=1: every P % 32 residue (rows P .. P + 2 cross the 32-row block from residue 30)
    for r in range(32):
        pairs.append([(base + r, 0)])
    # B=2: lane 1 at another residue / block / page, with a rotary shift (S <= P & ~3)
    for p0, p1, s1 in ((0, 1, 0), (3, 2046, 1024), (2045, 2047, 2044), (2048, 4093, 8), (8189, 31, 28),
                       (20003, top - 2, 4096), (top, 6142, 6140), (127, 128, 124)):
        pairs.append([(p0, 0), (p1, s1)])
    for values in pairs:
        check(states(values), f"ctx {context} P,S={values}")

    # trace replay: one captured pass over both lanes, the host rewrites the positions between replays
    lane_states = states([(9, 0), (77, 8)])
    new(lane_states)  # compile outside the trace
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    traced = new(lane_states)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    for values in ([(10, 0), (95, 92)], [(30, 0), (31, 28)], [(2047, 0), (4094, 4092)], [(top, 0), (top - 1, 512)]):
        lane_states = states(values)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        want = old(lane_states)
        for lane, (g_rows, w_rows) in enumerate(zip(traced, want)):
            for row, (g, w) in enumerate(zip(g_rows, w_rows)):
                _compare(g, w, f"traced ctx {context} {values} lane {lane} row {row}")
            _release(w_rows)
    ttnn.release_trace(mesh, tid)

    if os.environ.get("D44_TIMING") == "1":
        for lanes in (1, 2):
            lane_states = states([(5000, 0), (7001, 0)][:lanes])
            for name, fn in (("chain", old), ("fused", new)):
                reps = 8
                for rows in fn(lane_states):
                    _release(rows)
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                for _ in range(reps):
                    for rows in fn(lane_states):
                        _release(rows)
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ts = []
                for _ in range(20):
                    t = time.perf_counter()
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t) * 1e6 / reps)
                ttnn.release_trace(mesh, tid)
                ts.sort()
                print(f"\nD44DERIVE ctx {context} B={lanes} {name} {ts[len(ts) // 2]:.1f} us/pass load "
                      f"{open('/proc/loadavg').read().split()[:3]}")
