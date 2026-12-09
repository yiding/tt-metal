# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""DQ1: a verify pass's position inputs from one ``mtp_verify_derive`` program (``mtp_v2.verify_derive_lanes``, the
D44 program's verify form) against the per-lane op chain (``mtp_v2._split_prologue``'s: the position adds,
``rows_chunk``'s RoPE lookups, ``derive_qsa_verify_inputs``): every tensor the verify layers read, whole (all 32 rows
of every row tensor and tile), bitwise on every device. Coverage: R = 5 (MTP4) and R = 2 at every ``P % 32`` residue
(the clamped rows cross the KV block end), the compressed-block and 2048-row page boundaries, one to four lanes at
different positions and rotary shifts in one program, the derive into preallocated outputs (a split's prologue slot),
and trace replay with the host rewriting the lanes' positions. ``DQ1_TIMING=1`` prints traced times of both forms.

    QWEN38_FUSED_DEVICE_TEST=1 pytest tests/test_dq1_verify_derive_device.py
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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import draft_derive as fused_derive
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPETable

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

ROPE_DIM = 64
CHUNK_FIELDS = ("kv_block_start", "indexer_neg_mask", "row_keep_bits", "row_fill", "topk_valid_length")
VERIFY_FIELDS = ("pool_select", "kv_block_start_next", "live_neg_mask")
ROPE_FIELDS = ("cos", "sin", "block_start_cos", "block_start_sin")
CONTEXTS = tuple(int(c) for c in os.environ.get("DQ1_CONTEXTS", "32768,262144").split(","))
QUICK = os.environ.get("DQ1_QUICK") == "1"  # the simulator's subset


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
    g_rope, g_in = got
    w_rope, w_in = want
    for name in ROPE_FIELDS:
        _equal(getattr(g_rope, name), getattr(w_rope, name), f"{label}: rope.{name}")
    for name in CHUNK_FIELDS:
        _equal(getattr(g_in.chunk, name), getattr(w_in.chunk, name), f"{label}: chunk.{name}")
    assert len(g_in.chunk.block_index_i32) == len(w_in.chunk.block_index_i32) == qsa.VERIFY_COMPLETED_BLOCKS
    for i, (g, w) in enumerate(zip(g_in.chunk.block_index_i32, w_in.chunk.block_index_i32)):
        _equal(g, w, f"{label}: block_index_i32[{i}]")
    for name in VERIFY_FIELDS:
        _equal(getattr(g_in, name), getattr(w_in, name), f"{label}: {name}")
    assert g_in.position is w_in.position and g_in.rows_u32 is w_in.rows_u32, label  # references, as the chain's
    assert (g_in.single_row, g_in.rows, g_in.paged, g_in.chunk.rows) == (
        w_in.single_row,
        w_in.rows,
        w_in.paged,
        w_in.chunk.rows,
    ), label
    assert g_in.kv_read_indices is None and g_in.stage_keep is None and g_in.stage_b_select is None


def _release(pairs):
    for rope, inputs in pairs:
        rope.deallocate()
        inputs.deallocate()


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
@pytest.mark.parametrize("context", CONTEXTS)
@pytest.mark.parametrize("rows", [5, 2])
def test_dq1_verify_derive(mesh_device, context, rows, monkeypatch):
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(i) for i in mesh.get_device_ids()))
    blocks = context // 4
    pos_c = qsa.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    chunk_c = qsa.Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks)
    verify_c = qsa.Qwen38TTNNQSAVerifyConstants.build(mesh, contract, chunk_c, rows=rows)
    gen = torch.Generator().manual_seed(9001)
    tables = [
        ttnn.from_torch(torch.randn((1, 1, context, ROPE_DIM), generator=gen).to(torch.bfloat16), dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for _ in range(2)
    ]
    rope_table = Qwen38TTNNRoPETable(tables[0], tables[1], context, inverse_frequency=None, mesh_contract=contract)
    model = SimpleNamespace(rope_table=rope_table, qsa_position_constants=pos_c, paged_chain=None,
                            mesh_contract=contract)
    verify = SimpleNamespace(qsa_chunk_constants=chunk_c, qsa_verify_constants=verify_c, split=None)
    lane_positions = [Qwen38TTNNDevicePosition.allocate(mesh, contract, position=0, rope_shift=0) for _ in range(4)]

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
        monkeypatch.setattr(mtp_v2, "verify_derive_pass", lambda *a, **k: False)
        out = []
        for st in lane_states:
            _selectors, rope, inputs = mtp_v2._split_prologue(model, verify, st, catch_up=False)
            out.append((rope, inputs))
        monkeypatch.undo()
        return out

    def new(lane_states, into=None):
        return mtp_v2.verify_derive_lanes(model, [(verify, st, False) for st in lane_states], into=into)

    def check(lane_states, label):
        got, want = new(lane_states), old(lane_states)
        for lane, (g, w) in enumerate(zip(got, want)):
            _compare(g, w, f"{label} lane {lane}")
        _release(got)
        _release(want)

    base = 4096 + 32 * 5
    top = context - 40  # the chain reads RoPE rows P .. P + 31 (inside the table)
    lane_sets = []
    # B=1: every P % 32 residue (rows P .. P + R - 1 cross the 32-row block from residue 32 - R + 1)
    for r in range(0, 32, 7 if QUICK else 1):
        lane_sets.append([(base + r, 0)])
    # B=2..4: lanes at other residues / blocks / pages, with rotary shifts (S <= P & ~3)
    multi = [
        [(0, 0), (1, 0)],
        [(3, 0), (2046, 1024), (2045, 2044)],
        [(2048, 0), (4093, 8), (8189, 28), (31, 28)],
        [(20003, 0), (top - 2, 4096), (top, 6140), (127, 124)],
        [(28, 0), (29, 0), (30, 0), (2047, 2044)],
    ]
    lane_sets += multi[:2] if QUICK else multi
    for values in lane_sets:
        check(states(values), f"ctx {context} R {rows} P,S={values}")

    # into preallocated outputs (a split's prologue slot): the program writes the given tensors
    lane_states = states([(77, 0), (300, 8)])
    held = new(lane_states)
    into = [fused_derive.verify_outputs_of(rope, inputs) for rope, inputs in held]
    for values in ([(5000, 0), (6001, 4)], [(30, 0), (2047, 2044)]):
        lane_states = states(values)
        new(lane_states, into=into)
        want = old(lane_states)
        for lane, (g, w) in enumerate(zip(held, want)):
            _compare(g, w, f"into ctx {context} R {rows} {values} lane {lane}")
        _release(want)
    _release(held)

    # trace replay: one captured derive over three lanes, the host rewrites the positions between replays
    lane_states = states([(9, 0), (77, 8), (500, 0)])
    _release(new(lane_states))  # compile outside the trace
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    traced = new(lane_states)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    replays = [[(10, 0), (95, 92), (31, 0)], [(30, 0), (31, 28), (2047, 0)], [(top, 0), (top - 1, 512), (4094, 0)]]
    for values in replays[:1] if QUICK else replays:
        lane_states = states(values)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        want = old(lane_states)
        for lane, (g, w) in enumerate(zip(traced, want)):
            _compare(g, w, f"traced ctx {context} R {rows} {values} lane {lane}")
        _release(want)
    ttnn.release_trace(mesh, tid)

    if os.environ.get("DQ1_TIMING") == "1":
        for lanes in (1, 2, 4):
            lane_states = states([(5000, 0), (7001, 0), (9002, 0), (11003, 0)][:lanes])
            for name, fn in (("chain", old), ("fused", new)):
                reps = 8
                _release(fn(lane_states))
                tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                for _ in range(reps):
                    _release(fn(lane_states))
                ttnn.end_trace_capture(mesh, tid, cq_id=0)
                ts = []
                for _ in range(20):
                    t = time.perf_counter()
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    ts.append((time.perf_counter() - t) * 1e6 / reps)
                ttnn.release_trace(mesh, tid)
                ts.sort()
                print(f"\nDQ1DERIVE ctx {context} R {rows} B={lanes} {name} {ts[len(ts) // 2]:.1f} us/pass load "
                      f"{open('/proc/loadavg').read().split()[:3]}")
