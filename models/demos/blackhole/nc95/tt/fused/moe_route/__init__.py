# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused MoE router tail (N6a): one single-core program after the router matmul.

    scores = sigmoid(logits); keys = scores + bias; top-k of keys (sorted); mask = keys >= the k-th key
    w = scores * mask; w = w * (1 / sum_row(w)) * scale                       (MoELayer.route, dense [1, 1, T, E_all])
    ids[s], ws[s] for slot s = t*k + j: this card's local expert id (else 0) and its weight (else 0)
                                                                            (experts_indexed's slot glue)

logits fp32 [1, 1, T, E_all] (T <= 16), bias fp32 [1, 1, 32, E_all] rows replicated (`replicate_rows`), card offset
uint32 row-major [1, 1, 1, 8] per device (`card_offsets`). Returns (w, ids uint16 row-major [1, 1, 1, S], ws fp32
[1, 1, S, 1]).
"""

from __future__ import annotations

import os
import struct

import torch
import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/moe_route/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
FP32, U32 = ttnn.float32, ttnn.uint32
MAX_ROWS = 16
# N18: the top-k scan split between the writer (expert tiles [0, EH)) and the reader ([EH, ET)), merged on the writer
# (bitwise the same top-k); SPLIT = the reader's share in tiles (0 = one scan on the writer, as before)
SPLIT = int(os.environ.get("NC95_ROUTE_SPLIT", "8"))


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def replicate_rows(w_host: torch.Tensor, mesh):
    w = w_host.float().reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous()
    return ttnn.from_torch(w, dtype=FP32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=ttnn.DRAM_MEMORY_CONFIG)


def card_offsets(mesh, tp: int, e_local: int):
    """uint32 row-major [1, 1, 1, 8] per device: word 0 = the device's first global expert id."""
    t = torch.zeros(tp, 1, 1, 8, dtype=torch.int32)
    t[:, 0, 0, 0] = torch.arange(tp, dtype=torch.int32) * e_local
    return ttnn.from_torch(t, dtype=U32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def run(logits, bias_rep, card_off, *, k: int, e_local: int, scale: float):
    mesh = logits.device()
    T = int(tuple(logits.shape)[-2])
    EA = int(tuple(logits.shape)[-1])
    assert T <= MAX_ROWS and EA % 32 == 0, (T, EA)
    ET = EA // 32
    S = T * k
    WST = (S + 31) // 32
    w = fp.allocate([1, 1, T, EA], FP32, ttnn.TILE_LAYOUT, mesh)
    ids = fp.allocate([1, 1, 1, S], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    ws = fp.allocate([1, 1, S, 1], FP32, ttnn.TILE_LAYOUT, mesh)
    sp = min(SPLIT, ET - 1) if SPLIT > 0 else 0
    defs = [("ROUTE_EH", str(ET - sp)), ("ROUTE_T", str(T)), ("ROUTE_K", str(k))] if sp else []
    core = ttnn.CoreCoord(0, 0)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    reader = fp.reader_kernel(READER, crs, [ET] + fp.accessor_args(logits) + fp.accessor_args(bias_rep),
                              [(core, [logits.buffer_address(), bias_rep.buffer_address()])], defines=defs)
    ids_bytes = (2 * S + 31) // 32 * 32
    w_cta = [T, ET, e_local, k, ids_bytes, WST]
    for t in (w, ids, ws, card_off):
        w_cta += fp.accessor_args(t)
    writer = fp.writer_kernel(WRITER, crs, w_cta, [(core, [w.buffer_address(), ids.buffer_address(),
                                                          ws.buffer_address(), card_off.buffer_address()])],
                              defines=defs)
    compute = fp.compute_kernel(COMPUTE, crs, [T, ET], [(core, [f32bits(scale)])], defs, fp32_dest=True,
                                unpack_to_dest_fp32=(0, 1, 2, 4, 9, 13, 14))
    tb = fp.TILE_BYTES[FP32]
    cbs = [fp.cb_descriptor(i, FP32, tb, n, crs) for i, n in
           ((0, ET), (1, ET), (2, ET), (3, ET), (4, 1), (5, ET), (6, 1), (7, 1), (8, 1), (9, 1), (11, WST), (13, ET), (14, ET))]
    cbs += [fp.cb_descriptor(10, U32, tb, 1, crs), fp.cb_descriptor(12, U32, tb, 1, crs)]
    if sp:
        cbs += [fp.cb_descriptor(15, FP32, tb, ET, crs), fp.cb_descriptor(16, U32, tb, 1, crs)]
    fp.run_program([logits, bias_rep, card_off, w, ids, ws], fp.program_descriptor([reader, writer, compute], cbs))
    for t in (w, ids, ws):
        t.update_tensor_topology(logits.tensor_topology())
    return w, ids, ws
