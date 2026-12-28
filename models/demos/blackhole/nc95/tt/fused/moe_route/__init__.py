# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused MoE router tail (N6a): one program after the router matmul.

    scores = sigmoid(logits); keys = scores + bias; the ten best keys of each row, sorted
    w = score / (the sum of the row's ten) * scale                                                          (MoELayer.route)
    ids[s], ws[s] for slot s = t*k + j: this card's local expert id (else 0) and its weight (else 0)
                                                                            (experts_indexed's slot glue)

logits fp32 [1, 1, T, E_all] (T <= 16), bias fp32 [1, 1, 32, E_all] rows replicated (`replicate_rows`), card offset
uint32 row-major [1, 1, 1, 8] per device (`card_offsets`). Returns (ids uint16 row-major [1, 1, 1, S], ws fp32
[1, 1, S, 1]).

N38 expert cache (`remap=Remap(...)`): ids are the slots of this card's table row (NOT_CACHED -> id 0, weight 0) and the program also
fills the host record (`record_words`, `unpack_record`): the global ids, the slots' fp32 weights and the lat rows, for the cut's host
read.

The kernels are in safe Rust (rust.py).
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.fused.moe_route import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse

FP32, U32 = ttnn.float32, ttnn.uint32
MAX_ROWS = 16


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


NOT_CACHED = 0xFFFF


class Remap:
    """ROUTE_REMAP inputs: table uint16 row-major [1, rows, 512] per card (`expert_cache.card_rows` stacked per cached
    layer), its row for this layer, the persistent record (`record_words` uint32 row-major) and lat (bf16 TILE
    [1, 1, T, L], the down projection, computed before the route)."""

    __slots__ = ("table", "row", "record", "lat")

    def __init__(self, table, row: int, record, lat):
        self.table, self.row, self.record, self.lat = table, int(row), record, lat


def record_words(T: int, k: int, latent: int) -> int:
    """uint32 words of the host record for T rows (ids, weights, lat rows; padded to 32 bytes)."""
    return (2 * T * k + T * latent // 2 + 7) // 8 * 8


def unpack_record(words, T: int, k: int, latent: int):
    """record words (torch int32 / uint32 view, >= record_words) -> (global ids int64 [T, k], weights fp32 [T, k],
    lat bf16 [T, latent])."""
    w = words.reshape(-1).view(torch.int32)
    S = T * k
    ids = w[:S].to(torch.int64).reshape(T, k)
    ws = w[S : 2 * S].view(torch.float32).reshape(T, k)
    lat = w[2 * S : 2 * S + T * latent // 2].view(torch.bfloat16).reshape(T, latent)
    return ids, ws, lat


def run(logits, bias_rep, card_off, *, k: int, e_local: int, scale: float, remap: Remap | None = None):
    T, EA = (int(v) for v in tuple(logits.shape)[-2:])
    refuse("moe_route", rust.unsupported(k=k, experts=EA, rows=T))
    if remap is not None:
        L = int(tuple(remap.lat.shape)[-1])
        assert int(tuple(remap.lat.shape)[-2]) == T and remap.lat.dtype == ttnn.bfloat16, tuple(remap.lat.shape)
        assert int(tuple(remap.record.shape)[-1]) >= record_words(T, k, L), (tuple(remap.record.shape), T)
    return rust.run(logits, bias_rep, card_off, e_local=e_local, scale=scale, remap=remap)
