# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D32: ``fused/greedy_tail.candidate_rows`` (``rows_scan`` + ``rows_merge``, the split verify's candidate rows under
``fused_candidates``, the default) on the device.

Bitwise against the host model: per row the top 32 in (value desc, id asc) order, values the bf16 widened to fp32, ids
rebased by the vocab-start tile. Against the ``ttnn.topk`` chain (``Qwen38TTNNLMHead.sampling_candidates``'s per-shard
pack, run here on the same logits): values lane for lane; ids equal after ordering by (value desc, id asc) except inside
a tie group at the 32nd place (ttnn.topk does not order equal values and picks its own boundary members).

Inputs: 1, 5, 7 (an odd item count: the last core's writer RISC idle) and 10 rows (head / tail at B=1, B*R at B=2);
random logits with planted ties at the top, inside the list and across the 32nd place; an all-negative row; a constant
row; widths from 16 tiles (one tile per group) to the TP shard. The simulator runs the host-model comparison only (it
does not run ttnn.topk).

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=1 TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_candidate_rows_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import LOCAL_VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

K = greedy_tail.CANDIDATES
SIM = bool(os.environ.get("TT_METAL_SIMULATOR"))


def _upload(mesh, host: torch.Tensor, dtype, layout):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _first(tensor) -> torch.Tensor:
    shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]
    for shard in shards[1:]:
        assert torch.equal(shard.view(torch.int32), shards[0].view(torch.int32)), "replicas differ"
    return shards[0]


def _logits(rows: int, width: int, seed: int) -> torch.Tensor:
    """bf16 [1,1,rows,width]: random rows with planted ties; row 1 all negative, row 2 constant (when present)."""

    g = torch.Generator().manual_seed(seed)
    host = (torch.randn((rows, width), generator=g) * 3).to(torch.bfloat16)
    for r in range(rows):
        if r == 1:
            host[r] = -(host[r].abs() + 0.5).to(torch.bfloat16)
            continue
        if r == 2:
            host[r] = 1.25
            continue
        top = float(host[r].float().max()) + 4.0
        perm = torch.randperm(width, generator=g)
        host[r, perm[:3]] = top  # a 3-way tie at the top
        host[r, perm[3:8]] = top - 1.0  # a tie group inside the list
        # a group of 40 at the next value: the list's 32nd place cuts it (8 + 40 > 32)
        host[r, perm[8:48]] = top - 2.0
    return host.reshape(1, 1, rows, width)


def _reference(host: torch.Tensor, start: int) -> torch.Tensor:
    """fp32 [rows, 2K]: per row the top K by (value desc, id asc), [values | ids + start]."""

    rows = host.shape[2]
    out = torch.zeros((rows, 2 * K), dtype=torch.float32)
    for r in range(rows):
        values = host[0, 0, r].float()
        values = torch.where(values == 0, torch.zeros_like(values), values)  # -0.0 -> +0.0 (the scan's key)
        order = torch.sort(-values, stable=True).indices[:K]  # ids ascending within equal values
        out[r, :K] = values[order]
        out[r, K:] = (order + start).float()
    return out


def _canonical(values: torch.Tensor, ids: torch.Tensor):
    order = torch.argsort(ids, stable=True)
    order = order[torch.sort(-values[order], stable=True).indices]
    return values[order], ids[order]


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "rows, width",
    [(1, 512), (1, LOCAL_VOCAB_SIZE), (5, LOCAL_VOCAB_SIZE), (7, LOCAL_VOCAB_SIZE), (10, LOCAL_VOCAB_SIZE)]
    + ([] if SIM else [(5, 4096), (32, LOCAL_VOCAB_SIZE)]),
)
def test_candidate_rows(mesh_device, rows: int, width: int) -> None:
    start = 124160
    host = _logits(rows, width, seed=rows * 1000 + width % 997)
    logits = _upload(mesh_device, host, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    vocab_start = _upload(mesh_device, torch.full((1, 1, 1, 1), float(start)), ttnn.float32, ttnn.TILE_LAYOUT)
    out = greedy_tail.candidate_rows(logits, vocab_start=vocab_start)
    actual = _first(out).reshape(rows, 2 * K)
    expected = _reference(host, start)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32)), (
        f"rows differ from the host model at {torch.nonzero(actual.view(torch.int32) != expected.view(torch.int32))[:8].tolist()}"
    )

    if SIM:  # the simulator does not run ttnn.topk (tensix_sfpconfig / sfploadmacro): the host model only
        for tensor in (logits, vocab_start, out):
            ttnn.deallocate(tensor)
        return
    # the topk chain on the same logits: values lane for lane, ids canonical except at the 32nd-place tie group
    values, ids = ttnn.topk(logits, K, dim=-1, largest=True, sorted=True)
    chain_values = _first(ttnn.typecast(values, ttnn.float32)).reshape(rows, K)
    chain_ids = _first(ttnn.typecast(ids, ttnn.float32)).reshape(rows, K) + start
    for r in range(rows):
        assert torch.equal(chain_values[r].view(torch.int32), actual[r, :K].view(torch.int32)), f"row {r} values"
        boundary = actual[r, K - 1]
        cv, ci = _canonical(chain_values[r], chain_ids[r])
        inside = cv != boundary
        assert torch.equal(ci[inside], actual[r, K:][inside]), f"row {r} ids outside the boundary group"
        assert torch.equal(torch.sort(ci).values, torch.sort(ci.unique()).values), f"row {r} chain ids repeat"
    for tensor in (logits, vocab_start, out, values, ids):
        ttnn.deallocate(tensor)
