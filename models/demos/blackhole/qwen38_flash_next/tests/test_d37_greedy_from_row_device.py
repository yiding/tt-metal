# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 item 2 on the device: ``sampler_tail``'s ``greedy_from_row`` form.

1. Host-built canonical candidate rows (planted ties within and across shards, signed zeros, tiny values where the
   owner tie-break rounds): the greedy policy's draw with no greedy tile is ``greedy_from_row_reference``'s id, and a
   sampled policy draws the same token with or without the greedy tile.
2. End to end on logits: the fused candidate rows (``greedy_tail.candidate_rows`` + the TP gather) through the
   from-row draw equal the fused greedy chain (``greedy_candidates`` + the gather + ``resolve``) row for row.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=1 TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest .../tests/test_d37_greedy_from_row_device.py
    (QWEN38_TP=2 with libttsim_bh_x2.so for the two-shard tie-break.)
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica, upload
from models.demos.blackhole.qwen38_flash_next.tests.test_d37_greedy_from_row_no_device import (
    SHARDS,
    _candidate_row,
    _cases,
    _chain_greedy,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TPCollectives
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2 import PASS_ROW_WIDTH

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

DRAFTS = 4
SAMPLED = ds.Qwen38DeviceSamplerPolicy(temperature=0.8, top_k=20, top_p=0.95, min_p=0.0)


def _token(lane) -> int:
    value = download_replica(lane).reshape(-1)
    assert value.numel() == 1, tuple(value.shape)
    return int(value[0])


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_greedy_from_row_draws(mesh_device):
    sampler = mds.Qwen38TTNNDraftSampler.allocate(mesh_device, drafts=DRAFTS, pass_row_width=PASS_ROW_WIDTH)
    owned = []
    try:
        width = 64
        cases = _cases(width)
        rows = [_candidate_row(case, width) for case in cases]
        expected = st.greedy_from_row_reference(torch.stack(rows))
        tile_lane = upload(mesh_device, torch.full((1, 1, 1, 1), 7.0), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        greedy_tile = sampler.greedy_tile(tile_lane)
        owned += [tile_lane, greedy_tile]
        for index, row_host in enumerate(rows):
            assert int(expected[index]) == _chain_greedy(cases[index], width)
            row = upload(mesh_device, row_host.reshape(1, 1, 1, -1), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            owned.append(row)
            sampler.write_decision(0, None, None)
            for j in range(DRAFTS):
                drawn = sampler.draw(row, None, j)
                assert _token(drawn) == int(expected[index]), f"row {index} greedy draw {j}"
                ttnn.deallocate(drawn)
            # a sampled policy ignores the greedy input: the same draw with and without the tile
            sampler.write_decision(0, SAMPLED, [(37 * index + 11 * j) % 4096 / 4096 for j in range(DRAFTS)])
            for j in range(DRAFTS):
                with_tile, without = sampler.draw(row, greedy_tile, j), sampler.draw(row, None, j)
                assert _token(with_tile) == _token(without), f"row {index} sampled draw {j}"
                ttnn.deallocate(with_tile)
                ttnn.deallocate(without)
        print(f"D37 greedy_from_row: {len(rows)} rows x {DRAFTS} draws equal the reference at TP {mds.TP_SIZE}")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        sampler.release()


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows, width", [(5, 512), (10, 1024)])
def test_greedy_from_row_matches_the_fused_chain(mesh_device, rows: int, width: int):
    """The fused candidate rows -> from-row draw vs the fused greedy chain on the same sharded logits."""

    tp = SHARDS
    g = torch.Generator().manual_seed(rows * 31 + width)
    host = (torch.randn((rows, tp * width), generator=g) * 2).to(torch.bfloat16)
    host[0, 3], host[0, width + 3 if tp > 1 else 9] = 20.0, 20.0  # a cross-shard tie at the maximum
    host[1] = -(host[1].abs() + 1).to(torch.bfloat16)
    host[1, 5], host[1, 2 * width - 1 if tp > 1 else 6] = -0.0, 0.0  # signed zeros as the maximum
    host[2] = 0.5
    shard = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)) if tp > 1 else None
    logits = ttnn.from_torch(host.reshape(1, 1, rows, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=shard)  # fmt: skip
    starts = torch.arange(tp, dtype=torch.float32) * width
    start_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 1)) if tp > 1 else None
    vocab_start = ttnn.from_torch(starts.reshape(1, tp, 1, 1), dtype=ttnn.float32,
                                  layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                  mesh_mapper=start_mapper)  # fmt: skip
    tie_break = upload(mesh_device, (torch.arange(tp, dtype=torch.float32) * 2.0**-16).reshape(1, 1, 1, tp),
                       ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
    vocab_starts = upload(mesh_device, starts.reshape(1, 1, 1, tp), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    collectives = TPCollectives()
    # the fused greedy chain
    _values, _indices, packed = greedy_tail.greedy_candidates(logits, packed_lanes=greedy_tail.PACKED_LANES_ROWS)
    gathered = collectives.all_gather(packed, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    token_row = greedy_tail.resolve(gathered, tie_break, vocab_starts)
    chain_lanes = download_replica(ttnn.to_layout(token_row, ttnn.ROW_MAJOR_LAYOUT)).reshape(-1)[:rows]
    # the candidate rows and the from-row draws
    shard_rows = greedy_tail.candidate_rows(logits, vocab_start=vocab_start)
    candidate = collectives.all_gather(shard_rows, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    host_rows = download_replica(candidate).reshape(rows, -1)
    sampler = mds.Qwen38TTNNDraftSampler.allocate(mesh_device, drafts=DRAFTS, pass_row_width=PASS_ROW_WIDTH)
    try:
        sampler.write_decision(0, None, None)
        for r in range(rows):
            row = ttnn.slice(candidate, (0, 0, r, 0), (1, 1, r + 1, int(candidate.shape[3])))
            drawn = sampler.draw(row, None, 0)
            assert _token(drawn) == int(chain_lanes[r]), f"row {r}: from-row {_token(drawn)} vs chain {chain_lanes[r]}"
            assert int(st.greedy_from_row_reference(host_rows[r : r + 1])[0]) == int(chain_lanes[r])
            assert int(chain_lanes[r]) == _chain_greedy(host[r], width), f"row {r}: the fused chain vs its model"
            ttnn.deallocate(drawn)
            ttnn.deallocate(row)
    finally:
        sampler.release()
    print(f"D37 greedy_from_row vs the fused greedy chain: {rows} rows at width {width} x TP {tp} equal")
