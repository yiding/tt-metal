# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The paged QSA pool programs (ttnn/fused/qsa_pages, M4 W16b) against host references, on the 1 x QWEN38_TP mesh.

kv_page_scatter at starts near a page end (R11: a slab that straddles a page boundary, P mod bs near bs), host and
device starts, traced with the position rewritten between replays; index_page_fill straddling an index block;
copy_blocks / zero_blocks; state_to_block / block_to_state round trips; the composed id translation.  Data movement
only, so the file runs on the simulator (TT_METAL_SIMULATOR=libttsim_bh.so / _x2 at QWEN38_TP=1 / 2)."""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
    download_shards,
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages as qp
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import KV_ROW_WIDTH

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
TRACED = {**MESH_PARAMS, "trace_region_size": 1_000_000}
BF16, U32, I32, RM, TILE = ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
BLOCKS = 6  # pool blocks incl. the null block 0


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _table(ids, width=qp.PAGE_TABLE_ALIGN):
    host = torch.zeros(1, 1, qp.PAGE_TABLE_ROWS, width, dtype=torch.int32)
    host[0, 0, :, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return host


def _scalar(mesh, value):
    return upload(mesh, torch.full((1, 1, 1, 1), value, dtype=torch.int64), U32, layout=RM)


def _bf16_rows(rows, width, seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.randn(1, 1, rows, width, generator=rng).to(torch.bfloat16)


def _scatter_reference(pool, src, ids, start, rows, page_size, src_row0=0):
    out = pool.clone()
    for t in range(-(-rows // 32) * 32):
        d = start + t
        out[0, 0, ids[d // page_size] * page_size + d % page_size] = src[0, 0, src_row0 + t]
    return out


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize(
    "page_size,start,rows",
    [
        (128, 96, 128),  # straddles at 128: 32 rows in page 0, 96 in page 1
        (128, 0, 256),  # two whole pages
        (256, 224, 64),  # P mod bs = bs - 32: one group each side
        (256, 128, 384),  # three pages
        (512, 480, 32),  # one group, the last of a page
    ],
)
def test_kv_page_scatter(mesh_device, page_size, start, rows):
    width = KV_ROW_WIDTH
    ids = [3, 5, 1, 4, 2]  # logical page j -> pool block ids[j] (block 0 is null, never named)
    pool_host = _bf16_rows(BLOCKS * page_size, width, 1)
    src_host = _bf16_rows(rows + 64, width, 2)
    owned = []
    try:
        pool = upload(mesh_device, pool_host, BF16, layout=RM)
        src = upload(mesh_device, src_host, BF16, layout=RM)
        table = upload(mesh_device, _table(ids), I32, layout=RM)
        owned += [pool, src, table]
        # host start, src row offset 32
        qp.kv_page_scatter(src, pool, table, rows=rows, page_size=page_size, start=start, src_row0=32)
        expected = _scatter_reference(pool_host, src_host, ids, start, rows, page_size, src_row0=32)
        assert_tensors_equal(download_replica(pool), expected, "host start")
        # device start, captured once, the position rewritten between replays (trace safe)
        position = _scalar(mesh_device, start)
        owned.append(position)
        # eager first (compiles the DEVICE_POSITION program: a trace capture cannot load new binaries)
        qp.kv_page_scatter(src, pool, table, rows=rows, page_size=page_size, position=position)
        expected = _scatter_reference(expected, src_host, ids, start, rows, page_size)
        assert_tensors_equal(download_replica(pool), expected, "device start, eager")
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            qp.kv_page_scatter(src, pool, table, rows=rows, page_size=page_size, position=position)
        finally:
            ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        try:
            for replay_start in (start, start - 32 if start >= 32 else start + 32, 0):
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(
                        torch.full((1, 1, 1, 1), replay_start, dtype=torch.int64).to(torch.uint32),
                        dtype=U32,
                        layout=RM,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device) if TP_SIZE > 1 else None,
                    ),
                    position,
                )
                ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
                expected = _scatter_reference(expected, src_host, ids, replay_start, rows, page_size)
                assert_tensors_equal(download_replica(pool), expected, f"device start {replay_start}")
        finally:
            ttnn.release_trace(mesh_device, trace)
        # the composed reference lands the same rows
        qp.kv_page_scatter_composed(src, pool, table, rows=rows, page_size=page_size, start=start, src_row0=64)
        expected = _scatter_reference(expected, src_host, ids, start, rows, page_size, src_row0=64)
        assert_tensors_equal(download_replica(pool), expected, "composed")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("page_size,start,tile_rows", [(128, 128, 3), (256, 128, 4), (512, 1408, 3), (2048, 0, 2)])
def test_index_page_fill(mesh_device, page_size, start, tile_rows):
    ids = [2, 5, 1, 3, 4]
    block_rows = page_size // 4
    pool_host = _bf16_rows(BLOCKS * block_rows, 128, 3).reshape(BLOCKS, 1, block_rows, 128)
    src_host = _bf16_rows(tile_rows * 32, 128, 4)
    owned = []
    try:
        pool = upload(mesh_device, pool_host, BF16, layout=TILE)
        src = upload(mesh_device, src_host, BF16, layout=TILE)
        table = upload(mesh_device, _table(ids), I32, layout=RM)
        position = _scalar(mesh_device, start)
        owned += [pool, src, table, position]
        qp.index_page_fill(src, pool, table, position, page_size=page_size)
        expected = pool_host.clone()
        for r in range(tile_rows * 32):
            logical = start // 4 + r
            expected[ids[logical // block_rows], 0, logical % block_rows] = src_host[0, 0, r]
        assert_tensors_equal(download_replica(pool), expected, "index fill")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("page_size", [128, 2048])
def test_copy_and_zero_blocks(mesh_device, page_size):
    width = KV_ROW_WIDTH
    kv_host = _bf16_rows(BLOCKS * page_size, width, 5)
    index_host = _bf16_rows(BLOCKS * page_size // 4, 128, 6).reshape(BLOCKS, 1, page_size // 4, 128)
    owned = []
    try:
        kv = upload(mesh_device, kv_host, BF16, layout=RM)
        index = upload(mesh_device, index_host, BF16, layout=TILE)
        owned += [kv, index]
        qp.copy_blocks(kv, index, [(1, 4), (2, 5), (3, 3)], page_size=page_size)
        qp.zero_blocks(kv, index, [2], page_size=page_size)
        kv_expected, index_expected = kv_host.clone(), index_host.clone()
        for src, dst in ((1, 4), (2, 5)):
            kv_expected[0, 0, dst * page_size : (dst + 1) * page_size] = kv_host[0, 0, src * page_size : (src + 1) * page_size]
            index_expected[dst] = index_host[src]
        kv_expected[0, 0, 2 * page_size : 3 * page_size] = 0
        index_expected[2] = 0
        assert_tensors_equal(download_replica(kv), kv_expected, "kv pool")
        assert_tensors_equal(download_replica(index), index_expected, "index pool")
        with pytest.raises(ValueError, match="both a dst and a src"):
            qp.copy_blocks(kv, index, [(1, 2), (2, 3)], page_size=page_size)
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_state_block_round_trip(mesh_device):
    page_size = 512
    kv_host = _bf16_rows(BLOCKS * page_size, KV_ROW_WIDTH, 7)
    state_host = torch.randn(2, 3, 64, 128).to(torch.float32)
    owned = []
    try:
        kv = upload(mesh_device, kv_host, BF16, layout=RM)
        state = upload(mesh_device, state_host, ttnn.float32, layout=TILE)
        back = upload(mesh_device, torch.zeros_like(state_host), ttnn.float32, layout=TILE)
        owned += [kv, state, back]
        qp.state_to_block(state, kv, 3, page_size=page_size, byte_offset=KV_ROW_WIDTH * 2 * 4, src_batch_index=1)
        qp.block_to_state(kv, back, 3, page_size=page_size, byte_offset=KV_ROW_WIDTH * 2 * 4, dst_batch_index=0)
        got = download_replica(back)
        assert_tensors_equal(got[0], state_host[1], "batch row 1 through block 3 into batch row 0")
        assert_tensors_equal(got[1], torch.zeros_like(state_host[1]), "batch row 1 untouched")
        # block 3 now holds float32 bytes read as bf16 (NaN patterns among them): compare the pool's bits
        for device, pool in enumerate(download_shards(kv)):
            assert_tensors_equal(
                pool[0, 0, : 3 * page_size].view(torch.int16),
                kv_host[0, 0, : 3 * page_size].view(torch.int16),
                f"other blocks, device {device}",
            )
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
# 12: a partial second core row of the grid; 130: more rows than the 8 x 8 grid (two rounds)
@pytest.mark.parametrize("rows", [1, 12, 32, 40, 130])
def test_paged_rows_composed(mesh_device, rows):
    page_size = 128
    ids = [3, 5, 1, 4, 2]
    rng = torch.Generator().manual_seed(8)
    values = torch.randint(0, len(ids) * page_size, (1, 1, rows, 2080), generator=rng)
    values[..., -33:] = qp.MASKED_ID
    owned = []
    try:
        device_values = upload(mesh_device, values, U32, layout=RM)
        table = upload(mesh_device, _table(ids), I32, layout=RM)
        owned += [device_values, table]
        out = qp.paged_rows_composed(device_values, table, page_size)
        owned.append(out)
        expected = qsa_paged.translate_ids_host(values, ids, page_size)
        assert_tensors_equal(uint32_bits(download_replica(out)), uint32_bits(expected), "translated ids")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
def test_copy_blocks_keeps_the_pools_topologies(mesh_device):
    """The chain's pools: the KV pool pair-grouped (sharded on dim 1), the index pool replicated. generic_op stamps
    its output (the index pool) from the sharded KV pool; the launch must leave both as they were (M4 W14b: the
    replicated index pool took the KV pool's dim-1 shard and failed the generic state's contract)."""

    page_size = 128
    kv_host = _bf16_rows(BLOCKS * page_size, KV_ROW_WIDTH, 11).repeat(1, TP_SIZE, 1, 1)
    index_host = torch.randn(BLOCKS, 1, page_size // 4, 128).to(torch.bfloat16)
    owned = []
    try:
        kv = upload(mesh_device, kv_host, BF16, layout=RM, shard_dim=1)
        index = upload(mesh_device, index_host, BF16, layout=TILE)
        owned += [kv, index]
        before = [repr(t.tensor_topology()) for t in owned]
        qp.copy_blocks(kv, index, [(1, 4), (qp.ZERO_SOURCE, 0)], page_size=page_size)
        assert [repr(t.tensor_topology()) for t in owned] == before
        index_expected = index_host.clone()
        index_expected[4], index_expected[0] = index_host[1], 0
        assert_tensors_equal(download_replica(index), index_expected, "index pool")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("page_size", [128, 2048])
def test_rebind_passes_move_any_permutation(mesh_device, page_size):
    """M4 W29: vLLM's resident rebind on a two-layer paged chain (the KV pool pair-grouped on dim 1, the index pool
    replicated, as the chain's): the copy compiled once by ``warm_copies``, then with program cache misses forbidden
    the reversed order vLLM hands a continuation, a 3-cycle + 2-cycle + chain, through the null block alone and
    through spares.  Every page lands bit-identical, every other block outside the request and its temporaries
    keeps its bytes, and the null block ends zero."""

    blocks = 12
    layers = []
    owned = []
    try:
        for seed in range(2):
            kv_host = _bf16_rows(blocks * page_size, KV_ROW_WIDTH, 20 + seed).repeat(1, TP_SIZE, 1, 1)
            index_host = _bf16_rows(blocks * page_size // 4, 128, 30 + seed).reshape(blocks, 1, page_size // 4, 128)
            kv = upload(mesh_device, kv_host, BF16, layout=RM, shard_dim=1)
            index = upload(mesh_device, index_host, BF16, layout=TILE)
            owned += [kv, index]
            layers.append([kv_host, index_host, kv, index])
        chain = qsa_paged.Qwen38QSAPagedChain(SimpleNamespace(page_size=page_size), page_table=None)
        chain.pools = {seed: (None, SimpleNamespace(kv=kv, index=index)) for seed, (_, _, kv, index) in enumerate(layers)}
        chain.warm_copies()
        for layer in layers:
            layer[0][0, :, :page_size] = 0
            layer[1][0] = 0
        cases = [
            ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], ()),  # vLLM's continuation order, the null block only
            ([1, 2, 3, 4, 5], [5, 4, 3, 2, 1], (8, 9, 10)),  # with spares
            ([1, 2, 3, 4, 5, 6], [2, 3, 1, 5, 4, 11], ()),  # a 3-cycle, a 2-cycle, a chain (6 -> 11)
            ([1, 2, 3, 4], [4, 1, 2, 3], (7,)),  # one 4-cycle
        ]
        mesh_device.set_program_cache_misses_allowed(False)
        try:
            for old, new, spares in cases:
                passes = qsa_paged.rebind_passes(old, new, len(old), spares=spares)
                chain.copy_passes(passes)
                ttnn.synchronize_device(mesh_device)
                for kv_host, index_host, kv, index in layers:
                    kv_was, index_was = kv_host.clone(), index_host.clone()
                    for src, dst in zip(old, new):
                        kv_host[0, :, dst * page_size : (dst + 1) * page_size] = kv_was[
                            0, :, src * page_size : (src + 1) * page_size
                        ]
                        index_host[dst] = index_was[src]
                    kv_got = torch.cat(download_shards(kv), dim=1)
                    index_got = download_replica(index)
                    for spare in spares:  # free blocks: whatever passed through them
                        kv_host[0, :, spare * page_size : (spare + 1) * page_size] = kv_got[
                            0, :, spare * page_size : (spare + 1) * page_size
                        ]
                        index_host[spare] = index_got[spare]
                    label = f"{old} -> {new} spares {spares}"
                    assert_tensors_equal(kv_got.view(torch.int16), kv_host.view(torch.int16), f"kv pool {label}")
                    assert_tensors_equal(index_got.view(torch.int16), index_host.view(torch.int16), f"index {label}")
        finally:
            mesh_device.set_program_cache_misses_allowed(True)
    finally:
        _free(owned)
