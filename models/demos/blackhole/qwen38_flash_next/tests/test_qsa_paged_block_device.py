# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The PAGED forms of the fused QSA decode programs (M4 W16b) against their flat forms, bitwise.

Each paged program runs on a pool whose blocks hold the flat cache's pages under a reversed block map (logical page j in
pool block n - j, block 0 the null block), so a translation that is skipped or wrong lands in the wrong block. The
check is the flat program's result permuted into the pool: index_tail (compressed row -> index pool tile row),
main_tail (the 32-row KV group -> KV pool rows) and selection_row (token ids -> pool rows, sentinel kept), each also
replayed from a trace. Data movement plus the tails' compute, so the file runs on the simulator too."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    assert_shards_equal,
    assert_tensors_equal,
    download_replica,
    download_shards,
    replay_trace,
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_block_device import (
    BLOCKS,
    KV_ROWS,
    MESH_PARAMS,
    POSITION,
    TAIL_POSITIONS,
    _norm_row,
    _position_rows,
    _projection,
    _rope_row,
    _tail_position,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa, qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

TRACED = {**MESH_PARAMS, "trace_region_size": 2_000_000}
BF16, U32, I32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
PAGE_SIZES = (128, 2048)


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _paging(page_size):
    """KV_ROWS tokens in KV_ROWS / page_size logical pages, pool blocks 1 .. n in reverse (block 0 null)."""

    paging = qsa_paged.paging_for(KV_ROWS, page_size=page_size)
    ids = qsa_paged.chain_block_ids(paging)
    return paging, ids


def _to_pool(flat_rows, ids, rows_per_block, blocks, filler):
    """[1, 1, n * rows_per_block, W] flat rows -> [blocks * rows_per_block, W] pool rows (unmapped blocks: filler)."""

    width = flat_rows.shape[-1]
    pool = filler.reshape(blocks * rows_per_block, width).clone()
    for j, block in enumerate(ids):
        pool[block * rows_per_block : (block + 1) * rows_per_block] = flat_rows[0, 0, j * rows_per_block : (j + 1) * rows_per_block]
    return pool


def _table(mesh, paging, ids):
    return upload(mesh, qsa_paged.page_table_host(paging, ids), I32, layout=RM)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("page_size", PAGE_SIZES)
@pytest.mark.parametrize("position", TAIL_POSITIONS)
def test_index_tail_paged(mesh_device, page_size, position):
    mesh, rng = mesh_device, torch.Generator().manual_seed(1961 + position)
    paging, ids = _paging(page_size)
    block_rows = page_size // 4
    owned = []
    try:
        index_q_ws, more = _projection(mesh, rng, qb.LOCAL_INDEX_HEADS * qb.INDEX_HEAD_DIM)
        owned += more
        raw_key_ws, more = _projection(mesh, rng, qb.INDEX_HEAD_DIM)
        owned += more
        pos, more = _tail_position(mesh, position, BLOCKS)
        owned += more
        norms = [_norm_row(mesh, rng, qb.INDEX_HEAD_DIM) for _ in range(2)]
        ropes = [_rope_row(mesh, rng) for _ in range(4)]
        owned += [*norms, *ropes]
        ring_host = torch.randn(1, 1, 32, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16)
        flat_host = torch.randn(1, 1, BLOCKS + 32, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16)
        filler = torch.randn(paging.num_pages, 1, block_rows, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16)
        pool_host = _to_pool(flat_host, ids, block_rows, paging.num_pages, filler)
        table = _table(mesh, paging, ids)
        ring, flat = upload(mesh, ring_host, BF16), upload(mesh, flat_host, BF16)
        owned += [table, ring, flat]
        want_out = qb.index_tail(index_q_ws, raw_key_ws, pos, *norms, *ropes, ring, flat)
        owned.append(want_out)
        want = [download_shards(t) for t in (want_out, ring)]
        flat_after = download_shards(flat)
        want_pool = [_to_pool(f, ids, block_rows, paging.num_pages, filler) for f in flat_after]
        assert not torch.equal(flat_after[0], flat_host), "the flat program wrote nothing"

        ring = upload(mesh, ring_host, BF16)
        pool = upload(mesh, pool_host.reshape(paging.num_pages, 1, block_rows, qb.INDEX_HEAD_DIM), BF16)
        owned += [ring, pool]

        def run():
            return (
                qb.index_tail(
                    index_q_ws, raw_key_ws, pos, *norms, *ropes, ring, pool, page_table=table, page_size=page_size
                ),
            )

        def check(outputs):
            assert_shards_equal(outputs[0], want[0], f"index query, P={position}, bs={page_size}")
            for device, (got, pool_want) in enumerate(zip(download_shards(pool), want_pool, strict=True)):
                got = got.reshape(-1, qb.INDEX_HEAD_DIM)
                assert_tensors_equal(got, pool_want, f"index pool, P={position}, bs={page_size}, device {device}")

        outputs = run()
        owned.extend(outputs)
        check(outputs)
        assert_shards_equal(ring, want[1], f"ring, P={position}")
        replay_trace(mesh, run, check, owned)
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("page_size", PAGE_SIZES)
@pytest.mark.parametrize("position", TAIL_POSITIONS)
def test_main_tail_paged(mesh_device, page_size, position):
    mesh, rng = mesh_device, torch.Generator().manual_seed(1971 + position)
    paging, ids = _paging(page_size)
    owned = []
    try:
        projections = []
        for width in (qb.QG_WIDTH, qb.V_WIDTH, qb.V_WIDTH):
            shard, more = _projection(mesh, rng, width)
            projections.append(shard)
            owned += more
        pos, more = _tail_position(mesh, position, BLOCKS)
        owned += more
        norms = [_norm_row(mesh, rng, qb.HEAD_DIM) for _ in range(2)]
        ropes = [_rope_row(mesh, rng) for _ in range(2)]
        owned += [*norms, *ropes]
        staging_host = torch.randn(1, 1, 32, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)
        flat_host = torch.randn(1, 1, KV_ROWS, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)
        filler = torch.randn(paging.num_pages * page_size, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)
        pool_host = _to_pool(flat_host, ids, page_size, paging.num_pages, filler)
        table = _table(mesh, paging, ids)
        staging, flat = upload(mesh, staging_host, BF16), upload(mesh, flat_host, BF16, layout=RM)
        owned += [table, staging, flat]
        want_out = qb.main_tail(*projections, pos, *norms, *ropes, staging, flat)
        owned.append(want_out)
        want = [download_shards(t) for t in (want_out, staging)]
        want_pool = [_to_pool(f, ids, page_size, paging.num_pages, filler) for f in download_shards(flat)]

        staging = upload(mesh, staging_host, BF16)
        pool = upload(mesh, pool_host.reshape(1, 1, -1, qb.KV_WIDTH), BF16, layout=RM)
        owned += [staging, pool]

        def run():
            return (
                qb.main_tail(*projections, pos, *norms, *ropes, staging, pool, page_table=table, page_size=page_size),
            )

        def check(outputs):
            assert_shards_equal(outputs[0], want[0], f"sparse query, P={position}, bs={page_size}")
            for device, (got, pool_want) in enumerate(zip(download_shards(pool), want_pool, strict=True)):
                got = got.reshape(-1, qb.KV_WIDTH)
                assert_tensors_equal(got, pool_want, f"KV pool, P={position}, bs={page_size}, device {device}")

        outputs = run()
        owned.extend(outputs)
        check(outputs)
        assert_shards_equal(staging, want[1], f"staging, P={position}")
        replay_trace(mesh, run, check, owned)
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("page_size", PAGE_SIZES)
@pytest.mark.parametrize("rows", [1, 32, 40])
def test_selection_row_paged(mesh_device, page_size, rows):
    """table_step 0 (the B=1 chain and its slabs): every row through table row 0."""

    paging, ids = _paging(page_size)
    constants = qsa.qsa_row_constants()
    keep, fill = (_position_rows(rows, name) for name in ("row_keep_bits", "row_fill"))
    complete = POSITION // qsa.COMPRESS_RATIO
    rng = torch.Generator().manual_seed(1931 + rows)
    block_ids = torch.stack([torch.randperm(complete, generator=rng)[: qsa.BLOCK_TOPK] for _ in range(rows)])
    block_ids = block_ids.reshape(1, 1, rows, qsa.BLOCK_TOPK)
    owned = []
    try:
        table = _table(mesh_device, paging, ids)
        sentinel = upload(mesh_device, constants["sentinel_pad"], U32, layout=RM)
        inputs = [upload(mesh_device, h, U32, layout=RM) for h in (block_ids, constants["block_offsets"], keep, fill)]
        owned += [table, sentinel, *inputs]
        flat = qb.selection_row(inputs[0], sentinel, *inputs[1:])
        owned.append(flat)
        want = qsa_paged.translate_ids_host(uint32_bits(download_replica(flat)), ids, page_size)
        assert (uint32_bits(download_replica(flat)) == qsa_paged.MASKED_ID).any(), "no sentinel to keep"

        def run():
            return (qb.selection_row(inputs[0], sentinel, *inputs[1:], page_table=table, page_size=page_size),)

        def check(outputs):
            assert_tensors_equal(uint32_bits(download_replica(outputs[0])), want, f"rows={rows}, bs={page_size}")

        outputs = run()
        owned.extend(outputs)
        check(outputs)
        replay_trace(mesh_device, run, check, owned)
    finally:
        _free(owned)
