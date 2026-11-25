# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""T5 (P10a): the TP2 slab score block in one program (``ttnn/fused/qsa_score_topk.score_block``) against the W39 form
it replaces (per query tile both head pairs scored by ``indexer_score_dsa``, then ``qsa_slab.score_merge_slab``),
bitwise on the columns the block top-k reads (below the block's bound; every column unbounded), flat and paged index
caches; then the block top-k's ids on both, equal.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_qsa_score_topk_device.py
``QWEN38_QSA_SCORE_TIMING=1`` adds wall timings per block (both forms).
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_score_topk
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

U32, RM = ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _bits16(tensor, columns):
    """Each device's bits below ``columns`` (past the bound neither form writes defined values: the indexer's
    tiles past kv_len and the fused writer's are left unwritten), replicas equal there."""

    shards = [shard[..., :columns].view(torch.int16) for shard in download_shards(tensor)]
    for device, shard in enumerate(shards[1:], start=1):
        assert_tensors_equal(shard, shards[0], f"replica on device {device} versus device 0")
    return shards[0]


def _paged_cache(mesh, host_cache, page_size, generator):
    """The flat ``[1, 1, rows, 128]`` cache as an index pool ``[pages, 1, page_size / 4, 128]`` with a shuffled table
    (row 0; entry 0 never used: vLLM's null block)."""

    block_rows = page_size // 4
    rows = host_cache.shape[2]
    blocks = -(-rows // block_rows)
    pages = blocks + 3
    order = torch.randperm(pages - 1, generator=generator)[:blocks] + 1
    pool = torch.randn(pages, 1, block_rows, 128, generator=generator)
    padded = torch.zeros(blocks * block_rows, 128)
    padded[:rows] = host_cache[0, 0]
    for b in range(blocks):
        pool[order[b], 0] = padded[b * block_rows : (b + 1) * block_rows]
    entries = -(-max(blocks, 16) // 16) * 16
    table = torch.zeros(1, 1, 32, entries, dtype=torch.int64)
    table[0, 0, 0, :blocks] = order
    return (
        upload(mesh, pool, ttnn.bfloat16),
        upload(mesh, table, ttnn.int32, layout=RM),
    )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "rows, position, width, bounded, page_size",
    [
        (512, 0, 1024, False, 0),
        (1024, 512, 2048, False, 0),
        (1024, 6144, 8192, False, 0),
        (1024, 6144, 4096, True, 0),
        (512, 29696, 8192, True, 0),
        (512, 130048, 33792, True, 0),
        (1024, 4096, 4096, True, 512),
        (512, 29696, 8192, True, 2048),
    ],
)
def test_qsa_score_block_bitwise(mesh_device, rows, position, width, bounded, page_size):
    if TP_SIZE not in tp_admitted(qsa_score_topk.SCORE_NAME):
        pytest.skip(f"{qsa_score_topk.SCORE_NAME} is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9500 + rows + position + width + page_size)
    bf16 = ttnn.bfloat16
    owned = []
    try:
        device_position = upload(mesh, torch.full((1, 1, 1, 1), position, dtype=torch.int64), U32, layout=RM)
        host_cache = torch.randn(1, 1, width + qsa.CHUNK_ROWS, qsa.INDEX_HEAD_DIM, generator=generator)
        if page_size:
            cache, table = _paged_cache(mesh, host_cache, page_size, generator)
        else:
            cache, table = upload(mesh, host_cache, bf16), None
        query_host = torch.randn(1, qsa.INDEX_QUERY_HEADS, rows, qsa.INDEX_HEAD_DIM, generator=generator)
        gathered = upload(mesh, query_host, bf16)
        gate = upload(
            mesh,
            torch.full((1, 1, ttnn.TILE_SIZE, qsa.INDEX_QUERY_HEADS_PER_DEVICE), qsa.INDEX_HEAD_DIM**-0.5),
            bf16,
        )
        owned += [device_position, cache, table, gathered, gate]
        label = f"rows {rows} P {position} width {width} bounded {bounded} page {page_size}"
        paged = {"page_table": table, "page_size": page_size} if page_size else {}
        for start in range(0, rows, qsa.SLAB_SCORE_BLOCK_ROWS):
            bound = (
                qsa.topk_search_bound(device_position, blocks=width, rows=start + qsa.SLAB_SCORE_BLOCK_ROWS)
                if bounded
                else None
            )
            columns = (
                qsa.topk_bound_value(position + start + qsa.SLAB_SCORE_BLOCK_ROWS - 1, width) if bounded else width
            )
            composed = qsa_score_topk.score_block_composed(
                gathered, cache, gate, device_position, start, width, qsa.INDEXER_MASK_VALUE, bound, **paged
            )
            fused = qsa_score_topk.score_block(
                gathered, cache, gate, device_position, start, width, qsa.INDEXER_MASK_VALUE, bound, **paged
            )
            fused_bits, composed_bits = _bits16(fused, columns), _bits16(composed, columns)
            diff = (fused_bits != composed_bits).sum().item()
            logger.info(f"{label} start {start}: {columns} columns, {diff} differing")
            assert_tensors_equal(fused_bits, composed_bits, f"{label} start {start}")
            topk = {"valid_length_tensor": bound} if bound is not None else {}
            ids_fused = ttnn.experimental.topk_large_indices(fused, k=qsa.BLOCK_TOPK, **topk)
            ids_composed = ttnn.experimental.topk_large_indices(composed, k=qsa.BLOCK_TOPK, **topk)
            assert torch.equal(download_replica(ids_fused), download_replica(ids_composed)), f"{label}: top-k ids"
            _free([fused, composed, ids_fused, ids_composed, bound])

        if os.environ.get("QWEN38_QSA_SCORE_TIMING") == "1":
            bound = qsa.topk_search_bound(device_position, blocks=width, rows=qsa.SLAB_SCORE_BLOCK_ROWS) if bounded else None
            for name, run in (("w39", qsa_score_topk.score_block_composed), ("fused", qsa_score_topk.score_block)):
                call = lambda: run(  # noqa: E731
                    gathered, cache, gate, device_position, 0, width, qsa.INDEXER_MASK_VALUE, bound, **paged
                )
                ttnn.deallocate(call())
                ttnn.synchronize_device(mesh)
                started = time.perf_counter()
                for _ in range(5):
                    ttnn.deallocate(call())
                ttnn.synchronize_device(mesh)
                logger.info(f"{label} score block {name}: {1e3 * (time.perf_counter() - started) / 5:.3f} ms (wall)")
            _free([bound])
    finally:
        _free(owned)
