# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slab's fused QSA selection inputs (``ttnn/fused/qsa_slab``, W33) against the chain they replace, bitwise:

- ``select`` vs ``_derive_keep_fill`` (derive_qsa_chunk_inputs' row_keep_bits / row_fill) + the expansion
  (``qsa_slab.select_composed``: _sparse_indices_slab before W33) + ``qsa_pages.paged_rows_composed`` on a paged state;
- ``block_mask`` vs ``slab_block_mask`` on ``_derive_slab_tile_inputs``' complete-block column, full and narrowed
  score widths (the chain's +0.0 / bf16(INDEXER_MASK_VALUE) bits);

at 2048 / 1024 / 512 slab rows, slab positions from 0 to past the 512-block top-k (the tail rows), flat and paged.
Data movement plus the chain's ttnn ops, so it runs on hardware or the simulator.

TP2 (W39): ``score_merge_slab`` (both index head pairs scored on each device off the all-gathered query, then the pair
add and the mask add in one program) vs the chain's local scores, ``_sum_pair_by_gather`` and mask add on the real
indexer, and vs its composed form on partials with special values.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_qsa_slab_device.py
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
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages, qsa_slab
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
U32, I32, RM = ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
BLOCKS = 8192  # the 32k build's allocated compressed blocks


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _bits16(tensor):
    return download_replica(tensor).view(torch.int16)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "rows, position, page_size",
    [
        (2048, 0, 0),
        (2048, 2048, 0),
        (2048, 6144, 2048),  # the top-k saturates mid-slab (complete blocks pass 512)
        (2048, 30720, 2048),
        (512, 512, 0),
        (512, 29696, 1024),
        (1024, 128, 128),
    ],
)
def test_qsa_slab_bitwise(mesh_device, rows, position, page_size):
    if TP_SIZE not in tp_admitted(qsa_slab.NAME):
        pytest.skip(f"qsa_slab is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh.get_device_ids()))
    constants = qsa.Qwen38TTNNQSAChunkConstants.build(mesh, contract, BLOCKS, rows=rows)
    generator = torch.Generator().manual_seed(9100 + rows + position + page_size)
    context = position + rows
    owned = []
    try:
        device_position = upload(mesh, torch.full((1, 1, 1, 1), position, dtype=torch.int64), U32, layout=RM)
        owned.append(device_position)
        # top-k block ids: any block before the slab's end (the chain's ids are below the row's complete count)
        ids_host = torch.randint(0, max(1, context // 4), (1, 1, rows, qsa_slab.BLOCK_TOPK), generator=generator)
        block_ids = upload(mesh, ids_host, U32, layout=RM)
        owned.append(block_ids)
        table = None
        if page_size:
            entries = -(-context // page_size)
            width = max(qsa_pages.PAGE_TABLE_ALIGN, -(-entries // qsa_pages.PAGE_TABLE_ALIGN) * qsa_pages.PAGE_TABLE_ALIGN)
            host_table = torch.zeros(1, 1, qsa_pages.PAGE_TABLE_ROWS, width, dtype=torch.int32)
            host_table[0, 0, :, :entries] = (torch.randperm(entries, generator=generator) + 1).to(torch.int32)
            table = upload(mesh, host_table, I32, layout=RM)
            owned.append(table)

        # the chain
        keep, fill = qsa._derive_keep_fill(device_position, constants)
        owned += [keep, fill]
        chain = qsa_slab.select_composed(
            block_ids, keep, fill, constants.block_offsets_rows, constants.sentinel_pad_rows
        )
        if table is not None:
            logical = chain
            chain = qsa_pages.paged_rows_composed(logical, table, page_size)
            ttnn.deallocate(logical)
        owned.append(chain)
        fused = qsa_slab.select(block_ids, device_position, table, page_size)
        owned.append(fused)
        label = f"TP{TP_SIZE} rows {rows} P {position} page {page_size}"
        assert_tensors_equal(uint32_bits(download_replica(fused)), uint32_bits(download_replica(chain)), f"{label} select")

        _, complete_col = qsa._derive_slab_tile_inputs(device_position, constants)
        owned.append(complete_col)
        for width in (BLOCKS, 1024):
            arange = (
                constants.arange_blocks_row
                if width == BLOCKS
                else ttnn.slice(constants.arange_blocks_row, (0, 0, 0, 0), (1, 1, 1, width))
            )
            for start in range(0, rows, qsa.SLAB_SCORE_BLOCK_ROWS):
                chain_mask = qsa.slab_block_mask(complete_col, arange, start, qsa.INDEXER_MASK_VALUE)
                fused_mask = qsa_slab.block_mask(
                    device_position, start, qsa.SLAB_SCORE_BLOCK_ROWS, width, qsa.INDEXER_MASK_VALUE
                )
                expected = _bits16(chain_mask)
                assert_tensors_equal(_bits16(fused_mask), expected, f"{label} mask width {width} start {start}")
                if start == 0 and width == BLOCKS:
                    values = sorted(set(expected.flatten().tolist()))
                    logger.info(f"{label}: chain mask bit patterns {[hex(v & 0xFFFF) for v in values]}")
                _free([chain_mask, fused_mask])
            if width != BLOCKS:
                ttnn.deallocate(arange)
        logger.info(f"{label}: select and masks bitwise the chain")

        if os.environ.get("QWEN38_QSA_SLAB_TIMING") == "1":
            for name, run in (
                (
                    "chain",
                    lambda: qsa_slab.select_composed(
                        block_ids, keep, fill, constants.block_offsets_rows, constants.sentinel_pad_rows
                    ),
                ),
                ("fused", lambda: qsa_slab.select(block_ids, device_position, table, page_size)),
            ):
                ttnn.synchronize_device(mesh)
                started = time.perf_counter()
                for _ in range(5):
                    ttnn.deallocate(run())
                ttnn.synchronize_device(mesh)
                logger.info(f"{label} select {name}: {1e3 * (time.perf_counter() - started) / 5:.2f} ms (wall)")
    finally:
        _free(owned)
        constants.deallocate()


def _local_partial_chain(index_query, cache, gate, config, start, width, bound):
    """One score block's local partial rows as _sparse_indices_slab's chain builds them: per query tile the local
    heads scored, cut to ``width``, the tiles concatenated."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    tiles = []
    for tile_start in range(start, start + qsa.SLAB_SCORE_BLOCK_ROWS, qsa.CHUNK_ROWS):
        query_tile = ttnn.slice(
            index_query,
            (0, 0, tile_start, 0),
            (1, qsa.INDEX_QUERY_HEADS_PER_DEVICE, tile_start + qsa.CHUNK_ROWS, qsa.INDEX_HEAD_DIM),
            memory_config=dram,
        )
        scores = ttnn.experimental.indexer_score_dsa(
            query_tile,
            cache,
            gate,
            chunk_start_idx=width,
            compute_kernel_config=config,
            seq_shard_axes=[qsa.STAGING_AXIS],
            **qsa._indexer_bound(bound),
        )
        tiles.append(ttnn.slice(scores, (0, 0, 0, 0), (1, 1, qsa.CHUNK_ROWS, width), memory_config=dram))
        _free([query_tile, scores])
    rows = ttnn.concat(tiles, dim=2, memory_config=dram)
    _free(tiles)
    return rows


def _pair_partials(gathered_query, cache, gate, config, start, width, bound):
    """The W39 form: per query tile both head pairs scored off the gathered query (A heads 0-1, B heads 2-3)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    heads = qsa.INDEX_QUERY_HEADS_PER_DEVICE
    partials = ([], [])
    for tile_start in range(start, start + qsa.SLAB_SCORE_BLOCK_ROWS, qsa.CHUNK_ROWS):
        for pair in range(2):
            query_tile = ttnn.slice(
                gathered_query,
                (0, pair * heads, tile_start, 0),
                (1, (pair + 1) * heads, tile_start + qsa.CHUNK_ROWS, qsa.INDEX_HEAD_DIM),
                memory_config=dram,
            )
            partials[pair].append(
                ttnn.experimental.indexer_score_dsa(
                    query_tile,
                    cache,
                    gate,
                    chunk_start_idx=width,
                    compute_kernel_config=config,
                    seq_shard_axes=[qsa.STAGING_AXIS],
                    **qsa._indexer_bound(bound),
                )
            )
            ttnn.deallocate(query_tile)
    return partials


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "rows, position, width, bounded",
    [
        (1024, 0, 1024, False),
        (512, 512, 2048, False),
        (1024, 6144, 8192, False),  # the 32k build's allocated row
        (1024, 6144, 4096, True),  # a narrowed score width, the indexer bounded at each block's top-k bound
        (512, 29696, 8192, True),
        (512, 130048, 33792, True),  # 33 chunks: the work split's uneven groups
    ],
)
def test_qsa_slab_score_bitwise(mesh_device, rows, position, width, bounded):
    """W39: the TP2 slab score block (qsa_slab.score_merge_slab on both head pairs scored off the all-gathered index
    query) against _sparse_indices_slab's chain (the local heads scored, the score rows' _sum_pair_by_gather, the
    block mask added), bitwise on the columns the top-k reads (every column unbounded; below the block's bound when
    the indexer is bounded: past it both forms read the indexer's unwritten columns). Then the composed form of the
    program on the same partials, every column."""

    if TP_SIZE not in tp_admitted(qsa_slab.SCORE_NAME):
        pytest.skip(f"qsa_slab_score is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9300 + rows + position + width)
    bf16 = ttnn.bfloat16
    config = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    owned = []
    try:
        device_position = upload(mesh, torch.full((1, 1, 1, 1), position, dtype=torch.int64), U32, layout=RM)
        cache = upload(mesh, torch.randn(1, 1, width + qsa.CHUNK_ROWS, qsa.INDEX_HEAD_DIM, generator=generator), bf16)
        query_host = torch.randn(1, qsa.INDEX_QUERY_HEADS, rows, qsa.INDEX_HEAD_DIM, generator=generator)
        index_query = upload(mesh, query_host, bf16, shard_dim=1)  # device d: heads 2d, 2d + 1
        gate = upload(
            mesh,
            torch.full((1, 1, ttnn.TILE_SIZE, qsa.INDEX_QUERY_HEADS_PER_DEVICE), qsa.INDEX_HEAD_DIM**-0.5),
            bf16,
        )
        owned += [device_position, cache, index_query, gate]
        gathered = ttnn.all_gather(index_query, dim=1, cluster_axis=qsa.TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        owned.append(gathered)
        label = f"TP{TP_SIZE} rows {rows} P {position} width {width} bounded {bounded}"
        for start in range(0, rows, qsa.SLAB_SCORE_BLOCK_ROWS):
            bound = (
                qsa.topk_search_bound(device_position, blocks=width, rows=start + qsa.SLAB_SCORE_BLOCK_ROWS)
                if bounded
                else None
            )
            columns = (
                qsa.topk_bound_value(position + start + qsa.SLAB_SCORE_BLOCK_ROWS - 1, width) if bounded else width
            )
            local = _local_partial_chain(index_query, cache, gate, config, start, width, bound)
            total = qsa._sum_pair_by_gather(local)
            mask = qsa_slab.block_mask(device_position, start, qsa.SLAB_SCORE_BLOCK_ROWS, width, qsa.INDEXER_MASK_VALUE)
            chain = ttnn.add(total, mask, memory_config=ttnn.DRAM_MEMORY_CONFIG, fast_and_approximate_mode=False)
            _free([total, mask])
            partials_a, partials_b = _pair_partials(gathered, cache, gate, config, start, width, bound)
            fused = qsa_slab.score_merge_slab(
                partials_a, partials_b, device_position, start, width, qsa.INDEXER_MASK_VALUE
            )
            composed = qsa_slab.score_merge_slab_composed(
                partials_a, partials_b, device_position, start, width, qsa.INDEXER_MASK_VALUE
            )
            fused_bits = _bits16(fused)
            assert_tensors_equal(
                fused_bits[..., :columns], _bits16(chain)[..., :columns], f"{label} start {start}: vs the chain"
            )
            assert_tensors_equal(fused_bits, _bits16(composed), f"{label} start {start}: vs the composed form")
            logger.info(f"{label} start {start}: {columns} of {width} columns bitwise the chain, all the composed form")
            _free([chain, fused, composed, *partials_a, *partials_b, bound])

        if os.environ.get("QWEN38_QSA_SLAB_TIMING") == "1":
            dram = ttnn.DRAM_MEMORY_CONFIG

            def chain_block():
                local = _local_partial_chain(index_query, cache, gate, config, 0, width, None)
                total = qsa._sum_pair_by_gather(local)
                mask = qsa_slab.block_mask(device_position, 0, qsa.SLAB_SCORE_BLOCK_ROWS, width, qsa.INDEXER_MASK_VALUE)
                out = ttnn.add(total, mask, memory_config=dram, fast_and_approximate_mode=False)
                _free([total, mask])
                return out

            def fused_block():
                a, b = _pair_partials(gathered, cache, gate, config, 0, width, None)
                out = qsa_slab.score_merge_slab(a, b, device_position, 0, width, qsa.INDEXER_MASK_VALUE)
                _free([*a, *b])
                return out

            for name, run in (("chain", chain_block), ("fused", fused_block)):
                ttnn.deallocate(run())
                ttnn.synchronize_device(mesh)
                started = time.perf_counter()
                for _ in range(5):
                    ttnn.deallocate(run())
                ttnn.synchronize_device(mesh)
                logger.info(f"{label} score block {name}: {1e3 * (time.perf_counter() - started) / 5:.2f} ms (wall)")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("position, start, width", [(0, 0, 1024), (4096, 512, 3072), (1280, 0, 2048)])
def test_qsa_slab_score_special_values_bitwise(mesh_device, position, start, width):
    """The program against its composed form on partials with the values the adds must carry bit for bit: signed
    zeros, denormals, +-inf, NaN, the bf16 extremes (with the hidden mask: overflow to -inf), on a wider indexer row
    (T = width + 32)."""

    if TP_SIZE not in tp_admitted(qsa_slab.SCORE_NAME):
        pytest.skip(f"qsa_slab_score is not admitted at TP{TP_SIZE}")
    mesh = mesh_device
    generator = torch.Generator().manual_seed(9400 + position + start + width)
    specials = torch.tensor(
        [0.0, -0.0, 1e-40, -1e-40, float("inf"), float("-inf"), float("nan"), 3.3895e38, -3.3895e38, 1.0, -1.0]
    ).to(torch.bfloat16)
    owned = []
    try:
        device_position = upload(mesh, torch.full((1, 1, 1, 1), position, dtype=torch.int64), U32, layout=RM)
        owned.append(device_position)
        partials = ([], [])
        for pair in range(2):
            for _ in range(qsa.SLAB_SCORE_BLOCK_ROWS // qsa.CHUNK_ROWS):
                host = torch.randn(1, 1, qsa.CHUNK_ROWS, width + qsa.CHUNK_ROWS, generator=generator).to(torch.bfloat16)
                pick = torch.rand(host.shape, generator=generator) < 0.25
                host[pick] = specials[torch.randint(0, len(specials), (int(pick.sum()),), generator=generator)]
                partials[pair].append(upload(mesh, host, ttnn.bfloat16, layout=RM))
        owned += [*partials[0], *partials[1]]
        fused = qsa_slab.score_merge_slab(*partials, device_position, start, width, qsa.INDEXER_MASK_VALUE)
        composed = qsa_slab.score_merge_slab_composed(*partials, device_position, start, width, qsa.INDEXER_MASK_VALUE)
        owned += [fused, composed]
        assert_tensors_equal(_bits16(fused), _bits16(composed), f"P {position} start {start} width {width}")
    finally:
        _free(owned)
