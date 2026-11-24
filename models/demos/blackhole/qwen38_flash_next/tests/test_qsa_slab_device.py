# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The slab's fused QSA selection inputs (``ttnn/fused/qsa_slab``, W33) against the chain they replace, bitwise:

- ``select`` vs ``_derive_keep_fill`` (derive_qsa_chunk_inputs' row_keep_bits / row_fill) + the expansion
  (``qsa_slab.select_composed``: _sparse_indices_slab before W33) + ``qsa_pages.paged_rows_composed`` on a paged state;
- ``block_mask`` vs ``slab_block_mask`` on ``_derive_slab_tile_inputs``' complete-block column, full and narrowed
  score widths (the chain's +0.0 / bf16(INDEXER_MASK_VALUE) bits);

at 2048 / 1024 / 512 slab rows, slab positions from 0 to past the 512-block top-k (the tail rows), flat and paged.
Data movement plus the chain's ttnn ops, so it runs on hardware or the simulator.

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
