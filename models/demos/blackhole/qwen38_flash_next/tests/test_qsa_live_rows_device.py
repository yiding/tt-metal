# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D40 step A: the verify form's live-row score / selection (QSA_LIVE_ROWS) against the 32-row form, bitwise.

The 32-row form (ttnn/qsa.py with QWEN38_QSA_LIVE_ROWS=0): qsa_rows program 1 on the tile's 32 local score rows with
the 32-row block mask; the block top-k on its first R rows padded back to 32; the selection program on 32 rows (its
PAGED form on a pool); sparse_sdpa then reads the first R sparse rows. The live form: program 1 on the first R score
rows with the pass's R-row mask (derive_qsa_verify_inputs' ``live_neg_mask``, the same slice), the top-k on them and
the selection on R rows. Every live row's masked scores, block ids and sparse ids must be bitwise the 32-row form's.
R = 1 (the draft) and 5 (the B=1 / per-lane verify), positions where blocks complete inside the pass. The top-k
(topk_large_indices) does not run on the simulator: there both forms take the same planted block ids."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    download_replica,
    assert_tensors_equal,
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_block_device import MESH_PARAMS, _free
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa, qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows as qr

pytestmark = [
    pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh"),
    pytest.mark.skipif(TP_SIZE == 1, reason="one device has no score pages to gather (the live score is TP2 / TP4)"),
]

BLOCKS = 2048
SIMULATOR = bool(os.environ.get("TT_METAL_SIMULATOR"))
BF16, U32, I32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _verify_rows(position: int, rows: int, name: str) -> torch.Tensor:
    """The verify chunk's 32 template rows (row j at P + min(j, R - 1)) of one position field."""

    return torch.cat(
        [
            qsa.emulate_qsa_position_inputs(position + min(j, rows - 1), allocated_compressed_blocks=BLOCKS)[name]
            for j in range(qsa.CHUNK_ROWS)
        ],
        dim=2,
    )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("position", [6000, 6003, 6029])  # P % 4 = 0 / 3; P % 32 = 29 (the pass crosses a KV block)
@pytest.mark.parametrize("page_size", [0, 128], ids=["flat", "paged128"])
def test_live_rows_against_32_rows(mesh_device, rows, position, page_size):
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(d) for d in mesh.get_device_ids()))
    constants = qsa.qsa_row_constants()
    page_kwargs, owned = {}, []
    try:
        if page_size:
            paging = qsa_paged.paging_for(4 * BLOCKS, page_size=page_size)
            table = upload(mesh, qsa_paged.page_table_host(paging, qsa_paged.chain_block_ids(paging)), I32, layout=RM)
            owned.append(table)
            page_kwargs = {"page_table": table, "page_size": page_size}
        mask32 = upload(mesh, _verify_rows(position, rows, "indexer_neg_mask"), BF16, layout=RM)
        keep = upload(mesh, _verify_rows(position, rows, "row_keep_bits"), U32, layout=RM)
        fill = upload(mesh, _verify_rows(position, rows, "row_fill"), U32, layout=RM)
        sentinel = upload(mesh, constants["sentinel_pad"], U32, layout=RM)
        offsets = upload(mesh, constants["block_offsets"].expand(1, 1, qsa.CHUNK_ROWS, -1).contiguous(), U32, layout=RM)
        owned += [mask32, keep, fill, sentinel, offsets]
        # the pass's R-row mask exactly as derive_qsa_verify_inputs cuts it
        live_mask = ttnn.slice(mask32, (0, 0, 0, 0), (1, 1, rows, BLOCKS), memory_config=DRAM)
        owned.append(live_mask)
        rng = torch.Generator().manual_seed(4000 + position + rows + page_size)
        scores = torch.randn(1, TP_SIZE, qsa.CHUNK_ROWS, BLOCKS, generator=rng).to(torch.bfloat16)

        def local_rows(count):
            local = upload(mesh, scores[:, :, :count].contiguous(), BF16, layout=RM, shard_dim=1)
            contract.mark_local_partial(local, replicated_reference=mask32, expected_shape=(1, 1, count, BLOCKS))
            owned.append(local)
            return local

        # 32-row form: program 1 on the tile, the 32-row selection
        masked32 = qr.score_blocks_rows(local_rows(qsa.CHUNK_ROWS), mask32, cluster_axis=1)
        # live form: the first R local rows (the module slices the indexer output), program 1 at R rows
        full = local_rows(qsa.CHUNK_ROWS)
        sliced = ttnn.slice(full, (0, 0, 0, 0), (1, 1, rows, BLOCKS), memory_config=DRAM)
        sliced.update_tensor_topology(full.tensor_topology())
        owned.append(sliced)
        masked_live = qr.score_blocks_rows(sliced, live_mask, cluster_axis=1)
        owned += [masked32, masked_live]
        got32, got_live = download_replica(masked32), download_replica(masked_live)
        assert_tensors_equal(got_live[0, 0], got32[0, 0, :rows], f"masked scores R={rows} P={position}")

        if SIMULATOR:
            complete = position // qsa.COMPRESS_RATIO
            ids = torch.stack([torch.randperm(complete, generator=rng)[: qsa.BLOCK_TOPK] for _ in range(rows)])
            ids_live = upload(mesh, ids.reshape(1, 1, rows, qsa.BLOCK_TOPK), U32, layout=RM)
            owned.append(ids_live)
        else:
            splits = qsa.topk_row_splits(rows, "verify")
            bound = upload(mesh, torch.tensor([[[[min(max(position // 4 + rows, qsa.BLOCK_TOPK), BLOCKS)]]]]), U32, layout=RM)
            owned.append(bound)
            top_kw = {"valid_length_tensor": bound} if qsa.TOPK_BOUND else {}
            scores32_live = ttnn.slice(masked32, (0, 0, 0, 0), (1, 1, rows, BLOCKS), memory_config=DRAM)
            ids_from32 = ttnn.experimental.topk_large_indices(scores32_live, k=qsa.BLOCK_TOPK, num_row_splits=splits, **top_kw)
            ids_live = ttnn.experimental.topk_large_indices(masked_live, k=qsa.BLOCK_TOPK, num_row_splits=splits, **top_kw)
            owned += [scores32_live, ids_from32, ids_live]
            assert_tensors_equal(
                uint32_bits(download_replica(ids_live)), uint32_bits(download_replica(ids_from32)), "block ids"
            )
        padded = ttnn.pad(ids_live, [(0, 0), (0, 0), (0, qsa.CHUNK_ROWS - rows), (0, 0)], 0, memory_config=DRAM)
        sel32 = qb.selection_row(padded, sentinel, offsets, keep, fill, **page_kwargs)
        sel_live = qb.selection_row(ids_live, sentinel, offsets, keep, fill, **page_kwargs)
        owned += [padded, sel32, sel_live]
        a, b = uint32_bits(download_replica(sel_live)), uint32_bits(download_replica(sel32))
        assert tuple(a.shape) == (1, 1, rows, qb.SELECTION_WIDTH)
        assert_tensors_equal(a[0, 0], b[0, 0, :rows], f"sparse ids R={rows} P={position} page_size={page_size}")
    finally:
        _free(owned)
