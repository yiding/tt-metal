# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""QW1: the live-width score chain (qsa_rows.score_blocks_rows_live) against program 1 on the R-row slice, bitwise.

The current chain (ttnn/qsa.py ``_score_blocks_live`` with QWEN38_QSA_LIVE_SCORE_WIDTH=0): the indexer output's first
R rows sliced, qsa_rows.score_blocks_rows (page reshape, all-gather of every page, score merge with the R-row mask). The
live chain: score_pages_rows (the live pages page-major + their count), the all-gather of that prefix (device-side
length), score_merge_live. Every column below the live width ``ceil(bound / 1024) * 1024`` must be bitwise the
current chain's (the bounded top-k reads only below the bound). Also: the gather's count, and a bound of 0 / past the
width merging the whole row. Needs a build whose all_gather takes ``valid_pages_tensor``."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    assert_tensors_equal,
    download_replica,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_block_device import MESH_PARAMS, _free
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows as qr

pytestmark = [
    pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh"),
    pytest.mark.skipif(TP_SIZE != 2, reason="the live score width is the TP2 form"),
    pytest.mark.skipif(not qr.live_gather_supported(), reason="this build's all_gather has no valid_pages_tensor"),
]

SIMULATOR = bool(os.environ.get("TT_METAL_SIMULATOR"))
BF16, U32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
BLOCK_CASES = [2048, 8192] + ([] if SIMULATOR else [65536])  # 8k / 32k / 262k builds' block rows


def _per_device(tensor):
    """Each device's own copy (the live outputs hold per-device pages, and unwritten columns past the live width)."""

    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


def _bounds(blocks):
    return sorted({512, 1023, 1024, 1500, blocks // 2 + 7, blocks, 0, blocks + 1})


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("blocks", BLOCK_CASES)
def test_live_width_against_full_width(mesh_device, rows, blocks):
    mesh = mesh_device
    contract = Qwen38MeshContract(tuple(int(d) for d in mesh.get_device_ids()))
    owned = []
    try:
        rng = torch.Generator().manual_seed(7000 + rows + blocks)
        # the indexer's 32-row local scores: ReLU'd partials (>= 0), one per device; the chain's rows are blocks + 32
        # wide (the window tile), the mask and the merged scores blocks wide
        local_width = blocks + ttnn.TILE_SIZE
        scores = torch.randn(1, TP_SIZE, qsa.CHUNK_ROWS, local_width, generator=rng).relu().to(torch.bfloat16)
        # a mask like the chain's: 0 for the complete blocks, the mask value past a per-row position
        mask_host = torch.zeros(1, 1, rows, blocks, dtype=torch.bfloat16)
        for r in range(rows):
            mask_host[0, 0, r, min(blocks, 300 + 17 * r) :] = qsa.INDEXER_MASK_VALUE
        mask = upload(mesh, mask_host, BF16, layout=RM)
        local = upload(mesh, scores, BF16, layout=RM, shard_dim=1)
        contract.mark_local_partial(local, replicated_reference=mask, expected_shape=(1, 1, qsa.CHUNK_ROWS, local_width))
        owned += [mask, local]

        sliced = ttnn.slice(local, (0, 0, 0, 0), (1, 1, rows, blocks), memory_config=DRAM)
        sliced.update_tensor_topology(local.tensor_topology())
        full = qr.score_blocks_rows(sliced, mask, cluster_axis=1)
        owned += [sliced, full]
        want = download_replica(full)[0, 0]

        for bound_value in _bounds(blocks):
            bound = upload(mesh, torch.tensor([[[[bound_value]]]]), U32, layout=RM)
            owned.append(bound)
            live_pages = blocks // qr.PAGE if bound_value in (0,) or bound_value > blocks else -(-bound_value // qr.PAGE)
            width = live_pages * qr.PAGE

            paged, count = qr.score_pages_rows(local, rows, bound, blocks)
            owned += [paged, count]
            for d, value in enumerate(_per_device(count)):
                assert int(value.reshape(-1)[0]) == live_pages * rows, f"count on device {d} at bound {bound_value}"
            for d, pages in enumerate(_per_device(paged)):
                pages = pages[0, 0]
                for c in range(live_pages):
                    for r in range(rows):
                        assert torch.equal(
                            pages[c * rows + r], scores[0, d, r, c * qr.PAGE : (c + 1) * qr.PAGE]
                        ), f"device {d} page c={c} r={r} bound {bound_value}"

            live = qr.score_blocks_rows_live(local, mask, bound, cluster_axis=1)
            owned.append(live)
            for d, got in enumerate(_per_device(live)):
                got = got[0, 0]
                assert tuple(got.shape) == (rows, blocks)
                assert_tensors_equal(
                    got[:, :width], want[:, :width], f"device {d} masked live R={rows} blocks={blocks} bound={bound_value}"
                )
    finally:
        _free(owned)
