# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D40 step C: qsa_rows program 6 (``index_tail_rows``), flat and PAGED, bitwise against the verify chain.

The chain (``index_tail_rows_composed``: ttnn/qsa.py's index query tail and ``_write_compressed_index_verify``) and the
fused program run on the same projection tiles, raw history, pool select (``emulate_qsa_verify_inputs``) and caches:
the rotated index queries, ``raw_rows`` and the whole compressed cache (flat) or index pool (paged, a reversed block map
with block 0 null) must be equal. P % 4 in 0..3 at R = 5 (one or two blocks complete), compressed rows at a tile / page
boundary (P // 4 % 32 = 31), and the draft's single row (one block); the fused form also replayed from a trace. DQ2:
``stacked`` hands the fused form one interleaved tile [pad | index_q | raw_key] with the windows' first tiles (the
shared lanes body's stacked projections). Data movement plus the tail's compute, so the file runs on the simulator."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    assert_tensors_equal,
    download_shards,
    replay_trace,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_block_device import MESH_PARAMS, _norm_row
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_rows_main_tail_device import _free, _projection_rows
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa, qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows as qr

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

TRACED = {**MESH_PARAMS, "trace_region_size": 2_000_000}
BF16, U32, I32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
BLOCKS = 2048  # compressed blocks: an 8192-token context
CASES = [
    pytest.param(6000, 5, id="mod0-R5"),
    pytest.param(6001, 5, id="mod1-R5"),
    pytest.param(6002, 5, id="mod2-R5"),
    pytest.param(6003, 5, id="mod3-R5"),
    pytest.param(7548, 5, id="edge-mod0-R5"),
    pytest.param(7551, 5, id="edge-mod3-R5"),
    pytest.param(6003, 1, id="mod3-R1"),
    pytest.param(7551, 1, id="edge-R1"),
]


def _rope_rows(mesh, rng):
    return upload(mesh, (2 * torch.rand(1, 1, 32, qsa.ROPE_DIM, generator=rng) - 1).to(torch.bfloat16), BF16)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("position, rows", CASES)
@pytest.mark.parametrize("page_size", [0, 128, 2048], ids=["flat", "paged128", "paged2048"])
@pytest.mark.parametrize("stacked", [False, True], ids=["own", "stacked"])
def test_index_tail_rows(mesh_device, position, rows, page_size, stacked):
    if stacked and (page_size != 2048 or position not in (6001, 7551)):
        pytest.skip("the stacked windows: two cases on the served page size")
    mesh, rng = mesh_device, torch.Generator().manual_seed(5050 + position + 7 * rows + page_size)
    single_row = rows == 1
    blocks = 1 if single_row else 2
    owned = []
    try:
        index_q_ws, more = _projection_rows(mesh, rng, qb.LOCAL_INDEX_HEADS * qb.INDEX_HEAD_DIM)
        owned += more
        raw_key_ws, more = _projection_rows(mesh, rng, qb.INDEX_HEAD_DIM)
        owned += more
        norms = [_norm_row(mesh, rng, qb.INDEX_HEAD_DIM) for _ in range(2)]
        tables = [_rope_rows(mesh, rng) for _ in range(4)]
        owned += [*norms, *tables]
        host = qsa.emulate_qsa_verify_inputs(position, rows=rows, allocated_compressed_blocks=BLOCKS)
        constants = qsa.qsa_chunk_constant_rows(BLOCKS)
        pos = upload(mesh, torch.tensor([[[[position]]]]), U32, layout=RM)
        pool_select = upload(mesh, host["pool_select"], BF16)
        block_index = [upload(mesh, b.to(torch.int32), I32, layout=RM) for b in host["chunk"]["block_index_i32"][:blocks]]
        row_selects = [upload(mesh, constants["row_selects"][b], BF16) for b in range(blocks)]
        history = upload(mesh, torch.randn(1, 1, 32, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16), BF16)
        owned += [pos, pool_select, *block_index, *row_selects, history]
        raw_host = torch.randn(1, 1, 32, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16)

        page_kwargs, table = {}, None
        if page_size:
            paging = qsa_paged.paging_for(4 * BLOCKS, page_size=page_size)
            ids = qsa_paged.chain_block_ids(paging)
            table = upload(mesh, qsa_paged.page_table_host(paging, ids), I32, layout=RM)
            owned.append(table)
            page_kwargs = {"page_table": table, "page_size": page_size}
            cache_host = torch.randn(paging.num_pages, 1, page_size // 4, qb.INDEX_HEAD_DIM, generator=rng)
        else:
            cache_host = torch.randn(1, 1, BLOCKS + 32, qb.INDEX_HEAD_DIM, generator=rng)
        cache_host = cache_host.to(torch.bfloat16)

        def fresh():
            cache = upload(mesh, cache_host, BF16)
            raw_rows = upload(mesh, raw_host, BF16)
            owned.extend([cache, raw_rows])
            return cache, raw_rows

        cache, raw_rows = fresh()
        want_q = qr.index_tail_rows_composed(
            index_q_ws,
            raw_key_ws,
            block_index,
            pool_select,
            history,
            raw_rows,
            *norms,
            *tables,
            cache,
            row_selects,
            page_table=table,
        )
        owned.append(want_q)
        want = [download_shards(t) for t in (want_q, raw_rows, cache)]
        assert not torch.equal(want[2][0], cache_host), "the chain wrote no compressed row"

        cache, raw_rows = fresh()
        fused_q, fused_k, firsts = index_q_ws, raw_key_ws, {}
        if stacked:
            parts = [
                upload(mesh, torch.randn(1, 1, 32, 32, generator=rng).to(torch.bfloat16), BF16, memory_config=ttnn.L1_MEMORY_CONFIG),
                ttnn.to_memory_config(index_q_ws, ttnn.L1_MEMORY_CONFIG),
                ttnn.to_memory_config(raw_key_ws, ttnn.L1_MEMORY_CONFIG),
            ]
            fused_q = fused_k = ttnn.concat(parts, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            owned += [*parts, fused_q]
            firsts = {"index_q_first": 1, "index_k_first": 1 + qb.LOCAL_INDEX_HEADS * qb.INDEX_HEAD_DIM // 32}

        def run():
            return (
                qr.index_tail_rows(
                    fused_q,
                    fused_k,
                    pos,
                    pool_select,
                    history,
                    raw_rows,
                    *norms,
                    *tables,
                    cache,
                    blocks=blocks,
                    **page_kwargs,
                    **firsts,
                ),
            )

        def check(outputs):
            for name, got_t, wants in zip(("index query", "raw rows", "compressed cache"), (outputs[0], raw_rows, cache), want):
                for device, (got, w) in enumerate(zip(download_shards(got_t), wants, strict=True)):
                    assert_tensors_equal(got, w, f"{name}, P={position} R={rows} bs={page_size}, device {device}")

        outputs = run()
        owned.extend(outputs)
        check(outputs)
        replay_trace(mesh, run, check, owned)
    finally:
        _free(owned)
