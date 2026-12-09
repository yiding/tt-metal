# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D40 step B: qsa_rows program 2 (``main_tail_rows``) at TP2, flat and PAGED, bitwise.

Flat (page_size 0): the fused verify rows' main tail against ``main_tail_rows_composed`` (the module's chain: head
split, rms_norm, partial RoPE, the packed KV staging and ``update_padded_kv_cache`` of the current and next block) on
the same projection tiles, inputs from ``emulate_qsa_verify_inputs``: the sparse query's live rows and the whole KV
cache. PAGED: the fused form on a KV pool whose pages hold the flat cache's under a reversed block map (block 0 null),
against the flat fused form's cache permuted into the pool (the check of test_qsa_paged_block_device), plus the
sparse query, also replayed from a trace. P % 32 in {0, 1, 27, 28, 31} (the pass's rows cross into the next block from
28 on at R = 5), R = 5 (the verify) and R = 1 with ``single_row`` (the draft). Data movement plus the tail's compute,
so the file runs on the simulator."""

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
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_block_device import (
    DIES,
    KV_ROWS,
    MESH_PARAMS,
    _compute,
    _norm_row,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa, qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows as qr

pytestmark = [
    pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh"),
    pytest.mark.skipif(TP_SIZE == 1, reason="TP1 holds two local K/V heads: main_tail_rows packs one"),
]

TRACED = {**MESH_PARAMS, "trace_region_size": 2_000_000}
BF16, U32, I32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
BLOCKS = 2048
CASES = [
    pytest.param(6016, 5, id="P%32=0-R5"),
    pytest.param(6017, 5, id="P%32=1-R5"),
    pytest.param(6043, 5, id="P%32=27-R5"),
    pytest.param(6044, 5, id="P%32=28-R5"),
    pytest.param(6047, 5, id="P%32=31-R5"),
    pytest.param(6017, 1, id="P%32=1-R1"),
    pytest.param(6047, 1, id="P%32=31-R1"),
]


def _free(tensors):
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _projection_rows(mesh, rng, width: int):
    """One device-local projection of a random 32-row hidden tile as the module runs it (the decode linear's program
    on the gathered tile): the TILE [1, 1, 32, width] L1 width shard; returns (shard, owned)."""

    activation, program_config = dram_sharded_matmul_configs(mesh, qsa.HIDDEN_SIZE, width, num_cores=8)
    hidden = upload(mesh, torch.randn(1, 1, 32, qsa.HIDDEN_SIZE, generator=rng), BF16, memory_config=activation)
    weight = upload(
        mesh,
        torch.randn(1, 1, qsa.HIDDEN_SIZE, DIES * width, generator=rng) * 0.03,
        ttnn.bfloat8_b,
        memory_config=dram_sharded_weight_memory_config(mesh, qsa.HIDDEN_SIZE, width),
        shard_dim=3,
    )
    out = ttnn.linear(
        hidden,
        weight,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        program_config=program_config,
        compute_kernel_config=_compute(mesh),
    )
    return out, [hidden, weight, out]


def _scalar(mesh, value):
    return upload(mesh, torch.tensor([[[[value]]]]), U32, layout=RM)


def _to_pool(flat_rows, ids, page_size, blocks, filler):
    pool = filler.reshape(blocks * page_size, qb.KV_WIDTH).clone()
    for j, block in enumerate(ids):
        pool[block * page_size : (block + 1) * page_size] = flat_rows[0, 0, j * page_size : (j + 1) * page_size]
    return pool


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("position, rows", CASES)
@pytest.mark.parametrize("page_size", [0, 128, 2048], ids=["flat", "paged128", "paged2048"])
def test_main_tail_rows(mesh_device, position, rows, page_size):
    mesh, rng = mesh_device, torch.Generator().manual_seed(4040 + position + 7 * rows)
    single_row = rows == 1
    owned = []
    try:
        projections = []
        for width in (qb.QG_WIDTH, qb.V_WIDTH, qb.V_WIDTH):
            shard, more = _projection_rows(mesh, rng, width)
            projections.append(shard)
            owned += more
        norms = [_norm_row(mesh, rng, qb.HEAD_DIM) for _ in range(2)]
        ropes = [
            upload(mesh, (2 * torch.rand(1, 1, 32, qsa.ROPE_DIM, generator=rng) - 1).to(torch.bfloat16), BF16)
            for _ in range(2)
        ]
        pos, count = _scalar(mesh, position), _scalar(mesh, rows)
        owned += [*norms, *ropes, pos, count]
        cache_host = torch.randn(1, 1, KV_ROWS, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)

        def fused(cache, **kwargs):
            return qr.main_tail_rows(
                *projections, pos, *norms, *ropes, cache, rows=count, single_row=single_row, **kwargs
            )

        flat = upload(mesh, cache_host, BF16, layout=RM)
        owned.append(flat)
        query = fused(flat)
        owned.append(query)
        assert tuple(query.shape) == (1, qb.SPARSE_HEADS, 32, qb.KV_WIDTH)
        want_query, want_flat = download_shards(query), download_shards(flat)
        assert not torch.equal(want_flat[0], cache_host), "the fused form wrote nothing"

        if page_size == 0:
            host = qsa.emulate_qsa_verify_inputs(position, rows=rows, allocated_compressed_blocks=BLOCKS)
            inputs = {
                "kv_block_start": upload(mesh, host["chunk"]["kv_block_start"], U32, layout=RM),
                "kv_block_start_next": None if single_row else upload(mesh, host["kv_block_start_next"], U32, layout=RM),
                "kv_read_indices": upload(mesh, host["kv_read_indices"], U32, layout=RM),
                "stage_keep": upload(mesh, host["stage_keep"], BF16),
                "stage_a_select": upload(mesh, host["stage_a_select"], BF16),
                "stage_b_select": None if single_row else upload(mesh, host["stage_b_select"], BF16),
                "slot_zero": upload(mesh, torch.zeros(1, 1, 1, 1), U32, layout=RM),
            }
            owned += list(inputs.values())
            chain_cache = upload(mesh, cache_host, BF16, layout=RM)
            owned.append(chain_cache)
            chain_query, gate = qr.main_tail_rows_composed(
                *projections, *norms, *ropes, chain_cache, single_row=single_row, **inputs
            )
            owned += [chain_query, gate]
            for device, (got, want) in enumerate(zip(want_query, download_shards(chain_query), strict=True)):
                assert_tensors_equal(got[:, :, :rows], want[:, :, :rows], f"sparse query live rows, device {device}")
            for device, (got, want) in enumerate(zip(want_flat, download_shards(chain_cache), strict=True)):
                assert_tensors_equal(got, want, f"KV cache, P={position} R={rows}, device {device}")
            return

        paging = qsa_paged.paging_for(KV_ROWS, page_size=page_size)
        ids = qsa_paged.chain_block_ids(paging)
        filler = torch.randn(paging.num_pages * page_size, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)
        pool_host = _to_pool(cache_host, ids, page_size, paging.num_pages, filler)
        want_pool = [_to_pool(f, ids, page_size, paging.num_pages, filler) for f in want_flat]
        table = upload(mesh, qsa_paged.page_table_host(paging, ids), I32, layout=RM)
        pool = upload(mesh, pool_host.reshape(1, 1, -1, qb.KV_WIDTH), BF16, layout=RM)
        owned += [table, pool]

        def run():
            return (fused(pool, page_table=table, page_size=page_size),)

        def check(outputs):
            for device, (got, want) in enumerate(zip(download_shards(outputs[0]), want_query, strict=True)):
                assert_tensors_equal(got, want, f"sparse query, device {device}")
            for device, (got, want) in enumerate(zip(download_shards(pool), want_pool, strict=True)):
                assert_tensors_equal(
                    got.reshape(-1, qb.KV_WIDTH), want, f"KV pool, P={position} R={rows} bs={page_size}, dev {device}"
                )

        outputs = run()
        owned.extend(outputs)
        check(outputs)
        replay_trace(mesh, run, check, owned)
        # D40 D: the R-row sparse query (query_rows) is the 32-row query's first R rows, the pool written the same
        pool_again = upload(mesh, pool_host.reshape(1, 1, -1, qb.KV_WIDTH), BF16, layout=RM)
        owned.append(pool_again)
        live = fused(pool_again, page_table=table, page_size=page_size, query_rows=rows)
        owned.append(live)
        assert tuple(live.shape) == (1, qb.SPARSE_HEADS, rows, qb.KV_WIDTH)
        for device, (got, want) in enumerate(zip(download_shards(live), want_query, strict=True)):
            assert_tensors_equal(got, want[:, :, :rows], f"R-row sparse query, device {device}")
        for device, (got, want) in enumerate(zip(download_shards(pool_again), want_pool, strict=True)):
            assert_tensors_equal(got.reshape(-1, qb.KV_WIDTH), want, f"KV pool (query_rows), device {device}")
        # DQ2 B: the three windows of one interleaved stacked tile [pad | qg | k | v] (the shared lanes body's stack)
        if page_size == 2048:
            parts = [
                upload(mesh, torch.randn(1, 1, 32, 64, generator=rng).to(torch.bfloat16), BF16, memory_config=ttnn.L1_MEMORY_CONFIG),
                *(ttnn.to_memory_config(p, ttnn.L1_MEMORY_CONFIG) for p in projections),
            ]
            stack = ttnn.concat(parts, dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
            owned += [*parts, stack]
            qg_first = 2
            k_first = qg_first + qb.QG_WIDTH // 32
            v_first = k_first + qb.V_WIDTH // 32
            pool_stacked = upload(mesh, pool_host.reshape(1, 1, -1, qb.KV_WIDTH), BF16, layout=RM)
            owned.append(pool_stacked)
            got_stacked = qr.main_tail_rows(
                stack, stack, stack, pos, *norms, *ropes, pool_stacked, rows=count, single_row=single_row,
                page_table=table, page_size=page_size, query_rows=rows, qg_first=qg_first, k_first=k_first, v_first=v_first,
            )
            owned.append(got_stacked)
            for device, (got, want) in enumerate(zip(download_shards(got_stacked), want_query, strict=True)):
                assert_tensors_equal(got, want[:, :, :rows], f"stacked R-row sparse query, device {device}")
            for device, (got, want) in enumerate(zip(download_shards(pool_stacked), want_pool, strict=True)):
                assert_tensors_equal(got.reshape(-1, qb.KV_WIDTH), want, f"KV pool (stacked), device {device}")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("shard", [False, True], ids=["dram", "out_shard"])
@pytest.mark.parametrize("attention_rows", [32, 5, 1])
def test_post_attention_rows(mesh_device, shard, attention_rows):
    """Program 5 (``qsa_rows_post_attention``, one core per (head, tile column): 96 cores at TP2) against its composed
    chain on a 32-row tile, into DRAM and into the out-projection's activation shard as the module lands it; D40 D: also
    from the R live rows' attention (the chain pads it to the tile with zero rows first)."""

    mesh, rng = mesh_device, torch.Generator().manual_seed(4141 + int(shard) + attention_rows)
    entry_admits = qr.post_attention_rows_admits
    owned = []
    try:
        qg_ws, more = _projection_rows(mesh, rng, qb.QG_WIDTH)
        owned += more
        attention_host = torch.randn(1, qb.SPARSE_HEADS, attention_rows, qb.HEAD_DIM, generator=rng).to(torch.bfloat16)
        attention = upload(mesh, attention_host, BF16, layout=RM)
        owned.append(attention)
        memory_config = None
        if shard:
            memory_config, _ = dram_sharded_matmul_configs(mesh, qb.OUT_WIDTH, qsa.HIDDEN_SIZE, num_cores=16)
        assert entry_admits(attention, qg_ws), "program 5 must admit the verify tile at this TP"
        want = qr.post_attention_rows_composed(attention, qg_ws, memory_config=memory_config)
        owned.append(want)
        want_shards = download_shards(want)

        def run():
            return (qr.post_attention_rows(attention, qg_ws, memory_config=memory_config),)

        def check(outputs):
            assert tuple(outputs[0].shape) == (1, 1, 32, qb.OUT_WIDTH)
            for device, (got, w) in enumerate(zip(download_shards(outputs[0]), want_shards, strict=True)):
                assert_tensors_equal(got, w, f"gated attention rows, device {device}")

        outputs = run()
        owned.extend(outputs)
        check(outputs)
        replay_trace(mesh, run, check, owned)
    finally:
        _free(owned)
