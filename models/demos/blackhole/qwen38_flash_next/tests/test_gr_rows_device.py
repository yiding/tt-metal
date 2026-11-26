# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The row-group GR programs (T3, ``ttnn/fused/gr_rows``) against the row-group chain, bitwise on every device shard,
on the process's mesh (``MESH_SHAPE``, TP2).

``test_gr_rows``: on layer-0 attention / MLP weights at 4096 / 8192 / 16384 rows, ``write_rows`` then ``read_rows`` of
the written residual (the write's statistics handed to the read) and ``read_rows`` of a fresh residual (the read's own
statistics), with ``gr_rows`` against the same module on the chain (gr_write, rms_norm_pre_all_gather, gr_slab and the
linears): new residual, block rows and injection bitwise on every shard; the oracle's PCC on a sample of the block rows.
At TP2 the read with ``gather_hidden`` (T7: lowrank_gate all-gathers its block rows over the fabric, ``line_gather``)
gives the same block rows and injection, and its gathered rows equal ``ttnn.all_gather`` of the block rows.

``QWEN38_GR_TIMING=1`` also logs the synchronized wall time of write + read in both forms.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_rows_device.py
"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
    pcc,
)
from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidual, Qwen38GatedResidualWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import _Qwen38LazyTTCCL
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE, MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import tp_admitted
from models.demos.blackhole.qwen38_flash_next.ttnn.gr import (
    Qwen38TTNNGatedResidual,
    Qwen38TTNNGatedResidualState,
    Qwen38TTNNGatedResidualWeights,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)
ROWS = tuple(int(r) for r in os.environ.get("QWEN38_GR_ROWS", "16384,8192,4096").split(","))


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_rows(tp_harness, block):
    if TP_SIZE not in tp_admitted(fused.gr_rows.NAME):
        pytest.skip(f"gr_rows is not admitted at TP{TP_SIZE}")
    harness = tp_harness
    mesh = harness.mesh_device
    weights = Qwen38TTNNGatedResidualWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        mesh,
        harness.contract,
        harness.component_cache_root,
        layer_index=0,
        block=block,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNGatedResidual(
        mesh, harness.contract, weights, tt_ccl=_Qwen38LazyTTCCL(mesh), collective_topology=harness.topology
    )
    if module._rows_fused is None:
        pytest.skip("gr_rows is switched off (QWEN38_FUSED_OFF)")
    fused_write = module.write_rows
    chain_write = fused_write.keywords["fallback"]
    reference = Qwen38GatedResidual(
        Qwen38GatedResidualWeights.from_checkpoint(harness.checkpoint, harness.placement, layer_index=0, block=block)
    )

    def form(on: bool):
        module._rows_fused = fused.gr_rows if on else None
        module.write_rows = fused_write if on else chain_write

    def write_read(on, residual, block_rows, injection):
        form(on)
        written = module.write_rows(block_rows, Qwen38TTNNGatedResidualState(residual=residual, injection=injection))
        block_out, state = module.read_rows(written)
        return written, block_out, state.injection

    for rows in ROWS:
        generator = torch.Generator().manual_seed(9100 + rows + TP_SIZE)
        residual_host = torch.randn((rows, RESIDUAL_BRANCHES * HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        residual = harness.upload_sharded(
            residual_host.reshape(rows, RESIDUAL_BRANCHES, HIDDEN_SIZE)
            .permute(1, 0, 2)
            .reshape(1, RESIDUAL_BRANCHES, rows, HIDDEN_SIZE)
        )
        block_host = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator)
        injection_host = torch.sigmoid(torch.randn((1, 1, rows, RESIDUAL_BRANCHES), generator=generator)) * 2
        block_rows = harness.upload_sharded(block_host.to(torch.bfloat16))
        injection = harness.upload_replicated(injection_host.to(torch.bfloat16))
        owned = [residual, block_rows, injection]
        try:
            chain = write_read(False, residual, block_rows, injection)
            owned += list(chain)
            hits = fused.gr_rows.stats_counts["hit"]
            got = write_read(True, residual, block_rows, injection)
            owned += list(got)
            if fused.gr_rows.admits_rows(rows):
                assert fused.gr_rows.stats_counts["hit"] == hits + 1, "the read did not take the write's statistics"
            for name, a, b in zip(("residual", "block rows", "injection"), got, chain):
                assert_shards_equal(a, b, f"GR {block} row group {rows} write+read {name}")
            # a fresh residual: the read's own statistics
            form(True)
            fresh_block, fresh_state = module.read_rows(residual)
            owned += [fresh_block, fresh_state.injection]
            form(False)
            chain_block, chain_state = module.read_rows(residual)
            owned += [chain_block, chain_state.injection]
            assert_shards_equal(fresh_block, chain_block, f"GR {block} row group {rows} read block rows")
            assert_shards_equal(fresh_state.injection, chain_state.injection, f"GR {block} row group {rows} injection")
            logger.info(f"TP{TP_SIZE} GR {block} row group {rows}: write+read and read bitwise the chain")

            # T7: the read that also all-gathers its block rows over the fabric inside lowrank_gate (line_gather)
            form(True)
            gather_block, gather_state = module.read_rows(residual, gather_hidden=True)
            owned += [gather_block, gather_state.injection]
            gathered = fused.gr_rows.take_gathered(gather_block)
            if gathered is not None:
                owned.append(gathered)
            assert (gathered is not None) == fused.gr_rows.gathers(rows, mesh), "gather_hidden took the wrong path"
            assert_shards_equal(gather_block, chain_block, f"GR {block} row group {rows} gathering read block rows")
            assert_shards_equal(gather_state.injection, chain_state.injection, f"GR {block} row group {rows} injection")
            if gathered is not None:
                expected = ttnn.all_gather(chain_block, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                owned.append(expected)
                assert_shards_equal(gathered, expected, f"GR {block} row group {rows} gathered block rows")
                logger.info(f"TP{TP_SIZE} GR {block} row group {rows}: fused gather bitwise ttnn.all_gather")

            sample = slice(0, 64)
            expected_input, _ = reference.read(residual_host[sample])
            got_input = harness.download_sharded(fresh_block).reshape(rows, HIDDEN_SIZE)[sample]
            score = pcc(got_input.reshape(-1), expected_input.reshape(-1))
            logger.info(f"TP{TP_SIZE} GR {block} row group {rows}: oracle PCC (rows 0..63) {score:.6f}")
            assert score >= 0.999

            if os.environ.get("QWEN38_GR_TIMING") == "1":
                for name, on in (("chain", False), ("fused", True), ("chain", False), ("fused", True)):
                    times = []
                    for _ in range(4):
                        ttnn.synchronize_device(mesh)
                        started = time.perf_counter()
                        outputs = write_read(on, residual, block_rows, injection)
                        ttnn.synchronize_device(mesh)
                        times.append(time.perf_counter() - started)
                        for tensor in outputs:
                            ttnn.deallocate(tensor)
                    logger.info(
                        f"TP{TP_SIZE} GR {block} row group {rows} {name} write+read: "
                        f"min {min(times) * 1e3:.2f} ms, all {[round(t * 1e3, 2) for t in times]} "
                        f"load {open('/proc/loadavg').read().split()[0]}"
                    )
        finally:
            form(True)
            fused.gr_rows.drop_stats()
            for tensor in owned:
                if tensor.is_allocated():
                    ttnn.deallocate(tensor)
