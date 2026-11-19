# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The GR read front with the rsqrt applied last (``ttnn/fused/gr_recip_last``) on ``gr_fold``'s line transports, on
the process's line (``MESH_SHAPE``: 1x4 at TP4, 1x2 at TP2), on the real layer-0 attention and MLP weights.

What is bitwise and what is not: the front is COMPONENT class (``u_b = x_b * gamma_b/4`` before the rsqrt and
``P = sum_b P_b * recip_b`` after the down projection move the chain's rounding points), so its normalized row and
partials are compared with the chain's within the class (and its block input against the ``tt/gr.py`` oracle); its
two gathers are bitwise by construction and checked so:

- the gathered stats: bitwise the chain's (``gr_read.stats`` + ``ttnn.all_gather``: the stats phase is
  ``stats_compute.cpp``'s body and the transport writes the all-gather's pages);
- the gathered partials: every device holds the same pages (its own written locally, the peers' through the line);
- the recip: ``gr_read``'s path normalizes with the same ``rsqrt`` tile, so ``normalized' = u * recip`` is checked
  against the chain's normalized row within one bf16 rounding;
- trace replay: bitwise the eager call, three times (the semaphores reset inside the program);
- TP2's split front (``SPLIT``: the down projection over 4 x 12 branch workers): its three outputs bitwise the
  12-worker program's.

``QWEN38_GR_TIMING=1`` also prints the traced device time of the read with ``gr_read``'s collectives and with this
front.  TP1 has no line (no collectives to fold): skipped.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_gr_recip_last_tp_device.py -s
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    assert_shards_equal,
    download_shards,
    pcc,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_gr_fused_tp_device import GR_PCC, _module, _traced_us
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, TensorPlacement

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
        reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
    ),
    pytest.mark.skipif(TP_SIZE == 1, reason="TP1 has no line: gr_recip_last is not admitted there"),
]

# normalized' = bf16(bf16(x * gamma/4) * recip) against the chain's bf16(bf16(x * recip) * gamma/4): two roundings
# apart at most per element (relative), and the partials' fp32 sums the matching tolerance.
NORMALIZED_RTOL = 2 ** -6
PARTIALS_PCC = 0.99999


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_recip_last_front_on_the_line(tp_harness, block):
    harness = tp_harness
    mesh = harness.mesh_device
    module, reference = _module(harness, block)
    fused.gr_fold.line_semaphores(mesh)  # the line's global semaphores, before any trace capture
    line = fused.gr_fold.line(mesh)
    logger.info(f"TP{TP_SIZE} line: {line.links} link(s) per neighbour pair, transports {fused.gr_fold.TRANSPORT}")
    gamma_rows, down_inject = module.weights.norm_scale_rows, module.weights.down_inject

    def read_recip_last(residual):
        return fused.gr_recip_last.gr_read_recip_last(module, residual)

    def read_gr_read(residual):
        return fused.gr_read.gr_read_fused(module, residual)

    cached = None
    for seed in (7410, 7411):
        generator = torch.Generator().manual_seed(seed + TP_SIZE)
        residual = torch.randn((1, 1, RESIDUAL_BRANCHES * HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        device_residual = harness.upload_sharded(residual.reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE))
        owned = [device_residual]
        try:
            gathered_stats, normalized, gathered = fused.gr_recip_last.stats_recip_down_gather(
                device_residual, gamma_rows, down_inject
            )
            owned += [gathered_stats, normalized, gathered]
            # 1. the gathered stats: bitwise the chain's stats and all_gather
            stats_local = fused.gr_read.stats(device_residual)
            want_stats = ttnn.all_gather(
                stats_local, dim=3, cluster_axis=fused.gr_read.TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            owned += [stats_local, want_stats]
            assert_shards_equal(gathered_stats, want_stats, f"GR {block} gathered stats, seed {seed}")
            # 1b. TP2's split front (the down projection over 4 x 12 branch workers): bitwise the 12-worker program
            if fused.gr_recip_last.SPLIT:
                fused.gr_recip_last.SPLIT = False
                try:
                    want_front = fused.gr_recip_last.stats_recip_down_gather(device_residual, gamma_rows, down_inject)
                finally:
                    fused.gr_recip_last.SPLIT = True
                owned += list(want_front)
                for name, got, want in zip(
                    ("gathered stats", "normalized'", "gathered partials"), (gathered_stats, normalized, gathered), want_front
                ):
                    assert_shards_equal(got, want, f"GR {block} split front {name} vs the 12-worker program, seed {seed}")
            # 2. the gathered partials: one set of pages on every device
            pages = download_shards(gathered)
            assert pages[0].shape == (TP_SIZE, 1, 1, fused.gr_read.PARTIAL_WIDTH), pages[0].shape
            for device, got in enumerate(pages[1:], start=1):
                assert torch.equal(got, pages[0]), f"GR {block} gathered partials differ on device {device}"
            # 3. against gr_read's path (COMPONENT): the normalized row and the partials
            want_normalized, want_partial = fused.gr_read.normalize_down(
                device_residual, want_stats, gamma_rows, down_inject, down_spill=fused.gr_read.chain_spills(module)[0]
            )
            owned += [want_normalized, want_partial]
            for device, (got, want) in enumerate(zip(download_shards(normalized), download_shards(want_normalized))):
                got, want = got.float(), want.float()
                bound = NORMALIZED_RTOL * want.abs() + 1e-30
                assert ((got - want).abs() <= bound).all(), (
                    f"GR {block} normalized' device {device}: max rel {((got - want).abs() / bound).max():.3g}"
                )
            want_partials = torch.cat([shard.float() for shard in download_shards(want_partial)], dim=0)
            partial_score = pcc(pages[0].float().flatten(), want_partials.flatten())
            logger.info(f"TP{TP_SIZE} GR {block} recip-last partials vs gr_read's: PCC {partial_score:.8f}")
            assert partial_score >= PARTIALS_PCC

            # 4. the served read: block input and injection against the oracle, beside gr_read's path
            got_block, got_state = read_recip_last(device_residual)
            owned += [got_block, got_state.injection]
            harness.contract.validate_tensor(got_block, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
            harness.contract.validate_tensor(got_state.injection, placement=TensorPlacement.REPLICATED)
            base_block, base_state = read_gr_read(device_residual)
            owned += [base_block, base_state.injection]
            expected_input, expected_state = reference.read(residual)
            scores = {}
            for name, (blk, state) in {"recip_last": (got_block, got_state), "gr_read": (base_block, base_state)}.items():
                got_input = harness.download_sharded(blk).reshape(1, 1, HIDDEN_SIZE)
                scores[name] = (
                    pcc(got_input, expected_input),
                    pcc(
                        harness.download_replicated(state.injection).flatten(), expected_state.injection.flatten()
                    ),
                )
            logger.info(f"TP{TP_SIZE} GR {block} read vs oracle (block input, injection): {scores}")
            assert min(scores["recip_last"]) >= GR_PCC

            count = mesh.num_program_cache_entries()
            assert cached is None or count == cached, f"program cache {count}, first seed {cached}"
            cached = count

            # 5. trace replay: bitwise the eager call (the line's semaphores reset inside each replay)
            trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                traced_block, traced_state = read_recip_last(device_residual)
            finally:
                ttnn.end_trace_capture(mesh, trace, cq_id=0)
            owned += [traced_block, traced_state.injection]
            try:
                for _ in range(3):
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    assert_shards_equal(traced_block, got_block, f"GR {block} traced block input")
                    assert_shards_equal(traced_state.injection, got_state.injection, f"GR {block} traced injection")
            finally:
                ttnn.release_trace(mesh, trace)

            if os.environ.get("QWEN38_GR_TIMING") == "1" and seed == 7410:

                def run(read):
                    block_input, state = read(device_residual)
                    return [block_input, state.injection]

                gr_read_us = _traced_us(mesh, lambda: run(read_gr_read))
                recip_last_us = _traced_us(mesh, lambda: run(read_recip_last))
                logger.info(
                    f"TP{TP_SIZE} GR {block} read traced: gr_read {gr_read_us:.1f} us, gr_recip_last {recip_last_us:.1f} us"
                )
        finally:
            for tensor in owned:
                ttnn.deallocate(tensor)
