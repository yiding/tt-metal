# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D36: the drafter-only LM head copy on the process's mesh, next to the verify head (the dense plan's dtype).

Per head variant (the verify head; bf4 LoFi; bf4 HiFi2) and row count (1: a draft row; 5 / 10: the B=1 / B=2 tail's
alignment rows): the traced time of one head call (``lm_head(hidden)``: gather, the 16 chunk linears, reshards and the
concat), the top-1 agreement of each variant with the verify head on random hidden rows, and the DRAM the copy takes
per device (the allocator's free bytes before and after its chunks load).

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
    QWEN38_CACHE_ROOT=/data/models/qwen38-cache pytest .../tests/test_draft_lm_head_device.py -s
"""

import dataclasses
import json
import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_greedy_tail_tp_device import _model_io
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    Qwen38IOCache,
    Qwen38TTNNLMHead,
    Qwen38TTNNModelIOWeights,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import dram_free_bytes_per_device

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)


def _traced_us(mesh, run, replays: int) -> float:
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        output = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    elapsed = (time.perf_counter() - started) * 1e6 / replays
    ttnn.release_trace(mesh, trace)
    ttnn.deallocate(output.tensor)
    return elapsed


def _logits(head, hidden) -> torch.Tensor:
    logits = head(hidden)
    host = torch.cat([ttnn.to_torch(shard).float() for shard in ttnn.get_device_tensors(logits.tensor)], dim=3)
    ttnn.deallocate(logits.tensor)
    return host.reshape(host.shape[2], -1)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
def test_draft_lm_head_copy(tp_harness, tmp_path):
    harness = tp_harness
    mesh = harness.mesh_device
    model_io = _model_io(harness, tmp_path)
    verify_head = model_io.lm_head
    weights = verify_head.weights
    root = tmp_path if harness.caches is None else harness.caches / harness.cache_label / "model-io"
    cache = Qwen38IOCache(root, _cache_identity(harness), harness.contract)
    ttnn.synchronize_device(mesh)
    free_before = dram_free_bytes_per_device(mesh)
    chunks = Qwen38TTNNModelIOWeights.load_lm_head_chunks(
        harness.checkpoint, harness.placement, mesh, cache, ttnn.bfloat4_b
    )
    ttnn.synchronize_device(mesh)
    free_after = dram_free_bytes_per_device(mesh)
    bf4_weights = dataclasses.replace(weights, lm_head_chunks=chunks, lm_head_dtype=ttnn.bfloat4_b)
    heads = {
        f"verify {verify_head.math_fidelity}": verify_head,
        "bf4 LoFi": Qwen38TTNNLMHead(
            mesh,
            harness.contract,
            bf4_weights,
            collective_topology=harness.topology,
            decode_dram_workers_per_bank=verify_head.decode_dram_workers_per_bank,
        ),
        "bf4 HiFi2": Qwen38TTNNLMHead(
            mesh,
            harness.contract,
            bf4_weights,
            collective_topology=harness.topology,
            decode_dram_workers_per_bank=verify_head.decode_dram_workers_per_bank,
            math_fidelity="HiFi2",
        ),
    }
    report = {
        "tp": TP_SIZE,
        "copy_bytes_per_device": free_before[0] - free_after[0],
        "free_before": free_before,
        "free_after": free_after,
        "times_us": {},
        "agreement": {},
    }
    logger.info(f"bf4 LM-head copy: {(free_before[0] - free_after[0]) / 2**20:.1f} MiB per device")

    generator = torch.Generator().manual_seed(3600 + TP_SIZE)
    replays = int(os.environ.get("D36_REPLAYS", "200"))
    for rows in (1, 5, 10):
        host = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        hidden = harness.upload_sharded(host)
        reference = _logits(verify_head, hidden)
        for name, head in heads.items():
            head(hidden)  # compile outside the trace
            us = min(_traced_us(mesh, lambda head=head: head(hidden), replays) for _ in range(3))
            report["times_us"][f"{name} rows {rows}"] = us
            got = _logits(head, hidden)
            agree = float((got.argmax(dim=1) == reference.argmax(dim=1)).float().mean())
            report["agreement"][f"{name} rows {rows}"] = agree
            logger.info(f"rows {rows} {name}: {us:.1f} us per traced call, top-1 vs verify head {agree:.3f}")
        ttnn.deallocate(hidden)
    out = os.environ.get("D36_REPORT")
    if out:
        with open(out, "w") as handle:
            json.dump(report, handle, indent=1)


def _cache_identity(harness):
    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.checkpoint import CHECKPOINT_FILE_MANIFEST_SHA256
    from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256
    from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
    from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
        PINNED_CHECKPOINT_REVISION,
        PINNED_TENSOR_MANIFEST_SHA256,
        Qwen38IOCacheIdentity,
    )

    return Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=PINNED_TENSOR_MANIFEST_SHA256,
        tt_metal_revision=harness.tt_metal_sha,
        ttnn_runtime_sha256=sha256_of(Path(ttnn._ttnn.__file__)),
        mesh_shape=MESH_SHAPE,
        physical_ids=harness.contract.physical_ids,
    )
