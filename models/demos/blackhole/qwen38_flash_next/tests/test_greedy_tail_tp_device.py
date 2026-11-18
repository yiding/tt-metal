# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused greedy tail (``ttnn/fused/greedy_tail``: candidates, the device resolve and the sampling server's
candidate row) on the process's mesh (``MESH_SHAPE``) against the LM head's composed chain, on the LM head's own logits
(random hidden rows through the real checkpoint head) and on planted logits with ties inside and across vocabulary
shards. The fused functions are called directly, whatever the registry admits (the proof an admission rests on).

Bitwise: the local values and ids, the resolved token row; the candidate row's values. Its ids agree up to ties: each id
holds its value, no id repeats, a tie group inside the list names the chain's ids in any order (ttnn.topk does not order
equal values), and the boundary group (equal values at the 32nd place) may name different ids.
``QWEN38_GREEDY_TIMING=1`` logs the traced device time of both epilogues.

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
    QWEN38_CACHE_ROOT=/data/models/qwen38-cache pytest .../tests/test_greedy_tail_tp_device.py -s
"""

import os
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import CHECKPOINT_FILE_MANIFEST_SHA256
from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import _Qwen38LazyTTCCL
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    DEFAULT_WORKERS_PER_DRAM_BANK,
    default_dense_weight_plan,
    qualify_decode_dram_workers,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    LOCAL_VOCAB_SIZE,
    PINNED_CHECKPOINT_REVISION,
    PINNED_TENSOR_MANIFEST_SHA256,
    SAMPLING_CANDIDATES_PER_DEVICE,
    VOCAB_SIZE,
    Qwen38IOCache,
    Qwen38IOCacheIdentity,
    Qwen38ShardedLogits,
    Qwen38TTNNModelIO,
    Qwen38TTNNModelIOWeights,
    Qwen38TTNNSamplingCandidateConstants,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)


def _model_io(harness, tmp_path):
    mesh = harness.mesh_device
    identity = Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=PINNED_TENSOR_MANIFEST_SHA256,
        tt_metal_revision=harness.tt_metal_sha,
        ttnn_runtime_sha256=sha256_of(Path(ttnn._ttnn.__file__)),
        mesh_shape=MESH_SHAPE,
        physical_ids=harness.contract.physical_ids,
    )
    root = tmp_path if harness.caches is None else harness.caches / harness.cache_label / "model-io"
    cache = Qwen38IOCache(root, identity, harness.contract)
    weights = Qwen38TTNNModelIOWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        mesh,
        harness.contract,
        cache,
        lm_head_dtype=default_dense_weight_plan().dtype("lm_head"),
    )
    workers, _ = qualify_decode_dram_workers(mesh, DEFAULT_WORKERS_PER_DRAM_BANK)
    return Qwen38TTNNModelIO(
        mesh,
        harness.contract,
        weights,
        tt_ccl=_Qwen38LazyTTCCL(mesh),  # the model-scoped manager at every TP (the TP1 collectives are identities)
        collective_topology=harness.topology,
        decode_dram_workers_per_bank=workers,
    )


def _planted_logits(lm_head, mesh, seed: int) -> Qwen38ShardedLogits:
    """Random bf16 logits with the global maximum tied in two shards (the lower owner wins) and inside one shard (the
    lower id wins), plus a 32nd-place tie in shard 0's candidate list."""

    generator = torch.Generator().manual_seed(seed)
    host = (torch.randn((1, 1, 1, TP_SIZE * LOCAL_VOCAB_SIZE), generator=generator) * 3).to(torch.bfloat16)
    top = float(host.max()) + 4.0
    for index in (LOCAL_VOCAB_SIZE - 7, 1234, 5000):  # two in shard 0, one in the last shard (or all in shard 0)
        host[0, 0, 0, index] = top
    host[0, 0, 0, (TP_SIZE - 1) * LOCAL_VOCAB_SIZE + 77] = top
    tensor = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3)),
    )
    lm_head._mark_vocab_shard(tensor, rows=1)
    return Qwen38ShardedLogits(tensor, lm_head.weights.vocab_ranges, (1, 1, 1, VOCAB_SIZE))


def _replica(tensor) -> torch.Tensor:
    shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]
    for shard in shards[1:]:
        assert torch.equal(shard, shards[0]), "replicas differ"
    return shards[0]


def _local(tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]


def _chain(lm_head, logits, constants):
    candidates = type(lm_head).greedy_candidates(lm_head, logits)
    token_row = type(lm_head).resolve_greedy_on_device(lm_head, candidates)
    row = type(lm_head).sampling_candidates(lm_head, logits, constants)
    return candidates, token_row, row


def _fused(lm_head, logits, constants):
    candidates = greedy_tail.greedy_candidates_fused(lm_head, logits, candidate_row=constants)
    token_row = greedy_tail.resolve_greedy_on_device_fused(lm_head, candidates)
    row = greedy_tail.sampling_candidates_fused(lm_head, logits, constants, candidates=candidates)
    return candidates, token_row, row


def _release(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None:
            ttnn.deallocate(tensor)


def _traced_us(mesh, run, replays: int = 20) -> float:
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        outputs = run()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    elapsed = (time.perf_counter() - started) * 1e6 / replays
    ttnn.release_trace(mesh, trace)
    _release(*outputs)
    return elapsed


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 4_000_000}], indirect=True)
def test_greedy_tail_against_chain(tp_harness, tmp_path):
    harness = tp_harness
    mesh = harness.mesh_device
    model_io = _model_io(harness, tmp_path)
    lm_head = model_io.lm_head
    constants = Qwen38TTNNSamplingCandidateConstants.build(mesh, harness.contract)
    generator = torch.Generator().manual_seed(7700 + TP_SIZE)
    cases = []
    for trial in range(2):
        hidden = torch.randn((1, 1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        cases.append((f"lm-head {trial}", lambda hidden=hidden: lm_head(harness.upload_sharded(hidden))))
    for seed in (7801, 7802):
        cases.append((f"planted {seed}", lambda seed=seed: _planted_logits(lm_head, mesh, seed)))
    for label, make in cases:
        logits = make()
        want_candidates, want_token, want_row = _chain(lm_head, logits, constants)
        got_candidates, got_token, got_row = _fused(lm_head, logits, constants)
        try:
            for got, want in zip(_local(got_candidates.local_values), _local(want_candidates.local_values)):
                assert torch.equal(got.float().flatten(), want.float().flatten()), f"{label}: local maxima"
            for got, want in zip(_local(got_candidates.local_indices), _local(want_candidates.local_indices)):
                assert torch.equal(got.to(torch.int64).flatten(), want.to(torch.int64).flatten()), f"{label}: ids"
            got_tokens, want_tokens = _replica(got_token), _replica(want_token)
            assert torch.equal(got_tokens, want_tokens), f"{label}: token row {got_tokens[0, 0, 0, 0]} vs chain"
            token = int(got_tokens.flatten()[0])
            got_pack = _replica(got_row).float().reshape(TP_SIZE, 2, SAMPLING_CANDIDATES_PER_DEVICE)
            want_pack = _replica(want_row).float().reshape(TP_SIZE, 2, SAMPLING_CANDIDATES_PER_DEVICE)
            assert torch.equal(got_pack[:, 0], want_pack[:, 0]), f"{label}: candidate values"
            device_logits = torch.cat([shard.float() for shard in _local(logits.tensor)], dim=3).flatten()
            reordered = 0
            for shard in range(TP_SIZE):
                ids = got_pack[shard, 1].to(torch.int64)
                want_ids = want_pack[shard, 1].to(torch.int64)
                assert torch.equal(device_logits[ids], got_pack[shard, 0]), f"{label}: shard {shard} ids' values"
                assert len(set(ids.tolist())) == ids.numel(), f"{label}: shard {shard} repeats an id"
                boundary = got_pack[shard, 0, -1]
                for value in got_pack[shard, 0].unique().tolist():
                    at = got_pack[shard, 0] == value
                    if value != boundary:  # a tie group inside the list: the same ids, in any order
                        assert sorted(ids[at].tolist()) == sorted(want_ids[at].tolist()), (
                            f"{label}: shard {shard} ids at value {value}: {ids[at].tolist()} vs {want_ids[at].tolist()}"
                        )
                reordered += int((ids != want_ids).sum())
            logger.info(
                f"TP{TP_SIZE} greedy tail {label}: token {token} bitwise the chain, candidate values bitwise, ids the "
                f"chain's tie groups ({reordered} places ordered differently inside a tie or at the boundary)"
            )
        finally:
            _release(
                logits.tensor,
                want_candidates.local_values,
                want_candidates.local_indices,
                want_token,
                want_row,
                got_candidates.local_values,
                got_candidates.local_indices,
                got_candidates.packed,
                got_token,
                got_row,
            )

    # trace reuse of the fused epilogue and (opt-in) the traced device time of both epilogues
    hidden = harness.upload_sharded(torch.randn((1, 1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16))
    logits = lm_head(hidden)
    _c, want_token, _r = _chain(lm_head, logits, constants)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        traced = _fused(lm_head, logits, constants)
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    try:
        for _ in range(3):
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            assert torch.equal(_replica(traced[1]), _replica(want_token)), "traced fused token row"
    finally:
        ttnn.release_trace(mesh, trace)
    if os.environ.get("QWEN38_GREEDY_TIMING") == "1":

        def outputs(result):
            candidates, token_row, row = result
            return [candidates.local_values, candidates.local_indices, token_row, row] + (
                [candidates.packed] if candidates.packed is not None else []
            )

        chain_us = _traced_us(mesh, lambda: outputs(_chain(lm_head, logits, constants)))
        fused_us = _traced_us(mesh, lambda: outputs(_fused(lm_head, logits, constants)))
        logger.info(f"TP{TP_SIZE} greedy + candidate row traced: chain {chain_us:.1f} us, fused {fused_us:.1f} us")
