# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The TP base components on the ``1 x QWEN38_TP`` mesh against the ``tt/`` CPU oracles on the real checkpoint: the
gated residual (decode read/write and the 32-row rows path), the final mixer, the PLE (four decode positions with the
conv/token state carried on both sides), the token embedding (device-token and host-token paths), the LM head logits,
the greedy resolve (host and device) and the sampling candidate row.

The same file serves TP4, TP2 and TP1: the process width is ``QWEN38_TP`` and the mesh is ``MESH_SHAPE``. At TP1 / TP2
the fused kernels ``ttnn/fused/registry.py`` TP_ADMITTED does not name there are refused by admission (their composed
chains run).

Run (hardware, under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
    QWEN38_CACHE_ROOT=/data/models/qwen38-cache \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_tp_base_device.py -v -s
"""

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.checkpoint import CHECKPOINT_FILE_MANIFEST_SHA256
from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    RESIDUAL_BRANCHES,
    pcc,
)
from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import sha256_of
from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidual, Qwen38GatedResidualWeights
from models.demos.blackhole.qwen38_flash_next.tt.model import EMBEDDING_NAME, LM_HEAD_NAME, Qwen38FinalMixer
from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38FinalMixerWeights as Qwen38FinalMixerSource
from models.demos.blackhole.qwen38_flash_next.tt.ple import Qwen38HostPLEEmbedding, Qwen38PLE, Qwen38PLEWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38TTNNBuilder, _Qwen38LazyTTCCL
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    LONG_CHUNK_ROWS,
    MESH_SHAPE,
    TP_SIZE,
    replicate_tensor_2d_mesh_mapper,
)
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
    Qwen38IOCache,
    Qwen38IOCacheIdentity,
    Qwen38TTNNModelIO,
    Qwen38TTNNModelIOWeights,
    Qwen38TTNNSamplingCandidateConstants,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry as fused_registry
from models.demos.blackhole.qwen38_flash_next.ttnn.final_mixer import (
    Qwen38TTNNFinalMixer,
    Qwen38TTNNFinalMixerWeights,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidual, Qwen38TTNNGatedResidualWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.ple import Qwen38TTNNPLE, Qwen38TTNNPLEWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh",
)

RESIDUAL_WIDTH = RESIDUAL_BRANCHES * HIDDEN_SIZE
GR_PCC = 0.999
PLE_PCC = 0.99
LM_HEAD_PCC = 0.999
ROWS = 32
# Token ids spread over every vocabulary shard of every TP width (the TP4 shard starts are multiples of 62080).
EMBEDDING_TOKENS = (0, 17, 62079, 62080, 124159, 124160, 186240, 248044, 248319)
PLE_TOKENS = (151644, 872, 198, 17)


def _gr_pair(harness, block: str):
    weights = Qwen38TTNNGatedResidualWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        layer_index=0,
        block=block,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNGatedResidual(
        harness.mesh_device,
        harness.contract,
        weights,
        tt_ccl=_Qwen38LazyTTCCL(harness.mesh_device),
        collective_topology=harness.topology,
    )
    reference = Qwen38GatedResidual(
        Qwen38GatedResidualWeights.from_checkpoint(harness.checkpoint, harness.placement, layer_index=0, block=block)
    )
    return module, reference


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("block", ["attn", "mlp"])
def test_gr_tp_base(tp_harness, block):
    harness = tp_harness
    module, reference = _gr_pair(harness, block)
    assert (module._read_fused is not None) == fused_registry.enabled("gr_read"), "fused gr_read serves where admitted"
    generator = torch.Generator().manual_seed(7100 + TP_SIZE)
    residual = torch.randn((1, 1, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
    block_output = torch.randn((1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)

    device_residual = harness.upload_sharded(residual.reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE))
    block_input, state = module.read(device_residual)
    got_input = harness.download_sharded(block_input).reshape(1, 1, HIDDEN_SIZE)
    expected_input, reference_state = reference.read(residual)
    input_score = pcc(got_input, expected_input)
    injection_score = pcc(harness.download_replicated(state.injection).flatten(), reference_state.injection.flatten())

    device_block = harness.upload_sharded(block_output.reshape(1, 1, 1, HIDDEN_SIZE))
    output = module.write(device_block, state)
    got_output = harness.download_sharded(output).reshape(1, 1, RESIDUAL_WIDTH)
    expected_output = reference.write(block_output, reference_state)
    output_score = pcc(got_output - residual.float(), expected_output.float() - residual.float())
    logger.info(
        f"TP{TP_SIZE} GR {block}: read PCC {input_score:.6f}, injection PCC {injection_score:.6f}, "
        f"write (delta) PCC {output_score:.6f}"
    )
    for tensor in (device_residual, block_input, state.injection, device_block, output):
        ttnn.deallocate(tensor)
    assert min(input_score, injection_score, output_score) >= GR_PCC

    # The rows paths (a prefill chunk's 32 and 128 rows), row for row against the oracle.
    for rows in (ROWS, LONG_CHUNK_ROWS):
        residual_rows = torch.randn((1, rows, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
        device_rows = harness.upload_sharded(
            residual_rows.reshape(rows, RESIDUAL_BRANCHES, HIDDEN_SIZE)
            .permute(1, 0, 2)
            .reshape(1, 4, rows, HIDDEN_SIZE)
        )
        block_rows, rows_state = module.read_rows(device_rows)
        got_rows = harness.download_sharded(block_rows).reshape(1, rows, HIDDEN_SIZE)
        expected_rows, _ = reference.read(residual_rows)
        rows_score = pcc(got_rows, expected_rows)
        logger.info(f"TP{TP_SIZE} GR {block}: {rows}-row read PCC {rows_score:.6f}")
        for tensor in (device_rows, block_rows, rows_state.injection):
            ttnn.deallocate(tensor)
        assert rows_score >= GR_PCC


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_final_mixer_tp_base(tp_harness):
    harness = tp_harness
    weights = Qwen38TTNNFinalMixerWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        namespace="backbone",
        tt_metal_sha=harness.tt_metal_sha,
        weight_dtype=default_dense_weight_plan().dtype("final_mixer"),
    )
    module = Qwen38TTNNFinalMixer(harness.mesh_device, harness.contract, weights, collective_topology=harness.topology)
    reference = Qwen38FinalMixer(Qwen38FinalMixerSource.from_checkpoint(harness.checkpoint, harness.placement))
    generator = torch.Generator().manual_seed(7200 + TP_SIZE)
    residual = torch.randn((1, 1, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
    device_residual = harness.upload_sharded(residual.reshape(1, RESIDUAL_BRANCHES, 1, HIDDEN_SIZE))
    output = module(device_residual)
    got = harness.download_sharded(output).reshape(1, 1, HIDDEN_SIZE)
    score = pcc(got, reference(residual))

    residual_rows = torch.randn((1, ROWS, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
    device_rows = harness.upload_sharded(
        residual_rows.reshape(ROWS, RESIDUAL_BRANCHES, HIDDEN_SIZE).permute(1, 0, 2).reshape(1, 4, ROWS, HIDDEN_SIZE)
    )
    rows_output = module.rows(device_rows)
    rows_score = pcc(harness.download_sharded(rows_output).reshape(1, ROWS, HIDDEN_SIZE), reference(residual_rows))
    logger.info(f"TP{TP_SIZE} final mixer: PCC {score:.6f}, rows PCC {rows_score:.6f}")
    for tensor in (device_residual, output, device_rows, rows_output):
        ttnn.deallocate(tensor)
    weights.deallocate()
    assert min(score, rows_score) >= GR_PCC


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_ple_tp_base(tp_harness):
    harness = tp_harness
    host = Qwen38HostPLEEmbedding(harness.checkpoint)
    weights = Qwen38TTNNPLEWeights.from_checkpoint(
        harness.checkpoint,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        tt_metal_sha=harness.tt_metal_sha,
    )
    module = Qwen38TTNNPLE(harness.mesh_device, harness.contract, host, weights, collective_topology=harness.topology)
    assert (module._fused_forward_prepared is not None) == fused_registry.enabled("ple"), "fused ple serves where admitted"
    reference = Qwen38PLE(host, Qwen38PLEWeights.from_checkpoint(harness.checkpoint))
    generator = torch.Generator().manual_seed(7300 + TP_SIZE)
    state = module.allocate_state()
    reference_state = None
    scores = []
    try:
        for position, token in enumerate(PLE_TOKENS):
            hidden = torch.randn((1, 1, RESIDUAL_WIDTH), generator=generator).to(torch.bfloat16)
            token_id = torch.tensor([[token]], dtype=torch.long)
            device_residual = harness.upload_sharded(hidden.reshape(1, 1, RESIDUAL_BRANCHES, HIDDEN_SIZE))
            result = module.forward_decode(device_residual, token_id, state)
            state = result.state
            got = harness.download_sharded(result.residual_delta).reshape(1, 1, RESIDUAL_WIDTH)
            ttnn.deallocate(device_residual)
            ttnn.deallocate(result.residual_delta)
            expected, reference_state = reference.forward(hidden, token_id, reference_state)
            scores.append(pcc(got, expected))
            logger.info(f"TP{TP_SIZE} PLE position {position} token {token}: PCC {scores[-1]:.6f}")
    finally:
        weights.deallocate()
    assert min(scores) >= PLE_PCC


def _model_io(harness, tmp_path):
    mesh = harness.mesh_device
    extension = ttnn._ttnn.__file__
    identity = Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=PINNED_TENSOR_MANIFEST_SHA256,
        tt_metal_revision=harness.tt_metal_sha,
        ttnn_runtime_sha256=sha256_of(Path(extension)),
        mesh_shape=MESH_SHAPE,
        physical_ids=harness.contract.physical_ids,
    )
    root = tmp_path if harness.caches is None else harness.caches / harness.cache_label / "model-io"
    cache = Qwen38IOCache(root, identity, harness.contract)
    lm_head_dtype = default_dense_weight_plan().dtype("lm_head")
    weights = Qwen38TTNNModelIOWeights.from_checkpoint(
        harness.checkpoint, harness.placement, mesh, harness.contract, cache, lm_head_dtype=lm_head_dtype
    )
    workers, _ = qualify_decode_dram_workers(mesh, DEFAULT_WORKERS_PER_DRAM_BANK)
    model_io = Qwen38TTNNModelIO(
        mesh,
        harness.contract,
        weights,
        tt_ccl=_Qwen38LazyTTCCL(mesh),
        collective_topology=harness.topology,
        decode_dram_workers_per_bank=workers,
    )
    assert len(weights.lm_head_chunks) == 8 * (4 // TP_SIZE)
    return model_io


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_model_io_tp_base(tp_harness, tmp_path):
    harness = tp_harness
    mesh = harness.mesh_device
    model_io = _model_io(harness, tmp_path)

    # Embedding: the device-token path (token row) and the host-token paths (S=1 and a multi-token row), bitwise.
    table = harness.checkpoint
    expected_rows = table.tensor_rows(EMBEDDING_NAME, torch.tensor([list(EMBEDDING_TOKENS)], dtype=torch.long))[0]
    for index, token in enumerate(EMBEDDING_TOKENS):
        token_row = model_io.embedding.upload_token_row(token)
        hidden = model_io.embedding.embed_device_token(token_row)
        got = harness.download_sharded(hidden).reshape(HIDDEN_SIZE)
        assert torch.equal(got.to(torch.bfloat16), expected_rows[index]), f"device-token embedding of {token}"
        ttnn.deallocate(token_row)
        ttnn.deallocate(hidden)
        validated = model_io.embedding.upload_tokens(torch.tensor([[token]], dtype=torch.long))
        hidden = model_io.embedding(validated)
        got = harness.download_sharded(hidden).reshape(HIDDEN_SIZE)
        assert torch.equal(got.to(torch.bfloat16), expected_rows[index]), f"host-token embedding of {token}"
        ttnn.deallocate(hidden)
        ttnn.deallocate(validated.tensor)
    validated = model_io.embedding.upload_tokens(torch.tensor([list(EMBEDDING_TOKENS)], dtype=torch.long))
    hidden = model_io.embedding(validated)
    got = harness.download_sharded(hidden).reshape(len(EMBEDDING_TOKENS), HIDDEN_SIZE)
    assert torch.equal(got.to(torch.bfloat16), expected_rows), "multi-token host embedding"
    ttnn.deallocate(hidden)
    ttnn.deallocate(validated.tensor)
    # The prefill chunk's token rows (32 and 128 lanes; the trace-capturable device path), bitwise per row.
    for rows in (ROWS, LONG_CHUNK_ROWS):
        tokens = [EMBEDDING_TOKENS[index % len(EMBEDDING_TOKENS)] for index in range(rows)]
        token_rows = model_io.embedding.upload_token_rows(rows)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                model_io.embedding.host_token_rows(tokens),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            ),
            token_rows,
        )
        hidden = model_io.embedding.embed_device_token_rows(token_rows)
        got = harness.download_sharded(hidden).reshape(rows, HIDDEN_SIZE)
        expected = table.tensor_rows(EMBEDDING_NAME, torch.tensor([tokens], dtype=torch.long))[0]
        assert torch.equal(got.to(torch.bfloat16), expected), f"{rows}-row device token embedding"
        ttnn.deallocate(hidden)
        ttnn.deallocate(token_rows)
    logger.info(f"TP{TP_SIZE} embedding: {len(EMBEDDING_TOKENS)} tokens bitwise on all paths (1, 32, 128 rows)")

    # LM head: logits PCC against the BF16 checkpoint head; greedy and sampling candidates against the device logits.
    generator = torch.Generator().manual_seed(7400 + TP_SIZE)
    lm_head = table.tensor(LM_HEAD_NAME)
    for trial in range(3):
        hidden_host = torch.randn((1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        hidden_shard = harness.upload_sharded(hidden_host.reshape(1, 1, 1, HIDDEN_SIZE))
        logits = model_io.lm_head(hidden_shard)
        device_logits = torch.cat(
            [ttnn.to_torch(local).float() for local in ttnn.get_device_tensors(logits.tensor)], dim=3
        ).flatten()
        expected_logits = F.linear(hidden_host.float(), lm_head.float()).flatten()
        logit_score = pcc(device_logits, expected_logits)

        candidates = model_io.lm_head.greedy_candidates(logits)
        host_token = int(model_io.lm_head.resolve_greedy(candidates).flatten()[0])
        device_row = model_io.lm_head.resolve_greedy_on_device(candidates)
        device_token = int(harness.download_replicated(device_row).flatten()[0].item())
        argmax = int(torch.argmax(device_logits))
        assert host_token == device_token == argmax, f"greedy: host {host_token} device {device_token} argmax {argmax}"
        reference_top = int(torch.argmax(expected_logits))
        gap = float(expected_logits[reference_top] - expected_logits[argmax])
        assert gap < 0.25, f"device greedy {argmax} vs reference {reference_top}: logit gap {gap}"

        constants = Qwen38TTNNSamplingCandidateConstants.build(mesh, harness.contract)
        row = model_io.lm_head.sampling_candidates(logits, constants)
        packs = harness.download_replicated(row).float().reshape(TP_SIZE, 2, SAMPLING_CANDIDATES_PER_DEVICE)
        for shard in range(TP_SIZE):
            local = device_logits[shard * LOCAL_VOCAB_SIZE : (shard + 1) * LOCAL_VOCAB_SIZE]
            top_values, _ = torch.topk(local, SAMPLING_CANDIDATES_PER_DEVICE)
            assert torch.equal(packs[shard, 0], top_values), f"shard {shard} candidate values"
            ids = packs[shard, 1].to(torch.int64)
            assert bool(torch.all((ids >= shard * LOCAL_VOCAB_SIZE) & (ids < (shard + 1) * LOCAL_VOCAB_SIZE)))
            assert torch.equal(device_logits[ids], packs[shard, 0]), f"shard {shard} candidate ids"
        logger.info(
            f"TP{TP_SIZE} LM head trial {trial}: logits PCC {logit_score:.6f}, greedy {argmax} "
            f"(reference {reference_top}, gap {gap:.4f}), candidate row exact"
        )
        for tensor in (
            hidden_shard,
            logits.tensor,
            candidates.local_indices,
            candidates.local_values,
            device_row,
            row,
            constants.shard_vocab_start,
            constants.readback_row,
        ):
            ttnn.deallocate(tensor)
        assert logit_score >= LM_HEAD_PCC


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_lm_head_logits_tp_base(tp_harness, tmp_path):
    """The LM head's logits alone against the BF16 checkpoint head (test_model_io_tp_base's first check; the
    simulator cannot run the candidate scans that follow it there)."""

    harness = tp_harness
    model_io = _model_io(harness, tmp_path)
    lm_head = harness.checkpoint.tensor(LM_HEAD_NAME)
    generator = torch.Generator().manual_seed(7400 + TP_SIZE)
    for trial in range(3):
        hidden_host = torch.randn((1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
        hidden_shard = harness.upload_sharded(hidden_host.reshape(1, 1, 1, HIDDEN_SIZE))
        logits = model_io.lm_head(hidden_shard)
        device_logits = torch.cat(
            [ttnn.to_torch(local).float() for local in ttnn.get_device_tensors(logits.tensor)], dim=3
        ).flatten()
        expected_logits = F.linear(hidden_host.float(), lm_head.float()).flatten()
        logit_score = pcc(device_logits, expected_logits)
        logger.info(f"TP{TP_SIZE} LM head logits trial {trial}: PCC {logit_score:.6f}")
        ttnn.deallocate(hidden_shard)
        ttnn.deallocate(logits.tensor)
        assert logit_score >= LM_HEAD_PCC


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_builder_dense_tp_base(tp_harness, tmp_path):
    """The provenance-bound builder on the 1 x TP mesh: the live identity (TP physical ids, the DRAM ring of every
    device), the dense components it builds without a routed-expert backend at TP1 / TP2, and the refusals of what
    needs one (and of MTP at TP != 4)."""

    harness = tp_harness
    extension = Path(ttnn._ttnn.__file__).resolve()
    caches = tmp_path if harness.caches is None else harness.caches
    prepared = prepare_live_decode(
        checkpoint_root=harness.checkpoint.root,
        component_cache_root=caches / harness.cache_label / "components",
        routed_bf4_scratch_root=caches / "bf4-experts",
        model_io_cache_root=caches / harness.cache_label / "model-io",
        tt_metal_sha=harness.tt_metal_sha,
        runtime_extension=extension,
        runtime_sha256=sha256_of(extension),
        physical_ids=harness.contract.physical_ids,
    )
    if TP_SIZE == 4:
        pytest.skip("the TP4 builder needs the BF4 cache; covered by the TP4 layer tests")
    builder = Qwen38TTNNBuilder(
        checkpoint=prepared.checkpoint,
        placement=prepared.placement,
        mesh_device=harness.mesh_device,
        mesh_contract=prepared.mesh_contract,
        provenance=prepared.provenance,
        cache_roots=prepared.cache_roots,
        collective_topology=harness.topology,
        expert_residency="streamed",
        qsa_cache_capacity=prepared.qsa_cache_capacity,
    )
    assert builder.identity.mesh_shape == MESH_SHAPE and len(builder.identity.physical_ids) == TP_SIZE
    assert builder.identity.ring_size in (7, 8) and builder.expert_streamer is None and builder.bf4_cache is None
    logger.info(
        f"TP{TP_SIZE} builder: ring {builder.identity.dram_bank_ring_order}, readers/bank "
        f"{builder.decode_dram_workers_per_bank} ({builder.decode_dram_workers_fallback}), key {builder.identity.key[:12]}"
    )
    model_io = builder._build_model_io()
    final_mixer = builder._build_final_mixer(namespace="backbone")
    gr = builder._build_gr(namespace="backbone", layer_index=0, block="attn")
    ple = builder._build_ple()
    assert len(model_io.lm_head.weights.lm_head_chunks) == 8 * (4 // TP_SIZE)
    assert final_mixer.weights.namespace == "backbone" and gr.weights.block == "attn" and ple.weights.layer_index == 1
    with pytest.raises(RuntimeError, match="needs the routed experts"):
        builder.build_backbone_layer(0)
    # MTP drafting serves at every TP (U6): like the backbone layers it needs the routed experts' owner
    with pytest.raises(RuntimeError, match="needs the routed experts"):
        builder.build_mtp_components()


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_decode_chain_tp_base(tp_harness, tmp_path):
    """Every TP base component in one enqueued chain per step, as a decode step runs them (no host sync inside a
    step): device-token embedding (all_reduce + mesh_partition) -> the branch-major residual -> layer 0's attention GR
    read / write (stats all_gather, partial all_gather_async) with the block as the identity -> its MLP GR read /
    write -> the final mixer (stats all_gather, all_reduce) -> the LM head (all_gather) -> the device greedy resolve
    (all_gathers), whose token feeds the next step. Compared per step against the tt/ oracles of the same chain: a
    collective whose semaphores land on a temporary an earlier op still uses (the TP2 reduce-scatter race) corrupts
    the chain, not an isolated call."""

    harness = tp_harness
    mesh = harness.mesh_device
    extension = Path(ttnn._ttnn.__file__)
    identity = Qwen38IOCacheIdentity(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=PINNED_TENSOR_MANIFEST_SHA256,
        tt_metal_revision=harness.tt_metal_sha,
        ttnn_runtime_sha256=sha256_of(extension),
        mesh_shape=MESH_SHAPE,
        physical_ids=harness.contract.physical_ids,
    )
    root = tmp_path if harness.caches is None else harness.caches / harness.cache_label / "model-io"
    weights = Qwen38TTNNModelIOWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        mesh,
        harness.contract,
        Qwen38IOCache(root, identity, harness.contract),
        lm_head_dtype=default_dense_weight_plan().dtype("lm_head"),
    )
    workers, _ = qualify_decode_dram_workers(mesh, DEFAULT_WORKERS_PER_DRAM_BANK)
    model_io = Qwen38TTNNModelIO(
        mesh,
        harness.contract,
        weights,
        tt_ccl=_Qwen38LazyTTCCL(mesh),
        collective_topology=harness.topology,
        decode_dram_workers_per_bank=workers,
    )
    (attn_gr, attn_reference), (mlp_gr, mlp_reference) = (_gr_pair(harness, block) for block in ("attn", "mlp"))
    mixer_weights = Qwen38TTNNFinalMixerWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        mesh,
        harness.contract,
        harness.component_cache_root,
        namespace="backbone",
        tt_metal_sha=harness.tt_metal_sha,
        weight_dtype=default_dense_weight_plan().dtype("final_mixer"),
    )
    mixer = Qwen38TTNNFinalMixer(mesh, harness.contract, mixer_weights, collective_topology=harness.topology)
    mixer_reference = Qwen38FinalMixer(Qwen38FinalMixerSource.from_checkpoint(harness.checkpoint, harness.placement))
    lm_head_weight = harness.checkpoint.tensor(LM_HEAD_NAME).float()

    token = 151644
    for step in range(4):
        # device: one enqueued chain
        token_row = model_io.embedding.upload_token_row(token)
        hidden = model_io.embedding.embed_device_token(token_row)
        residual = ttnn.repeat_interleave(hidden, repeats=RESIDUAL_BRANCHES, dim=1)
        block, state = attn_gr.read(residual)
        residual = attn_gr.write(block, state)
        block, state = mlp_gr.read(residual)
        residual = mlp_gr.write(block, state)
        final = mixer(residual)
        logits = model_io.lm_head(final)
        candidates = model_io.lm_head.greedy_candidates(logits)
        device_row = model_io.lm_head.resolve_greedy_on_device(candidates)
        device_logits = torch.cat(
            [ttnn.to_torch(local).float() for local in ttnn.get_device_tensors(logits.tensor)], dim=3
        ).flatten()
        got_residual = harness.download_sharded(residual).reshape(1, 1, RESIDUAL_WIDTH)
        device_token = int(harness.download_replicated(device_row).flatten()[0].item())

        # oracle: the same chain on the CPU
        embedded = harness.checkpoint.tensor_rows(EMBEDDING_NAME, torch.tensor([[token]], dtype=torch.long))
        host_residual = embedded.repeat(1, 1, RESIDUAL_BRANCHES)
        host_block, host_state = attn_reference.read(host_residual)
        host_residual = attn_reference.write(host_block, host_state)
        host_block, host_state = mlp_reference.read(host_residual)
        host_residual = mlp_reference.write(host_block, host_state)
        host_logits = F.linear(mixer_reference(host_residual).float(), lm_head_weight).flatten()
        residual_score, logit_score = pcc(got_residual, host_residual), pcc(device_logits, host_logits)
        reference_top = int(torch.argmax(host_logits))
        gap = float(host_logits[reference_top] - host_logits[device_token])
        logger.info(
            f"TP{TP_SIZE} chain step {step} token {token}: residual PCC {residual_score:.6f}, logits PCC "
            f"{logit_score:.6f}, device greedy {device_token} (reference {reference_top}, gap {gap:.4f})"
        )
        for tensor in (token_row, residual, final, logits.tensor, candidates.local_indices, candidates.local_values):
            ttnn.deallocate(tensor)
        ttnn.deallocate(device_row)
        assert device_token == int(torch.argmax(device_logits)), "device greedy differs from its own logits"
        assert residual_score >= GR_PCC and logit_score >= LM_HEAD_PCC and gap < 0.25
        token = device_token
    mixer_weights.deallocate()
