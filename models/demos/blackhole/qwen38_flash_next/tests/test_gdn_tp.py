# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GDN on the 1 x TP mesh (``QWEN38_TP`` = 4, 2 or 1) against the torch reference on one checkpoint layer.

- ``test_gdn_tp``: decode positions 0..3 (one FIR ring of the kernel-4 causal conv), the recurrent and conv state
  carried on both sides, PCC per position.
- ``test_gdn_tp_slab``: decode 5 positions, a 256-row prefill slab (full commit), the hand-off, 2 decode positions.
- ``test_gdn_tp_prefill``: decode 3 positions, a 32-row prefill chunk (commit of every row through the selectors), a
  128-row chunk (full commit, the 32-row form's history shared), the hand-off back to the ring, 2 more decode positions;
  PCC per segment against ``Qwen38GDN`` over the same 165 positions, and the carried recurrent state.

test_gdn_component.py proves ``Qwen38GDN`` against the pinned Transformers module on the CPU; this is the device side.
The harness here needs only the mesh contract (no ``Qwen38Placement``), so it runs at every admitted width.

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_tp.py -v -s
Env:  MODEL_WEIGHTS_DIR (or QWEN38_CHECKPOINT); QWEN38_CACHE_ROOT optional (component cache reuse); TP2 needs the
      1x2 fabric (``TT_MESH_GRAPH_DESC_PATH`` on the 400G pair), TP1 opens a 1x1 mesh without fabric.
"""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, pcc
from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import git_identity
from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDN, Qwen38GDNWeights
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    MIN_SLAB_ROWS,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import (
    CONV_KERNEL_SIZE,
    Qwen38TTNNGDN,
    Qwen38TTNNGDNWeights,
    build_rows_selectors,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh (the no-device sets are masked)",
)

POSITIONS = 4
# A 1x1 mesh runs no collective: no fabric. The 1x2 and 1x4 lines run the model's FABRIC_1D.
GDN_DEVICE_PARAMS = (
    {**DEVICE_PARAMS, "fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None}
    if TP_SIZE == 1
    else DEVICE_PARAMS
)
PROJECTION_DTYPES = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b}


class GDNHarness:
    """The checkpoint, the mesh contract and the hidden-sharded transfers of one GDN layer on the 1 x TP mesh."""

    def __init__(self, mesh_device, tmp_path: Path, checkpoint_root: Path) -> None:
        self.mesh_device = mesh_device
        self.checkpoint = Qwen38Checkpoint(checkpoint_root)
        self.contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
        self.tt_metal_sha = git_identity(Path(ttnn.__file__).resolve().parents[2])["head"]
        self.topology = ttnn.Topology.Linear
        cache_root = os.environ.get("QWEN38_CACHE_ROOT")
        self.cache_root = tmp_path if not cache_root else Path(cache_root) / "caches" / "gdn-tp-tests" / "components"

    def upload_sharded(self, host: torch.Tensor):
        """``[1,1,R,2560]`` to the HIDDEN_SHARDED placement (each device its 2560/TP-column slice), BF16 DRAM tiles."""

        assert host.ndim == 4 and host.shape[3] == HIDDEN_SIZE, tuple(host.shape)
        tensor = ttnn.from_torch(
            host.to(torch.bfloat16).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 3)),
        )
        self.contract.validate_tensor(tensor, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
        return tensor

    def upload_replicated(self, host: torch.Tensor, dtype):
        return ttnn.from_torch(
            host.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(self.mesh_device),
        )

    @staticmethod
    def download_sharded(tensor, dim: int = 3) -> torch.Tensor:
        """The device shards concatenated on ``dim``, FP32."""

        return torch.cat([ttnn.to_torch(shard).to(torch.float32) for shard in ttnn.get_device_tensors(tensor)], dim=dim)

    def build(self, layer_index: int, projection_dtype):
        weights = Qwen38TTNNGDNWeights.from_checkpoint(
            self.checkpoint,
            self.mesh_device,
            self.contract,
            self.cache_root,
            layer_index=layer_index,
            tt_metal_sha=self.tt_metal_sha,
            projection_dtype=projection_dtype,
        )
        module = Qwen38TTNNGDN(self.mesh_device, self.contract, weights, collective_topology=self.topology)
        reference = Qwen38GDN(Qwen38GDNWeights.from_checkpoint(self.checkpoint, layer_index, tp_size=TP_SIZE))
        return weights, module, reference


@pytest.fixture
def gdn_harness(mesh_device, tmp_path, device_checkpoint_dir):
    return GDNHarness(mesh_device, tmp_path, device_checkpoint_dir)


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("projection", ["bf16", "bf8"])
# the first and the last GDN layer (layers 3 mod 4 are QSA; first model: 0, 46)
@pytest.mark.parametrize("layer_index", [0, DIMS.layers - 2])
def test_gdn_tp(gdn_harness, layer_index, projection, pcc_thresholds, record_property):
    harness = gdn_harness
    weights, module, reference = harness.build(layer_index, PROJECTION_DTYPES[projection])
    generator = torch.Generator().manual_seed(1000 + layer_index)
    hidden = torch.randn((1, POSITIONS, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)

    state = module.allocate_state()
    reference_state = None
    try:
        for position in range(POSITIONS):
            token = hidden[:, position : position + 1]
            device_token = harness.upload_sharded(token.reshape(1, 1, 1, HIDDEN_SIZE))
            result = module.forward_decode(device_token, state)
            assert result.state is state, "GDN replaced its fixed-address state"
            got = harness.download_sharded(result.hidden_sharded).reshape(1, 1, HIDDEN_SIZE)
            ttnn.deallocate(device_token)
            ttnn.deallocate(result.hidden_sharded)

            expected, reference_state = reference.forward(token, reference_state)
            score = pcc(got, expected)
            logger.info(f"TP{TP_SIZE} {projection} layer {layer_index} position {position}: PCC {score:.6f}")
            record_property(f"position{position}", f"{score:.6f}")
            assert score >= pcc_thresholds["test_gdn_tp"], f"position {position}: PCC {score:.6f}"
        state_score = pcc(harness.download_sharded(state.recurrent, dim=1), reference_state.recurrent)
        logger.info(f"TP{TP_SIZE} {projection} layer {layer_index} recurrent state: PCC {state_score:.6f}")
        record_property("state", f"{state_score:.6f}")
        assert state_score >= pcc_thresholds["test_gdn_tp"]
        assert state.recurrent.dtype == ttnn.float32
    finally:
        state.deallocate()
        weights.deallocate()


@run_for_blackhole()
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("projection", ["bf16", "bf8"])
@pytest.mark.parametrize("layer_index", [0])
def test_gdn_tp_prefill(gdn_harness, layer_index, projection, pcc_thresholds, record_property):
    harness = gdn_harness
    weights, module, reference = harness.build(layer_index, PROJECTION_DTYPES[projection])
    generator = torch.Generator().manual_seed(2000 + layer_index)
    sizes = (3, 32, 128, 2)
    hidden = torch.randn((1, sum(sizes), HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    segments = torch.split(hidden, sizes, dim=1)
    expected, reference_state = [], None
    for segment in segments:
        output, reference_state = reference.forward(segment, reference_state)
        expected.append(output)

    owned = []
    state = module.allocate_state()
    constants32 = module.allocate_rows_constants(32)
    constants128 = module.allocate_rows_constants(128)
    rows32 = module.allocate_rows_state(constants32)
    rows128 = module.allocate_rows_state(constants128, history=rows32.history)
    try:
        got = []

        def decode(segment):
            outputs = []
            for row in range(segment.shape[1]):
                token = harness.upload_sharded(segment[:, row : row + 1].reshape(1, 1, 1, HIDDEN_SIZE))
                result = module.forward_decode(token, state)
                outputs.append(harness.download_sharded(result.hidden_sharded))
                ttnn.deallocate(token)
                ttnn.deallocate(result.hidden_sharded)
            return torch.cat(outputs, dim=2)

        got.append(decode(segments[0]))
        position = sizes[0]

        # the 32-row chunk: every row committed through the selectors (accept count 31)
        module.sync_rows_history_from_state(state, rows32)
        rows_input = harness.upload_sharded(segments[1].reshape(1, 1, 32, HIDDEN_SIZE))
        owned.append(rows_input)
        result = module.forward_rows(rows_input, state, rows32)
        got.append(harness.download_sharded(result.hidden_rows))
        accepted = harness.upload_replicated(torch.full((1, 1, 1, 1), 31.0), ttnn.float32)
        owned.append(accepted)
        selectors = build_rows_selectors(accepted, constants32)
        module.commit_rows(state, rows32, selectors)
        if result.final_state is not None:
            ttnn.deallocate(result.final_state)
        selectors.deallocate()
        position += 32

        # the 128-row chunk: the full commit of the pass's own final state, the 32-row history shared
        rows_input = harness.upload_sharded(segments[2].reshape(1, 1, 128, HIDDEN_SIZE))
        owned.append(rows_input)
        result = module.forward_rows(rows_input, state, rows128)
        got.append(harness.download_sharded(result.hidden_rows))
        module.commit_rows_full(state, rows128, result.final_state)
        position += 128

        # the hand-off to the ring: the next token's slot is position % 4
        state.conv_phase = position % CONV_KERNEL_SIZE
        module.sync_state_from_rows_history(rows32, state)
        got.append(decode(segments[3]))

        for index, (actual, reference_rows) in enumerate(zip(got, expected)):
            score = pcc(actual.reshape(-1, HIDDEN_SIZE), reference_rows.reshape(-1, HIDDEN_SIZE))
            logger.info(
                f"TP{TP_SIZE} {projection} layer {layer_index} segment {index} ({sizes[index]} rows): PCC {score:.6f}"
            )
            record_property(f"segment{index}_rows{sizes[index]}", f"{score:.6f}")
            assert score >= pcc_thresholds["test_gdn_tp"], f"segment {index}: PCC {score:.6f}"
        state_score = pcc(harness.download_sharded(state.recurrent, dim=1), reference_state.recurrent)
        logger.info(
            f"TP{TP_SIZE} {projection} layer {layer_index} recurrent state after 165 positions: PCC {state_score:.6f}"
        )
        record_property("state", f"{state_score:.6f}")
        assert state_score >= pcc_thresholds["test_gdn_tp"]
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        rows128.deallocate()
        rows32.deallocate()
        constants128.deallocate()
        constants32.deallocate()
        state.deallocate()
        weights.deallocate()


@run_for_blackhole()
@pytest.mark.timeout(3600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [GDN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("projection", ["bf8"])
@pytest.mark.parametrize("slab_rows", [MIN_SLAB_ROWS])
def test_gdn_tp_slab(gdn_harness, slab_rows, projection, pcc_thresholds, record_property):
    """Decode 5 positions, one prefill slab (the row-shift FIR, the 2D-multicast linears: off TP4 the in-projection in
    column blocks and the temporaries in DRAM, the full commit), the hand-off, 2 decode positions; against the
    oracle."""

    harness = gdn_harness
    weights, module, reference = harness.build(0, PROJECTION_DTYPES[projection])
    generator = torch.Generator().manual_seed(3000)
    sizes = (5, slab_rows, 2)
    hidden = torch.randn((1, sum(sizes), HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    segments = torch.split(hidden, sizes, dim=1)
    expected, reference_state = [], None
    for segment in segments:
        output, reference_state = reference.forward(segment, reference_state)
        expected.append(output)

    state = module.allocate_state()
    constants = module.allocate_rows_constants(slab_rows)
    rows_state = module.allocate_rows_state(constants)
    rows_input = None
    try:
        got = []

        def decode(segment):
            outputs = []
            for row in range(segment.shape[1]):
                token = harness.upload_sharded(segment[:, row : row + 1].reshape(1, 1, 1, HIDDEN_SIZE))
                result = module.forward_decode(token, state)
                outputs.append(harness.download_sharded(result.hidden_sharded))
                ttnn.deallocate(token)
                ttnn.deallocate(result.hidden_sharded)
            return torch.cat(outputs, dim=2)

        got.append(decode(segments[0]))
        module.sync_rows_history_from_state(state, rows_state)
        rows_input = harness.upload_sharded(segments[1].reshape(1, 1, slab_rows, HIDDEN_SIZE))
        result = module.forward_rows(rows_input, state, rows_state)
        got.append(harness.download_sharded(result.hidden_rows))
        module.commit_rows_full(state, rows_state, result.final_state)
        state.conv_phase = (sizes[0] + slab_rows) % CONV_KERNEL_SIZE
        module.sync_state_from_rows_history(rows_state, state)
        got.append(decode(segments[2]))

        for index, (actual, reference_rows) in enumerate(zip(got, expected)):
            score = pcc(actual.reshape(-1, HIDDEN_SIZE), reference_rows.reshape(-1, HIDDEN_SIZE))
            logger.info(
                f"TP{TP_SIZE} {projection} slab sequence segment {index} ({sizes[index]} rows): PCC {score:.6f}"
            )
            record_property(f"segment{index}_rows{sizes[index]}", f"{score:.6f}")
            assert score >= pcc_thresholds["test_gdn_tp"], f"segment {index}: PCC {score:.6f}"
        state_score = pcc(harness.download_sharded(state.recurrent, dim=1), reference_state.recurrent)
        logger.info(f"TP{TP_SIZE} {projection} slab sequence recurrent state: PCC {state_score:.6f}")
        record_property("state", f"{state_score:.6f}")
        assert state_score >= pcc_thresholds["test_gdn_tp"]
    finally:
        if rows_input is not None:
            ttnn.deallocate(rows_input)
        rows_state.deallocate()
        constants.deallocate()
        state.deallocate()
        weights.deallocate()
