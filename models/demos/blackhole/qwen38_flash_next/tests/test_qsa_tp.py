# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""QSA on the 1 x TP mesh (``QWEN38_TP`` 4, 2 or 1) against the torch reference, on the real checkpoint.

``test_qsa_tp``: one checkpoint layer's eager decode, positions 0..5 with the KV and index caches carried on both sides,
the checkpoint's RoPE at each position, PCC per position.  Position 3 closes the first four-token index block (the
device needs the block's first-token RoPE for that) and positions 4 and 5 attend across the block boundary.  At this
length the 2,048-token budget covers every causal token, so the device's sparse selection and the reference's dense
attention see the same keys.

``test_qsa_tp_prefill_decode``: the served forms of one layer: a prefill of 32/128-row chunks (``short``), of two
1024-row slabs, a 128-row and a 32-row chunk (``long``) or of one 2048-row slab and the same chunks (``slab2048``), the
eager hand-off, then position-generic decode steps; every pass's rows and every step against the dense reference over
the whole sequence.  The long plans end at position 2213: from 2052 on the top-k keeps 512 of more complete blocks, so
the selection drops keys the reference also drops.

test_qsa_component.py proves ``Qwen38QSA`` against the pinned Transformers module on the CPU; this is the device side.

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=<1|2|4> pytest models/demos/blackhole/qwen38_flash_next/tests/test_qsa_tp.py
Env:  MODEL_WEIGHTS_DIR or QWEN38_CHECKPOINT; QWEN38_CACHE_ROOT optional (component cache reuse); QWEN38_QSA_ORACLE_CACHE
      optional, a directory for the reference outputs of the prefill test (``precompute_oracles()`` fills it without a
      device, so a hardware run does not spend its lease on the CPU reference).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, pcc
from models.demos.blackhole.qwen38_flash_next.tools.runtime_admission import git_identity
from models.demos.blackhole.qwen38_flash_next.tt.model import text_rope
from models.demos.blackhole.qwen38_flash_next.tt.qsa import Qwen38QSA, Qwen38QSAWeights
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.builder import RESIDENT_DEFAULT_QSA_CACHE_CAPACITY
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPE
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import (
    COMPRESS_RATIO,
    Qwen38TTNNQSA,
    Qwen38TTNNQSAChunkConstants,
    Qwen38TTNNQSAPositionConstants,
    Qwen38TTNNQSAWeights,
    chunk_handoff_ring_select_rows,
    derive_qsa_chunk_inputs,
    derive_qsa_position_inputs,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held 1 x QWEN38_TP mesh (the no-device sets are masked)",
)

POSITIONS = 6
# One device has no peer: the 1x1 mesh opens without fabric (every QSA collective is skipped at TP1).
FABRIC_KEYS = ("fabric_config", "reliability_mode", "fabric_tensix_config")
QSA_DEVICE_PARAMS = (
    DEVICE_PARAMS if TP_SIZE > 1 else {key: value for key, value in DEVICE_PARAMS.items() if key not in FABRIC_KEYS}
)


class _QSAHarness:
    """The checkpoint, mesh contract, placement and transfers of one QSA layer on the 1 x TP mesh (the shared
    ``tp_harness`` builds a four-device placement; this one takes the process's TP)."""

    def __init__(self, mesh_device, tmp_path: Path, checkpoint_root: Path) -> None:
        self.mesh_device = mesh_device
        self.checkpoint = Qwen38Checkpoint(checkpoint_root)
        self.config = self.checkpoint.config
        self.contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
        self.placement = _placement(self.config, self.contract)
        self.tt_metal_sha = git_identity(Path(ttnn.__file__).resolve().parents[2])["head"]
        self.topology = ttnn.Topology.Linear
        self.rope = Qwen38TTNNRoPE(mesh_device, self.contract, self.config)
        cache_root = os.environ.get("QWEN38_CACHE_ROOT")
        label = os.environ.get("QWEN38_CACHE_LABEL") or f"c{RESIDENT_DEFAULT_QSA_CACHE_CAPACITY}-tests"
        self.component_cache_root = tmp_path if not cache_root else Path(cache_root) / "caches" / label / "components"
        self.weight_dtype = default_dense_weight_plan().dtype("qsa")  # the served dense format (bf8 by default)

    def layer(self, layer_index: int, allocated_context: int = RESIDENT_DEFAULT_QSA_CACHE_CAPACITY):
        weights = Qwen38TTNNQSAWeights.from_checkpoint(
            self.checkpoint,
            self.placement,
            self.mesh_device,
            self.contract,
            self.component_cache_root,
            layer_index=layer_index,
            tt_metal_sha=self.tt_metal_sha,
            weight_dtype=self.weight_dtype,
        )
        module = Qwen38TTNNQSA(
            self.mesh_device,
            self.contract,
            weights,
            layer_index=layer_index,
            rms_norm_eps=self.config.rms_norm_eps,
            max_context=self.config.max_position_embeddings,
            allocated_context=allocated_context,
            collective_topology=self.topology,
        )
        return weights, module

    def upload_sharded(self, host: torch.Tensor):
        """``[1, 1, R, 2560]`` to the HIDDEN_SHARDED placement: each device its 2560 / TP columns, BF16 DRAM tiles."""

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

    def upload_replicated(self, host: torch.Tensor, *, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        if dtype == ttnn.uint32:
            host = host.to(torch.int64).to(torch.uint32)
        tensor = ttnn.from_torch(
            host.contiguous(),
            dtype=dtype,
            layout=layout,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(self.mesh_device),
        )
        self.contract.validate_tensor(tensor, placement=TensorPlacement.REPLICATED)
        return tensor

    def download_sharded(self, tensor) -> torch.Tensor:
        """The device shards concatenated on the hidden axis, FP32."""

        return torch.cat([ttnn.to_torch(shard).to(torch.float32) for shard in ttnn.get_device_tensors(tensor)], dim=3)


def _placement(config, contract: Qwen38MeshContract):
    """``Qwen38Placement`` on the opened mesh; until it admits 1 x TP meshes (the TP-base change), a stand-in with the
    three fields the QSA loader reads."""

    try:
        return Qwen38Placement(config, mesh_shape=MESH_SHAPE, physical_ids=contract.physical_ids)
    except ValueError:
        if TP_SIZE == 4:
            raise
        return SimpleNamespace(config=config, mesh_shape=MESH_SHAPE, physical_ids=contract.physical_ids)


@pytest.fixture
def qsa_harness(mesh_device, tmp_path, device_checkpoint_dir):
    return _QSAHarness(mesh_device, tmp_path, device_checkpoint_dir)


@run_for_blackhole()
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [QSA_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("layer_index", [3, DIMS.layers - 1])  # the first and the last QSA layer (first model: 3, 47)
def test_qsa_tp(qsa_harness, layer_index, pcc_thresholds):
    harness = qsa_harness
    weights, module = harness.layer(layer_index)
    reference = Qwen38QSA(Qwen38QSAWeights.from_checkpoint(harness.checkpoint, layer_index))
    generator = torch.Generator().manual_seed(2000 + layer_index)
    hidden = torch.randn((1, POSITIONS, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    cos_table, sin_table = text_rope(harness.config, batch=1, length=POSITIONS)

    state = module.allocate_state()
    reference_state = None
    scores = []
    try:
        for position in range(POSITIONS):
            token = hidden[:, position : position + 1]
            device_token = harness.upload_sharded(token.reshape(1, 1, 1, HIDDEN_SIZE))
            # The production uploader (ttnn/model.py Qwen38TTNNRoPE.for_position, passed through by ttnn/layer.py
            # forward_decode): block_start_cos/sin are the block's first-token RoPE at positions 3 mod 4, else None.
            rope = harness.rope.for_position(position)
            result = module.forward_decode(
                device_token,
                state,
                cos=rope.cos,
                sin=rope.sin,
                block_start_cos=rope.block_start_cos,
                block_start_sin=rope.block_start_sin,
                position=position,
            )
            state = result.state
            got = harness.download_sharded(result.hidden_sharded).reshape(1, 1, HIDDEN_SIZE)
            ttnn.deallocate(device_token)
            ttnn.deallocate(result.hidden_sharded)
            rope.deallocate()

            expected, reference_state, selected = reference.forward(
                token,
                (cos_table[:, : position + 1], sin_table[:, : position + 1]),
                torch.zeros((1, 1, 1, position + 1), dtype=torch.float32),
                state=reference_state,
            )
            assert bool(selected.all()), "the reference's token budget must cover every causal token at this length"
            assert state.next_position == position + 1
            assert (state.compressed_blocks, state.raw_tail_count) == divmod(position + 1, COMPRESS_RATIO)
            score = pcc(got, expected)
            scores.append(score)
            logger.info(
                f"TP{TP_SIZE} layer {layer_index} position {position}: PCC {score:.6f}, "
                f"device selected {result.selection.valid_token_count} tokens"
            )
        assert min(scores) >= pcc_thresholds["test_qsa_tp"], f"PCCs {scores}"
    finally:
        module.release_state(state)
        module.deallocate()
        weights.deallocate()


# --------------------------------------------------------------------------- prefill chunks, hand-off, generic decode

# (rows, start) passes of a prefill and the decode steps after its hand-off (the hand-off reads the 32-row form, so a
# plan ends with it).
PREFILL_PLANS = {
    "short": ([(32, 0), (128, 32), (32, 160)], 5),
    "long": ([(1024, 0), (1024, 1024), (128, 2048), (32, 2176)], 6),
    # the largest slab (its query-gate linear runs in row blocks at TP2 and TP1); the long plan's tokens
    "slab2048": ([(2048, 0), (128, 2048), (32, 2176)], 6),
}
PREFILL_LAYER = 3
PREFILL_SEED = 3100


def _prefill_length(plan: str) -> int:
    passes, steps = PREFILL_PLANS[plan]
    return sum(rows for rows, _ in passes) + steps


def _prefill_inputs(config, plan: str):
    """The plan's hidden rows ``[1, L, 2560]`` and the checkpoint RoPE ``[1, L, 64]`` (host BF16)."""

    length = _prefill_length(plan)
    generator = torch.Generator().manual_seed(PREFILL_SEED + length)
    hidden = torch.randn((1, length, HIDDEN_SIZE), generator=generator).to(torch.bfloat16)
    cos, sin = text_rope(config, batch=1, length=length)
    return hidden, cos, sin


def _oracle_path(plan: str) -> Path | None:
    """The reference rows depend only on the sequence (its length seeds the inputs): plans of one length share them."""

    root = os.environ.get("QWEN38_QSA_ORACLE_CACHE")
    return None if not root else Path(root) / f"qsa-l{PREFILL_LAYER}-s{PREFILL_SEED}-{_prefill_length(plan)}.pt"


def _oracle_rows(checkpoint: Qwen38Checkpoint, plan: str) -> torch.Tensor:
    """The dense reference's output rows ``[L, 2560]`` FP32 over the plan's whole sequence (cached when
    QWEN38_QSA_ORACLE_CACHE names a directory)."""

    path = _oracle_path(plan)
    if path is not None and path.exists():
        return torch.load(path)
    hidden, cos, sin = _prefill_inputs(checkpoint.config, plan)
    length = hidden.shape[1]
    visible = torch.ones(length, length, dtype=torch.bool).tril()
    mask = torch.where(visible, torch.tensor(0.0), torch.tensor(torch.finfo(torch.float32).min)).view(1, 1, length, -1)
    reference = Qwen38QSA(Qwen38QSAWeights.from_checkpoint(checkpoint, PREFILL_LAYER))
    with torch.no_grad():
        output, _, _ = reference.forward(hidden, (cos, sin), mask)
    rows = output[0].float()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(rows, path)
    return rows


def precompute_oracles(checkpoint_root: str | None = None) -> None:
    """Fill QWEN38_QSA_ORACLE_CACHE with every plan's reference rows (CPU only; run before taking the hardware)."""

    root = checkpoint_root or os.environ.get("QWEN38_CHECKPOINT") or os.environ["MODEL_WEIGHTS_DIR"]
    checkpoint = Qwen38Checkpoint(Path(root))
    for plan in PREFILL_PLANS:
        rows = _oracle_rows(checkpoint, plan)
        logger.info(f"QSA oracle {plan}: {tuple(rows.shape)} -> {_oracle_path(plan)}")


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [QSA_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("plan", sorted(PREFILL_PLANS))
def test_qsa_tp_prefill_decode(qsa_harness, plan, pcc_thresholds):
    harness = qsa_harness
    passes, steps = PREFILL_PLANS[plan]
    prefilled = sum(rows for rows, _ in passes)
    expected = _oracle_rows(harness.checkpoint, plan)
    hidden, cos, sin = _prefill_inputs(harness.config, plan)
    weights, module = harness.layer(PREFILL_LAYER)
    blocks = module.allocated_compressed_blocks
    mesh, contract = harness.mesh_device, harness.contract
    position_constants = Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    state = module.allocate_generic_state()
    chunk_states, chunk_constants = {}, {}
    scores: dict[str, float] = {}

    def rope_rows(table: torch.Tensor, positions) -> object:
        return harness.upload_replicated(table[0, list(positions)].reshape(1, 1, -1, 64))

    def scalar(value: int):
        return harness.upload_replicated(torch.tensor([[[[value]]]]), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    def record(label: str, got: torch.Tensor, want: torch.Tensor) -> None:
        scores[label] = pcc(got, want)
        logger.info(f"TP{TP_SIZE} {plan} {label}: PCC {scores[label]:.6f}")

    try:
        for rows, start in passes:
            if rows not in chunk_constants:
                chunk_constants[rows] = Qwen38TTNNQSAChunkConstants.build(mesh, contract, blocks, rows=rows)
                chunk_states[rows] = module.allocate_chunk_state(rows)
            constants = chunk_constants[rows]
            position = scalar(start)
            chunk = derive_qsa_chunk_inputs(position, position_constants, constants)
            # model.chunk_rope_host_rows: lane i of the block-start rows is the row of P + 4i, the last block's row past
            # rows / 4
            block_positions = [min(start + 4 * i, start + rows - 4) for i in range(constants.block_tiles * 32)]
            ropes = (
                rope_rows(cos, range(start, start + rows)),
                rope_rows(sin, range(start, start + rows)),
                rope_rows(cos, block_positions),
                rope_rows(sin, block_positions),
            )
            hidden_rows = harness.upload_sharded(hidden[:, start : start + rows].reshape(1, 1, rows, HIDDEN_SIZE))
            output = module.forward_chunk_generic(
                hidden_rows,
                state,
                chunk_states[rows],
                cos=ropes[0],
                sin=ropes[1],
                block_start_cos=ropes[2],
                block_start_sin=ropes[3],
                chunk=chunk,
                constants=constants,
            )
            got = harness.download_sharded(output).reshape(rows, HIDDEN_SIZE)
            for tensor in (output, hidden_rows, position, *ropes):
                ttnn.deallocate(tensor)
            chunk.deallocate()
            want = expected[start : start + rows]
            record(f"{rows}-row pass at P={start}", got, want)
            past = max(0, 2052 - start)  # the rows whose selection drops blocks (complete blocks > 512)
            if past < rows:
                record(f"rows {start + past}..{start + rows - 1} (past the budget)", got[past:], want[past:])

        ring_select = harness.upload_replicated(chunk_handoff_ring_select_rows(prefilled))
        module.handoff_chunk_state(state, chunk_states[32], ring_select=ring_select, open_block=prefilled % 32 != 0)
        ttnn.deallocate(ring_select)
        for position in range(prefilled, prefilled + steps):
            device_position = scalar(position)
            inputs = derive_qsa_position_inputs(device_position, position_constants)
            token = harness.upload_sharded(hidden[:, position : position + 1].reshape(1, 1, 1, HIDDEN_SIZE))
            ropes = (
                rope_rows(cos, [position]),
                rope_rows(sin, [position]),
                rope_rows(cos, [position & ~3]),
                rope_rows(sin, [position & ~3]),
            )
            output = module.forward_decode_generic(
                token,
                state,
                cos=ropes[0],
                sin=ropes[1],
                block_start_cos=ropes[2],
                block_start_sin=ropes[3],
                position=inputs,
            )
            got = harness.download_sharded(output).reshape(HIDDEN_SIZE)
            for tensor in (output, token, device_position, *ropes):
                ttnn.deallocate(tensor)
            inputs.deallocate()
            record(f"generic decode P={position}", got, expected[position])
        logger.info(f"TP{TP_SIZE} {plan}: min PCC {min(scores.values()):.6f} over {len(scores)} checks")
        failing = {label: score for label, score in scores.items() if score < pcc_thresholds["test_qsa_tp"]}
        assert not failing, f"below {pcc_thresholds['test_qsa_tp']}: {failing}"
    finally:
        for chunk_state in chunk_states.values():
            module.release_chunk_state(chunk_state)
        for constants in chunk_constants.values():
            constants.deallocate()
        module.release_generic_state(state)
        position_constants.deallocate()
        module.deallocate()
        weights.deallocate()
