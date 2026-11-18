# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A host-routed MoE layer captured as a segmented trace (ttnn/segments.py) and replayed equals its eager forward,
bitwise, at the process TP (``QWEN38_TP`` 1 or 2; the cut is TP-free).

The eager forward runs first (it compiles every program and allocates ``host_routed_input``), then the same layer is
captured with the recorder's cut (two segments: up to the readback, then the gate / reduce-scatter / routed add) and
replayed by ``Qwen38SegmentReplayer`` for two inputs rewritten in place, each against a fresh eager forward on the same
input. The host routed callable is a cheap deterministic function of (hidden, indices, scores) so the two sides see
the same routed sum whenever they see the same routing.

Run (simulator, no lock):  QWEN38_TP=1 TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CHECKPOINT=/data/models/Qwen3.8-Flash-Next \\
    pytest models/demos/blackhole/qwen38_flash_next/tests/test_segments_device.py -s
(TP2: QWEN38_TP=2 and libttsim_bh_x2.so; hardware: under /data/tools/tt-hw without the simulator.)
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    FABRIC_CONFIG,
    MESH_SHAPE,
    TP_SIZE,
    Qwen38MeshContract,
    TensorPlacement,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    HIDDEN_SIZE,
    Qwen38HostRoutedExperts,
    Qwen38TTNNMoE,
    Qwen38TTNNMoESyncPolicy,
    Qwen38TTNNMoEWeights,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.segments import Qwen38SegmentRecorder, Qwen38SegmentReplayer

device_test = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 with the mesh (or the simulator) held",
)
LAYER = int(os.environ.get("QWEN38_SEGMENTS_TEST_LAYER", "3"))


def _checkpoint() -> Qwen38Checkpoint:
    root = os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next")
    if not Path(root).is_dir():
        pytest.skip(f"no checkpoint at {root}")
    return Qwen38Checkpoint(root)


def routed(layer, hidden, indices, scores, out=None):
    """Deterministic stand-in for the CPU experts: depends on every input, exact in fp32."""

    weights = (scores.float() * (indices.float() + 1.0) / 512.0).sum(dim=1, keepdim=True)
    result = hidden.float() * weights + (layer + 1) * 1e-3
    if out is not None:
        out.copy_(result)
        return out
    return result


def _bits(tensor) -> list[torch.Tensor]:
    return [ttnn.to_torch(local).view(torch.int16) for local in ttnn.get_device_tensors(tensor)]


@device_test
@pytest.mark.parametrize("overlap", [False, True], ids=["one-cut", "overlapped"])
def test_host_routed_moe_segmented_replay_equals_eager(tmp_path, overlap):
    """``overlapped``: the layer cut twice (readback | shared expert, gate, reduce-scatter | routed add), the readback
    read on the second command queue behind an event while the shared expert's segment runs."""

    if TP_SIZE > 1:
        ttnn.set_fabric_config(
            FABRIC_CONFIG["config"], FABRIC_CONFIG["reliability_mode"], None, FABRIC_CONFIG["fabric_tensix_config"]
        )
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(*MESH_SHAPE), l1_small_size=24576, trace_region_size=0, num_command_queues=2
    )
    try:
        mesh.enable_program_cache()
        contract = Qwen38MeshContract(tuple(int(device) for device in mesh.get_device_ids()))
        tt_ccl = None
        if TP_SIZE > 1:
            from models.ttt_compat.tt.ccl import TT_CCL

            tt_ccl = TT_CCL(mesh)
        weights = Qwen38TTNNMoEWeights.from_checkpoint(
            _checkpoint(), None, mesh, contract, tmp_path, layer_index=LAYER, tt_metal_sha="0" * 40
        )
        # the serving policy: no host drain between stages (a drain inside a capture is fatal)
        moe = Qwen38TTNNMoE(
            mesh,
            contract,
            weights,
            tt_ccl=tt_ccl,
            rows=1,
            synchronization_policy=Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC,
        )
        mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 3))

        def host_hidden(seed: int):
            generator = torch.Generator().manual_seed(seed)
            return ttnn.from_torch(
                torch.randn((1, 1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=mapper,
            )

        hidden = ttnn.from_torch(
            torch.zeros((1, 1, 1, HIDDEN_SIZE), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
        contract.validate_tensor(hidden, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)

        def eager(seed: int) -> list[torch.Tensor]:
            ttnn.copy_host_to_device_tensor(host_hidden(seed), hidden)
            result = moe.forward(hidden, Qwen38HostRoutedExperts(LAYER, routed))
            ttnn.synchronize_device(mesh)
            bits = _bits(result.hidden_sharded)
            ttnn.deallocate(result.hidden_sharded)
            return bits

        reference = {seed: eager(seed) for seed in (11, 12)}  # warm: programs, host_routed_input
        recorder = Qwen38SegmentRecorder(mesh, overlap=overlap)
        with recorder.capture("moe") as trace:
            experts = Qwen38HostRoutedExperts(
                LAYER, routed, cut=recorder.host_routed_cut, resume=recorder.host_routed_resume
            )
            output = moe.forward(hidden, experts)
        assert trace.segments == (3 if overlap else 2) and trace.layers() == (LAYER,)
        replayer = Qwen38SegmentReplayer(mesh, read_cq_id=1 if overlap else None)
        try:
            for seed in (11, 12, 11):
                ttnn.copy_host_to_device_tensor(host_hidden(seed), hidden)
                assert replayer.run(trace) == trace.segments
                ttnn.synchronize_device(mesh)
                got = _bits(output.hidden_sharded)
                for device, (actual, expected) in enumerate(zip(got, reference[seed], strict=True)):
                    assert torch.equal(actual, expected), f"seed {seed} device {device}: replay differs from eager"
                logger.info(
                    f"TP{TP_SIZE} layer {LAYER} overlap {overlap} seed {seed}: segmented replay == eager (bitwise)"
                )
            assert replayer.counters.cuts == 3
        finally:
            trace.release(mesh)
            ttnn.deallocate(output.hidden_sharded)
            ttnn.deallocate(hidden)
            moe.release_owned_buffers()
    finally:
        ttnn.close_mesh_device(mesh)
        if TP_SIZE > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
