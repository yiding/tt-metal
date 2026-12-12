# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The batch's shared GDN rows body (``Qwen38TTNNGDN.forward_rows_shared``: one gather, one in-projection, one
out-projection and one reduce-scatter over the lane-major tile, each lane's verify-rows fold on its own B=1 state)
against each lane's own ``forward_rows(..., full_tile=True)`` on the same inputs and states, with checkpoint layer 0:
the output rows, every prefix state, the landed q|k|v, then the commit's recurrent state and FIR history, bitwise.
Q6: at 2, 3 and 4 lanes (the MTP batch serves 2..4), with G4's one q/k lanes launch (TP2 default) and with G2's
per-lane scans (the shared body's fallback when ``gdn_rows_scan.shared_qk_plan`` gives no placement).

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_rows_shared_device.py
"""

import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    HIDDEN_SIZE,
    assert_tensors_equal,
    download_shards,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.gdn import Qwen38TTNNGDN, Qwen38TTNNGDNWeights

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

ACCEPTED = (3, 1, 2, 1)  # drafts accepted per lane (lanes 0 .. 3)


def _inputs(rows: int, seed: int, lanes: int):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.zeros(1, 1, 32, HIDDEN_SIZE)
    hidden[:, :, : lanes * rows] = torch.randn(1, 1, lanes * rows, HIDDEN_SIZE, generator=generator)
    state_shape = (lanes, gdn_module.VALUE_HEADS, gdn_module.HEAD_DIM, gdn_module.HEAD_DIM)
    recurrent = torch.randn(state_shape, generator=generator) * 0.05
    history = torch.zeros(lanes, 1, 1, 32, gdn_module.QKV_WIDTH)
    history[:, :, :, : gdn_module.CONV_HISTORY_ROWS] = torch.randn(
        lanes, 1, 1, gdn_module.CONV_HISTORY_ROWS, gdn_module.QKV_WIDTH, generator=generator
    )
    return hidden.to(torch.bfloat16), recurrent, (history * 0.5).to(torch.bfloat16)


class _Layer:
    """Layer 0 with one B=1 state and rows state per lane (the batch's per-lane states)."""

    def __init__(self, harness, rows: int, lanes: int) -> None:
        self.harness, self.mesh, self.rows, self.lanes_count = harness, harness.mesh_device, rows, lanes
        self.weights = Qwen38TTNNGDNWeights.from_checkpoint(
            harness.checkpoint,
            self.mesh,
            harness.contract,
            harness.component_cache_root,
            layer_index=0,
            tt_metal_sha=harness.tt_metal_sha,
        )
        self.module = Qwen38TTNNGDN(self.mesh, harness.contract, self.weights, collective_topology=harness.topology)
        self.constants = self.module.allocate_rows_constants(rows)
        self.lanes = [
            (self.module.allocate_state(), self.module.allocate_rows_state(self.constants)) for _ in range(lanes)
        ]
        self.moves = mtp_batch.Qwen38TTNNBatchMoves.build(self.mesh, harness.contract, lanes=lanes, rows=rows)
        self.batch = SimpleNamespace(
            compute_config=ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
            )
        )

    def load(self, recurrent, history) -> None:
        for u, (state, rows_state) in enumerate(self.lanes):
            for host, target, dtype, dim in (
                (recurrent[u : u + 1], state.recurrent, ttnn.float32, 1),
                (history[u], rows_state.history, ttnn.bfloat16, 3),
            ):
                source = upload(self.mesh, host, dtype, shard_dim=dim)
                gdn_module._copy_inplace(source, target, label="test state")
                ttnn.deallocate(source)

    def snapshot(self):
        """Every lane's prefix states and landed q|k|v."""

        return [
            (download_shards(fused.gdn_rows_scan.buffers_of(rows_state).prefix), download_shards(rows_state.qkv))
            for _, rows_state in self.lanes
        ]

    def commit(self):
        committed = []
        for u, (state, rows_state) in enumerate(self.lanes):
            accepted = upload(self.mesh, torch.full((1, 1, 1, 1), float(ACCEPTED[u])), ttnn.float32)
            selectors = gdn_module.build_rows_selectors(accepted, self.constants)
            self.module.commit_rows(state, rows_state, selectors)
            selectors.deallocate()
            ttnn.deallocate(accepted)
            committed.append((download_shards(state.recurrent), download_shards(rows_state.history)))
        return committed

    def per_lane(self, hidden, recurrent, history):
        self.load(recurrent, history)
        outputs = []
        for u, (state, rows_state) in enumerate(self.lanes):
            own = torch.zeros_like(hidden)
            own[:, :, : self.rows] = hidden[:, :, u * self.rows : (u + 1) * self.rows]
            tile = self.harness.upload_sharded(own)
            result = self.module.forward_rows(tile, state, rows_state, full_tile=True)
            outputs.append([shard[:, :, : self.rows] for shard in download_shards(result.hidden_rows)])
            ttnn.deallocate(tile)
            ttnn.deallocate(result.hidden_rows)
        return outputs, self.snapshot(), self.commit()

    def shared(self, hidden, recurrent, history):
        self.load(recurrent, history)
        assert self.module.rows_shared_admits(self.lanes), "the shared body does not serve the lanes"
        tile = self.harness.upload_sharded(hidden)
        l1 = ttnn.L1_MEMORY_CONFIG
        output = self.module.forward_rows_shared(
            tile,
            self.lanes,
            extract=lambda source, u, output_tensor=None: mtp_batch._move(
                self.batch, self.moves.extract[u], source, l1, output_tensor
            ),
            merge=lambda tiles: mtp_batch._merge(self.batch, self.moves, tiles, l1),
        )
        shards = download_shards(output)
        ttnn.deallocate(tile)
        ttnn.deallocate(output)
        for shard in shards:
            past = shard[:, :, self.lanes_count * self.rows :]
            assert torch.count_nonzero(past) == 0, "rows past the lanes are not zero"
        outputs = [
            [shard[:, :, u * self.rows : (u + 1) * self.rows] for shard in shards] for u in range(self.lanes_count)
        ]
        return outputs, self.snapshot(), self.commit()


def _equal(got, want, label):
    for device, (g, w) in enumerate(zip(got, want, strict=True)):
        assert_tensors_equal(g, w, f"{label}, device {device}")


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("lanes_qk", ["1", "0"], ids=["g4-qk-lanes", "g2-per-lane"])
@pytest.mark.parametrize("lanes", [2, 3, 4])
@pytest.mark.parametrize("rows", [5, 2])
def test_gdn_rows_shared_is_the_lanes_alone(tp_harness, monkeypatch, rows, lanes, lanes_qk):
    if lanes_qk == "0":
        monkeypatch.setattr(fused.gdn_rows_scan, "shared_qk_plan", lambda mesh, lanes, rows: None)
    layer = _Layer(tp_harness, rows, lanes)
    hidden, recurrent, history = _inputs(rows, 5200 + rows + 100 * (lanes - 2), lanes)
    want = layer.per_lane(hidden, recurrent, history)
    got = layer.shared(hidden, recurrent, history)
    for u in range(lanes):
        _equal(got[0][u], want[0][u], f"lane {u}: output rows")
        _equal(got[1][u][0], want[1][u][0], f"lane {u}: prefix states")
        _equal(got[1][u][1], want[1][u][1], f"lane {u}: landed qkv")
        _equal(got[2][u][0], want[2][u][0], f"lane {u}: committed state")
        _equal(got[2][u][1], want[2][u][1], f"lane {u}: committed history")
