# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 item 7b on the device: the alignment head on the selected row(s) is the R-row head's row a.

The MTP final mixer (checkpoint weights, the production dense dtype) on a 32-row branch-major residual tile (the
alignment layer's output form) against:

- B=1: row a's residual alone (``[1,4,1,640]``, the landed ``alignment.residual``) through the 1-row ``__call__``,
  for every a in 0..4;
- B=2: lane u's row u*5 + a_u, the lanes' rows concatenated into ``[1,4,2,640]`` through ``rows``.

Each output row equals the 32-row form's row bitwise. The LM head's DS matmuls (one tile row whatever the row count)
and the per-row scans and resolves are row-independent by construction; the end-to-end split pass gates cover them.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 QWEN38_CHECKPOINT=... TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest .../tests/test_d37_tail_row_a_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import default_dense_weight_plan
from models.demos.blackhole.qwen38_flash_next.ttnn.final_mixer import Qwen38TTNNFinalMixer, Qwen38TTNNFinalMixerWeights

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_CHECKPOINT"),
    reason="requires a held mesh and QWEN38_CHECKPOINT",
)

R = 5
HIDDEN = HIDDEN_SIZE  # 2560 at the first model


def _bits(host: torch.Tensor) -> torch.Tensor:
    return host.to(torch.bfloat16).view(torch.int16)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_alignment_head_on_row_a(tp_harness):
    harness = tp_harness
    weights = Qwen38TTNNFinalMixerWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        namespace="mtp",
        tt_metal_sha=harness.tt_metal_sha,
        weight_dtype=default_dense_weight_plan().dtype("final_mixer"),
    )
    mixer = Qwen38TTNNFinalMixer(harness.mesh_device, harness.contract, weights, collective_topology=harness.topology)
    g = torch.Generator().manual_seed(3701)
    host = (torch.randn((1, 4, 32, HIDDEN), generator=g) * 1.5).to(torch.bfloat16)
    rows = harness.upload_sharded(host)
    owned = [rows]
    try:
        full = mixer.rows(rows, flat_views=True)
        owned.append(full)
        want = harness.download_sharded(full).reshape(-1, HIDDEN)
        # B=1: the landed row a through the 1-row form
        for a in range(R):
            row = ttnn.slice(rows, (0, 0, a, 0), (1, 4, a + 1, int(rows.shape[3])), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            row.update_tensor_topology(rows.tensor_topology())
            out = mixer(row)
            got = harness.download_sharded(out).reshape(-1, HIDDEN)[0]
            assert torch.equal(_bits(got), _bits(want[a])), f"B=1 row a={a}: {int((_bits(got) != _bits(want[a])).sum())} lanes differ"
            ttnn.deallocate(row)
            ttnn.deallocate(out)
        # B=2: the lanes' rows a_u (lane u's block at u*R) concatenated, through the 2-row form
        for a0, a1 in ((0, 0), (4, 2), (1, 4), (3, 3)):
            picks = (a0, R + a1)
            parts = []
            for p in picks:
                part = ttnn.slice(rows, (0, 0, p, 0), (1, 4, p + 1, int(rows.shape[3])), memory_config=ttnn.DRAM_MEMORY_CONFIG)
                part.update_tensor_topology(rows.tensor_topology())
                parts.append(part)
            joined = ttnn.concat(parts, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            joined.update_tensor_topology(rows.tensor_topology())
            joined_host = harness.download_sharded(joined).reshape(4, 2, HIDDEN)
            for u, p in enumerate(picks):
                assert torch.equal(_bits(joined_host[:, u]), _bits(host[0, :, p].float())), f"concat lane {u}"
            out = mixer.rows(joined, flat_views=True)
            got = harness.download_sharded(out).reshape(-1, HIDDEN)
            for u, p in enumerate(picks):
                assert torch.equal(_bits(got[u]), _bits(want[p])), f"B=2 lane {u} row {p}"
            for tensor in (*parts, joined, out):
                ttnn.deallocate(tensor)
        print(f"D37 tail row a: the 1-row and the 2-row final mixer equal the 32-row form's rows at TP {len(harness.contract.physical_ids)}")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        weights.deallocate()


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_final_mixer_post_on_the_2d_grid(tp_harness, monkeypatch):
    """D37 item 4 (post half): the MTP final mixer with its RMS post on the 2D core grid (default) against the default
    grid (``QWEN38_FUSED_OFF=mtp_final_post_2d``): the 1-row and the 32-row forms bitwise."""

    harness = tp_harness
    weights = Qwen38TTNNFinalMixerWeights.from_checkpoint(
        harness.checkpoint,
        harness.placement,
        harness.mesh_device,
        harness.contract,
        harness.component_cache_root,
        namespace="mtp",
        tt_metal_sha=harness.tt_metal_sha,
        weight_dtype=default_dense_weight_plan().dtype("final_mixer"),
    )
    grid = Qwen38TTNNFinalMixer(harness.mesh_device, harness.contract, weights, collective_topology=harness.topology)
    monkeypatch.setenv("QWEN38_FUSED_OFF", "mtp_final_post_2d")
    plain = Qwen38TTNNFinalMixer(harness.mesh_device, harness.contract, weights, collective_topology=harness.topology)
    assert grid.post_extra == {"use_2d_core_grid": True} and plain.post_extra == {}
    g = torch.Generator().manual_seed(3702)
    owned = []
    try:
        for rows_count in (1, 32):
            host = (torch.randn((1, 4, rows_count, HIDDEN), generator=g) * 2.0).to(torch.bfloat16)
            rows = harness.upload_sharded(host)
            owned.append(rows)
            outs = [(m(rows) if rows_count == 1 else m.rows(rows, flat_views=True)) for m in (grid, plain)]
            owned += outs
            a, b = (harness.download_sharded(t).reshape(-1, HIDDEN) for t in outs)
            assert torch.equal(_bits(a), _bits(b)), f"{rows_count} rows: {int((_bits(a) != _bits(b)).sum())} lanes differ"
        print("D37 final mixer post on the 2D grid: the 1-row and 32-row forms equal the default grid")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        weights.deallocate()
