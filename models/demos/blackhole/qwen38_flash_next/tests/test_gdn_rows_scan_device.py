# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The verify-rows fold (``gdn_rows_scan``) on the line's head shards at the process's width.

- against ``reference_rows`` (tt/gdn.py's arithmetic, row by row): every prefix state and the gated rows;
- bitwise against ``rows`` sequential ``gdn_step`` programs fed the same ring rows (the fold's claim);
- the commit pick: ``recurrent <- prefix[accepted]`` bitwise, from the device accept count;
- rows past ``rows`` of the gated tile are exact zeros.

``QWEN38_TP`` = 4, 2 or 1 (12 / 24 / 48 value heads per device; the fold splits each head over four cores where the grid
holds them, whole heads per core at TP1). TP1 opens one device without fabric.

Run:  QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_rows_scan_device.py
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_shards,
    pcc,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    TP_SIZE,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_matmul_configs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as scan
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held 1 x QWEN38_TP mesh"
)

DIES = MESH_SHAPE[1]
HIDDEN = DIMS.hidden_size  # 2560 at the first model
SCAN_DEVICE_PARAMS = {
    **DEVICE_PARAMS,
    **({"fabric_config": None, "reliability_mode": None, "fabric_tensix_config": None} if TP_SIZE == 1 else {}),
}
# COMPONENT, as gdn_step: the program keeps tt/gdn.py's rounding points (test_gdn_step_device.py's bounds).
STATE_RELATIVE, GATED_RELATIVE, GATED_PCC = 0.01, 0.02, 0.999


def upload(mesh, host, dtype, *, memory_config=ttnn.DRAM_MEMORY_CONFIG, shard_dim=None):
    """``host`` on the mesh through the model's 2-D mappers at every width (the 1x1 mesh too: a mapper-less upload
    there has a one-axis topology, which the programs' 2-D output placements do not mix with)."""

    if shard_dim is None:
        mapper = replicate_tensor_2d_mesh_mapper(mesh)
    else:
        mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, shard_dim))
    return ttnn.from_torch(
        host.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=memory_config, mesh_mapper=mapper
    )


def _relative(actual, expected):
    actual, expected = actual.float(), expected.float()
    return float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected))


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [SCAN_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("form", ["qk", "single"])
def test_gdn_rows_scan_against_the_oracle_and_the_step(mesh_device, rows, form):
    """Both program forms (G3's q/k-core form where it is placed: TP2 with the column-block split) against the oracle
    and bitwise against the step."""

    assert scan.geometry_admitted(), f"the fold's kernels are not compiled for TP{TP_SIZE}"
    if form == "qk" and TP_SIZE == 2 and scan.default_split(mesh_device) == scan.SPLIT:
        assert scan.qk_plan(mesh_device) is not None, "the q/k-core form does not fit the grid"
    rng = torch.Generator().manual_seed(1300 + rows)
    owned = []

    def keep(tensor):
        owned.append(tensor)
        return tensor

    def bf16(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    out_config, _ = dram_sharded_matmul_configs(mesh_device, gs.VALUE_WIDTH, HIDDEN, num_cores=16)
    try:
        # die-major on the last axis: the head shards of the model's GDN tensors
        projected_host = bf16(fp.TILE, DIES, gs.PROJECTION_WIDTH)
        history_host = bf16(fp.TILE, DIES, gs.QKV_WIDTH)
        taps_host = [bf16(DIES, gs.QKV_WIDTH) for _ in range(4)]
        dt_host = torch.randn(DIES, gs.HEADS, generator=rng) * 0.2
        neg_a_host = -torch.exp(torch.randn(DIES, gs.HEADS, generator=rng) * 0.2)
        norm_host = (1.0 + torch.randn(gs.HEAD_DIM, generator=rng) * 0.1).to(torch.bfloat16)
        state_host = torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05

        def sharded(host, dtype, *, shard_dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG):
            return keep(upload(mesh_device, host, dtype, memory_config=memory_config, shard_dim=shard_dim))

        projected = sharded(projected_host.reshape(1, 1, fp.TILE, -1), ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
        history = sharded(history_host.reshape(1, 1, fp.TILE, -1), ttnn.bfloat16)
        taps = [sharded(tap.reshape(1, 1, 1, -1), ttnn.bfloat16) for tap in taps_host]
        dt_bias = sharded(dt_host.reshape(1, 1, 1, -1), ttnn.float32)
        neg_exp_a = sharded(neg_a_host.reshape(1, 1, 1, -1), ttnn.float32)
        constants = keep(gs.constant_tiles(mesh_device, dt_bias, neg_exp_a))
        norm = sharded(norm_host.reshape(1, 1, 1, -1), ttnn.bfloat16, shard_dim=None)
        recurrent = sharded(state_host, ttnn.float32, shard_dim=1)
        prefix = keep(fp.allocate((rows, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM), ttnn.float32, ttnn.TILE_LAYOUT, mesh_device))
        out = keep(fp.allocate((1, 1, fp.TILE, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_config))

        scan.run(projected, history, taps, constants, norm, recurrent, prefix, out, qk=(form == "qk"))
        prefix_shards, out_shards, state_before = download_shards(prefix), download_shards(out), download_shards(recurrent)

        # the oracle arithmetic per die
        for die in range(DIES):
            heads = slice(die * gs.HEADS, (die + 1) * gs.HEADS)
            assert torch.equal(state_before[die], state_host[:, heads]), "the fold wrote the recurrent state"
            want_prefix, want_gated = scan.reference_rows(
                projected_host[:, die],
                history_host[:, die],
                [tap[die] for tap in taps_host],
                dt_host[die],
                neg_a_host[die],
                norm_host,
                state_host[0, heads],
                rows,
            )
            got_gated = out_shards[die].reshape(fp.TILE, -1)
            assert torch.count_nonzero(got_gated[rows:]) == 0, f"die {die}: gated rows past {rows} are not zero"
            for row in range(rows):
                error = _relative(prefix_shards[die][row], want_prefix[row])
                assert error <= STATE_RELATIVE, f"die {die} prefix {row}: relative error {error:.6f}"
            gated_error = _relative(got_gated[:rows], want_gated)
            gated_pcc = pcc(got_gated[:rows], want_gated)
            logger.info(
                f"gdn_rows_scan TP{TP_SIZE} rows {rows} die {die}: last prefix rel "
                f"{_relative(prefix_shards[die][rows - 1], want_prefix[rows - 1]):.6f}; gated rel {gated_error:.6f}, "
                f"PCC {gated_pcc:.6f}"
            )
            assert gated_error <= GATED_RELATIVE and gated_pcc >= GATED_PCC, (die, gated_error, gated_pcc)

        # bitwise: the same rows through `rows` gdn_step programs, the ring rows taken from [history rows 0..2 | rows]
        window_host = torch.cat([history_host[:3], projected_host[:, :, : gs.QKV_WIDTH]], dim=0)  # [3 + 32, DIES, QKV]
        step_state = sharded(state_host, ttnn.float32, shard_dim=1)
        newest = sharded(bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16)
        for row in range(rows):
            step_projected = sharded(
                projected_host[row : row + 1].reshape(1, 1, 1, -1), ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            older = [sharded(window_host[row + i : row + i + 1].reshape(1, 1, 1, -1), ttnn.bfloat16) for i in range(3)]
            step_out = keep(fp.allocate((1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_config))
            gs.run(step_projected, older, newest, taps, constants, norm, step_state, step_out)
            for die, (state, gated) in enumerate(zip(download_shards(step_state), download_shards(step_out))):
                assert_tensors_equal(prefix_shards[die][row : row + 1], state, f"prefix {row} vs the step, die {die}")
                assert_tensors_equal(
                    out_shards[die].reshape(fp.TILE, -1)[row], gated.reshape(1, -1)[0], f"row {row} vs the step, die {die}"
                )

        # the commit pick from the device accept count
        accepted_row = rows - 1 if rows == 1 else rows // 2
        accepted = keep(upload(mesh_device, torch.full((1, 1, 1, 1), float(accepted_row)), ttnn.float32))
        scan.run_pick(accepted, prefix, recurrent)
        for die, state in enumerate(download_shards(recurrent)):
            assert_tensors_equal(state[0], prefix_shards[die][accepted_row], f"pick of slot {accepted_row}, die {die}")
    finally:
        for tensor in owned:
            if tensor.is_allocated():
                ttnn.deallocate(tensor)
