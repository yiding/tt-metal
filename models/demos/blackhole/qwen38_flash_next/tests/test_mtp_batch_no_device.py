# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W20 stage 2 (lab note ``2026-11-22 - q38fn mtp batched verify``), without a device: the batch tile's row
moves and the batching knob.

* ``extract_matrix`` / ``merge_matrix`` are exact 0/1 selections: extracting every lane's rows from a lane-major batch
  tile and merging them back is the identity on the lanes' rows and zero past ``B*R`` (also in bf16 with fp32
  accumulation, the device's matmul form), each output row picks exactly one input value;
* ``batch_rows`` refuses lanes that do not fit one 32-row tile (B=4 at k=4 fits: 20 rows; B=7 does not);
* ``QWEN38_MTP_BATCH`` selects stage 2 (default) or stage 1's lane-by-lane passes.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_mtp_lanes as chain_lanes
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch

ROWS = 5  # k = 4: R = k + 1


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_no_device_mtp_batch_moves_are_exact_selections(lanes) -> None:
    total = mtp_batch.batch_rows(lanes, ROWS)
    generator = torch.Generator().manual_seed(lanes)
    tile = torch.zeros(32, 64)
    tile[:total] = torch.randn(total, 64, generator=generator) * 1e3
    tile = tile.to(torch.bfloat16)
    rows = mtp_batch.lane_row_matrix(lanes, ROWS)
    extracted = []
    for lane in range(lanes):
        matrix = mtp_batch.extract_matrix(lanes, ROWS, lane)
        assert (matrix.sum(dim=1)[:ROWS] == 1).all() and (matrix[ROWS:] == 0).all()
        lane_tile = (matrix.to(torch.bfloat16).float() @ tile.float()).to(torch.bfloat16)
        assert torch.equal(lane_tile[:ROWS], tile[list(rows[lane])])
        assert (lane_tile[ROWS:] == 0).all()
        extracted.append(lane_tile)
    merge = mtp_batch.merge_matrix(lanes, ROWS)
    assert merge.shape == (32, 32 * lanes)
    merged = (merge.to(torch.bfloat16).float() @ torch.cat(extracted).float()).to(torch.bfloat16)
    assert torch.equal(merged, tile)


def test_no_device_mtp_batch_rows_fit_one_tile() -> None:
    assert mtp_batch.batch_rows(4, ROWS) == 20
    assert mtp_batch.batch_rows(6, ROWS) == 30
    with pytest.raises(mtp_batch.Qwen38MTPBatchError):
        mtp_batch.batch_rows(7, ROWS)
    assert mtp_batch.MAX_BATCH_LANES * ROWS <= 32


def test_no_device_mtp_batch_knob(monkeypatch) -> None:
    monkeypatch.delenv(chain_lanes.MTP_BATCH_ENV, raising=False)
    assert chain_lanes.mtp_batch_from_env() is True
    monkeypatch.setenv(chain_lanes.MTP_BATCH_ENV, "0")
    assert chain_lanes.mtp_batch_from_env() is False
    monkeypatch.setenv(chain_lanes.MTP_BATCH_ENV, "1")
    assert chain_lanes.mtp_batch_from_env() is True
    monkeypatch.setenv(chain_lanes.MTP_BATCH_ENV, "yes")
    with pytest.raises(Exception):
        chain_lanes.mtp_batch_from_env()


def test_no_device_mtp_batch_trace_reserve(monkeypatch) -> None:
    """Stage 1 keeps B x the B=1 table's forms; stage 2 sizes lanes + batch from the measured traces (TP2 at B=2:
    lane traces 59.6 MiB per lane, batch traces 90.4 MiB) with a margin, below stage 1 + a second copy (416 MiB)."""

    monkeypatch.delenv(chain_lanes.LANES_TRACE_RESERVE_ENV, raising=False)
    per_lane = chain_lanes.lane_trace_reserve_bytes_per_device(("fused", "split"))
    stage1 = chain_lanes.Qwen38ChainMTPLanes(2, batch=False)
    stage2 = chain_lanes.Qwen38ChainMTPLanes(2, batch=True)
    assert stage1.trace_reserve_bytes_per_device() == 2 * per_lane
    reserve = stage2.trace_reserve_bytes_per_device()
    if per_lane == 0:  # TP4: the MTP lanes are not served (the B=1 table reserves nothing)
        assert reserve == 0
    else:
        assert per_lane < reserve < 4 * per_lane
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    if TP_SIZE == 2:
        measured = 2 * int(59.6 * (1 << 20)) + int(90.4 * (1 << 20))
        assert measured < reserve <= 266 << 20  # 266 MiB: the most that keeps 22 resident at the 189-block pool
    monkeypatch.setenv(chain_lanes.LANES_TRACE_RESERVE_ENV, "300")
    assert stage2.trace_reserve_bytes_per_device() == 300 << 20
