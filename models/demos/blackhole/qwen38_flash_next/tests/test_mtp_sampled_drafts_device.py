# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D21 on the device: the draft sampler's draws are the host law's (``mtp_draft_sampling.draft_law``) at both ends of
every lane's uniform interval and at random uniforms, under the top-k / top-p / min-p / temperature edges and ties;
the greedy policy copies the greedy tile; the alignment row gather (``q_index``) is a bitwise copy of row ``a``; the
wide row lands and parses; and a captured draw replays with host-written uniforms."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica, upload
from models.demos.blackhole.qwen38_flash_next.tests.test_mtp_sampled_drafts_no_device import (
    POLICIES,
    _drafter_rows,
    _rows,
    _tie_row,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import TP_ADMITTED
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2 import PASS_ROW_WIDTH

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

DRAFTS = 4
SCALE = 1 << 24


def _token(lane) -> int:
    value = download_replica(lane).reshape(-1)
    assert value.numel() == 1, tuple(value.shape)
    return int(value[0])


def _boundaries(law: mds.Qwen38DraftLaw, rng: torch.Generator, extra: int) -> list[int]:
    points = []
    for count, start in zip(law.counts.tolist(), law.starts.tolist()):
        if count:
            points += [start, start + count - 1]
    points += torch.randint(0, SCALE, (extra,), generator=rng).tolist()
    return points


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
def test_draft_sampler_draws_are_the_host_law(mesh_device):
    if mds.TP_SIZE not in TP_ADMITTED.get(st.NAME, frozenset()):
        pytest.skip(f"fused/sampler_tail is not admitted at TP {mds.TP_SIZE}")
    sampler = mds.Qwen38TTNNDraftSampler.allocate(mesh_device, drafts=DRAFTS, pass_row_width=PASS_ROW_WIDTH)
    owned = []
    rng = torch.Generator().manual_seed(2101)
    checked = mismatches = 0
    report = []
    try:
        greedy_id = 151_000
        greedy_lane = upload(mesh_device, torch.full((1, 1, 1, 1), float(greedy_id)), ttnn.float32,
                             layout=ttnn.ROW_MAJOR_LAYOUT)  # fmt: skip
        owned.append(greedy_lane)
        greedy_tile = sampler.greedy_tile(greedy_lane)
        owned.append(greedy_tile)
        host_rows = torch.cat([_rows(range(3)), _rows(range(10, 12), quantum=0.5), _tie_row().reshape(1, -1)])
        for index, row_host in enumerate(host_rows):
            row = upload(mesh_device, row_host.reshape(1, 1, 1, -1), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            owned.append(row)
            for policy in POLICIES:
                law = mds.draft_law(row_host, policy)
                points = _boundaries(law, rng, extra=8)
                for chunk_start in range(0, len(points), DRAFTS):
                    chunk = points[chunk_start : chunk_start + DRAFTS]
                    chunk += [0] * (DRAFTS - len(chunk))
                    uniforms = [n / SCALE for n in chunk]
                    sampler.write_decision(0, policy, uniforms)
                    for j, uniform in enumerate(uniforms):
                        drawn = sampler.draw(row, greedy_tile, j)
                        token = _token(drawn)
                        ttnn.deallocate(drawn)
                        expected = law.draw(uniform)
                        checked += 1
                        if token != expected:
                            mismatches += 1
                            report.append((index, str(policy), chunk[j], token, expected))
            # the greedy policy: the draw is the greedy tile's id whatever the uniforms
            sampler.write_decision(0, None, None)
            for j in range(DRAFTS):
                drawn = sampler.draw(row, greedy_tile, j)
                assert _token(drawn) == greedy_id, f"row {index}: greedy draw {j}"
                ttnn.deallocate(drawn)
        assert mismatches == 0, f"{mismatches} of {checked} draws differ from the host law: {report[:10]}"
        print(f"D21 device law: {checked} draws equal the host law ({len(host_rows)} rows x {len(POLICIES)} policies)")

        # The alignment row: row a of the R rows' candidates gathered by the host-written q_index, bitwise.
        rows_host = _drafter_rows(range(50, 50 + DRAFTS + 1)).reshape(1, 1, DRAFTS + 1, -1)
        rows_dev = upload(mesh_device, rows_host, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        owned.append(rows_dev)
        policy = POLICIES[0]
        for a in (0, 3, 1, DRAFTS, 0):
            uniforms = [((a + 1) * 999_983 * (j + 1)) % SCALE / SCALE for j in range(DRAFTS)]
            sampler.write_decision(a, policy, uniforms)
            gathered = sampler.alignment_row(rows_dev)
            got = download_replica(gathered).reshape(-1)
            assert torch.equal(got.view(torch.int32), rows_host[0, 0, a].view(torch.int32)), f"alignment row a={a}"
            drawn = sampler.draw(gathered, greedy_tile, 0)
            assert _token(drawn) == mds.draft_law(rows_host[0, 0, a], policy).draw(uniforms[0]), f"a={a}"
            ttnn.deallocate(drawn)
            ttnn.deallocate(gathered)

        # The wide row: [pass row | first row | draw rows] lands and parses.
        pass_host = torch.arange(PASS_ROW_WIDTH, dtype=torch.float32).reshape(1, 1, 1, -1)
        pass_row = upload(mesh_device, pass_host, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        owned.append(pass_row)
        first = upload(mesh_device, rows_host[:, :, :1], ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy(first, sampler.first_row)
        ttnn.deallocate(first)
        draw_rows = [
            upload(mesh_device, rows_host[:, :, j : j + 1], ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            for j in range(1, DRAFTS)
        ]
        sampler.land_wide_row(pass_row, draw_rows)
        values, rows = sampler.read_wide_row()
        assert torch.equal(values, pass_host.reshape(-1))
        assert torch.equal(rows.view(torch.int32), rows_host[0, 0, :DRAFTS].view(torch.int32))

        # A captured draw replays with the host-written uniforms (the served tail / draft).
        row = owned[2]  # the first candidate row
        row_host = host_rows[0]
        drawn = sampler.draw(row, greedy_tile, 1)  # compile outside the capture
        ttnn.deallocate(drawn)
        trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            drawn = sampler.draw(row, greedy_tile, 1)
        finally:
            ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
        owned.append(drawn)
        try:
            law = mds.draft_law(row_host, policy)
            for replay in range(6):
                uniforms = [int(n) / SCALE for n in torch.randint(0, SCALE, (DRAFTS,), generator=rng)]
                sampler.write_decision(0, policy, uniforms)
                ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
                assert _token(drawn) == law.draw(uniforms[1]), f"replay {replay}"
            sampler.write_decision(0, None, None)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            assert _token(drawn) == greedy_id
        finally:
            ttnn.release_trace(mesh_device, trace)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        sampler.release()
