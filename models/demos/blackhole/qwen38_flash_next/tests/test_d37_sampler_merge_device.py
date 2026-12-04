# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 item 8 on the device: ``sampler_tail``'s ``sorted_rows`` form (the draft sampler's draws on canonical rows).

Canonical candidate rows (item 2's host model of the scan's rows: random rows, ties at the top within and across
shards, signed zeros, tiny values, constants) are drawn under sampled policies (top_k 1 / 5 / 20 / 32, top_p 0.5 / 0.95
/ 1, min_p 0 / 0.1, temperatures 0.3 / 1 / 1.7) with uniforms across [0, 1): the token and the guard row of the merge
form equal the generic selection's draw for draw. A presence penalty (with emitted ids planted among the top
candidates) takes the generic path inside the sorted form; the same history is written before each of the two draws.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest .../tests/test_d37_sampler_merge_device.py
"""

import itertools
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica, upload
from models.demos.blackhole.qwen38_flash_next.tests.test_d37_greedy_from_row_no_device import _candidate_row, _cases
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2 import PASS_ROW_WIDTH

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

DRAFTS = 4
SIM = bool(os.environ.get("TT_METAL_SIMULATOR"))
POLICIES = [
    ds.Qwen38DeviceSamplerPolicy(temperature=t, top_k=k, top_p=p, min_p=m)
    for t, k, p, m in [
        (1.0, 1, 1.0, 0.0),
        (0.3, 5, 0.95, 0.0),
        (1.0, 20, 0.95, 0.0),
        (1.7, 32, 1.0, 0.0),
        (0.8, 20, 0.5, 0.1),
        (1.0, 32, 0.95, 0.1),
    ]
]


def _token(lane) -> int:
    return int(download_replica(lane).reshape(-1)[0])


def _guard(sampler) -> torch.Tensor:
    return download_replica(sampler.constants.guard).reshape(-1).view(torch.int32).clone()


def _draw(sampler, row, j, sorted_rows: bool):
    sampler.sorted_rows = sorted_rows
    lane = sampler.draw(row, None, j)
    token = _token(lane)
    ttnn.deallocate(lane)
    return token, _guard(sampler)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_sampler_merge_equals_the_selection(mesh_device):
    sampler = mds.Qwen38TTNNDraftSampler.allocate(mesh_device, drafts=DRAFTS, pass_row_width=PASS_ROW_WIDTH)
    tail = sampler.constants  # the history / guard live in the sampler's constants
    owned = []
    try:
        width = 300
        cases = _cases(width)
        if SIM:
            cases = cases[:6] + cases[40:44]  # random rows, the cross-shard tie, the last-shard maximum, signed zeros
        rows = [_candidate_row(case, width) for case in cases]
        draws = 0
        for index, row_host in enumerate(rows):
            row = upload(mesh_device, row_host.reshape(1, 1, 1, -1), ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
            owned.append(row)
            policies = POLICIES if not SIM else POLICIES[index % len(POLICIES) :][:2]
            for p_index, policy in enumerate(policies):
                uniforms = [((97 * index + 31 * p_index + 523 * j) % 4096) / 4096 for j in range(DRAFTS)]
                uniforms[0] = 0.0
                uniforms[-1] = 4095 / 4096
                sampler.write_decision(0, policy, uniforms)
                for j in range(DRAFTS):
                    generic = _draw(sampler, row, j, False)
                    merged = _draw(sampler, row, j, True)
                    assert generic[0] == merged[0], f"row {index} {policy} draw {j}: {merged[0]} vs {generic[0]}"
                    assert torch.equal(generic[1], merged[1]), f"row {index} {policy} draw {j} guard"
                    draws += 1
        # a presence penalty: the sorted form keeps the selection (the penalized lists are not sorted)
        row = owned[0]
        ids = _candidate_row(cases[0], width).reshape(-1)
        shards = ids.numel() // 64
        top = [int(v) for v in itertools.islice((ids[d * 64 + 32 + c] for c in range(4) for d in range(shards)), 6)]
        policy = ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, presence_penalty=1.5)
        sampler.write_decision(0, policy, [0.125, 0.5, 0.75, 0.9375])
        for j in range(DRAFTS):
            tail.rewrite_history([top])
            generic = _draw(sampler, row, j, False)
            tail.rewrite_history([top])
            merged = _draw(sampler, row, j, True)
            assert generic[0] == merged[0] and torch.equal(generic[1], merged[1]), f"presence draw {j}"
            draws += 1
        tail.reset_history()
        print(f"D37 sampler merge: {draws} draws over {len(rows)} rows equal the selection at TP {mds.TP_SIZE}")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
        sampler.release()
