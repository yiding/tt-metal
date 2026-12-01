# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``fused/mtp_spec_accept`` (D26) on the device versus its host mirror (``spec_accept_reference``), bitwise: every
mode (greedy copy, point mass, speculative from q source A and B), drafts drawn from their q rows (some missing their
interval, some q cannot draw), every candidate-row width (32 / 64 / 128 lanes), k = 3 and 4, a one-lane program and a
two-lane program whose second lane reads its head row and q rows at unaligned offsets of shared rows. Every output is
compared: the decision buffers, the statistics row, the sampler uniforms row and q_index. Recorded rows (D26's capture
of the served target rows) run too when ``QWEN38_D26_ROWS`` names them.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=1 TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_mtp_spec_accept_device.py
"""

import glob
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_tensors_equal,
    download_replica,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38MeshContract,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_accept as ma
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import mtp_spec_accept as msa
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

SENTINEL = -1
SHARD_VOCAB = 62080
SCALE = 1 << 24
POLICIES = (
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.5, top_k=5, top_p=0.8, min_p=0.05),
    ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=32, top_p=1.0, min_p=0.0),
)


def upload(mesh, host: torch.Tensor, dtype, *, layout=ttnn.ROW_MAJOR_LAYOUT):
    if dtype == ttnn.uint32:
        host = host.to(torch.int64)
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _candidate_row(lanes: int, rng: torch.Generator, *, base: torch.Tensor | None = None, noise: float = 0.0):
    """One candidate row ``[2 * lanes]``: per shard 32 bf16-exact values then 32 distinct ids; with ``base`` the same
    ids and the values perturbed (a q row near its p row)."""

    shards = lanes // ma.SHARD_LANES
    if base is not None:
        row = base.clone()
        packs = row.reshape(shards, 2, ma.SHARD_LANES)
        packs[:, 0] = (packs[:, 0] + noise * torch.randn(shards, ma.SHARD_LANES, generator=rng)).to(torch.bfloat16).float()
        return packs.reshape(-1)
    row = torch.empty(2 * lanes)
    values = (torch.randn(shards, ma.SHARD_LANES, generator=rng) * 2).to(torch.bfloat16).float()
    values[:, 1] = values.max()  # a tie at the maximum across the shards
    for shard in range(shards):
        ids = torch.randperm(SHARD_VOCAB, generator=rng)[: ma.SHARD_LANES] + shard * SHARD_VOCAB
        start = shard * 2 * ma.SHARD_LANES
        row[start : start + ma.SHARD_LANES] = values[shard]
        row[start + ma.SHARD_LANES : start + 2 * ma.SHARD_LANES] = ids.float()
    return row


def _draw(q_row: torch.Tensor, policy, table, n: int) -> int:
    """The draft sampler's draw at ``n`` (D21's law at any width: the mirror's kept set and theta intervals)."""

    kept = msa._row_set(q_row, policy, table)
    lane = next(i for i, (start, end) in enumerate(msa.q_intervals(kept)) if start <= n < end)
    return kept.ids[lane]


def _argmax(row: torch.Tensor, lanes: int) -> int:
    packs = row.reshape(lanes // ma.SHARD_LANES, 2, ma.SHARD_LANES)
    values, ids = packs[:, 0].reshape(-1), packs[:, 1].reshape(-1)
    best = values.max()
    return int(ids[values == best].min())


def _lane_case(lanes: int, drafts: int, mode: int, policy, rng: torch.Generator):
    """A lane's head row, q rows, drafts and control row for ``mode``; speculative drafts are drawn from their q rows
    (one in four trials: a uniform outside the interval, or a draft q cannot draw)."""

    rows = drafts + 1
    p_rows = [_candidate_row(lanes, rng) for _ in range(rows)]
    q_rows = torch.stack([_candidate_row(lanes, rng, base=p_rows[j], noise=0.8) for j in range(drafts)])
    argmaxes = [_argmax(row, lanes) for row in p_rows]
    table = ds.weight_table(policy.temperature)
    previous = [int(n) for n in torch.randint(0, SCALE, (drafts,), generator=rng)]
    draft_ids = []
    for j in range(drafts):
        if mode in (msa.MODE_SPEC_A, msa.MODE_SPEC_B):
            draft_ids.append(_draw(q_rows[j], policy, table, previous[j]))
        elif torch.rand((), generator=rng) < 0.5:
            draft_ids.append(argmaxes[j])
        else:
            draft_ids.append(int(q_rows[j].reshape(-1, 2, ma.SHARD_LANES)[0, 1, int(torch.randint(0, 32, (), generator=rng))]))
    twist = int(torch.randint(0, 4, (), generator=rng))
    if mode in (msa.MODE_SPEC_A, msa.MODE_SPEC_B) and twist == 0:
        previous[drafts - 1] = (previous[drafts - 1] + SCALE // 2) % SCALE  # likely outside the draft's interval
    if mode in (msa.MODE_SPEC_A, msa.MODE_SPEC_B) and twist == 1:
        draft_ids[0] = 3 * SHARD_VOCAB + 7  # an id no row carries
    accepted = 0
    while accepted < drafts and argmaxes[accepted] == draft_ids[accepted]:
        accepted += 1
    head = torch.cat(
        [
            torch.tensor([float(accepted), float(argmaxes[accepted])]),
            torch.tensor(argmaxes + [SENTINEL] * (32 - rows), dtype=torch.float32),
            torch.cat(p_rows),
        ]
    )
    accept = [int(n) / SCALE for n in torch.randint(0, SCALE, (rows,), generator=rng)]
    following = [int(n) / SCALE for n in torch.randint(0, SCALE, (16,), generator=rng)]
    control = msa.control_row(
        mode,
        drafts=drafts,
        accept_uniforms=accept if mode else (),
        previous_uniforms=[n / SCALE for n in previous] if mode >= msa.MODE_SPEC_A else (),
        next_uniforms=following if mode else (),
    )
    return head, q_rows, draft_ids, control


class _Lane:
    """One lane's device tensors (its outputs reset to sentinels before every run)."""

    def __init__(self, mesh, lanes: int):
        self.mesh, self.lanes = mesh, lanes
        self.made = []

    def up(self, host, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
        tensor = upload(self.mesh, host, dtype, layout=layout)
        self.made.append(tensor)
        return tensor

    def outputs(self):
        self.accept_tile = self.up(torch.full((1, 1, 1, 1), -7.0), ttnn.float32, ttnn.TILE_LAYOUT)
        self.accept_index = self.up(torch.full((1, 1, 1, 1), 99, dtype=torch.int32), ttnn.uint32)
        self.next_token = self.up(torch.full((1, 1, 1, 1), -7.0), ttnn.float32)
        self.alignment = self.up(torch.full((1, 1, 1, 32), -7.0), ttnn.float32)
        self.statistics = self.up(torch.full(msa.STATS_SHAPE, -9.0), ttnn.float32)
        self.uniforms_init = torch.full((1, 1, 1, msa.NEXT_LANES), 0.125)
        self.sampler_uniforms = self.up(self.uniforms_init, ttnn.float32)
        self.q_index_init = torch.arange(2 * self.lanes, dtype=torch.int32).reshape(1, 1, 1, -1) + 5
        self.q_index = self.up(self.q_index_init, ttnn.uint32)

    def release(self):
        for tensor in self.made:
            ttnn.deallocate(tensor)


def _check(lane: _Lane, reference, label: str) -> None:
    stats = download_replica(lane.statistics).reshape(-1).to(torch.float32)
    assert_tensors_equal(stats.view(torch.int32), reference.statistics_row().view(torch.int32), f"{label}: statistics")
    assert int(download_replica(lane.accept_index).reshape(-1)[0]) == reference.accepted, label
    assert float(download_replica(lane.accept_tile).reshape(-1)[0]) == float(reference.accepted), label
    assert int(download_replica(lane.next_token).reshape(-1)[0]) == reference.token, label
    assert download_replica(lane.alignment).reshape(-1).to(torch.int64).tolist() == list(reference.alignment), label
    uniforms = download_replica(lane.sampler_uniforms).reshape(-1).to(torch.float32)
    expected = lane.uniforms_init.reshape(-1) if reference.sampler_uniforms is None else torch.tensor(reference.sampler_uniforms)
    assert torch.equal(uniforms, expected.to(torch.float32)), f"{label}: sampler uniforms"
    q_index = download_replica(lane.q_index).reshape(-1).to(torch.int64).tolist()
    expected_q = lane.q_index_init.reshape(-1).tolist() if reference.q_index is None else list(reference.q_index)
    assert q_index == expected_q, f"{label}: q_index"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("lanes", ma.ADMITTED_LANES)
@pytest.mark.parametrize("drafts", (3, 4))
def test_mtp_spec_accept_is_its_host_mirror(mesh_device, lanes: int, drafts: int) -> None:
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    rows, row_words = drafts + 1, 2 * lanes
    head_width = msa.head_words(rows, lanes)
    pass_width = 3 + 32 + 32  # a stand-in pass row ahead of the q rows (an unaligned offset)
    wide_width = pass_width + drafts * row_words
    constants = st.Qwen38TTNNSamplerTailConstants.build(mesh_device, contract, rows=1)
    holders = [_Lane(mesh_device, lanes), _Lane(mesh_device, lanes)]
    transient = []
    try:
        trial = 0
        for policy in POLICIES:
            constants.write_policy(policy)
            for modes in ((0, 1), (1, 2), (2, 3), (3, 0), (2, 2), (3, 3), (1, 1)):
                rng = torch.Generator().manual_seed(100_000 * lanes + 1000 * drafts + trial)
                cases = [_lane_case(lanes, drafts, mode, policy, rng) for mode in modes]
                # lane u's head at u * head_width of one row; source A per lane, source B the shared wide row
                head_row = torch.cat([case[0] for case in cases]).reshape(1, 1, 1, -1)
                wide = torch.zeros(len(cases) * wide_width)
                own = []
                for u, (_, q_rows, _, _) in enumerate(cases):
                    start = u * wide_width + pass_width
                    wide[start : start + drafts * row_words] = q_rows.reshape(-1)
                    own_row = torch.zeros(wide_width)
                    own_row[pass_width:] = q_rows.reshape(-1) if modes[u] != msa.MODE_SPEC_B else -3.0
                    own.append(own_row)
                if any(mode == msa.MODE_SPEC_A for mode in modes):  # source B must not be the one read
                    for u, mode in enumerate(modes):
                        if mode == msa.MODE_SPEC_A:
                            wide[u * wide_width + pass_width : (u + 1) * wide_width] = -3.0
                head = upload(mesh_device, head_row, ttnn.float32)
                wide_row = upload(mesh_device, wide.reshape(1, 1, 1, -1), ttnn.float32)
                transient += [head, wide_row]
                program_lanes = []
                for u, (case, holder) in enumerate(zip(cases, holders)):
                    _, _, draft_ids, control = case
                    holder.outputs()
                    draft_host = torch.full((1, 1, 1, 32), float(SENTINEL))
                    draft_host[0, 0, 0, :drafts] = torch.tensor(draft_ids, dtype=torch.float32)
                    program_lanes.append(
                        msa.SpecAcceptLane(
                            head=head,
                            head_offset=u * head_width,
                            draft_lanes=holder.up(draft_host, ttnn.float32),
                            q_a=holder.up(own[u].reshape(1, 1, 1, -1), ttnn.float32),
                            q_a_offset=pass_width,
                            q_b=wide_row,
                            q_b_offset=u * wide_width + pass_width,
                            policy_row=constants.policy_row,
                            weight_table=constants.weight_table,
                            control=holder.up(control, ttnn.float32),
                            accept_tile=holder.accept_tile,
                            accept_index=holder.accept_index,
                            next_token=holder.next_token,
                            alignment_tokens=holder.alignment,
                            statistics=holder.statistics,
                            sampler_uniforms=holder.sampler_uniforms,
                            q_index=holder.q_index,
                        )
                    )
                # the one-lane program on even trials, both lanes in one program on odd ones
                count = 1 if trial % 2 == 0 else 2
                msa.mtp_spec_accept(program_lanes[:count], rows=rows, lanes=lanes)
                for u in range(count):
                    head_host, q_rows, draft_ids, control = cases[u]
                    reference = msa.spec_accept_reference(
                        head_host, draft_ids, q_rows, policy, control, sentinel=SENTINEL
                    )
                    _check(holders[u], reference, f"lanes={lanes} k={drafts} trial={trial} lane={u} mode={modes[u]}")
                for holder in holders:
                    holder.release()
                    holder.made.clear()
                for tensor in transient:
                    ttnn.deallocate(tensor)
                transient.clear()
                trial += 1
    finally:
        for holder in holders:
            holder.release()
        for tensor in transient:
            ttnn.deallocate(tensor)
        constants.release()


RECORDED = os.environ.get("QWEN38_D26_ROWS")


@pytest.mark.skipif(not RECORDED, reason="QWEN38_D26_ROWS names the recorded target rows (rows-*.pt)")
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_mtp_spec_accept_on_recorded_rows(mesh_device) -> None:
    """Served target rows (fp32 ``[R, 128]``, TP2's 64 lanes) as p, q a perturbed copy, drafts drawn from q: mode 2,
    the recommended policy; every record of the first file, capped at 64 passes."""

    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    policy = POLICIES[0]
    constants = st.Qwen38TTNNSamplerTailConstants.build(mesh_device, contract, rows=1)
    constants.write_policy(policy)
    records = torch.load(sorted(glob.glob(os.path.join(RECORDED, "rows-*.pt")))[0])[:64]
    holder = _Lane(mesh_device, 64)
    table = ds.weight_table(policy.temperature)
    try:
        for index, record in enumerate(records):
            p_rows = record["rows"].to(torch.float32)
            rows, drafts = p_rows.shape[0], p_rows.shape[0] - 1
            rng = torch.Generator().manual_seed(index)
            q_rows = torch.stack([_candidate_row(64, rng, base=p_rows[j], noise=0.5) for j in range(drafts)])
            previous = [int(n) for n in torch.randint(0, SCALE, (drafts,), generator=rng)]
            draft_ids = [_draw(q_rows[j], policy, table, previous[j]) for j in range(drafts)]
            argmaxes = [_argmax(row, 64) for row in p_rows]
            head_host = torch.cat(
                [
                    torch.tensor([0.0, float(argmaxes[0])]),
                    torch.tensor(argmaxes + [SENTINEL] * (32 - rows), dtype=torch.float32),
                    p_rows.reshape(-1),
                ]
            )
            control = msa.control_row(
                msa.MODE_SPEC_A,
                drafts=drafts,
                accept_uniforms=[int(n) / SCALE for n in torch.randint(0, SCALE, (rows,), generator=rng)],
                previous_uniforms=[n / SCALE for n in previous],
                next_uniforms=[0.5] * drafts,
            )
            holder.outputs()
            q_host = torch.cat([torch.zeros(35), q_rows.reshape(-1)]).reshape(1, 1, 1, -1)
            q_a = holder.up(q_host, ttnn.float32)
            draft_host = torch.full((1, 1, 1, 32), float(SENTINEL))
            draft_host[0, 0, 0, :drafts] = torch.tensor(draft_ids, dtype=torch.float32)
            lane = msa.SpecAcceptLane(
                head=holder.up(head_host.reshape(1, 1, 1, -1), ttnn.float32),
                head_offset=0,
                draft_lanes=holder.up(draft_host, ttnn.float32),
                q_a=q_a,
                q_a_offset=35,
                q_b=q_a,
                q_b_offset=35,
                policy_row=constants.policy_row,
                weight_table=constants.weight_table,
                control=holder.up(control, ttnn.float32),
                accept_tile=holder.accept_tile,
                accept_index=holder.accept_index,
                next_token=holder.next_token,
                alignment_tokens=holder.alignment,
                statistics=holder.statistics,
                sampler_uniforms=holder.sampler_uniforms,
                q_index=holder.q_index,
            )
            msa.mtp_spec_accept([lane], rows=rows, lanes=64)
            reference = msa.spec_accept_reference(head_host, draft_ids, q_rows, policy, control, sentinel=SENTINEL)
            _check(holder, reference, f"recorded pass {index}")
            holder.release()
            holder.made.clear()
    finally:
        holder.release()
        constants.release()


BENCH = os.environ.get("QWEN38_D29_BENCH")  # D29: a JSON path; the kernel source resolves from the CWD first


@pytest.mark.skipif(not (BENCH and RECORDED), reason="QWEN38_D29_BENCH (out JSON) and QWEN38_D26_ROWS")
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_mtp_spec_accept_timing(mesh_device) -> None:
    """D29: per-call wall time of the accept program on the recorded rows (the first 32 passes), per mode: 0 (greedy
    copy: the dispatch floor), 1 (point mass), 2 (speculative). Each pass's inputs are uploaded once, then the
    program runs REPS times back to back and synchronizes once; ms per call = wall / REPS. Mode 2 also counts how
    the passes ended (accepted drafts) from the statistics row."""

    import json
    import time

    reps = int(os.environ.get("QWEN38_D29_REPS", "50"))
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    policy = POLICIES[0]
    constants = st.Qwen38TTNNSamplerTailConstants.build(mesh_device, contract, rows=1)
    constants.write_policy(policy)
    records = torch.load(sorted(glob.glob(os.path.join(RECORDED, "rows-*.pt")))[0])[:32]
    holder = _Lane(mesh_device, 64)
    table = ds.weight_table(policy.temperature)
    result = {"reps": reps, "modes": {}}
    try:
        for mode in (msa.MODE_GREEDY, msa.MODE_POINT_MASS, msa.MODE_SPEC_A):
            per_pass, accepted = [], []
            for index, record in enumerate(records):
                p_rows = record["rows"].to(torch.float32)
                rows, drafts = p_rows.shape[0], p_rows.shape[0] - 1
                rng = torch.Generator().manual_seed(index)
                q_rows = torch.stack([_candidate_row(64, rng, base=p_rows[j], noise=0.5) for j in range(drafts)])
                previous = [int(n) for n in torch.randint(0, SCALE, (drafts,), generator=rng)]
                draft_ids = [_draw(q_rows[j], policy, table, previous[j]) for j in range(drafts)]
                argmaxes = [_argmax(row, 64) for row in p_rows]
                head_host = torch.cat(
                    [
                        torch.tensor([0.0, float(argmaxes[0])]),
                        torch.tensor(argmaxes + [SENTINEL] * (32 - rows), dtype=torch.float32),
                        p_rows.reshape(-1),
                    ]
                )
                control = msa.control_row(
                    mode,
                    drafts=drafts,
                    accept_uniforms=[int(n) / SCALE for n in torch.randint(0, SCALE, (rows,), generator=rng)],
                    previous_uniforms=[n / SCALE for n in previous],
                    next_uniforms=[0.5] * drafts,
                )
                holder.outputs()
                q_a = holder.up(torch.cat([torch.zeros(35), q_rows.reshape(-1)]).reshape(1, 1, 1, -1), ttnn.float32)
                draft_host = torch.full((1, 1, 1, 32), float(SENTINEL))
                draft_host[0, 0, 0, :drafts] = torch.tensor(draft_ids, dtype=torch.float32)
                lane = msa.SpecAcceptLane(
                    head=holder.up(head_host.reshape(1, 1, 1, -1), ttnn.float32), head_offset=0,
                    draft_lanes=holder.up(draft_host, ttnn.float32), q_a=q_a, q_a_offset=35, q_b=q_a, q_b_offset=35,
                    policy_row=constants.policy_row, weight_table=constants.weight_table,
                    control=holder.up(control, ttnn.float32), accept_tile=holder.accept_tile,
                    accept_index=holder.accept_index, next_token=holder.next_token,
                    alignment_tokens=holder.alignment, statistics=holder.statistics,
                    sampler_uniforms=holder.sampler_uniforms, q_index=holder.q_index,
                )  # fmt: skip
                msa.mtp_spec_accept([lane], rows=rows, lanes=64)  # compile / cache
                ttnn.synchronize_device(mesh_device)
                begun = time.perf_counter()
                for _ in range(reps):
                    msa.mtp_spec_accept([lane], rows=rows, lanes=64)
                ttnn.synchronize_device(mesh_device)
                per_pass.append((time.perf_counter() - begun) * 1e3 / reps)
                stats = ttnn.to_torch(ttnn.get_device_tensors(holder.statistics)[0]).reshape(-1)
                accepted.append(int(stats[msa.STAT_ACCEPTED]))
                if mode == msa.MODE_SPEC_A:
                    reference = msa.spec_accept_reference(head_host, draft_ids, q_rows, policy, control, sentinel=SENTINEL)
                    _check(holder, reference, f"bench pass {index}")
                holder.release()
                holder.made.clear()
            result["modes"][str(mode)] = {
                "ms_per_call_mean": sum(per_pass) / len(per_pass),
                "ms_per_call_max": max(per_pass),
                "ms_per_call": per_pass,
                "accepted": accepted,
            }
    finally:
        holder.release()
    result["cwd"] = os.getcwd()
    with open(BENCH, "w") as f:
        json.dump(result, f)
    print({mode: round(v["ms_per_call_mean"], 4) for mode, v in result["modes"].items()})
