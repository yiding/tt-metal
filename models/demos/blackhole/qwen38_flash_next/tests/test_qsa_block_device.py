# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""QSA decode and verify glue programs versus their chains per row and per die, with trace reuse of the decode forms.

On the 1 x QWEN38_TP mesh, at the process's TP geometry (fused/qsa_block): the decode tails (index_tail, main_tail,
post_attention) against the registry's composed chains, which are ttnn/qsa.py's own op sequence at that TP; the
TP-agnostic programs (widen_partial, selection_row, lane_score_rows_of); the score merge forms at TP4 and TP2 (TP1 has
nothing to merge). Every program here avoids topk_large_indices, so the file runs on the simulator too
(TT_METAL_SIMULATOR=libttsim_bh.so / _x2 / _x4 at QWEN38_TP=1 / 2 / 4)."""

import dataclasses
import os
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    assert_program_cache_stable,
    assert_shards_equal,
    assert_tensors_equal,
    download_replica,
    download_shards,
    replay_trace,
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import fused, qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE, Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_rows as qr

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-die mesh")

DIES = MESH_SHAPE[1]
TP_AXIS = 1
BLOCKS = 2048  # resident compressed blocks: an 8192-token cache, two 1024-column score pages
POSITION = 6000  # row 0's position; every row has more complete blocks than its top-k selects
# a 1x1 mesh opens without fabric (no collective runs on one device)
MESH_PARAMS = (
    DEVICE_PARAMS
    if TP_SIZE > 1
    else {
        k: v for k, v in DEVICE_PARAMS.items() if k not in ("fabric_config", "reliability_mode", "fabric_tensix_config")
    }
)
TRACED = {**MESH_PARAMS, "trace_region_size": 2_000_000}
merged_tp = pytest.mark.skipif(TP_SIZE == 1, reason="one device has no score pages to merge")
# the 128-row chunk's merge: TP2's row-split merge (TP4 keeps the 32-row tile)
LONG_MERGE = pytest.param(128, marks=pytest.mark.skipif(TP_SIZE != 2, reason="the 128-row merge is TP2's"), id="128")
BF16, U32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT


def _free(tensors):
    for tensor in tensors:
        if tensor.is_allocated():
            ttnn.deallocate(tensor)


def _position_rows(rows, name):
    """Rows P .. P + rows - 1 of ``emulate_qsa_position_inputs`` (the torch oracle of the device derivation)."""

    return torch.cat(
        [
            qsa.emulate_qsa_position_inputs(POSITION + row, allocated_compressed_blocks=BLOCKS)[name]
            for row in range(rows)
        ],
        dim=2,
    )


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("rows", [1, 5, 32])
def test_widen_partial_against_chain(mesh_device, rows):
    entry = fused.kernel("qsa_widen_partial")
    assert entry.tolerance == fused.BITWISE, f"{entry.name}: tolerance {entry.tolerance}"
    width = qsa.LOCAL_QUERY_WIDTH
    # the out-projection as _project_output_fused runs it: its 16-core L1 output shard is the program's input
    activation, program_config = dram_sharded_matmul_configs(mesh_device, width, qsa.HIDDEN_SIZE, num_cores=16)
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    cached = None
    for seed in (911, 912):
        rng = torch.Generator().manual_seed(seed)
        owned = []
        try:
            attention = upload(
                mesh_device,
                torch.randn(1, 1, rows, DIES * width, generator=rng),
                BF16,
                memory_config=activation,
                shard_dim=3,
            )
            weight = upload(
                mesh_device,
                torch.randn(1, 1, DIES * width, qsa.HIDDEN_SIZE, generator=rng) * 0.02,
                BF16,
                memory_config=dram_sharded_weight_memory_config(mesh_device, width, qsa.HIDDEN_SIZE),
                shard_dim=2,
            )
            out_ws = ttnn.linear(
                attention,
                weight,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program_config,
                compute_kernel_config=compute,
            )
            owned += [attention, weight, out_ws]
            expected = entry.composed(out_ws)
            owned.append(expected)

            def check(outputs):
                assert_shards_equal(outputs[0], expected, f"fp32 partial, rows={rows}, seed={seed}")

            outputs = (entry.fused(out_ws),)
            owned.extend(outputs)
            check(outputs)
            cached = assert_program_cache_stable(mesh_device, cached)
            replay_trace(mesh_device, lambda: (entry.fused(out_ws),), check, owned)
        finally:
            _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("rows", [1, 5, 32, 128])
def test_selection_row_against_chain_per_row(mesh_device, rows):
    # The chain is the 1-row decode body: each row of the program against the chain on that row's inputs.
    entry = fused.kernel("qsa_selection_row")
    assert entry.tolerance == fused.BITWISE, f"{entry.name}: tolerance {entry.tolerance}"
    constants = qsa.qsa_row_constants()
    sentinel_host = constants["sentinel_pad"]
    # one shared offsets row at rows = 1 (the decode step); per row + lane u's KV region start (the lanes)
    offsets = constants["block_offsets"] + (torch.arange(rows) * qsa.COMPRESS_RATIO * BLOCKS).reshape(1, 1, rows, 1)
    keep, fill = (_position_rows(rows, name) for name in ("row_keep_bits", "row_fill"))
    complete = POSITION // qsa.COMPRESS_RATIO  # row 0's complete blocks: the top-k picks distinct ids among them
    cached = None
    for seed in (921, 922):
        rng = torch.Generator().manual_seed(seed)
        ids = torch.stack([torch.randperm(complete, generator=rng)[: qsa.BLOCK_TOPK] for _ in range(rows)])
        ids = ids.reshape(1, 1, rows, qsa.BLOCK_TOPK)
        owned = []
        try:
            sentinel = upload(mesh_device, sentinel_host, U32, layout=RM)
            inputs = [upload(mesh_device, host, U32, layout=RM) for host in (ids, offsets, keep, fill)]
            owned += [sentinel, *inputs]
            expected = []
            for row in range(rows):
                row_inputs = [
                    upload(mesh_device, host[:, :, row : row + 1], U32, layout=RM)
                    for host in (ids, offsets, keep, fill)
                ]
                selected = entry.composed(row_inputs[0], sentinel, *row_inputs[1:])
                owned += [*row_inputs, selected]
                expected.append(uint32_bits(download_replica(selected)).reshape(-1))
                # the chain's integer arithmetic on the host: expand, offsets, template, keep, fill
                expanded = (ids[0, 0, row] << 2).repeat_interleave(qsa.COMPRESS_RATIO) + offsets[0, 0, row]
                template = torch.cat([expanded, sentinel_host.reshape(-1)])
                assert_tensors_equal(
                    expected[-1], (template & keep[0, 0, row]) | fill[0, 0, row], f"chain row {row}, seed={seed}"
                )

            def check(outputs):
                got = uint32_bits(download_replica(outputs[0]))
                for row in range(rows):
                    assert_tensors_equal(got[0, 0, row], expected[row], f"row {row}, rows={rows}, seed={seed}")

            def run():
                return (entry.fused(inputs[0], sentinel, *inputs[1:]),)

            outputs = run()
            owned.extend(outputs)
            check(outputs)
            cached = assert_program_cache_stable(mesh_device, cached)
            replay_trace(mesh_device, run, check, owned)
        finally:
            _free(owned)


@merged_tp
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 5, 32, LONG_MERGE])
def test_score_merge_against_chain_per_row(mesh_device, rows):
    entry = fused.kernel("qsa_score_merge")
    assert entry.tolerance == fused.BITWISE, f"{entry.name}: tolerance {entry.tolerance}"
    chunks = BLOCKS // qb.SCORE_CHUNK
    mask_host = _position_rows(rows, "indexer_neg_mask")
    cached = None
    for seed in (931, 932):
        rng = torch.Generator().manual_seed(seed)
        scores = torch.randn(DIES, rows, BLOCKS, generator=rng).to(torch.bfloat16)  # each die's local block scores
        owned = []
        try:
            # page (die * rows + row) * chunks + chunk holds that die's row's chunk: the all_gather of the rows' pages
            gathered = upload(mesh_device, scores.reshape(1, 1, DIES * rows * chunks, qb.SCORE_CHUNK), BF16, layout=RM)
            mask = upload(mesh_device, mask_host, BF16, layout=RM)
            owned += [gathered, mask]
            expected = []
            for row in range(rows):
                pages = upload(
                    mesh_device, scores[:, row].reshape(1, 1, DIES * chunks, qb.SCORE_CHUNK), BF16, layout=RM
                )
                row_mask = upload(mesh_device, mask_host[:, :, row : row + 1], BF16, layout=RM)
                merged = entry.composed(pages, row_mask)
                owned += [pages, row_mask, merged]
                expected.append(download_replica(merged)[0, 0, 0])

            def check(outputs):
                got = download_replica(outputs[0])
                for row in range(rows):
                    assert_tensors_equal(got[0, 0, row], expected[row], f"row {row}, rows={rows}, seed={seed}")

            outputs = (entry.fused(gathered, mask),)
            owned.extend(outputs)
            check(outputs)
            cached = assert_program_cache_stable(mesh_device, cached)
            replay_trace(mesh_device, lambda: (entry.fused(gathered, mask),), check, owned)
        finally:
            _free(owned)


LANES = 4
LANE_CACHE_ROWS = BLOCKS + 32  # a lane's blocks and its never-written tile in the flat compressed cache


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize(
    "lanes_of_rows",
    # the lane decode's B rows; the lane verify's 32-row tile at k = 4 (row r -> lane r // 5, the pad rows lane 0)
    [tuple(range(LANES)), tuple(row // 5 if row < LANES * 5 else 0 for row in range(32))],
    ids=["decode", "verify-k4"],
)
def test_lane_score_rows_of_against_chain(mesh_device, lanes_of_rows):
    rows, cached = len(lanes_of_rows), None
    for seed in (941, 942):
        rng = torch.Generator().manual_seed(seed)
        host = torch.randn(1, 1, 32, LANES * LANE_CACHE_ROWS, generator=rng).to(torch.bfloat16)
        windows = torch.stack(
            [
                host[0, 0, row, lane * LANE_CACHE_ROWS : lane * LANE_CACHE_ROWS + BLOCKS]
                for row, lane in enumerate(lanes_of_rows)
            ]
        ).reshape(1, 1, rows, BLOCKS)
        owned = []
        try:
            scores = upload(mesh_device, host, BF16, layout=RM)
            chain = qsa._lane_score_rows_of_composed(scores, lanes_of_rows, LANES, LANE_CACHE_ROWS, BLOCKS)
            owned += [scores, chain]
            assert_tensors_equal(download_replica(chain), windows, f"chain, rows={rows}, seed={seed}")

            def check(outputs):
                assert_shards_equal(outputs[0], chain, f"lane_score_rows_of, rows={rows}, seed={seed}")

            def run():
                return (qb.lane_score_rows_of(scores, lanes_of_rows, LANES, LANE_CACHE_ROWS, BLOCKS),)

            outputs = run()
            owned.extend(outputs)
            check(outputs)
            cached = assert_program_cache_stable(mesh_device, cached)
            replay_trace(mesh_device, run, check, owned)
        finally:
            _free(owned)


# The verify forms (the MTP rows of one tile) are compared eagerly.


@merged_tp
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [MESH_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [1, 5, 32, LONG_MERGE])
def test_score_blocks_rows_against_all_reduce(mesh_device, rows):
    entry = fused.kernel(qr.NAME)
    assert entry.tolerance == fused.BITWISE, f"{entry.name}: tolerance {entry.tolerance}"
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    mask_host = _position_rows(rows, "indexer_neg_mask")
    cached = None
    for seed in (951, 952):
        rng = torch.Generator().manual_seed(seed)
        scores = torch.randn(1, DIES, rows, BLOCKS, generator=rng).to(torch.bfloat16)
        owned = []
        try:
            mask = upload(mesh_device, mask_host, BF16, layout=RM)
            owned.append(mask)
            results = []
            # each form takes its own copy of the local partial rows: the program may consume its paged view of them
            for form in (entry.composed, entry.fused):
                score_rows = upload(mesh_device, scores, BF16, layout=RM, shard_dim=1)
                contract.mark_local_partial(score_rows, replicated_reference=mask, expected_shape=(1, 1, rows, BLOCKS))
                owned.append(score_rows)
                results.append(form(score_rows, mask, cluster_axis=TP_AXIS))
                owned.append(results[-1])
            assert_tensors_equal(
                download_replica(results[1]), download_replica(results[0]), f"masked scores, rows={rows}, seed={seed}"
            )
            cached = assert_program_cache_stable(mesh_device, cached)
        finally:
            _free(owned)


# ------------------------------------------------------------------------------------- the decode tails at this TP
# Each tail against the registry's composed chain (ttnn/qsa.py's op sequence at the process's TP) on the same inputs:
# the projections as the module produces them (bf8 DRAM-sharded linears into their L1 width shards), separate copies of
# the state each form updates in place, every output and state tensor bitwise, then three trace replays of the program.

TAIL_POSITIONS = (6000, 6003, 6017)  # P % 4 = 0, 3 (a block closes), 1; P % 32 = 16, 19, 1
KV_ROWS = 8192  # the KV cache rows: one block past every tested position


def _compute(mesh):
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _projection(mesh, rng, width: int):
    """One device-local projection [1, 1, 1, width] of a random hidden row as the module runs it: the bf8 DRAM-sharded
    linear (width columns per device) into its L1 width shard; returns (shard, owned tensors)."""

    activation, program_config = dram_sharded_matmul_configs(mesh, qsa.HIDDEN_SIZE, width, num_cores=8)
    hidden = upload(mesh, torch.randn(1, 1, 1, qsa.HIDDEN_SIZE, generator=rng), BF16, memory_config=activation)
    weight = upload(
        mesh,
        torch.randn(1, 1, qsa.HIDDEN_SIZE, DIES * width, generator=rng) * 0.03,
        ttnn.bfloat8_b,
        memory_config=dram_sharded_weight_memory_config(mesh, qsa.HIDDEN_SIZE, width),
        shard_dim=3,
    )
    out = ttnn.linear(
        hidden,
        weight,
        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
        program_config=program_config,
        compute_kernel_config=_compute(mesh),
    )
    return out, [hidden, weight, out]


def _tail_position(mesh, position: int, blocks: int):
    """The module's per-token position tensors at ``position`` (derive_qsa_position_inputs) plus its ``slot_zero``."""

    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh.get_device_ids()))
    constants = qsa.Qwen38TTNNQSAPositionConstants.build(mesh, contract, blocks)
    scalar = upload(mesh, torch.tensor([[[[position]]]]), U32, layout=RM)
    inputs = qsa.derive_qsa_position_inputs(scalar, constants)
    slot_zero = upload(mesh, torch.zeros(1, 1, 1, 1), U32, layout=RM)
    fields = {field.name: getattr(inputs, field.name) for field in dataclasses.fields(inputs)}
    owned = [scalar, slot_zero, *fields.values()]
    owned += [getattr(constants, f.name) for f in dataclasses.fields(constants) if f.name != "allocated_compressed_blocks"]
    return SimpleNamespace(**fields, slot_zero=slot_zero), owned


def _norm_row(mesh, rng, width: int):
    return upload(mesh, (1.0 + 0.2 * torch.randn(1, 1, 1, width, generator=rng)).to(torch.bfloat16), BF16)


def _rope_row(mesh, rng):
    return upload(mesh, (2 * torch.rand(1, 1, 1, qsa.ROPE_DIM, generator=rng) - 1).to(torch.bfloat16), BF16)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("position", TAIL_POSITIONS)
def test_index_tail_against_chain(mesh_device, position):
    entry = fused.kernel("qsa_index_tail")
    assert entry.tolerance == fused.BITWISE
    mesh, rng = mesh_device, torch.Generator().manual_seed(961 + position)
    owned = []
    try:
        index_q_ws, more = _projection(mesh, rng, qb.LOCAL_INDEX_HEADS * qb.INDEX_HEAD_DIM)
        owned += more
        raw_key_ws, more = _projection(mesh, rng, qb.INDEX_HEAD_DIM)
        owned += more
        pos, more = _tail_position(mesh, position, BLOCKS)
        owned += more
        norms = [_norm_row(mesh, rng, qb.INDEX_HEAD_DIM) for _ in range(2)]
        ropes = [_rope_row(mesh, rng) for _ in range(4)]
        owned += [*norms, *ropes]
        ring_host = torch.randn(1, 1, 32, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16)
        cache_host = torch.randn(1, 1, BLOCKS + 32, qb.INDEX_HEAD_DIM, generator=rng).to(torch.bfloat16)
        results = {}
        for label, form in (("composed", entry.composed), ("fused", entry.fused)):
            ring, cache = upload(mesh, ring_host, BF16), upload(mesh, cache_host, BF16)
            owned += [ring, cache]
            out = form(index_q_ws, raw_key_ws, pos, *norms, *ropes, ring, cache)
            owned.append(out)
            results[label] = [download_shards(t) for t in (out, ring, cache)]
            if label == "fused":
                fused_io = (ring, cache)
        for name, got, want in zip(("index query", "ring", "compressed cache"), results["fused"], results["composed"]):
            for device, (a, b) in enumerate(zip(got, want, strict=True)):
                assert_tensors_equal(a, b, f"{name}, P={position}, device {device}")

        def check(outputs):
            assert_shards_equal(outputs[0], results["composed"][0], f"replayed index query, P={position}")

        ring, cache = fused_io
        replay_trace(mesh, lambda: (entry.fused(index_q_ws, raw_key_ws, pos, *norms, *ropes, ring, cache),), check, owned)
        assert_shards_equal(ring, results["composed"][1], f"ring after the replays, P={position}")
        assert_shards_equal(cache, results["composed"][2], f"compressed cache after the replays, P={position}")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("position", TAIL_POSITIONS)
def test_main_tail_against_chain(mesh_device, position):
    entry = fused.kernel("qsa_main_tail")
    assert entry.tolerance == fused.BITWISE
    mesh, rng = mesh_device, torch.Generator().manual_seed(971 + position)
    owned = []
    try:
        projections = []
        for width in (qb.QG_WIDTH, qb.V_WIDTH, qb.V_WIDTH):
            shard, more = _projection(mesh, rng, width)
            projections.append(shard)
            owned += more
        pos, more = _tail_position(mesh, position, BLOCKS)
        owned += more
        norms = [_norm_row(mesh, rng, qb.HEAD_DIM) for _ in range(2)]
        ropes = [_rope_row(mesh, rng) for _ in range(2)]
        owned += [*norms, *ropes]
        staging_host = torch.randn(1, 1, 32, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)
        cache_host = torch.randn(1, 1, KV_ROWS, qb.KV_WIDTH, generator=rng).to(torch.bfloat16)
        results = {}
        for label, form in (("composed", entry.composed), ("fused", entry.fused)):
            staging, cache = upload(mesh, staging_host, BF16), upload(mesh, cache_host, BF16, layout=RM)
            owned += [staging, cache]
            out = form(*projections, pos, *norms, *ropes, staging, cache)
            if label == "composed":
                out, gate = out
                owned.append(gate)
            owned.append(out)
            assert tuple(out.shape) == (1, qb.SPARSE_HEADS, 1, qb.KV_WIDTH)
            results[label] = [download_shards(t) for t in (out, staging, cache)]
            if label == "fused":
                fused_io = (staging, cache)
        for name, got, want in zip(("sparse query", "staging", "KV cache"), results["fused"], results["composed"]):
            for device, (a, b) in enumerate(zip(got, want, strict=True)):
                assert_tensors_equal(a, b, f"{name}, P={position}, device {device}")

        def check(outputs):
            assert_shards_equal(outputs[0], results["composed"][0], f"replayed sparse query, P={position}")

        staging, cache = fused_io
        replay_trace(mesh, lambda: (entry.fused(*projections, pos, *norms, *ropes, staging, cache),), check, owned)
        assert_shards_equal(staging, results["composed"][1], f"staging after the replays, P={position}")
        assert_shards_equal(cache, results["composed"][2], f"KV cache after the replays, P={position}")
    finally:
        _free(owned)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
def test_post_attention_against_chain(mesh_device):
    entry = fused.kernel("qsa_post_attention")
    assert entry.tolerance == fused.BITWISE
    mesh = mesh_device
    for seed in (981, 982):
        rng = torch.Generator().manual_seed(seed)
        owned = []
        try:
            qg_ws, more = _projection(mesh, rng, qb.QG_WIDTH)
            owned += more
            # sparse_sdpa's output: the local heads' rows (the pad heads are past them and never read)
            attention = upload(
                mesh, torch.randn(1, qb.SPARSE_HEADS, 1, qb.V_WIDTH, generator=rng).to(torch.bfloat16), BF16, layout=RM
            )
            owned.append(attention)
            expected = entry.composed(attention, qg_ws)
            owned.append(expected)

            def check(outputs):
                assert_shards_equal(outputs[0], expected, f"gated attention, seed={seed}")

            outputs = (entry.fused(attention, qg_ws),)
            owned.extend(outputs)
            assert tuple(outputs[0].shape) == (1, 1, 1, qb.OUT_WIDTH)
            check(outputs)
            replay_trace(mesh, lambda: (entry.fused(attention, qg_ws),), check, owned)
        finally:
            _free(owned)
