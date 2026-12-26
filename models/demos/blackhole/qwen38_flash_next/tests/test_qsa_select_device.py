# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_select`` (QWEN38_QSA_SELECT_ONE) against the three programs it replaces, bitwise, on both devices: positions
around the borders of blocks, chunks and cache pages, contexts from one token to a full row, random and tied scores, page
tables in random order, and traces replayed with other positions, scores and page tables.

The simulator can't run topk_xl. There (TT_METAL_SIMULATOR) the program is built without its sort, both forms' search is
left out, and the wanted tokens are those of blocks 0 to 511: the reads, the tree, the page table and the row's end run.

QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 pytest .../tests/test_qsa_select_device.py"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    assert_tensors_equal,
    download_replica,
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qsa_block_device import MESH_PARAMS, _free
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa, qsa_paged
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block, qsa_select

pytestmark = [
    pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh"),
    pytest.mark.skipif(TP_SIZE != 2, reason="the live score rows are the two-device form"),
]

SIMULATOR = bool(os.environ.get("TT_METAL_SIMULATOR"))
TRACED = {**MESH_PARAMS, "trace_region_size": 4_000_000}
BF16, U32, I32, RM = ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
KINDS = ("random", "coarse", "zero", "sparse")  # the last three have many equal scores
NONE = 0xFFFFFFFF
TOKENS = (4096, 32768) if SIMULATOR else (32768, 262144)
# the context before the call: ends of blocks, chunks (2048 tokens), score pages (4096), table lines (32768)
EDGES = (0, 1, 3, 99, 515, 1800, 2042, 2043, 2044, 2045, 2047, 2048, 2101, 4091, 4095, 4096, 8187, 8191, 12289, 21000)
LONG = (32763, 32767, 32768, 40001, 65535, 100003, 131071, 180226, 196607, 227777, 260097)


@pytest.fixture(autouse=True)
def _sort_left_out(monkeypatch):
    monkeypatch.setattr(qsa_select, "_NO_SORT", SIMULATOR)


def halves(kind, rows, blocks, rng):
    """[2, rows, blocks] bf16: both devices' local scores (>= 0, as the indexer's ReLU leaves them)."""

    if kind == "zero":
        values = torch.zeros(2, rows, blocks)
    else:
        values = torch.randn(2, rows, blocks, generator=rng).relu()
        if kind == "coarse":
            values = (values * 4).round() / 4
        elif kind == "sparse":
            values = values * (torch.rand(2, rows, blocks, generator=rng) < 0.01)
    return values.to(torch.bfloat16)


class Case:
    """One call's host inputs."""

    def __init__(self, position, rows, blocks, page_size, kind, rng):
        self.position, self.rows, self.blocks, self.page_size = position, rows, blocks, page_size
        inputs = [
            qsa.emulate_qsa_position_inputs(position + r, allocated_compressed_blocks=blocks) for r in range(rows)
        ]
        bound = inputs[-1]["topk_valid_length"]
        scores = halves(kind, rows, blocks, rng)
        scores[:, :, -(-int(bound) // 1024) * 1024 :] = 1e30  # pages the gather doesn't write: must not be read
        pages = scores.reshape(2, rows, blocks // 1024, 1024).permute(0, 2, 1, 3)
        entries = qsa_paged.paging_for(4 * blocks, page_size=page_size).max_blocks
        self.pool = (torch.randperm(4 * blocks // page_size + 40, generator=rng) + 1)[: 4 * blocks // page_size]
        table = torch.zeros(1, 1, 32, entries, dtype=torch.int32)
        table[0, 0, :, : len(self.pool)] = self.pool.to(torch.int32)
        # pages past the context may not be allocated: whatever is there must not matter
        used = -(-(position + rows) // page_size)
        garbage = torch.randint(-(2**31), 2**31 - 1, (entries - used,), generator=rng)
        garbage[::3] = torch.tensor([0x7FFFFFFF, -1, 0])[torch.arange(len(garbage[::3])) % 3]
        table[0, 0, 0, used:] = garbage.to(torch.int32)
        table[0, 0, 1:] += 7  # only row 0 counts
        stack = lambda name: torch.cat([row[name] for row in inputs], dim=2)
        self.host = {
            "gathered": (pages.reshape(1, 1, -1, 1024), BF16),
            "position": (torch.full((1, 1, 1, 1), position), U32),
            "table": (table, I32),
            "mask": (stack("indexer_neg_mask"), BF16),
            "bound": (bound, U32),
            "keep": (stack("row_keep_bits"), U32),
            "fill": (stack("row_fill"), U32),
        }

    def upload(self, mesh):
        return {name: upload(mesh, host, dtype, layout=RM) for name, (host, dtype) in self.host.items()}

    def write(self, mesh, tensors):
        """The inputs into tensors that a trace reads."""

        for name, (host, dtype) in self.host.items():
            host = host.to(torch.int64).to(torch.uint32) if dtype == U32 else host
            mapper = ttnn.ReplicateTensorToMesh(mesh)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(host.contiguous(), dtype=dtype, layout=RM, mesh_mapper=mapper), tensors[name]
            )

    def without_sort(self):
        offsets = torch.arange(2048).reshape(1, 1, 1, 2048).expand(1, 1, self.rows, 2048)  # blocks 0 to 511
        padded = torch.nn.functional.pad(offsets, (0, 32), value=NONE)
        logical = (padded & self.host["keep"][0]) | self.host["fill"][0]
        return qsa_paged.translate_ids_host(logical, self.pool, self.page_size)

    def logical(self, rows):
        """Pool rows back as tokens of the context (none stays)."""

        page_of = torch.full((int(self.pool.max()) + 1,), 1 << 40)
        page_of[self.pool] = torch.arange(len(self.pool))
        none = rows == NONE
        safe = torch.where(none, int(self.pool[0]) * self.page_size, rows)
        return torch.where(none, rows, page_of[safe // self.page_size] * self.page_size + safe % self.page_size)


def plan_of(mesh, case):
    plan = qsa_select.plan(
        rows=case.rows,
        blocks=case.blocks,
        requested=qsa.topk_row_splits(case.rows, "verify" if case.rows > 1 else "draft"),
        page_size=case.page_size,
        entries=case.host["table"][0].shape[3],
        grid=mesh.compute_with_storage_grid_size(),
    )
    assert plan is not None and plan.splits > 1
    return plan


def one(t, plan):
    return qsa_select.select_one(t["gathered"], t["position"], t["table"], plan)


def three(t, plan, constants):
    """As ttnn/qsa.py runs them (_score_blocks_live, _materialize_rows_chunk)."""

    masked = qsa_block.score_merge_live(t["gathered"], t["mask"], t["bound"], plan.rows)
    blocks = ttnn.experimental.topk_large_indices(
        masked, k=qsa.BLOCK_TOPK, num_row_splits=plan.splits, **qsa._topk_bound(t["bound"])
    )
    ttnn.deallocate(masked)
    out = qsa_block.selection_row(
        blocks, *constants, t["keep"], t["fill"], page_table=t["table"], page_size=plan.page_size
    )
    ttnn.deallocate(blocks)
    return out


def constants_of(mesh):
    made = qsa.qsa_row_constants()
    return [upload(mesh, made[name], U32, layout=RM) for name in ("sentinel_pad", "block_offsets")]


def check_reference(case, want):
    """The three programs' rows are of this case: whole blocks of its context, each once, then the tail. (Rows left from
    another step would be the same in both forms.)"""

    for r, row in enumerate(case.logical(want)[0, 0]):
        context = case.position + r + 1
        whole, tail = min(context // 4, qsa.BLOCK_TOPK) * 4, context % 4
        blocks, end = row[:whole].reshape(-1, 4), context - tail
        assert (blocks == blocks[:, :1] + torch.arange(4)).all() and len(blocks[:, 0].unique()) == len(blocks)
        assert whole == 0 or (int(blocks.max()) < end and (blocks[:, 0] % 4 == 0).all())
        assert (
            torch.equal(row[whole : whole + tail], torch.arange(end, context)) and (row[whole + tail :] == NONE).all()
        )


def wanted(case, tensors, plan, constants, owned):
    if SIMULATOR:
        return uint32_bits(case.without_sort())
    owned.append(three(tensors, plan, constants))
    want = uint32_bits(download_replica(owned[-1]))
    check_reference(case, want)
    return want


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("page_size", [2048, 4096])
def test_one_program_against_three(mesh_device, page_size):
    mesh, rng, owned, count = mesh_device, torch.Generator().manual_seed(page_size), [], 0
    constants = constants_of(mesh)
    try:
        for tokens in TOKENS:
            for rows in (1, 5) if SIMULATOR else (1, 2, 5):
                positions = [p for p in EDGES + LONG if p + rows <= tokens] + [tokens - rows]
                if SIMULATOR:
                    positions = positions[:: 3 if tokens < 32768 else 5]
                for i, position in enumerate(positions):
                    kinds = KINDS[:1] if SIMULATOR else (KINDS[0], KINDS[1 + i % 3])
                    for kind in kinds:
                        case = Case(position, rows, tokens // 4, page_size, kind, rng)
                        plan, tensors = plan_of(mesh, case), case.upload(mesh)
                        owned += tensors.values()
                        want = wanted(case, tensors, plan, constants, owned)
                        owned.append(one(tensors, plan))
                        label = f"position {position}, {rows} rows of {tokens} tokens, {kind}, pages of {page_size}"
                        assert_tensors_equal(uint32_bits(download_replica(owned[-1])), want, label)
                        count += 1
                        _free(owned)
                        owned.clear()
        print(f"{count} cases equal, pages of {page_size}")
    finally:
        _free(owned + constants)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [TRACED], indirect=True)
@pytest.mark.parametrize("rows", [1, 5])
def test_trace_replays_other_positions_and_tables(mesh_device, rows):
    """Two lanes, each with its own position, scores and page table, in one trace, between them the three programs (so
    that each form runs after the other). Every replay changes all of it."""

    mesh, rng, owned, trace = mesh_device, torch.Generator().manual_seed(77 + rows), [], None
    tokens = TOKENS[-1] if not SIMULATOR else 32768
    steps = [(5, 2043), (2045, 8190), (40001 % (tokens - 9), 3), (tokens - rows, 2101), (4095, tokens // 2 - 3)]
    if rows == 5:  # one pass after the other over the border of a chunk and page, and of a line of the table
        steps += [(2036 + 3 * i, 32759 + i) for i in range(1 if SIMULATOR else 9)]
    if not SIMULATOR:
        steps += [(196607, 100003), (100004, 196612), (0, tokens - rows)]
    constants, rows_seen = constants_of(mesh), set()
    make = lambda positions: [Case(p, rows, tokens // 4, 2048, KINDS[i], rng) for i, p in enumerate(positions)]
    try:
        first = make((99, 12289))
        plan = plan_of(mesh, first[0])
        lanes = [case.upload(mesh) for case in first]
        owned += [t for lane in lanes for t in lane.values()]

        def run():
            return [(one(t, plan), None if SIMULATOR else three(t, plan, constants)) for t in lanes]

        def check(outputs, cases):
            for lane, ((got, reference), case) in enumerate(zip(outputs, cases)):
                want = uint32_bits(case.without_sort() if SIMULATOR else download_replica(reference))
                if not SIMULATOR:
                    check_reference(case, want)
                assert_tensors_equal(uint32_bits(download_replica(got)), want, f"lane {lane} at {case.position}")
                rows_seen.add(tuple(want.flatten().tolist()))

        outputs = run()
        owned += [t for pair in outputs for t in pair if t is not None]
        check(outputs, first)
        cached = mesh.num_program_cache_entries()
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        try:
            outputs = run()
        finally:
            ttnn.end_trace_capture(mesh, trace, cq_id=0)
        owned += [t for pair in outputs for t in pair if t is not None]
        for positions in steps:
            cases = make(positions)
            for case, tensors in zip(cases, lanes):
                case.write(mesh, tensors)
            for _ in range(3):  # at once after each other: every launch must start with its semaphores at 0
                ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            check(outputs, cases)
        assert mesh.num_program_cache_entries() == cached, "a replayed step or the second lane made another program"
        assert len(rows_seen) == 2 * (len(steps) + 1), "a step's rows are another step's"
        print(f"{len(steps)} steps of 2 lanes, {rows} rows, 3 replays each: equal, all rows different")
    finally:
        if trace is not None:
            ttnn.release_trace(mesh, trace)
        _free(owned + constants)
