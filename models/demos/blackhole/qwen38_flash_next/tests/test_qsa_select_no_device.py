# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``QWEN38_QSA_SELECT_ONE`` (no device): the switch, which calls take the one selection program and which keep the three,
its cores, tree, buffers and arguments, and what is in its program-cache key.

QWEN38_TP=1 / 2 / 4 [QWEN38_MODEL=qwen4-35b-a3b] pytest .../tests/test_qsa_select_no_device.py"""

import re
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests import test_fused_plans_no_device as plans
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block, qsa_select

GRID = SimpleNamespace(x=11, y=10)  # the compute grid of the cards here
served_only = pytest.mark.skipif(TP_SIZE != 2, reason="the live score rows are the two-device form")
CONTEXT = 262144


def planned(rows=5, context=CONTEXT, requested=64, page_size=2048, entries=None, grid=GRID):
    entries = context // (page_size or 2048) if entries is None else entries
    return qsa_select.plan(
        rows=rows, blocks=context // 4, requested=requested, page_size=page_size, entries=entries, grid=grid
    )


def test_switch():
    assert not qsa_select.enabled({})
    for value, on in (("", False), ("0", False), ("1", True), (" 1 ", True)):
        assert qsa_select.enabled({qsa_select.ENV: value}) == on
    for value in ("yes", "2", "off"):
        with pytest.raises(ValueError):
            qsa_select.enabled({qsa_select.ENV: value})


@served_only
@pytest.mark.parametrize(
    "case, splits",
    [
        (dict(), 22),  # a verify pass, 5 live rows
        (dict(rows=1, requested=32), 32),  # a draft step
        (dict(rows=2), 55),
        (dict(rows=13), 8),
        (dict(rows=14), None),  # 7 cores a row: up to 19 chunks on one
        (dict(rows=14, context=32768), 7),
        (dict(rows=31, context=32768), 3),
        (dict(context=32768), 16),  # as many cores as chunks
        (dict(context=4096), 2),
        (dict(context=2048), None),  # half a page of scores
        (dict(page_size=4096), 22),
        (dict(page_size=1024), None),
        (dict(page_size=128), None),
        (dict(page_size=None), None),  # not paged
        (dict(entries=112), None),  # a table that doesn't reach the row's end
        (dict(entries=192), 22),
        (dict(requested=None), None),  # QWEN38_TOPK_MULTICORE*=0: one core per row
        (dict(requested=8), 8),
        (dict(requested=4), None),
        (dict(context=2 * CONTEXT), None),  # q4a3b beyond what is tested
    ],
)
def test_plan(case, splits):
    got = planned(**case)
    assert (got and got.splits) == splits


@pytest.mark.skipif(TP_SIZE == 2, reason="two devices are served")
def test_other_widths_keep_the_three_programs():
    assert planned() is None


@served_only
def test_splits_are_the_top_ks():
    """topk_large_indices' tree_splits, from its source: a change there must be repeated here."""

    folder = fp.REPO_ROOT / "ttnn/cpp/ttnn/operations/experimental/topk_large_indices/device"
    source = (folder / "topk_large_indices_program_factory.cpp").read_text()
    assert "std::min({requested, max_tree_splits, num_cores / num_rows, physical_chunks})" in source
    headers = "".join(p.read_text() for p in folder.rglob("*.hpp"))
    assert re.search(rf"max_tree_splits = {qsa_select.MAX_SPLITS};", headers)


@pytest.mark.parametrize("splits", [2, 3, 7, 16, 22, 32, 55, 64])
def test_tree(splits):
    parents = {}
    for split in range(splits):
        parent, children = qsa_select.tree(split, splits)
        for level, child in enumerate(children):
            assert child == split + (1 << level) and child not in parents  # in level order, each core once
            parents[child] = split
        assert parent == (0 if split == 0 else split - (split & -split))
        assert len(children) <= 6
    assert parents == {s: qsa_select.tree(s, splits)[0] for s in range(1, splits)}


# ------------------------------------------------------------------------------------------------ which calls take it


@pytest.fixture
def layer(monkeypatch):
    """What ``_select_one_plan`` reads of a layer, a paged state and a verify pass."""

    monkeypatch.setenv(qsa_select.ENV, "1")
    monkeypatch.setattr(qsa, "_qsa_state_paged", lambda state: state.paged is not None)
    made = SimpleNamespace(
        weights=SimpleNamespace(source_kind="backbone"),
        allocated_compressed_blocks=CONTEXT // 4,
        _rows_fused=SimpleNamespace(score_blocks_rows_live=None, live_score_width_enabled=lambda: True),
    )
    for name in ("_topk_row_splits", "_live_score_width", "_select_one_plan"):
        setattr(made, name, getattr(qsa.Qwen38TTNNQSA, name).__get__(made))
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: GRID)
    table = SimpleNamespace(tensor=SimpleNamespace(shape=(1, 1, 32, 128)))
    state = SimpleNamespace(
        paged=SimpleNamespace(page_table=table, paging=SimpleNamespace(page_size=2048)),
        compressed_index_cache=SimpleNamespace(device=lambda: device),
    )

    def ask(rows=5):
        verify = SimpleNamespace(rows=rows, position="P", chunk=SimpleNamespace(topk_valid_length="bound"))
        return verify, SimpleNamespace(shape=(1, 1, rows, CONTEXT // 4))

    return made, state, ask


@served_only
def test_calls_it_takes(layer, monkeypatch):
    made, state, ask = layer
    for source_kind in ("backbone", "mtp"):
        made.weights.source_kind = source_kind
        assert made._select_one_plan(state, *ask(5)) == qsa_select.SelectPlan(5, 65536, 22, 2048)
        assert made._select_one_plan(state, *ask(1)) == qsa_select.SelectPlan(1, 65536, 32, 2048)
    for value in ("0", ""):
        monkeypatch.setenv(qsa_select.ENV, value)
        assert made._select_one_plan(state, *ask()) is None
    monkeypatch.delenv(qsa_select.ENV)
    assert made._select_one_plan(state, *ask()) is None  # off by default


@served_only
@pytest.mark.parametrize("why", ["mask", "position", "bound", "width switch", "flat", "small pages", "top-k switch"])
def test_calls_that_keep_the_three_programs(layer, monkeypatch, why):
    made, state, ask = layer
    verify, mask = ask()
    assert made._select_one_plan(state, verify, mask) is not None
    if why == "mask":  # the live-row form is off or doesn't serve (fused programs off, 32 rows, no key split)
        mask = None
    elif why == "position":
        verify.position = None
    elif why == "bound":
        verify.chunk.topk_valid_length = None
    elif why == "width switch":
        made._rows_fused.live_score_width_enabled = lambda: False
    elif why == "flat":
        state.paged = None
    elif why == "small pages":
        state.paged.paging.page_size = 256
        state.paged.page_table.tensor.shape = (1, 1, 32, 1024)
    elif why == "top-k switch":
        monkeypatch.setattr(qsa, "TOPK_MULTICORE_ROLES", {"decode": True, "verify": False, "draft": True})
    assert made._select_one_plan(state, verify, mask) is None


@served_only
def test_each_lane_has_its_own_position_and_table(layer, monkeypatch):
    """forward_verify_shared itself, with everything around the selection stubbed: lane u's program gets lane u's
    position, scores and, inside lane u's context, lane u's page table (of which it reads row 0)."""

    made, _state, _ask = layer
    seen, current = [], []

    @contextmanager
    def lane_context(u):  # as mtp_batch's paged_view: the lane's table is the state's only in here
        lanes[u][0].paged.page_table.tensor = SimpleNamespace(shape=(1, 1, 32, 128), lane=u)
        current.append(u)
        yield
        current.pop()
        lanes[u][0].paged.page_table.tensor = None

    def lane(u):
        state = SimpleNamespace(
            paged=SimpleNamespace(page_table=SimpleNamespace(tensor=None), paging=SimpleNamespace(page_size=2048)),
            compressed_index_cache=SimpleNamespace(
                device=lambda: SimpleNamespace(compute_with_storage_grid_size=lambda: GRID)
            ),
            packed_kv_cache="kv",
        )
        chunk = SimpleNamespace(topk_valid_length=f"bound {u}", indexer_neg_mask="mask")
        mask = SimpleNamespace(shape=(1, 1, 5, CONTEXT // 4))
        verify = SimpleNamespace(rows=5, position=f"position {u}", chunk=chunk, live_neg_mask=mask, paged=True)
        constants = SimpleNamespace(allocated_compressed_blocks=CONTEXT // 4, rows=32)
        return state, MagicMock(), MagicMock(), verify, constants

    lanes = [lane(0), lane(1)]
    stub = MagicMock()
    stub.weights.source_kind, stub.weights.merged_only = "backbone", True
    stub._sdpa_role.return_value = "verify"
    stub._main_tail_rows_step.return_value = (MagicMock(), MagicMock(), MagicMock())
    stub.allocated_compressed_blocks = CONTEXT // 4
    stub._rows_fused.live_score_width_enabled.return_value = True
    stub._local_scores_live = lambda query, state, chunk: chunk.topk_valid_length
    stub._rows_fused.gather_score_pages_live = lambda scores, rows, width, bound, cluster_axis: (scores, bound)
    for name in ("_topk_row_splits", "_live_score_width", "_select_one_plan", "_sparse_indices_one"):
        setattr(stub, name, getattr(qsa.Qwen38TTNNQSA, name).__get__(stub))
    for name in ("_deallocate", "_require_shape", "_retag_tensor"):
        monkeypatch.setattr(qsa, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(qsa, "_shape", lambda tensor: tuple(tensor.shape))
    monkeypatch.setattr(qsa, "ttnn", MagicMock())
    monkeypatch.setattr(
        qsa_select,
        "select_one",
        lambda gathered, position, table, plan: seen.append((current[-1], gathered, position, table.lane, plan.rows))
        or "tokens",
    )
    call = lambda: qsa.Qwen38TTNNQSA.forward_verify_shared(
        stub, MagicMock(), lanes, extract=MagicMock(), merge=MagicMock(), lane_context=lane_context
    )
    call()
    assert seen == [(u, (f"bound {u}", f"bound {u}"), f"position {u}", u, 5) for u in (0, 1)]
    assert not stub._score_blocks_chunk.called and not stub._materialize_rows_chunk.called
    seen.clear()
    monkeypatch.setenv(qsa_select.ENV, "0")
    call()
    assert not seen and stub._score_blocks_chunk.call_count == stub._materialize_rows_chunk.call_count == 2


def test_bound_is_the_models():
    """common.h's work_of searches as many blocks as the bound tensor says (qsa.topk_bound_value of the last row)."""

    source = (fp.REPO_ROOT / fp.kernel_source(qsa_select.NAME, "common.h")).read_text()
    assert "uint32_t bound = (position + rows) >> 2;" in source
    assert "bound = bound < K ? K : bound > width ? width : bound;" in source
    for position in (0, 1, 2042, 2043, 2047, 2048, 8191, 100001, CONTEXT - 6):
        for rows in (1, 5):
            bound = min(max((position + rows) >> 2, 512), CONTEXT // 4)
            assert bound == qsa.topk_bound_value(position + rows - 1, CONTEXT // 4)


# --------------------------------------------------------------------------------------------------------- the program


def built(monkeypatch, *, launch=0, **case):
    monkeypatch.setattr(fp, "tensor_accessor_args", plans.fake_accessor_args)
    mesh = plans.FakeMesh()
    mesh.grid = ttnn.CoreCoord(GRID.x, GRID.y)
    h, plan = plans.Harness(mesh, launch), planned(**case)
    tensors = (
        h.rm((1, 1, 2 * plan.rows * plan.blocks // 1024, 1024)),
        h.rm((1, 1, 1, 1), ttnn.uint32),
        h.rm((1, 1, 32, 128), ttnn.int32),
        h.rm((1, 1, plan.rows, qsa_select.SLOTS), ttnn.uint32),
    )
    return qsa_select.select_one_program(*tensors, plan), [t.address for t in tensors], plan


@served_only
@pytest.mark.parametrize("rows, ranges", [(5, 1), (1, 2), (2, 1)])
def test_program(monkeypatch, rows, ranges):
    descriptor, addresses, plan = built(monkeypatch, rows=rows, requested=32 if rows == 1 else 64)
    cells = {(i % 11, i // 11) for i in range(rows * plan.splits)}
    for part in (*descriptor.kernels, *descriptor.cbs, *descriptor.semaphores):
        found = part.core_ranges.ranges()
        assert len(found) == ranges  # merged rectangles: the host writes once per range
        assert cells == {
            (x, y) for r in found for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
        }
    kernels, cbs, semaphores = fp.describe(descriptor)
    gathered, position, table, out = addresses
    assert [k[7] for k in kernels] == [(gathered, position, table), (table, out), ()]
    noc = lambda i: (i % 11 + 1, i // 11 + 2)
    for kernel in kernels:
        assert dict(kernel[4]) == dict(rows=rows, splits=plan.splits, width=65536, page_shift=11)
        for i in range(rows * plan.splits):
            args = dict(kernel[6])[(i % 11, i // 11)]
            row, split = divmod(i, plan.splits)
            parent, children = qsa_select.tree(split, plan.splits)
            wanted = [v for s in (parent, *children) for v in noc(row * plan.splits + s)]
            assert args == (row, split, *wanted, *[0] * (14 - len(wanted)))
    header = (fp.REPO_ROOT / fp.kernel_source(qsa_select.NAME, "common.h")).read_text()
    for index, (name, _dtype, page, pages) in enumerate(qsa_select.CBS):
        assert re.search(rf"\b{name} = {index}[,;]", header), name
        assert cbs[index][0] == page * pages and cbs[index][2][0][0] == index
    assert len(semaphores) == 2 and sum(cb[0] for cb in cbs) <= 34 * 1024


@served_only
def test_program_cache_key(monkeypatch):
    """The key holds what the kernels are built for, and no address: another step, lane or layer hits."""

    key = lambda **case: ttnn._ttnn.operations.generic.compute_program_descriptor_hash(built(monkeypatch, **case)[0])
    assert key() == key(launch=1)
    a, b = (built(monkeypatch, launch=launch)[1] for launch in (0, 1))
    assert not set(a) & set(b)
    cases = [
        dict(),
        dict(rows=1, requested=32),
        dict(rows=4),
        dict(requested=16),
        dict(page_size=4096, entries=128),
        dict(context=131072, entries=128),
    ]
    assert len({key(**case) for case in cases}) == len(cases)
    monkeypatch.setattr(qsa_select, "_NO_SORT", True)
    assert key() not in [key(**case) for case in cases[1:]]


def test_the_sort_is_only_left_out_by_a_test():
    assert qsa_select._NO_SORT is False
    assert qsa_select._test_defines() == []
