# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The streamed prefill's padded long pass (U8), without a device.

- The plan: the cost-table planner (``plan_passes(pass_costs=)``, ``cheapest_layout``) at starts 0, 64 and other
  32-multiples, lengths just under and over the slab sizes: the rows tile the prompt, every slab and 128-row chunk
  starts at ``P % 128 == 0``, at most one long pass is padded and only the 32-row tail follows it, its real rows are a
  multiple of 32, it never reaches past the context, and it is never costlier than the chunked driver's plan.
- The state: a padded 128-row GDN pass (96 real rows) commits the recurrent state and FIR history of three full 32-row
  chunks on the same rows, bitwise on the row-serial fakes, and its real rows' outputs are theirs; the PLE's padded
  commit is the 32-row chunks' history.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    BF16,
    FP32,
    TILE,
    TP,
    FakeTensor,
    bits_equal,
    cat_shards,
    clone_gdn_state,
    deallocate,
    device_gdn_weights,
    gdn_oracle_weights,
    hidden_sharded,
    make_gdn_module,
    make_ple_module,
    residual_rows,
    seed_gdn_state,
    seed_ple_state,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_streamed_prefill_no_device import chunk_states
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_prefill_driver as driver_module
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import CHUNK_ROWS, LONG_CHUNK_ROWS

COSTS = streamed_module.PASS_COSTS[2]


def forms(*slabs: int):
    short, long, slab = chunk_states()
    states = []
    for rows in slabs:
        state = chunk_states()[2]
        state.rows = rows
        states.append(state)
    return short, long, states


def check_plan(passes, tokens, position, context_end=None):
    """The invariants of every plan: the rows tile the prompt, long passes start on a compressed-index tile, at most
    one padded long pass and only the tail after it, the tail last."""

    assert [t for p in passes for t in p.tokens[: p.real_rows]] == list(tokens)
    assert all(len(p.tokens) == p.rows for p in passes)
    assert [p.position for p in passes] == [position + p.start for p in passes]
    assert [p.start for p in passes] == [sum(q.real_rows for q in passes[:i]) for i in range(len(passes))]
    assert all(p.position % LONG_CHUNK_ROWS == 0 for p in passes if p.kind != "short")
    padded = [i for i, p in enumerate(passes) if p.padded]
    assert len(padded) <= 1
    for index in padded:
        item = passes[index]
        assert item.real_rows % CHUNK_ROWS == 0 and CHUNK_ROWS <= item.real_rows < item.rows
        assert all(p.kind == "short" and p.real_rows < CHUNK_ROWS for p in passes[index + 1 :])
        assert len(passes) - index <= 2
        if context_end is not None:
            assert item.position + item.rows <= context_end
    assert all(p.real_rows == CHUNK_ROWS and p.accepted == CHUNK_ROWS - 1 for p in passes[:-1] if p.kind == "short")
    if passes and passes[-1].kind == "short":
        assert passes[-1].accepted == passes[-1].real_rows - 1
    assert all(p.tokens[p.real_rows :] == (driver_module.CHUNK_PAD_TOKEN_ID,) * (p.rows - p.real_rows) for p in passes)


def plan_cost(passes, costs=COSTS) -> float:
    return sum(streamed_module.pass_cost(costs, p.rows) for p in passes)


def shape(passes):
    return [(p.kind, p.rows, p.real_rows) for p in passes]


# --------------------------------------------------------------------------- the two slow cases of the brief


def test_first_turn_4095_rows_is_two_slabs_and_the_tail() -> None:
    short, long, slabs = forms(2048, 512)
    passes = streamed_module.plan_passes(
        list(range(4095)), 0, chunk_state=short, long_chunk_state=long, slab_state=slabs, pass_costs=COSTS
    )
    assert shape(passes) == [("slab", 2048, 2048), ("slab", 2048, 2016), ("short", 32, 31)]
    check_plan(passes, range(4095), 0)
    # the chunked driver's plan (no cost table) is the 11-pass cascade
    old = streamed_module.plan_passes(list(range(4095)), 0, chunk_state=short, long_chunk_state=long, slab_state=slabs)
    assert len(old) == 11 and plan_cost(passes) < plan_cost(old)


def test_continuation_at_64_is_the_lead_in_and_two_slabs() -> None:
    short, long, slabs = forms(2048, 512)
    passes = streamed_module.plan_passes(
        list(range(4096)), 64, chunk_state=short, long_chunk_state=long, slab_state=slabs, pass_costs=COSTS
    )
    assert shape(passes) == [("short", 32, 32)] * 2 + [("slab", 2048, 2048), ("slab", 2048, 1984)]
    check_plan(passes, range(4096), 64)


# --------------------------------------------------------------------------- the plan's invariants


STARTS = (0, 32, 64, 96, 128, 4096 + 64)
COUNTS = (0, 31, 32, 95, 96, 127, 128, 129, 300, 480, 511, 512, 513, 600, 1000, 1983, 2015, 2047, 2048, 2049, 2100,
          2600, 3000, 4095, 4096, 4097, 6143, 8191)


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("slab_rows", ((2048, 512), (2048,), ()))
def test_padded_plans_tile_the_prompt_on_aligned_long_forms(start: int, count: int, slab_rows) -> None:
    short, long, slabs = forms(*slab_rows)
    tokens = list(range(10, 10 + count))
    passes = streamed_module.plan_passes(
        tokens, start, chunk_state=short, long_chunk_state=long, slab_state=slabs or None, pass_costs=COSTS
    )
    check_plan(passes, tokens, start)
    old = streamed_module.plan_passes(tokens, start, chunk_state=short, long_chunk_state=long, slab_state=slabs or None)
    assert plan_cost(passes) <= plan_cost(old) + streamed_module.PASS_COST_TIE_SECONDS
    # the lead-in is the chunked driver's
    lead = driver_module.lead_in_rows(start, count) if count else 0
    assert shape(passes[: lead // CHUNK_ROWS]) == [("short", 32, 32)] * (lead // CHUNK_ROWS)


@pytest.mark.parametrize("count", (2047, 4095, 1984, 600))
def test_a_padded_pass_never_reaches_past_the_context(count: int) -> None:
    short, long, slabs = forms(2048, 512)
    tokens = list(range(count))
    start = 1024
    # room for exactly the prompt rounded up to 32: no slab may overhang it
    context_end = start + -(-count // CHUNK_ROWS) * CHUNK_ROWS
    passes = streamed_module.plan_passes(
        tokens, start, chunk_state=short, long_chunk_state=long, slab_state=slabs, pass_costs=COSTS,
        context_end=context_end,
    )
    check_plan(passes, tokens, start, context_end)
    assert max(p.position + p.rows for p in passes) <= context_end


def test_cheapest_layout_rule() -> None:
    long_rows = (2048, 512, 128)
    costs = {32: 1.0, 128: 1.0, 512: 3.0, 2048: 8.0}  # a synthetic table: the rule, not the measured costs
    # a remainder of almost a slab: one padded slab
    layout = streamed_module.cheapest_layout(2047, long_rows, costs)
    assert (layout.longs, layout.padded, layout.shorts, layout.tail) == ((), (2048, 2016), 0, 31)
    assert layout.cost == 9.0
    # exactly the forms: no padding
    layout = streamed_module.cheapest_layout(2048 + 512 + 128 + 32, long_rows, costs)
    assert (layout.longs, layout.padded, layout.shorts, layout.tail) == ((2048, 512, 128), None, 1, 0)
    # one 32-row chunk past a 128-row form: 2.0 vs a padded 512-row slab's 3.0
    layout = streamed_module.cheapest_layout(160, long_rows, costs)
    assert (layout.longs, layout.padded, layout.shorts) == ((128,), None, 1)
    # two 32-row chunks vs one padded 128-row chunk: 2.0 vs 1.0
    layout = streamed_module.cheapest_layout(64, long_rows, costs)
    assert (layout.longs, layout.padded, layout.shorts) == ((), (128, 64), 0)
    # one 32-row chunk vs a padded 128-row chunk: a tie keeps the unpadded layout
    layout = streamed_module.cheapest_layout(32, long_rows, costs)
    assert (layout.longs, layout.padded, layout.shorts) == ((), None, 1)
    # four 512-row slabs cost more than one 2048-row slab: the knapsack takes the slab
    layout = streamed_module.cheapest_layout(2048, (512, 2048), {32: 1.0, 512: 3.0, 2048: 8.0})
    assert layout.longs == (2048,)
    layout = streamed_module.cheapest_layout(2048, (512, 2048), {32: 1.0, 512: 1.0, 2048: 8.0})
    assert layout.longs == (512,) * 4
    # no room for the slab: the cascade's best without it
    layout = streamed_module.cheapest_layout(2047, long_rows, costs, room=2047)
    assert layout.padded is None or layout.padded[0] < 2048
    # a missing form takes the interpolated cost
    assert streamed_module.pass_cost({128: 1.0, 512: 2.0}, 256) == pytest.approx(1 + 128 / 384)
    assert streamed_module.pass_cost({128: 1.0, 512: 2.0}, 1024) == pytest.approx(4.0)


def test_without_a_cost_table_the_plan_is_unchanged() -> None:
    short, long, slabs = forms(2048, 512)
    for start in STARTS:
        for count in COUNTS:
            passes = streamed_module.plan_passes(
                list(range(count)), start, chunk_state=short, long_chunk_state=long, slab_state=slabs
            )
            assert not any(p.padded for p in passes)


@pytest.mark.parametrize("slab_rows", ((2048, 512), (512,), ()))
def test_cover_plan_runs_every_form_full_and_padded(slab_rows) -> None:
    short, long, slabs = forms(*slab_rows)
    rows = streamed_module.cover_warm_rows(slab_rows)
    passes = streamed_module.plan_cover_passes(
        list(range(rows)), 0, chunk_state=short, long_chunk_state=long, slab_state=slabs or None
    )
    check_plan_any = [(p.kind, p.rows, p.padded) for p in passes]
    for count in slab_rows:
        assert ("slab", count, False) in check_plan_any and ("slab", count, True) in check_plan_any
    assert ("long", 128, False) in check_plan_any and ("long", 128, True) in check_plan_any
    assert passes[-1].real_rows == streamed_module.COVER_TAIL_ROWS
    assert [t for p in passes for t in p.tokens[: p.real_rows]] == list(range(rows))
    assert all(p.position % LONG_CHUNK_ROWS == 0 for p in passes if p.kind != "short")
    # more full 128-row chunks reach a minimum row count
    longer = streamed_module.cover_warm_rows(slab_rows, full_longs=4)
    passes = streamed_module.plan_cover_passes(
        list(range(longer)), 0, chunk_state=short, long_chunk_state=long, slab_state=slabs or None
    )
    assert sum(1 for p in passes if p.kind == "long" and not p.padded) == 4
    with pytest.raises(ValueError, match="cover plan"):
        streamed_module.plan_cover_passes(
            list(range(rows + 1)), 0, chunk_state=short, long_chunk_state=long, slab_state=slabs or None
        )


# --------------------------------------------------------------------------- the padding inputs


@pytest.mark.parametrize("real,tile_rows", ((32, 128), (96, 128), (2016, 2048), (1920, 2048), (480, 512)))
def test_padding_images(real: int, tile_rows: int) -> None:
    images = gdn_module.rows_padding_host_images(real, tile_rows)
    keep = images["row_mask_fp32"].reshape(-1)
    assert keep[:real].eq(1).all() and keep[real:].eq(0).all()
    select = images["history_select"][0, 0]
    assert select.shape == (CHUNK_ROWS, tile_rows) and torch.count_nonzero(select[3:]) == 0
    for row in range(3):
        assert select[row].nonzero().reshape(-1).tolist() == [real - 3 + row]
    hot = [float(t.item()) for t in images["ple_onehots"]]
    end = real % 128
    assert hot == [float(end == candidate) for candidate in gdn_module.PADDED_PLE_BLOCK_ENDS]
    for bad in (0, 31, tile_rows, tile_rows + 32, 33):
        with pytest.raises(ValueError):
            gdn_module.rows_padding_host_images(bad, tile_rows)


def fake_padding(real: int, tile_rows: int) -> gdn_module.Qwen38TTNNRowsPadding:
    images = gdn_module.rows_padding_host_images(real, tile_rows)

    def tensor(host, dtype):
        return FakeTensor([host.to(dtype.torch).clone() for _ in range(TP)], dtype, TILE)

    return gdn_module.Qwen38TTNNRowsPadding(
        real=real,
        tile_rows=tile_rows,
        row_mask_bf16=tensor(images["row_mask_bf16"], BF16),
        row_mask_bf16_col=tensor(images["row_mask_bf16_col"], BF16),
        row_mask_fp32=tensor(images["row_mask_fp32"], FP32),
        history_select=tensor(images["history_select"], BF16),
        ple_onehots=tuple(tensor(host, BF16) for host in images["ple_onehots"]),
    )


def _full_accept(constants):
    accepted = FakeTensor([torch.full((1, 1, 1, 1), float(CHUNK_ROWS - 1)) for _ in range(TP)], FP32, TILE)
    return gdn_module.build_rows_selectors(accepted, constants)


# --------------------------------------------------------------------------- GDN and PLE state after a padded pass


@pytest.mark.parametrize("real", (32, 64, 96))
def test_gdn_padded_long_pass_commits_the_state_at_its_last_real_row(rows_fake, real: int) -> None:
    module = make_gdn_module(device_gdn_weights(gdn_oracle_weights()))
    torch.manual_seed(700 + real)
    hidden = torch.randn(1, LONG_CHUNK_ROWS, 2560).to(torch.bfloat16)
    pad_hidden = hidden.clone()
    pad_hidden[:, real:] = torch.randn(1, LONG_CHUNK_ROWS - real, 2560).to(torch.bfloat16) * 7  # junk pad rows
    state_chunks = seed_gdn_state(module, 43)
    state_padded = clone_gdn_state(module, state_chunks)

    # the reference: full 32-row chunks over the real rows
    chunk_constants = module.allocate_rows_constants(CHUNK_ROWS)
    chunk_rows = module.allocate_rows_state(chunk_constants)
    module.sync_rows_history_from_state(state_chunks, chunk_rows)
    outputs = []
    for tile in range(real // CHUNK_ROWS):
        rows = hidden[:, CHUNK_ROWS * tile : CHUNK_ROWS * (tile + 1)]
        result = module.forward_rows(hidden_sharded(rows), state_chunks, chunk_rows)
        outputs.append(cat_shards(result.hidden_rows, 3).clone())
        module.commit_rows(state_chunks, chunk_rows, _full_accept(chunk_constants))
        deallocate(result.final_state)
    reference = torch.cat(outputs, dim=2)

    # the padded 128-row pass, sharing the 32-row form's history (base=)
    short_constants = module.allocate_rows_constants(CHUNK_ROWS)
    short_state = module.allocate_rows_state(short_constants)
    module.sync_rows_history_from_state(state_padded, short_state)
    long_constants = module.allocate_rows_constants(LONG_CHUNK_ROWS)
    long_state = module.allocate_rows_state(long_constants, history=short_state.history)
    padding = fake_padding(real, LONG_CHUNK_ROWS)
    with pytest.raises(ValueError):
        module.forward_rows(hidden_sharded(pad_hidden[:, :32]), state_padded, short_state, padding=padding)
    result = module.forward_rows(hidden_sharded(pad_hidden), state_padded, long_state, padding=padding)
    module.commit_rows_padded(state_padded, long_state, result.final_state, padding)
    output = cat_shards(result.hidden_rows, 3)[:, :, :real]
    assert bits_equal(output, reference), (output.float() - reference.float()).abs().max().item()
    committed, expected = cat_shards(state_padded.recurrent, 1), cat_shards(state_chunks.recurrent, 1)
    assert torch.equal(committed, expected), (committed - expected).abs().max().item()
    history = cat_shards(long_state.history, 3)
    assert bits_equal(history, cat_shards(chunk_rows.history, 3))
    assert torch.count_nonzero(history[:, :, 3:].float()) == 0
    # a following 32-row chunk (the tail) continues from the same state
    torch.manual_seed(800 + real)
    tail = torch.randn(1, CHUNK_ROWS, 2560).to(torch.bfloat16)
    after_chunks = module.forward_rows(hidden_sharded(tail), state_chunks, chunk_rows)
    after_padded = module.forward_rows(hidden_sharded(tail), state_padded, short_state)
    assert bits_equal(cat_shards(after_padded.hidden_rows, 3), cat_shards(after_chunks.hidden_rows, 3))


@pytest.mark.parametrize("real", (32, 64, 96))
def test_ple_padded_commit_is_the_history_at_the_last_real_row(rows_fake, real: int) -> None:
    module = make_ple_module()
    torch.manual_seed(900 + real)
    residual = torch.randn(LONG_CHUNK_ROWS, 4, 2560).to(torch.bfloat16)
    tokens = tuple(int(v) for v in torch.randint(0, 200_000, (LONG_CHUNK_ROWS,)))
    constants = gdn_module.Qwen38TTNNGDNRowsConstants.allocate("mesh", module.mesh_contract, rows=CHUNK_ROWS)

    chunks_state = module.allocate_rows_state(CHUNK_ROWS)
    chunks_state.load_from_state(seed_ple_state(module))
    deltas = []
    for tile in range(real // CHUNK_ROWS):
        rows = slice(CHUNK_ROWS * tile, CHUNK_ROWS * (tile + 1))
        prepared = module.prepare_rows_input(tokens[rows], chunks_state)
        result = module.forward_prepared_rows(residual_rows(residual[rows]), prepared, chunks_state)
        deltas.append(cat_shards(result.residual_delta, 3))
        module.commit_rows(chunks_state, _full_accept(constants))
        module.commit_rows_host(chunks_state, prepared, CHUNK_ROWS - 1)

    short_state = module.allocate_rows_state(CHUNK_ROWS)
    short_state.load_from_state(seed_ple_state(module))
    long_state = module.allocate_rows_state(LONG_CHUNK_ROWS, history=short_state.history)
    prepared = module.prepare_rows_input(tokens, long_state)
    result = module.forward_prepared_rows(residual_rows(residual), prepared, long_state)
    padding = fake_padding(real, LONG_CHUNK_ROWS)
    module.commit_rows_padded(long_state, padding)
    delta = cat_shards(result.residual_delta, 3)[:, :real]
    assert bits_equal(delta, torch.cat(deltas, dim=1))
    assert bits_equal(cat_shards(long_state.history, 3), cat_shards(chunks_state.history, 3))
    assert prepared.contexts[real] == chunks_state.token_context
    with pytest.raises(ValueError, match="full"):
        module.commit_rows_padded(long_state, fake_padding(128, 2048))


# --------------------------------------------------------------------------- the row-group planner (W44)


RG_SIZES = streamed_module.ROW_GROUP_SIZES_DEFAULT[2]
RG_PRICES = streamed_module.planner_row_groups(RG_SIZES, True, tp=2)


def rg_plan_cost(passes, costs=COSTS, prices=RG_PRICES) -> float:
    """A plan's cost under the row-group schedule: its slab runs by their row groups, every other pass alone."""

    units = streamed_module.row_group_units(passes, tuple(prices))
    total = 0.0
    for unit in units:
        if len(unit) == 1:
            total += streamed_module.pass_cost(costs, passes[unit[0]].rows)
        else:
            total += len(unit) * streamed_module.row_group_slab_cost(prices, len(unit) * 2048)
    return total


def test_planner_row_groups_only_when_the_row_groups_run() -> None:
    assert RG_PRICES == {size: streamed_module.ROW_GROUP_SLAB_COSTS[2][size] for size in RG_SIZES}
    assert streamed_module.planner_row_groups(RG_SIZES, False, tp=2) is None  # not warmed: the per-pass schedule
    assert streamed_module.planner_row_groups((), True, tp=2) is None  # QWEN38_ROW_GROUPS=0
    assert streamed_module.planner_row_groups((8192,), True, tp=1) is None  # no TP1 table: TP1 plans as before
    traced = SimpleNamespace(bodies={"slab": object()})
    # Q4c: the captured slab bodies replay only passes that run alone; the row groups (and their prices) stay
    assert streamed_module.planner_row_groups(RG_SIZES, True, traced, tp=2) == RG_PRICES
    assert streamed_module.planner_row_groups(RG_SIZES, True, SimpleNamespace(bodies={}), tp=2) == RG_PRICES
    # a configured size without its own entry takes the nearest entries' cost
    prices = streamed_module.planner_row_groups((16384, 6144), True, tp=2)
    table = streamed_module.ROW_GROUP_SLAB_COSTS[2]
    assert prices[6144] == pytest.approx((table[4096] + table[8192]) / 2)
    assert streamed_module.row_group_slab_cost(table, 2 * 16384) == table[16384]


@pytest.mark.parametrize("slabs", range(0, 40))
def test_row_group_split_is_the_units_split(slabs: int) -> None:
    passes = [SimpleNamespace(kind="slab", rows=2048) for _ in range(slabs)]
    units = streamed_module.row_group_units(passes, RG_SIZES)
    assert [len(unit) for unit in units] == streamed_module.row_group_split(slabs, RG_SIZES)
    # a run's cost: its groups, the remainder slab alone
    split = streamed_module.row_group_split(slabs, RG_SIZES)
    expected = sum(
        COSTS[2048] if count == 1 else count * RG_PRICES[count * 2048] for count in split
    )
    assert streamed_module.slab_run_cost(slabs, COSTS, RG_PRICES) == pytest.approx(expected)


def test_row_group_layout_rule() -> None:
    long_rows = (2048, 512, 128)
    costs = {32: 0.1, 128: 0.3, 512: 0.45, 2048: 0.6}  # synthetic: the rule, not the measured costs
    prices = {4096: 0.5, 8192: 0.4, 16384: 0.4}
    # 15 full slabs leave a slab alone (8 + 4 + 2 + 1): a padded 16th completes a second 16384 group
    layout = streamed_module.cheapest_layout(15 * 2048 + 1248 + 31, long_rows, costs, row_groups=prices)
    assert (layout.longs, layout.padded, layout.shorts, layout.tail) == ((2048,) * 15, (2048, 1248), 0, 31)
    # without the row-group prices the same table prices the 16th slab alone (0.6) vs 2 x 512 + 128 + 3 x 32 (1.62):
    # still the slab, but the 15th full slab is priced alone too
    assert streamed_module.cheapest_layout(15 * 2048 + 1248 + 31, long_rows, costs).padded == (2048, 1248)
    # one 32-row chunk past 14 slabs: never a padded slab
    layout = streamed_module.cheapest_layout(14 * 2048 + 32, long_rows, costs, row_groups=prices)
    assert (layout.longs, layout.padded, layout.shorts) == ((2048,) * 14, None, 1)
    # 1536 rows past 2 slabs: a padded slab right after them extends the run (2 + 1: priced 0.5 x 2 + 0.6), where
    # 512 + a padded slab would price it alone after the 512-row pass (0.5 x 2 + 0.45 + 0.6)
    table = {32: 1.0, 512: 0.45, 2048: 0.6}
    layout = streamed_module.cheapest_layout(2 * 2048 + 1536, (2048, 512), table, row_groups=prices)
    assert (layout.longs, layout.padded) == ((2048, 2048), (2048, 1536))
    assert layout.cost == pytest.approx(streamed_module.slab_run_cost(3, table, prices)) == pytest.approx(1.6)
    # a 4096 group priced above the alternatives: no two full slabs in a run
    layout = streamed_module.cheapest_layout(2 * 2048, (2048, 512), table, row_groups={4096: 2.0})
    assert layout.longs[:2] != (2048, 2048)
    assert layout.cost < 4.0
    # no room for the padded slab: the cascade
    layout = streamed_module.cheapest_layout(15 * 2048 + 1248 + 31, long_rows, costs, row_groups=prices,
                                             room=15 * 2048 + 1280)
    assert layout.padded is None or layout.padded[0] < 2048


@pytest.mark.parametrize("count", (31999, 31991, 32759))
def test_serving_32k_prompts_are_two_16384_groups(count: int) -> None:
    """W43 / W44: the 32k prompts (32,000 / 31,992 / 32,760 tokens: count = tokens - 1) run as 16 slabs, the last
    padded, in two 16384-row groups, then the 32-row tail; no 512-row pass and no slab alone."""

    short, long, slabs = forms(2048, 512)
    passes = streamed_module.plan_passes(
        list(range(count)), 0, chunk_state=short, long_chunk_state=long, slab_state=slabs, pass_costs=COSTS,
        row_groups=RG_PRICES,
    )
    check_plan(passes, range(count), 0)
    assert [p.rows for p in passes] == [2048] * 16 + [32]
    assert [len(u) for u in streamed_module.row_group_units(passes, RG_SIZES)] == [8, 8, 1]


RG_COUNTS = COUNTS + (12000, 14999, 16383, 16415, 20000, 29999, 30751, 30783, 31999, 65535, 131062, 249990)


@pytest.mark.parametrize("start", STARTS)
@pytest.mark.parametrize("count", RG_COUNTS)
def test_row_group_plans_tile_the_prompt_and_never_cost_more(start: int, count: int) -> None:
    """Under the row-group prices the plan keeps every invariant, and it is never costlier (by the row-group cost of
    the plan as it runs) than the row-group-blind plan of the same table or the chunked driver's plan."""

    short, long, slabs = forms(2048, 512)
    tokens = list(range(10, 10 + count))
    kw = dict(chunk_state=short, long_chunk_state=long, slab_state=slabs)
    passes = streamed_module.plan_passes(tokens, start, pass_costs=COSTS, row_groups=RG_PRICES, **kw)
    check_plan(passes, tokens, start)
    blind = streamed_module.plan_passes(tokens, start, pass_costs=COSTS, **kw)
    old = streamed_module.plan_passes(tokens, start, **kw)
    tie = streamed_module.PASS_COST_TIE_SECONDS
    assert rg_plan_cost(passes) <= rg_plan_cost(blind) + tie
    assert rg_plan_cost(passes) <= rg_plan_cost(old) + tie
    lead = driver_module.lead_in_rows(start, count) if count else 0
    assert shape(passes[: lead // CHUNK_ROWS]) == [("short", 32, 32)] * (lead // CHUNK_ROWS)
    # with room for only the prompt rounded up to 32, no pass overhangs it
    end = start + -(-count // CHUNK_ROWS) * CHUNK_ROWS
    tight = streamed_module.plan_passes(tokens, start, pass_costs=COSTS, row_groups=RG_PRICES, context_end=end, **kw)
    check_plan(tight, tokens, start, end)
