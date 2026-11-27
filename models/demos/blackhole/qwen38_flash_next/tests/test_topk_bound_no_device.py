# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The position-bounded block top-k (``qsa.TOPK_BOUND``, M4 W3) without a device.

The bound's exactness rests on two facts: (a) per form, the bound covers every block a row of the call can keep
(``topk_bound_value`` of the call's largest position: at least that row's complete blocks and BLOCK_TOPK, at most
the row), so every valid column is searched and only masked columns are dropped; (b) the op's slot order over the
kept slots does not depend on the search length, ties included. (b) is a property of ``topk_large_indices``, checked
on the device by ``test_topk_bound_device.py`` (the W2 check, ``tools/m4/topk_bound_check.py``, over every form).
Here: (a) on the emulated inputs of every form (decode, 32 / 128-row chunks, slab score blocks, verify rows,
lanes, lane verify rows), selection parity through a tie-preserving top-k model on each form's real masks, the
device derivations against their emulation on the integer fake, and that every allocation-sized top-k in the
QSA layer passes its bound (and none does with ``QWEN38_TOPK_BOUND=0``).
"""

from __future__ import annotations

import ast
import inspect
import os
import textwrap

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    ROW_MAJOR,
    U32,
    VERIFY_BLOCKS,
    qsa_verify_constants,
    replicated,
    u32_scalar,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import BLOCK_TOPK, COMPRESS_RATIO, topk_bound_value

def _value(tensor) -> int:
    values = {int(shard.reshape(-1)[0]) for shard in tensor.torch_shards()}
    assert len(values) == 1, values
    return values.pop()


def _complete(position: int) -> int:
    return (position + 1) // COMPRESS_RATIO


def _stable_topk(row: torch.Tensor, k: int, bound: int | None) -> torch.Tensor:
    """A top-k model that keeps the op's contract: descending score, ties in a fixed order (the column index), the
    first ``bound`` columns only."""

    scores = row.float().clone()
    if bound is not None:
        scores[bound:] = -torch.inf
    order = sorted(range(scores.numel()), key=lambda column: (-float(scores[column]), column))
    return torch.tensor(order[:k])


def _assert_bound_covers(bound: int, positions: list[int], blocks: int, label) -> None:
    assert BLOCK_TOPK <= bound <= blocks, (label, bound)
    for position in positions:
        assert min(_complete(position), blocks) <= bound, (label, position, bound)


# --- (a) the bound of every form covers each of its rows ------------------------------------------------------------

BLOCKS_CASES = (512, 2048, 8192, 65536)


@pytest.mark.parametrize("blocks", BLOCKS_CASES)
def test_bound_value_is_the_last_rows_complete_blocks_clamped(blocks: int) -> None:
    context = blocks * COMPRESS_RATIO
    for position in (0, 3, 4, 2046, 2047, 2048, 2051, context // 2, context - 1):
        if position >= context:
            continue
        assert topk_bound_value(position, blocks) == min(max(_complete(position), BLOCK_TOPK), blocks)
    # rows past the allocation (pad rows at its end) clamp to the row
    assert topk_bound_value(context + 100, blocks) == blocks


@pytest.mark.parametrize("blocks", (2048, 8192))
def test_emulated_inputs_carry_a_bound_that_covers_every_row(blocks: int) -> None:
    context = blocks * COMPRESS_RATIO
    for position in (0, 5, 2047, 2048, 4093, context - 1):
        one = qsa_module.emulate_qsa_position_inputs(position, allocated_compressed_blocks=blocks)
        bound = int(one["topk_valid_length"].reshape(-1)[0])
        assert bound == topk_bound_value(position, blocks)
        _assert_bound_covers(bound, [position], blocks, ("decode", position))
    for rows in (32, 128):
        for position in (0, 2016, 2048, context - rows):
            chunk = qsa_module.emulate_qsa_chunk_inputs(position, allocated_compressed_blocks=blocks, rows=rows)
            bound = int(chunk["topk_valid_length"].reshape(-1)[0])
            assert bound == topk_bound_value(position + rows - 1, blocks)
            _assert_bound_covers(bound, [position + j for j in range(rows)], blocks, ("chunk", rows, position))
    slab = qsa_module.SLAB_SCORE_BLOCK_ROWS * 4
    for position in (0, 2048, context - slab):
        chunk = qsa_module.emulate_qsa_chunk_inputs(position, allocated_compressed_blocks=blocks, rows=slab)
        assert "topk_valid_length" not in chunk and len(chunk["topk_valid_lengths"]) == 4
        for index, tensor in enumerate(chunk["topk_valid_lengths"]):
            start = index * qsa_module.SLAB_SCORE_BLOCK_ROWS
            rows = [position + start + j for j in range(qsa_module.SLAB_SCORE_BLOCK_ROWS)]
            bound = int(tensor.reshape(-1)[0])
            assert bound == topk_bound_value(rows[-1], blocks)
            _assert_bound_covers(bound, rows, blocks, ("slab", position, index))
    for rows in (1, 5):
        for position in (0, 2047, 2048, context - 1):
            verify = qsa_module.emulate_qsa_verify_inputs(position, rows=rows, allocated_compressed_blocks=blocks)
            bound = int(verify["chunk"]["topk_valid_length"].reshape(-1)[0])
            # every template row: rows past R repeat row R - 1
            positions = [position + min(j, rows - 1) for j in range(32)]
            assert bound == topk_bound_value(max(positions), blocks)
            _assert_bound_covers(bound, positions, blocks, ("verify", rows, position))


def test_emulated_lane_inputs_take_the_largest_lane() -> None:
    blocks = 512
    lanes = 4
    for values in ([3, 7, 2047, 31], [2047, 0, 0, 1], [100, 1500, 3, 9]):
        positions = values + [values[0]] * (32 - lanes)
        emulated = qsa_module.emulate_qsa_lane_inputs(positions, allocated_compressed_blocks=blocks, lanes=lanes)
        bound = int(emulated["topk_valid_length"].reshape(-1)[0])
        assert bound == topk_bound_value(max(values), blocks)
        _assert_bound_covers(bound, positions, blocks, ("lanes", values))


# --- selection parity through the forms' own masks ------------------------------------------------------------------


def _masked_rows(mask: torch.Tensor, levels: int, seed: int) -> torch.Tensor:
    """Tie-heavy ReLU-like scores (``levels`` distinct values) where the mask is 0, the mask value elsewhere."""

    generator = torch.Generator().manual_seed(seed)
    scores = (torch.randint(0, levels, mask.shape, generator=generator).float() / levels * 4.0).to(torch.bfloat16)
    return torch.where(mask == 0, scores, mask)


@pytest.mark.parametrize("levels", (1, 2, 8, 64))
def test_bounded_selection_keeps_the_kept_slots_of_every_form(levels: int) -> None:
    blocks = 2048
    forms = []
    for position in (2, 2047, 2051, 3000):
        one = qsa_module.emulate_qsa_position_inputs(position, allocated_compressed_blocks=blocks)
        forms.append(("decode", one["indexer_neg_mask"], one["topk_valid_length"], [position]))
    for position in (0, 2048):
        chunk = qsa_module.emulate_qsa_chunk_inputs(position, allocated_compressed_blocks=blocks)
        forms.append(("chunk", chunk["indexer_neg_mask"], chunk["topk_valid_length"], [position + j for j in range(32)]))
    for position in (2044, 4000):
        verify = qsa_module.emulate_qsa_verify_inputs(position, rows=5, allocated_compressed_blocks=blocks)["chunk"]
        rows = [position + min(j, 4) for j in range(32)]
        forms.append(("verify", verify["indexer_neg_mask"], verify["topk_valid_length"], rows))
    lane_values = [3000, 40, 2047, 600] + [3000] * 28
    lanes = qsa_module.emulate_qsa_lane_inputs(lane_values, allocated_compressed_blocks=blocks, lanes=4)
    forms.append(("lanes", lanes["indexer_neg_mask"], lanes["topk_valid_length"], lane_values))
    for form_index, (name, mask, bound_tensor, positions) in enumerate(forms):
        bound = int(bound_tensor.reshape(-1)[0])
        scores = _masked_rows(mask, levels, seed=levels * 101 + form_index)
        for row, position in enumerate(positions):
            keep = min(_complete(position), BLOCK_TOPK)
            whole = _stable_topk(scores[0, 0, row], BLOCK_TOPK, None)
            bounded = _stable_topk(scores[0, 0, row], BLOCK_TOPK, bound)
            assert bool((whole[:keep] < _complete(position)).all()), (name, row)
            assert torch.equal(bounded[:keep], whole[:keep]), (name, position, row, bound)
    # a bound one short of the largest row's complete blocks would drop a kept block (the check has teeth)
    one = qsa_module.emulate_qsa_position_inputs(3999, allocated_compressed_blocks=blocks)
    scores = _masked_rows(one["indexer_neg_mask"], 64, seed=5)
    scores[0, 0, 0, _complete(3999) - 1] = 100.0
    keep = min(_complete(3999), BLOCK_TOPK)
    assert not torch.equal(
        _stable_topk(scores[0, 0, 0], BLOCK_TOPK, _complete(3999) - 1)[:keep],
        _stable_topk(scores[0, 0, 0], BLOCK_TOPK, None)[:keep],
    )


# --- the device derivations against their emulation (the exact integer fake) ---------------------------------------


@pytest.mark.parametrize("position", (0, 3, 2043, 2044, 2047))
def test_derived_bounds_are_the_emulation(verify_fake, position: int) -> None:
    position_constants, chunk_constants, verify_constants = qsa_verify_constants(5)
    blocks = VERIFY_BLOCKS
    one = qsa_module.derive_qsa_position_inputs(u32_scalar(position), position_constants)
    assert _value(one.topk_valid_length) == topk_bound_value(position, blocks)
    assert one.topk_valid_length.dtype is U32 and tuple(one.topk_valid_length.shape) == (1, 1, 1, 1)
    verify = qsa_module.derive_qsa_verify_inputs(u32_scalar(position), position_constants, verify_constants)
    expected = qsa_module.emulate_qsa_verify_inputs(position, rows=5, allocated_compressed_blocks=blocks)
    assert _value(verify.chunk.topk_valid_length) == int(expected["chunk"]["topk_valid_length"].reshape(-1)[0])
    if position % 32 == 0:
        chunk = qsa_module.derive_qsa_chunk_inputs(u32_scalar(position), position_constants, chunk_constants)
        assert _value(chunk.topk_valid_length) == topk_bound_value(position + 31, blocks)
    lanes = [position // (u + 1) for u in range(32)]
    lanes[9] = position
    row = replicated(torch.tensor(lanes, dtype=torch.int64).reshape(1, 1, 1, 32), U32, ROW_MAJOR)
    assert _value(qsa_module.topk_search_bound_row(row, blocks=blocks)) == topk_bound_value(position, blocks)
    assert _value(qsa_module.topk_search_bound_row(row, blocks=blocks, rows=5)) == topk_bound_value(
        position + 4, blocks
    )


# --- wiring: every allocation-sized top-k passes its bound ---------------------------------------------------------


def _topk_calls(function) -> list[ast.Call]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "topk_large_indices"
    ]


BOUNDED_SITES = {
    "_materialize_row_fused": "position.topk_valid_length",
    "_materialize_row_generic": "position.topk_valid_length",
    "_materialize_rows_chunk": "chunk.topk_valid_length",
    "_materialize_rows_lanes": "lanes.topk_valid_length",
    "_sparse_indices_slab": "bound",
}


def test_every_allocation_sized_topk_passes_its_bound() -> None:
    sites = {}
    for name, member in inspect.getmembers(qsa_module.Qwen38TTNNQSA, inspect.isfunction):
        calls = _topk_calls(member)
        if calls:
            sites[name] = calls
    # the host-sized eager selection bounds itself with the host count (valid_length=complete_blocks)
    assert set(sites) == set(BOUNDED_SITES) | {"_score_complete_blocks"}
    (host_call,) = sites.pop("_score_complete_blocks")
    assert [k.arg for k in host_call.keywords] == ["k", "valid_length"]
    # the fused row's lanes form (qsa.LANES_AS_DECODE) searches each lane row with the lane's own bound
    fused_calls = sites.pop("_materialize_row_fused")
    spreads = sorted(ast.unparse(k.value) for call in fused_calls for k in call.keywords if k.arg is None)
    assert len(fused_calls) == 2 and spreads == [
        "_topk_bound(position.topk_valid_length)",
        "_topk_bound(position.topk_valid_lengths[lane])",
    ], spreads
    for name, calls in sites.items():
        (call,) = calls
        spreads = [ast.unparse(k.value) for k in call.keywords if k.arg is None]
        # the slab's score blocks also spread the segmented-body switch (T12, QWEN38_TOPK_FUSED_LONG_ROWS)
        extra = ["_topk_long_rows()"] if name == "_sparse_indices_slab" else []
        assert spreads == [f"_topk_bound({BOUNDED_SITES[name]})", *extra], (name, spreads)


@pytest.mark.parametrize(
    "value,expected", [(None, True), ("1", True), ("", True), ("yes", True), ("0", False)], ids=lambda v: repr(v)
)
def test_the_fused_long_rows_switch_is_on_unless_zero(value, expected) -> None:
    # default on (T12 flip); QWEN38_TOPK_FUSED_LONG_ROWS=0 turns it off
    assert qsa_module._fused_long_rows_from_env(value) is expected


def test_the_fused_long_rows_switch_is_on_by_default(monkeypatch) -> None:
    monkeypatch.delenv("QWEN38_TOPK_FUSED_LONG_ROWS", raising=False)
    assert qsa_module._fused_long_rows_from_env(os.environ.get("QWEN38_TOPK_FUSED_LONG_ROWS")) is True


def test_the_fused_long_rows_switch_states(monkeypatch) -> None:
    # off: the slab call carries no new keyword, so it is the pre-T12 call (Classic past 32 chunks, bitwise old main)
    monkeypatch.setattr(qsa_module, "TOPK_FUSED_LONG_ROWS", False)
    assert qsa_module._topk_long_rows() == {}
    monkeypatch.setattr(qsa_module, "TOPK_FUSED_LONG_ROWS", True)
    assert qsa_module._topk_long_rows() == {"fused_long_rows": True}


def test_the_off_switch_searches_the_whole_row(monkeypatch) -> None:
    bound = object()
    assert qsa_module._topk_bound(bound) == {"valid_length_tensor": bound}
    assert qsa_module._topk_bound(None) == {}
    monkeypatch.setattr(qsa_module, "TOPK_BOUND", False)
    assert qsa_module._topk_bound(bound) == {}


def test_the_fake_op_refuses_a_bound_that_cuts_an_unmasked_column() -> None:
    """The torch fake of ``topk_large_indices`` checks the device bound instead of applying it (``torch.topk`` is not
    stable on ties, the device's slot order does not depend on the search length): a bound that only drops masked
    columns gives the whole-row selection; one that drops an unmasked column, or lies outside ``[k, width]``, fails."""

    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import FP32, _topk_large_indices

    blocks, complete = 2048, 700
    row = torch.full((1, 1, 1, blocks), qsa_module.INDEXER_MASK_VALUE)
    row[..., :complete] = torch.arange(complete, dtype=torch.float32) % 7  # valid scores with ties
    scores = replicated(row, FP32)
    whole = _topk_large_indices(scores, k=BLOCK_TOPK).torch_shards()[0]
    bounded = _topk_large_indices(scores, k=BLOCK_TOPK, valid_length_tensor=u32_scalar(complete)).torch_shards()[0]
    assert torch.equal(whole, bounded)
    for bad in (complete - 1, BLOCK_TOPK - 1, blocks + 1):
        with pytest.raises(AssertionError):
            _topk_large_indices(scores, k=BLOCK_TOPK, valid_length_tensor=u32_scalar(bad))
