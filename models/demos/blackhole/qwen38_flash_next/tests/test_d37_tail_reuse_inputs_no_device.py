# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 item 7a without a device: the split tail reads the head's position inputs from the split's prologue slot.

The slot's landing walks the RoPE inputs and the QSA verify inputs (nested chunk inputs, tuples of block indices,
views of one buffer, references to constants and the position scalar) and copies each owned buffer once; the tail
reads the slot only after a head landed in it; the switch is registered bitwise and default on, and turns the slot off.
The device's bitwise evidence is the split pass gates (default vs main, and the switch off vs main).
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches, registry
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import Qwen38TTNNQSAChunkInputs, Qwen38TTNNQSAVerifyInputs

_ids = itertools.count(1)
_addresses = itertools.count(0x1000, 0x100)


class FakeTensor:
    def __init__(self, shape=(1, 1, 1, 32), dtype="uint32", layout="rm", address=None):
        self.tensor_id = next(_ids)
        self.shape = self.padded_shape = tuple(shape)
        self.dtype, self.layout = dtype, layout
        self._address = next(_addresses) if address is None else address
        self.deallocated = False

    def device(self):
        return "mesh"

    def buffer_address(self):
        return self._address

    def view(self, shape):
        return FakeTensor(shape, self.dtype, self.layout, address=self._address)


def _inputs(constant, position, *, rows=4):
    read_row = FakeTensor((1, 1, 1, 32))
    chunk = Qwen38TTNNQSAChunkInputs(
        rows=rows,
        kv_block_start=FakeTensor((1, 1, 1, 1)),
        block_index_i32=(FakeTensor((1,), "int32"), FakeTensor((1,), "int32")),
        indexer_neg_mask=FakeTensor((1, 1, rows, 64), "bf16"),
        row_keep_bits=FakeTensor((1, 1, rows, 2080)),
        row_fill=FakeTensor((1, 1, rows, 2080)),
        compressed_tile_i32=FakeTensor((1, 1), "int32"),
        score_arange_row=constant,  # a constant the derivation passes through
    )
    qsa = Qwen38TTNNQSAVerifyInputs(
        chunk=chunk,
        kv_block_start_next=FakeTensor((1, 1, 1, 1)),
        kv_read_indices=read_row.view((1, 1, 32)),  # a view of kv_read_row
        kv_read_row=read_row,
        stage_keep=FakeTensor((1, 1, 32, 32), "bf16", "tile"),
        stage_a_select=FakeTensor((1, 1, 32, 32), "bf16", "tile"),
        stage_b_select=FakeTensor((1, 1, 32, 32), "bf16", "tile"),
        pool_select=FakeTensor((1, 1, 32, 32), "bf16", "tile"),
        position=position,
        rows_u32=constant,
        rows=rows,
    )
    rope = Qwen38TTNNRoPEInputs(None, *(FakeTensor((1, 1, 32, 64), "bf16", "tile") for _ in range(4)))
    return rope, qsa


@pytest.fixture
def copies(monkeypatch):
    log: list[tuple[Any, Any]] = []

    def copy(source, target):
        log.append((source, target))
        return target

    monkeypatch.setattr(mtp_v2.ttnn, "copy", copy)
    return log


def test_no_device_land_copies_each_owned_buffer_once(copies):
    constant, position = FakeTensor(), FakeTensor((1, 1, 1, 1))
    slot = mtp_v2.Qwen38TTNNSplitPrologueSlot()
    slot.rope, slot.qsa_verify = _inputs(constant, position)
    assert slot.ready and slot.inputs() is None  # no head landed yet: the tail derives its own
    rope, qsa = _inputs(constant, position)
    slot.land(rope, qsa)
    targets = [target for _, target in copies]
    addresses = [target.buffer_address() for target in targets]
    assert len(addresses) == len(set(addresses)), "a buffer written twice"
    # 4 RoPE rows; chunk: kv_block_start, 2 block indices, mask, keep bits, fill, compressed tile; the verify fields:
    # kv_block_start_next, kv_read_indices (its view kv_read_row is skipped), 4 selects
    assert len(copies) == 4 + 7 + 6
    assert constant not in targets and position not in targets
    held = {leaf.buffer_address() for _, leaf in mtp_v2._prologue_leaves(slot.qsa_verify, "q") if hasattr(leaf, "buffer_address")}
    held |= {leaf.buffer_address() for _, leaf in mtp_v2._prologue_leaves(slot.rope, "r") if hasattr(leaf, "buffer_address")}
    assert set(addresses) == held - {constant.buffer_address()}
    for source, target in copies:  # each copy pairs the same field of the fresh and the slot's inputs
        assert (source.shape, source.dtype, source.layout) == (target.shape, target.dtype, target.layout)
    assert slot.inputs() == (slot.rope, slot.qsa_verify)


def test_no_device_land_refuses_a_different_form(copies):
    constant, position = FakeTensor(), FakeTensor((1, 1, 1, 1))
    slot = mtp_v2.Qwen38TTNNSplitPrologueSlot()
    slot.rope, slot.qsa_verify = _inputs(constant, position, rows=4)
    with pytest.raises(RuntimeError, match="rows"):
        slot.land(*_inputs(constant, position, rows=2))
    rope, qsa = _inputs(constant, position)
    qsa = dataclasses.replace(qsa, stage_keep=FakeTensor((1, 1, 32, 32), "fp32", "tile"))
    with pytest.raises(RuntimeError, match="stage_keep"):
        slot.land(rope, qsa)
    assert slot.inputs() is None


def test_no_device_tail_reads_the_slot_only_after_a_head(copies, monkeypatch):
    constant, position = FakeTensor(), FakeTensor((1, 1, 1, 1))
    derived = []

    def prologue(model, verify, state, *, catch_up):
        derived.append(catch_up)
        rope, qsa = _inputs(constant, position)
        return ("selectors" if catch_up else None), rope, qsa

    monkeypatch.setattr(mtp_v2, "_split_prologue", prologue)
    monkeypatch.setattr(mtp_v2.gdn_module, "build_rows_selectors", lambda *args: "selectors")
    slot = mtp_v2.Qwen38TTNNSplitPrologueSlot()
    verify = type("V", (), {})()
    verify.split = type("S", (), {"prologue_slot": slot})()
    verify.accepted = verify.rows_constants = None
    # no slot filled: the tail derives (owned)
    selectors, rope, qsa, owned = mtp_v2._tail_prologue(None, verify, None, catch_up=False)
    assert owned and selectors is None and derived == [False]
    assert mtp_v2.fill_prologue_slot(None, verify, None) and slot.ready
    assert mtp_v2.fill_prologue_slot(None, verify, None) and len(derived) == 2  # idempotent
    # filled but no head landed: still derives
    assert mtp_v2._tail_prologue(None, verify, None, catch_up=False)[3] is True
    mtp_v2._land_head_prologue(verify, *_inputs(constant, position))
    selectors, rope, qsa, owned = mtp_v2._tail_prologue(None, verify, None, catch_up=True)
    assert not owned and (rope, qsa) == (slot.rope, slot.qsa_verify) and selectors == "selectors"
    assert len(derived) == 3  # the catch-up selectors are the tail's own; the slot replaced the derivation
    # a split without a slot (the switch off) and a fake split without the field derive as before
    verify.split = type("S", (), {"prologue_slot": None})()
    assert mtp_v2._tail_prologue(None, verify, None, catch_up=False)[3] is True
    verify.split = object()
    assert mtp_v2._tail_prologue(None, verify, None, catch_up=False)[3] is True
    assert not mtp_v2.fill_prologue_slot(None, verify, None)


def test_no_device_switch_is_registered_bitwise_default_on():
    name = drafter_switches.MTP_TAIL_REUSE_INPUTS
    assert name == "mtp_tail_reuse_inputs"
    assert registry.kernel(name).tolerance == registry.BITWISE
    for tp in ("1", "2", "4"):
        assert mtp_v2.tail_reuse_inputs_enabled({"QWEN38_TP": tp})
        assert not mtp_v2.tail_reuse_inputs_enabled({"QWEN38_TP": tp, "QWEN38_FUSED_OFF": name})
        assert not mtp_v2.tail_reuse_inputs_enabled({"QWEN38_TP": tp, "QWEN38_FUSED_OFF": "all"})
    assert mtp_v2.Qwen38TTNNVerifySplit.__dataclass_fields__["prologue_slot"].default is None
