# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""HT2 without a device: the split verify head's greedy ids from its candidate rows.

The switch (``mtp_head_greedy_from_rows``) is a registered bitwise kernel, default on where admitted and off through
``QWEN38_FUSED_OFF``; a split resolves it only on canonical candidate rows (``fused_candidates``). The kernel's host
model is D37's ``greedy_from_row_reference`` (proven against the rows greedy chain's model in
``test_d37_greedy_from_row_no_device``) over every row of a 1..32-row block, the sentinel past the rows.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail, registry

NAME = greedy_tail.HEAD_GREEDY_FROM_ROWS


def test_no_device_switch_is_registered_bitwise_default_on() -> None:
    assert NAME == "mtp_head_greedy_from_rows"
    assert registry.kernel(NAME).tolerance == registry.BITWISE
    assert NAME in registry.DEFAULT_ON
    for tp in ("1", "2", "4"):
        assert registry.enabled(NAME, {"QWEN38_TP": tp})
        assert not registry.enabled(NAME, {"QWEN38_TP": tp, "QWEN38_FUSED_OFF": NAME})
        assert not registry.enabled(NAME, {"QWEN38_TP": tp, "QWEN38_FUSED_OFF": "all"})


def test_no_device_split_resolution() -> None:
    on = {"QWEN38_TP": "2"}
    off = {"QWEN38_TP": "2", "QWEN38_FUSED_OFF": NAME}
    assert mtp_v2.head_greedy_from_rows_resolved(fused_candidates=True, environ=on) is True
    assert mtp_v2.head_greedy_from_rows_resolved(fused_candidates=True, environ=off) is False
    # ttnn.topk's rows are not canonical inside a tie group: the chain stays
    assert mtp_v2.head_greedy_from_rows_resolved(fused_candidates=False, environ=on) is False
    field = mtp_v2.Qwen38TTNNVerifySplit.__dataclass_fields__["head_greedy_from_rows"]
    assert field.default is False


def test_no_device_split_head_rows_needs_the_switch() -> None:
    with pytest.raises(ValueError, match="head_greedy_from_rows"):
        mtp_v2.split_head_rows(None, None, rows=5, split=SimpleNamespace(head_greedy_from_rows=False), into=None)


def test_no_device_kernel_source_and_logit_buffers() -> None:
    assert Path(greedy_tail.KERNELS["rows_greedy"]).name == "rows_greedy.cpp"
    assert Path(greedy_tail.KERNELS["rows_greedy"]).exists()

    class _Chunks(greedy_tail.LogitChunks):
        def __init__(self, tensors):  # no device: the chunks' tensors only
            self.tensors = tuple(tensors)

    whole = object()
    assert mtp_v2.logit_buffers(SimpleNamespace(tensor=whole)) == (whole,)
    parts = (object(), object(), object())
    assert mtp_v2.logit_buffers(SimpleNamespace(tensor=_Chunks(parts))) == parts


def test_no_device_verify_chain_warm_only_when_the_head_skips_it() -> None:
    # the warm compiles the fused verify's rows greedy chain only when the split head no longer runs it
    assert mtp_v2.warm_verify_chain_programs(None, SimpleNamespace(split=None)) is False
    split = SimpleNamespace(head_greedy_from_rows=False)
    assert mtp_v2.warm_verify_chain_programs(None, SimpleNamespace(split=split)) is False
