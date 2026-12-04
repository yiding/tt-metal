# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D12: the profile tools' routed wrappers (``RoutedByRows``, ``lanes_timeline._TimedRouted``) count the distinct experts
outside the cut (at ``summary``), so the timed cut only pays a copy of the indices."""

import torch

from models.demos.blackhole.qwen38_flash_next.tools.m4.lanes_timeline import _TimedRouted
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_tp2_profile import RoutedByRows


class _Counters:
    def reset(self):
        pass


def _inner(layer, hidden, indices, scores, out=None):
    return hidden


_inner.counters = _Counters()


def _check(wrapper):
    buffer = torch.tensor([[1, 2, 3], [3, 4, 5]], dtype=torch.int16)
    wrapper(32, torch.zeros(2, 4), buffer, None)
    assert wrapper.table[2][2] == 0 and len(wrapper.pending) == 1  # not counted inside the call
    buffer.fill_(7)  # the cut's readback buffer is reused: the wrapper must have copied it
    wrapper(33, torch.zeros(2, 4), buffer, None)
    wrapper(34, torch.zeros(1, 4), buffer[:1], None)
    summary = wrapper.summary(1000)
    assert summary["2"]["calls"] == 2 and summary["2"]["distinct_experts_per_call"] == (5 + 1) / 2
    assert summary["1"]["calls"] == 1 and summary["1"]["distinct_experts_per_call"] == 1
    assert not wrapper.pending
    wrapper.clear()
    assert wrapper.table == {} and wrapper.pending == []


def test_routed_by_rows_counts_at_summary():
    _check(RoutedByRows(_inner))


def test_lanes_timed_routed_counts_at_summary():
    wrapper = _TimedRouted(_inner, RoutedByRows)
    _check(wrapper)
    assert set(wrapper.counters.per_layer_ns) == {32, 33, 34}


def test_routed_by_rows_packed_defers_its_record(monkeypatch):
    """D43: with the replayer's ``defer``, the packed call's record (the ids copy) is queued, not run in the cut; the
    queued record copies the ids as they are when it runs (the replayer flushes it before the buffer is read again)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid
    from models.demos.blackhole.qwen38_flash_next.ttnn import moe as tool

    monkeypatch.setattr(hybrid, "packed_host_routed", lambda inner, layer, bits, rows, out, during=None: out)
    queued = []
    wrapper = RoutedByRows(_inner, defer=lambda work: queued.append(work) or True)
    width = tool.HIDDEN_SIZE + 2 * tool.TOP_K
    bits = torch.zeros((2, width), dtype=torch.int16)
    bits[:, tool.HIDDEN_SIZE + tool.TOP_K :] = torch.arange(2 * tool.TOP_K, dtype=torch.int16).reshape(2, -1)
    wrapper.packed(40, bits, 2, torch.empty(2, 4))
    assert len(queued) == 1 and not wrapper.pending
    queued.pop()()
    assert len(wrapper.pending) == 1
    assert wrapper.summary(1000)["2"]["distinct_experts_per_call"] == 2 * tool.TOP_K
    inline = RoutedByRows(_inner, defer=lambda work: False)  # QWEN38_HOST_CUT_DEFER=0: the record runs in the call
    inline.packed(40, bits, 2, torch.empty(2, 4))
    assert len(inline.pending) == 1
