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
