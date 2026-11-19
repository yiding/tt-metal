# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Identical requests after ``reset()`` give identical results on the hybrid chain (TP1 / TP2), eager and traced.

The decode-trace bench's ``repeat`` phase in process: per second-turn length, three two-turn conversations after
``session.reset()`` -- 37 document tokens and one generated token, then the second turn extending the device-held prefix
from that unaligned position (300 tokens: the chunk driver's 32 / 128-row chunks; 4096: the streamed prefill's slabs,
tracked / untracked alternating on the traced chain) -- whose tokens and full logits of the second prompt's last token
must be bitwise the first run's.  2026-11-19: they were not (a 128-row chunk or slab from P % 128 != 0 wrote its
compressed QSA index rows into the wrong cache tile, so the second turn read the previous request's blocks);
``test_ttnn_prefill_slab_no_device.py::test_slabs_and_long_chunks_start_on_a_compressed_index_tile`` pins the plan.

Run under the hardware lock with the bench's environment (``QWEN38_TP``, the mesh descriptor, ``TT_METAL_CACHE``),
once per chain (``QWEN38_HYBRID_DECODE=eager`` for the eager chain; unset for the traced one)::

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=2 \\
        pytest models/demos/blackhole/qwen38_flash_next/tests/test_second_turn_repeat_device.py

``QWEN38_REPEAT_LENGTHS`` (space separated) overrides the second-turn lengths.
"""

from __future__ import annotations

import json
import os

import pytest

device_test = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 with the mesh held",
)


@device_test
def test_second_turns_after_reset_are_identical(tmp_path) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_decode_trace_bench as bench

    lengths = os.environ.get("QWEN38_REPEAT_LENGTHS", "300 4096").split()
    argv = ["device", "--out", str(tmp_path), "--phases", "repeat", "--repeat-runs", "3", "--repeat-lengths", *lengths]
    try:
        bench.main(argv)
    finally:
        report = json.loads((tmp_path / "bench.json").read_text()) if (tmp_path / "bench.json").exists() else {}
    repeat = report.get("repeat")
    assert repeat is not None, "the repeat phase did not report"
    assert repeat["identical"], repeat["differences"]
    assert all(entry["prefix_reused"] == 37 for entry in repeat["entries"])
