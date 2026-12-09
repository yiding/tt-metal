# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""dg11 (no device): the batch GDN commit's wiring and the history select it mirrors, and the rows_scan lanes launch's
early q push. The device tests are tests/test_gdn_commit_lanes_device.py and tests/test_gdn_rows_shared_device.py."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch, mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as module

KERNELS = Path(module.__file__).parent / "kernels"


def _window_select(history: torch.Tensor, qkv: torch.Tensor, accepted: float, rows: int) -> torch.Tensor:
    """commit_lanes.cpp's history item in torch: rows 0..2 <- window rows a + 1 .. (history rows 0..2, then qkv), the
    rest zero; nothing selected unless the accept count is an integer 0 .. rows - 1."""

    out = torch.zeros_like(history)
    slot = 0 if accepted <= 0 else int(accepted)
    if accepted >= 0 and slot < rows and float(slot) == accepted:
        for r in range(3):
            m = slot + 1 + r
            out[r] = history[m] if m < 3 else qkv[m - 3]
    return out


@pytest.mark.parametrize("rows", [1, 2, 5])
def test_commit_lanes_history_is_the_select_matmul(rows):
    """The kernel's row moves equal gdn.py's exact 0/1 select (``history_select_stack`` row ``accepted``, applied to
    the ``[history | qkv]`` window) for every accept count, and select nothing out of range."""

    generator = torch.Generator().manual_seed(77 + rows)
    width = 64
    history = torch.zeros(32, width)
    history[:3] = torch.randn(3, width, generator=generator)
    qkv = torch.zeros(32, width)
    qkv[:rows] = torch.randn(rows, width, generator=generator)
    window = torch.cat([history, qkv], dim=0)
    stack = gdn_module.rows_window_select_tiles(rows)["history_select_stack"]
    for accepted in range(rows):
        select = stack[accepted].reshape(32, -1)
        assert torch.equal(_window_select(history, qkv, float(accepted), rows), select @ window)
    for accepted in (float(rows), -1.0, 0.5, rows - 0.5):
        assert torch.count_nonzero(_window_select(history, qkv, accepted, rows)) == 0


def test_commit_lanes_kernel_and_builder_agree():
    text = (KERNELS / "commit_lanes.cpp").read_text()
    for name in ("lanes", "value_heads"):
        assert f'get_named_compile_time_arg_val("{name}")' in text
    source = inspect.getsource(module.run_commit_lanes)
    assert 'named={"value_heads": HEADS, "lanes": lanes}' in source  # lanes in the program hash (args sized by it)
    assert module.COMMIT_LANES.endswith("commit_lanes.cpp")
    # the selection rule's three cases, and the +0 write of zero-exponent elements (the matmul's x * 1.0 + 0)
    assert "static_cast<float>(slot) == value" in text and "slot < rows" in text
    assert "(word & 0x7F80u) == 0" in text and "(word & 0x7F800000u) == 0" in text
    # the pick clamps as pick.cpp
    pick = (KERNELS / "pick.cpp").read_text()
    assert "accepted = rows - 1;" in pick and "slot = rows - 1;" in text
    # outputs restamped in place: the states head-sharded on dim 1, the histories on dim 3
    assert "outputs=(*((r, 1) for r in recurrents), *((h, 3) for h in histories))" in source


def test_commit_lanes_problem_reports():
    assert module.admits_commit_lanes([], [], [], [], []) is False
    too_many = [None] * (module.MAX_COMMIT_LANES + 1)
    assert "lanes commit takes" in module._commit_lanes_problem(too_many, too_many, too_many, too_many, too_many)


def test_lanes_batch_switch(monkeypatch):
    monkeypatch.delenv(module.LANES_BATCH_ENV, raising=False)
    assert module.lanes_batch_from_env() is True
    monkeypatch.setenv(module.LANES_BATCH_ENV, "0")
    assert module.lanes_batch_from_env() is False
    monkeypatch.setenv(module.LANES_BATCH_ENV, "yes")
    with pytest.raises(ValueError):
        module.lanes_batch_from_env()


def test_early_q_push_is_the_lanes_launchs_only():
    source = inspect.getsource(module.run_qk_lanes)
    assert "early_q = lanes > 1 and lanes_batch_from_env()" in source
    assert '"lanes": lanes, "early_q": int(early_q)}' in source
    reader = (KERNELS / "reader_qk.cpp").read_text()
    assert 'get_named_compile_time_arg_val("early_q")' in reader
    assert 'static_assert(early_q == 0 || lanes > 1' in reader


def test_commit_wiring():
    gdn_source = inspect.getsource(gdn_module.Qwen38TTNNGDN.commit_rows_batch)
    assert "commit_rows_batch_admits(lanes)" in gdn_source and "run_commit_lanes(" in gdn_source
    admits = inspect.getsource(gdn_module.Qwen38TTNNGDN.commit_rows_batch_admits)
    assert "lanes_batch_from_env()" in admits and "admitted_buffers(rows_state, state) is None" in admits
    assert "if anchor or accepted is None" in admits
    commit = inspect.getsource(mtp_v2.forward_commit)
    assert "gdn_committed: bool = False" in commit and "if not gdn_committed:" in commit
    lanes = inspect.getsource(mtp_v2.commit_gdn_lanes)
    assert "commit_rows_batch_admits(entries)" in lanes and lanes.index("commit_rows_batch_admits") < lanes.index(
        "commit_rows_batch(entries)"
    )  # all layers admitted before any runs
    batch = inspect.getsource(mtp_batch.forward_commit_batch)
    assert re.search(r"gdn_committed = mtp_v2\.commit_gdn_lanes\(", batch)
    assert "gdn_committed=gdn_committed" in batch
    shared = inspect.getsource(mtp_batch._gdn_layer_shared)
    assert "commit_rows_batch(commits)" in shared and "and not batched" in shared


def test_commit_gdn_lanes_needs_two_lanes():
    class _Model:
        poisoned = False

    assert mtp_v2.commit_gdn_lanes(_Model(), []) is False
    assert mtp_v2.commit_gdn_lanes(_Model(), [(None, None)]) is False
