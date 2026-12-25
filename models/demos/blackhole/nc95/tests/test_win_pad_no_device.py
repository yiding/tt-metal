# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Window padding (2026-12-25): gdp_step's writer zeroes its scratch tile's rows 3..31 before the window write (always
on, writer-only define), off the X3 wait; the check tool's planted patterns; l1_fill stays out of serving code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("ttnn")

import torch  # noqa: E402

from models.demos.blackhole.nc95.tools import win_pad_check as WP  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import gdp_step as GS  # noqa: E402

NC95 = Path(GS.__file__).resolve().parents[3]
WRITER = Path(GS.__file__).resolve().parent / "kernels" / "writer.cpp"


def test_on_by_default_writer_only():
    assert GS.WIN_PAD_ZERO is True
    assert GS.pad_defines() == [("GDP_WIN_PAD_ZERO", "1")]
    src = Path(GS.__file__).read_text()
    assert "NC95_WIN_PAD" not in src and "WIN_PAD_ZERO = True" in src  # no environment switch
    assert src.count("defines + pad_defines()") == 1
    assert "        defines + pad_defines())\n    compute = fp.compute_kernel(" in src
    assert "defines=defines, fp32_dest=True" in src  # the compute keeps the shared defines


def test_writer_zeroes_scratch_rows_before_the_x3_wait():
    s = WRITER.read_text()
    blk = s[s.index("#ifdef GDP_WIN_PAD_ZERO"): s.index("#endif", s.index("#ifdef GDP_WIN_PAD_ZERO"))]
    # the scratch tile reserved first, its owned tiles zeroed (rows 3..31), then the X3 wait
    assert s.index("CircularBuffer(cb_wscr).reserve_back(ct);") < s.index("#ifdef GDP_WIN_PAD_ZERO") \
        < s.index("CircularBuffer(cb_x3).wait_front(ct);")
    assert "for (uint32_t g = g0; g < ct; ++g)" in blk and "gdp_qk::owns_tile(g, d)" in blk
    assert "fill_words(t, bf16_tile_bytes / 4, 0);" in blk and "zero_rows_from_bf16(t, 3, z);" in blk
    assert "z = t + 2 * bf16_face_bytes;" in blk  # the zero source: the first tile's bottom faces (1 KB)
    # rows 0..2 still come from X3, and the NoC zero copies land before the window write (the existing barrier)
    tail = s[s.index("CircularBuffer(cb_x3).wait_front(ct);"):]
    wr = "noc_async_write(scr_l1 + g * bf16_tile_bytes, W.get_noc_addr(col[g]), bf16_tile_bytes);"
    assert tail.index("copy_rows_top_bf16(scr_l1 + g * bf16_tile_bytes, 0, x3_l1") \
        < tail.index("noc_async_read_barrier();") < tail.index(wr)


def test_plant_rows():
    x = torch.randn(1, 1, 3, 40).bfloat16()
    y = WP.plant_rows(x, 3)
    assert tuple(y.shape) == (1, 1, 32, 40) and torch.equal(y[..., :3, :].view(torch.int16), x.view(torch.int16))
    pad = y[..., 3:, :].contiguous().view(torch.int16).flatten().tolist()
    want = [p - 65536 if p >= 32768 else p for p in WP.PLANT]
    assert pad[: len(want)] == want and set(pad) == set(want)
    f = y[..., 3:, :].float()
    assert (~torch.isfinite(f)).any() and torch.isfinite(f).any()  # non-finite and the largest finite values


def test_pad_defines():
    old = GS.WIN_PAD_ZERO
    try:
        GS.WIN_PAD_ZERO = False
        assert GS.pad_defines() == []
        GS.WIN_PAD_ZERO = True
        assert GS.pad_defines() == [("GDP_WIN_PAD_ZERO", "1")]
    finally:
        GS.WIN_PAD_ZERO = old
    assert GS.WIN_PAD_ZERO is True


def test_l1_fill_stays_out_of_serving_code():
    hits = [str(p.relative_to(NC95)) for p in (NC95 / "tt").rglob("*.py")
            if "l1_fill" in p.read_text() and p.parent.name != "l1_fill"]
    assert hits == []
    assert re.search(r"assert bytes_ % 4096 == 0", (NC95 / "tt" / "fused" / "l1_fill" / "__init__.py").read_text())
