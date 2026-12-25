# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``QWEN38_GR_WRITE_PACKED`` (no device): which launches of ``gr_write`` take the packed form or the short injection
read, that everything else keeps the plain program (switch "0") word for word, and the forms' launch plans.

Run at each width: QWEN38_TP=1 / 2 / 4 pytest .../tests/test_gr_write_packed_no_device.py"""

from contextlib import nullcontext

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests import test_fused_plans_no_device as plans
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_write as w
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

TP2 = w.TP_SIZE == 2
PROGRAM_CORES = min(w.UNITS, plans.GRID[0] * plans.GRID[1])


def launched(monkeypatch, switch, *, rows=32, hint=None, mode="off"):
    """The three launches' descriptors of one ``gr_write`` call."""

    if switch is None:
        monkeypatch.delenv(w.PACKED_ENV, raising=False)
    else:
        monkeypatch.setenv(w.PACKED_ENV, switch)
    monkeypatch.setenv(fp.PLANS_ENV, mode)
    with fp.live_rows_hint(hint) if hint else nullcontext():
        return plans.capture(fp, fp.describe, lambda h: plans.case_gr_write(h, rows=rows))


def form(monkeypatch, switch, *, rows=32, hint=None, grid=plans.GRID):
    monkeypatch.setenv(w.PACKED_ENV, switch)
    mesh = plans.FakeMesh()
    mesh.grid = ttnn.CoreCoord(*grid)
    residual = plans.FakeTensor(mesh, (1, w.BRANCHES, rows, w.LOCAL_HIDDEN), ttnn.bfloat16)
    with fp.live_rows_hint(hint) if hint else nullcontext():
        return w.form_of(residual)


def test_switch_values(monkeypatch):
    monkeypatch.delenv(w.PACKED_ENV, raising=False)
    assert w.form_from_env() == w.PACKED  # on by default
    for value, expected in (("", w.PACKED), ("0", w.PLAIN), ("1", w.PACKED), ("injection", w.INJECTION)):
        monkeypatch.setenv(w.PACKED_ENV, value)
        assert w.form_from_env() == expected
    monkeypatch.setenv(w.PACKED_ENV, "yes")
    with pytest.raises(ValueError):
        w.form_from_env()


@pytest.mark.parametrize(("switch", "wanted"), [("1", w.PACKED), ("injection", w.INJECTION)])
def test_where_the_forms_serve(monkeypatch, switch, wanted):
    served = wanted if TP2 else w.PLAIN
    for live in (1, 5, 8, 9, 10, 15, 16):  # draft; verify B = 1; B = 2; 3 lanes
        assert form(monkeypatch, switch, hint=live) == served, live
    assert form(monkeypatch, "0", hint=5) == w.PLAIN
    for live in (17, 20, 32):  # 4 lanes x 5 rows: above the row-limited product
        assert form(monkeypatch, switch, hint=live) == w.PLAIN, live
    for rows in (1, 5, 16, 32):  # no hint (MTP-off decode, the --lanes chain): the padding may be stale
        assert form(monkeypatch, switch, rows=rows) == w.PLAIN, rows
    for rows in (128, 512, 2048):  # more than one tile row, hinted or not
        assert form(monkeypatch, switch, rows=rows) == form(monkeypatch, switch, rows=rows, hint=5) == w.PLAIN, rows
    if TP2:
        assert form(monkeypatch, "1", hint=5, grid=(7, 10)) == w.PLAIN  # fewer than 80 cores


def test_on_by_default_and_every_launch_not_served_is_the_plain_program(monkeypatch):
    for rows, hint in ((32, 5), (32, 10), (32, 20), (32, None), (1, None), (5, None), (128, None)):
        plain = launched(monkeypatch, "0", rows=rows, hint=hint)
        assert launched(monkeypatch, None, rows=rows, hint=hint) == launched(monkeypatch, "1", rows=rows, hint=hint)
        for switch in ("1", "injection"):
            served = TP2 and hint is not None and hint <= fp.LIVE_ROWS_MAX
            assert (launched(monkeypatch, switch, rows=rows, hint=hint) != plain) == served, (rows, hint, switch)


@pytest.mark.skipif(not TP2, reason="the forms serve at TP2")
@pytest.mark.parametrize("live", [1, 5, 8, 10, 16])
def test_programs(monkeypatch, live):
    built = []
    build = w.gr_write_program
    monkeypatch.setattr(w, "gr_write_program", lambda *a, **k: built.append(build(*a, **k)) or built[-1])
    plain, packed, injection = (launched(monkeypatch, s, hint=live) and built[-1] for s in ("0", "1", "injection"))
    rows = 8 if live <= 8 else 16
    cores = lambda kernel: sum(
        (r.end.x - r.start.x + 1) * (r.end.y - r.start.y + 1) for r in kernel.core_ranges.ranges()
    )
    assert [k.kernel_source.rsplit("/", 1)[1] for k in packed.kernels] == [
        "packed_reader.cpp", "packed_writer.cpp", "packed_compute.cpp",
    ]  # fmt: skip
    for kernel in packed.kernels:
        assert cores(kernel) == 80 and dict(kernel.named_compile_time_args)["injection_rows"] == rows
    assert len(packed.cbs) == 6 and all(cb.total_size == 2048 for cb in packed.cbs)
    # the short read is one define of the reader and nothing else
    assert [k.kernel_source for k in injection.kernels] == [k.kernel_source for k in plain.kernels]
    for new, old, extra in zip(injection.kernels, plain.kernels, ({w.INJECTION_ROWS_DEFINE: str(rows)}, {}, {})):
        assert dict(new.defines) == {**dict(old.defines), **extra}
        assert list(new.named_compile_time_args) == list(old.named_compile_time_args)


@pytest.mark.skipif(not TP2, reason="the forms serve at TP2")
@pytest.mark.parametrize("switch", ["1", "injection"])
def test_plans_match_fresh_builds_and_tell_the_forms_apart(monkeypatch, switch):
    fp.clear_plans()
    fresh = {(s, live): launched(monkeypatch, s, hint=live) for s in ("0", switch) for live in (5, 10)}
    for _ in range(2):  # the second round: every plan is a hit, whatever ran in between
        for (s, live), want in fresh.items():
            assert launched(monkeypatch, s, hint=live, mode="on") == want
    fp.clear_plans()


def test_the_product_never_uses_a_row_that_was_not_read():
    """The row-limited product runs over 4 * ceil(R / 4) rows (gr_live_rows.h); the forms read 8 or 16."""

    for live in range(1, 17):
        assert -(-live // 4) * 4 <= (8 if live <= 8 else 16)
