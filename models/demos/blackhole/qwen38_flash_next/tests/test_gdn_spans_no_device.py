# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the T4b GDN span plumbing (``fused/gdn_body``: span cut, span sizes, switches) and the
``gdn_scan`` core-set rectangles. The device side (bitwise against the per-pass body / the core op) is
test_gdn_body_device.py and test_gdn_scan_device.py."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_body, gdn_scan


def _form(tile_rows=2048):
    return SimpleNamespace(constants=SimpleNamespace(tile_rows=tile_rows))


def _passes(form, count, padded_last=False, start=0):
    tile_rows = form.constants.tile_rows
    return [
        (form, "pad" if padded_last and i == count - 1 else None, start + i * tile_rows) for i in range(count)
    ]


def _rows(span):
    return sum(int(item[0].constants.tile_rows) for item in span)


@pytest.mark.parametrize("count,limit", [(8, 8192), (8, 4096), (8, 16384), (4, 8192), (2, 8192), (8, 6144)])
@pytest.mark.parametrize("padded", [False, True])
def test_split_spans_no_device(count, limit, padded):
    form = _form()
    passes = _passes(form, count, padded)
    spans = gdn_body.split_spans(passes, limit)
    assert [item for span in spans for item in span] == passes  # every pass once, in order
    assert all(_rows(span) <= limit for span in spans)
    assert all(item[1] is None for span in spans for item in span[:-1])  # only a span's last pass may be padded
    assert tuple(_rows(span) for span in spans) == gdn_body.span_sizes(count * 2048, 2048, limit)


def test_split_spans_forms_and_off_no_device():
    a, b = _form(), _form()
    passes = _passes(a, 3) + _passes(b, 2, start=3 * 2048)
    spans = gdn_body.split_spans(passes, 8192)
    assert [len(span) for span in spans] == [3, 2]  # a span never crosses a change of rows state
    assert [len(span) for span in gdn_body.split_spans(passes, 0)] == [1] * 5


def test_span_switches_no_device():
    assert gdn_body.span_rows({}) == gdn_body.DEFAULT_SPAN_ROWS == 8192
    assert gdn_body.span_rows({gdn_body.SPAN_ROWS_ENV: "0"}) == 0
    assert gdn_body.span_rows({gdn_body.SPAN_ROWS_ENV: "off"}) == 0
    assert gdn_body.span_rows({gdn_body.SPAN_ROWS_ENV: "16384"}) == 16384
    with pytest.raises(ValueError):
        gdn_body.span_rows({gdn_body.SPAN_ROWS_ENV: "3000"})
    assert gdn_body.scan_port({}) is True
    assert gdn_body.scan_port({gdn_body.SCAN_ENV: "core"}) is False
    with pytest.raises(ValueError):
        gdn_body.scan_port({gdn_body.SCAN_ENV: "bogus"})
    assert gdn_body.scan_nv({}) == gdn_body.DEFAULT_SCAN_NV == 2
    assert gdn_body.scan_nv({gdn_body.SCAN_NV_ENV: "0"}) == 0
    with pytest.raises(ValueError):
        gdn_body.scan_nv({gdn_body.SCAN_NV_ENV: "3"})


def test_gdn_scan_rectangles_no_device():
    cores = [ttnn.CoreCoord(x, y) for y in range(3) for x in range(2, 5)] + [ttnn.CoreCoord(7, 1)]
    rects = gdn_scan._rectangles(cores)
    covered = {(x, y) for x0, y0, x1, y1 in rects for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    assert covered == {(int(c.x), int(c.y)) for c in cores}
    assert sum((x1 - x0 + 1) * (y1 - y0 + 1) for x0, y0, x1, y1 in rects) == len(cores)  # disjoint
    assert (2, 0, 4, 2) in rects
