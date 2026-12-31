# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the norms in Rust (tt/fused/resid/rust.py): the forms that they have, the places of the sums in the summer's page, and that tools/norm_rust_check.py's judge sees an
error, a number in the padding and one other bit. The kernels themselves: that tool, on the simulator."""

import os
import re

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import norm_rust_check as check  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.resid import rust  # noqa: E402


def test_ln_forms():
    form = dict(rows=3, bf16=True, n=32)
    assert not any(rust.unsupported_ln(**dict(form, rows=r)) for r in range(1, 17))
    assert all(rust.unsupported_ln(**dict(form, **x)) for x in (dict(rows=17), dict(rows=0), dict(bf16=False), dict(n=48)))


def test_step_forms():
    form = dict(rows=3, n=32, reads=1, parts=1, y_parts=2, fp32=True)
    assert not any(rust.unsupported_step(**dict(form, **x)) for x in (dict(), dict(rows=16), dict(reads=2), dict(parts=2), dict(n=24)))
    assert all(rust.unsupported_step(**dict(form, **x)) for x in (dict(rows=0), dict(rows=17), dict(n=48), dict(reads=0), dict(parts=3), dict(y_parts=4), dict(fp32=False)))


def test_prompt_forms():
    form = dict(rows=8192, padded=8192, tiles=96, parts=2, fp32=True, tile_layout=True)
    assert not any(rust.unsupported_rows(**dict(form, **x)) for x in (dict(), dict(parts=1), dict(parts=0), dict(parts=0, fp32=False), dict(rows=8161)))
    assert all(rust.unsupported_rows(**dict(form, **x)) for x in (dict(rows=8160), dict(tiles=94), dict(parts=3), dict(fp32=False), dict(tile_layout=False)))


def test_places_of_the_sums():
    """No two sums in one place, all in the page, and as a tile: cores 8 i to 8 i + 7 in rows i, i + 4, i + 8 and so on, in
    this order, which is what summer.rs adds."""
    seen = {}
    for s in range(2):
        for c in range(rust.MAX_CORES):
            at = rust.place(s, c)
            quarter, row = divmod(at // 16, 16)
            assert at % 16 == 0 and at + 16 <= rust.PAGE and quarter % 2 == s
            assert quarter // 2 * 16 + row == 4 * (c % 8) + c // 8
            seen[at] = (s, c)
    assert len(seen) == 2 * rust.MAX_CORES


def test_constants_are_those_of_the_kernels():
    text = open(os.path.join(rust.KDIR, "sums.rs")).read()
    get = lambda n: int(re.search(rf"pub const {n}: u32 = (\d+);", text).group(1))  # noqa: E731
    assert (get("PAGE"), get("ADDED")) == (rust.PAGE, rust.ADDED)


def test_the_judge_sees_one_bit():
    x = torch.randn(1, 1, 32, 64).bfloat16()
    x[0, 0, 3:], x[0, 0, 2, 7] = 0, 1
    reference = [x[..., :3, :].double()]

    def bad(y):
        return check.judge([[y]], 3, reference, 1e-2, lambda live: not check.different(live[0], x[..., :3, :].contiguous()))[0]

    assert not bad(x.clone())
    for row, by, what in ((2, 1, "other bits"), (2, 1 << 13, "error"), (3, 1, "padding")):
        y = x.clone()
        check.bits(y)[0, 0, row, 7] ^= by
        assert any(what in k for k in bad(y)), what
    for at, v in ((9, -0.0), (1, float("nan"))):  # -0.0 in the padding is no 0 either
        y = x.clone()
        y[0, 0, at, 9] = v
        assert bad(y)


def test_groups_of_rows():
    """1 to 16 rows are 4 programs, and each kernel stops if its constant isn't the group count of its rows (norm.rs, check_rows)"""
    assert [rust.fours(r) for r in range(1, 17)] == [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4
    text = {n: "".join(open(os.path.join(rust.KDIR, f"{f}.rs")).read() for f in files) for n, files in dict(norm=["norm"], ln=["ln"], step=["step", "step_parts"], step_go=["step_go", "step_parts"], summer=["summer", "summer_parts"]).items()}
    assert "assert!(rows + 3 >= TOP && rows <= TOP)" in text["norm"]
    for n in ("ln", "step", "step_go"):
        assert "shared { rows: u32" in text[n] and "check_rows(a.rows);" in text[n]
    assert not any(re.search(r"\bROWS\b", t) for t in text.values())
