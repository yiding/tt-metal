# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit (12-25): the drafter's accepted-row pick can't take anything from a row that isn't picked.

It was a sum over rows of g * onehot. In fp32 that product is IEEE's (0 * NaN = NaN, 0 * inf = NaN), and the sum carried
a non-finite value of any other row (another lane's, a rejected draft's) into every lane's pick; in bf16 0 * x was 0. Now
it is a copy of the row (row_pick.chosen), with no arithmetic at all. The simulator / card case is tools/pad_audit_xi.py
--cases pick (with --pick-old for the fp32 form, which it catches)."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tt import decode as DEC
from models.demos.blackhole.nc95.tt import head as H

TT = Path(__file__).resolve().parents[1] / "tt"


@pytest.mark.parametrize("sharded", [True, False])
def test_the_pick_is_one_launch_and_no_arithmetic(monkeypatch, sharded):
    from models.demos.blackhole.nc95.tt.fused import row_pick

    log, plan = [], SimpleNamespace(k=3072, cores=48)
    head = object.__new__(H.ChunkedHead)
    head.plan = plan
    monkeypatch.setattr(row_pick, "chosen", lambda g, ones, out, p: log.append((g, ones, out, p)) or ("xs" if p else None))
    for name in ("typecast", "multiply", "sum", "concat", "copy"):
        monkeypatch.setattr(DEC.ttnn, name, lambda *a, name=name, **k: pytest.fail(name))
    ops = SimpleNamespace(bf16=lambda x: x, ds_attach=lambda *a: log.append(a) or a[0])
    m = SimpleNamespace(W=dict(head=head if sharded else "interleaved"), ops=ops)
    assert DEC.pick_rows(m, "g", ["one0", "one1"], "Hc") == "Hc"
    assert log == ([("g", ["one0", "one1"], "Hc", plan), ("Hc", "xs", 3072, 48)] if sharded else [("g", ["one0", "one1"], "Hc", None)])


def test_no_product_of_rows_left_in_the_decoders():
    for name in ("decode.py", "lanes.py"):
        src = (TT / name).read_text()
        assert not re.search(r"multiply\(\s*(g\b|gb|g32|ttnn\.typecast\(g, ttnn\.float32\))", src), name
        # the greedy and the sampled draft
        assert len(re.findall(r"pick_rows\(self\.m, g, ", src)) == 2, name


def test_the_kernel_only_moves_data():
    src = (TT / "fused" / "row_pick" / "kernels" / "chosen.rs").read_text()
    assert "k.compute" not in src and "#![forbid(unsafe_code)]" in src
