# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of DSL (the lanes step's DSA select path on the shared pool without row slices): when the new form
applies, the call plans and runtime-arg layout of the q pack / o unpack, and the score reader's row-offset argument.
The kernels run on the simulator and the cards (tools/dsl_lanes_check.py)."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsa as D  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA  # noqa: E402

FUSED = Path(SA.__file__).resolve().parent.parent


def _lp(B, R=3, Sp=4096):
    return D.LanePos([D.DevPos(None, None, Sp, pos_f=object(), rt=(object(), R, Sp)) for _ in range(B)], R)


def _sts(B, paged=True, shared=True):
    kvp, ik = object(), object()
    out = []
    for _ in range(B):
        s = {"kvp": kvp if shared else object(), "ik": ik if shared else object(), "k": 0, "v": 0}
        if paged:
            s["pv"] = object()
        out.append(s)
    return out


@pytest.mark.parametrize("B", [2, 3, 4])
def test_applies_on_the_shared_pool(B, monkeypatch):
    monkeypatch.setattr(SA, "LANE_ROWS", True)
    assert D.lane_rows_applies(_sts(B), _lp(B), 2048)
    assert D.lane_rows_applies(_sts(B), _lp(B, R=1), 2048)


def test_not_applied_elsewhere(monkeypatch):
    monkeypatch.setattr(SA, "LANE_ROWS", True)
    assert not D.lane_rows_applies(_sts(1), _lp(1), 2048)  # B = 1: unchanged
    assert not D.lane_rows_applies(_sts(2, paged=False), _lp(2), 2048)  # pool off: unchanged
    assert not D.lane_rows_applies(_sts(2, shared=False), _lp(2), 2048)  # not one pool tensor
    lp = _lp(2)
    lp.lanes[1] = D.DevPos(None, None, 2048, pos_f=object(), rt=None)  # a lane on the dense path
    assert not D.lane_rows_applies(_sts(2), lp, 2048)
    monkeypatch.setattr(SA, "LANE_ROWS", False)
    assert not D.lane_rows_applies(_sts(2), _lp(2), 2048)
    monkeypatch.setattr(SA, "LANE_ROWS", True)
    monkeypatch.setattr(D, "FUSED_ATTN", False)
    assert not D.lane_rows_applies(_sts(2), _lp(2), 2048)


def test_call_plan_checks():
    SA._check_calls([(0, 3), (3, 3), (6, 3), (9, 3)], 12)
    SA._check_calls([(0, 6), (6, 6)], 12)
    for bad, T in (([(0, 3), (4, 3)], 7), ([(0, 7)], 7), ([(0, 3)], 6), ([(0, 1)] * 5, 5), ([(0, 6), (6, 6), (12, 6)], 18)):
        with pytest.raises(AssertionError):
            SA._check_calls(bad, T)


def test_call_args_fixed_count():
    t = [SimpleNamespace(buffer_address=lambda a=a: a) for a in (100, 200)]
    args = SA._call_args(t, [(0, 3), (3, 3)])
    assert args == [100, 0, 3, 200, 3, 3] + [0] * 6 and len(args) == 3 * SA.MAX_CALLS
    one = SA._call_args(t[:1], [(0, 3)])
    assert len(one) == len(args)  # same per-core arg count for every call count (inventory A13)


def test_kernels_read_the_fixed_slots():
    for name, first in (("q_rows_lanes.cpp", "out address"), ("o_rows_lanes.cpp", "o address")):
        src = (FUSED / "sparse_attend" / "kernels" / name).read_text()
        assert "get_arg_val<uint32_t>(3 + 3 * c)" in src and "get_arg_val<uint32_t>(5 + 3 * c)" in src, name
        assert f"MAX_CALLS slots of ({first}, row0, rows)" in src, name


def test_score_row0_is_the_last_reader_arg():
    src = (FUSED / "dsa_select" / "kernels" / "score_reader.cpp").read_text()
    vals = [int(v) for v in re.findall(r"constexpr uint32_t row0_arg = (\d+);", src)]
    assert vals == [11, 10, 7, 6]  # 6 base args (+1 SCORE_RT) (+4 paged.h table args)
    assert "ww[(row0 + r) * 16 + h]" in src
    py = (FUSED / "dsa_select" / "__init__.py").read_text()
    assert "w.index, n] + extra + [int(row0)]" in py


def test_call_plan_pairs(monkeypatch):
    monkeypatch.setattr(SA, "LANE_PAIRS", True)
    assert SA.call_plan(2, 3) == [(0, 6, [0, 1])]
    assert SA.call_plan(3, 3) == [(0, 6, [0, 1]), (6, 3, [2])]
    assert SA.call_plan(4, 3) == [(0, 6, [0, 1]), (6, 6, [2, 3])]
    assert SA.call_plan(4, 1) == [(0, 4, [0, 1, 2, 3])]  # drafts: one call
    for B, R in ((2, 3), (3, 3), (4, 3), (4, 1), (4, 2)):
        plan = SA.call_plan(B, R)
        SA._check_calls([(r0, n) for r0, n, _ in plan], B * R)
        assert [l for _, _, ls in plan for l in ls] == list(range(B))
        assert all(n * SA.SPLITS <= 110 for _, n, _ in plan)  # every row keeps SPLITS splits on the 110-core grid
    monkeypatch.setattr(SA, "LANE_PAIRS", False)
    assert SA.call_plan(3, 3) == [(0, 3, [0]), (3, 3, [1]), (6, 3, [2])]


def test_translate_out_args():
    src = (FUSED / "page_rows" / "kernels" / "translate.cpp").read_text()
    assert "get_arg_val<uint32_t>(10)" in src and "get_arg_val<uint32_t>(11)" in src
    py = (FUSED / "page_rows" / "__init__.py").read_text()
    assert "pv.args()\n           + [dst.buffer_address(), int(out_row0)]" in py  # in place: idx's own address and row 0
