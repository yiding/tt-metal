# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/n38_copy_check: the comparison (what passes, what fails, what is only reported) and the cold branch's
switch (the cache's copy mode off for that one prefill, restored after, also on an error)"""

from __future__ import annotations

import copy

import pytest

from models.demos.blackhole.nc95.tools import n38_copy_check as CC


def _arm(arm, ids=(1, 2, 3), kv=("a",), gdp=(("g",),), mode=None, start=0, bids=(7, 8), rows_same=True,
         drafter_differs=False, drafter="ok"):
    src = {"ids": list(ids), "steps": [1], "prefix": {"mode": "cold", "start": 0}, "pos": 10,
           "kv": {"rows": 10, "kv": [list(kv)], "small": ["s"]}, "gdp": [list(g) for g in gdp]}
    out = {"arm": arm, "source": src}
    if arm != "none":
        out["branch"] = {"ids": list(bids), "steps": [1], "prefix": {"mode": mode or arm, "start": start, "drafter": drafter},
                         "rows_at": 8192, "kv": {"kv": [["r"]], "drafter_last": ["d1"]},
                         "src_kv": {"kv": [["r" if rows_same else "x"]], "drafter_last": ["d0" if drafter_differs else "d1"]}}
    return out


def _res(**kw):
    return [_arm("none"), _arm("copy", start=8192, **kw), _arm("cold")]


def test_identical_arms_pass():
    chk = CC.compare(_res(), "strict")
    assert all(v.get("ok", True) for v in chk.values()), chk


@pytest.mark.parametrize("what", ["ids", "kv", "gdp"])
def test_a_changed_source_fails(what):
    res = _res()
    if what == "ids":
        res[1]["source"]["ids"][2] = 99
    elif what == "kv":
        res[1]["source"]["kv"]["kv"][0][0] = "b"
    else:
        res[1]["source"]["gdp"][0][0] = "h"
    chk = CC.compare(res, "strict")
    assert not chk[f"source_{'ids' if what == 'ids' else 'rows' if what == 'kv' else 'gdp'}_copy"]["ok"]
    if what == "ids":
        assert chk["source_ids_copy"]["first_diff"] == 2


def test_branch_ids_gate_only_under_strict():
    res = _res(bids=(7, 9))
    assert not CC.compare(copy.deepcopy(res), "strict")["branch_ids"]["ok"]
    on = CC.compare(res, "on")["branch_ids"]
    assert on["ok"] and not on["same"] and on["first_diff"] == 1 and not on["gated"]


def test_wrong_decision_and_restored_rows_fail():
    chk = CC.compare(_res(mode="host"), "on")
    assert not chk["decision_copy"]["ok"]
    chk = CC.compare(_res(rows_same=False), "on")
    assert not chk["copy_rows_equal_source"]["ok"]


class _Cache:
    copy_lanes = True


class _Be:
    seg = 8192

    def __init__(self, fail=False):
        self.cache, self.fail, self.seen, self.last_prefix = _Cache(), fail, [], {"mode": "cold", "start": 0}

    def prefill_chunk(self, lane, tokens, stop):
        self.seen.append(("chunk", stop, self.cache.copy_lanes))

    def prefill(self, lane, tokens, params, spec, logits):
        self.seen.append(("final", len(tokens), self.cache.copy_lanes))
        if self.fail:
            raise RuntimeError("x")
        return 5, None, [1, 2]


def test_cold_branch_turns_copy_mode_off_for_that_prefill_only():
    be = _Be()
    r = CC.prefill(be, 1, list(range(8413)), cold=True)
    assert be.seen == [("chunk", 8192, False), ("final", 8413, False)] and be.cache.copy_lanes is True
    assert r["gen"] == [5] and r["P"] == 8413 and r["prefix"] == {"mode": "cold", "start": 0}
    be2 = _Be(fail=True)
    with pytest.raises(RuntimeError):
        CC.prefill(be2, 1, list(range(100)), cold=True)
    assert be2.cache.copy_lanes is True
    be3 = _Be()
    CC.prefill(be3, 0, list(range(8392)))
    assert be3.seen == [("chunk", 8192, True), ("final", 8392, True)]


def test_the_drafter_row_may_differ_only_when_rewritten():
    """c_off_on (12-25): a copy at S's end has drafter "rewrite": its drafter row h-1 holds the branch's next token, so
    it differs from the source's; every other row must still be equal. With drafter "ok" it must be equal too."""
    ok = CC.compare(_res(drafter_differs=True, drafter="rewrite"), "on")["copy_rows_equal_source"]
    assert ok["ok"] and not ok["drafter_last_same"]
    bad = CC.compare(_res(drafter_differs=True, drafter="ok"), "strict")["copy_rows_equal_source"]
    assert not bad["ok"]
    bad = CC.compare(_res(drafter_differs=True, drafter="rewrite", rows_same=False), "on")["copy_rows_equal_source"]
    assert not bad["ok"]
