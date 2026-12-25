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
                         "rows_at": 8192, "kv": {"kv": [[0, 0, "r", "r"]], "drafter_last": ["d1"], "small": ["s"]},
                         "src_kv": {"kv": [[0, 0, "r" if rows_same else "x", "r"]],
                                    "drafter_last": ["d0" if drafter_differs else "d1"]}}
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
    be4 = _Be()
    CC.prefill(be4, 0, list(range(8392)), chunked=False)  # --no-pool: one call, as the pool-off server
    assert be4.seen == [("final", 8392, True)]


def test_the_drafter_row_may_differ_only_when_rewritten():
    """c_off_on (12-25): a copy at S's end has drafter "rewrite": its drafter row h-1 holds the branch's next token, so
    it differs from the source's; every other row must still be equal. With drafter "ok" it must be equal too."""
    ok = CC.compare(_res(drafter_differs=True, drafter="rewrite"), "on")["copy_rows_equal_source"]
    assert ok["ok"] and not ok["drafter_last_same"]
    bad = CC.compare(_res(drafter_differs=True, drafter="ok"), "strict")["copy_rows_equal_source"]
    assert not bad["ok"]
    bad = CC.compare(_res(drafter_differs=True, drafter="rewrite", rows_same=False), "on")["copy_rows_equal_source"]
    assert not bad["ok"]


def _saved():
    import json
    import pathlib

    return json.load(open(pathlib.Path(__file__).with_name("n38_copy_check_r1.json")))


def test_saved_run1_copy_branch_rows_equal_the_cold_branch():
    """the cards' run 1 digests (c_off_strict: copy at the 8192 grid, cold read to S's end; c_off_on: both at S's end):
    the copy branch's rows below its start equal the cold branch's"""
    for job, want_rows, want_n in (("c_off_strict", 8192, 72), ("c_off_on", 8392, 81)):
        r = _saved()[job]
        chk = CC.branch_rows_check(r["copy"], r["cold"])
        how = "same" if job == "c_off_on" else "whole"  # run 1's tool digested every chunk whole
        assert chk == {"ok": True, "rows": want_rows, "digests": want_n, "how": how}, (job, chk)
        assert r["copy"]["ids"] == r["cold"]["ids"]


def test_saved_run1_copy_differs_from_the_source_only_in_the_rewritten_drafter_chunk():
    """c_off_on (drafter "rewrite"): vs the source, the one differing digest is the drafter state's (the last) chunk
    holding row start-1 (run 1 digested that chunk whole); c_off_strict (drafter "ok"): none differs"""
    r = _saved()
    on = r["c_off_on"]["copy"]
    assert on["prefix"]["drafter"] == "rewrite"
    diff = [x[:2] for x, y in zip(on["kv"]["kv"], on["src_kv"]["kv"]) if x != y]
    nst = max(x[1] for x in on["kv"]["kv"]) + 1
    assert diff == [[8192, nst - 1]], diff
    st = r["c_off_strict"]["copy"]
    assert st["prefix"]["drafter"] == "ok" and st["kv"]["kv"] == st["src_kv"]["kv"]


def test_a_copy_branch_unlike_the_cold_one_fails():
    r = _saved()["c_off_on"]
    bad = copy.deepcopy(r["copy"])
    bad["kv"]["kv"][3][2] = "0" * 16
    assert not CC.branch_rows_check(bad, r["cold"])["ok"]
    r = _saved()["c_off_strict"]
    bad = copy.deepcopy(r["copy"])
    bad["kv"]["kv"][-1][3] = "0" * 16
    assert not CC.branch_rows_check(bad, r["cold"])["ok"]


def _r4():
    import json
    import pathlib

    return json.load(open(pathlib.Path(__file__).with_name("n38_copy_check_r4.json")))


def test_saved_run4_different_reads_fail_chunkwise_and_pass_at_one_split():
    """r4 c_flat_strict (12-25): copy read at 8192 (its drafter chunk 7168 without row 8191, that row apart), cold read
    at 8392 (row 8191 inside its chunk 7168). Chunk by chunk below 8192 (the old rule) the two reads differ in that one
    digest only, though the rows are the same; the chain through the sources passes"""
    r = _r4()
    cp, cd = r["copy"], r["cold"]
    assert (cp["rows_at"], cd["rows_at"]) == (8192, 8392) and "at" not in cd
    a, b = CC.rows_below(cp["kv"], 8192), CC.rows_below(cd["kv"], 8192)
    diff = [x[:2] for x, y in zip(a, b) if x != y]
    nst = max(x[1] for x in a) + 1
    assert len(a) == len(b) == 72 and diff == [[7168, nst - 1]], diff  # the old rule's one false difference
    assert not CC.branch_rows_check(cp, cd)["ok"]  # no sources: different reads are not compared
    chk = CC.branch_rows_check(cp, cd, r["copy_source"], r["cold_source"])
    assert chk["ok"] and chk["how"] == "chain" and chk["digests"] == 72, chk
    assert all(chk["parts"].values()), chk


@pytest.mark.parametrize("break_", ["copy", "cold", "source", "drafter"])
def test_saved_run4_chain_fails_on_any_broken_link(break_):
    r = copy.deepcopy(_r4())
    if break_ == "copy":
        r["copy"]["kv"]["kv"][5][2] = "0" * 16
    elif break_ == "cold":
        r["cold"]["kv"]["kv"][5][3] = "0" * 16
    elif break_ == "source":
        r["cold_source"]["kv"]["kv"][5][2] = "0" * 16
    else:
        r["copy"]["kv"]["drafter_last"][0] = "0" * 16
    assert not CC.branch_rows_check(r["copy"], r["cold"], r["copy_source"], r["cold_source"])["ok"]


def test_cold_read_at_the_copy_start_is_compared_whole():
    """a new run reads the cold branch once more at the copy's start ("at"): the same split, every digest and the
    drafter row compared directly; r4's copy read stands in for a matching one"""
    r = _r4()
    cd = dict(r["cold"], at={"rows": 8192, "kv": copy.deepcopy(r["copy"]["kv"])})
    chk = CC.branch_rows_check(r["copy"], cd)
    assert chk == {"ok": True, "rows": 8192, "digests": 72, "how": "same"}, chk
    cd["at"]["kv"]["drafter_last"] = ["0" * 16, "0" * 16]
    assert not CC.branch_rows_check(r["copy"], cd)["ok"]


def test_the_cold_arm_is_read_at_the_copy_start(monkeypatch):
    """run_arms: copy before cold, the copy's start handed to the cold arm only"""
    seen = []

    def fake(be, m, a, arm, S, B, at=None):
        seen.append((arm, at))
        return {"arm": arm, "source": {}, **({"branch": {"rows_at": 8192}} if arm != "none" else {})}

    monkeypatch.setattr(CC, "run_arm", fake)
    assert [r["arm"] for r in CC.run_arms(None, None, None, [], [])] == list(CC.ARMS)
    assert seen == [("none", None), ("copy", None), ("cold", 8192)]


def test_no_pool_args():
    import argparse

    with pytest.raises(SystemExit):
        CC.main(["--prompts", "x", "--out", "y", "--no-pool", "--lanes", "4"])
    real = argparse.ArgumentParser.parse_args
    got = {}

    def grab(self, *a, **k):
        got["ns"] = real(self, *a, **k)
        raise KeyboardInterrupt

    argparse.ArgumentParser.parse_args = grab
    try:
        with pytest.raises(KeyboardInterrupt):
            CC.main(["--prompts", "x", "--out", "y", "--no-pool", "--lanes", "2"])
    finally:
        argparse.ArgumentParser.parse_args = real
    assert got["ns"].no_pool and got["ns"].lanes == 2 and got["ns"].max_ctx == 16384
