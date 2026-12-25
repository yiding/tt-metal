# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit tools off the cards: tools/pad_poison_gate (the fill ladder, the schedule of fills, the follow plan,
the compare), the planted leak switch of gdp_step (NC95_GDP_LEAK_TEST)."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("ttnn")
torch = pytest.importorskip("torch")

from models.demos.blackhole.nc95.tools import pad_poison_gate as PG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeDev:
    """free memory per kind in bytes; alloc takes the size if it fits"""

    def __init__(self, l1=10 << 20, dram=600 << 20):
        self.free_b = {"L1": l1, "DRAM": dram}
        self.live, self.log = {}, []
        self.n = 0
        self.stale = {0: True, 1: False}

    def alloc(self, kind, shape):
        b = shape[0] * shape[1] * 2
        if b > self.free_b[kind]:
            return None
        self.free_b[kind] -= b
        self.n += 1
        self.live[self.n] = (kind, b)
        return self.n

    def write(self, t, shape, value):
        self.log.append(("write", self.live[t][0], shape, value))

    def sync(self):
        self.log.append(("sync",))

    def free(self, t):
        kind, b = self.live.pop(t)
        self.free_b[kind] += b

    def poison_pool(self, value):
        self.log.append(("pool", value))
        return 7

    def scratch_stale(self, lane):
        return self.stale.get(lane, True)

    def poison_scratch(self, lane, value):
        self.log.append(("scratch", lane, value))


def test_fill_takes_every_ladder_size_and_frees_all():
    d = FakeDev(l1=4 * (2 << 20) + 3 * 2048 + 100)
    p = PG.Poisoner(d, float("nan"))
    mb = p.fill("L1")
    assert d.free_b["L1"] == 4 * (2 << 20) + 3 * 2048 + 100 and not d.live  # everything freed again
    writes = [x for x in d.log if x[0] == "write"]
    # what is left free after the ladder is below the smallest size
    used = sum(s[0] * s[1] * 2 for _, _, s, _ in writes)
    assert 0 <= (4 * (2 << 20) + 3 * 2048 + 100) - used < 32 * 32 * 2
    assert abs(mb - used / 2**20) < 1e-9
    assert d.log[-1] == ("sync",)


def test_schedule_kinds():
    d = FakeDev()
    p = PG.Poisoner(d, float("inf"), dram_every=3)
    p.before("chunk", lane=0, first_chunk=True)  # pool + DRAM + scratch (stale lane) + L1
    kinds = [x[0] if x[0] != "write" else ("write", x[1]) for x in d.log]
    assert ("pool", float("inf")) in d.log and ("scratch", 0, float("inf")) in d.log
    assert ("write", "DRAM") in kinds and ("write", "L1") in kinds
    d.log.clear()
    p.before("chunk", lane=1, first_chunk=True)  # lane 1: the cache holds a verify: no scratch
    assert not any(x[0] == "scratch" for x in d.log)
    d.log.clear()
    p.before("step")
    p.before("step")
    assert not any(x[0] == "pool" for x in d.log) and not any(x[:2] == ("write", "DRAM") for x in d.log)
    p.before("step")  # every third step: DRAM + pool
    assert any(x[0] == "pool" for x in d.log) and any(x[:2] == ("write", "DRAM") for x in d.log)
    d.log.clear()
    p.before("join_leave")
    assert any(x[0] == "pool" for x in d.log)
    assert p.stats["calls"] == {"chunk": 2, "step": 3, "join_leave": 1}


def test_none_poisons_nothing():
    d = FakeDev()
    p = PG.Poisoner(d, None)
    for k in ("chunk", "step", "join_leave"):
        p.before(k, lane=0, first_chunk=True)
    assert d.log == [] and p.stats["calls"] == {}


def test_follow_plan():
    toks = lambda n, b: list(range(b, b + n))  # noqa: E731
    prompts = {"ctx8k": {"tokens": toks(50, 1000)}, "math": {"tokens": toks(9, 5000)}}
    done = {"ctx1k+": {"tokens": toks(40, 0), "gen": toks(5, 100)}, "t40k": {"tokens": toks(60, 2000), "gen": toks(3, 7)}}
    tail = toks(64, 9000)
    ps, plan = PG.follow_plan(prompts, done, tail)
    by = {p["id"]: p["tokens"] for p in ps}
    h = toks(40, 0) + toks(5, 100)
    assert by["own1"] == h + tail[:1]
    assert by["copy"][: len(h)] == h and len(by["copy"]) == len(h) + 5 and by["copy"][len(h)] != by["own1"][len(h)]
    assert by["lane"] == toks(50, 1000) + tail[:16]
    assert by["host"] == toks(60, 2000) + toks(3, 7) + tail[30:37]
    assert by["cold"] == toks(9, 5000)
    assert [x[0] for x in plan] == [p["id"] for p in ps]
    # the continuations cover 1..16 rows
    assert sorted(PG.FOLLOW_TAILS.values()) == [1, 5, 7, 16]


def test_compare():
    a = {"result": {"x": {"gen": [1, 2, 3]}}, "digests": {"replies": ["aa", "bb"]}}
    b = {"result": {"x": {"gen": [1, 2, 3]}}, "digests": {"replies": ["aa", "bb"]}}
    assert PG.compare(a, b) == {"same": True, "n": 0, "diff": []}
    b["digests"]["replies"][1] = "cc"
    b["result"]["x"]["gen"][0] = 9
    c = PG.compare(a, b)
    assert not c["same"] and set(c["diff"]) == {"result/x/gen[0]", "digests/replies[1]"}
    # a subset run (--parts replies) compares its parts only; a part it has and the reference lacks differs
    sub = {"result": {"x": {"gen": [1, 2, 3]}}, "digests": {}}
    a["result"]["y"] = {"gen": [4]}
    assert PG.compare(a, sub)["same"]
    sub["result"]["z"] = {"gen": [5]}
    assert PG.compare(a, sub)["diff"] == ["result/z"]


def test_leak_switch_is_check_only():
    src = open(os.path.join(ROOT, "tt/fused/gdp_step/kernels/reader.cpp")).read()
    i = src.index("#ifndef GDP_LEAK_TEST")
    assert "fill_words(zero_l1" in src[i : src.index("#endif", i)]
    init = open(os.path.join(ROOT, "tt/fused/gdp_step/__init__.py")).read()
    assert 'os.environ.get("NC95_GDP_LEAK_TEST", "0")' in init and '("GDP_LEAK_TEST", leak)' in init
    assert "#elif GDP_LEAK_TEST == 2" in src  # mode 2: the zero line from a DRAM tile (the extra last runtime arg)
    assert "*([leak_buf.buffer_address()] if leak_buf is not None else [])" in init
    assert "NC95_GDP_LEAK_TEST" not in os.environ
