# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit tools off the cards: tools/pad_poison_gate (the fill ladder, the schedule of fills, the follow plan,
the compare), and its planted leak, which the served code knows nothing of."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")
torch = pytest.importorskip("torch")

from models.demos.blackhole.nc95.tools import pad_poison_gate as PG  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeAlloc:
    """an interleaved allocator: per bank one address space [0, size), the same in every bank, bottom-up first fit,
    aligned sizes; an allocation of R rows of P-byte pages takes ceil(R / nb) aligned pages in every bank. Records
    which bytes of bank 0 / the last bank were written by fills."""

    def __init__(self, nb=8, size=1 << 20, taken=(), align=64):
        self.nb, self.size, self.align = nb, size, align
        self.used = sorted(taken)  # [(addr, bytes)] per bank
        self.live, self.n, self.log = {}, 0, []
        self.mem = {}  # (bank, byte) -> value written, only tracked for small sizes
        self.leak_at = None

    def _free(self):
        out, at = [], 0
        for a, n in sorted(self.used):
            if a > at:
                out.append((at, a - at))
            at = max(at, a + n)
        if at < self.size:
            out.append((at, self.size - at))
        return out

    def free_blocks(self, kind):
        return self._free()

    def banks(self, kind):
        return self.nb

    def leak(self, kind):
        return self.leak_at if kind == "DRAM" else None

    def alloc_rm(self, kind, rows, page):
        pa = -(-page // self.align) * self.align
        per = -(-rows // self.nb) * pa
        for a, n in self._free():
            if n >= per:
                self.used.append((a, per))
                self.n += 1
                h = type("H", (), {})()
                h.id, h.addr, h.per_bank, h.rows, h.page, h.pa = self.n, a, per, rows, page, pa
                self.live[h.id] = h
                return h
        return None

    def write(self, h, value):
        self.log.append(("write", h.rows, h.page, value))
        for r in range(h.rows):  # row r -> bank r % nb, slot r // nb
            b, slot = r % self.nb, r // self.nb
            for x in range(h.addr + slot * h.pa, h.addr + slot * h.pa + h.page):
                if b in (0, self.nb - 1):
                    self.mem[(b, x)] = value

    def sync(self):
        self.log.append(("sync",))

    def readback_ok(self, h, value):
        return True

    def free(self, h):
        self.used.remove((h.addr, h.per_bank))
        del self.live[h.id]


def test_next_alloc():
    assert PG.next_alloc(2048, 64) == (1, 2048)
    assert PG.next_alloc(5 * 2048 + 7, 64) == (4, 2048)
    assert PG.next_alloc(2047, 64) == (1, 1024)
    assert PG.next_alloc(100, 64) == (1, 64)
    assert PG.next_alloc(63, 64) is None


def test_fill_reaches_every_free_byte_and_frees_all():
    """holes the old ladder missed (one 2 KB page per bank, 64 B, a 192 KB gap) and the last row of each tensor: every
    free byte of bank 0 and of the last bank is written; nothing stays allocated"""
    taken = [(0, 4096), (6144, 64 * 1024), (6144 + 64 * 1024 + 64, 1000), (300000, 4096)]
    d = FakeAlloc(nb=7, size=1 << 19, taken=taken)
    d.leak_at = 4096  # the 2 KB hole between the first two blocks
    free = d._free()
    r = PG.fill_free(d, "DRAM", float("nan"), check=True)
    assert d.used == sorted(taken) or sorted(d.used) == sorted(taken)
    assert not d.live
    assert r["unfilled_bytes"] == 0 and r["covered"] > 0.99 and r["readback_ok"]
    for b in (0, d.nb - 1):
        for a, n in free:
            whole = (n // 64) * 64  # (sub-alignment tails cannot take a page)
            for x in range(a, a + whole):
                assert (b, x) in d.mem, (b, a, n, x)
    assert r["leak"] == {"addr": 4096, "free_before_fill": True, "covered": True, "readback_ok": True}
    assert d.log[-1] == ("sync",)


def test_fill_reports_a_leak_address_that_is_not_free():
    d = FakeAlloc(nb=8, size=1 << 16, taken=[(0, 8192)])
    d.leak_at = 2048  # inside an allocated block: the fill cannot reach it
    r = PG.fill_free(d, "DRAM", float("inf"))
    assert r["leak"]["free_before_fill"] is False and r["leak"]["covered"] is False


class FakeDev(FakeAlloc):
    def __init__(self):
        super().__init__(nb=4, size=1 << 16)
        self.stale = {0: True, 1: False}

    def poison_pool(self, value):
        self.log.append(("pool", value))
        return 7

    def scratch_stale(self, lane):
        return self.stale.get(lane, True)

    def poison_scratch(self, lane, value):
        self.log.append(("scratch", lane, value))


def test_schedule_kinds():
    d = FakeDev()
    p = PG.Poisoner(d, float("inf"), dram_every=3)
    p.before("chunk", lane=0, first_chunk=True)  # pool + DRAM + scratch (stale lane) + L1
    assert ("pool", float("inf")) in d.log and ("scratch", 0, float("inf")) in d.log
    assert set(p.stats["coverage"]) == {"DRAM", "L1"}  # the first fill of each kind: checked
    d.log.clear()
    p.before("chunk", lane=1, first_chunk=True)  # lane 1: the cache holds a verify: no scratch
    assert not any(x[0] == "scratch" for x in d.log)
    n_writes = lambda: sum(x[0] == "write" for x in d.log)  # noqa: E731
    d.log.clear()
    p.before("step")
    p.before("step")
    assert not any(x[0] == "pool" for x in d.log)
    w2 = n_writes()
    d.log.clear()
    p.before("step")  # every third step: DRAM + pool
    assert any(x[0] == "pool" for x in d.log) and n_writes() > w2 / 2
    d.log.clear()
    p.before("join_leave")
    assert any(x[0] == "pool" for x in d.log)
    assert p.stats["calls"] == {"chunk": 2, "step": 3, "join_leave": 1}
    assert p.stats["unfilled_max"] == {"DRAM": 0, "L1": 0}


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
    assert PG.compare(a, b) == {"same": True, "n": 0, "diff": [], "material": [], "n_material": 0}
    b["digests"]["replies"][1] = "cc"
    b["result"]["x"]["gen"][0] = 9
    c = PG.compare(a, b)
    assert not c["same"] and set(c["diff"]) == {"result/x/gen[0]", "digests/replies[1]"} == set(c["material"])
    # a tuple in this run equals the list the reference holds after its JSON round trip (pz1 21:32: every run differed)
    t = {"result": {"x": {"gen": [1, 2, 3], "verify": (4, 1)}}, "digests": {}}
    r = json.loads(json.dumps(t))
    assert PG.compare(r, t)["same"]
    # a difference outside tokens / emitted / ends / digests is a difference, but not material
    t["result"]["x"]["verify"] = (4, 2)
    c = PG.compare(r, t)
    assert not c["same"] and c["n_material"] == 0
    # a subset run (--parts replies) compares its parts only; a part it has and the reference lacks differs
    sub = {"result": {"x": {"gen": [1, 2, 3]}}, "digests": {}}
    a["result"]["y"] = {"gen": [4]}
    assert PG.compare(a, sub)["same"]
    sub["result"]["z"] = {"gen": [5]}
    assert PG.compare(a, sub)["diff"] == ["result/z"]


def test_the_planted_leak_is_the_gates_own(monkeypatch):
    """nothing in tt/ knows of it; it runs before each GDP step while it is installed, and not after"""
    for folder, _, files in os.walk(os.path.join(ROOT, "tt")):
        for f in files:
            if f.endswith((".py", ".rs", ".cpp", ".h")):
                text = open(os.path.join(folder, f)).read().lower()
                assert not any(x in text for x in ("planted_leak", "leak_test", "leak_dram", "pad_poison_gate")), (folder, f)
    from models.demos.blackhole.nc95.tt.fused import gdp_step

    log = []
    monkeypatch.setattr(gdp_step, "run", lambda P, x, y=0: log.append(("step", P, x, y)) or "out")
    real = gdp_step.run
    leak = PG.Leak("DRAM")
    monkeypatch.setattr(leak, "launch", lambda P: log.append(("leak", P)))
    leak.install()
    assert gdp_step.run("P", 1, y=2) == "out" and log == [("leak", "P"), ("step", "P", 1, 2)]
    leak.remove()
    assert gdp_step.run is real
    assert os.path.isfile(os.path.join(ROOT, "tools/kernels", os.path.basename(PG.Leak.SOURCE)))


def test_the_leak_stays_at_one_address(monkeypatch):
    blocks = [[(0, 4096), (1 << 20, 1 << 22)], [(0, 1 << 26)]]
    monkeypatch.setattr(PG, "free_blocks", lambda mesh, kind: blocks.pop(0))
    leak = PG.Leak("DRAM")
    at = leak.choose(None, None)
    assert at % PG.PAGE == 0 and 1 << 20 <= at and at + PG.PAGE <= (1 << 20) + (1 << 22)
    assert leak.choose(None, None) == at and len(blocks) == 1


def test_block_runs():
    bs = 64
    table = {0: 5, 1: 6, 2: 2, 3: 9}  # logical block -> physical block
    row = lambda g: table[g // bs] * bs + g % bs  # noqa: E731
    # blocks 0 and 1 are physically adjacent (5, 6): one run; 2 and 3 jump
    assert PG.block_runs(row, 32, 224, bs) == [(5 * bs + 32, 96), (2 * bs, 64), (9 * bs, 64)]
    assert PG.block_runs(row, 0, 32, bs) == [(5 * bs, 32)]
    assert sum(n for _, n in PG.block_runs(row, 96, 128, bs)) == 128


def test_pad_rows():
    assert PG.pad_rows(64, 0, 40) == list(range(40, 64))
    assert PG.pad_rows(64, 3, 64) == [0, 1, 2]
    assert PG.pad_rows(64, 2, 60) == [0, 1, 60, 61, 62, 63]


def test_zero_report():
    z = torch.zeros(1, 1, 64, 32, dtype=torch.bfloat16)
    assert PG.zero_report([("a", z), ("b", z.float())]) == {"checked": 2, "bad": []}
    y = z.clone()
    y[0, 0, 5, 3] = float("nan")
    y[0, 0, 6, 3] = -0.0  # a negative zero is a nonzero bit pattern: not "all zero"
    r = PG.zero_report([("a", z), ("b", y)])
    assert r["checked"] == 2 and r["bad"] == [{"at": "b", "nonzero": 2, "nonfinite": 1}]


class PlantDev:
    def __init__(self):
        self.log = []

    def plant_rows(self, t, rows, value):
        self.log.append(("plant", t.name, list(rows)))

    def pad_check(self, st, pos, F, nreal):
        self.log.append(("check", pos, F, nreal))
        return {"checked": 2, "bad": [{"at": "ik pad rows card 1", "nonzero": 1, "nonfinite": 1}] if pos == 64 else []}


class T:
    def __init__(self, name, rows):
        self.name, self.shape, self.dtype = name, (1, 1, rows, 32), "bf16"


def test_pad_plant_wraps_the_kvp_write(monkeypatch):
    from models.demos.blackhole.nc95.tt import dsa as D

    calls = []
    monkeypatch.setattr(D.DSALayer, "_write_rows_kvp", lambda self, st, pos, k, v, ki: calls.append((int(pos), k.name)))
    orig = D.DSALayer._write_rows_kvp
    d = PlantDev()
    p = PG.PadPlant(d)
    p.install()
    try:
        layer = object.__new__(D.DSALayer)
        mask = T("mask", 64)
        # a pass with pad rows: front 2, real to 40 of 64 -> planted in k, v, ik first, then the write, then the check
        layer._write_rows_kvp({"pv": object()}, D.PrefillPos(32, 40, 128, mask, 2), T("k", 64), T("v", 64), T("ik", 64))
        rows = [0, 1] + list(range(40, 64))
        assert d.log == [("plant", "k", rows), ("plant", "v", rows), ("plant", "ik", rows), ("check", 32, 64, 40)]
        assert calls == [(32, "k")]
        # every row real (no mask): untouched; a 1-row write: untouched
        d.log.clear()
        layer._write_rows_kvp({"pv": object()}, D.PrefillPos(0, 64, 128, None, 0), T("k", 64), T("v", 64), T("ik", 64))
        layer._write_rows_kvp({"pv": object()}, 7, T("k", 1), T("v", 1), T("ik", 1))
        assert d.log == [] and len(calls) == 3
        # front rows only (nreal == F): planted, no tail rows to check
        layer._write_rows_kvp({"pv": object()}, D.PrefillPos(32, 64, 128, mask, 3), T("k", 64), T("v", 64), T("ik", 64))
        assert [x[0] for x in d.log] == ["plant"] * 3
        # a nonzero pad row is recorded; an unpaged state is counted (the verdict refuses it)
        layer._write_rows_kvp({"pv": object()}, D.PrefillPos(64, 50, 128, mask, 0), T("k", 64), T("v", 64), T("ik", 64))
        layer._write_rows_kvp({}, D.PrefillPos(96, 50, 128, mask, 0), T("k", 64), T("v", 64), T("ik", 64))
        s = p.stats
        assert s["passes"] == 4 and s["unpaged"] == 1 and s["ik_pad_rows_checked"] == 24 + 14
        assert s["bad"] == [{"at": "ik pad rows card 1", "nonzero": 1, "nonfinite": 1, "pos": 64, "F": 64, "nreal": 50}]
        assert s["dtypes"] == {"k bf16 v bf16 ik bf16 mask bf16": 4}
    finally:
        p.remove()
    assert D.DSALayer._write_rows_kvp is orig


def test_null_block_default_checked_not_poisoned():
    import argparse

    src = open(PG.__file__).read()
    assert '"--poison-null"' in src and '"--no-null"' not in src
    assert "null_block=a.poison_null" in src
    for phase in ('null("open")', 'null("replies")', 'null("append")', 'null("follow")'):
        assert phase in src
    del argparse


def _fake_target(monkeypatch, digest="d0", tokens=(5, 6)):
    """main() on fakes: open / parts / digests / close, no device; every stream holds a tuple (as the served run)"""
    from models.demos.blackhole.nc95.tools import n52_target_ref as RF
    from models.demos.blackhole.nc95.tt import residency

    ids = [i for i, _, _ in RF.REPLIES] + ["capital", "math", "ctx8k"]
    monkeypatch.setattr(RF, "prompts_from", lambda path: {i: {"id": i, "tokens": list(range(40))} for i in ids})
    monkeypatch.setattr(PG.TR, "open_target", lambda a: ("mesh", SimpleNamespace(), SimpleNamespace(), {"open_s": 1}))
    monkeypatch.setattr(PG.TR, "close_target", lambda *x: None)
    monkeypatch.setattr(residency, "state", lambda m: SimpleNamespace(stats={}))

    def stream(i):
        return {"P": 40, "end": "len", "lane_end": 0, "gen": list(tokens), "raw": list(tokens), "verify": (3, 1),
                "emitted_per_step": [1, 1], "prefix": {"mode": "cold"}}

    def part(ids_):
        return {"d": {"mismatch": None}, "live_counts": [1], "streams": {i: stream(i) for i in ids_}}

    monkeypatch.setattr(PG, "run_part", lambda m, be, ps, a, plan, name, pz: (part([x[0] for x in plan]),
                                                                              [{"id": x[0], "tokens": [1], "gen": [2]} for x in plan]))
    def append(m, be, ps, a, done):
        for i in RF.APPEND:  # (as run_append: the appended prompts join the prompt set)
            ps[i + "+"] = {"id": i + "+", "tokens": [1, 2]}
        return part([i + "+" for i in RF.APPEND])

    monkeypatch.setattr(RF, "run_append", append)
    monkeypatch.setattr(PG, "run_follow", lambda m, be, ps, a, done, pz: (part(["own1", "cold"]), []))
    monkeypatch.setattr(PG, "gdp_digest", lambda m, be: [digest, "d1"])
    monkeypatch.setattr(PG, "kv_digest", lambda m, be: [{"pos": 3, "sha": "k" + digest, "held": True}])

    class Dev:
        def __init__(self, *a, **k):
            pass

        def null_check(self):
            return {"checked": 4, "bad": []}

    monkeypatch.setattr(PG, "Device", Dev)


def test_main_against_its_own_ref_is_same(monkeypatch, tmp_path):
    """the positive control of the comparison: the same run twice through main(), the second with --ref -> same"""
    _fake_target(monkeypatch)
    ref, out = tmp_path / "ref.json", tmp_path / "out.json"
    args = ["--prompts", "x", "--poison", "none"]
    assert PG.main(args + ["--out", str(ref)]) == 0
    assert PG.main(args + ["--out", str(out), "--ref", str(ref)]) == 0
    v = json.load(open(out))["verdict"]
    assert v["same_as_ref"] is True and v["null_zero"] is True
    # a changed state digest: a material difference
    _fake_target(monkeypatch, digest="d9")
    assert PG.main(args + ["--out", str(out), "--ref", str(ref)]) == 3
    c = json.load(open(out))["compare"]
    assert not c["same"] and c["n_material"] > 0 and all(d.startswith("digests") for d in c["material"])
    # changed tokens: material
    _fake_target(monkeypatch, tokens=(5, 7))
    assert PG.main(args + ["--out", str(out), "--ref", str(ref)]) == 3
    assert any(d.endswith("/gen[1]") for d in json.load(open(out))["compare"]["material"])
