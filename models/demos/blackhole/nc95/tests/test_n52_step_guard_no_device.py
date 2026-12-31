# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 step guard: a folding speculative decoder's step (N29: the commit folded into the next verify) must run inside
step(), which settles the GDP states before and marks the folded commit row pending after. A bare _step /
_step_sampled call skips both, and the next state user folds a stale abuf row (the gs "code" mismatch, 12-25:
tools/n52_greedy_steps.py called _step_sampled directly). The decoders raise on the host instead."""

from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import decode as D  # noqa: E402
from models.demos.blackhole.nc95.tt import gdp  # noqa: E402
from models.demos.blackhole.nc95.tt import lanes as LN  # noqa: E402

CASES = [  # (class, bare call args, step args)
    (D.SpecDecoder, (5, [1, 2], 10), (5, [1, 2], 10)),
    (LN.LaneSpecDecoder, ([5, 6], [[1, 2], [3, 4]], [10, 20]), ([5, 6], [[1, 2], [3, 4]], [10, 20])),
]


def _fake(cls, fold):
    d = object.__new__(cls)
    d.fold, d.dev, d.ctl = fold, True, SimpleNamespace(name="ctl")
    d.gdp = [[{"fused": True}]] if cls is LN.LaneSpecDecoder else [{"fused": True}]
    # N54 S2: step() first grows each lane's blocks (model.kv_grow: a no-op without a shared pool)
    d.m, d.k, d.st, d.states = SimpleNamespace(kv_grow=lambda st, end: None), 2, {}, [{}, {}]
    return d


@pytest.fixture
def calls(monkeypatch):
    got = []
    monkeypatch.setattr(gdp, "settle", lambda states, keep=None: got.append(("settle", keep)))
    monkeypatch.setattr(gdp, "mark_pending", lambda ctl, groups: got.append(("mark_pending", ctl)))
    return got


@pytest.mark.parametrize("cls,args,_", CASES)
@pytest.mark.parametrize("bare", ["_step", "_step_sampled"])
def test_bare_step_of_folding_decoder_raises(cls, args, _, bare, calls):
    d = _fake(cls, fold=True)
    with pytest.raises(RuntimeError, match="through step"):
        if bare == "_step":
            getattr(cls, bare)(d, *args)
        else:
            getattr(cls, bare)(d, *args, None)
    assert calls == []  # raised before any device or state work


@pytest.mark.parametrize("cls,_,args", CASES)
def test_step_runs_inside_the_wrapper(cls, _, args, calls):
    d = _fake(cls, fold=True)
    seen = []

    def inner(self, *a, **kw):
        self._wrapped()  # the guard, as the real _step / _step_sampled call it
        seen.append(self._in_step)
        calls.append(("inner", None))
        return "out"

    d._step = inner.__get__(d)
    assert cls.step(d, *args) == "out"
    assert seen == [True] and not d._in_step
    assert [c[0] for c in calls] == ["settle", "inner", "mark_pending"]
    assert calls[0][1] is d.ctl and calls[2][1] is d.ctl


@pytest.mark.parametrize("cls,_,args", CASES)
def test_step_flag_cleared_on_error(cls, _, args, calls):
    d = _fake(cls, fold=True)

    def boom(self, *a, **kw):
        raise ValueError("x")

    d._step = boom.__get__(d)
    with pytest.raises(ValueError):
        cls.step(d, *args)
    assert not d._in_step
    with pytest.raises(RuntimeError, match="through step"):
        d._wrapped()  # a later bare call still raises


@pytest.mark.parametrize("cls,_,__", CASES)
def test_non_folding_decoder_not_guarded(cls, _, __):
    d = _fake(cls, fold=False)
    assert d._wrapped() is None  # no folded row to leave stale


def test_greedy_tool_goes_through_the_wrapper():
    """tools/n52_greedy_steps.py: no bare _step / _step_sampled call outside its step_s wrapper"""
    import ast
    from pathlib import Path

    src = Path(D.__file__).parent.parent / "tools" / "n52_greedy_steps.py"
    tree = ast.parse(src.read_text())
    bad = []
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name != "step_s":
            for n in ast.walk(fn):
                if isinstance(n, ast.Attribute) and n.attr in ("_step", "_step_sampled"):
                    bad.append((fn.name, n.lineno))
    assert bad == []


# ------------------------------------------------------------------------------------------- marks kept between steps
def test_skipped_settles_and_marks_change_nothing(monkeypatch):
    """Random steps of decoders that share the lanes' states (each lane's own, the first n lanes'), with settles of other
    users (a reset, a swap) in between: the commits run, the buffers reset and every state's mark are those of settle and
    mark_pending called in full each time. Repeated steps of one decoder skip both."""
    import random

    from models.demos.blackhole.nc95.tt.fused import gdp_commit

    rng = random.Random(1)
    ops = [None if rng.random() < 0.1 else rng.randrange(7) if rng.random() < 0.3 else 6 for _ in range(600)]

    def run(marked):
        log, skips = [], 0
        monkeypatch.setattr(gdp, "marked", marked)
        monkeypatch.setattr(gdp_commit, "run", lambda sts, words, abuf: log.append((abuf, [s["name"] for s in sts], words)))
        states = [[gdp.GDPState(name=(l, i)) for i in range(5)] for l in range(4)]
        decs = []
        for lanes in [[l] for l in range(4)] + [list(range(n)) for n in (2, 3, 4)]:
            ctl = SimpleNamespace(abuf=str(lanes))
            ctl.reset_abuf = lambda ctl=ctl: log.append((ctl.abuf, "reset"))
            decs.append((ctl, [states[l] for l in lanes]))
        for op in ops:
            if op is None:
                gdp.settle(states[2])
            else:
                ctl, lanes = decs[op]
                if gdp.marked(ctl, lanes):
                    skips += 1
                else:
                    gdp.settle([s for g in lanes for s in g], keep=ctl)
                gdp.mark_pending(ctl, lanes)
                assert all(dict.get(s, "pend") is ctl for g in lanes for s in g)
            log.append([getattr(dict.get(s, "pend"), "abuf", None) for g in states for s in g])
        return log, skips

    real = gdp.marked
    log, skips = run(real)
    full, none = run(lambda ctl, lanes: False)
    assert log == full and skips > 200 and none == 0 and sum(isinstance(e, tuple) for e in log) > 100


# ------------------------------------------------------------------------------------------- kind merge (a)
@pytest.mark.parametrize("cls,args,_", CASES)
@pytest.mark.parametrize("given", ["none", "greedy"])
def test_greedy_step_is_the_sampled_unit(cls, args, _, given):
    """N52 kind merge: on the device accept path a greedy step is _step_sampled with GREEDY words (key "step_s")"""
    from models.demos.blackhole.nc95.tt.sampling import GREEDY

    d = _fake(cls, fold=False)
    d.B = 2
    got = []
    d._step_sampled = lambda *a: got.append(a) or "s"
    lanes = cls is LN.LaneSpecDecoder
    params = None if given == "none" else ([GREEDY, None] if lanes else GREEDY)
    assert cls._step(d, *args, params) == "s"
    (call,) = got
    assert call[:3] == args
    assert (call[3] == [GREEDY, GREEDY]) if lanes else (call[3] is GREEDY)


@pytest.mark.parametrize("cls", [D.SpecDecoder, LN.LaneSpecDecoder])
def test_no_greedy_device_step_key(cls):
    """the greedy device units and their "step" / "verify" / "draft" / "chain" device keys are gone (host accept keeps
    its own verify / draft / chain units)"""
    import inspect

    for gone in ("_step_emb", "_step_dev", "_step_units", "_verify_dev", "_draft_dev", "_chain_dev"):
        assert not hasattr(cls, gone), gone
    assert '("step", ' not in inspect.getsource(cls)
