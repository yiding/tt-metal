# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The check tools check what they say: one that is about the expert cache ends if no loaded layer is cached, and one that opens one card never asks for the
gather of two cards' rows (both had happened, 29 Dec)."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95 import config as C
from models.demos.blackhole.nc95.tools import common, n38_probe_check
from models.demos.blackhole.nc95.tt import expert_cache as EC

TOOLS = Path(common.__file__).parent


def _model(blocks, **env):
    """as model.py and CachePath.__init__ have it: the cached layers among the loaded blocks"""
    d = C.load_dims()
    config = EC.config_from_env({"NC95_" + k: v for k, v in env.items()})
    if config is None:
        return SimpleNamespace(d=d, cache_path=None)
    at = EC.moe_blocks(d.blocks)
    return SimpleNamespace(d=d, cache_path=SimpleNamespace(order=config.cached, layers={o: "layer" for o in config.cached if blocks is None or at[o] in blocks}))


def test_a_check_of_the_cache_needs_a_cached_layer(monkeypatch):
    monkeypatch.delenv(EC.PROBE_ENV, raising=False)
    for blocks, env in ((None, {}), ([14], {}), ([3, 14], {}), ([10], {"EXPERT_CACHE_RESIDENT": "none"}), ([10], {"EXPERT_CACHE": "85"})):
        m = _model(blocks, **{"EXPERT_CACHE": "on", **env})
        assert common.require_cached(m) is m.cache_path
    for blocks in ([10], [3, 10], [0, 2, 3, 4]):  # resident with 128 slots
        with pytest.raises(SystemExit, match=r"no loaded block has a cached layer.*\[14, 15, 17"):
            common.require_cached(_model(blocks, EXPERT_CACHE="on"))
    assert common.require_cached(_model([10])) is None  # the cache off: the other arm
    monkeypatch.setenv(EC.PROBE_ENV, "1")
    with pytest.raises(SystemExit, match="the expert cache is off"):
        common.require_cached(_model([10]))


def test_a_capture_is_not_a_replay():
    """a traced run that only captured (the eager calls, which the replayer counts too) has made no cut of its own"""
    cp = SimpleNamespace(eager_cuts=14, replayer=SimpleNamespace(counters=SimpleNamespace(cuts=14)))
    assert n38_probe_check._cuts(cp) == {"eager": 14, "trace": 0} and n38_probe_check._cuts(None) is None
    cp.replayer.counters.cuts += 28
    assert n38_probe_check._cuts(cp) == {"eager": 14, "trace": 28}


def test_the_blocks_that_docstrings_name_for_the_cache_are_cached():
    named = 0
    for f in sorted(TOOLS.glob("*.py")):
        text = (ast.get_docstring(ast.parse(f.read_text())) or "").replace("\\\n", " ")
        for line in text.splitlines():
            if m := re.search(r"EXPERT_CACHE=(on|\d+)\b.*--blocks ((?:\d+[ ,]?)+)", line):
                assert _model([int(b) for b in re.split(r"[ ,]+", m[2].strip())], EXPERT_CACHE=m[1]).cache_path.layers, (f.name, line)
                named += 1
    assert named


def gathers_on_one_card(source: str) -> list:
    """the lines of a tool that opens one card and asks for both cards' rows: dsmm.linear and experts_slots with rows, linear_ar, a gather, or a number of cards set by hand"""
    tree = ast.parse(source)
    name = lambda f: f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)  # noqa: E731
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    if not any(name(c.func) == "open_mesh" and c.args and isinstance(c.args[0], ast.Constant) and c.args[0].value == 1 for c in calls):
        return []
    true = lambda c, key: any(k.arg == key and not (isinstance(k.value, ast.Constant) and not k.value.value) for k in c.keywords)  # noqa: E731
    bad = [c.lineno for c in calls if name(c.func) == "linear_ar" or name(c.func) in ("linear", "experts_slots") and true(c, "rows") or true(c, "gather")]
    targets = [t for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets]
    return sorted(bad + [t.lineno for t in targets for t in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(t, ast.Attribute) and t.attr == "tp" and name(t.value) == "ops"])


def test_tools_with_one_card_never_gather():
    # what n39_rows_check had
    assert gathers_on_one_card("mesh = R.open_mesh(1)\nyr = dsmm.linear(x, w, plan, rows=True)\ntp0, ops.tp = ops.tp, 2\nvia = ops.linear_ar(x, w, parts=True)\n") == [2, 3, 4]
    assert gathers_on_one_card("mesh = R.open_mesh(1)\ny = ar_rows.unshard(p)\no = experts_idx.run(rows_out=True, gather=False)") == []
    assert gathers_on_one_card("mesh = R.open_mesh(2)\ny = ar_rows.unshard(p, gather=True)") == []
    found = {f.name: lines for f in sorted(TOOLS.glob("*.py")) if (lines := gathers_on_one_card(f.read_text()))}
    assert not found, found
