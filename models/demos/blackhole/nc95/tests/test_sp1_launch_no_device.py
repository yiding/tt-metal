# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and SP1 (short prompts prefilled together, cached chunks skipped): on by default where they can work (paged pool, two streams or more, a plugin that knows them); 0 is the way back and changes only the
switches; a value given by hand wins; the launch line says what is on, and why not.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_sp1_launch_no_device.py
"""

import pytest

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch
from models.demos.blackhole.nc95.tools.nc95_vllm_core import JOIN_ENV, JOIN_TOKENS_ENV, SKIP_ENV

BOTH = (JOIN_ENV, SKIP_ENV)
UNSET = {JOIN_ENV: "", SKIP_ENV: "", JOIN_TOKENS_ENV: "", "NC95_GDP_STEP_RUST": 0, "NC95_KV_PAGED": "", "NC95_VLLM_MTP": ""}  # empty counts as not set


def switches(summary, env):
    assert f"short prompts together {env[JOIN_ENV]}, cached chunks skipped {env[SKIP_ENV]}" in summary
    return env[JOIN_ENV] + env[SKIP_ENV]


@pytest.fixture
def plugin(tmp_path):
    """a plugin source folder; with new=False one from before SP1"""

    def make(new=True):
        d = tmp_path / ("new" if new else "old") / "vllm_tt_plugin"
        d.mkdir(parents=True)
        for f in ("__init__", *(("prefill_join", "prefill_hint") if new else ())):
            (d / f"{f}.py").write_text("")
        return {"NC95_VLLM_PLUGIN_SRC": d.parent}

    return make


def test_on_by_default_and_0_changes_only_the_switches(plugin):
    src = plugin()
    p, summary, env, serve = _launch(**{**UNSET, **src})
    assert p.returncode == 0, p.stderr[-2000:]
    assert switches(summary, env) == "11"
    p, summary, back, serve0 = _launch(**{**UNSET, **src, JOIN_ENV: 0, SKIP_ENV: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert switches(summary, back) == "00" and serve0 == serve
    assert {k: v for k, v in env.items() if k not in BOTH} == {k: v for k, v in back.items() if k not in BOTH}
    p, summary, env, _ = _launch(**{**UNSET, **src, JOIN_ENV: 0})  # each has its own
    assert p.returncode == 0 and switches(summary, env) == "01"


def test_off_where_they_cannot_work(plugin):
    old = plugin(new=False)
    p, summary, env, _ = _launch(**{**UNSET, **old})
    assert p.returncode == 0, p.stderr[-2000:]
    assert switches(summary, env) == "00" and "it needs q38fn/prefill-join-plugin" in summary
    p, summary, env, _ = _launch(**{**UNSET, **old, JOIN_ENV: 1})  # by hand: kept, and the line still says what is missing
    assert p.returncode == 0 and switches(summary, env) == "10" and "it needs q38fn/prefill-join-plugin" in summary
    new = plugin()
    p, summary, env, _ = _launch(**{**UNSET, **new, "NC95_KV_PAGED": 0})
    assert p.returncode == 0 and switches(summary, env) == "00" and "needs the paged pool" in summary
    p, summary, env, _ = _launch(**{**UNSET, **new, "NC95_VLLM_MTP": 0})
    assert p.returncode == 0 and switches(summary, env) == "00" and "one stream" in summary


@pytest.mark.parametrize("name", BOTH)
def test_other_values_are_refused(plugin, name):
    p, *_ = _launch(**{**UNSET, **plugin(), name: 2})
    assert p.returncode == 2 and f"{name} must be 0 or 1" in p.stderr
