# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and NC95_VLLM_PARSER_CACHE: 1 by default, 0 changes only the switch, named in the launch line.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_parser_table_launch_no_device.py
"""

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch

ENV, SHIM = "NC95_VLLM_PARSER_CACHE", "NC95_VLLM_MISTRAL_COMPAT"
UNSET = {ENV: "", SHIM: "", "NC95_VLLM_PLUGIN_SRC": "", "NC95_GDP_STEP_RUST": 0}  # empty counts as not set


def test_on_by_default_and_0_changes_only_the_switch():
    p, summary, env, serve = _launch(**UNSET)
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[ENV] == "1" and "parser table 1 (built once for all chats)" in summary
    assert "; plugin /data/q38fn-ws/plugin-nc95/src; " in summary
    p, summary, back, serve0 = _launch(**{**UNSET, ENV: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert back[ENV] == "0" and "parser table 0 (" in summary and serve0 == serve
    assert {k: v for k, v in env.items() if k != ENV} == {k: v for k, v in back.items() if k != ENV}


def test_off_without_the_shim():
    p, summary, env, _ = _launch(**{**UNSET, SHIM: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[ENV] == "0" and "parser table 0 (NC95_VLLM_MISTRAL_COMPAT=0" in summary


def test_other_values_are_refused():
    p, *_ = _launch(**{**UNSET, ENV: 2})
    assert p.returncode == 2 and f"{ENV} must be 0 or 1" in p.stderr
