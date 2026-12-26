# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95_vllm_serve.sh and tt-metal's shared kernel cache: on by default; TT_METAL_SHARE_KERNEL_CACHE=0 is the way back and
changes only the switch; the launch line says which.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_share_kernel_cache_launch_no_device.py
"""

from models.demos.blackhole.nc95.tests.test_gdp_rust_launch_no_device import _launch

SWITCH = "TT_METAL_SHARE_KERNEL_CACHE"


def test_on_by_default_and_0_changes_only_the_switch():
    p, summary, env, serve = _launch(NC95_GDP_STEP_RUST=0, **{SWITCH: ""})  # empty counts as not set
    assert p.returncode == 0, p.stderr[-2000:]
    assert env[SWITCH] == "1" and "compiled kernels shared between checkouts" in summary and f"{SWITCH}=1" in summary
    p, summary, back, serve0 = _launch(NC95_GDP_STEP_RUST=0, **{SWITCH: 0})
    assert p.returncode == 0, p.stderr[-2000:]
    assert back[SWITCH] == "0" and f"compiled kernels per checkout ({SWITCH}=0)" in summary and serve0 == serve
    assert {k: v for k, v in env.items() if k != SWITCH} == {k: v for k, v in back.items() if k != SWITCH}


def test_other_values_are_refused():
    p, *_ = _launch(NC95_GDP_STEP_RUST=0, **{SWITCH: 2})
    assert p.returncode == 2 and f"{SWITCH} must be 0 or 1" in p.stderr
