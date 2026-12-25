# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 stage 2's serving limits (user 2026-12-25: the total-token limit = the pool minus the reserve,
2047 + 511 rows per stream): the shared pool's plan from --max-model-len, get_max_tokens_all_users with and without
NC95_KV_PAGED, the plugin's own additions on top of it, and the launcher's default length (unchanged without the
pool)."""

from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import paged_pool as S


def test_the_reserve_is_the_pools_stream_slack():
    from models.demos.blackhole.nc95.tt.model import prefill_forms

    forms = prefill_forms(8192)
    assert core.PAD_ROWS == S.max_pad(forms) == 511
    assert core.stream_reserve(2) == S.stream_slack(core.POOL_BLOCK_ROWS, 2, forms) == 2047 + 511
    from models.demos.blackhole.nc95.tt import paged as P

    assert core.POOL_BLOCK_ROWS == P.BLOCK_ROWS


def _plugin_account(max_tokens, seqs, vb):
    """what the plugin turns get_max_tokens_all_users into (worker.py: + max(block_size, 1) per sequence, rounded up
    to vLLM blocks): the tokens vLLM's account may hold"""
    return math.ceil((max_tokens + max(vb, 1) * seqs) / vb) * vb


@pytest.mark.parametrize("seqs", [1, 2])
@pytest.mark.parametrize("max_len", [8192, 131008, 262080])
@pytest.mark.parametrize("vb", [16, 32, 64, 2048])
def test_vllms_account_fits_the_pool_less_its_reserves(seqs, max_len, vb):
    from models.demos.blackhole.nc95.tt.model import prefill_forms

    for known in (vb, None):  # the block size known at sizing time, or not (the pool block assumed)
        plan = core.shared_pool_plan(max_len, seqs, 2, known)
        assert plan["budget"] == S.vllm_budget(plan["blocks"] + 1, core.POOL_BLOCK_ROWS, seqs, 2, prefill_forms(8192))
        account = _plugin_account(plan["max_tokens_all_users"], seqs, vb)
        assert account <= plan["budget"], (plan, account)
        assert account >= max_len + 3  # one request at full length plus the verify lookahead
        assert plan["lane_rows"] >= max_len + core.HEADROOM and plan["lane_rows"] % 32 == 0


def test_the_pool_at_262k_two_streams_is_about_todays_two_lanes():
    plan = core.shared_pool_plan(262080, 2, 2, 16)
    flat = 2 * core.max_ctx_for(131008, 2)
    assert plan["rows"] - flat < 4 * core.POOL_BLOCK_ROWS  # a few blocks of reserve over 2 x 131k
    assert plan["lane_rows"] == 262144  # either stream may reach the B=1 length


def test_a_lane_longer_than_the_b1_limit_is_refused():
    with pytest.raises(core.NC95VLLMError, match="allows 262144 per stream"):
        core.shared_pool_plan(262144, 2, 2)


def test_get_max_tokens_all_users_follows_the_pool_switch(monkeypatch):
    monkeypatch.delenv("NC95_KV_PAGED", raising=False)
    monkeypatch.setattr(core, "vllm_block_size", lambda: 16)
    old = core.NC95VLLMAdapter.get_max_tokens_all_users(max_model_len=131008, max_num_seqs=2)
    assert old == 131008 * 2 + 3 * 2  # today's rule, unchanged
    monkeypatch.setenv("NC95_KV_PAGED", "1")
    new = core.NC95VLLMAdapter.get_max_tokens_all_users(max_model_len=262080, max_num_seqs=2)
    assert new == core.shared_pool_plan(262080, 2, 2, 16)["max_tokens_all_users"]


SERVE = Path(__file__).resolve().parents[1] / "tools" / "nc95_vllm_serve.sh"
CHECKPOINT = os.environ.get("NC95_CHECKPOINT", "/data/models/NemoChonk-Nano-95B-A7B-Preview")
VENV = os.environ.get("NC95_VLLM_VENV", "/data/venvs/vllm-q38fn")


def _serve_line(paged: bool, seqs: int) -> str:
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    env = {k: v for k, v in os.environ.items() if k != "NC95_KV_PAGED"}
    if paged:
        env["NC95_KV_PAGED"] = "1"
    p = subprocess.run(["bash", str(SERVE), "env", "--max-num-seqs", str(seqs)], env=env, capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    return next(x for x in p.stdout.splitlines() if x.startswith("serve:"))


def test_the_launch_command_changes_only_with_the_pool_on():
    off1, off2 = _serve_line(False, 1), _serve_line(False, 2)
    assert "--max-model-len 262080" in off1 and "--max-model-len 131008" in off2  # today's defaults
    on2 = _serve_line(True, 2)
    assert "--max-model-len 262080" in on2
    assert re.sub(r"--max-model-len \d+", "", on2) == re.sub(r"--max-model-len \d+", "", off2)  # nothing else differs
    assert _serve_line(True, 1) == off1
