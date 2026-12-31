# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N54 stage 2's serving limits (user 2026-12-25: the total-token limit = the pool minus the reserve,
2047 + 511 rows per stream): the shared pool's plan from --max-model-len, get_max_tokens_all_users with and without
NC95_KV_PAGED, the plugin's own additions on top of it, and the launcher's default length (unchanged without the
pool); coordinator S2 item 3: the pool size as its own launch value (NC95_KV_POOL_TOKENS) and the default maximum
context derived from it."""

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


def _serve_line(paged: bool, seqs: int, pool: int | None = None) -> str:
    if not Path(CHECKPOINT).is_dir() or not Path(VENV, "activate-q38fn.sh").is_file():
        pytest.skip("the launcher's env mode needs the checkpoint and the vLLM venv")
    # (N38: the launch settings this file's goldens hold fixed come out of the caller's environment, so that a suite
    # run with the cache or residency on compares the same lines: the expert cache adds tt.num_command_queues and the
    # pinned limit, residency the 192 MB region)
    env = {k: v for k, v in os.environ.items() if k not in (
        "NC95_KV_PAGED", core.POOL_TOKENS_ENV, "NC95_EXPERT_CACHE", "NC95_TRACE_RESIDENT", "NC95_TRACE_MB",
        "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES")}
    # (N38 default launch, 12-25: the launcher's defaults are the target set-up, the pool and the expert cache on; the
    # pool is set either way here and the cache held off, so these goldens compare the pool alone, as before)
    env["NC95_KV_PAGED"] = "1" if paged else "0"
    env["NC95_EXPERT_CACHE"] = "off"
    env["NC95_VLLM_VISION_DEVICE"] = "off"  # (on by default since 30 Dec 2026; these goldens are older)
    if pool is not None:
        env[core.POOL_TOKENS_ENV] = str(pool)
    p = subprocess.run(["bash", str(SERVE), "env", "--max-num-seqs", str(seqs)], env=env, capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    return next(x for x in p.stdout.splitlines() if x.startswith("serve:"))


# N54 S3a (user 2026-12-25): with the pool on, and only then, the launcher adds chunked prefill (8192-token chunks) and the
# 1:1 decode interleave; before S3a the pool changed nothing but the default length. The one-context step budget came with
# them and is there without the pool too since 31 Dec 2026 (pictures: test_vllm_images_launch_no_device)
CHUNK_FLAGS = "--enable-chunked-prefill --long-prefill-token-threshold 8192"  # (the step budget is there without the pool too)
INTERLEAVE = ', "decode_interleave_prefill_steps": 1, "decode_interleave_decode_steps": 1'


def _without_chunking(line: str) -> str:
    flags = " " + CHUNK_FLAGS
    assert line.count(flags) == 1, line
    line = line.replace(flags, "")
    q = re.sub(r'([",\s])', r"\\\1", INTERLEAVE)  # printf %q of the --additional-config JSON
    assert line.count(q) == 1, line
    line = line.replace(q, "")
    # the pool turns resident decode traces on and, since N38 (coordinator 12-25), their 192 MB trace region with them
    region = r"\"trace_region_size\":\ "
    assert line.count(region + str(192 << 20)) == 1, line
    return line.replace(region + str(192 << 20), region + str(64 << 20))


def test_the_launch_command_changes_only_with_the_pool_on():
    off1, off2 = _serve_line(False, 1), _serve_line(False, 2)
    assert "--max-model-len 262080" in off1 and "--max-model-len 131008" in off2  # today's defaults
    assert "chunked" not in off1 + off2 and "interleave" not in off1 + off2
    assert "--max-num-batched-tokens 262080" in off1 and "--max-num-batched-tokens 131008" in off2
    on2 = _serve_line(True, 2)
    assert "--max-model-len 262080" in on2 and "--max-num-batched-tokens 262080" in on2
    # nothing else differs: the default length and the approved chunked-prefill flags
    length = r"--max-(model-len|num-batched-tokens) \d+"
    assert re.sub(length, "", _without_chunking(on2)) == re.sub(length, "", off2)
    assert _without_chunking(_serve_line(True, 1)) == off1


# ---------------------------------------------------------------------------------- item 3: a fixed pool


@pytest.mark.parametrize("seqs", [2, 4])
@pytest.mark.parametrize("vb", [16, 64, 2048, None])
def test_a_fixed_pool_serves_its_default_length_within_its_reserves(seqs, vb):
    from models.demos.blackhole.nc95.tt.model import prefill_forms

    for pool in (core.TARGET_POOL_TOKENS, 262_144, 100_000):
        m = core.default_max_model_len(pool, seqs, 2, vb)
        plan = core.shared_pool_plan(m, seqs, 2, vb, pool=pool)
        assert plan["rows"] == -(-pool // 2048) * 2048
        assert plan["budget"] == S.vllm_budget(plan["blocks"] + 1, 2048, seqs, 2, prefill_forms(8192))
        for real in ((vb,) if vb else (16, 64, 2048)):
            account = _plugin_account(plan["max_tokens_all_users"], seqs, real)
            assert m + 3 <= account <= plan["budget"], (pool, m, account, plan)
        if m < core.MAX_CTX - core.HEADROOM:  # not capped: one more row does not fit
            with pytest.raises(core.NC95VLLMError, match="does not fit the .*-row KV pool"):
                core.shared_pool_plan(m + 1, seqs, 2, vb, pool=pool)


def test_the_target_pool_default_length_is_one_streams_cap():
    assert core.default_max_model_len(524_288, 2, 2) == core.default_max_model_len(524_288, 4, 2) == 262_080
    assert core.default_max_model_len(262_144, 2, 2) == 262_144 - 2 * 2558 - 3 * 2048 - 3
    plan = core.shared_pool_plan(262_080, 4, 2, 16, pool=524_288)
    assert plan["blocks"] == 256 and plan["budget"] == 524_288 - 4 * 2558 and plan["lane_rows"] == 262_144


def test_pool_tokens_is_read_from_the_launch_and_refuses_less_than_a_block():
    assert core.pool_tokens({}) is None and core.pool_tokens({core.POOL_TOKENS_ENV: " 524288 "}) == 524_288
    with pytest.raises(core.NC95VLLMError, match="at least one 2048-row block"):
        core.pool_tokens({core.POOL_TOKENS_ENV: "100"})


def test_get_max_tokens_all_users_follows_the_fixed_pool(monkeypatch):
    monkeypatch.setenv("NC95_KV_PAGED", "1")
    monkeypatch.setattr(core, "vllm_block_size", lambda: 16)
    monkeypatch.setenv(core.POOL_TOKENS_ENV, "524288")
    got = core.NC95VLLMAdapter.get_max_tokens_all_users(max_model_len=262_080, max_num_seqs=2)
    assert got == 524_288 - 2 * 2558 - 3 * 16
    one = core.NC95VLLMAdapter.get_max_tokens_all_users(max_model_len=262_080, max_num_seqs=1)
    monkeypatch.delenv(core.POOL_TOKENS_ENV)
    assert one == core.NC95VLLMAdapter.get_max_tokens_all_users(max_model_len=262_080, max_num_seqs=1)  # B=1: S1


def test_the_launcher_default_length_is_the_pools():
    for pool in (262_144, 300_000, 524_288):
        line = _serve_line(True, 2, pool)
        assert f"--max-model-len {core.default_max_model_len(pool, 2, 2)} " in line + " ", (pool, line)
    assert _serve_line(False, 2, 524_288) == _serve_line(False, 2)  # no pool switch: the variable changes nothing
    # one stream: the S1 lane, as before (plus S3a's chunked-prefill flags, which come with the pool)
    assert _without_chunking(_serve_line(True, 1, 524_288)) == _serve_line(False, 1)


# N54 S3b (coordinator 12-25): 3-4 streams come only with the pool; a launch without it, at 1 or 2 streams, keeps
# today's flags and limits byte for byte. The serve lines below are the launcher's before S3b (2ed92d7b), with the
# view's directory (from the checkpoint's hash) as VIEW, and the step budget of one context (31 Dec 2026, see above).
SERVE_NOPOOL = (
    "serve: vllm serve VIEW --config-format hf --tokenizer VIEW --tokenizer-mode mistral --max-model-len N_LEN "
    "--max-num-seqs N_SEQS --no-enable-prefix-caching --speculative-config "
    r"\{\"method\":\ \"mtp\"\,\ \"num_speculative_tokens\":\ 2\} --max-num-batched-tokens N_LEN --generation-config auto --reasoning-parser mistral "
    "--tool-call-parser mistral --enable-auto-tool-choice --host 127.0.0.1 --additional-config "
    r"\{\"tt\":\ \{\"l1_small_size\":\ 24576\,\ \"trace_region_size\":\ 67108864\,\ \"sample_on_device_mode\":\ "
    r"\"all\"\,\ \"worker_l1_size\":\ 1394752\}\}")


@pytest.mark.parametrize("seqs,n", [(1, 262080), (2, 131008)])
def test_a_launch_without_the_pool_keeps_todays_flags(seqs, n, monkeypatch):
    # today's launch: every switch unset (the suite's switches-on run sets NC95_TRACE_RESIDENT=1: a 192 MB region)
    for k in ("NC95_VLLM_PARSERS", "NC95_VLLM_MTP", "NC95_SPEC_DEPTH", "NC95_VLLM_PREFIX_CACHE", "NC95_MAX_MODEL_LEN",
              "NC95_TRACE_RESIDENT", "NC95_TRACE_MB", "NC95_KERNEL_CONFIG_EXTRA_KIB"):
        monkeypatch.delenv(k, raising=False)
    line = _serve_line(False, seqs)
    view = re.search(r"vllm serve (\S+) ", line).group(1)
    assert line.replace(view, "VIEW") == SERVE_NOPOOL.replace("N_LEN", str(n)).replace("N_SEQS", str(seqs))
