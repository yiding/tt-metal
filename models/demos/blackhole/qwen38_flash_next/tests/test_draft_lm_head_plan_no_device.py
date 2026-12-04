# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D36: the drafter-only LM head switches (``draft_lm_head_plan``) and the drafter head lookup."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import DraftLMHeadPlan, draft_lm_head_plan
from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_v2 import drafter_lm_head, sampled_draft_head


def test_unset_shares_the_verify_head():
    assert draft_lm_head_plan({}) == DraftLMHeadPlan()


def test_dtype_fidelity_and_shadow():
    plan = draft_lm_head_plan(
        {
            "QWEN38_MTP_DRAFT_LM_HEAD_DTYPE": "bf4",
            "QWEN38_MTP_DRAFT_LM_HEAD_FIDELITY": "hifi2",
            "QWEN38_MTP_DRAFT_LM_HEAD_SHADOW": "BF8",
        }
    )
    assert plan.dtype == ttnn.bfloat4_b
    assert plan.fidelity == "HiFi2"
    assert plan.shadow_dtype == ttnn.bfloat8_b
    assert plan.shadow_fidelity is None


@pytest.mark.parametrize(
    "env",
    [
        {"QWEN38_MTP_DRAFT_LM_HEAD_DTYPE": "fp8"},
        {"QWEN38_MTP_DRAFT_LM_HEAD_FIDELITY": "HiFi5"},
        {"QWEN38_MTP_DRAFT_LM_HEAD_SHADOW": "int4"},
    ],
)
def test_bad_values_are_refused(env):
    with pytest.raises(ValueError):
        draft_lm_head_plan(env)


def test_drafter_head_lookup():
    verify_head, draft_head = object(), object()
    shared = SimpleNamespace(model_io=SimpleNamespace(lm_head=verify_head, draft_lm_head=verify_head))
    split = SimpleNamespace(model_io=SimpleNamespace(lm_head=verify_head, draft_lm_head=draft_head))
    legacy = SimpleNamespace(model_io=SimpleNamespace(lm_head=verify_head))
    assert drafter_lm_head(shared) is verify_head
    # D39: the copy serves only the sampled-draft twins' scope (tests/test_draft_head_sampled_no_device.py)
    assert drafter_lm_head(split) is verify_head
    with sampled_draft_head(split):
        assert drafter_lm_head(split) is draft_head
    assert drafter_lm_head(legacy) is verify_head
