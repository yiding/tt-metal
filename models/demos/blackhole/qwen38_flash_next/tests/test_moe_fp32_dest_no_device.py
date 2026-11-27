# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The routed experts' ``moe_compute`` call accumulates in fp32 DEST by default (the user's decision (a)), and
``QWEN38_MOE_FP32_DEST=0`` restores the bf16 DEST call: the switch's parsing and the one argument the call passes (math
fidelity left to the op's default, LoFi, as measured)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module


@pytest.mark.parametrize(
    "environ, expected",
    [({}, True), ({"QWEN38_MOE_FP32_DEST": ""}, True), ({"QWEN38_MOE_FP32_DEST": "1"}, True),
     ({"QWEN38_MOE_FP32_DEST": "0"}, False), ({"QWEN38_MOE_FP32_DEST": " 0 "}, False)],
)  # fmt: skip
def test_moe_fp32_dest_switch_defaults_on(environ, expected) -> None:
    assert moe_module.moe_fp32_dest_from_env(environ) is expected


@pytest.mark.parametrize("value", ["2", "yes", "true", "off"])
def test_moe_fp32_dest_switch_rejects_other_values(expect_error, value) -> None:
    with expect_error(ValueError, "QWEN38_MOE_FP32_DEST must be 0 or 1"):
        moe_module.moe_fp32_dest_from_env({"QWEN38_MOE_FP32_DEST": value})


def test_moe_fp32_dest_is_the_process_setting() -> None:
    assert moe_module.MOE_FP32_DEST is moe_module.moe_fp32_dest_from_env()


@pytest.mark.parametrize("fp32_dest", [True, False])
def test_moe_compute_call_passes_the_dest_format(monkeypatch, fp32_dest: bool) -> None:
    """Every moe_compute call of the model (decode, chunks, slab blocks, MTP verify: all go through
    ``_moe_compute_call``) passes ``fp32_dest_acc_en`` as the process setting says, and no math fidelity."""

    calls = []
    combine = SimpleNamespace(tensor_id=7, name="combine")

    def moe_compute(*args, **kwargs):
        calls.append(kwargs)
        return [SimpleNamespace(tensor_id=index, name=f"out{index}") for index in range(5)] + [combine]

    monkeypatch.setattr(
        moe_module,
        "ttnn",
        SimpleNamespace(
            DRAM_MEMORY_CONFIG="dram",
            deallocate=lambda tensor: None,
            experimental=SimpleNamespace(moe_compute=moe_compute),
        ),
    )
    monkeypatch.setattr(moe_module.fused.program, "stamp_topology", lambda tensor, reference: None)
    monkeypatch.setattr(moe_module, "MOE_FP32_DEST", fp32_dest)
    module = object.__new__(moe_module.Qwen38TTNNMoE)
    module.output_height_shard_dim, module.local_combine_output = 1, combine
    assert module._moe_compute_call("x", "indices", "scores", "mapping", "w0_w1", "w2") is combine
    ((kwargs,),) = (calls,)
    assert kwargs["fp32_dest_acc_en"] is fp32_dest, kwargs
    assert "math_fidelity" not in kwargs, kwargs
    # the model reads only the combine output (slot 5): the op may skip writing slots 0-4
    assert kwargs["placement_outputs"] is False, kwargs
