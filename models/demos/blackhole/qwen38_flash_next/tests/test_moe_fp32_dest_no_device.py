# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The routed experts' ``moe_compute`` call accumulates in fp32 DEST (the user's decision (a)): the one argument the
call passes (math fidelity left to the op's default, LoFi, as measured)."""

from __future__ import annotations

from types import SimpleNamespace

from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module


def test_moe_compute_call_passes_the_dest_format(monkeypatch) -> None:
    """Every moe_compute call of the model (decode, chunks, slab blocks, MTP verify: all go through
    ``_moe_compute_call``) passes ``fp32_dest_acc_en=True``, and no math fidelity."""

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
    module = object.__new__(moe_module.Qwen38TTNNMoE)
    module.output_height_shard_dim, module.local_combine_output = 1, combine
    assert module._moe_compute_call("x", "indices", "scores", "mapping", "w0_w1", "w2") is combine
    ((kwargs,),) = (calls,)
    assert kwargs["fp32_dest_acc_en"] is True, kwargs
    assert "math_fidelity" not in kwargs, kwargs
    # the model reads only the combine output (slot 5): the op may skip writing slots 0-4
    assert kwargs["placement_outputs"] is False, kwargs
