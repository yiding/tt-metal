# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""fp32 router logits (``fused/router_tail.FP32_LOGITS``, per model: the second model only): off, every router linear is called
exactly as before (no dtype argument) and the slab widens its bf16 logits; on, every router linear outputs fp32 and the
slab's widening typecast is gone. The device side (the fp32 router linear and every top-k on its output) is
``test_router_tail_device.test_router_tail_on_fp32_router_logits`` and ``test_moe_fused_model_device``."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.manifests import ACTIVE_MANIFEST
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail


def test_fp32_router_logits_per_model_defaults() -> None:
    # on for the second model only, and only with the tree form (the softmax-first chain ranks TF32 values)
    assert router_tail.FP32_LOGITS_MODELS == frozenset({"qwen4-35b-a3b"})
    assert router_tail.FP32_LOGITS_MODELS <= router_tail.TOPK_FIRST_MODELS
    assert router_tail.TOPK_FIRST_MODELS == frozenset({"qwen38-flash-next", "qwen4-35b-a3b"})
    assert router_tail.FP32_LOGITS is (ACTIVE_MANIFEST.key in router_tail.FP32_LOGITS_MODELS)
    assert router_tail.TOPK_FIRST is (ACTIVE_MANIFEST.key in router_tail.TOPK_FIRST_MODELS)
    bare = object.__new__(moe_module.Qwen38TTNNMoE)  # the no-device tests' bare instances: the bf16 router
    assert bare.router_fp32_logits is False and dict(bare._router_out) == {}


def _router_linear_calls(function) -> list[ast.Call]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and any(
            isinstance(arg, ast.Attribute) and arg.attr == "router" and ast.unparse(arg) == "self.weights.router"
            for arg in node.args
        ):
            calls.append(node)
    return calls


@pytest.mark.parametrize("method", ["_route", "_dense_composite", "_slab_router_logits"])
def test_every_router_linear_takes_the_router_output_arguments(method) -> None:
    """Each of the MoE's router linears (decode / long chunk, the dense composite, the slab and the row groups) passes
    ``**self._router_out`` and nothing else that could change its output format."""

    calls = _router_linear_calls(getattr(moe_module.Qwen38TTNNMoE, method))
    assert len(calls) == 1, (method, [ast.unparse(c) for c in calls])
    (call,) = calls
    starred = [kw for kw in call.keywords if kw.arg is None]
    assert [ast.unparse(kw.value) for kw in starred] == ["self._router_out"], ast.unparse(call)
    assert not any(kw.arg == "dtype" for kw in call.keywords), ast.unparse(call)


def test_no_other_router_linear_in_the_moe() -> None:
    source = inspect.getsource(moe_module)
    assert source.count("self.weights.router,") == 3, "a new router linear must take **self._router_out"


@pytest.mark.parametrize("fp32", [False, True])
def test_slab_router_logits_widen_only_bf16(monkeypatch, fp32) -> None:
    calls = []

    def prefill_linear(activation, weight, program_config, *, compute_kernel_config, **kwargs):
        calls.append(("linear", kwargs))
        return SimpleNamespace(name="router_out")

    def typecast(tensor, dtype, *, memory_config):
        calls.append(("typecast", dtype))
        return SimpleNamespace(name="widened")

    monkeypatch.setattr(moe_module, "prefill_linear", prefill_linear)
    monkeypatch.setattr(
        moe_module,
        "ttnn",
        SimpleNamespace(
            float32="fp32",
            DRAM_MEMORY_CONFIG="dram",
            typecast=typecast,
            deallocate=lambda tensor: calls.append(("deallocate", tensor.name)),
        ),
    )
    module = object.__new__(moe_module.Qwen38TTNNMoE)
    module.weights = SimpleNamespace(router="router")
    module.compute_config = "config"
    module._slab_program_config = lambda k, n, *, exact=False, rows=None: "program"
    if fp32:
        module.router_fp32_logits = True
        module._router_out = {"dtype": "fp32"}
    out = module._slab_router_logits("hidden")
    if fp32:
        assert calls == [("linear", {"dtype": "fp32"})] and out.name == "router_out"
    else:
        assert calls == [("linear", {}), ("typecast", "fp32"), ("deallocate", "router_out")] and out.name == "widened"
