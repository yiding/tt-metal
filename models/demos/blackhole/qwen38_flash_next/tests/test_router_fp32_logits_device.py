# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""fp32 router logits (``fused/router_tail.FP32_LOGITS``): the router linears with an fp32 output and every top-k on it.

- The DRAM-sharded decode router linear (the model's config at the active model's dims) packs its fp32 dest as fp32:
  the CPU product to fp32 accumulation error, almost no value bf16-representable, and its bf16 output is the fp32
  output rounded to bf16 (the same dest, another pack).
- ``router_tail`` on the fp32 L1 width shard (read by NoC address) is bitwise the tail on the drained DRAM copy and the
  composed chain, eagerly and on trace replay, in both forms (the tree on the raw logits: the selected logits are
  exactly torch's fp32 top-k; the softmax-first chain: TF32-resolution ranking).
- ``moe_dense``'s hosted top-k on the fp32 shard is bitwise the standalone tail, and its shared partial is the one of
  the bf16 router (the logits' format touches only the top-k).
- The prefill chains on fp32 logits (the long chunk's 128 rows; ``topk_softmax_chain`` and the softmax-first chain).
- The slab / row-group router linear (2D multicast, ``prefill_linear``) with an fp32 output.

Rows 1 / 2 / 5 / 10 / 16 / 32 (decode, MTP verify, the 32-row chunk). Simulator or a held mesh."""

from __future__ import annotations

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_replica
from models.demos.blackhole.qwen38_flash_next.ttnn import grids
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

HIDDEN, EXPERTS, K = DIMS.hidden_size, router_tail.EXPERTS, router_tail.TOP_K
ROWS = [1, 2, 5, 10, 16, 32]
FORMS = ["tree", "softmax_first"]


def _form(monkeypatch, form):
    monkeypatch.setattr(router_tail, "TOPK_FIRST", form == "tree")
    monkeypatch.setattr(router_tail, "LEAVES", 4)


def _compute_config(mesh_device):
    return ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


class _Router:
    """The model's decode router linear (``Qwen38TTNNMoE.__init__``'s config) on random bf16 weights."""

    def __init__(self, mesh_device, seed):
        self.mesh = mesh_device
        self.activation_config, self.program_config = dram_sharded_matmul_configs(
            mesh_device, HIDDEN, EXPERTS, num_cores=grids.MOE_STORAGE_CORES
        )
        self.compute_config = _compute_config(mesh_device)
        self.replicate = ttnn.ReplicateTensorToMesh(mesh_device)
        generator = torch.Generator().manual_seed(seed)
        self.weight_t = (torch.randn(HIDDEN, EXPERTS, generator=generator) * 0.02).to(torch.bfloat16)
        self.weight = ttnn.from_torch(
            self.weight_t.reshape(1, 1, HIDDEN, EXPERTS),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=dram_sharded_weight_memory_config(mesh_device, HIDDEN, EXPERTS),
            mesh_mapper=self.replicate,
        )

    def hidden(self, rows, seed):
        values = torch.randn((1, 1, rows, HIDDEN), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
        dram = ttnn.from_torch(
            values,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self.replicate,
        )
        sharded = ttnn.to_memory_config(dram, self.activation_config)
        ttnn.deallocate(dram)
        return values, sharded

    def __call__(self, hidden, fp32: bool):
        return ttnn.linear(
            hidden,
            self.weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=self.program_config,
            compute_kernel_config=self.compute_config,
            **({"dtype": ttnn.float32} if fp32 else {}),
        )

    def reference(self, values):
        return (values.double().reshape(-1, HIDDEN) @ self.weight_t.double()).reshape(-1, EXPERTS)


def _boundary_ties(values: torch.Tensor) -> int:
    top = values.sort(dim=-1, descending=True).values
    return int((top[:, K - 1] == top[:, K]).sum())


def _check_linear(router, values, ws32, ws16, rows):
    assert ws32.dtype == ttnn.float32 and ws32.memory_config().buffer_type == ttnn.BufferType.L1
    assert router_tail.logits_shards(ws32) is not None
    got32 = download_replica(ws32).float().reshape(rows, EXPERTS)
    got16 = download_replica(ws16).float().reshape(rows, EXPERTS)
    reference = router.reference(values)
    err32 = (got32.double() - reference).abs()
    err16 = (got16.double() - reference).abs()
    scale = float(reference.abs().max())
    # Not fp32-exact: HiFi4 products are exact, but the FPU's accumulation keeps fewer bits than an fp32 add (probe:
    # mean |err| ~2.5e-4 at |logit| ~3, the interleaved matmul's alike); it is still several times the bf16 output's
    # accuracy, and the values carry full fp32 mantissas (distinct, so the bf16 rounding's exact ties are gone).
    assert float(err32.max()) * 2 < float(err16.max()), (float(err32.max()), float(err16.max()), scale)
    assert float(err32.mean()) * 3 < float(err16.mean()), (float(err32.mean()), float(err16.mean()))
    packed = float((got32.to(torch.bfloat16).float() == got16).float().mean())
    exact_bf16 = float((got32.to(torch.bfloat16).float() == got32).float().mean())
    logger.info(
        f"router linear rows {rows}: fp32 max err {float(err32.max()):.3g} (bf16 {float(err16.max()):.3g}) of "
        f"|logit| {scale:.3g}; bf16(fp32 out) == bf16 out {packed:.4f}; bf16-representable {exact_bf16:.4f}; "
        f"k-boundary ties bf16 {_boundary_ties(got16)} / fp32 {_boundary_ties(got32)} of {rows}"
    )
    assert packed >= 0.99, packed  # one dest, two packs (RNE either way; a rare half-ulp case aside)
    assert exact_bf16 <= 0.05, exact_bf16
    return got32


def _check_selection(form, got32, scores, indices, rows):
    scores = scores.float().reshape(rows, K).double()
    indices = indices.long().reshape(rows, K)
    assert all(len(set(row.tolist())) == K for row in indices)
    selected = got32.gather(-1, indices)
    if form == "tree":
        # the raw fp32 logits, ranked: exactly torch's fp32 top-k values in order
        assert torch.equal(selected, torch.topk(got32, K, dim=-1).values)
        expected = torch.softmax(selected.double(), dim=-1)
        assert ((scores - expected).abs() / expected).max().item() <= 2.0**-8
    else:
        # the softmax-first chain ranks TF32-resolution values (its FPU max / subtract unpack fp32 to SrcA): every
        # selected logit is above every other one to within a TF32 ulp of the k-th
        rest = got32.clone()
        rest.scatter_(-1, indices, float("-inf"))
        kth = selected.min(dim=-1).values
        ulp = 2.0 ** (torch.floor(torch.log2(kth.abs())) - 10)
        assert bool((rest.max(dim=-1).values <= kth + 2 * ulp).all())
        probabilities = torch.softmax(got32.double(), dim=-1).gather(-1, indices)
        expected = probabilities / probabilities.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(scores, expected, rtol=0.02, atol=0.001)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("form", FORMS)
def test_router_tail_on_fp32_router_logits(mesh_device, rows, form, monkeypatch):
    _form(monkeypatch, form)
    router = _Router(mesh_device, 2026121310 + rows)
    values, hidden = router.hidden(rows, 1)
    ws16 = router(hidden, False)
    ws32 = router(hidden, True)
    got32 = _check_linear(router, values, ws32, ws16, rows)
    ttnn.deallocate(ws16)

    def references(logits_ws):
        drained = ttnn.to_memory_config(logits_ws, ttnn.DRAM_MEMORY_CONFIG)
        assert drained.dtype == ttnn.float32
        fused = [download_replica(t) for t in router_tail.router_tail(drained)]
        composed = [download_replica(t) for t in router_tail.router_tail_composed(drained)]
        ttnn.deallocate(drained)
        for a, b in zip(fused, composed):
            assert torch.equal(a, b)
        return fused

    expected = references(ws32)
    outputs = router_tail.router_tail(ws32)
    for got, reference in zip(outputs, expected):
        assert torch.equal(download_replica(got), reference)
    _check_selection(form, got32, *expected, rows)

    # trace: the fp32 router linear and the tail on its shard, replayed on fresh hidden rows
    ttnn.deallocate(ws32)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        traced_ws = router(hidden, True)
        router_tail.router_tail_into(traced_ws, *outputs)
    finally:
        ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (2, 3):
            fresh_values, fresh = router.hidden(rows, seed)
            ttnn.copy(fresh, hidden)
            ttnn.deallocate(fresh)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            expected = references(traced_ws)
            for got, reference in zip(outputs, expected):
                assert torch.equal(download_replica(got), reference)
            fresh32 = download_replica(traced_ws).float().reshape(rows, EXPERTS)
            assert float((fresh32.double() - router.reference(fresh_values)).abs().max()) < 1e-2
            _check_selection(form, fresh32, *expected, rows)
    finally:
        ttnn.release_trace(mesh_device, trace_id)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("form", FORMS)
def test_moe_dense_topk_on_fp32_router_shard(mesh_device, rows, form, monkeypatch):
    """The MoE dense composite hosts the top-k: on the fp32 shard it is bitwise the standalone tail on that shard, and
    the shared partial / sigmoid / dispatch rows are those of the composite on the bf16 router's shard."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_dense
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import shared_expert as se

    _form(monkeypatch, form)
    router = _Router(mesh_device, 2026121320 + rows)
    shared = se.gate_configs(mesh_device)
    assert shared["hidden_act_memory_config"] == router.activation_config
    generator = torch.Generator().manual_seed(20261213 + rows)
    weights = se.upload_weights(
        mesh_device,
        torch.randn(HIDDEN, se.INTERMEDIATE, generator=generator) * 0.02,
        torch.randn(HIDDEN, se.INTERMEDIATE, generator=generator) * 0.02,
        torch.randn(HIDDEN, 1, generator=generator) * 0.02,
        torch.randn(se.INTERMEDIATE, HIDDEN, generator=generator) * 0.02,
    )
    _values, full_hidden = router.hidden(rows, 11)
    configs = moe_dense.configs(mesh_device)
    moe_dense.plan_for(mesh_device)

    def composite(fp32):
        logits_ws = router(full_hidden, fp32)
        gate_up_scalar_ws = ttnn.linear(
            full_hidden,
            weights["gate_up_scalar"],
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=shared["gate_up_scalar_program_config"],
            compute_kernel_config=shared["compute_kernel_config"],
        )
        standalone = [download_replica(t) for t in router_tail.router_tail(logits_ws)]
        scores = fp.allocate((1, 1, rows, K), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device)
        indices = fp.allocate((1, 1, rows, K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh_device)
        outputs = moe_dense.moe_dense(
            logits_ws,
            gate_up_scalar_ws,
            weights["down"],
            full_hidden,
            scores=scores,
            indices=indices,
            top_k=K,
            compute_kernel_config=configs["compute_kernel_config"],
            partial_memory_config=configs["partial_memory_config"],
        )
        host = [download_replica(t) for t in outputs]
        for tensor in (logits_ws, gate_up_scalar_ws, *outputs):
            ttnn.deallocate(tensor)
        return standalone, host

    standalone32, dense32 = composite(True)
    for got, want in zip(dense32[:2], standalone32):
        assert torch.equal(got, want)
    _standalone16, dense16 = composite(False)
    for got, want in zip(dense32[2:], dense16[2:]):
        assert torch.equal(got, want)
    changed = int((dense32[1].long().sort(-1).values != dense16[1].long().sort(-1).values).any(-1).sum())
    logger.info(f"moe_dense rows {rows} {form}: fp32 top-k == standalone; expert sets changed vs bf16 in {changed} rows")


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("form", FORMS)
def test_long_chunk_chains_on_fp32_logits(mesh_device, form, monkeypatch):
    """The long chunk's / slab's / row groups' chain (``Qwen38TTNNMoE._route`` past one row tile) on 128 rows of fp32
    logits with near-ties below bf16 and TF32 resolution."""

    _form(monkeypatch, form)
    rows = 128
    generator = torch.Generator().manual_seed(1213)
    values = torch.randn((1, 1, rows, EXPERTS), generator=generator)
    values[..., 16:32] = 2.5 + 2.0**-14 * torch.arange(16, dtype=torch.float32)  # distinct in fp32 only
    logits = ttnn.from_torch(
        values,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    config = _compute_config(mesh_device)
    l1 = ttnn.L1_MEMORY_CONFIG
    if form == "tree":
        normalized, indices = router_tail.topk_softmax_chain(logits, top_k=K, compute_kernel_config=config)
    else:
        probabilities = ttnn.softmax(logits, dim=-1, numeric_stable=True, memory_config=l1, compute_kernel_config=config)
        scores, indices = ttnn.topk(probabilities, k=K, dim=-1, largest=True, sorted=True, memory_config=l1)
        denominator = ttnn.sum(scores, dim=-1, keepdim=True, memory_config=l1, compute_kernel_config=config)
        normalized = ttnn.div(scores, denominator, memory_config=l1)
    scores_bf16 = ttnn.typecast(normalized, ttnn.bfloat16)
    got = values.reshape(rows, EXPERTS)
    _check_selection(form, got, download_replica(scores_bf16), download_replica(indices), rows)
    if form == "tree":  # the fp32 near-ties are ranked exactly
        assert torch.equal(
            download_replica(indices).long().reshape(rows, K), torch.topk(got, K, dim=-1).indices
        ), "the fp32 order (no exact ties in these rows)"


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("rows", [512, 2176])
def test_slab_router_linear_fp32_output(mesh_device, rows):
    """The slab (512) and row-group (2176) router linear (``Qwen38TTNNMoE._slab_router_logits``'s program config and
    ``prefill_linear``) with an fp32 output: the bf16 output's dest packed as fp32."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import prefill_dense
    from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
        prefill_linear,
        prefill_matmul_program_config,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import ROW_GROUP_ROUTER_K_CAP

    router = _Router(mesh_device, 2026121330)
    values = torch.randn((1, 1, rows, HIDDEN), generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    hidden = ttnn.from_torch(
        values,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=router.replicate,
    )
    outs = {}
    for fp32 in (False, True):
        config = prefill_dense.row_group_program_config(prefill_matmul_program_config, mesh_device, rows, HIDDEN, EXPERTS)
        config = prefill_dense.tuned_row_group_config(
            mesh_device,
            config,
            rows,
            HIDDEN,
            k_cap=ROW_GROUP_ROUTER_K_CAP,
            weight_dtype=ttnn.bfloat16,
            out_dtype=ttnn.float32 if fp32 else None,
        )
        out = prefill_linear(
            hidden,
            router.weight,
            config,
            compute_kernel_config=router.compute_config,
            **({"dtype": ttnn.float32} if fp32 else {}),
        )
        assert out.dtype == (ttnn.float32 if fp32 else ttnn.bfloat16)
        outs[fp32] = download_replica(out).float().reshape(rows, EXPERTS)
        ttnn.deallocate(out)
    reference = router.reference(values)
    err32 = float((outs[True].double() - reference).abs().max())
    packed = float((outs[True].to(torch.bfloat16).float() == outs[False]).float().mean())
    logger.info(f"slab router linear rows {rows}: fp32 max err {err32:.3g}; bf16(fp32 out) == bf16 out {packed:.4f}")
    assert err32 * 2 < float((outs[False].double() - reference).abs().max())
    assert packed >= 0.99


@pytest.mark.skipif(os.environ.get("QWEN38_ROUTER_FP32_TIMING") != "1", reason="timing: QWEN38_ROUTER_FP32_TIMING=1")
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
@pytest.mark.parametrize("rows", [1, 2, 4, 5, 32])
def test_router_fp32_logits_timing(mesh_device, rows, monkeypatch):
    """Per-call device time (traced, ``CALLS`` calls back to back per trace, best of ``REPEATS`` replay batches) of the
    router linear with a bf16 / fp32 output, and of the tail on its bf16 / fp32 shard in each form; logged as
    ``FR1_TIMING {json}``."""

    import json
    import time

    # QWEN38_ROUTER_FP32_TIMING_SHORT=1: 2 calls, 1 replay, 1 repeat (a simulator smoke of the harness, no timing)
    calls, replays, repeats = (2, 1, 1) if os.environ.get("QWEN38_ROUTER_FP32_TIMING_SHORT") == "1" else (16, 50, 3)
    router = _Router(mesh_device, 2026121340 + rows)
    _values, hidden = router.hidden(rows, 21)

    def release(out):
        for tensor in out if isinstance(out, (tuple, list)) else (out,):
            if tensor is not None:
                ttnn.deallocate(tensor)

    def timed(body):
        release(body())  # compile (and fill the program cache) outside the trace
        ttnn.synchronize_device(mesh_device)
        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            outputs = [body() for _ in range(calls)]
        finally:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        best = float("inf")
        for _ in range(repeats):
            started = time.perf_counter()
            for _ in range(replays):
                ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh_device)
            best = min(best, (time.perf_counter() - started) * 1e6 / (replays * calls))
        ttnn.release_trace(mesh_device, trace_id)
        for out in outputs:
            release(out)
        return round(best, 2)

    result = {"rows": rows, "mesh": list(MESH_SHAPE), "experts": EXPERTS}
    shards = {}
    for fp32 in (False, True):
        tag = "fp32" if fp32 else "bf16"
        result[f"linear_{tag}"] = timed(lambda: router(hidden, fp32))
        shards[fp32] = router(hidden, fp32)
    for form in FORMS:
        _form(monkeypatch, form)
        for fp32 in (False, True):
            tag = "fp32" if fp32 else "bf16"
            scores = router_tail.fp.allocate((1, 1, rows, K), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            indices = router_tail.fp.allocate((1, 1, rows, K), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
            result[f"tail_{form}_{tag}"] = timed(lambda: router_tail.router_tail_into(shards[fp32], scores, indices) and ())
            result[f"linear_tail_{form}_{tag}"] = timed(
                lambda: (lambda ws: (router_tail.router_tail_into(ws, scores, indices), ws)[1])(router(hidden, fp32))
            )
            ttnn.deallocate(scores)
            ttnn.deallocate(indices)
    for tensor in shards.values():
        ttnn.deallocate(tensor)
    logger.info("FR1_TIMING " + json.dumps(result))
