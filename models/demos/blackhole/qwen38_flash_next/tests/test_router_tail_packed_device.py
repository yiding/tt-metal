# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The packed top-k (``QWEN38_ROUTER_TAIL_PACKED=1``) against today's program, bit for bit in the scores and the
indices: ``router_tail`` alone and hosted by ``moe_dense``, on the process's mesh.

The logits are bf16 in the router linear's L1 width shard (4 tiles on each of 4 cores) or in DRAM, the results in DRAM
or in one core's L1 shard as ``moe_compute`` takes them. Most kinds of logits have ties inside the first 10 or at their
end. Each program first runs on other logits, so the cores' buffers hold stale values. A row whose largest logit is
infinite is the one known difference: NaN scores in place of infinite ones, the same indices.

Run (simulator x2, or hardware under /data/tools/tt-hw):
    QWEN38_TP=2 QWEN38_FUSED_DEVICE_TEST=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_router_tail_packed_device.py
ROUTER_TAIL_ROWS="1 5" and ROUTER_TAIL_SEEDS=3 choose the rows and the draws of each kind. ROUTER_TAIL_LOGITS=file.pt: a
tensor ``[n, 512]`` of real router logits, 32 rows at a time (for hardware)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_dense, placement
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail as rt

SERVED = rt.TOPK_FIRST and (rt.EXPERTS, rt.TOP_K) == (rt.PACKED_EXPERTS, rt.PACKED_TOP_K)
pytestmark = [
    pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh"),
    pytest.mark.skipif(not SERVED, reason="the packed form is written for the first model's router"),
    pytest.mark.timeout(7200),
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
    pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True),
]
ROWS = [int(v) for v in os.environ.get("ROUTER_TAIL_ROWS", "").split()] or [1, 2, 3, 5, 8, 10, 17, 32]
SEEDS = int(os.environ.get("ROUTER_TAIL_SEEDS", "1"))
KINDS = ("router", "close", "few", "eighth", "two", "equal", "up", "down", "zeros", "large", "wide", "-inf")


def logits_of(kind, rows, seed):
    g = torch.Generator().manual_seed(1000 * seed + rows)
    x = torch.randn(rows, rt.EXPERTS, generator=g)
    ramp = torch.arange(rt.EXPERTS).float().div(3).floor().repeat(rows, 1)
    if kind == "wide":  # 1e-30 to 1e30, zeros of both signs, and rows without a positive number
        x = x * 10.0 ** torch.randint(-30, 31, x.shape, generator=g)
        x[:, ::7], x[:, 1::7] = 0.0, -0.0
        x[1::3] = -x[1::3].abs()
    if kind == "-inf":
        x[:, 5::9] = float("-inf")
    return {
        "router": x * 1.7 - 3,
        "close": x * 0.02 + 9,
        "few": x.round(),
        "eighth": (x * 8).round() / 8 + 4,
        "two": (x > 1.8).float() - 0.25,
        "equal": torch.full_like(x, 1.5),
        "up": ramp,
        "down": -ramp,
        "zeros": torch.where(x > 0, 0.0, -0.0),
        "large": x * 40,
    }.get(kind, x)


def place(mesh, x, form):
    tensor = ttnn.from_torch(
        x.reshape(1, 1, -1, rt.EXPERTS).to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )
    if form == "dram":
        return tensor
    memory = ttnn.create_sharded_memory_config(
        (32, rt.EXPERTS // 4),
        ttnn.CoreGrid(x=4, y=1),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    sharded = ttnn.to_memory_config(tensor, memory)
    ttnn.deallocate(tensor)
    return sharded


def results(mesh, rows, form):
    """Room for the scores and the indices, with other numbers in it."""

    memory = ttnn.DRAM_MEMORY_CONFIG
    if form == "shard":  # as Qwen38TTNNMoE.routing_l1_memory_config
        drain = placement.drain_core(mesh)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
        spec = ttnn.ShardSpec(cores, [rows, rt.TOP_K], ttnn.ShardOrientation.ROW_MAJOR)
        memory = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    return [
        ttnn.from_torch(
            torch.full((1, 1, rows, rt.TOP_K), 7, dtype=host),
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=memory,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
        )
        for dtype, host in ((ttnn.bfloat16, torch.bfloat16), (ttnn.uint16, torch.int32))
    ]


def bits(tensors):
    """The scores' bits and the indices of every device."""

    host = [[ttnn.to_torch(shard).reshape(-1, rt.TOP_K) for shard in ttnn.get_device_tensors(t)] for t in tensors]
    return torch.stack([s.view(torch.int16).int() for s in host[0]]), torch.stack([i.int() for i in host[1]])


def tail(monkeypatch, mesh, switch, tensors, *, rows, out_form):
    """The bits of ``router_tail`` on the last of ``tensors``, after a run on each of the others."""

    monkeypatch.setenv(rt.PACKED_ENV, switch)
    out = results(mesh, rows, out_form)
    assert rt.packed_serves(tensors[-1], rt.TOP_K) == (switch != "0")
    for logits in tensors:
        rt.router_tail_into(logits, *out)
    got = bits(out)
    for tensor in out:
        ttnn.deallocate(tensor)
    return got


def differences(monkeypatch, mesh, x, form, out_form, seed=77):
    rows = x.shape[0]
    tensors = [place(mesh, logits_of("router", rows, seed), form), place(mesh, x, form)]
    want, got = (tail(monkeypatch, mesh, s, tensors, rows=rows, out_form=out_form) for s in ("0", "1"))
    for tensor in tensors:
        ttnn.deallocate(tensor)
    return want, got, [int((a != b).sum()) for a, b in zip(want, got)]


def tied_rows(x):
    top = x.to(torch.bfloat16).float().topk(rt.TOP_K + 1).values
    return int((top[:, 1:] == top[:, :-1]).any(1).sum())


@pytest.mark.parametrize(("form", "out_form"), [("shard", "shard"), ("shard", "dram"), ("dram", "dram")])
def test_router_tail_packed_bitwise(mesh_device, monkeypatch, form, out_form):
    total = tied = 0
    bad = []
    for rows in ROWS:
        for seed in range(SEEDS):
            for kind in KINDS:
                x = logits_of(kind, rows, seed)
                want, got, differ = differences(monkeypatch, mesh_device, x, form, out_form)
                total, tied = total + rows, tied + tied_rows(x)
                if any(differ):
                    bad.append((rows, seed, kind, differ))
                # today's program is right itself: the largest logits, in order
                host = x.to(torch.bfloat16).float()
                assert torch.equal(host.gather(1, want[1][0].long()), host.topk(rt.TOP_K).values), (rows, kind)
    print(
        f"RTP {form} -> {out_form}: {total} rows, {tied} with ties among the first 11, {len(bad)} cases differ {bad[:4]}"
    )
    assert not bad


def test_router_tail_packed_infinite_logit(mesh_device, monkeypatch):
    x = logits_of("router", 5, 3)
    x[1, 300] = x[4, 7] = x[4, 200] = float("inf")
    want, got, differ = differences(monkeypatch, mesh_device, x, "shard", "dram")
    print(f"RTP infinite: differ (scores, indices) {differ}")
    assert differ[1] == 0
    ordinary = [0, 2, 3]
    assert torch.equal(want[0][:, ordinary], got[0][:, ordinary])


def test_router_tail_packed_trace_and_program_cache(mesh_device, monkeypatch):
    """Both forms captured in one process: each trace keeps its own program on new logits, the cache one entry each."""

    rows = 5
    logits = place(mesh_device, logits_of("few", rows, 1), "shard")
    out = {switch: results(mesh_device, rows, "shard") for switch in ("0", "1")}
    before = mesh_device.num_program_cache_entries()
    for switch in out:  # the programs, outside a capture
        monkeypatch.setenv(rt.PACKED_ENV, switch)
        rt.router_tail_into(logits, *out[switch])
    entries = mesh_device.num_program_cache_entries()
    traces = {}
    for switch in ("1", "0"):
        monkeypatch.setenv(rt.PACKED_ENV, switch)
        traces[switch] = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        rt.router_tail_into(logits, *out[switch])
        ttnn.end_trace_capture(mesh_device, traces[switch], cq_id=0)
    assert mesh_device.num_program_cache_entries() == entries >= before + 1
    try:
        for seed in range(2, 6):
            fresh = place(mesh_device, logits_of("few", rows, seed), "shard")
            ttnn.copy(fresh, logits)
            ttnn.deallocate(fresh)
            for switch in ("1", "0") if seed % 2 else ("0", "1"):
                ttnn.execute_trace(mesh_device, traces[switch], cq_id=0, blocking=True)
            for a, b in zip(bits(out["0"]), bits(out["1"])):
                assert torch.equal(a, b), seed
    finally:
        for trace in traces.values():
            ttnn.release_trace(mesh_device, trace)


@pytest.mark.parametrize("rows", [r for r in ROWS if r in (1, 5, 10, 32)] or ROWS)
def test_moe_dense_packed_bitwise(mesh_device, monkeypatch, rows):
    """All five outputs of the composite, whose other groups run at the same time."""

    g = torch.Generator().manual_seed(rows)
    bad = []
    for kind in ("few", "router", "two"):
        capture = {
            "positions": list(range(rows)),
            "router_logits": logits_of(kind, rows, 5)[:, None],
            "mlp_in": torch.randn(rows, 1, moe_dense.HIDDEN, generator=g),
        }
        inputs = moe_dense._gate_inputs(mesh_device, capture, capture["positions"], 0)
        ttnn.deallocate(inputs["logits"])
        inputs["logits"] = place(mesh_device, capture["router_logits"][:, 0], "shard")
        inputs["scores"], inputs["indices"] = results(mesh_device, rows, "shard")
        for name in ("gate_up_scalar_ws", "down", "full_hidden"):  # uploaded without the model's mesh mapper
            fp.stamp_topology(inputs[name], inputs["logits"])
        got = {}
        for switch in ("0", "router_tail", "1"):
            monkeypatch.setenv(rt.PACKED_ENV, switch)
            assert rt.packed_serves(inputs["logits"], rt.TOP_K, moe_dense.NAME) == (switch == "1")
            for _ in range(2):
                out = moe_dense.moe_dense(**inputs)
                got[switch] = [torch.stack([ttnn.to_torch(s).float() for s in ttnn.get_device_tensors(t)]) for t in out]
                for tensor in out[2:]:
                    ttnn.deallocate(tensor)
        differ = {s: [int((a != b).sum()) for a, b in zip(got["0"], got[s])] for s in ("router_tail", "1")}
        if any(any(d) for d in differ.values()):
            bad.append((kind, differ))
        for tensor in inputs.values():
            if isinstance(tensor, ttnn.Tensor):
                ttnn.deallocate(tensor)
    print(f"RTP moe_dense rows {rows}: scores, indices, partial, sigmoid, rows; differ {bad or 'nothing'}")
    assert not bad


@pytest.mark.skipif(not os.environ.get("ROUTER_TAIL_LOGITS"), reason="ROUTER_TAIL_LOGITS names real router logits")
def test_router_tail_packed_on_real_logits(mesh_device, monkeypatch):
    real = torch.load(os.environ["ROUTER_TAIL_LOGITS"])
    tied, bad = tied_rows(real), []
    for start in range(0, len(real), 32):
        x = real[start : start + 32]
        _want, _got, differ = differences(monkeypatch, mesh_device, x, "shard", "shard", seed=start)
        if any(differ):
            bad.append((start, differ))
    print(f"RTP real: {len(real)} rows, {tied} with ties among the first 11, {len(bad)} programs differ {bad[:4]}")
    assert not bad
