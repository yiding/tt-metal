# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""moe_compute with BFLOAT8_B expert weights (and BFLOAT4_B beside it on the same inputs).

One device stands for one card of a two-card expert-parallel model: the expert mapping marks the first `local` of the
`global` experts as this device's and every other expert as not local (0xFFFF), and the call writes the SingleCluster
combine output (cluster_axis=0, an axis of extent 1) as the model's decode and prefill calls do: [top_k, tokens, hidden],
one unweighted row per routed (token, local expert), other rows left as the buffer held them.

Arms on the same inputs (the same bf16 weights, tokens and routing):
  - bf8_hifi2: BFLOAT8_B weights, HiFi2 (the weights sit in SrcA; LoFi keeps only the top bits of their mantissa)
  - bf8_lofi:  BFLOAT8_B weights, LoFi
  - bf4_lofi:  BFLOAT4_B weights, LoFi (the shipped configuration of the first model)
Each arm is compared with an FP32 torch reference on its own identically rounded weights (the weights go through
ttnn's host BFP conversion tile by tile, the same as the device copy), and with a reference on the unrounded bf16
weights; the arms are also compared with each other. The reference keeps the activated intermediate in bf16, as the
device does. All calls use FP32 DEST, as the model does.

The expert rows path (decode and MTP-verify token counts) and the ring path (a prefill-sized call, forced with
TT_METAL_MOE_COMPUTE_KERNEL=ring) each run; on the same inputs both paths must give bitwise equal rows.

At the first model's dims the ring's transactions are 20 tiles (the prepared layout does not depend on the dtype), which
fit one 16 KB NoC packet in BFLOAT4_B but not in BFLOAT8_B: there bf8 is refused on both paths, and bf4 is checked as a
regression.

Q2C_METRICS_OUT=<file.jsonl>: each comparison is appended there as one JSON line.
"""

import json
import os
from contextlib import contextmanager

import pytest
import torch
import ttnn

from ttnn.operations.ccl import MoEActivationFunction
from ttnn.experimental.moe_compute_utils import (
    get_weight_core_shard_maps,
    get_weight_mem_configs,
    prepare_w0_w1_tensor_for_moe_compute,
    prepare_w2_tensor_for_moe_compute,
)

_DEVICE_PARAMS = [
    {"l1_small_size": 16384, "dispatch_core_axis": ttnn.DispatchCoreAxis.COL, "trace_region_size": 8 << 20}
]
_KERNEL_ENV = "TT_METAL_MOE_COMPUTE_KERNEL"
_ROW_TILES_ENV = "TT_METAL_MOE_COMPUTE_ROW_TILES"
_NOT_LOCAL = 0xFFFF

# (hidden, intermediate, global experts, local experts, top_k): one card of a two-card expert-parallel model
_DIMS = {
    "h2048_n512_e256_k8": (2048, 512, 256, 128, 8),
    # the first model's dims (one 128-expert call of 512): 20-tile ring transactions, bf4 only (bf8 is refused)
    "h2560_n640_e512_k10": (2560, 640, 512, 128, 10),
}

_ARMS = {
    "bf8_hifi2": (ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2),
    "bf8_lofi": (ttnn.bfloat8_b, ttnn.MathFidelity.LoFi),
    "bf4_lofi": (ttnn.bfloat4_b, ttnn.MathFidelity.LoFi),
}

# Bounds against the arm's own rounded-weight reference (relative L2 over the owned rows, PCC). The activations sit in
# SrcB, which LoFi and HiFi2 read only in part, so even with every weight bit used the device is about 1 % (rel L2) from
# the FP32 reference: bf4 at LoFi (its weights fit LoFi's SrcA bits; HiFi2 gives the same bits) and bf8 at HiFi2 sit on
# that floor, HiFi3/HiFi4 drop it about 5x for both (TTSim, 2026-12-05, the bf8 moe_compute lab note). bf8 at
# LoFi also drops the low weight mantissa bits (about 5 %). The bounds leave 2x room over the measured values; the
# fidelity check is the ratio below: bf8 at HiFi2 no further from its reference than bf4 at LoFi from its own.
_OWN_REF_BOUNDS = {
    "bf8_hifi2": dict(rel_l2=0.02, pcc=0.9999),
    "bf8_lofi": dict(rel_l2=0.1, pcc=0.999),
    "bf4_lofi": dict(rel_l2=0.02, pcc=0.9999),
}
# bf8 HiFi2's own-reference rel L2 over bf4 LoFi's (the shared activation floor; measured 0.99-1.01)
_HIFI2_FLOOR_RATIO = 1.15


@contextmanager
def _env(key, value):
    old = os.environ.get(key)
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = str(value)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def _skip_unless_blackhole(mesh_device):
    if mesh_device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("BFLOAT8_B moe_compute is exercised on Blackhole (16 KB NoC packets)")


def _skip_ring_on_simulator():
    """The ring path's outputs on TTSim are wrong for some (expert, ring core) pairs at every weight dtype, on the base
    op as well (bf4, 2026-12-05 the bf8 moe_compute lab note); on hardware the ring is checked against the
    reference and bitwise against the expert rows path. The expert rows path is exact on TTSim."""
    if os.environ.get("TT_METAL_SIMULATOR"):
        pytest.skip("ring path outputs are not reliable on TTSim (base op too); run on hardware")


def _round(tensor, dtype):
    """`tensor` (..., rows, cols) through ttnn's host BFP conversion, as FP32."""
    return ttnn.to_torch(ttnn.from_torch(tensor.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()


def _metrics(got, want):
    got, want = got.double().flatten(), want.double().flatten()
    diff = got - want
    pcc = float(torch.corrcoef(torch.stack([got, want]))[0, 1]) if want.numel() > 1 else 1.0
    return dict(
        rel_l2=float(diff.norm() / want.norm().clamp_min(1e-30)),
        max_abs=float(diff.abs().max()),
        ref_max_abs=float(want.abs().max()),
        pcc=pcc,
    )


def _record(**entry):
    path = os.environ.get("Q2C_METRICS_OUT")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")


_HOST_CACHE = {}


def _host_weights(dims_name):
    """bf16 weights (seeded) of the dims' local experts: w0, w1 (1, E, H, N), w2 (1, E, N, H)."""
    key = ("weights", dims_name)
    if key not in _HOST_CACHE:
        hidden, inter, _, local, _ = _DIMS[dims_name]
        gen = torch.Generator().manual_seed(4242)
        scale_in, scale_out = hidden**-0.5, inter**-0.5
        w0 = (torch.randn(1, local, hidden, inter, generator=gen) * scale_in).bfloat16()
        w1 = (torch.randn(1, local, hidden, inter, generator=gen) * scale_in).bfloat16()
        w2 = (torch.randn(1, local, inter, hidden, generator=gen) * scale_out).bfloat16()
        _HOST_CACHE[key] = (w0, w1, w2)
    return _HOST_CACHE[key]


def _packed(mesh_device, dims_name):
    """The prepared (packed) bf16 tensors and their memory configs; the layout is the same for every weight dtype."""
    key = ("packed", dims_name)
    hidden, inter, _, local, _ = _DIMS[dims_name]
    w0_w1_map, w2_map, dram_crs = get_weight_core_shard_maps(mesh_device, hidden, inter)
    mc01, mc2, _, _ = get_weight_mem_configs(1, local, hidden, inter, w0_w1_map, w2_map, dram_crs)
    if key not in _HOST_CACHE:
        w0, w1, w2 = _host_weights(dims_name)
        _HOST_CACHE[key] = (
            prepare_w0_w1_tensor_for_moe_compute(w0, w1, 1, local, hidden, inter, w0_w1_map),
            prepare_w2_tensor_for_moe_compute(w2, 1, local, inter, hidden, w2_map, w0_w1_map),
        )
    return _HOST_CACHE[key], (mc01, mc2)


class _Call:
    """Inputs on one device and the per-arm device weights; runs moe_compute and references it."""

    def __init__(self, mesh_device, dims_name, tokens, seed=7):
        self.mesh_device, self.dims_name, self.tokens = mesh_device, dims_name, tokens
        hidden, inter, n_global, local, top_k = _DIMS[dims_name]
        self.hidden, self.inter, self.n_global, self.local, self.top_k = hidden, inter, n_global, local, top_k
        gen = torch.Generator().manual_seed(seed * 1000 + tokens)
        self.x = torch.randn(1, tokens, hidden, generator=gen).bfloat16()
        # top-k of a softmax over the global experts: about top_k * local / global local experts per token
        probs = torch.softmax(torch.randn(tokens, n_global, generator=gen), -1)
        scores, idx = torch.topk(probs, top_k, -1)
        self.idx = idx.to(torch.int32)
        self.scores = (scores / scores.sum(-1, keepdim=True)).bfloat16()
        self.output_height_shard_dim = 1
        drain = ttnn.experimental.get_moe_tilize_drain_core(mesh_device, 1, 4, hidden)
        routing_mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}), [tokens, top_k], ttnn.ShardOrientation.ROW_MAJOR
            ),
        )
        mapping = torch.full((1, n_global), _NOT_LOCAL, dtype=torch.int32)
        mapping[0, :local] = 0
        self.tt_x = ttnn.from_torch(
            self.x,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.tt_idx = ttnn.from_torch(
            self.idx.reshape(1, tokens, top_k),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=routing_mc,
        )
        self.tt_scores = ttnn.from_torch(
            self.scores.reshape(1, tokens, top_k),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=routing_mc,
        )
        self.tt_map = ttnn.from_torch(
            mapping,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # (k, t) pages this device owns
        self.owned = (self.idx < local).T.reshape(top_k, tokens)
        self.weights = {}

    def upload(self, dtype):
        if dtype not in self.weights:
            (p01, p2), (mc01, mc2) = _packed(self.mesh_device, self.dims_name)
            self.weights[dtype] = tuple(
                ttnn.from_torch(t, dtype=dtype, device=self.mesh_device, layout=ttnn.TILE_LAYOUT, memory_config=mc)
                for t, mc in ((p01, mc01), (p2, mc2))
            )
        return self.weights[dtype]

    def run(self, dtype, fidelity, kernel=None):
        """The combine output [top_k, tokens, hidden] (bf16) of one call; `kernel` forces a path."""
        w01, w2 = self.upload(dtype)
        out = ttnn.from_torch(
            torch.zeros(self.top_k, self.tokens, self.hidden, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        with _env(_KERNEL_ENV, kernel), _env(_ROW_TILES_ENV, 1 if kernel == "expert_rows" else None):
            outs = ttnn.experimental.moe_compute(
                self.tt_x,
                self.tt_idx,
                self.tt_scores,
                self.tt_map,
                w01,
                w2,
                layer_id=0,
                output_height_shard_dim=self.output_height_shard_dim,
                intermediate_size=self.inter,
                has_bias=False,
                cluster_axis=0,
                topology=None,
                num_links=None,
                mux_core_range_set=None,
                output_memory_config=ttnn.DRAM_MEMORY_CONFIG,
                optional_output_tensor=out,
                optional_cross_device_semaphore=None,
                activation_type=MoEActivationFunction.SILU,
                compute_only=False,
                num_shared_experts_per_device=0,
                math_fidelity=fidelity,
                fp32_dest_acc_en=True,
            )
        assert len(outs) == 6
        result = ttnn.to_torch(outs[5]).reshape(self.top_k, self.tokens, self.hidden)
        for t in (outs[0], outs[1], outs[2], outs[4], outs[5]):
            ttnn.deallocate(t)
        return result

    def reference(self, dtype=None):
        """FP32 reference [top_k, tokens, hidden] on the owned pages (zero elsewhere); weights rounded to `dtype`
        (None: the bf16 weights); the activated intermediate rounded to bf16."""
        w0, w1, w2 = _host_weights(self.dims_name)
        out = torch.zeros(self.top_k, self.tokens, self.hidden)
        x = self.x[0].float()
        for expert in sorted(set(int(e) for e in self.idx.flatten() if int(e) < self.local)):
            if dtype is None:
                e0, e1, e2 = (w[0, expert].float() for w in (w0, w1, w2))
            else:
                e0, e1, e2 = (_round(w[0, expert], dtype) for w in (w0, w1, w2))
            pages = (self.idx == expert).nonzero().tolist()  # (token, k)
            rows = x[[t for t, _ in pages]]
            act = (torch.nn.functional.silu(rows @ e0) * (rows @ e1)).bfloat16().float()
            y = act @ e2
            for i, (t, k) in enumerate(pages):
                out[k, t] = y[i]
        return out

    def owned_rows(self, tensor):
        return tensor.float()[self.owned]


def _dtype_name(dtype):
    return {ttnn.bfloat8_b: "bf8", ttnn.bfloat4_b: "bf4"}[dtype]


def _run_arms(call, kernel, label, arms=tuple(_ARMS)):
    """`arms` on `call`'s inputs: metrics against the references and between arms; bounds asserted per arm. With every
    arm, also the fidelity checks between them."""
    assert int(call.owned.sum()) > 0, "no routed row of a local expert: nothing to compare"
    refs = {"bf16": call.reference(None)}
    for arm in arms:
        dtype = _ARMS[arm][0]
        if dtype not in refs:
            refs[dtype] = call.reference(dtype)
    got = {}
    failures = []
    for arm in arms:
        dtype, fidelity = _ARMS[arm]
        out = call.run(dtype, fidelity, kernel)
        got[arm] = out
        # pages of no local expert keep the buffer's zeros
        assert torch.count_nonzero(out[~call.owned]) == 0, f"{arm}: rows written outside the owned pages"
        assert bool(torch.isfinite(out.float()).all()), f"{arm}: non-finite output"
        own = _metrics(call.owned_rows(out), call.owned_rows(refs[dtype]))
        true = _metrics(call.owned_rows(out), call.owned_rows(refs["bf16"]))
        _record(label=label, dims=call.dims_name, tokens=call.tokens, kernel=kernel, arm=arm, vs="own_ref", **own)
        _record(label=label, dims=call.dims_name, tokens=call.tokens, kernel=kernel, arm=arm, vs="bf16_ref", **true)
        bound = _OWN_REF_BOUNDS[arm]
        if not (own["rel_l2"] <= bound["rel_l2"] and own["pcc"] >= bound["pcc"]):
            failures.append(f"{arm} vs its rounded-weight reference: {own} (bounds {bound})")
    if set(arms) != set(_ARMS):
        assert not failures, "; ".join(failures)
        return got
    for a, b in (("bf8_hifi2", "bf4_lofi"), ("bf8_lofi", "bf4_lofi"), ("bf8_hifi2", "bf8_lofi")):
        m = _metrics(call.owned_rows(got[a]), call.owned_rows(got[b]))
        _record(label=label, dims=call.dims_name, tokens=call.tokens, kernel=kernel, arm=f"{a}-{b}", vs="device", **m)
    # the rounded references themselves against the bf16-weight one (the weight quantization alone)
    for dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        m = _metrics(call.owned_rows(refs[dtype]), call.owned_rows(refs["bf16"]))
        _record(
            label=label,
            dims=call.dims_name,
            tokens=call.tokens,
            kernel=kernel,
            arm=f"ref_{_dtype_name(dtype)}",
            vs="bf16_ref",
            **m,
        )
    assert not failures, "; ".join(failures)
    # bf8 at HiFi2 keeps every weight bit: its error against its own rounded weights is the activation floor of bf4
    own_hifi2 = _metrics(call.owned_rows(got["bf8_hifi2"]), call.owned_rows(refs[ttnn.bfloat8_b]))["rel_l2"]
    own_bf4 = _metrics(call.owned_rows(got["bf4_lofi"]), call.owned_rows(refs[ttnn.bfloat4_b]))["rel_l2"]
    assert (
        own_hifi2 <= _HIFI2_FLOOR_RATIO * own_bf4
    ), f"bf8 HiFi2 rel L2 {own_hifi2} vs its rounded weights is above {_HIFI2_FLOOR_RATIO} x bf4 LoFi's {own_bf4}"
    # bf8 at HiFi2 keeps every weight bit: it must be closer to the bf16-weight reference than bf4
    hifi2 = _metrics(call.owned_rows(got["bf8_hifi2"]), call.owned_rows(refs["bf16"]))["rel_l2"]
    bf4 = _metrics(call.owned_rows(got["bf4_lofi"]), call.owned_rows(refs["bf16"]))["rel_l2"]
    assert hifi2 < bf4, f"bf8 HiFi2 rel L2 {hifi2} vs the bf16 weights is not below bf4 LoFi's {bf4}"
    return got


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("tokens", [1, 5, 10, 20, 32])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_moe_compute_bf8_expert_rows_decode(mesh_device, mesh_shape, tokens):
    """Decode / MTP-verify token counts on the expert rows path (one card of 128 of 256 experts, top-8, H 2048, I
    512): every arm against its references, bf8 HiFi2 closer to the bf16 weights than bf4."""
    _skip_unless_blackhole(mesh_device)
    call = _Call(mesh_device, "h2048_n512_e256_k8", tokens)
    _run_arms(call, "expert_rows", "decode")


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_moe_compute_bf8_ring_prefill(mesh_device, mesh_shape):
    """A prefill-sized call (128 tokens, the ring's capacity at one output height shard) on the ring, every arm
    against its references; the expert rows path on the same inputs gives bitwise equal rows (bf8 and bf4)."""
    _skip_unless_blackhole(mesh_device)
    _skip_ring_on_simulator()
    call = _Call(mesh_device, "h2048_n512_e256_k8", 128)
    ring = _run_arms(call, "ring", "prefill_ring")
    for arm in ("bf8_hifi2", "bf4_lofi"):
        dtype, fidelity = _ARMS[arm]
        rows = call.run(dtype, fidelity, "expert_rows")
        a, b = rows.view(torch.int16), ring[arm].view(torch.int16)
        assert torch.equal(a, b), f"{arm}: expert rows path differs from the ring: {int((a != b).sum())} values"


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("tokens", [1, 5, 128])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_moe_compute_bf4_first_model_dims(mesh_device, mesh_shape, tokens):
    """bf4 regression at the first model's dims (H 2560, I 640, 128 of 512 experts, top-10; 20-tile ring
    transactions): the expert rows path against its references, and the ring on the same inputs bitwise equal."""
    _skip_unless_blackhole(mesh_device)
    call = _Call(mesh_device, "h2560_n640_e512_k10", tokens)
    rows = _run_arms(call, "expert_rows", "bf4_first_model", arms=("bf4_lofi",))
    _skip_ring_on_simulator()  # the expert rows check above ran; only the ring comparison needs hardware
    dtype, fidelity = _ARMS["bf4_lofi"]
    ring = call.run(dtype, fidelity, "ring")
    a, b = rows["bf4_lofi"].view(torch.int16), ring.view(torch.int16)
    assert torch.equal(a, b), f"bf4_lofi: ring differs from the expert rows path: {int((a != b).sum())} values"


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("kernel", ["ring", "expert_rows", None])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_moe_compute_bf8_first_model_dims_refused(mesh_device, mesh_shape, kernel):
    """bf8 at the first model's dims is refused on the ring, on the expert rows path, and by the path selection
    (None: no forced path): a 20-tile BFP8 transaction (21,760 B) does not fit one 16 KB NoC packet."""
    _skip_unless_blackhole(mesh_device)
    call = _Call(mesh_device, "h2560_n640_e512_k10", 1)
    message = r"a weight transaction of 20 \S+ tiles \(21760 B\) does not fit one 16384 B NoC packet"
    for fidelity in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi):
        with pytest.raises(RuntimeError, match=message):
            call.run(ttnn.bfloat8_b, fidelity, kernel)


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("kernel", ["ring", "expert_rows"])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_moe_compute_weight_dtype_refused(mesh_device, mesh_shape, kernel):
    """W0/W1 and W2 of different dtypes, or weights of a dtype other than bfloat4_b / bfloat8_b, are refused on both
    paths (no silent misread)."""
    _skip_unless_blackhole(mesh_device)
    call = _Call(mesh_device, "h2048_n512_e256_k8", 1)
    bf8 = call.upload(ttnn.bfloat8_b)
    bf4 = call.upload(ttnn.bfloat4_b)
    (p01, p2), (mc01, mc2) = _packed(mesh_device, call.dims_name)
    # bf16 tensors on the same DRAM-sharded layout (shard shapes are in elements)
    bf16 = tuple(
        ttnn.from_torch(t, dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.TILE_LAYOUT, memory_config=mc)
        for t, mc in ((p01, mc01), (p2, mc2))
    )
    try:
        for w01, w2, message in (
            (bf8[0], bf4[1], "must share one dtype"),
            (bf4[0], bf8[1], "must share one dtype"),
            (bf8[0], bf16[1], "must share one dtype"),
            (bf16[0], bf16[1], "expected BFLOAT4_B or BFLOAT8_B"),
        ):
            call.weights[ttnn.bfloat16] = (w01, w2)
            with pytest.raises(RuntimeError, match=message):
                call.run(ttnn.bfloat16, ttnn.MathFidelity.LoFi, kernel)
    finally:
        call.weights.pop(ttnn.bfloat16, None)
        for t in bf16:
            ttnn.deallocate(t)
