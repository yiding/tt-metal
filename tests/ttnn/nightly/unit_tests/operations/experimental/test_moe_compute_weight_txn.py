# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""moe_compute with an explicit weight transaction (``weight_tiles_per_txn``): the padding-free BFLOAT4_B layout.

At H 2048 / I 512 on the 8-bank ring the op's shape rule picks 14-tile DRAM transactions, which pads W0/W1 K from 64
to 70 tiles and W2 K from 16 to 21 (whole blocks of 7 rows). With ``weight_tiles_per_txn=16`` the packers and the op
use 16-tile transactions instead (blocks of 8 rows): K is not padded, 3,072 instead of 3,584 tiles per expert. The
16-tile transaction fits one 16 KB NoC packet in BFLOAT4_B (9,216 B) but not in BFLOAT8_B (17,408 B), so bf8 with it is
refused.

The padded K rows are zeros, so dropping them leaves every product unchanged; the checks here are that both paths give
the same rows with the two layouts (bitwise), and against the FP32 reference on the rounded weights. Mismatches between
the packed layout and the call are refused by the existing page count checks, and an invalid request is refused by
name.

The helpers (inputs, reference, metrics) are those of test_moe_compute_bf8.py.
"""

import pytest
import torch
import ttnn

from tests.ttnn.nightly.unit_tests.operations.experimental.test_moe_compute_bf8 import (
    _ARMS,
    _DEVICE_PARAMS,
    _DIMS,
    _HOST_CACHE,
    _Call,
    _host_weights,
    _metrics,
    _OWN_REF_BOUNDS,
    _skip_ring_on_simulator,
    _skip_unless_blackhole,
)
from ttnn.experimental.moe_compute_utils import (
    get_weight_core_shard_maps,
    prepare_w0_w1_tensor_for_moe_compute,
    prepare_w2_tensor_for_moe_compute,
)

_PADDING_FREE = 16
_SHAPE_TXN = 14  # the op's shape rule at H 2048 / I 512 on 8 banks
_DIMS_NAME = "h2048_n512_e256_k8"


def _packed_txn(mesh_device, dims_name, txn):
    """Packed bf16 tensors with `txn`-tile transactions (None: the shape rule) and their memory configs (C++)."""
    hidden, inter, _, local, _ = _DIMS[dims_name]
    w0_w1_map, w2_map, _ = get_weight_core_shard_maps(mesh_device, hidden, inter)
    mem_kwargs = {} if txn is None else {"weight_tiles_per_txn": txn}
    mcs = ttnn.experimental.get_weight_mem_configs(
        mesh_device, num_layers=1, experts_per_device=local, hidden_size=hidden, intermediate_size=inter, **mem_kwargs
    )
    key = ("packed_txn", dims_name, txn)
    if key not in _HOST_CACHE:
        w0, w1, w2 = _host_weights(dims_name)
        pack_kwargs = {} if txn is None else {"tiles_per_txn": txn}
        _HOST_CACHE[key] = (
            prepare_w0_w1_tensor_for_moe_compute(w0, w1, 1, local, hidden, inter, w0_w1_map, **pack_kwargs),
            prepare_w2_tensor_for_moe_compute(w2, 1, local, inter, hidden, w2_map, w0_w1_map, **pack_kwargs),
        )
    return _HOST_CACHE[key], (mcs.w0_w1, mcs.w2)


class _TxnCall(_Call):
    """`_Call` with the weights packed in a given transaction and the op told about it."""

    def __init__(self, mesh_device, dims_name, tokens, txn, call_txn="same"):
        super().__init__(mesh_device, dims_name, tokens)
        self.txn = txn
        self.call_txn = txn if call_txn == "same" else call_txn

    def upload(self, dtype):
        if dtype not in self.weights:
            (p01, p2), (mc01, mc2) = _packed_txn(self.mesh_device, self.dims_name, self.txn)
            self.weights[dtype] = tuple(
                ttnn.from_torch(t, dtype=dtype, device=self.mesh_device, layout=ttnn.TILE_LAYOUT, memory_config=mc)
                for t, mc in ((p01, mc01), (p2, mc2))
            )
        return self.weights[dtype]

    def run(self, dtype, fidelity, kernel=None):
        if self.call_txn is None:
            return super().run(dtype, fidelity, kernel)
        original = ttnn.experimental.moe_compute
        txn = self.call_txn
        ttnn.experimental.moe_compute = lambda *a, **kw: original(*a, weight_tiles_per_txn=txn, **kw)
        try:
            return super().run(dtype, fidelity, kernel)
        finally:
            ttnn.experimental.moe_compute = original


def _bitwise(a, b, what):
    a, b = a.view(torch.int16), b.view(torch.int16)
    assert torch.equal(a, b), f"{what}: {int((a != b).sum())} values differ"


def _check_reference(call, out, arm="bf4_lofi"):
    dtype = _ARMS[arm][0]
    assert torch.count_nonzero(out[~call.owned]) == 0, "rows written outside the owned pages"
    own = _metrics(call.owned_rows(out), call.owned_rows(call.reference(dtype)))
    bound = _OWN_REF_BOUNDS[arm]
    assert own["rel_l2"] <= bound["rel_l2"] and own["pcc"] >= bound["pcc"], f"{arm}: {own} (bounds {bound})"


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("tokens", [1, 5, 10, 20, 32])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_padding_free_expert_rows_bitwise(mesh_device, mesh_shape, tokens):
    """Decode / MTP-verify token counts on the expert rows path: the 16-tile layout gives the 14-tile layout's rows
    bitwise (bf4 LoFi), within the bounds of the rounded-weight reference."""
    _skip_unless_blackhole(mesh_device)
    # 8 banks, 128 experts: W0/W1 K 70 -> 64 tiles (8 blocks of 8 rows), W2 K 21 -> 16 tiles per a2a iteration
    for txn, shapes in (
        (None, [(8, 1, 128, 1, 2240, 128), (8, 1, 128, 2, 672, 128)]),
        (_PADDING_FREE, [(8, 1, 128, 8, 256, 128), (8, 1, 128, 2, 512, 128)]),
    ):
        (p01, p2), _ = _packed_txn(mesh_device, _DIMS_NAME, txn)
        assert [tuple(p01.shape), tuple(p2.shape)] == shapes, txn
    dtype, fidelity = _ARMS["bf4_lofi"]
    padded = _TxnCall(mesh_device, _DIMS_NAME, tokens, None).run(dtype, fidelity, "expert_rows")
    call = _TxnCall(mesh_device, _DIMS_NAME, tokens, _PADDING_FREE)
    free = call.run(dtype, fidelity, "expert_rows")
    _check_reference(call, free)
    _bitwise(free, padded, "expert rows: 16-tile vs 14-tile layout")


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("tokens", [128])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_padding_free_ring_bitwise(mesh_device, mesh_shape, tokens):
    """A prefill-sized call on the ring: 16-tile layout equal to the 14-tile layout's ring rows and to the expert rows
    path on the same layout (bitwise)."""
    _skip_unless_blackhole(mesh_device)
    _skip_ring_on_simulator()
    dtype, fidelity = _ARMS["bf4_lofi"]
    padded = _TxnCall(mesh_device, _DIMS_NAME, tokens, None).run(dtype, fidelity, "ring")
    call = _TxnCall(mesh_device, _DIMS_NAME, tokens, _PADDING_FREE)
    free = call.run(dtype, fidelity, "ring")
    _check_reference(call, free)
    _bitwise(free, padded, "ring: 16-tile vs 14-tile layout")
    _bitwise(call.run(dtype, fidelity, "expert_rows"), free, "16-tile layout: expert rows vs ring")


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_shape_transaction_named_explicitly(mesh_device, mesh_shape):
    """Naming the shape's own transaction (14) is the default call: same rows bitwise on the expert rows path."""
    _skip_unless_blackhole(mesh_device)
    dtype, fidelity = _ARMS["bf4_lofi"]
    default = _TxnCall(mesh_device, _DIMS_NAME, 5, None).run(dtype, fidelity, "expert_rows")
    named = _TxnCall(mesh_device, _DIMS_NAME, 5, None, call_txn=_SHAPE_TXN).run(dtype, fidelity, "expert_rows")
    _bitwise(named, default, "weight_tiles_per_txn=14 vs default")


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("kernel", ["ring", "expert_rows", None])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_padding_free_bf8_refused(mesh_device, mesh_shape, kernel):
    """bf8 weights with 16-tile transactions (17,408 B > one 16 KB NoC packet) are refused on every path."""
    _skip_unless_blackhole(mesh_device)
    call = _TxnCall(mesh_device, _DIMS_NAME, 1, _PADDING_FREE)
    with pytest.raises(RuntimeError, match=r"a weight transaction of 16 \S+ tiles \(17408 B\) does not fit one 16384 B"):
        call.run(ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2, kernel)


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_invalid_transaction_requests_refused(mesh_device, mesh_shape):
    """Only 16 is taken, and only where the shape's own transaction is 14 (no bias, 8 banks): other values, and the
    first model's dims (20-tile shape), are refused by get_weight_mem_configs and by moe_compute."""
    _skip_unless_blackhole(mesh_device)
    for dims_name, txn, message in (
        (_DIMS_NAME, 15, "is not taken"),
        (_DIMS_NAME, 20, "is not taken"),
        ("h2560_n640_e512_k10", 16, "over a 14-tile shape"),
    ):
        hidden, inter, _, local, _ = _DIMS[dims_name]
        with pytest.raises(RuntimeError, match=message):
            ttnn.experimental.get_weight_mem_configs(
                mesh_device,
                num_layers=1,
                experts_per_device=local,
                hidden_size=hidden,
                intermediate_size=inter,
                weight_tiles_per_txn=txn,
            )
        call = _TxnCall(mesh_device, dims_name, 1, None, call_txn=txn)
        for kernel in ("ring", "expert_rows"):
            with pytest.raises(RuntimeError, match=message):
                call.run(ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, kernel)


@pytest.mark.parametrize("device_params", _DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("kernel", ["ring", "expert_rows"])
@pytest.mark.parametrize("mesh_shape, mesh_device", [((1, 1), (1, 1))], indirect=["mesh_device"])
def test_layout_call_mismatch_refused(mesh_device, mesh_shape, kernel):
    """Weights packed in one transaction and called with the other are refused (no silent misread of the blocks)."""
    _skip_unless_blackhole(mesh_device)
    for packed, called in ((None, _PADDING_FREE), (_PADDING_FREE, None)):
        call = _TxnCall(mesh_device, _DIMS_NAME, 1, packed, call_txn=called)
        with pytest.raises(RuntimeError):
            call.run(ttnn.bfloat4_b, ttnn.MathFidelity.LoFi, kernel)


def test_moe_compute_capabilities_no_device():
    """The build reports what a caller's layout may need: BFLOAT8_B expert weights and the explicit transaction."""
    caps = set(ttnn.experimental.moe_compute_capabilities())
    assert {"expert_weights_bfloat8_b", "weight_tiles_per_txn"} <= caps
