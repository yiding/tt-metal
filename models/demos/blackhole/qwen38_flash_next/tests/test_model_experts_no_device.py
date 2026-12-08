# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contracts of the dims-parameterized routed-expert cache (``ttnn/model_experts.py``) and the all-resident
experts (``ttnn/resident_experts.py``): packed shapes and bytes per dtype (equal to ``bf4_pack``'s at the reference
dims), the cache identity (model, dtype and layout keyed, the reference converter's sources outside it), the dtype option and
its ``moe_compute`` arguments, the padding-free bf4 layout and the op-capability guard, the experts-per-call cap, the
all-resident plan and its refused switches.

With ``TT_METAL_SIMULATOR`` set (ttnn's host block-float encoders need a MetalContext; the simulator gives one without
the cards), one synthetic 128-expert group at the 2048 / 512 expert shape is packed and written in both dtypes and
checked against the documented layout and the packer's BF16 tensor."""

from __future__ import annotations

import os

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.manifests import UnsupportedModelDims
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack, hybrid, model_experts, resident_experts
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

BF4 = model_experts.EXPERT_DTYPES["bf4"]
BF8 = model_experts.EXPERT_DTYPES["bf8"]
SMALL = {"hidden_size": 2048, "intermediate_size": 512}  # the second model's routed expert


@pytest.mark.parametrize("ring_size", [7, 8])
def test_reference_shape_packs_exactly_as_bf4_pack(ring_size):
    shapes = model_experts.slot_shapes(ring_size=ring_size, expert_dtype=BF4, hidden_size=2560, intermediate_size=640)
    assert shapes == bf4_pack.group_shard_shapes(ring_size=ring_size)
    assert {name: model_experts.shard_bytes(shape, BF4) for name, shape in shapes.items()} == (
        bf4_pack.group_shard_bytes(ring_size=ring_size)
    )


def test_small_expert_shapes_and_bytes_per_dtype():
    # bf4 on the 8-bank ring: 16-tile transactions, blocks of 8 K rows, no padding (gate/up K 64, down K 16):
    # W0/W1 one bank piece of 8 blocks x 256 rows per expert, W2 2 a2a iterations x 16 K tiles
    bf4 = model_experts.slot_shapes(ring_size=8, expert_dtype=BF4, **SMALL)
    assert bf4 == {"w0_w1": (8, 1, 128, 8, 256, 128), "w2": (8, 1, 128, 2, 512, 128)}
    # bf8 (16 bf8 tiles exceed a 16 KB packet) keeps the op's 14-tile shape rule: K padded to whole blocks of 7 rows
    # (70 rows of tiles for 64, 21 for 16)
    bf8 = model_experts.slot_shapes(ring_size=8, expert_dtype=BF8, **SMALL)
    assert bf8 == {"w0_w1": (8, 1, 128, 1, 2240, 128), "w2": (8, 1, 128, 2, 672, 128)}
    for dtype in (BF4, BF8):  # the 7-bank ring keeps the shape rule
        assert model_experts.slot_shapes(ring_size=7, expert_dtype=dtype, **SMALL) == {
            "w0_w1": (7, 1, 128, 12, 224, 128),
            "w2": (7, 1, 128, 3, 672, 128),
        }
    # bf4 576 B / bf8 1088 B per tile: bf4 is 64 x (2 x 16) + 16 x 64 = 3,072 tiles per expert, 14.3 % under the
    # padded 3,584 (264,241,152 B per group)
    assert sum(model_experts.shard_bytes(shape, BF4) for shape in bf4.values()) == 226_492_416
    assert sum(model_experts.shard_bytes(shape, BF8) for shape in bf8.values()) == 499_122_176
    assert (BF4.tile_bytes, BF8.tile_bytes) == (576, 1088)


def test_layout_transaction_per_dtype_and_ring():
    small = {"hidden_size": 2048, "intermediate_size": 512}
    assert model_experts.layout_tiles_per_txn(BF4, 8, **small) == model_experts.PADDING_FREE_TILES_PER_TXN == 16
    assert model_experts.layout_tiles_per_txn(BF8, 8, **small) == 14  # 16 x 1088 B > 16 KB
    assert model_experts.layout_tiles_per_txn(BF4, 7, **small) == 14
    assert model_experts.shape_tiles_per_txn(8, **small) == 14
    # the reference expert keeps its padding-free 20-tile shape rule
    assert model_experts.layout_tiles_per_txn(BF4, 8, hidden_size=2560, intermediate_size=640) == 20


def test_dtype_option_and_fidelity(monkeypatch):
    assert model_experts.expert_dtype_from_env({}) is BF4
    with pytest.raises(ValueError):  # allow-pytest.raises: option contract
        model_experts.expert_dtype_from_env({model_experts.EXPERT_DTYPE_ENV: "bf2"})
    if DIMS.manifest.reference_dims:
        with pytest.raises(UnsupportedModelDims):  # allow-pytest.raises: the reference model is bf4 only
            model_experts.expert_dtype_from_env({model_experts.EXPERT_DTYPE_ENV: "bf8"})
    else:
        assert model_experts.expert_dtype_from_env({model_experts.EXPERT_DTYPE_ENV: "BF8"}) is BF8
    import ttnn

    # the call names the layout's transaction where it is not the op's shape rule (bf4 at 2048 / 512 on 8 banks)
    padding_free = model_experts.layout_tiles_per_txn(BF4, 8) != model_experts.shape_tiles_per_txn(8)
    assert padding_free == (not DIMS.manifest.reference_dims and (DIMS.hidden_size, DIMS.expert_intermediate_size) == (2048, 512))
    bf4_kwargs = {"weight_tiles_per_txn": 16} if padding_free else {}
    assert model_experts.moe_compute_kwargs(BF4, ring_size=8) == bf4_kwargs
    assert model_experts.moe_compute_kwargs(BF4, ring_size=7) == {}
    assert model_experts.moe_compute_kwargs(BF8, ring_size=8) == {"math_fidelity": ttnn.MathFidelity.HiFi2}

    class Slot:
        def __init__(self, dtype, ring_size=8):
            self.dtype = dtype
            self.shape = (ring_size, 1, 128, 1, 256, 128)

    assert moe_module.routed_fidelity_kwargs(Slot(ttnn.bfloat4_b)) == ({} if DIMS.manifest.reference_dims else bf4_kwargs)
    assert moe_module.routed_fidelity_kwargs(Slot(ttnn.bfloat4_b, ring_size=7)) == {}
    # the MoE layer's expected slot memory configs follow the run's dtype layout (as the cache's slots do)
    for name, kwargs in (("bf4", bf4_kwargs), ("bf8", {})):
        monkeypatch.setenv(model_experts.EXPERT_DTYPE_ENV, name)
        if DIMS.manifest.reference_dims and name == "bf8":
            continue
        assert moe_module._memory_config_layout_kwargs(8) == kwargs
        assert moe_module._memory_config_layout_kwargs(7) == {}
    # the reference dims take BFLOAT4_B only (the dtype check refuses BFLOAT8_B there): their call stays unchanged
    bf8_kwargs = {} if DIMS.manifest.reference_dims else {"math_fidelity": ttnn.MathFidelity.HiFi2}
    assert moe_module.routed_fidelity_kwargs(Slot(ttnn.bfloat8_b)) == bf8_kwargs
    assert ttnn.bfloat4_b in moe_module.ROUTED_EXPERT_DTYPES
    assert (ttnn.bfloat8_b in moe_module.ROUTED_EXPERT_DTYPES) == (not DIMS.manifest.reference_dims)


ALL_OP_CAPABILITIES = frozenset({model_experts.OP_CAPABILITY_BF8, model_experts.OP_CAPABILITY_TILES_PER_TXN})


def test_bf8_refused_at_the_reference_dims_and_tp4(monkeypatch):
    monkeypatch.setattr(model_experts, "moe_compute_capabilities", lambda: ALL_OP_CAPABILITIES)
    for tp in (1, 2, 4):
        model_experts.require_op_support(BF4, tp, ring_size=8)
    if DIMS.manifest.reference_dims:
        for tp in (1, 2, 4):
            with pytest.raises(UnsupportedModelDims, match="cache only"):  # allow-pytest.raises: loud refusal
                model_experts.require_op_support(BF8, tp, ring_size=8)
    else:
        model_experts.require_op_support(BF8, 1, ring_size=8)
        model_experts.require_op_support(BF8, 2, ring_size=8)
        with pytest.raises(UnsupportedModelDims, match="TP4"):  # allow-pytest.raises: loud refusal
            model_experts.require_op_support(BF8, 4, ring_size=8)


@pytest.mark.parametrize(
    "available",
    [frozenset(), frozenset({model_experts.OP_CAPABILITY_BF8}), ALL_OP_CAPABILITIES],
    ids=["first-form", "bf8-only", "all"],
)
def test_op_capability_guard(monkeypatch, available):
    """A tt-metal build whose moe_compute lacks what the dtype or the packed layout needs is refused by name (an older
    build reads both without an error and computes garbage)."""

    monkeypatch.setattr(model_experts, "moe_compute_capabilities", lambda: available)
    cases = ((BF4, 8), (BF4, 7), (BF8, 8), (BF8, 7))
    for expert_dtype, ring_size in cases:
        needed = model_experts.required_op_capabilities(expert_dtype, ring_size)
        if DIMS.manifest.reference_dims:
            assert needed == ()
            if expert_dtype is BF8:
                continue  # refused as a dtype (test above)
        elif expert_dtype is BF8:
            assert needed == (model_experts.OP_CAPABILITY_BF8,)
        else:
            padding_free = model_experts.layout_tiles_per_txn(BF4, ring_size) == 16
            assert needed == ((model_experts.OP_CAPABILITY_TILES_PER_TXN,) if padding_free else ())
        if set(needed) <= available:
            model_experts.require_op_support(expert_dtype, 2, ring_size=ring_size)
        else:
            with pytest.raises(model_experts.MoEComputeBuildError, match="lacks"):  # allow-pytest.raises: loud refusal
                model_experts.require_op_support(expert_dtype, 2, ring_size=ring_size)


def test_op_capabilities_of_the_loaded_build():
    """This revision's moe_compute reports both capabilities; a build without the query reports none (refused wherever
    the model needs one)."""

    import ttnn

    query = getattr(ttnn.experimental, "moe_compute_capabilities", None)
    if query is None:
        assert model_experts.moe_compute_capabilities() == frozenset()
        pytest.skip(f"the loaded ttnn ({ttnn.__file__}) predates moe_compute_capabilities")
    assert model_experts.moe_compute_capabilities() == ALL_OP_CAPABILITIES


def test_identity_keyed_by_model_and_dtype_outside_the_reference_converter():
    four = model_experts.ModelExpertCacheIdentity.current(8, BF4)
    eight = model_experts.ModelExpertCacheIdentity.current(8, BF8)
    assert four.key != eight.key and four.key != model_experts.ModelExpertCacheIdentity.current(7, BF4).key
    assert four.model == DIMS.manifest.key and (four.hidden_size, four.intermediate_size) == (
        DIMS.hidden_size,
        DIMS.expert_intermediate_size,
    )
    sources = dict(four.converter_sources)
    assert "models/demos/blackhole/qwen38_flash_next/ttnn/model_experts.py" in sources
    assert not any(path.endswith(("ttnn/bf4.py", "bf4_pack.py", "bf4_pair_pack.py")) for path in sources)
    assert any(path.endswith("bfloat8.cpp") for path in sources)
    other = dict(four.__dict__, model="another-model")
    assert model_experts.ModelExpertCacheIdentity(**other).key != four.key
    # the layout's transaction is part of the key: a cache of one layout never loads for another
    assert four.tiles_per_txn == model_experts.layout_tiles_per_txn(BF4, 8)
    assert eight.tiles_per_txn == model_experts.layout_tiles_per_txn(BF8, 8)
    relaid = model_experts.ModelExpertCacheIdentity(**dict(four.__dict__, tiles_per_txn=four.tiles_per_txn + 2))
    assert relaid.key != four.key
    with pytest.raises(ValueError, match="transactions"):  # allow-pytest.raises: identity contract
        model_experts.ModelExpertCache("/nonexistent", relaid)
    with pytest.raises(ValueError):  # allow-pytest.raises: identity contract
        model_experts.ModelExpertCacheIdentity(**dict(four.__dict__, expert_dtype="bf2"))
    with pytest.raises(ValueError):  # allow-pytest.raises: identity contract
        model_experts.ModelExpertCacheIdentity(**dict(four.__dict__, ring_size=12))
    assert model_experts.CACHE_DIRECTORY not in ("bf4-groups", "bf4-pairs")


def test_layer_keys_and_numbers():
    keys = model_experts.MOE_LAYER_KEYS
    assert len(keys) == DIMS.layers + DIMS.mtp_layers
    assert model_experts.moe_layer_number("mtp", 0) == DIMS.layers == hybrid.MTP_MOE_LAYER
    assert model_experts.moe_layer_key(DIMS.layers - 1) == ("backbone", DIMS.layers - 1)
    with pytest.raises(ValueError):  # allow-pytest.raises: layer contract
        model_experts.validate_layer_request("backbone", DIMS.layers)


def test_experts_per_call_cap_and_slot_shards(monkeypatch):
    monkeypatch.setattr(model_experts, "ROUTED_EXPERTS", 256)
    assert model_experts.experts_per_call(2) == 128  # two groups per call, capped at the 128 a card holds
    with pytest.raises(UnsupportedModelDims):  # allow-pytest.raises: TP1 would need 256-expert calls
        model_experts.experts_per_call(1)
    with pytest.raises(UnsupportedModelDims):  # allow-pytest.raises: TP4 holds 64 experts per card
        model_experts.experts_per_call(4)
    assert model_experts.slots_per_device(2) == 1
    assert model_experts.slot_device_shards(2, 0) == (0, 1)
    monkeypatch.setattr(model_experts, "ROUTED_EXPERTS", 512)
    assert model_experts.slots_per_device(2) == 2
    assert model_experts.slot_device_shards(2, 1) == (1, 3)
    assert model_experts.slot_device_shards(4, 0) == (0, 1, 2, 3)
    assert model_experts.experts_per_call(4) == 128


def test_offload_switches_are_refused():
    assert resident_experts.offload_requests({}) == ()
    assert resident_experts.offload_requests({hybrid.RESIDENT_LAYERS_ENV: "all"}) == ()
    environ = {
        hybrid.RESIDENT_LAYERS_ENV: "0-11",
        hybrid.RESIDENT_MTP_ENV: "0",
        hybrid.EXPERT_CACHE_ENV: "3:128",
        "QWEN38_EXPERT_CACHE": "on",
    }
    assert len(resident_experts.offload_requests(environ)) == 4
    # the layer-major prefill runs on the resident streamer (nothing streamed): its switch is no offload request
    assert resident_experts.offload_requests({"QWEN38_STREAMED_PREFILL": "1"}) == ()
    with pytest.raises(RuntimeError, match="resident"):  # allow-pytest.raises: loud refusal
        resident_experts.refuse_offload(environ)
    assert resident_experts.offload_requests({"QWEN38_EXPERT_CACHE": "0"}) == ()


def test_all_resident_plan_places_every_layer_or_refuses():
    layer = 264_241_152
    count = DIMS.layers + 1
    free = 20 * 10**9
    plan = resident_experts.plan_all_resident(
        free_bytes_per_device=free,
        layer_bytes_per_device=layer,
        unallocated_state_bytes_per_device=10**9,
        workspace_bytes_per_device=4 << 30,
        trace_bytes_per_device=600 << 20,
        mtp=True,
    )
    assert plan.resident == tuple(range(count)) and plan.offloaded == () and plan.mtp_layer == "resident"
    assert plan.streaming_slot_bytes_per_device == 0 and plan.source == "all-resident"
    with pytest.raises(RuntimeError, match="all .* MoE layers resident"):  # allow-pytest.raises: loud refusal
        resident_experts.plan_all_resident(
            free_bytes_per_device=count * layer, layer_bytes_per_device=layer, workspace_bytes_per_device=1, mtp=True
        )


@pytest.mark.skipif(DIMS.manifest.reference_dims, reason="the all-resident budget is the second model's (TP2)")
def test_card_budget_per_dtype_at_tp2():
    assert resident_experts.moe_layers() == 41
    assert resident_experts.expert_bytes_per_card(BF4) == 41 * 226_492_416  # padding-free 16-tile layout
    assert resident_experts.expert_bytes_per_card(BF8) == 41 * 499_122_176
    assert resident_experts.sequence_bytes(32768) == 32768 * 11_968 + resident_experts.GDN_STATE_BYTES
    assert round(resident_experts.GDN_STATE_BYTES / 1e6, 1) == 32.4
    # bf4 (padding-free): four 262k sequences fit with the 4 GiB workspace (the 14-tile layout was 0.2 GB over);
    # bf8: one 262k sequence does
    assert resident_experts.card_budget("bf4", 262144, 4).fits
    assert resident_experts.card_budget("bf4", 131072, 4).fits
    assert resident_experts.card_budget("bf8", 262144, 1).fits
    assert resident_experts.card_budget("bf8", 131072, 2).fits is False


@pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR"), reason="ttnn's host block-float encoders need a MetalContext"
)
@pytest.mark.parametrize("dtype_name", ["bf4", "bf8"])
def test_small_group_packs_to_the_documented_layout(tmp_path, monkeypatch, dtype_name):
    import ttnn

    expert_dtype = model_experts.EXPERT_DTYPES[dtype_name]
    monkeypatch.setattr(model_experts, "HIDDEN_SIZE", 2048)
    monkeypatch.setattr(model_experts, "INTERMEDIATE_SIZE", 512)
    monkeypatch.setattr(
        model_experts,
        "slot_shapes",
        lambda *, ring_size, expert_dtype, experts=128: _small_shapes(ring_size, experts, expert_dtype),
    )
    generator = torch.Generator().manual_seed(7)
    gate_up = (torch.randn((128, 1024, 2048), generator=generator) * 0.02).to(torch.bfloat16)
    down = (torch.randn((128, 2048, 512), generator=generator) * 0.02).to(torch.bfloat16)
    packed = model_experts.pack_group(gate_up, down, ring_size=8, expert_dtype=expert_dtype)
    shapes = _small_shapes(8, 128, expert_dtype)
    for name, tensor in packed.items():
        assert tuple(tensor.shape) == shapes[name] and tensor.dtype == expert_dtype.dtype
    # the stored values are the packer's BF16 tensor rounded to the dtype: zero padding stays zero, bf8 is within
    # one bf8 mantissa step of each value's 16-value block maximum
    from ttnn.experimental.moe_compute_utils import prepare_w0_w1_tensor_for_moe_compute

    w01_map, _ = bf4_pack.ring_shard_maps(2048, 512, 8)
    gate_up_t = gate_up.transpose(1, 2).unsqueeze(0).contiguous()
    gate, up = torch.split(gate_up_t, 512, dim=-1)
    txn = model_experts.layout_tiles_per_txn(expert_dtype, 8, **SMALL)
    prepared = prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, 128, 2048, 512, w01_map, tiles_per_txn=txn).float()
    if dtype_name == "bf4":  # padding-free: no stored zero is a pad tile
        assert txn == 16 and tuple(prepared.shape) == shapes["w0_w1"]
    stored = ttnn.to_torch(packed["w0_w1"]).float()
    assert torch.equal(stored[prepared == 0], prepared[prepared == 0])
    error = (stored - prepared).abs().max().item()
    scale = prepared.abs().max().item()
    assert error <= scale * (2**-6 if dtype_name == "bf8" else 2**-2), (dtype_name, error, scale)
    paths = {}
    for name in model_experts.TENSOR_NAMES:
        path = tmp_path / f"{name}.tensorbin"
        zero = ttnn.from_torch(
            torch.zeros(shapes[name], dtype=torch.bfloat16), dtype=expert_dtype.dtype, layout=ttnn.TILE_LAYOUT
        )
        offset = model_experts.write_tensorbin(
            path, [zero, packed[name]], name=name, ring_size=8, expert_dtype=expert_dtype
        )
        assert offset % 64 == 0
        assert path.stat().st_size - offset == 2 * model_experts.shard_bytes(shapes[name], expert_dtype)
        paths[name] = path
    loaded = ttnn.get_device_tensors(ttnn.load_tensor(paths["w2"]))
    assert len(loaded) == 2 and torch.equal(ttnn.to_torch(loaded[1]).float(), ttnn.to_torch(packed["w2"]).float())
    assert not ttnn.to_torch(loaded[0]).float().any()


def _small_shapes(ring_size, experts, expert_dtype):
    dims = model_experts.packed_block_dims(ring_size=ring_size, expert_dtype=expert_dtype, **SMALL)
    return {name: (ring_size, 1, experts, *dims[name], 128) for name in model_experts.TENSOR_NAMES}
