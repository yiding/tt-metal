# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contracts of the topology-free BF4 expert-group cache and the MoE's per-group ``moe_compute`` calls, at
any ``QWEN38_TP``: the identity, the documented byte layout (the CPU kernel and the prefill streamer read it
directly), the tile map, the decoder, the group placement per TP, the per-slot mappings, and the host fallback's math.
With the checkpoint and the built cache present, one expert of the real cache decodes to ``bfp4_round`` of the
checkpoint exactly."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import bf4, bf4_pack
from models.demos.blackhole.qwen38_flash_next.ttnn import moe as moe_module

RING = 8
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache")) / "caches"


def test_group_shards_are_the_ep4_per_device_packed_tensors():
    shapes = bf4_pack.group_shard_shapes(ring_size=RING)
    assert shapes == {"w0_w1": (8, 1, 128, 10, 320, 128), "w2": (8, 1, 128, 5, 320, 128)}
    assert bf4_pack.group_shard_bytes(ring_size=RING) == {"w0_w1": 235_929_600, "w2": 117_964_800}
    # the EP4 cache's per-device payload and slot shapes, split by groups instead of devices
    assert bf4.packed_bf4_bytes_per_device(ring_size=RING) == (235_929_600, 117_964_800)
    for name, shape in bf4.canonical_packed_shapes(ring_size=RING).items():
        assert shape[:2] + (128,) + shape[3:] == shapes[name]
    assert bf4.expert_run_bytes(ring_size=RING) == {"w0_w1": 230_400, "w2": 115_200}
    assert sum(bf4_pack.group_shard_bytes(ring_size=RING).values()) * 4 == 1_415_577_600  # one layer
    # ring 7 (a harvested die) has its own layout, with the same API
    assert bf4_pack.group_shard_shapes(ring_size=7)["w0_w1"][2] == 128


def test_identity_has_no_topology_and_rekeys_on_sources_or_ring():
    identity = bf4.BF4GroupCacheIdentity.for_ring(RING)
    fields = json.dumps(identity.__dict__, default=str)
    assert "mesh" not in fields and "physical" not in fields and "bank_ring_order" not in fields
    assert identity.key == bf4.BF4GroupCacheIdentity.for_ring(RING).key
    assert identity.key != bf4.BF4GroupCacheIdentity.for_ring(7).key
    sources = dict(identity.converter_sources)
    assert "models/demos/blackhole/qwen38_flash_next/ttnn/bf4_pack.py" in sources
    assert any(path.endswith("moe_compute_utils.py") for path in sources)
    assert any(path.endswith("bfp_tile_encode.hpp") for path in sources)
    changed = dict(identity.__dict__)
    changed["converter_sources"] = tuple((path, "0" * 64) for path, _digest in identity.converter_sources)
    assert bf4.BF4GroupCacheIdentity(**changed).key != identity.key
    for field, value in (("ring_size", 12), ("groups", 2), ("checkpoint_revision", "0" * 40), ("format_version", 0)):
        with pytest.raises(ValueError):  # allow-pytest.raises: identity contract
            bf4.BF4GroupCacheIdentity(**{**identity.__dict__, field: value})


def test_expert_byte_runs_match_the_ep4_caches_device_ranges():
    """Group g is the EP4 cache's device g, so the group file's expert runs are the EP4 tensorbin's ranges."""

    for name, shape in bf4.canonical_packed_shapes(ring_size=RING).items():
        for expert in (0, 1, 127, 128, 300, 511):
            legacy = bf4._expert_byte_ranges(shape, expert, (10, 11, 12, 13))
            runs = bf4.expert_byte_runs(expert, ring_size=RING, data_offset=640, name=name)
            assert runs == tuple((640 + offset, size) for offset, size in legacy)
    first, last = bf4.expert_byte_runs(511, ring_size=RING, data_offset=640, name="w2")[::7]
    assert last[0] + last[1] == 640 + 4 * 117_964_800  # the expert's last run ends the file


def test_tile_map_is_the_documented_closed_form():
    """The generated tile map equals the closed form the lab note documents for the 8-bank ring."""

    luts = bf4.expert_tile_luts(RING)
    n = [3, 2, 3, 2, 3, 2, 3, 2]
    s = [0, 3, 5, 8, 10, 13, 15, 18]
    w01 = []
    for core in range(8):
        for j in range(8):  # pair blocks
            for r in range(10):
                kt = 10 * j + r
                w01 += [(0, kt, s[core]), (1, kt, s[core]), (0, kt, s[core] + 1), (1, kt, s[core] + 1)]
        if n[core] == 3:
            for j in range(4):  # half blocks
                for r in range(10):
                    m = 10 * j + r
                    w01 += [(0, 2 * m, s[core] + 2), (1, 2 * m, s[core] + 2)]
                    w01 += [(0, 2 * m + 1, s[core] + 2), (1, 2 * m + 1, s[core] + 2)]
    assert luts["w0_w1"].tolist() == [list(item) for item in w01]
    w2 = []
    for core in range(8):
        korder = [t for q in range(8) for t in range(s[(core - q) % 8], s[(core - q) % 8] + n[(core - q) % 8])]
        for block in range(5):
            for r in range(10):
                if block < 4:
                    k = korder[r + 10 * (block % 2)]
                    w2 += [(2, k, 10 * core + 4 * (block // 2) + c) for c in range(4)]
                else:
                    w2 += [(2, korder[2 * r], 10 * core + 8), (2, korder[2 * r], 10 * core + 9)]
                    w2 += [(2, korder[2 * r + 1], 10 * core + 8), (2, korder[2 * r + 1], 10 * core + 9)]
    assert luts["w2"].tolist() == [list(item) for item in w2]
    perms = bf4.expert_tile_permutations(RING)
    assert sorted(perms["w0_w1"].tolist()) == list(range(3200)) and sorted(perms["w2"].tolist()) == list(range(1600))


def _encode_tile(values: np.ndarray) -> bytes:
    """A reference Bfp4_b encoder of one exactly representable 32x32 tile (shared exponent = the face row's max)."""

    out = bytearray(576)
    faces = values.reshape(2, 16, 2, 16).transpose(0, 2, 1, 3).reshape(64, 16)
    for row, face_row in enumerate(faces):
        exponents = [np.frexp(abs(v))[1] + 126 if v else 0 for v in face_row]
        shared = max(exponents)
        out[row] = shared
        for j, v in enumerate(face_row):
            magnitude = int(round(abs(v) / 2.0 ** (shared - 129))) if v else 0
            assert magnitude <= 7
            code = magnitude | (8 if v < 0 and magnitude else 0)
            out[64 + 8 * row + j // 2] |= code << (4 * (j % 2))
    return bytes(out)


def test_decoder_reads_the_documented_tile_encoding():
    generator = np.random.default_rng(38)
    tiles = []
    for scale in (1.0, 2.0**-7, 2.0**5):
        mantissas = generator.integers(-7, 8, size=(32, 32))
        mantissas[:, 0], mantissas[:, 16] = 7, -7  # every face row holds a top code: its exponent is the scale
        tiles.append(mantissas * scale / 4)
    raw = b"".join(_encode_tile(tile) for tile in tiles)
    decoded = bf4.decode_bfp4_tiles(raw)
    assert np.array_equal(decoded, np.stack(tiles).astype(np.float32))


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_group_placement_and_slot_mappings_per_tp(tp_size):
    slots = bf4.group_slots_per_device(tp_size)
    assert slots == 4 // tp_size
    assert sorted(g for d in range(tp_size) for g in bf4.device_groups(tp_size, d)) == [0, 1, 2, 3]
    assert [bf4.slot_groups(tp_size, j) for j in range(slots)] == [
        tuple(d * slots + j for d in range(tp_size)) for j in range(slots)
    ]
    owners = moe_module._expert_owner_mapping(tp_size)
    mappings = moe_module._expert_group_mappings(tp_size)
    assert owners.shape == (tp_size, 512) and len(mappings) == slots
    experts = torch.arange(512)
    for device in range(tp_size):
        owned = owners[device] == device
        assert int(owned.sum()) == 512 // tp_size
        local = [mapping[device] == device for mapping in mappings]
        # each call holds exactly its slot's group; the calls are disjoint and their union is the device's experts
        for slot, mask in enumerate(local):
            group = bf4.slot_groups(tp_size, slot)[device]
            assert torch.equal(mask, experts // 128 == group)
        assert torch.equal(torch.stack(local).sum(0) == 1, owned)
        # every other expert maps to a value no device has (the op compares its own row with its coordinate)
        for mapping in mappings:
            values = set(mapping[device][mapping[device] != device].tolist())
            assert values <= {moe_module.NOT_LOCAL_EXPERT}
    # the weighted reduce's ownership test (owner % mesh_cols == my_col) keeps exactly the device's union
    for device in range(tp_size):
        assert torch.equal(owners[0] % tp_size == device, owners[device] == device)


@pytest.mark.parametrize("tp_size, experts", [(1, 128), (1, 256), (2, 128), (2, 256), (4, 128)])
def test_wide_slots_hold_consecutive_groups_and_their_mappings_mark_exactly_them(tp_size, experts):
    """U14: a weight slot of ``experts`` holds ``experts / 128`` consecutive groups of its device; the slot mappings
    mark exactly those experts (in the slot's local order), the calls are disjoint and cover the device's experts."""

    calls = bf4.expert_slots_per_device(tp_size, experts)
    assert calls == 512 // tp_size // experts
    mappings = moe_module._expert_slot_mappings(tp_size, experts)
    assert len(mappings) == calls
    experts_ids = torch.arange(512)
    owners = moe_module._expert_owner_mapping(tp_size)
    for device in range(tp_size):
        covered = torch.zeros(512, dtype=torch.int64)
        for slot in range(calls):
            groups = bf4.slot_device_groups(tp_size, slot, experts)[device]
            assert len(groups) == experts // 128
            assert list(groups) == list(range(groups[0], groups[0] + len(groups)))  # consecutive: one file range
            assert set(groups) <= set(bf4.device_groups(tp_size, device))
            mask = mappings[slot][device] == device
            assert torch.equal(mask, torch.isin(experts_ids // 128, torch.tensor(groups)))
            # the slot's local expert l is global expert first + l: the groups in order, 128 each
            local = torch.nonzero(mask).flatten()
            assert torch.equal(local, torch.arange(groups[0] * 128, groups[0] * 128 + experts))
            values = set(mappings[slot][device][~mask].tolist())
            assert values <= {moe_module.NOT_LOCAL_EXPERT}
            covered += mask.long()
        assert torch.equal(covered == 1, owners[device] == device) and int(covered.max()) == 1
    if experts == 128:
        assert all(torch.equal(a, b) for a, b in zip(mappings, moe_module._expert_group_mappings(tp_size)))
        assert [bf4.slot_device_groups(tp_size, j)[d][0] for j in range(calls) for d in range(tp_size)] == [
            bf4.slot_groups(tp_size, j)[d] for j in range(calls) for d in range(tp_size)
        ]


def test_wide_slot_widths_per_tp_and_the_switch(monkeypatch):
    monkeypatch.delenv(bf4.EXPERTS_PER_CALL_ENV, raising=False)
    monkeypatch.delenv(bf4.STREAM_EXPERTS_PER_CALL_ENV, raising=False)
    assert [bf4.experts_per_call(tp) for tp in (1, 2, 4)] == [256, 256, 128]
    assert [bf4.stream_experts_per_call(tp) for tp in (1, 2, 4)] == [256, 256, 128]
    monkeypatch.setenv(bf4.EXPERTS_PER_CALL_ENV, "128")
    assert [bf4.experts_per_call(tp) for tp in (1, 2, 4)] == [128, 128, 128]
    assert bf4.stream_experts_per_call(2) == 128
    monkeypatch.setenv(bf4.STREAM_EXPERTS_PER_CALL_ENV, "256")
    assert bf4.stream_experts_per_call(2) == 256 and bf4.experts_per_call(2) == 128
    for tp, value in ((4, "256"), (2, "512"), (1, "64")):
        monkeypatch.setenv(bf4.EXPERTS_PER_CALL_ENV, value)
        with pytest.raises(ValueError):  # allow-pytest.raises: TP4 holds 128 per card; only 128 / 256 exist
            bf4.experts_per_call(tp)
    with pytest.raises(ValueError):  # allow-pytest.raises: no 256-expert call at TP4
        moe_module._expert_slot_mappings(4, 256)
    assert moe_module.CALL_WIDTHS == tuple(w for w in (128, 256) if w <= 512 // moe_module.TP_SIZE)


@pytest.mark.parametrize("ring_size", [7, 8])
def test_wide_slot_shapes_and_bytes_are_whole_groups(ring_size):
    groups = bf4_pack.group_shard_shapes(ring_size=ring_size)
    wide = bf4.expert_slot_shapes(ring_size=ring_size, experts=256)
    for name in bf4_pack.TENSOR_NAMES:
        assert wide[name][:2] == groups[name][:2] and wide[name][2] == 256 and wide[name][3:] == groups[name][3:]
        assert bf4_pack.shard_bytes(wide[name]) == 2 * bf4_pack.group_shard_bytes(ring_size=ring_size)[name]
    assert bf4.expert_slot_shapes(ring_size=ring_size) == groups


@pytest.mark.parametrize("ring_size, count", [(8, 2), (7, 2), (8, 1)])
def test_interleave_puts_each_banks_group_shards_back_to_back(ring_size, count):
    """The staging byte order of a ``count * 128`` slot: bank b's HEIGHT shard (the b-th 1/ring of the per-device
    tensor) is the slot's groups' bank-b shards in group order, so local expert ``g * 128 + l`` (g-th group of the slot)
    has its bank-b run at ``(b * count * 128 + g * 128 + l) * run`` -- the file's ``expert_byte_runs`` run of that
    expert, relocated."""

    run = 3  # bytes per (expert, bank) run, scaled down from 230,400 / 115,200
    shard = ring_size * 128 * run
    generator = torch.Generator().manual_seed(14)
    file_bytes = torch.randint(0, 256, (4 * shard,), dtype=torch.uint8, generator=generator)
    first_group = 4 - count
    source = file_bytes[first_group * shard : (first_group + count) * shard]
    destination = torch.zeros(count * shard, dtype=torch.uint8)
    bf4.interleave_groups_into(destination, source, ring_size=ring_size, count=count)
    for local in (0, 1, 127, count * 128 - 1):
        group, in_group = divmod(local, 128)
        file_runs = [
            (first_group + group) * shard + (bank * 128 + in_group) * run for bank in range(ring_size)
        ]
        for bank, file_offset in enumerate(file_runs):
            slot_offset = (bank * count * 128 + local) * run
            assert torch.equal(destination[slot_offset : slot_offset + run], file_bytes[file_offset : file_offset + run])
            assert slot_offset // (count * 128 * run) == bank  # inside bank b's HEIGHT shard
    with pytest.raises(ValueError):  # allow-pytest.raises: sizes must match
        bf4.interleave_groups_into(destination[:-1], source, ring_size=ring_size, count=count)


def test_file_runs_match_the_documented_layout_used_by_the_interleave():
    runs = bf4.expert_byte_runs(300, ring_size=8, data_offset=640, name="w0_w1")
    run = bf4.expert_run_bytes(ring_size=8)["w0_w1"]
    shard = bf4_pack.group_shard_bytes(ring_size=8)["w0_w1"]
    assert runs[3] == (640 + 2 * shard + (3 * 128 + 44) * run, run)


def test_moe_layer_numbers_cover_backbone_then_mtp():
    assert bf4.moe_layer_number("backbone", 0) == 0 and bf4.moe_layer_number("backbone", 47) == 47
    assert bf4.moe_layer_number("mtp", 0) == 48 and bf4.moe_layer_key(48) == ("mtp", 0)
    with pytest.raises(ValueError):  # allow-pytest.raises: key contract
        bf4.moe_layer_key(49)


def test_torch_fallback_is_the_weighted_routed_sum():
    generator = torch.Generator().manual_seed(7)
    experts = {
        e: {
            "gate_t": torch.randn(2560, 640, generator=generator) / 50,
            "up_t": torch.randn(2560, 640, generator=generator) / 50,
            "down_t": torch.randn(640, 2560, generator=generator) / 25,
        }
        for e in (3, 9, 100)
    }
    fallback = bf4.Qwen38BF4TorchRoutedExperts(cache=None)
    fallback.expert = lambda layer, e: experts[e]
    hidden = torch.randn(2, 2560, generator=generator)
    indices = torch.tensor([[3, 9, 100], [100, 3, 9]])
    scores = torch.tensor([[0.5, 0.3, 0.2], [0.6, 0.3, 0.1]])
    got = fallback.routed(5, hidden, indices, scores)
    expected = torch.zeros(2, 2560)
    for row in range(2):
        for slot in range(3):
            w = experts[int(indices[row, slot])]
            x = hidden[row]
            expected[row] += scores[row, slot] * (
                (torch.nn.functional.silu(x @ w["gate_t"]) * (x @ w["up_t"])) @ w["down_t"]
            )
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)


def test_built_cache_expert_decodes_to_the_checkpoints_bf4_values(release_checkpoint):
    """The real cache (when built): an expert's bytes decode to ``bfp4_round`` of the checkpoint weights exactly."""

    cache = bf4.Qwen38BF4GroupCache(CACHE_ROOT, bf4.BF4GroupCacheIdentity.for_ring(RING))
    if cache.record("backbone", 0) is None:
        pytest.skip(f"no BF4 group cache at {cache.root}")
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import bfp4_round
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights

    record = cache.verify_layer("backbone", 0)
    assert {name: entry["data_offset"] for name, entry in record.files.items()} == {"w0_w1": 640, "w2": 640}
    weights = Qwen38MoEWeights(release_checkpoint, None, layer_index=0, tp_size=4)
    for expert in (5, 383):
        raw = cache.expert_bytes("backbone", 0, expert)
        values = bf4.decode_expert(raw["w0_w1"], raw["w2"], ring_size=RING)
        source = weights.expert(expert)
        gate_up, down = bfp4_round(source.gate_up).float(), bfp4_round(source.down).float()
        assert torch.equal(values["gate_t"], gate_up[:640].T)
        assert torch.equal(values["up_t"], gate_up[640:].T)
        assert torch.equal(values["down_t"], down.T)
