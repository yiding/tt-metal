# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contracts of the U16 BF4 expert *pair* cache (TP1 / TP2, 256-expert calls) next to the 128-expert group
cache (TP4): separate identities and directories, the per-topology choice, the pair byte layout (each 256-expert slot is
one contiguous file shard), refusal of a cache, record or file of the other layout (model and CPU readers), and the
slot widths the resident set and the prefill streamer take from the cache. With both real caches built, the pair cache
holds the group cache's bytes regrouped and both readers see the same experts."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.cpu import cache_format
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4, bf4_pack, bf4_pair_pack

RING = 8
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache")) / "caches"
PAIR_MODULE = "models/demos/blackhole/qwen38_flash_next/ttnn/bf4_pair_pack.py"

# The group identity's fields as built (U16 must not add any: they would re-key the 65 GB group cache TP4 uses).
GROUP_IDENTITY_FIELDS = [
    "checkpoint_revision",
    "checkpoint_config_sha256",
    "checkpoint_file_manifest_sha256",
    "checkpoint_hash_manifest_sha256",
    "converter_sources",
    "ring_size",
    "groups",
    "experts_per_group",
    "hidden_size",
    "intermediate_size",
    "dtype",
    "layout",
    "format",
    "format_version",
    "layout_version",
]


def test_pair_identity_is_separate_from_the_group_identity():
    groups = bf4.BF4GroupCacheIdentity.for_ring(RING)
    pairs = bf4.BF4PairCacheIdentity.for_ring(RING)
    assert [field.name for field in dataclasses.fields(groups)] == GROUP_IDENTITY_FIELDS
    assert PAIR_MODULE not in dict(groups.converter_sources)  # the group key does not move with the pair module
    assert dict(pairs.converter_sources) == {
        **dict(groups.converter_sources),
        PAIR_MODULE: dict(pairs.converter_sources)[PAIR_MODULE],
    }
    assert (pairs.format, pairs.shards, pairs.experts_per_shard) == ("qwen38-bf4-pairs", 2, 256)
    assert groups.format == "qwen38-bf4-groups"
    assert pairs.key != groups.key and pairs.key == bf4.BF4PairCacheIdentity.for_ring(RING).key
    assert pairs.key != bf4.BF4PairCacheIdentity.for_ring(7).key
    assert pairs.is_current() and groups.is_current()
    # an edit of the pair module re-keys the pair cache only
    changed = dict(pairs.__dict__)
    changed["converter_sources"] = tuple(
        (path, "0" * 64 if path == PAIR_MODULE else digest) for path, digest in pairs.converter_sources
    )
    assert bf4.BF4PairCacheIdentity(**changed).key != pairs.key
    for field, value in (
        ("format", "qwen38-bf4-groups"),
        ("experts_per_shard", 128),
        ("shards", 4),
        ("converter_sources", groups.converter_sources),  # without the pair module
        ("ring_size", 12),
    ):
        with pytest.raises(ValueError):  # allow-pytest.raises: identity contract
            bf4.BF4PairCacheIdentity(**{**pairs.__dict__, field: value})
    with pytest.raises(ValueError):  # allow-pytest.raises: the group identity refuses the pair format
        bf4.BF4GroupCacheIdentity(**{**groups.__dict__, "format": "qwen38-bf4-pairs"})


def test_layouts_live_in_distinct_directories(tmp_path):
    group_cache = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4GroupCacheIdentity.for_ring(RING))
    pair_cache = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4PairCacheIdentity.for_ring(RING))
    assert group_cache.root.parent.name == "bf4-groups" and pair_cache.root.parent.name == "bf4-pairs"
    assert group_cache.root != pair_cache.root
    assert (group_cache.layout, group_cache.shard_experts, group_cache.shards) == ("groups", 128, 4)
    assert (pair_cache.layout, pair_cache.shard_experts, pair_cache.shards) == ("pairs", 256, 2)
    assert pair_cache._identity_document()["layout"] == "pairs"
    assert "layout" not in group_cache._identity_document()  # the existing group cache's identity.json, unchanged
    with pytest.raises(TypeError):  # allow-pytest.raises: an identity names the layout
        bf4.Qwen38BF4GroupCache(tmp_path, object())


@pytest.mark.parametrize(
    "tp, env, layout",
    [
        (4, None, "groups"),
        (2, None, "pairs"),
        (1, None, "pairs"),
        (2, "128", "groups"),
        (1, "128", "groups"),
        (2, "256", "pairs"),
    ],
)
def test_routed_expert_cache_picks_the_layout_per_topology(monkeypatch, tmp_path, tp, env, layout):
    if env is None:
        monkeypatch.delenv(bf4.EXPERTS_PER_CALL_ENV, raising=False)
    else:
        monkeypatch.setenv(bf4.EXPERTS_PER_CALL_ENV, env)
    cache = bf4.routed_expert_cache(tmp_path, tp, RING)
    assert cache.layout == layout
    assert cache.root.parent == tmp_path.resolve() / bf4.ROUTED_CACHE_LAYOUTS[layout].CACHE_DIRECTORY
    assert cache.shard_experts == bf4.experts_per_call(tp)


def test_routed_expert_cache_refuses_a_width_the_topology_cannot_run(tmp_path):
    with pytest.raises(ValueError):  # allow-pytest.raises: TP4 holds 128 experts per card
        bf4.routed_expert_cache(tmp_path, 4, RING, experts=256)
    with pytest.raises(ValueError):  # allow-pytest.raises: no 512-expert layout
        bf4.routed_cache_layout(512)


@pytest.mark.parametrize("ring_size", [7, 8])
def test_pair_shards_are_256_expert_slots(ring_size):
    pairs = bf4_pair_pack.pair_shard_shapes(ring_size=ring_size)
    assert pairs == bf4.expert_slot_shapes(ring_size=ring_size, experts=256)
    groups = bf4_pack.group_shard_bytes(ring_size=ring_size)
    assert bf4_pair_pack.pair_shard_bytes(ring_size=ring_size) == {name: 2 * size for name, size in groups.items()}
    cache = bf4.Qwen38BF4GroupCache("/nonexistent", bf4.BF4PairCacheIdentity.for_ring(8))
    assert cache.shard_shapes() == bf4_pair_pack.pair_shard_shapes(ring_size=8)
    assert bf4_pair_pack.pair_shard_bytes(ring_size=8) == {"w0_w1": 471_859_200, "w2": 235_929_600}


@pytest.mark.parametrize(
    "tp, experts, expected",
    [
        (4, 128, [(0, 1, 2, 3)]),
        (2, 256, [(0, 1)]),
        (1, 256, [(0,), (1,)]),
        (2, 128, [(0, 2), (1, 3)]),
        (1, 128, [(0,), (1,), (2,), (3,)]),
    ],
)
def test_each_slot_uploads_from_one_file_shard_per_device(tp, experts, expected):
    """Slot ``j`` of device ``d`` is the cache's shard ``d * 512/TP/E + j`` of the ``E``-expert layout, which holds
    exactly the experts the slot's mapping marks (:func:`bf4.slot_device_groups`)."""

    assert [bf4.slot_device_shards(tp, slot, experts) for slot in range(len(expected))] == expected
    for slot, shards in enumerate(expected):
        for device, shard in enumerate(shards):
            groups = bf4.slot_device_groups(tp, slot, experts)[device]
            assert list(groups) == list(range(shard * experts // 128, (shard + 1) * experts // 128))


@pytest.mark.parametrize("ring_size", [7, 8])
def test_pair_expert_runs_are_the_group_runs_regrouped(ring_size):
    """Every (expert, bank) run sits where the regrouping puts the group file's run: the pair layout's
    ``expert_byte_runs`` (what the CPU kernel, the torch fallback and ``verify`` read) and the interleave agree."""

    run = 5  # bytes per (expert, bank) run, scaled down
    group = ring_size * 128 * run
    generator = torch.Generator().manual_seed(16)
    group_file = torch.randint(0, 256, (4 * group,), dtype=torch.uint8, generator=generator)
    pair_file = torch.empty_like(group_file)
    for pair in range(2):
        bf4_pair_pack.interleave_groups_into(
            pair_file[2 * pair * group : (2 * pair + 2) * group],
            group_file[2 * pair * group : (2 * pair + 2) * group],
            ring_size=ring_size,
            count=2,
        )
    real_run = bf4.expert_run_bytes(ring_size=ring_size)["w2"]
    for expert in (0, 1, 127, 128, 255, 256, 300, 383, 384, 511):
        group_runs = bf4.expert_byte_runs(expert, ring_size=ring_size, data_offset=0, name="w2")
        pair_runs = bf4.expert_byte_runs(expert, ring_size=ring_size, data_offset=0, name="w2", shard_experts=256)
        for (g_offset, size), (p_offset, p_size) in zip(group_runs, pair_runs):
            assert size == p_size == real_run and g_offset % real_run == 0 and p_offset % real_run == 0
            g, p = g_offset // real_run * run, p_offset // real_run * run
            assert torch.equal(pair_file[p : p + run], group_file[g : g + run]), expert
        # pair p = expert // 256: its bank-b run is at (b * 256 + expert % 256) runs into the pair shard
        pair, local = divmod(expert, 256)
        assert [offset for offset, _ in pair_runs] == [
            pair * ring_size * 256 * real_run + (bank * 256 + local) * real_run for bank in range(ring_size)
        ]
    # the CPU reader's view: group 2p+1 starts 128 runs into its pair, banks 256 runs apart
    for group_index in range(4):
        first = bf4.expert_byte_runs(
            group_index * 128, ring_size=ring_size, data_offset=0, name="w2", shard_experts=256
        )
        assert first[0][0] == (group_index // 2) * ring_size * 256 * real_run + (group_index % 2) * 128 * real_run
        assert first[1][0] - first[0][0] == 256 * real_run


def _write_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_a_cache_refuses_an_identity_file_or_record_of_the_other_layout(tmp_path):
    group_cache = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4GroupCacheIdentity.for_ring(RING))
    pair_cache = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4PairCacheIdentity.for_ring(RING))
    # a pair identity.json inside the group directory (a moved or mislabeled cache)
    _write_json(group_cache.root / "identity.json", pair_cache._identity_document())
    with pytest.raises(RuntimeError, match="layout"):  # allow-pytest.raises: layout refusal
        group_cache.record("backbone", 0)
    # the correct identity, but a pair record
    _write_json(group_cache.root / "identity.json", group_cache._identity_document())
    fresh = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4GroupCacheIdentity.for_ring(RING))
    record = {"identity_key": pair_cache.identity.key, "layout": "pairs", "namespace": "backbone", "layer_index": 0}
    _write_json(fresh.layer_dir("backbone", 0) / bf4.GROUP_RECORD_NAME, record)
    with pytest.raises(RuntimeError, match="layout"):  # allow-pytest.raises: layout refusal
        fresh.record("backbone", 0)
    # a group record (no layout field: the group cache's records predate U16) inside the pair directory
    _write_json(pair_cache.root / "identity.json", pair_cache._identity_document())
    _write_json(
        pair_cache.layer_dir("backbone", 0) / bf4.GROUP_RECORD_NAME,
        {"identity_key": group_cache.identity.key, "namespace": "backbone", "layer_index": 0},
    )
    with pytest.raises(RuntimeError, match="layout"):  # allow-pytest.raises: layout refusal
        pair_cache.record("backbone", 0)
    # the pair layout with a foreign key
    _write_json(
        pair_cache.layer_dir("backbone", 1) / bf4.GROUP_RECORD_NAME,
        {"identity_key": "0" * 64, "layout": "pairs", "namespace": "backbone", "layer_index": 1},
    )
    with pytest.raises(RuntimeError, match="another cache identity"):  # allow-pytest.raises: identity refusal
        pair_cache.record("backbone", 1)
    # an identity.json whose identity differs (same layout)
    other = pair_cache._identity_document()
    other["identity_key"] = "0" * 64
    _write_json(pair_cache.root / "identity.json", other)
    reopened = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4PairCacheIdentity.for_ring(RING))
    with pytest.raises(RuntimeError, match="differs"):  # allow-pytest.raises: identity refusal
        reopened.record("backbone", 2)


def test_upload_refuses_slots_of_another_width(tmp_path):
    pair_cache = bf4.Qwen38BF4GroupCache(tmp_path, bf4.BF4PairCacheIdentity.for_ring(RING))
    mesh = SimpleNamespace(shape=(1, 2))
    slot = SimpleNamespace(shape=(8, 1, 128, 10, 320, 128), device=lambda: mesh)
    with pytest.raises(ValueError, match="pairs"):  # allow-pytest.raises: a 128 slot cannot take a pair shard
        bf4.upload_layer_into_slots(pair_cache, "backbone", 0, ((slot, slot), (slot, slot)))


@pytest.mark.parametrize("shard_experts", [128, 256])
def test_resident_set_and_streamer_take_the_caches_width(monkeypatch, shard_experts):
    """Resident and streamed slots have the cache's shard width (U16: streamed slots are 256 at TP1 / TP2 too)."""

    widths = []

    def allocate(mesh, contract, *, experts=128):
        widths.append(experts)
        return (("w01",), ("w2",))

    monkeypatch.setattr(bf4, "allocate_expert_slots", allocate)
    monkeypatch.setattr(bf4, "live_ring_size", lambda mesh: 8)
    mesh = SimpleNamespace(shape=(1, 2))
    cache = SimpleNamespace(shard_experts=shard_experts)
    assert bf4.Qwen38BF4GroupResidentSet(cache, mesh, "contract").experts == shard_experts
    streamer = bf4.Qwen38BF4PrefillStreamer(cache, mesh, "contract")
    assert streamer.experts == shard_experts and widths == [shard_experts] * bf4.PREFILL_STREAM_SLOT_SETS


# -- the real caches (skip when not built) -------------------------------------------------------------------------


def _real(layout: str) -> bf4.Qwen38BF4GroupCache:
    cache = bf4.Qwen38BF4GroupCache(CACHE_ROOT, bf4.routed_cache_identity(layout, RING))
    if cache.record("backbone", 0) is None or cache.record("mtp", 0) is None:
        pytest.skip(f"no BF4 {layout} cache at {cache.root}")
    return cache


def test_real_pair_cache_holds_the_group_bytes_regrouped():
    groups, pairs = _real("groups"), _real("pairs")
    for key in (("backbone", 0), ("mtp", 0)):
        record = pairs.verify_layer(*key)
        for name in bf4_pack.TENSOR_NAMES:
            header = cache_format.read_tensorbin_header(pairs.tensor_path(*key, name))
            assert header.shape == bf4_pair_pack.pair_shard_shapes(ring_size=RING)[name] and len(header.shards) == 2
            assert record.files[name]["shard_shape"] == list(header.shape)
        for expert in (0, 127, 128, 255, 256, 300, 383, 384, 511):
            assert pairs.expert_bytes(*key, expert) == groups.expert_bytes(*key, expert), (key, expert)
    # one whole pair shard (W2 of the MTP layer): the 256-expert slot's per-device bytes
    group_record, pair_record = groups.verify_layer("mtp", 0), pairs.verify_layer("mtp", 0)
    size = bf4_pack.group_shard_bytes(ring_size=RING)["w2"]
    source = bf4._readonly_bytes(groups._mmap("mtp", 0, "w2"))
    target = bf4._readonly_bytes(pairs._mmap("mtp", 0, "w2"))
    g0, p0 = group_record.files["w2"]["data_offset"], pair_record.files["w2"]["data_offset"]
    expected = torch.empty(2 * size, dtype=torch.uint8)
    bf4_pair_pack.interleave_groups_into(expected, source[g0 + 2 * size : g0 + 4 * size], ring_size=RING, count=2)
    assert torch.equal(target[p0 + 2 * size : p0 + 4 * size], expected)


def _sparse_copy(source: Path, target: Path) -> None:
    """``target``: ``source``'s tensorbin header at full size, data left sparse (zero)."""

    header = cache_format.read_tensorbin_header(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as stream:
        prefix = stream.read(header.data_offset)
    with open(target, "wb") as stream:
        stream.write(prefix)
        stream.truncate(source.stat().st_size)


def test_verify_and_the_cpu_reader_refuse_files_of_the_other_layout(tmp_path):
    """A record and identity that claim one layout over files of the other (same total size) fail ``verify_layer`` on
    the header; the CPU reader takes the layout from the header and refuses a mismatch with ``identity.json`` or
    ``layout=``."""

    real_pairs, real_groups = _real("pairs"), _real("groups")
    for claimed, real in (("groups", real_pairs), ("pairs", real_groups)):
        cache = bf4.Qwen38BF4GroupCache(tmp_path, bf4.routed_cache_identity(claimed, RING))
        cache._write_identity()
        files = {}
        for name in bf4_pack.TENSOR_NAMES:
            _sparse_copy(real.tensor_path("backbone", 0, name), cache.tensor_path("backbone", 0, name))
            entry = dict(real.record("backbone", 0).files[name])
            files[name] = entry
        document = {
            "identity_key": cache.identity.key,
            "namespace": "backbone",
            "layer_index": 0,
            "ring_size": RING,
            "files": files,
        }
        if claimed != "groups":
            document["layout"] = claimed
        _write_json(cache.layer_dir("backbone", 0) / bf4.GROUP_RECORD_NAME, document)
        with pytest.raises(RuntimeError, match="layout"):  # allow-pytest.raises: header refusal
            cache.verify_layer("backbone", 0)
        with pytest.raises(cache_format.CacheFormatError):  # allow-pytest.raises: identity.json vs header
            cache_format.resolve_layer(cache.root, 0)
    # the real caches: layout from the header, refused when the caller expects the other one
    pair_shards = cache_format.resolve_layer(real_pairs.root, 0)
    group_shards = cache_format.resolve_layer(real_groups.root, 0, layout="groups")
    assert (pair_shards.bank_experts, group_shards.bank_experts) == (256, 128)
    for cache, other in ((real_pairs, "groups"), (real_groups, "pairs")):
        with pytest.raises(cache_format.CacheFormatError):  # allow-pytest.raises: layout refusal
            cache_format.resolve_layer(cache.root, 0, layout=other)
    assert (
        cache_format.cache_layout(real_pairs.root) == "pairs"
        and cache_format.cache_layout(real_groups.root) == "groups"
    )
    run = cache_format.RUN_BYTES["w0_w1"]
    data = pair_shards.w0_w1[0].offset
    assert [ref.offset for ref in pair_shards.w0_w1] == [
        data,
        data + 128 * run,
        data + 2048 * run,
        data + 2048 * run + 128 * run,
    ]
    assert len(pair_shards.regions("w0_w1")) == 32 and all(
        size == 128 * run for _, _, size in pair_shards.regions("w0_w1")
    )
