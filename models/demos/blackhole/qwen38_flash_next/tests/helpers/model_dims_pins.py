# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Canonical dumps of module constants for the model-dims pin test (``tests/test_model_dims_static.py``).

Run as a module in a fresh process (the TP width and the model are fixed at import):

    QWEN38_TP=2 python -m models.demos.blackhole.qwen38_flash_next.tests.helpers.model_dims_pins NAMES.json OUT.json

``NAMES.json`` lists ``"<module under the package>:<NAME>"`` entries; ``OUT.json`` gets ``{entry: canonical form}``.
With ``--identities`` instead of ``NAMES.json``, ``OUT.json`` gets :func:`identity_keys` (the cache identities).
"""

from __future__ import annotations

import enum
import hashlib
import importlib
import json
import sys

PACKAGE = "models.demos.blackhole.qwen38_flash_next"
# Longer canonical forms are pinned by their SHA-256 (the fixture stays small).
INLINE_LIMIT = 160


def canonical(value) -> str:
    """A stable text form of a constant: containers recursively, sets sorted, ``tuple(...)`` / ``list(...)`` marked."""

    if isinstance(value, (set, frozenset)):
        return "set(" + repr(sorted(map(repr, value))) + ")"
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: repr(item[0]))
        return "{" + ", ".join(f"{canonical(k)}: {canonical(v)}" for k, v in items) + "}"
    if isinstance(value, (tuple, list)):
        return type(value).__name__ + "(" + ", ".join(canonical(item) for item in value) + ")"
    if isinstance(value, enum.Enum):
        return repr(value)
    return repr(value)


def pinned_form(value) -> str:
    """The fixture's form: the canonical text, or ``sha256:<hex>`` of it past ``INLINE_LIMIT`` characters."""

    text = canonical(value)
    return text if len(text) <= INLINE_LIMIT else "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def dump(entries) -> dict[str, str]:
    result = {}
    for entry in entries:
        module_name, name = entry.split(":")
        module = importlib.import_module(f"{PACKAGE}.{module_name}")
        result[entry] = pinned_form(getattr(module, name))
    return result


# Fixed stand-ins for the runtime-dependent identity inputs (tt-metal revision, runtime and converter-source digests),
# so the keys below pin every model-owned field and nothing that a tt-metal rebuild changes.
FIXED_TT_METAL_SHA = "a" * 40
FIXED_RUNTIME_SHA256 = "b" * 64
FIXED_SOURCE_SHA256 = "c" * 64


def identity_keys() -> dict[str, str]:
    """The first model's cache identities at this process's TP width: the pinned checkpoint hashes, the routed BF4
    group / pair / TP4 identity keys and the model-I/O and live-build identity keys (runtime inputs fixed), and the
    digests of the model's own converter sources (which are part of the routed BF4 identities)."""

    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next import checkpoint, config
    from models.demos.blackhole.qwen38_flash_next.ttnn import (
        bf4,
        bf4_pack,
        bf4_pair_pack,
        builder,
        contracts,
        embedding,
    )

    tp = contracts.TP_SIZE
    sources = lambda module: tuple((path, FIXED_SOURCE_SHA256) for path, _ in module())  # noqa: E731
    keys = {
        "checkpoint.PINNED_CHECKPOINT_REVISION": checkpoint.PINNED_CHECKPOINT_REVISION,
        "checkpoint.INDEX_SHA256": checkpoint.INDEX_SHA256,
        "checkpoint.CHECKPOINT_FILE_MANIFEST_SHA256": checkpoint.CHECKPOINT_FILE_MANIFEST_SHA256,
        "checkpoint.CHECKPOINT_TENSOR_MANIFEST_SHA256": checkpoint.CHECKPOINT_TENSOR_MANIFEST_SHA256,
        "config.CONFIG_SHA256": config.CONFIG_SHA256,
    }
    for ring in bf4_pack.BLACKHOLE_RING_SIZES:
        group = bf4.BF4GroupCacheIdentity.for_ring(ring)
        pair = bf4.BF4PairCacheIdentity.for_ring(ring)
        keys[f"bf4.groups.ring{ring}"] = type(group)(
            **{**group.__dict__, "converter_sources": sources(bf4_pack.group_converter_source_identity)}
        ).key
        keys[f"bf4.pairs.ring{ring}"] = type(pair)(
            **{**pair.__dict__, "converter_sources": sources(bf4_pair_pack.pair_converter_source_identity)}
        ).key
        keys[f"bf4.directories.ring{ring}"] = f"{group.CACHE_DIRECTORY}/{pair.CACHE_DIRECTORY}"
    for module in (bf4, bf4_pack, bf4_pair_pack):
        keys[f"source:ttnn/{Path(module.__file__).name}"] = hashlib.sha256(
            Path(module.__file__).read_bytes()
        ).hexdigest()
    provenance = dict(
        checkpoint_revision=checkpoint.PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=config.CONFIG_SHA256,
        checkpoint_file_manifest_sha256=checkpoint.CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=checkpoint.CHECKPOINT_TENSOR_MANIFEST_SHA256,
    )
    if tp == 4:
        order = tuple(range(8))
        keys["bf4.tp4.ring8"] = bf4.BF4CacheIdentity(
            **provenance,
            converter_sources=(
                ("models/demos/blackhole/qwen38_flash_next/ttnn/bf4.py", FIXED_SOURCE_SHA256),
                ("tt_metal/impl/data_format/bfloat4.cpp", FIXED_SOURCE_SHA256),
            ),
            mesh_shape=(1, 4),
            physical_ids=(0, 1, 2, 3),
            ring_size=8,
            dram_bank_ring_order=order,
        ).key
    keys["embedding.io"] = embedding.Qwen38IOCacheIdentity(
        **provenance,
        tt_metal_revision=FIXED_TT_METAL_SHA,
        ttnn_runtime_sha256=FIXED_RUNTIME_SHA256,
        mesh_shape=(1, tp),
        physical_ids=tuple(range(tp)),
    ).key
    build = builder.Qwen38BuildProvenance(
        **provenance,
        checkpoint_index_sha256=checkpoint.INDEX_SHA256,
        tt_metal_sha=FIXED_TT_METAL_SHA,
        ttnn_runtime_sha256=FIXED_RUNTIME_SHA256,
    )
    for capacity in sorted({builder.MAX_CONTEXT, 32768}):
        keys[f"builder.live.c{capacity}"] = builder.Qwen38LiveBuildIdentity(
            provenance=build,
            mesh_shape=(1, tp),
            physical_ids=tuple(range(tp)),
            collective_topology="ring",
            dram_bank_ring_order=tuple(range(8)),
            ring_size=8,
            qsa_cache_capacity=capacity,
        ).key
    return keys


def main() -> None:
    if sys.argv[1] == "--identities":
        result = identity_keys()
    else:
        result = dump(json.loads(open(sys.argv[1]).read()))
    with open(sys.argv[2], "w") as stream:
        json.dump(result, stream, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
