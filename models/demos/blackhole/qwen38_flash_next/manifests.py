# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Per-model manifests: the exact config and checkpoint each supported model is pinned to.

Every supported model is one :class:`ModelManifest`. Its ``config.json`` is checked in next to this file
(``model_configs/<key>/config.json``, byte-identical to the checkpoint's, SHA-256 pinned), so the model dims
(``config.ModelDims``) are built from the config itself at import time without touching the checkpoint. Loading a
checkpoint still re-proves that its config.json hashes to the manifest's, and that its index, shard and tensor
counts are the pinned ones.

The process runs one model, chosen once by ``QWEN38_MODEL`` (default: the first model, ``qwen38-flash-next``),
exactly like the TP width (``config.TP_ENV``). Host-only code (the CPU oracle) instead picks the manifest from the
checkpoint's own config.json (:func:`manifest_for_document`).

Cache identity: ``cache_key`` is ``None`` for the first model, whose cache roots, labels and file identities stay
exactly as they were before manifests existed (nothing is reconverted); every later model has a key that its cache
paths and labels carry (:func:`keyed_cache_label`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MANIFEST_DIR = Path(__file__).resolve().parent / "model_configs"
MODEL_ENV = "QWEN38_MODEL"


@dataclass(frozen=True)
class CheckpointManifest:
    """The pinned safetensors release: revision, index and manifest hashes, totals and the vision load domain."""

    revision: str
    index_sha256: str
    file_manifest_sha256: str
    tensor_manifest_sha256: str
    shards: int
    tensors: int
    tensor_bytes: int
    file_bytes: int
    int64_elements: int
    vision_tensor_count: int
    vision_tensor_bytes: int
    vision_shards: tuple[str, ...]
    # True when ``file_manifest_sha256`` is ``tools/model_manifest.py``'s definition (sorted ``<sha256>  <shard>`` lines
    # from the hub download records): ``Qwen38Checkpoint`` then refuses a directory whose records disagree
    # (``checkpoint.verify_hub_file_manifest``). The first model's pin came from its release's own manifests.
    file_manifest_from_hub_records: bool = False


@dataclass(frozen=True)
class ModelManifest:
    key: str
    display_name: str
    architectures: tuple[str, ...]
    model_type: str
    text_model_type: str
    vision_model_type: str
    config_sha256: str
    checkpoint: CheckpointManifest
    # None: the legacy (unkeyed) cache identity of the first model. Otherwise the key every cache path/label carries.
    cache_key: str | None
    # The first model's dims are what the device code was built and tuned for; any other model still has sites that
    # are not re-parameterized (``require_reference_dims``).
    reference_dims: bool = False

    @property
    def config_path(self) -> Path:
        return MANIFEST_DIR / self.key / "config.json"


QWEN38_FLASH_NEXT = ModelManifest(
    key="qwen38-flash-next",
    display_name="Qwen3.8-Flash-Next",
    architectures=("Qwen4ExpForConditionalGeneration",),
    model_type="qwen4_exp",
    text_model_type="qwen4_exp_text",
    vision_model_type="qwen4_exp",
    config_sha256="889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b",
    checkpoint=CheckpointManifest(
        revision="f5d08274bafd880402bd16f5e3e6c514136ec06c",
        index_sha256="99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de",
        file_manifest_sha256="13c88f393ffbe4f5e9733d8e48a59f21c77e69a5f02b76bb073835d9a1ca0ea9",
        tensor_manifest_sha256="ebf4de2015233c20e21ff1e7e388e871208158ed350fea42964dbd52ca69359b",
        shards=131,
        tensors=1658,
        tensor_bytes=359_999_963_128,
        file_bytes=360_000_192_888,
        int64_elements=35,
        vision_tensor_count=333,
        vision_tensor_bytes=897_862_112,
        vision_shards=("model-00001-of-00131.safetensors",),
    ),
    cache_key=None,
    reference_dims=True,
)

# Measured with ``tools/model_manifest.py`` (hub revision from the snapshot's download records; the two manifest
# hashes are that tool's definitions). Revision e45bb95 replaced every ``mtp.*`` tensor's content (shards 31-33, same
# header) over 849378c; only the file manifest and the revision differ, and both key every converted cache.
QWEN4_35B_A3B = ModelManifest(
    key="qwen4-35b-a3b",
    display_name="Qwen4-35B-A3B",
    architectures=("Qwen4MoeForConditionalGeneration",),
    model_type="qwen4_moe",
    text_model_type="qwen4_moe_text",
    vision_model_type="qwen4_moe_vision",
    config_sha256="14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    checkpoint=CheckpointManifest(
        revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
        index_sha256="0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
        file_manifest_sha256="de0bdfb82fc289bd95934df848c345388901aba0a8e3b1066266bf8e30b9b5b7",
        tensor_manifest_sha256="3671e1b33a522c1b855f535dc72e73c2c9cdede06c97e692245a8c723e6407a0",
        shards=33,
        tensors=1466,
        tensor_bytes=113_646_523_896,
        file_bytes=113_646_722_552,
        int64_elements=35,
        vision_tensor_count=333,
        vision_tensor_bytes=893_142_496,
        vision_shards=(
            "model-00011-of-00033.safetensors",
            "model-00031-of-00033.safetensors",
            "model-00032-of-00033.safetensors",
            "model-00033-of-00033.safetensors",
        ),
        file_manifest_from_hub_records=True,
    ),
    cache_key="qwen4-35b-a3b",
)

MANIFESTS: dict[str, ModelManifest] = {manifest.key: manifest for manifest in (QWEN38_FLASH_NEXT, QWEN4_35B_A3B)}
DEFAULT_MODEL = QWEN38_FLASH_NEXT.key


def model_key_from_env(environ=os.environ) -> str:
    """``QWEN38_MODEL`` (a ``MANIFESTS`` key; default the first model)."""

    value = environ.get(MODEL_ENV, DEFAULT_MODEL)
    if value not in MANIFESTS:
        raise ValueError(f"{MODEL_ENV} must be one of {tuple(MANIFESTS)}, got {value!r}")
    return value


def manifest_for_document(document: dict) -> ModelManifest:
    """The manifest whose architecture and model type a config.json document declares (fail-closed)."""

    architectures = document.get("architectures")
    model_type = document.get("model_type")
    for manifest in MANIFESTS.values():
        if model_type == manifest.model_type and architectures == list(manifest.architectures):
            return manifest
    known = {key: (manifest.architectures, manifest.model_type) for key, manifest in MANIFESTS.items()}
    raise ValueError(
        f"config declares architectures {architectures!r} / model_type {model_type!r}, which no manifest pins "
        f"(known: {known})"
    )


ACTIVE_MODEL_KEY = model_key_from_env()
ACTIVE_MANIFEST = MANIFESTS[ACTIVE_MODEL_KEY]


def keyed_cache_label(label: str, manifest: ModelManifest = ACTIVE_MANIFEST) -> str:
    """A cache label for ``manifest``: the first model's label unchanged, any other model's prefixed by its key."""

    return label if manifest.cache_key is None else f"{manifest.cache_key}-{label}"


def keyed_cache_root(root: Path, manifest: ModelManifest = ACTIVE_MANIFEST) -> Path:
    """A cache root for ``manifest``: the first model's root unchanged, any other model's ``<root>/<key>``."""

    root = Path(root)
    return root if manifest.cache_key is None else root / manifest.cache_key


class UnsupportedModelDims(NotImplementedError):
    """A device site that is only built for the first model's dims (re-parameterization pending)."""


def require_reference_dims(site: str, detail: str = "", manifest: ModelManifest = ACTIVE_MANIFEST) -> None:
    """Fail loudly at ``site`` when the active model is not the one the site's grid/tile plan was built for."""

    if not manifest.reference_dims:
        raise UnsupportedModelDims(
            f"{site}: this core grid / tile plan is built for {QWEN38_FLASH_NEXT.display_name} dims only and would "
            f"truncate or misbehave at {manifest.display_name} dims ({MODEL_ENV}={manifest.key})"
            + (f": {detail}" if detail else "")
            + "; it is not re-parameterized yet"
        )


def require_tiles_divide(site: str, tiles: int, parts: int, *, what: str = "tiles") -> None:
    """Fail loudly at ``site`` when a grid built on ``parts`` cores (or blocks) would truncate ``tiles``.

    The first model's dims always divide (every such grid was built for them); other models reach this until the
    site is re-parameterized for their dims."""

    if tiles % parts:
        raise UnsupportedModelDims(
            f"{site}: {tiles} {what} do not split over {parts} (a grid built for {QWEN38_FLASH_NEXT.display_name} "
            f"dims; active model {ACTIVE_MANIFEST.display_name}); this site is not re-parameterized yet"
        )
