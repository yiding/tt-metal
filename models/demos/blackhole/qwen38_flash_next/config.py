# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed configuration and the 1 x TP device placement (TP 1, 2 or 4) for Qwen3.8-Flash-Next."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from models.demos.blackhole.qwen38_flash_next.manifests import (
    ACTIVE_MANIFEST,
    MANIFESTS,
    ModelManifest,
    manifest_for_document,
)

# Tensor-parallel widths of the model: 4 is the validated 1x4 mesh; 1 (one card) and 2 (a 1x2 mesh) are the hybrid
# CPU-offload configurations. The process-wide width is ``QWEN38_TP`` (``ttnn/contracts.py`` TP_SIZE reads it once
# through ``tp_size_from_env``); it lives here, with no ttnn import, so host-only code can read it too.
TP_SIZES = (1, 2, 4)
TP_ENV = "QWEN38_TP"
# Routed experts are owned in groups of 128 (one group = today's per-device EP4 BF4 shard); TP4 device g owns group g,
# TP2 device d owns groups {2d, 2d+1}, TP1 owns all four.
EXPERT_GROUP_SIZE = 128


def tp_size_from_env(environ=os.environ) -> int:
    """``QWEN38_TP`` (1, 2 or 4; default 4)."""

    raw = environ.get(TP_ENV, "4")
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{TP_ENV} must be one of {TP_SIZES}, got {raw!r}") from None
    if value not in TP_SIZES:
        raise ValueError(f"{TP_ENV} must be one of {TP_SIZES}, got {value}")
    return value


# Kernel-config ring (GL1, 2026-12-17). Each trace's programs get their runtime args, CB configs and kernel binaries
# placed in a per-core L1 ring by tt-metal's trace allocator (SimpleTraceAllocator), which starts empty in every trace
# (every segment of a segmented trace). With the default 69 KiB ring, a 26-43 KiB binary (rows_scan 43, sparse_sdpa
# 43, moe_compute 26) often cannot be placed without overwriting a program launched one or two before it, so the
# dispatcher stalls until that program ends and then writes the binary: 2-7 us launch gaps, ~0.2 ms per B=1 pass.
# Giving the ring 64 KiB more L1 (worker_l1_size smaller by as much) removes every such stall in the logged traces.
# Placement only: the same programs, arguments and binaries. QWEN38_KERNEL_CONFIG_EXTRA_KIB (default 64; 0 = the
# tt-metal default, no worker_l1_size passed). The launcher (tools/qwen38_vllm_serve.sh) passes the same value.
KERNEL_CONFIG_EXTRA_ENV = "QWEN38_KERNEL_CONFIG_EXTRA_KIB"
KERNEL_CONFIG_EXTRA_KIB_DEFAULT = 64
# Blackhole Tensix default worker_l1_size: MEM_L1_SIZE (1536 KiB) - DEFAULT_UNRESERVED base (MEM_MAP_END 41,888 +
# the 69 KiB default ring, 64-byte aligned = 112,576).
BH_DEFAULT_WORKER_L1_SIZE = 1_460_288


def kernel_config_extra_kib(environ=os.environ) -> int:
    """``QWEN38_KERNEL_CONFIG_EXTRA_KIB`` (0-512; default 64): extra kernel-config ring L1, in KiB."""

    raw = environ.get(KERNEL_CONFIG_EXTRA_ENV, str(KERNEL_CONFIG_EXTRA_KIB_DEFAULT))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{KERNEL_CONFIG_EXTRA_ENV} must be an integer 0-512, got {raw!r}") from None
    if not 0 <= value <= 512:
        raise ValueError(f"{KERNEL_CONFIG_EXTRA_ENV} must be 0-512, got {value}")
    return value


def mesh_open_l1_params(environ=os.environ) -> dict[str, int]:
    """The ``open_mesh_device`` keyword for the kernel-config ring: ``{"worker_l1_size": N}``, or ``{}`` at 0."""

    extra = kernel_config_extra_kib(environ)
    return {"worker_l1_size": BH_DEFAULT_WORKER_L1_SIZE - extra * 1024} if extra else {}


_COUNT_WORDS = {1: "one", 2: "two", 4: "four"}

# The active model's (``QWEN38_MODEL``, see ``manifests.py``) config identity and layer schedule; for the first model
# these are its release config's SHA-256 and (3 linear + 1 full attention) x 12.
CONFIG_SHA256 = ACTIVE_MANIFEST.config_sha256


LAYER_TYPE_CYCLE = ("linear_attention", "linear_attention", "linear_attention", "full_attention")


def _expect(mapping: dict[str, Any], name: str, expected: Any) -> Any:
    actual = mapping.get(name)
    if actual != expected:
        raise ValueError(f"config field {name} must be {expected!r}, got {actual!r}")
    return actual


@dataclass(frozen=True)
class Qwen38Config:
    checkpoint_root: Path
    config_sha256: str
    hidden_size: int
    residual_branches: int
    residual_rank: int
    vocab_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    max_position_embeddings: int
    hidden_act: str
    gdn_qk_heads: int
    gdn_value_heads: int
    gdn_key_head_dim: int
    gdn_value_head_dim: int
    gdn_conv_kernel: int
    gdn_output_gate: str
    qsa_query_heads: int
    qsa_kv_heads: int
    qsa_head_dim: int
    qsa_rope_dim: int
    index_query_heads: int
    index_kv_heads: int
    index_head_dim: int
    index_budget: int
    index_compress_ratio: int
    num_experts: int
    top_k: int
    norm_topk_prob: bool
    expert_intermediate_size: int
    shared_expert_intermediate_size: int
    ple_checkpoint_layer: int
    ple_embedding_width: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ngram_shards: int
    ngram_divisible_by: int
    ple_seed: int
    ple_conv_kernel: int
    mtp_layers: int
    mtp_uses_shared_embeddings: bool
    eos_token_id: int
    rope_theta: int
    # The manifest key (``manifests.MANIFESTS``) this config was admitted as.
    model: str = "qwen38-flash-next"

    @property
    def residual_width(self) -> int:
        return self.residual_branches * self.hidden_size

    @property
    def gdn_qk_width(self) -> int:
        return self.gdn_qk_heads * self.gdn_key_head_dim

    @property
    def gdn_value_width(self) -> int:
        return self.gdn_value_heads * self.gdn_value_head_dim

    @property
    def qsa_query_width(self) -> int:
        return self.qsa_query_heads * self.qsa_head_dim

    @property
    def qsa_kv_width(self) -> int:
        return self.qsa_kv_heads * self.qsa_head_dim

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_root: str | Path,
        *,
        config_file: str | Path | None = None,
    ) -> "Qwen38Config":
        """The config of the checkpoint at ``checkpoint_root``: one of ``manifests.MANIFESTS`` (chosen by its declared
        architecture), every field equal to that manifest's checked-in config and the bytes hashing to its pin."""

        checkpoint_root = Path(checkpoint_root).resolve()
        config_path = Path(config_file) if config_file is not None else checkpoint_root / "config.json"
        return cls.from_bytes(config_path.read_bytes(), checkpoint_root=checkpoint_root)

    @classmethod
    def from_bytes(cls, raw: bytes, *, checkpoint_root: Path, manifest: ModelManifest | None = None) -> "Qwen38Config":
        document = json.loads(raw)
        text = document.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("config field text_config must be an object")
        if manifest is None:
            manifest = manifest_for_document(document)
        reference = _reference_document(manifest.key)
        ref_text = reference["text_config"]

        _expect(document, "architectures", list(manifest.architectures))
        _expect(document, "model_type", manifest.model_type)
        _expect(document, "language_model_only", False)
        _expect(text, "model_type", manifest.text_model_type)
        _expect(text, "dtype", "bfloat16")
        for name in (
            "hidden_size",
            "hc_count",
            "hc_lowrank",
            "vocab_size",
            "num_hidden_layers",
            "layer_types",
            "rms_norm_eps",
            "max_position_embeddings",
            "hidden_act",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "output_gate_type",
            "mamba_ssm_dtype",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "partial_rotary_factor",
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
            "num_experts",
            "num_experts_per_tok",
        ):
            _expect(text, name, ref_text[name])
        _check_layer_types(text["layer_types"], text["num_hidden_layers"])
        norm_topk_prob = text.get("norm_topk_prob", True)
        if norm_topk_prob is not True:
            raise ValueError(
                f"config field norm_topk_prob must resolve to the Qwen4Exp default True, got {norm_topk_prob!r}"
            )
        for name in (
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "ple_layer_ids",
            "ple_embed_dim",
            "ngram_size",
            "heads_per_ngram",
            "ngram_vocab_size_base",
            "split_ngram_parts",
            "make_ngram_vocab_size_divisible_by",
        ):
            _expect(text, name, ref_text[name])
        ple_seed = text.get("seed", 1234)
        if ple_seed != 1234:
            raise ValueError(f"config field seed must resolve to the Qwen4Exp default 1234, got {ple_seed!r}")
        for name in ("ple_conv_kernel_size", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "eos_token_id"):
            _expect(text, name, ref_text[name])
        rope = text.get("rope_parameters")
        if not isinstance(rope, dict):
            raise ValueError("config field rope_parameters must be an object")
        _expect(rope, "rope_theta", ref_text["rope_parameters"]["rope_theta"])
        _expect(rope, "partial_rotary_factor", ref_text["rope_parameters"]["partial_rotary_factor"])

        digest = hashlib.sha256(raw).hexdigest()
        if digest != manifest.config_sha256:
            raise ValueError(f"config SHA-256 must be {manifest.config_sha256}, got {digest}")

        return cls(
            checkpoint_root=checkpoint_root,
            config_sha256=digest,
            hidden_size=text["hidden_size"],
            residual_branches=text["hc_count"],
            residual_rank=text["hc_lowrank"],
            vocab_size=text["vocab_size"],
            num_hidden_layers=text["num_hidden_layers"],
            layer_types=tuple(text["layer_types"]),
            rms_norm_eps=text["rms_norm_eps"],
            max_position_embeddings=text["max_position_embeddings"],
            hidden_act=text["hidden_act"],
            gdn_qk_heads=text["linear_num_key_heads"],
            gdn_value_heads=text["linear_num_value_heads"],
            gdn_key_head_dim=text["linear_key_head_dim"],
            gdn_value_head_dim=text["linear_value_head_dim"],
            gdn_conv_kernel=text["linear_conv_kernel_dim"],
            gdn_output_gate=text["output_gate_type"],
            qsa_query_heads=text["num_attention_heads"],
            qsa_kv_heads=text["num_key_value_heads"],
            qsa_head_dim=text["head_dim"],
            qsa_rope_dim=int(text["head_dim"] * text["partial_rotary_factor"]),
            index_query_heads=text["indexer_n_heads"],
            index_kv_heads=text["indexer_kv_heads"],
            index_head_dim=text["indexer_head_dim"],
            index_budget=text["indexer_budget"],
            index_compress_ratio=text["indexer_compress_ratio"],
            num_experts=text["num_experts"],
            top_k=text["num_experts_per_tok"],
            norm_topk_prob=norm_topk_prob,
            expert_intermediate_size=text["moe_intermediate_size"],
            shared_expert_intermediate_size=text["shared_expert_intermediate_size"],
            ple_checkpoint_layer=text["ple_layer_ids"][0] - 1,
            ple_embedding_width=text["ple_embed_dim"],
            ngram_size=text["ngram_size"],
            heads_per_ngram=text["heads_per_ngram"],
            ngram_vocab_size_base=text["ngram_vocab_size_base"],
            ngram_shards=text["split_ngram_parts"],
            ngram_divisible_by=text["make_ngram_vocab_size_divisible_by"],
            ple_seed=ple_seed,
            ple_conv_kernel=text["ple_conv_kernel_size"],
            mtp_layers=text["mtp_num_hidden_layers"],
            mtp_uses_shared_embeddings=not text["mtp_use_dedicated_embeddings"],
            eos_token_id=text["eos_token_id"],
            rope_theta=rope["rope_theta"],
            model=manifest.key,
        )

    @property
    def manifest(self) -> ModelManifest:
        return MANIFESTS[self.model]


def _check_layer_types(layer_types: list[str], layers: int) -> None:
    """The hybrid schedule every supported model uses: three linear-attention layers, then one full-attention."""

    expected = [LAYER_TYPE_CYCLE[index % len(LAYER_TYPE_CYCLE)] for index in range(layers)]
    if layers % len(LAYER_TYPE_CYCLE) or list(layer_types) != expected:
        raise ValueError(f"config field layer_types must be {tuple(LAYER_TYPE_CYCLE)} repeated, got {layer_types!r}")


@lru_cache(maxsize=None)
def _reference_bytes(key: str) -> bytes:
    manifest = MANIFESTS[key]
    raw = manifest.config_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest.config_sha256:
        raise ValueError(
            f"checked-in config {manifest.config_path} SHA-256 must be {manifest.config_sha256}, got {digest}"
        )
    return raw


@lru_cache(maxsize=None)
def _reference_document(key: str) -> dict[str, Any]:
    return json.loads(_reference_bytes(key))


@dataclass(frozen=True)
class VisionDims:
    """The ``vision_config`` dims the device and host vision code depend on."""

    model_type: str
    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    in_channels: int
    num_position_embeddings: int
    out_hidden_size: int

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> "VisionDims":
        vision = document["vision_config"]
        return cls(**{name: vision[name] for name in cls.__dataclass_fields__})


TILE = 32


@dataclass(frozen=True)
class ModelDims:
    """One model's dims, built from its checked-in config.json (text: :class:`Qwen38Config`, vision:
    :class:`VisionDims`), with the derived counts the device code uses. Text fields read through (``dims.hidden_size``).
    """

    manifest: ModelManifest
    text: Qwen38Config
    vision: VisionDims

    def __getattr__(self, name: str):
        # Only reached for names that are not ModelDims fields/properties: read through to the text config.
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.text, name)

    @property
    def key(self) -> str:
        return self.manifest.key

    @property
    def layers(self) -> int:
        return self.text.num_hidden_layers

    @property
    def layer_types(self) -> tuple[str, ...]:
        return self.text.layer_types

    @property
    def gdn_layers(self) -> int:
        return self.text.layer_types.count("linear_attention")

    @property
    def qsa_layers(self) -> int:
        return self.text.layer_types.count("full_attention")

    @property
    def qsa_layer_indices(self) -> tuple[int, ...]:
        return tuple(index for index, kind in enumerate(self.text.layer_types) if kind == "full_attention")

    @property
    def hidden_tiles(self) -> int:
        return self.text.hidden_size // TILE

    @property
    def expert_groups(self) -> int:
        """Routed experts in groups of ``EXPERT_GROUP_SIZE`` (the per-device unit at TP4)."""

        if self.text.num_experts % EXPERT_GROUP_SIZE:
            raise ValueError(f"{self.text.num_experts} experts are not whole groups of {EXPERT_GROUP_SIZE}")
        return self.text.num_experts // EXPERT_GROUP_SIZE

    @property
    def gdn_qk_repeat(self) -> int:
        return self.text.gdn_value_heads // self.text.gdn_qk_heads

    def local(self, total: int, tp: int, *, what: str = "dimension") -> int:
        """``total`` split evenly over ``tp`` devices (fail-closed)."""

        if total % tp:
            raise ValueError(f"{what} {total} does not divide over {tp} devices")
        return total // tp


@lru_cache(maxsize=None)
def model_dims(key: str = ACTIVE_MANIFEST.key) -> ModelDims:
    """The dims of the manifest ``key`` (default: the active model), from its checked-in config.json."""

    manifest = MANIFESTS[key]
    raw = _reference_bytes(key)
    text = Qwen38Config.from_bytes(raw, checkpoint_root=manifest.config_path.parent, manifest=manifest)
    return ModelDims(manifest=manifest, text=text, vision=VisionDims.from_document(json.loads(raw)))


def _ranges(total: int, parts: int) -> tuple[tuple[int, int], ...]:
    if total % parts:
        raise ValueError(f"dimension {total} does not divide over {parts} devices")
    width = total // parts
    return tuple((index * width, (index + 1) * width) for index in range(parts))


@dataclass(frozen=True)
class Qwen38Placement:
    """Numerical TP/EP placement over the ``(1, tp)`` mesh (``tp`` in ``TP_SIZES``, read from ``mesh_shape``);
    runtime topology assertions bind it to hardware.

    Every range property is per mesh column (device) ``d``: contiguous, equal and in column order, so a
    ``ShardTensor2dMesh`` split of the full axis gives device ``d`` exactly its range. TP4 is the validated layout; the
    TP2/TP1 values are the same rule over fewer devices (QSA: TP2 holds one KV head per device, TP1 both KV heads on
    its one device).
    """

    config: Qwen38Config
    mesh_shape: tuple[int, int]
    physical_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        shape = tuple(self.mesh_shape)
        if len(shape) != 2 or shape[0] != 1 or shape[1] not in TP_SIZES:
            raise ValueError(
                f"Qwen3.8-Flash-Next requires a 1xTP mesh with TP in {TP_SIZES} (the 1x4 release mesh), "
                f"got {self.mesh_shape}"
            )
        tp = shape[1]
        if len(self.physical_ids) != tp:
            raise ValueError(
                f"Qwen3.8-Flash-Next on a 1x{tp} mesh requires exactly {_COUNT_WORDS[tp]} physical devices, "
                f"got {len(self.physical_ids)}"
            )
        if len(set(self.physical_ids)) != tp:
            raise ValueError(f"physical IDs must be {_COUNT_WORDS[tp]} distinct devices, got {self.physical_ids}")

    @property
    def tp_size(self) -> int:
        return int(self.mesh_shape[1])

    @property
    def hidden_ranges(self) -> tuple[tuple[int, int], ...]:
        return _ranges(self.config.hidden_size, self.tp_size)

    @property
    def vocab_ranges(self) -> tuple[tuple[int, int], ...]:
        return _ranges(self.config.vocab_size, self.tp_size)

    @property
    def expert_ranges(self) -> tuple[tuple[int, int], ...]:
        """The routed experts device ``d`` owns: its expert groups, contiguous (TP4 128, TP2 256, TP1 all 512)."""

        return _ranges(self.config.num_experts, self.tp_size)

    @property
    def expert_group_ranges(self) -> tuple[tuple[int, int], ...]:
        """The expert groups ``g`` (``EXPERT_GROUP_SIZE`` experts each, whatever the TP)."""

        return _ranges(self.config.num_experts, self.config.num_experts // EXPERT_GROUP_SIZE)

    @property
    def expert_group_devices(self) -> tuple[int, ...]:
        """The device (mesh column) owning each expert group: ``g // (groups / tp)``."""

        groups = len(self.expert_group_ranges)
        if groups % self.tp_size:
            raise ValueError(f"{groups} expert groups do not divide over {self.tp_size} devices")
        return tuple(group // (groups // self.tp_size) for group in range(groups))

    @property
    def gdn_qk_head_ranges(self) -> tuple[tuple[int, int], ...]:
        return _ranges(self.config.gdn_qk_heads, self.tp_size)

    @property
    def gdn_value_head_ranges(self) -> tuple[tuple[int, int], ...]:
        return _ranges(self.config.gdn_value_heads, self.tp_size)

    @property
    def qsa_query_head_ranges(self) -> tuple[tuple[int, int], ...]:
        return _ranges(self.config.qsa_query_heads, self.tp_size)

    @property
    def qsa_kv_head_ranges(self) -> tuple[tuple[int, int], ...]:
        """The KV heads device ``d`` stores: those its query heads attend through (GQA, 12 query heads per KV head).

        TP4 ``((0,1),(0,1),(1,2),(1,2))`` (each KV head on a device pair), TP2 ``((0,1),(1,2))`` (one KV head per
        device), TP1 ``((0,2),)`` (both KV heads on the one device)."""

        group = self.config.qsa_query_heads // self.config.qsa_kv_heads
        return tuple((start // group, -(-end // group)) for start, end in self.qsa_query_head_ranges)

    @property
    def qsa_kv_device_groups(self) -> tuple[tuple[int, ...], ...]:
        """Per KV head, the devices that store it: TP4 ``((0, 1), (2, 3))`` (KV head 0 serves Q heads 0..11 on devices
        0/1, KV head 1 Q heads 12..23 on devices 2/3); TP2 ``((0,), (1,))``; TP1 ``((0,), (0,))``."""

        return tuple(
            tuple(device for device, (start, end) in enumerate(self.qsa_kv_head_ranges) if start <= head < end)
            for head in range(self.config.qsa_kv_heads)
        )

    @property
    def index_query_head_ranges(self) -> tuple[tuple[int, int], ...]:
        """The indexer query heads per device: one at TP4, two at TP2, all four at TP1."""

        return _ranges(self.config.index_query_heads, self.tp_size)

    @property
    def index_key_replicas(self) -> tuple[int, ...]:
        """The devices holding a replica of the (one) index key projection: every device."""

        return tuple(range(self.tp_size))

    @property
    def ple_result_ranges(self) -> tuple[tuple[int, int], ...]:
        return self.hidden_ranges

    def classify_tensor(self, name: str) -> str:
        ple_prefix = (
            f"model.language_model.layers.{self.config.ple_checkpoint_layer}.ple."
            "ple_embedding.ngram_embedding.shard_"
        )
        if name.startswith(ple_prefix):
            return "host_ple"
        if ".mlp.experts." in name:
            return "expert_parallel"
        if name in {"model.language_model.embed_tokens.weight", "lm_head.weight"}:
            return "vocab_parallel"
        if ".self_attn.k_proj.weight" in name or ".self_attn.v_proj.weight" in name:
            return "qsa_kv_grouped"
        if ".self_attn.indexer.index_qk_proj.weight" in name:
            return "qsa_index_explicit"
        return "tensor_parallel"


# The active model's dims (``QWEN38_MODEL``) and layer schedule. Device modules read their dims from ``DIMS``.
DIMS = model_dims()
LAYER_PATTERN = DIMS.layer_types
