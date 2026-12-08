# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Routed-expert block-float cache and device slots for a model at other than the reference dims.

The reference model's converter (``bf4.py``, ``bf4_pack.py``, ``bf4_pair_pack.py``) keeps its literals byte for byte:
their source digests are that model's cache identity. A model at other dims converts here instead: the same
``moe_compute`` packer walk and tensorbin layout as ``bf4_pack`` (one file per tensor, one shard per 128-expert group),
with the expert shape taken from ``config.DIMS`` and the block-float dtype a model-level option:

* ``QWEN38_EXPERT_DTYPE=bf4`` (default): ``BFLOAT4_B`` tiles, ``moe_compute`` at its default LoFi;
* ``QWEN38_EXPERT_DTYPE=bf8``: ``BFLOAT8_B`` tiles, ``moe_compute`` at HiFi2 (the op takes BFLOAT8_B expert weights
  at this rev); refused at the reference dims and at TP4 (:func:`require_op_support`).

The packed layout's DRAM transaction (:func:`layout_tiles_per_txn`) is the op's shape rule, except bf4 at the 2048 / 512
expert on the 8-bank ring: there 16-tile transactions leave no K padding (the shape's 14 pad gate/up K 64 -> 70 and
down K 16 -> 21 tiles, +16.7 % bytes), and every call passes ``weight_tiles_per_txn=16`` (:func:`moe_compute_kwargs`).
The loaded tt-metal must take what the layout and dtype need (:func:`require_op_support`, via the op's
``moe_compute_capabilities``): an older build would read these weights wrong without an error.

The cache identity (:class:`ModelExpertCacheIdentity`) names the model, the checkpoint, the dims, the dtype, the
layout's transaction and this module's own sources, so the two dtypes, two layouts (and two models) never share a key
or a directory, and nothing here is part of the reference model's identity.

Layout (as ``bf4_pack``, generalized): ``<root>/expert-model-groups/<key>/<namespace>/layer-NN/{w0_w1,w2}.tensorbin``
plus ``record.json``. Each tensorbin holds ``groups`` shards; shard ``g`` is the per-device packed tensor
``(ring, 1, 128, blocks, rows, 128)`` of experts ``[128 g, 128 g + 128)`` (one ``moe_compute`` weight slot), at
``data_offset + g * shard_bytes``.

At TP2 a 256-expert model holds one group per card: one ``moe_compute`` call of 128 experts per layer
(:func:`experts_per_call`: the reference model's default of two groups per call, capped at the experts a card holds).
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ttnn.experimental.moe_compute_utils import (
    _block_tiles_h,
    _tiles_per_txn,
    _w0_w1_compact_layout,
    _w2_core_blocks_per_expert,
    _w2_last_a2a_iter_half,
    _w2_num_a2a_iters,
    prepare_w0_w1_tensor_for_moe_compute,
    prepare_w2_tensor_for_moe_compute,
)

import ttnn
from models.demos.blackhole.qwen38_flash_next.config import DIMS, EXPERT_GROUP_SIZE, TILE
from models.demos.blackhole.qwen38_flash_next.manifests import UnsupportedModelDims
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack

# ---------------------------------------------------------------- the expert dtype option

EXPERT_DTYPE_ENV = "QWEN38_EXPERT_DTYPE"


@dataclass(frozen=True)
class ExpertDtype:
    """One routed-expert block-float encoding: its name, ttnn dtype name, tile bytes and moe_compute fidelity."""

    name: str
    ttnn_dtype: str  # attribute of ttnn (``bfloat4_b`` / ``bfloat8_b``)
    tile_bytes: int  # one 32x32 tile: 16 shared exponents (one per 16-value row half of a face) + mantissas
    math_fidelity: str | None  # None: moe_compute's default (LoFi), passed as no argument

    @property
    def dtype(self):
        return getattr(ttnn, self.ttnn_dtype)


EXPERT_DTYPES = {
    "bf4": ExpertDtype("bf4", "bfloat4_b", 576, None),
    "bf8": ExpertDtype("bf8", "bfloat8_b", 1088, "HiFi2"),
}
DEFAULT_EXPERT_DTYPE = "bf4"


def expert_dtype_from_env(environ=None) -> ExpertDtype:
    """``QWEN38_EXPERT_DTYPE``: ``bf4`` (default) or ``bf8``. The reference model serves bf4 only (its cache and
    programs are the bf4 ones)."""

    environ = os.environ if environ is None else environ
    value = (environ.get(EXPERT_DTYPE_ENV) or DEFAULT_EXPERT_DTYPE).strip().lower()
    if value not in EXPERT_DTYPES:
        raise ValueError(f"{EXPERT_DTYPE_ENV} must be one of {sorted(EXPERT_DTYPES)}, got {value!r}")
    if value != DEFAULT_EXPERT_DTYPE and DIMS.manifest.reference_dims:
        raise UnsupportedModelDims(
            f"{EXPERT_DTYPE_ENV}={value}: {DIMS.manifest.display_name} serves its BF4 expert cache only"
        )
    return EXPERT_DTYPES[value]


# What the loaded moe_compute must take (``ttnn.experimental.moe_compute_capabilities``): BFLOAT8_B expert weights, and
# the weight_tiles_per_txn argument of a layout other than the shape's. A build without the query has neither. Older
# builds take both weights without an error and compute garbage (a BFLOAT8_B cache on a build before the op took
# BFLOAT8_B served garbage from the first token, 2026-12-08), so the model refuses them at startup instead.
OP_CAPABILITY_BF8 = "expert_weights_bfloat8_b"
OP_CAPABILITY_TILES_PER_TXN = "weight_tiles_per_txn"


class MoEComputeBuildError(RuntimeError):
    """The loaded tt-metal's moe_compute lacks what this model's expert layout or dtype needs."""


def moe_compute_capabilities() -> frozenset[str]:
    """The loaded tt-metal's ``moe_compute`` capabilities (empty for a build without the query)."""

    query = getattr(getattr(ttnn, "experimental", None), "moe_compute_capabilities", None)
    return frozenset() if query is None else frozenset(query())


def required_op_capabilities(expert_dtype: ExpertDtype, ring_size: int) -> tuple[str, ...]:
    """The ``moe_compute`` capabilities this model's experts of ``expert_dtype`` need on a ``ring_size``-bank die."""

    if DIMS.manifest.reference_dims:
        return ()  # the reference model's bf4 layout and call are the op's first form
    needed = []
    if expert_dtype.name == "bf8":
        needed.append(OP_CAPABILITY_BF8)
    if layout_tiles_per_txn(expert_dtype, ring_size) != shape_tiles_per_txn(ring_size):
        needed.append(OP_CAPABILITY_TILES_PER_TXN)
    return tuple(needed)


def require_op_support(expert_dtype: ExpertDtype, tp_size: int, *, ring_size: int) -> None:
    """Refuse a dtype this model and width cannot serve, and a tt-metal build whose ``moe_compute`` lacks what the
    dtype and the packed layout need (:func:`required_op_capabilities`). bf8 is refused at the reference dims (their
    cache and programs are BF4 only) and at TP4 (no 128-expert group layout for this cache there)."""

    if expert_dtype.name != DEFAULT_EXPERT_DTYPE:
        if DIMS.manifest.reference_dims:
            raise UnsupportedModelDims(
                f"{EXPERT_DTYPE_ENV}={expert_dtype.name}: {DIMS.manifest.display_name} serves its BF4 expert cache only"
            )
        if tp_size == 4:
            raise UnsupportedModelDims(
                f"{EXPERT_DTYPE_ENV}={expert_dtype.name} at TP4: {DIMS.manifest.display_name}'s BF8 experts serve TP1 "
                "and TP2 only"
            )
    missing = [name for name in required_op_capabilities(expert_dtype, ring_size) if name not in moe_compute_capabilities()]
    if missing:
        raise MoEComputeBuildError(
            f"{DIMS.manifest.display_name} {expert_dtype.name} experts (packed with {layout_tiles_per_txn(expert_dtype, ring_size)}"
            f"-tile transactions on the {ring_size}-bank ring) need moe_compute capabilities {missing}, which the loaded "
            f"tt-metal ({Path(ttnn.__file__).resolve().parents[1]}) lacks: an older build would compute garbage from "
            "these weights without an error. Build tt-metal from this checkout's revision and point TT_METAL_HOME / "
            "TT_METAL_RUNTIME_ROOT / PYTHONPATH at it."
        )


def moe_compute_kwargs(expert_dtype: ExpertDtype, *, ring_size: int) -> dict[str, Any]:
    """The ``moe_compute`` keyword arguments of the dtype and its packed layout: ``math_fidelity=HiFi2`` for bf8 (none
    for bf4: the op's LoFi default, as the reference model's call), and ``weight_tiles_per_txn`` where the layout's
    transaction is not the op's shape rule (:func:`layout_tiles_per_txn`)."""

    kwargs: dict[str, Any] = {}
    if expert_dtype.math_fidelity is not None:
        kwargs["math_fidelity"] = getattr(ttnn.MathFidelity, expert_dtype.math_fidelity)
    kwargs.update(layout_kwargs(expert_dtype, ring_size))
    return kwargs


# ---------------------------------------------------------------- the model's routed shape

HIDDEN_SIZE = DIMS.hidden_size
INTERMEDIATE_SIZE = DIMS.expert_intermediate_size
ROUTED_EXPERTS = DIMS.num_experts
GROUP_EXPERTS = EXPERT_GROUP_SIZE
GROUPS = DIMS.expert_groups
BACKBONE_LAYERS = DIMS.layers
MTP_LAYERS = DIMS.mtp_layers
BLACKHOLE_RING_SIZES = bf4_pack.BLACKHOLE_RING_SIZES
TENSOR_NAMES = bf4_pack.TENSOR_NAMES
TENSORBIN_PREFIX_BYTES = 8
TENSORBIN_DATA_ALIGNMENT = 64
# The flat MoE layer numbers of this model: backbone 0..L-1, then the MTP layer(s).
MOE_LAYER_KEYS = tuple(("backbone", index) for index in range(BACKBONE_LAYERS)) + tuple(
    ("mtp", index) for index in range(MTP_LAYERS)
)

CACHE_FORMAT = "qwen38-model-expert-groups"
CACHE_FORMAT_VERSION = 1
CACHE_DIRECTORY = "expert-model-groups"
RECORD_NAME = "record.json"
MODEL_REPO_ROOT = bf4_pack.MODEL_REPO_ROOT
# This module (the walk, layout and dtype table) plus the packer and tt-metal's host block-float encoders.
CONVERTER_SOURCES = (
    (MODEL_REPO_ROOT, Path(__file__).resolve()),
    *bf4_pack.GROUP_CONVERTER_SOURCES[1:],
    (bf4_pack.TT_METAL_ROOT, bf4_pack.TT_METAL_ROOT / "tt_metal/impl/data_format/bfloat8.cpp"),
)


def validate_layer_request(namespace: str, layer_index: int) -> None:
    if (namespace, layer_index) not in MOE_LAYER_KEYS:
        raise ValueError(
            f"{DIMS.manifest.display_name} has MoE layers backbone 0..{BACKBONE_LAYERS - 1} and mtp "
            f"0..{MTP_LAYERS - 1}, got {namespace!r} {layer_index!r}"
        )


def moe_layer_number(namespace: str, layer_index: int) -> int:
    validate_layer_request(namespace, layer_index)
    return MOE_LAYER_KEYS.index((namespace, layer_index))


def moe_layer_key(number: int) -> tuple[str, int]:
    if type(number) is not int or not 0 <= number < len(MOE_LAYER_KEYS):
        raise ValueError(f"MoE layer number must be in [0, {len(MOE_LAYER_KEYS)}), got {number!r}")
    return MOE_LAYER_KEYS[number]


def converter_source_identity() -> tuple[tuple[str, str], ...]:
    identity = []
    for root, path in CONVERTER_SOURCES:
        try:
            identity.append((path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()))
        except (OSError, ValueError) as error:
            raise RuntimeError(f"expert converter source is unavailable: {path}") from error
    return tuple(sorted(identity))


# ---------------------------------------------------------------- the packed layout's transaction

# moe_compute reads each expert's packed weights in blocks of 2 DRAM transactions of tiles_per_txn tiles (block height
# tiles_per_txn / 2 K rows), so K is padded to whole blocks. The op's shape rule (moe_compute_utils._tiles_per_txn) gives
# 14 tiles at the 2048 / 512 expert: blocks of 7 K rows pad gate/up K 64 -> 70 and down K 16 -> 21 (+16.7 % bytes).
# 16-tile transactions (blocks of 8 rows) divide both: no padding. The op takes them as weight_tiles_per_txn=16 in
# BFLOAT4_B (9,216 B); 16 BFLOAT8_B tiles (17,408 B) exceed one 16 KB NoC packet, so bf8 keeps the shape's 14.
PADDING_FREE_TILES_PER_TXN = 16
# (hidden tiles, intermediate tiles, ring size) whose layout takes PADDING_FREE_TILES_PER_TXN where it fits a packet
PADDING_FREE_SHAPES = frozenset({(64, 16, 8)})
NOC_PACKET_BYTES = 16384  # Blackhole


def _expert_tiles(hidden_size: int | None, intermediate_size: int | None) -> tuple[int, int]:
    hidden_size = HIDDEN_SIZE if hidden_size is None else hidden_size
    intermediate_size = INTERMEDIATE_SIZE if intermediate_size is None else intermediate_size
    if hidden_size % TILE or intermediate_size % TILE:
        raise UnsupportedModelDims(f"expert shape {hidden_size} x {intermediate_size} is not whole tiles")
    return hidden_size // TILE, intermediate_size // TILE


def shape_tiles_per_txn(ring_size: int, *, hidden_size: int | None = None, intermediate_size: int | None = None) -> int:
    """The op's shape rule at this expert shape (the transaction ``moe_compute`` takes without an argument)."""

    hidden_tiles, intermediate_tiles = _expert_tiles(hidden_size, intermediate_size)
    return _tiles_per_txn(hidden_tiles, intermediate_tiles, False, ring_size)


def layout_tiles_per_txn(
    expert_dtype: ExpertDtype, ring_size: int, *, hidden_size: int | None = None, intermediate_size: int | None = None
) -> int:
    """The DRAM transaction (tiles) this model packs ``expert_dtype`` experts with on a ``ring_size``-bank die:
    ``PADDING_FREE_TILES_PER_TXN`` at a padding-free shape where it fits one NoC packet, else the op's shape rule."""

    hidden_tiles, intermediate_tiles = _expert_tiles(hidden_size, intermediate_size)
    if (hidden_tiles, intermediate_tiles, ring_size) in PADDING_FREE_SHAPES and (
        PADDING_FREE_TILES_PER_TXN * expert_dtype.tile_bytes <= NOC_PACKET_BYTES
    ):
        return PADDING_FREE_TILES_PER_TXN
    return _tiles_per_txn(hidden_tiles, intermediate_tiles, False, ring_size)


def layout_kwargs(expert_dtype: ExpertDtype, ring_size: int) -> dict[str, int]:
    """``{"weight_tiles_per_txn": n}`` for ``moe_compute`` and ``get_weight_mem_configs`` where the layout's
    transaction is not the shape's; none where it is (the call is the op's first form)."""

    tiles_per_txn = layout_tiles_per_txn(expert_dtype, ring_size)
    return {} if tiles_per_txn == shape_tiles_per_txn(ring_size) else {"weight_tiles_per_txn": tiles_per_txn}


# ---------------------------------------------------------------- packed shapes and bytes


def packed_block_dims(
    *,
    ring_size: int,
    expert_dtype: ExpertDtype,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
):
    """``(blocks, rows per block)`` of each packed tensor in ``expert_dtype``'s layout (:func:`layout_tiles_per_txn`):
    ``bf4_pack.packed_block_dims`` at the given expert shape (at 2560 / 640 it is that function's result)."""

    if ring_size not in BLACKHOLE_RING_SIZES:
        raise ValueError(f"unsupported Blackhole ring size {ring_size}")
    if hidden_size % TILE or intermediate_size % TILE:
        raise UnsupportedModelDims(f"expert shape {hidden_size} x {intermediate_size} is not whole tiles")
    hidden_tiles, intermediate_tiles = hidden_size // TILE, intermediate_size // TILE
    tiles_per_txn = layout_tiles_per_txn(
        expert_dtype, ring_size, hidden_size=hidden_size, intermediate_size=intermediate_size
    )
    block_tiles_h = _block_tiles_h(tiles_per_txn)
    block_rows = block_tiles_h * TILE
    w0_w1 = _w0_w1_compact_layout(hidden_tiles, intermediate_tiles, ring_size, ring_size, tiles_per_txn)
    if w0_w1["uniform"]:
        w0_w1_dims = (w0_w1["stored_cols"][0] // 2, w0_w1["blocks_per_col"] * block_rows)
    else:
        w0_w1_dims = (w0_w1["bank_blocks_per_expert"], block_rows)
    if _w2_last_a2a_iter_half(hidden_tiles, ring_size, tiles_per_txn):
        w2_dims = (_w2_core_blocks_per_expert(hidden_tiles, intermediate_tiles, ring_size, tiles_per_txn), block_rows)
    else:
        w2_dims = (_w2_num_a2a_iters(hidden_tiles, ring_size), -(-intermediate_tiles // block_tiles_h) * block_rows)
    return {"w0_w1": w0_w1_dims, "w2": w2_dims}


def slot_shapes(
    *, ring_size: int, expert_dtype: ExpertDtype, experts: int = GROUP_EXPERTS, **shape
) -> dict[str, tuple[int, ...]]:
    """Per tensor, an ``experts``-expert weight slot's per-device shape ``(ring, 1, experts, blocks, rows, 128)`` in
    ``expert_dtype``'s layout."""

    dims = packed_block_dims(ring_size=ring_size, expert_dtype=expert_dtype, **shape)
    return {name: (ring_size, 1, experts, *dims[name], 4 * TILE) for name in TENSOR_NAMES}


def shard_bytes(shape: tuple[int, ...], expert_dtype: ExpertDtype) -> int:
    elements = int(np.prod(shape))
    if elements % (TILE * TILE):
        raise ValueError(f"packed shape {shape} is not whole tiles")
    return elements // (TILE * TILE) * expert_dtype.tile_bytes


def group_bytes_per_device(expert_dtype: ExpertDtype, *, ring_size: int = 8) -> int:
    """One 128-expert group's packed bytes (w0_w1 + w2) on one device."""

    return sum(
        shard_bytes(shape, expert_dtype)
        for shape in slot_shapes(ring_size=ring_size, expert_dtype=expert_dtype).values()
    )


def pack_group(gate_up: torch.Tensor, down: torch.Tensor, *, ring_size: int, expert_dtype: ExpertDtype):
    """One group's packed host tensors ``{"w0_w1", "w2"}`` (``expert_dtype`` TILE): ``bf4_pack.pack_group``'s walk at
    this model's expert shape. ``gate_up`` ``[128, 2 I, H]``, ``down`` ``[128, H, I]`` BF16 (checkpoint
    orientation). ttnn's host block-float conversion needs a MetalContext (run under the simulator)."""

    experts, hidden, intermediate = GROUP_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE
    if tuple(gate_up.shape) != (experts, 2 * intermediate, hidden) or gate_up.dtype != torch.bfloat16:
        raise ValueError(f"gate_up must be BF16 [{experts}, {2 * intermediate}, {hidden}], got {tuple(gate_up.shape)}")
    if tuple(down.shape) != (experts, hidden, intermediate) or down.dtype != torch.bfloat16:
        raise ValueError(f"down must be BF16 [{experts}, {hidden}, {intermediate}], got {tuple(down.shape)}")
    w01_map, w2_map = bf4_pack.ring_shard_maps(hidden, intermediate, ring_size)
    tiles_per_txn = layout_tiles_per_txn(expert_dtype, ring_size, hidden_size=hidden, intermediate_size=intermediate)
    gate_up_t = gate_up.transpose(1, 2).unsqueeze(0).contiguous()
    gate, up = torch.split(gate_up_t, intermediate, dim=-1)
    prepared_w01 = prepare_w0_w1_tensor_for_moe_compute(
        gate, up, 1, experts, hidden, intermediate, w01_map, tiles_per_txn=tiles_per_txn
    )
    del gate_up_t, gate, up
    down_t = down.transpose(1, 2).unsqueeze(0).contiguous()
    prepared_w2 = prepare_w2_tensor_for_moe_compute(
        down_t, 1, experts, intermediate, hidden, w2_map, w01_map, tiles_per_txn=tiles_per_txn
    )
    del down_t
    shapes = slot_shapes(ring_size=ring_size, expert_dtype=expert_dtype)
    packed = {}
    for name, prepared in (("w0_w1", prepared_w01), ("w2", prepared_w2)):
        if tuple(prepared.shape) != shapes[name] or prepared.dtype != torch.bfloat16:
            raise RuntimeError(f"prepared {name} is {prepared.dtype} {tuple(prepared.shape)}, expected {shapes[name]}")
        packed[name] = ttnn.from_torch(prepared, dtype=expert_dtype.dtype, layout=ttnn.TILE_LAYOUT)
    return packed


def validate_tensorbin(path: Path, *, name: str, ring_size: int, expert_dtype: ExpertDtype, shards: int) -> int:
    """Check a group tensorbin's size and header alignment; return its data offset."""

    with open(path, "rb") as stream:
        header_size = int.from_bytes(stream.read(TENSORBIN_PREFIX_BYTES), "little")
        size = os.fstat(stream.fileno()).st_size
    data_offset = TENSORBIN_PREFIX_BYTES + header_size
    expected = shards * shard_bytes(slot_shapes(ring_size=ring_size, expert_dtype=expert_dtype)[name], expert_dtype)
    if header_size <= 0 or header_size > (1 << 20) or data_offset % TENSORBIN_DATA_ALIGNMENT:
        raise RuntimeError(f"{path}: tensorbin header size {header_size} is invalid or misaligned")
    if size - data_offset != expected:
        raise RuntimeError(f"{path}: data region is {size - data_offset} bytes, expected {expected}")
    return data_offset


def write_tensorbin(path: Path, host_shards: list, *, name: str, ring_size: int, expert_dtype: ExpertDtype) -> int:
    """Write the group shards of tensor ``name`` as one tensorbin (atomically); return its data offset."""

    expected_shape = slot_shapes(ring_size=ring_size, expert_dtype=expert_dtype)[name]
    for shard in host_shards:
        if (
            tuple(shard.shape) != expected_shape
            or shard.dtype != expert_dtype.dtype
            or shard.layout != ttnn.TILE_LAYOUT
        ):
            raise RuntimeError(f"{name} group shard is {shard.dtype} {tuple(shard.shape)}, expected {expected_shape}")
    host = ttnn.from_host_shards(host_shards, ttnn.MeshShape(1, len(host_shards)))
    path = Path(path)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.tensorbin")
    try:
        ttnn.dump_tensor(temporary, host)
        data_offset = validate_tensorbin(
            temporary, name=name, ring_size=ring_size, expert_dtype=expert_dtype, shards=len(host_shards)
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return data_offset


# ---------------------------------------------------------------- the cache


@dataclass(frozen=True)
class ModelExpertCacheIdentity:
    """What the cache's bytes depend on: model, checkpoint, routed shape, dtype, the packed layout's DRAM transaction
    (``tiles_per_txn``: a cache of one layout never loads for another), converter sources, ring size."""

    model: str
    checkpoint_revision: str
    checkpoint_config_sha256: str
    checkpoint_file_manifest_sha256: str
    checkpoint_hash_manifest_sha256: str
    converter_sources: tuple[tuple[str, str], ...]
    ring_size: int
    expert_dtype: str
    groups: int
    experts_per_group: int
    hidden_size: int
    intermediate_size: int
    tiles_per_txn: int
    layout: str = "TILE"
    format: str = CACHE_FORMAT
    format_version: int = CACHE_FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.ring_size not in BLACKHOLE_RING_SIZES:
            raise ValueError(f"Blackhole ring size must be one of {BLACKHOLE_RING_SIZES}, got {self.ring_size!r}")
        if self.expert_dtype not in EXPERT_DTYPES:
            raise ValueError(f"expert dtype must be one of {sorted(EXPERT_DTYPES)}, got {self.expert_dtype!r}")
        if type(self.tiles_per_txn) is not int or self.tiles_per_txn <= 0:
            raise ValueError(f"tiles_per_txn must be a positive int, got {self.tiles_per_txn!r}")
        sources = self.converter_sources
        if not sources or [s[0] for s in sources] != sorted({s[0] for s in sources}):
            raise ValueError("the converter sources must be sorted, distinct (path, sha256) pairs")

    @classmethod
    def current(cls, ring_size: int, expert_dtype: ExpertDtype) -> "ModelExpertCacheIdentity":
        """This runtime's converter at the active model's pinned checkpoint."""

        manifest = DIMS.manifest
        return cls(
            model=manifest.key,
            checkpoint_revision=manifest.checkpoint.revision,
            checkpoint_config_sha256=manifest.config_sha256,
            checkpoint_file_manifest_sha256=manifest.checkpoint.file_manifest_sha256,
            checkpoint_hash_manifest_sha256=manifest.checkpoint.tensor_manifest_sha256,
            converter_sources=converter_source_identity(),
            ring_size=ring_size,
            expert_dtype=expert_dtype.name,
            groups=GROUPS,
            experts_per_group=GROUP_EXPERTS,
            hidden_size=HIDDEN_SIZE,
            intermediate_size=INTERMEDIATE_SIZE,
            tiles_per_txn=layout_tiles_per_txn(expert_dtype, ring_size),
        )

    def is_current(self) -> bool:
        return self == ModelExpertCacheIdentity.current(self.ring_size, EXPERT_DTYPES[self.expert_dtype])

    @property
    def key(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ModelExpertRecord:
    namespace: str
    layer_index: int
    ring_size: int
    files: dict[str, dict[str, Any]]


def _sha256(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _json_normalized(value: Any) -> Any:
    return json.loads(json.dumps(value))


class ModelExpertCache:
    """The routed-expert group cache of a model at other dims (``<root>/expert-model-groups/<key>/``): per layer one
    tensorbin per tensor of ``groups`` 128-expert shards, ``record.json`` written last. Files are immutable once
    recorded; a cache refuses an identity file or record of another identity."""

    layout = "groups"
    shard_experts = GROUP_EXPERTS

    def __init__(self, root: str | Path, identity: ModelExpertCacheIdentity) -> None:
        if not isinstance(identity, ModelExpertCacheIdentity):
            raise TypeError(f"a model expert cache needs a ModelExpertCacheIdentity, got {type(identity).__name__}")
        if identity.model != DIMS.manifest.key:
            raise ValueError(f"cache identity is for {identity.model!r}, the active model is {DIMS.manifest.key!r}")
        self.identity = identity
        self.expert_dtype = EXPERT_DTYPES[identity.expert_dtype]
        layout = layout_tiles_per_txn(self.expert_dtype, identity.ring_size)
        if identity.tiles_per_txn != layout:
            raise ValueError(
                f"cache identity packs {identity.tiles_per_txn}-tile transactions, this runtime's {identity.expert_dtype} "
                f"layout on the {identity.ring_size}-bank ring is {layout}"
            )
        self.shards = identity.groups
        self.root = Path(root).resolve() / CACHE_DIRECTORY / identity.key
        self._records: dict[tuple[str, int], ModelExpertRecord] = {}
        self._verified: set[tuple[str, int]] = set()
        self._host_layers: dict[tuple[str, int], dict[str, tuple[Any, ...]]] = {}
        self._identity_checked = False

    def shard_shapes(self) -> dict[str, tuple[int, ...]]:
        return slot_shapes(ring_size=self.identity.ring_size, expert_dtype=self.expert_dtype)

    def shard_bytes(self) -> dict[str, int]:
        return {name: shard_bytes(shape, self.expert_dtype) for name, shape in self.shard_shapes().items()}

    def layer_dir(self, namespace: str, layer_index: int) -> Path:
        validate_layer_request(namespace, layer_index)
        return self.root / namespace / f"layer-{layer_index:02d}"

    def tensor_path(self, namespace: str, layer_index: int, name: str) -> Path:
        return self.layer_dir(namespace, layer_index) / f"{name}.tensorbin"

    def _identity_document(self) -> dict[str, Any]:
        return {"identity": _json_normalized(asdict(self.identity)), "identity_key": self.identity.key}

    def _check_identity_file(self) -> None:
        if self._identity_checked:
            return
        path = self.root / "identity.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != self._identity_document():
                raise RuntimeError(f"expert cache identity file {path} differs from this identity")
            self._identity_checked = True

    def record(self, namespace: str, layer_index: int) -> ModelExpertRecord | None:
        key = (namespace, layer_index)
        if key in self._records:
            return self._records[key]
        self._check_identity_file()
        path = self.layer_dir(namespace, layer_index) / RECORD_NAME
        if not path.exists():
            return None
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("identity_key") != self.identity.key:
            raise RuntimeError(f"expert record {path} belongs to another cache identity")
        record = ModelExpertRecord(
            document["namespace"], document["layer_index"], document["ring_size"], document["files"]
        )
        if (record.namespace, record.layer_index, record.ring_size) != (
            namespace,
            layer_index,
            self.identity.ring_size,
        ):
            raise RuntimeError(f"expert record {path} is for another layer or ring")
        self._records[key] = record
        return record

    def converted_layers(self) -> tuple[tuple[str, int], ...]:
        return tuple(key for key in MOE_LAYER_KEYS if (self.layer_dir(*key) / RECORD_NAME).exists())

    def missing_layers(self) -> tuple[tuple[str, int], ...]:
        return tuple(key for key in MOE_LAYER_KEYS if self.record(*key) is None)

    def pack_layer(self, checkpoint, namespace: str, layer_index: int) -> dict[str, list[Any]]:
        """The layer's ``groups`` packed host tensors per tensor."""

        from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights

        if namespace == "backbone":
            weights = Qwen38MoEWeights(checkpoint, None, layer_index=layer_index, tp_size=4)
        else:
            weights = Qwen38MoEWeights(checkpoint, None, mtp_layer_index=layer_index, tp_size=4)
        if weights.expert_groups != self.shards:
            raise RuntimeError(f"checkpoint holds {weights.expert_groups} expert groups, the cache {self.shards}")
        shards: dict[str, list[Any]] = {name: [] for name in TENSOR_NAMES}
        for group in range(self.shards):
            gate_up, down = weights.routed_group_checkpoint(group)
            packed = pack_group(gate_up, down, ring_size=self.identity.ring_size, expert_dtype=self.expert_dtype)
            del gate_up, down
            for name in TENSOR_NAMES:
                shards[name].append(packed[name])
        return shards

    def convert_layer(self, checkpoint, namespace: str, layer_index: int) -> ModelExpertRecord:
        """Convert one layer host-side (ttnn's host conversion needs a MetalContext: run under the simulator).
        Idempotent: a recorded layer is returned as is."""

        existing = self.record(namespace, layer_index)
        if existing is not None:
            return existing
        if checkpoint is None:
            raise ValueError("converting a layer needs the checkpoint")
        if not self.identity.is_current():
            raise RuntimeError("this runtime's converter differs from the cache identity; refusing to convert")
        self._check_identity_file()
        if not (self.root / "identity.json").exists():
            _atomic_json(self.root / "identity.json", self._identity_document())
        directory = self.layer_dir(namespace, layer_index)
        directory.mkdir(parents=True, exist_ok=True)
        shards = self.pack_layer(checkpoint, namespace, layer_index)
        shapes, sizes = self.shard_shapes(), self.shard_bytes()
        files = {}
        for name in TENSOR_NAMES:
            path = self.tensor_path(namespace, layer_index, name)
            data_offset = write_tensorbin(
                path, shards[name], name=name, ring_size=self.identity.ring_size, expert_dtype=self.expert_dtype
            )
            files[name] = {
                "file": path.name,
                "bytes": path.stat().st_size,
                "data_offset": data_offset,
                "shard_bytes": sizes[name],
                "shard_shape": list(shapes[name]),
                "sha256": _sha256(path),
            }
        del shards
        _atomic_json(
            directory / RECORD_NAME,
            {
                "identity_key": self.identity.key,
                "namespace": namespace,
                "layer_index": layer_index,
                "moe_layer": moe_layer_number(namespace, layer_index),
                "ring_size": self.identity.ring_size,
                "expert_dtype": self.identity.expert_dtype,
                "groups": self.shards,
                "experts_per_group": GROUP_EXPERTS,
                "files": files,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "created_host": socket.gethostname(),
            },
        )
        self._records.pop((namespace, layer_index), None)
        return self.record(namespace, layer_index)

    def verify_layer(self, namespace: str, layer_index: int, *, full_hash: bool = False) -> ModelExpertRecord:
        """A recorded layer's files: size, header alignment, data offset, shard shapes / offsets; sha256 with
        ``full_hash``."""

        record = self.record(namespace, layer_index)
        if record is None:
            raise RuntimeError(f"expert cache {self.root} holds no {namespace} layer {layer_index}")
        if (namespace, layer_index) in self._verified and not full_hash:
            return record
        from models.demos.blackhole.qwen38_flash_next.cpu.cache_format import read_tensorbin_header

        shapes, sizes = self.shard_shapes(), self.shard_bytes()
        for name in TENSOR_NAMES:
            entry = record.files[name]
            path = self.tensor_path(namespace, layer_index, name)
            data_offset = validate_tensorbin(
                path, name=name, ring_size=self.identity.ring_size, expert_dtype=self.expert_dtype, shards=self.shards
            )
            if data_offset != entry["data_offset"] or path.stat().st_size != entry["bytes"]:
                raise RuntimeError(f"expert file {path} differs from its record")
            header = read_tensorbin_header(path)
            offsets = sorted(shard.offset for shard in header.shards)
            if (
                header.shape != shapes[name]
                or len(header.shards) != self.shards
                or any(shard.size != sizes[name] for shard in header.shards)
                or offsets != [data_offset + index * sizes[name] for index in range(self.shards)]
            ):
                raise RuntimeError(f"expert file {path} is not {self.shards} shards of {shapes[name]}")
            if full_hash and _sha256(path) != entry["sha256"]:
                raise RuntimeError(f"expert file {path} failed its sha256")
        self._verified.add((namespace, layer_index))
        return record

    def admit_converted_bytes(self, checkpoint, *, namespace: str = "backbone", layer_index: int = 0) -> dict[str, Any]:
        """Re-pack the layer's last group with this runtime's converter and compare it with the cached shard byte for
        byte (needs a MetalContext)."""

        started = time.monotonic()
        record = self.verify_layer(namespace, layer_index)
        from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights

        group = self.shards - 1
        kwargs = {"layer_index": layer_index} if namespace == "backbone" else {"mtp_layer_index": layer_index}
        gate_up, down = Qwen38MoEWeights(checkpoint, None, tp_size=4, **kwargs).routed_group_checkpoint(group)
        fresh = pack_group(gate_up, down, ring_size=self.identity.ring_size, expert_dtype=self.expert_dtype)
        sizes = self.shard_bytes()
        compared = 0
        for name in TENSOR_NAMES:
            payload = host_tensor_bytes(fresh[name]).numpy().tobytes()
            offset = int(record.files[name]["data_offset"]) + group * sizes[name]
            with open(self.tensor_path(namespace, layer_index, name), "rb") as stream:
                stream.seek(offset)
                cached = stream.read(sizes[name])
            if payload != cached:
                raise RuntimeError(
                    f"expert cache {self.root} differs from a fresh conversion: {namespace} layer {layer_index} "
                    f"group {group} {name}"
                )
            compared += len(payload)
        return {
            "namespace": namespace,
            "layer_index": layer_index,
            "group": group,
            "compared_bytes": compared,
            "seconds": round(time.monotonic() - started, 3),
        }

    def host_shards(self, namespace: str, layer_index: int) -> dict[str, tuple[Any, ...]]:
        """The layer's group shards per tensor as ttnn host tensors (shard ``g`` = one weight slot's per-device
        tensor)."""

        key = (namespace, layer_index)
        if key not in self._host_layers:
            self.verify_layer(namespace, layer_index)
            shapes = self.shard_shapes()
            shards = {}
            for name in TENSOR_NAMES:
                parts = tuple(ttnn.get_device_tensors(ttnn.load_tensor(self.tensor_path(namespace, layer_index, name))))
                if len(parts) != self.shards or any(tuple(part.shape) != shapes[name] for part in parts):
                    raise RuntimeError(
                        f"expert file {namespace}/{layer_index}/{name} does not hold {self.shards} shards"
                    )
                if any(part.dtype != self.expert_dtype.dtype or part.layout != ttnn.TILE_LAYOUT for part in parts):
                    raise RuntimeError(f"expert file {namespace}/{layer_index}/{name} is not {self.expert_dtype.name}")
                shards[name] = parts
            self._host_layers[key] = shards
        return self._host_layers[key]

    def release_host(self, namespace: str | None = None, layer_index: int | None = None) -> None:
        if namespace is None:
            self._host_layers.clear()
        else:
            self._host_layers.pop((namespace, layer_index), None)


def host_tensor_bytes(tensor) -> torch.Tensor:
    """A single-shard host tensor's packed bytes (a uint8 view of its buffer)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _host_tensor_bytes

    return _host_tensor_bytes(tensor)


def model_expert_cache(root: str | Path, ring_size: int, expert_dtype: ExpertDtype | None = None) -> ModelExpertCache:
    """The active model's expert cache under ``root`` (the ``caches`` directory) for a ``ring_size``-bank die."""

    expert_dtype = expert_dtype_from_env() if expert_dtype is None else expert_dtype
    return ModelExpertCache(root, ModelExpertCacheIdentity.current(ring_size, expert_dtype))


# ---------------------------------------------------------------- experts per moe_compute call and device slots


def experts_per_call(tp_size: int) -> int:
    """Experts per ``moe_compute`` call: the reference default (two groups per call off TP4, one at TP4) capped at
    the experts a device holds, and a whole cache shard (this cache has the 128-expert group layout only)."""

    if tp_size not in (1, 2, 4):
        raise ValueError(f"TP size must be 1, 2 or 4, got {tp_size}")
    per_device = ROUTED_EXPERTS // tp_size
    default = GROUP_EXPERTS if tp_size == 4 else 2 * GROUP_EXPERTS
    experts = min(default, per_device)
    if experts != GROUP_EXPERTS:
        raise UnsupportedModelDims(
            f"TP{tp_size} {DIMS.manifest.display_name}: {experts}-expert moe_compute calls need a "
            f"{experts}-expert cache layout; this cache holds {GROUP_EXPERTS}-expert groups"
        )
    return experts


def slots_per_device(tp_size: int, experts: int = GROUP_EXPERTS) -> int:
    per_device = ROUTED_EXPERTS // tp_size
    if per_device % experts:
        raise UnsupportedModelDims(f"TP{tp_size}: {per_device} experts per device are not whole {experts}-expert calls")
    return per_device // experts


def slot_device_shards(tp_size: int, slot: int, experts: int = GROUP_EXPERTS) -> tuple[int, ...]:
    """Per device, the cache group weight slot ``slot`` uploads from: device ``d`` slot ``j`` -> group
    ``d * slots + j`` (experts ``[d * E/TP + j * 128, +128)``)."""

    slots = slots_per_device(tp_size, experts)
    if not 0 <= slot < slots:
        raise ValueError(f"slot must be in [0, {slots}), got {slot}")
    return tuple(device * slots + slot for device in range(tp_size))


def weight_memory_configs(mesh_device, expert_dtype: ExpertDtype, experts: int = GROUP_EXPERTS):
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import live_ring_size

    return ttnn.experimental.get_weight_mem_configs(
        mesh_device,
        num_layers=1,
        experts_per_device=experts,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        has_bias=False,
        **layout_kwargs(expert_dtype, live_ring_size(mesh_device)),
    )


def allocate_slots(mesh_device, mesh_contract, expert_dtype: ExpertDtype, *, experts: int = GROUP_EXPERTS):
    """One layer's weight slots ``(w0_w1 slots, w2 slots)`` (uninitialized), expert-sharded on dim 2."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _stamp_expert_sharded, live_ring_size
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    tp_size = int(mesh_device.shape[1])
    shapes = slot_shapes(ring_size=live_ring_size(mesh_device), expert_dtype=expert_dtype, experts=experts)
    configs = weight_memory_configs(mesh_device, expert_dtype, experts)
    slots: dict[str, list[Any]] = {"w0_w1": [], "w2": []}
    try:
        for _slot in range(slots_per_device(tp_size, experts)):
            for name, config in (("w0_w1", configs.w0_w1), ("w2", configs.w2)):
                tensor = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(shapes[name])), expert_dtype.dtype, ttnn.TILE_LAYOUT, mesh_device, config
                )
                _stamp_expert_sharded(tensor, mesh_device)
                mesh_contract.validate_tensor(tensor, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=2)
                slots[name].append(tensor)
    except BaseException:
        for tensor in slots["w0_w1"] + slots["w2"]:
            ttnn.deallocate(tensor)
        raise
    return tuple(slots["w0_w1"]), tuple(slots["w2"])


def upload_layer(cache: ModelExpertCache, namespace: str, layer_index: int, slots) -> None:
    """Write one layer's groups into its weight slots from the cache's host shards."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _stamp_expert_sharded

    w01_slots, w2_slots = slots
    mesh_device = w01_slots[0].device()
    tp_size = int(mesh_device.shape[1])
    host = cache.host_shards(namespace, layer_index)
    for slot in range(slots_per_device(tp_size)):
        shards = slot_device_shards(tp_size, slot)
        for name, device_tensor in (("w0_w1", w01_slots[slot]), ("w2", w2_slots[slot])):
            source = ttnn.from_host_shards([host[name][shard] for shard in shards], ttnn.MeshShape(1, tp_size))
            ttnn.copy_host_to_device_tensor(source, device_tensor)
            _stamp_expert_sharded(device_tensor, mesh_device)


class ModelExpertResidentSet:
    """Device-resident weight slots of every MoE layer of the model (no offload: a layer that is not resident
    refuses), with the streamers' ``layer(index, namespace=)`` context yielding ``(w0_w1 slots, w2 slots)``."""

    def __init__(self, cache: ModelExpertCache, mesh_device, mesh_contract) -> None:
        self.cache = cache
        self.mesh_device = mesh_device
        self.mesh_contract = mesh_contract
        self.experts = experts_per_call(int(mesh_device.shape[1]))
        self._slots: dict[tuple[str, int], tuple[tuple[Any, ...], tuple[Any, ...]]] = {}
        self._active: tuple[str, int] | None = None

    @property
    def resident_layers(self) -> tuple[tuple[str, int], ...]:
        return tuple(key for key in MOE_LAYER_KEYS if key in self._slots)

    def preload(self, keys) -> None:
        for namespace, layer_index in keys:
            key = (namespace, layer_index)
            validate_layer_request(*key)
            if key in self._slots:
                continue
            slots = allocate_slots(self.mesh_device, self.mesh_contract, self.cache.expert_dtype, experts=self.experts)
            try:
                upload_layer(self.cache, namespace, layer_index, slots)
            except BaseException:
                for tensor in slots[0] + slots[1]:
                    ttnn.deallocate(tensor)
                raise
            self._slots[key] = slots

    @contextmanager
    def layer(self, layer_index: int, *, namespace: str = "backbone"):
        validate_layer_request(namespace, layer_index)
        if self._active is not None:
            raise RuntimeError(f"expert set already has active layer {self._active}")
        key = (namespace, layer_index)
        if key not in self._slots:
            raise RuntimeError(
                f"MoE layer {key} is not resident; {DIMS.manifest.display_name} serves every layer resident"
            )
        self._active = key
        try:
            yield self._slots[key]
        finally:
            self._active = None

    def close(self) -> None:
        if self._active is not None:
            raise RuntimeError(f"cannot close the expert set while layer {self._active} is active")
        while self._slots:
            _key, (w01, w2) = self._slots.popitem()
            for tensor in w01 + w2:
                ttnn.deallocate(tensor)
