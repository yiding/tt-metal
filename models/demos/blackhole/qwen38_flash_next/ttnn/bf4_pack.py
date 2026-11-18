# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Byte-determining core of the topology-free BF4 expert-group cache (``Qwen38BF4GroupCache`` in ``bf4.py``).

The cache identity pins this module's digest, so it holds only what decides the cached bytes and their file layout:
the packer walk of one 128-expert group, the per-shard shapes, the tensorbin write, and the documented byte map that
the CPU kernel and the prefill streamer read directly. Keep edits here rare: every edit re-keys the whole cache.

One layer is two ttnn tensorbin files, ``w0_w1.tensorbin`` and ``w2.tensorbin``. Each is a host tensor of
``GROUPS = 4`` shards (``ttnn.from_host_shards`` over ``MeshShape(1, 4)``, stored with the 1-D ``[4]``/``Shard(0)``
topology ttnn gives it). Shard ``g`` holds experts ``[128 g, 128 g + 128)`` and is byte-identical to the per-device
packed tensor of the EP4 cache on device ``g`` (same packer, same ``ttnn.from_torch(bfloat4_b)`` conversion): the
``moe_compute`` ring layout of a ``ring_size``-bank Blackhole, independent of mesh shape and device ids.

File layout (little-endian):

* bytes ``[0, 8)``: ``u64 header_size``; ``[8, 8 + header_size)``: the ttnn flatbuffer header (zero padded so
  ``data_offset = 8 + header_size`` is a multiple of 64; 640 for both files of the 8-bank layout).
* group ``g``'s shard at ``data_offset + g * shard_bytes`` (``shard_bytes`` 235,929,600 / 117,964,800 on 8 banks), no
  gaps. A shard is the tiled tensor ``(ring, 1, 128, blocks, 320, 128)``: 576-byte Bfp4_b tiles in row-major
  ``(b, expert, block, tile_row 0..9, tile_col 0..3)`` order, ``blocks`` 10 (W0/W1) or 5 (W2) on 8 banks.
* expert ``e`` (group ``e // 128``, local ``l = e % 128``) is ``ring`` contiguous runs, one per ring position ``b``:
  ``data_offset + g * shard_bytes + (b * 128 + l) * run_bytes`` of ``run_bytes = blocks * 40 * 576`` bytes.
  ``bf4.expert_tile_luts`` maps a run's tiles to (matrix, k tile, n tile); ``bf4.decode_bfp4_tiles`` decodes a tile.

The readers of these bytes (byte runs, tile map, decoder) live in ``bf4.py``, outside the pinned sources.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import ttnn.experimental.moe_compute_utils as moe_compute_utils
from ttnn.experimental.moe_compute_utils import (
    W2_TILES_PER_A2A_ITER_W,
    _block_tiles_h,
    _shard_tiles,
    _tiles_per_txn,
    _w0_w1_compact_layout,
    _w2_core_blocks_per_expert,
    _w2_last_a2a_iter_half,
    _w2_num_a2a_iters,
    _w2_shard_tiles,
    prepare_w0_w1_tensor_for_moe_compute,
    prepare_w2_tensor_for_moe_compute,
)

import ttnn

HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 640
ROUTED_EXPERTS = 512
GROUPS = 4
EXPERTS_PER_GROUP = ROUTED_EXPERTS // GROUPS
TILE = 32
BF4_TILE_BYTES = 576
BLACKHOLE_RING_SIZES = (7, 8)
TENSOR_NAMES = ("w0_w1", "w2")
TENSORBIN_PREFIX_BYTES = 8
TENSORBIN_DATA_ALIGNMENT = 64
MODEL_REPO_ROOT = Path(__file__).resolve().parents[5]
# The runtime the conversion runs on (its python package and the host encoder sources it was built from).
TT_METAL_ROOT = Path(ttnn.__file__).resolve().parents[2]
# The sources that decide the cached bytes: this module (the group walk and file layout), the moe_compute layout
# packer, and tt-metal's host BFP4 encoder that ``ttnn.from_torch(bfloat4_b)`` runs.
GROUP_CONVERTER_SOURCES = (
    (MODEL_REPO_ROOT, Path(__file__).resolve()),
    (TT_METAL_ROOT, Path(moe_compute_utils.__file__).resolve()),
    *(
        (TT_METAL_ROOT, TT_METAL_ROOT / "tt_metal/impl" / relative)
        for relative in (
            "tensor/host_tensor_factory.cpp",
            "data_format/bfp_tile_encode.hpp",
            "data_format/bfp_simd.hpp",
            "data_format/bfloat4.cpp",
            "data_format/blockfloat_common.hpp",
            "data_format/blockfloat_common.cpp",
        )
    ),
)


def group_converter_source_identity() -> tuple[tuple[str, str], ...]:
    """``(root-relative path, sha256)`` of every group-converter source, sorted by path."""

    identity = []
    for root, path in GROUP_CONVERTER_SOURCES:
        try:
            relative = path.relative_to(root).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError) as error:
            raise RuntimeError(f"BF4 group converter source is unavailable: {path}") from error
        identity.append((relative, digest))
    return tuple(sorted(identity))


def ring_shard_maps(hidden_size: int, intermediate_size: int, ring_size: int):
    """The packer's per-ring-core W0/W1 column counts and W2 (last group tiles, pad) pairs."""

    if ring_size not in BLACKHOLE_RING_SIZES:
        raise ValueError(f"unsupported Blackhole ring size {ring_size}")
    if hidden_size % TILE or intermediate_size % TILE:
        raise ValueError("expert dimensions must be whole TT tiles")
    hidden_tiles = hidden_size // TILE
    intermediate_tiles = intermediate_size // TILE
    w0_w1 = [_shard_tiles(intermediate_tiles, core, ring_size) for core in range(ring_size)]
    max_w2_tiles = (hidden_tiles + ring_size - 1) // ring_size
    groups_per_core = (max_w2_tiles + W2_TILES_PER_A2A_ITER_W - 1) // W2_TILES_PER_A2A_ITER_W
    w2 = []
    for core in range(ring_size):
        tiles = _w2_shard_tiles(hidden_tiles, core, intermediate_tiles, ring_size)
        last_group_tiles = tiles - (groups_per_core - 1) * W2_TILES_PER_A2A_ITER_W
        last_group_pad = groups_per_core * W2_TILES_PER_A2A_ITER_W - tiles
        w2.append((last_group_tiles, last_group_pad))
    return w0_w1, w2


def packed_block_dims(*, ring_size: int) -> dict[str, tuple[int, int]]:
    """Dimensions 3 and 4 -- ``(blocks, rows per block)`` -- of each packed tensor of the 2560/640 expert."""

    if ring_size not in BLACKHOLE_RING_SIZES:
        raise ValueError(f"unsupported Blackhole ring size {ring_size}")
    hidden_tiles, intermediate_tiles = HIDDEN_SIZE // TILE, INTERMEDIATE_SIZE // TILE
    tiles_per_txn = _tiles_per_txn(hidden_tiles, intermediate_tiles, False, ring_size)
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


def group_shard_shapes(*, ring_size: int) -> dict[str, tuple[int, ...]]:
    """The per-group (= per-device on EP4) packed shape ``(ring, 1, 128, blocks, rows, 128)`` of each tensor."""

    dims = packed_block_dims(ring_size=ring_size)
    return {name: (ring_size, 1, EXPERTS_PER_GROUP, *dims[name], 4 * TILE) for name in TENSOR_NAMES}


def shard_bytes(shape: tuple[int, ...]) -> int:
    elements = int(np.prod(shape))
    if elements % (TILE * TILE):
        raise ValueError(f"packed shape {shape} is not whole tiles")
    return elements // (TILE * TILE) * BF4_TILE_BYTES


def group_shard_bytes(*, ring_size: int) -> dict[str, int]:
    return {name: shard_bytes(shape) for name, shape in group_shard_shapes(ring_size=ring_size).items()}


def pack_group(gate_up: torch.Tensor, down: torch.Tensor, *, ring_size: int):
    """One group's packed BF4 host tensors ``{"w0_w1", "w2"}`` (ttnn host tensors, bfloat4_b TILE).

    ``gate_up``: checkpoint ``experts.gate_up_proj[128 g : 128 g + 128]`` ``[128, 1280, 2560]`` BF16 (gate rows
    0..639, up rows 640..1279); ``down``: ``experts.down_proj[...]`` ``[128, 2560, 640]`` BF16. The packer walk is the
    EP4 converter's for one device (``bf4._prepare_routed_layer_host_tensors``), so shard ``g`` here is that cache's
    device-``g`` shard byte for byte. ttnn's host BF4 conversion needs a MetalContext (run under the simulator)."""

    experts = EXPERTS_PER_GROUP
    if tuple(gate_up.shape) != (experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE) or gate_up.dtype != torch.bfloat16:
        raise ValueError(f"gate_up must be BF16 [{experts}, 1280, 2560], got {gate_up.dtype} {tuple(gate_up.shape)}")
    if tuple(down.shape) != (experts, HIDDEN_SIZE, INTERMEDIATE_SIZE) or down.dtype != torch.bfloat16:
        raise ValueError(f"down must be BF16 [{experts}, 2560, 640], got {down.dtype} {tuple(down.shape)}")
    w01_map, w2_map = ring_shard_maps(HIDDEN_SIZE, INTERMEDIATE_SIZE, ring_size)
    gate_up_t = gate_up.transpose(1, 2).unsqueeze(0).contiguous()  # [1, E, K=2560, 1280]
    gate, up = torch.split(gate_up_t, INTERMEDIATE_SIZE, dim=-1)
    prepared_w01 = prepare_w0_w1_tensor_for_moe_compute(gate, up, 1, experts, HIDDEN_SIZE, INTERMEDIATE_SIZE, w01_map)
    del gate_up_t, gate, up
    down_t = down.transpose(1, 2).unsqueeze(0).contiguous()  # [1, E, 640, 2560]
    prepared_w2 = prepare_w2_tensor_for_moe_compute(down_t, 1, experts, INTERMEDIATE_SIZE, HIDDEN_SIZE, w2_map, w01_map)
    del down_t
    shapes = group_shard_shapes(ring_size=ring_size)
    packed = {}
    for name, prepared in (("w0_w1", prepared_w01), ("w2", prepared_w2)):
        if tuple(prepared.shape) != shapes[name] or prepared.dtype != torch.bfloat16:
            raise RuntimeError(
                f"prepared {name} is {prepared.dtype} {tuple(prepared.shape)}, expected torch.bfloat16 {shapes[name]}"
            )
        packed[name] = ttnn.from_torch(prepared, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
    return packed


def write_group_tensorbin(path: Path, shards: list, *, name: str, ring_size: int) -> int:
    """Write the ``GROUPS`` packed host shards of tensor ``name`` as one tensorbin (atomically); return its data
    offset. The file is checked against the documented layout before it is renamed into place."""

    if len(shards) != GROUPS:
        raise ValueError(f"a group tensorbin holds {GROUPS} shards, got {len(shards)}")
    expected_shape = group_shard_shapes(ring_size=ring_size)[name]
    for shard in shards:
        if tuple(shard.shape) != expected_shape or shard.dtype != ttnn.bfloat4_b or shard.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"{name} group shard is {shard.dtype} {tuple(shard.shape)}, expected {expected_shape}")
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, GROUPS))
    path = Path(path)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.tensorbin")
    try:
        ttnn.dump_tensor(temporary, host)
        data_offset = validate_group_tensorbin(temporary, name=name, ring_size=ring_size)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return data_offset


def validate_group_tensorbin(path: Path, *, name: str, ring_size: int) -> int:
    """Check a group tensorbin's size and header alignment against the documented layout; return its data offset."""

    with open(path, "rb") as stream:
        header_size = int.from_bytes(stream.read(TENSORBIN_PREFIX_BYTES), "little")
        size = os.fstat(stream.fileno()).st_size
    data_offset = TENSORBIN_PREFIX_BYTES + header_size
    expected = GROUPS * group_shard_bytes(ring_size=ring_size)[name]
    if header_size <= 0 or header_size > (1 << 20) or data_offset % TENSORBIN_DATA_ALIGNMENT:
        raise RuntimeError(f"{path}: tensorbin header size {header_size} is invalid or misaligned")
    if size - data_offset != expected:
        raise RuntimeError(f"{path}: data region is {size - data_offset} bytes, expected {expected}")
    return data_offset
