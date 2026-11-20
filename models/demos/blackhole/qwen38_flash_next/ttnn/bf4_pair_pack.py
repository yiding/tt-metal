# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Byte-determining core of the BF4 expert *pair* cache (TP1 / TP2, ``Qwen38BF4GroupCache`` with a
``BF4PairCacheIdentity`` in ``bf4.py``; U16).

The pair cache holds the same packed tiles as the 128-expert group cache (``bf4_pack``: the identity pins both
modules), regrouped so that one 256-expert ``moe_compute`` weight slot's per-device tensor is one contiguous range of
the file. Keep edits here rare: every edit re-keys the pair cache (not the group cache).

One layer is two ttnn tensorbin files, ``w0_w1.tensorbin`` and ``w2.tensorbin``. Each is a host tensor of
``PAIRS = 2`` shards (``ttnn.from_host_shards`` over ``MeshShape(1, 2)``). Shard ``p`` holds experts
``[256 p, 256 p + 256)`` = groups ``2p`` and ``2p + 1`` in the per-device byte order of a 256-expert slot,
``(ring, 1, 256, blocks, rows, 128)`` HEIGHT_SHARDED over the ring's banks: bank-major ``(bank, expert-in-pair 0..255,
tiles)``, i.e. bank ``b``'s chunk is ``[group 2p bank b | group 2p+1 bank b]``. The bytes of every (expert, bank) run
are the group cache's run, relocated.

File layout (little-endian):

* bytes ``[0, 8)``: ``u64 header_size``; then the ttnn flatbuffer header, zero padded so ``data_offset = 8 +
  header_size`` is a multiple of 64 (read it from the header).
* pair ``p``'s shard at ``data_offset + p * pair_bytes`` (``pair_bytes`` 471,859,200 / 235,929,600 on 8 banks), no gaps.
* expert ``e`` (pair ``p = e // 256``, local ``l = e % 256``) is ``ring`` contiguous runs, one per ring position ``b``:
  ``data_offset + p * pair_bytes + (b * 256 + l) * run_bytes`` (``run_bytes`` 230,400 / 115,200 on 8 banks).

A 256-expert slot of device ``d``, call ``j`` holds pair ``d * 2 / TP + j`` (TP2: pair ``d``; TP1: pair ``j``), so it
uploads straight from the mmapped pages of that shard.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack

PAIRS = 2
GROUPS_PER_PAIR = bf4_pack.GROUPS // PAIRS
EXPERTS_PER_PAIR = GROUPS_PER_PAIR * bf4_pack.EXPERTS_PER_GROUP
PAIR_SOURCE = (bf4_pack.MODEL_REPO_ROOT, Path(__file__).resolve())


def pair_converter_source_identity() -> tuple[tuple[str, str], ...]:
    """``(root-relative path, sha256)`` of the group converter's sources plus this module, sorted by path."""

    root, path = PAIR_SOURCE
    try:
        own = (path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
    except (OSError, ValueError) as error:
        raise RuntimeError(f"BF4 pair converter source is unavailable: {path}") from error
    return tuple(sorted(bf4_pack.group_converter_source_identity() + (own,)))


def pair_shard_shapes(*, ring_size: int) -> dict[str, tuple[int, ...]]:
    """The per-pair (= per-device 256-expert slot) packed shape ``(ring, 1, 256, blocks, rows, 128)``."""

    return {
        name: (shape[0], shape[1], EXPERTS_PER_PAIR, *shape[3:])
        for name, shape in bf4_pack.group_shard_shapes(ring_size=ring_size).items()
    }


def pair_shard_bytes(*, ring_size: int) -> dict[str, int]:
    return {name: bf4_pack.shard_bytes(shape) for name, shape in pair_shard_shapes(ring_size=ring_size).items()}


def interleave_groups_into(destination: torch.Tensor, groups: torch.Tensor, *, ring_size: int, count: int) -> None:
    """Write ``count`` consecutive group shards (``groups``: their bytes in group-file order, group-major ``(group,
    bank, expert, tiles)``) into ``destination`` bank-major ``(bank, group, expert, tiles)``: the byte order of a
    ``count * 128``-expert slot's per-device tensor (bank ``b`` holds the groups' bank-``b`` chunks back to back).
    Multi-threaded (torch's strided copy)."""

    total = groups.numel()
    if destination.numel() != total or total % (ring_size * count):
        raise ValueError(f"interleave of {total} bytes into {destination.numel()} ({count} groups, {ring_size} banks)")
    run = total // (ring_size * count)
    destination.view(ring_size, count, run).copy_(groups.view(count, ring_size, run).transpose(0, 1))


def write_pair_tensorbin(path: Path, shards: list, *, name: str, ring_size: int) -> int:
    """Write the ``PAIRS`` pair host tensors of tensor ``name`` as one tensorbin (atomically); return its data offset.
    The file is checked against the documented layout before it is renamed into place."""

    if len(shards) != PAIRS:
        raise ValueError(f"a pair tensorbin holds {PAIRS} shards, got {len(shards)}")
    expected_shape = pair_shard_shapes(ring_size=ring_size)[name]
    for shard in shards:
        if tuple(shard.shape) != expected_shape or shard.dtype != ttnn.bfloat4_b or shard.layout != ttnn.TILE_LAYOUT:
            raise RuntimeError(f"{name} pair shard is {shard.dtype} {tuple(shard.shape)}, expected {expected_shape}")
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, PAIRS))
    path = Path(path)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.tensorbin")
    try:
        ttnn.dump_tensor(temporary, host)
        data_offset = validate_pair_tensorbin(temporary, name=name, ring_size=ring_size)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return data_offset


def validate_pair_tensorbin(path: Path, *, name: str, ring_size: int) -> int:
    """Check a pair tensorbin's size and header alignment against the documented layout; return its data offset."""

    with open(path, "rb") as stream:
        header_size = int.from_bytes(stream.read(bf4_pack.TENSORBIN_PREFIX_BYTES), "little")
        size = os.fstat(stream.fileno()).st_size
    data_offset = bf4_pack.TENSORBIN_PREFIX_BYTES + header_size
    expected = PAIRS * pair_shard_bytes(ring_size=ring_size)[name]
    if header_size <= 0 or header_size > (1 << 20) or data_offset % bf4_pack.TENSORBIN_DATA_ALIGNMENT:
        raise RuntimeError(f"{path}: tensorbin header size {header_size} is invalid or misaligned")
    if size - data_offset != expected:
        raise RuntimeError(f"{path}: data region is {size - data_offset} bytes, expected {expected}")
    return data_offset
