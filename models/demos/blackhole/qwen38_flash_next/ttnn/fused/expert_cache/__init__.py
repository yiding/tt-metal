# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``expert_cache``: the M5 C2 dynamic expert cache's two device programs (model directory only; no ``moe_compute``
change). Registers nothing: the cache manager (``ttnn/expert_cache.py``) calls them.

- :func:`remap`: the routing indices ``(1, rows, 10)`` uint16 ROW_MAJOR (the drain-core L1 shard, or DRAM) mapped
  through one layer's row of the ``[48, 512]`` uint16 remap table (original id -> virtual id) into a tensor of the same
  spec. ``moe_compute`` and ``moe_post`` then see virtual ids: a cached expert on its home card ``d`` is
  ``d * 256 + slot`` and every uncached one ``d * 256 + 255`` (never local), so the static cache mapping's rank order
  gives the slot. The table is read at run time: a table rewritten between trace replays is seen by the next replay.
- :func:`slot_copy`: experts staged in a small weight tensor (the slot layout, ``staged`` experts wide) copied into
  given slots of a cache weight tensor, per DRAM bank, DRAM to DRAM. ttnn has no partial DRAM write, so an expert
  upload is a full write of the staging tensor followed by this copy.
"""

from __future__ import annotations

from typing import Sequence

import ttnn

from .. import program as fp

NAME = "expert_cache"
REMAP_KERNEL = fp.kernel_source(NAME, "remap_rows.cpp")
COPY_KERNEL = fp.kernel_source(NAME, "slot_copy.cpp")
TOP_K = 10
TABLE_WIDTH = 512
TABLE_PAGE_BYTES = TABLE_WIDTH * 2
BF4_TILE_BYTES = 576
COPY_CHUNK_BYTES = 23040  # 40 bf4 tiles; two per core
COPY_CORES_MAX = 64


def _core_of(tensor) -> ttnn.CoreCoord:
    """The core a remap runs on: an L1-sharded input's shard core (the drain core), else (0, 0)."""

    config = tensor.memory_config()
    if config.buffer_type == ttnn.BufferType.L1 and config.shard_spec is not None:
        ranges = list(config.shard_spec.grid.ranges())
        if len(ranges) != 1 or ranges[0].start != ranges[0].end:
            raise ValueError(f"expert_cache.remap: an L1 routing shard must sit on one core, got {config}")
        return ranges[0].start
    return ttnn.CoreCoord(0, 0)


def remap_rows_of(indices) -> int:
    shape = tuple(indices.shape)
    if indices.dtype != ttnn.uint16 or indices.layout != ttnn.ROW_MAJOR_LAYOUT or shape[-1] != TOP_K:
        raise ValueError(f"expert_cache.remap: indices must be (.., rows, {TOP_K}) uint16 ROW_MAJOR, got {shape}")
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    return rows


def _remap_build(indices, table, out, layer):
    rows = remap_rows_of(indices)
    core = _core_of(indices)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    compile_args = []
    for tensor in (indices, table, out):
        compile_args.extend(fp.accessor_args(tensor))
    runtime = [indices.buffer_address(), table.buffer_address(), out.buffer_address(), layer, rows]
    kernel = fp.reader_kernel(REMAP_KERNEL, cores, compile_args, [(core, runtime)])
    stage_bytes = TABLE_PAGE_BYTES + rows * 2 * 64
    stage = ttnn.CBDescriptor(
        total_size=stage_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint16, page_size=stage_bytes)],
    )
    return fp.program_descriptor([kernel], [stage])


def remap(indices, table, layer: int, out=None):
    """``out[r, k] = table[layer, indices[r, k]]``; ``out`` (default: a new tensor of ``indices``' spec) is returned.

    ``table`` is the replicated ``[48, 512]`` uint16 ROW_MAJOR DRAM interleaved remap table."""

    if tuple(table.shape)[-1] != TABLE_WIDTH or table.dtype != ttnn.uint16 or table.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"expert_cache.remap: the table must be [L, {TABLE_WIDTH}] uint16 ROW_MAJOR, got {table.shape}")
    if not 0 <= int(layer) < int(tuple(table.shape)[0]):
        raise ValueError(f"expert_cache.remap: layer {layer} outside the table's {tuple(table.shape)[0]} rows")
    remap_rows_of(indices)
    if out is None:
        out = fp.allocate(tuple(indices.shape), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, indices.device(), indices.memory_config())
    key = (NAME, "remap", fp.tensor_key(indices), fp.tensor_key(table), fp.tensor_key(out), str(indices.memory_config()))
    meta = fp.program_meta(NAME, "remap", outputs=((out, None),))
    fp.launch(key, _remap_build, [indices, table, out], [int(layer)], meta=meta)
    return out


def remap_reference(indices, table, layer: int):
    """The torch oracle of :func:`remap` (``indices`` / ``table`` torch int tensors)."""

    return table[layer].long()[indices.long() & (TABLE_WIDTH - 1)]


def _shard_geometry(tensor) -> tuple[int, int]:
    """(banks, experts) of a ``(ring, 1, experts, blocks, rows, 128)`` bf4 weight slot."""

    shape = tuple(tensor.shape)
    if len(shape) != 6 or tensor.dtype != ttnn.bfloat4_b:
        raise ValueError(f"expert_cache.slot_copy: expected a (ring, 1, experts, blocks, rows, 128) bf4 slot, got {shape}")
    return int(shape[0]), int(shape[2])


def run_pages_of(tensor) -> int:
    shape = tuple(tensor.shape)
    return int(shape[3]) * (int(shape[4]) // fp.TILE) * (int(shape[5]) // fp.TILE)


def _copy_program(sources, slot, pairs, mesh, cores_max):
    """``pairs``: (staging tensor index, staged position j, slot s)."""

    banks, staged = _shard_geometry(sources[0])
    _, width = _shard_geometry(slot)
    run = run_pages_of(slot)
    items = [
        (sources[t].buffer_address(), (b * staged + j) * run, (b * width + s) * run)
        for t, j, s in pairs
        for b in range(banks)
    ]
    work = fp.split_work(max(len(items), 1), mesh, max(1, min(len(items), cores_max)))
    cores = fp.core_set(work)
    compile_args = [run, BF4_TILE_BYTES, COPY_CHUNK_BYTES, *fp.accessor_args(sources[0]), *fp.accessor_args(slot)]
    runtime = []
    for w in work:
        chunk = items[w.start : w.start + w.count] if items else []
        args = [slot.buffer_address(), len(chunk)]
        for item in chunk:
            args.extend(item)
        runtime.append((w.core, args))
    kernel = fp.reader_kernel(COPY_KERNEL, cores, compile_args, runtime)
    stage = ttnn.CBDescriptor(
        total_size=2 * COPY_CHUNK_BYTES,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint16, page_size=2 * COPY_CHUNK_BYTES)
        ],
    )
    return fp.program_descriptor([kernel], [stage])


def slot_copy(sources, slot, pairs_by_device: Sequence[Sequence[tuple]], *, cores_max: int = COPY_CORES_MAX):
    """On device ``d`` (mesh column ``d``), copy staged experts into slots of ``slot``, on every DRAM bank.

    ``sources``: one staging tensor or a list of them (one spec). ``pairs_by_device[d]``: ``(j, s)`` (staged position
    ``j`` of ``sources[0]``) or ``(t, j, s)`` (position ``j`` of ``sources[t]``) -> slot ``s``. One mesh program
    (per-device runtime args); returns ``slot``."""

    if not isinstance(sources, (list, tuple)):
        sources = [sources]
    banks, staged = _shard_geometry(sources[0])
    slot_banks, width = _shard_geometry(slot)
    for source in sources:
        if tuple(source.shape) != tuple(sources[0].shape):
            raise ValueError("expert_cache.slot_copy: the staging tensors differ in shape")
    if banks != slot_banks or tuple(sources[0].shape)[3:] != tuple(slot.shape)[3:]:
        raise ValueError(f"expert_cache.slot_copy: staging {tuple(sources[0].shape)} and slot {tuple(slot.shape)} differ")
    mesh = slot.device()
    columns = int(mesh.shape[1])
    if len(pairs_by_device) != columns:
        raise ValueError(f"expert_cache.slot_copy: {len(pairs_by_device)} pair lists for {columns} devices")
    clean = []
    for pairs in pairs_by_device:
        pairs = [(0, int(p[0]), int(p[1])) if len(p) == 2 else tuple(int(v) for v in p) for p in pairs]
        if any(not (0 <= t < len(sources) and 0 <= j < staged and 0 <= s < width) for t, j, s in pairs):
            raise ValueError(f"expert_cache.slot_copy: pairs {pairs} outside {len(sources)} x {staged} staged / width {width}")
        if len({s for _, _, s in pairs}) != len(pairs):
            raise ValueError(f"expert_cache.slot_copy: a slot is written twice in {pairs}")
        clean.append(pairs)
    if not any(clean):
        return slot
    mesh_program = ttnn.MeshProgramDescriptor()
    for d, pairs in enumerate(clean):
        coordinate = ttnn.MeshCoordinate(0, d)
        mesh_program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = _copy_program(
            sources, slot, pairs, mesh, cores_max
        )
    fp.run_program([*sources, slot], mesh_program)
    return slot
