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
COPY_CORES_PER_GROUP = 8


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


REMAP_ROWS_PER_CORE = 16  # above one row tile the rows split over cores, 16 each


def _remap_build(indices, table, out, layer):
    rows = remap_rows_of(indices)
    if rows <= fp.TILE:
        core = _core_of(indices)
        spans = [(core, 0, rows)]
    else:
        mesh = indices.device()
        work = fp.split_work(rows, mesh, min(-(-rows // REMAP_ROWS_PER_CORE), 32))
        spans = [(w.core, w.start, w.count) for w in work]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in spans])
    compile_args = []
    for tensor in (indices, table, out):
        compile_args.extend(fp.accessor_args(tensor))
    addresses = [indices.buffer_address(), table.buffer_address(), out.buffer_address(), layer]
    kernel = fp.reader_kernel(REMAP_KERNEL, cores, compile_args, [(c, [*addresses, f, n]) for c, f, n in spans])
    most = max(n for _, _, n in spans)
    stage_bytes = TABLE_PAGE_BYTES + most * 2 * 64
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


def _copy_kernels(groups, mesh, cores_per_group: int, capacity: int):
    """One device's program: per group ``(sources, slots, items)`` one kernel on its own ``cores_per_group`` cores
    (the groups' core blocks follow each other in linear core order); ``items`` ``(t, j, slot tensor index, s)``.
    Every core's runtime args are padded to ``capacity`` items: the program's shape depends only on the groups'
    specs, so ``generic_op`` reuses one cached program and only the runtime args change."""

    grid = mesh.compute_with_storage_grid_size()
    kernels, cbs, base = [], [], 0
    for sources, slots, pairs in groups:
        banks, staged = _shard_geometry(sources[0])
        _, width = _shard_geometry(slots[0])
        run = run_pages_of(slots[0])
        items = [
            (sources[t].buffer_address(), (b * staged + j) * run, slots[k].buffer_address(), (b * width + s) * run)
            for t, j, k, s in pairs
            for b in range(banks)
        ]
        if len(items) > capacity * cores_per_group:
            raise ValueError(f"expert_cache.slot_copy: {len(items)} items exceed {cores_per_group} x {capacity}")
        per, extra = divmod(len(items), cores_per_group)
        cores, runtime, at = [], [], 0
        for i in range(cores_per_group):
            n = per + (1 if i < extra else 0)
            linear = base + i
            core = ttnn.CoreCoord(linear // grid.y, linear % grid.y)
            args = [n]
            for item in items[at : at + n]:
                args.extend(item)
            args.extend([0] * (4 * (capacity - n)))
            at += n
            cores.append(core)
            runtime.append((core, args))
        base += cores_per_group
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        compile_args = [run, BF4_TILE_BYTES, COPY_CHUNK_BYTES, *fp.accessor_args(sources[0]), *fp.accessor_args(slots[0])]
        kernels.append(fp.reader_kernel(COPY_KERNEL, core_set, compile_args, runtime))
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * COPY_CHUNK_BYTES,
                core_ranges=core_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint16, page_size=2 * COPY_CHUNK_BYTES)
                ],
            )
        )
    if base > grid.x * grid.y:
        raise ValueError(f"expert_cache.slot_copy: {base} cores exceed the grid")
    return fp.program_descriptor(kernels, cbs)


def _check_group(sources, slots, pairs_by_device, columns):
    """``sources``: staging tensors (one spec); ``slots``: slot tensors (one spec); pairs ``(t, j, k, s)``: position
    ``j`` of ``sources[t]`` -> slot ``s`` of ``slots[k]`` (``(j, s)`` / ``(t, j, s)`` short forms: ``t = k = 0``)."""

    if not isinstance(sources, (list, tuple)):
        sources = [sources]
    if not isinstance(slots, (list, tuple)):
        slots = [slots]
    banks, staged = _shard_geometry(sources[0])
    slot_banks, width = _shard_geometry(slots[0])
    for source in sources:
        if tuple(source.shape) != tuple(sources[0].shape) or source.memory_config() != sources[0].memory_config():
            raise ValueError("expert_cache.slot_copy: the staging tensors differ in spec")
    for slot in slots:
        if tuple(slot.shape) != tuple(slots[0].shape) or slot.memory_config() != slots[0].memory_config():
            raise ValueError("expert_cache.slot_copy: the slot tensors of one group differ in spec")
    if banks != slot_banks or tuple(sources[0].shape)[3:] != tuple(slots[0].shape)[3:]:
        raise ValueError(f"expert_cache.slot_copy: staging {tuple(sources[0].shape)} and slot {tuple(slots[0].shape)} differ")
    if len(pairs_by_device) != columns:
        raise ValueError(f"expert_cache.slot_copy: {len(pairs_by_device)} pair lists for {columns} devices")
    clean = []
    for pairs in pairs_by_device:
        full = []
        for p in pairs:
            p = tuple(int(v) for v in p)
            full.append((0, p[0], 0, p[1]) if len(p) == 2 else (p[0], p[1], 0, p[2]) if len(p) == 3 else p)
        if any(not (0 <= t < len(sources) and 0 <= j < staged and 0 <= k < len(slots) and 0 <= s < width) for t, j, k, s in full):
            raise ValueError(f"expert_cache.slot_copy: pairs {full} outside the staging / slot tensors")
        if len({(k, s) for _, _, k, s in full}) != len(full):
            raise ValueError(f"expert_cache.slot_copy: a slot is written twice in {full}")
        if len({(t, j) for t, j, _, _ in full}) != len(full):
            raise ValueError(f"expert_cache.slot_copy: a staged expert is copied twice in {full}")
        clean.append(full)
    return list(sources), list(slots), clean


def slot_copy_groups(groups, *, cores_per_group: int = COPY_CORES_PER_GROUP) -> None:
    """Several copies in one mesh program: ``groups`` of ``(sources, slots, pairs_by_device)`` (see
    :func:`_check_group`); each group one kernel. Per core capacity: every staged expert of the group on every bank."""

    groups = list(groups)
    if not groups:
        return
    mesh = groups[0][1][0].device() if isinstance(groups[0][1], (list, tuple)) else groups[0][1].device()
    columns = int(mesh.shape[1])
    checked = [_check_group(sources, slots, pairs, columns) for sources, slots, pairs in groups]
    if not any(any(pairs) for _, _, pairs in checked):
        return
    capacity = max(-(-len(sources) * _shard_geometry(sources[0])[0] * _shard_geometry(sources[0])[1] // cores_per_group) for sources, _, _ in checked)
    mesh_program = ttnn.MeshProgramDescriptor()
    for d in range(columns):
        coordinate = ttnn.MeshCoordinate(0, d)
        mesh_program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = _copy_kernels(
            [(sources, slots, pairs[d]) for sources, slots, pairs in checked], mesh, cores_per_group, capacity
        )
    io = []  # a fixed tensor list per group shape (the addresses travel in the runtime args)
    for sources, slots, _ in checked:
        io.extend(sources)
        io.append(slots[0])
    fp.run_program(io, mesh_program)


def slot_copy(sources, slot, pairs_by_device: Sequence[Sequence[tuple]], *, cores_per_group: int = COPY_CORES_PER_GROUP):
    """On device ``d`` (mesh column ``d``), copy staged experts into slots of ``slot`` (one tensor or a list of one
    spec), on every DRAM bank. ``pairs_by_device[d]``: ``(j, s)``, ``(t, j, s)`` or ``(t, j, k, s)``: position ``j``
    of ``sources[t]`` -> slot ``s`` of ``slot[k]``. One mesh program (per-device runtime args); returns ``slot``."""

    slot_copy_groups([(sources, slot, pairs_by_device)], cores_per_group=cores_per_group)
    return slot


LIST_KERNEL = fp.kernel_source(NAME, "slot_copy_list.cpp")


class SlotCopier:
    """The upload copy with a fixed program: per group (one staging spec -> one slot spec, e.g. w0_w1 and w2) one
    kernel on ``cores_per_group`` cores reading its items from a device work list (``[rows, width]`` uint32, a row
    per core, per-device contents). Per upload the host writes the work list and replays the one cached program (no
    descriptor build, no runtime-arg patching). ``groups``: ``(staging tensors, a slot tensor of the slot spec)``."""

    def __init__(self, mesh, groups, *, cores_per_group: int = COPY_CORES_PER_GROUP) -> None:
        import numpy as np

        self.mesh = mesh
        self.columns = int(mesh.shape[1])
        self.cores_per_group = int(cores_per_group)
        self.groups = []
        for sources, slot_spec in groups:
            banks, staged = _shard_geometry(sources[0])
            slot_banks, width = _shard_geometry(slot_spec)
            if banks != slot_banks:
                raise ValueError("expert_cache.SlotCopier: staging and slot banks differ")
            capacity = -(-len(sources) * banks * staged // self.cores_per_group)
            self.groups.append(
                {
                    "sources": list(sources),
                    "slot_spec": slot_spec,
                    "banks": banks,
                    "staged": staged,
                    "width": width,
                    "run": run_pages_of(slot_spec),
                    "capacity": capacity,
                    "shape": tuple(slot_spec.shape),
                    "config": slot_spec.memory_config(),
                }
            )
        self.row_words = 1 + 4 * max(g["capacity"] for g in self.groups)
        self.row_words += (-self.row_words) % 16  # 64-byte rows
        self.rows = self.cores_per_group * len(self.groups)
        grid = mesh.compute_with_storage_grid_size()
        if self.rows > grid.x * grid.y:
            raise ValueError("expert_cache.SlotCopier: more cores than the grid")
        self.host = np.zeros((self.columns, self.rows, self.row_words), dtype=np.uint32)
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE

        torch_host = __import__("torch").from_numpy(self.host.view(np.int32).copy())
        self.list = ttnn.from_torch(
            torch_host.reshape(self.columns * self.rows, self.row_words),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 0)),
        )
        self.list_host = ttnn.from_device(self.list)
        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _writable_bytes

        self.views = [
            _writable_bytes(
                np.from_dlpack(self.list_host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d)))
            ).numpy().view(np.uint32).reshape(self.rows, self.row_words)
            for d in range(self.columns)
        ]
        self.descriptor = self._build(grid)

    def _build(self, grid):
        mesh_program = ttnn.MeshProgramDescriptor()
        for d in range(self.columns):
            kernels, cbs = [], []
            for g, group in enumerate(self.groups):
                cores, runtime = [], []
                for i in range(self.cores_per_group):
                    row = g * self.cores_per_group + i
                    core = ttnn.CoreCoord(row // grid.y, row % grid.y)
                    cores.append(core)
                    runtime.append((core, [self.list.buffer_address(), row]))
                core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
                compile_args = [
                    group["run"],
                    BF4_TILE_BYTES,
                    COPY_CHUNK_BYTES,
                    self.row_words * 4,
                    *fp.accessor_args(group["sources"][0]),
                    *fp.accessor_args(group["slot_spec"]),
                    *fp.accessor_args(self.list),
                ]
                kernels.append(fp.reader_kernel(LIST_KERNEL, core_set, compile_args, runtime))
                total = self.row_words * 4 + 2 * COPY_CHUNK_BYTES
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=total,
                        core_ranges=core_set,
                        format_descriptors=[
                            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint16, page_size=total)
                        ],
                    )
                )
            coordinate = ttnn.MeshCoordinate(0, d)
            mesh_program[ttnn.MeshCoordinateRange(coordinate, coordinate)] = fp.program_descriptor(kernels, cbs)
        return mesh_program

    def copy(self, per_group) -> None:
        """``per_group[g]``: per device the items ``(t, j, slot tensor, s)``: position ``j`` of staging tensor ``t``
        -> slot ``s`` of ``slot tensor`` (of the group's slot spec)."""

        any_items = False
        for d in range(self.columns):
            self.views[d][:] = 0
        for g, group in enumerate(self.groups):
            for d, items in enumerate(per_group[g]):
                words = []
                for t, j, slot, s in items:
                    if tuple(slot.shape) != group["shape"] or slot.memory_config() != group["config"]:
                        raise ValueError("expert_cache.SlotCopier: a slot tensor of another spec")
                    if not (0 <= j < group["staged"] and 0 <= s < group["width"]):
                        raise ValueError(f"expert_cache.SlotCopier: item ({t}, {j}, {s}) out of range")
                    src_base = group["sources"][t].buffer_address()
                    dst_base = slot.buffer_address()
                    for b in range(group["banks"]):
                        words.append(
                            (src_base, (b * group["staged"] + j) * group["run"], dst_base, (b * group["width"] + s) * group["run"])
                        )
                if len(words) > group["capacity"] * self.cores_per_group:
                    raise ValueError("expert_cache.SlotCopier: more items than the work list holds")
                per, extra = divmod(len(words), self.cores_per_group)
                at = 0
                for i in range(self.cores_per_group):
                    n = per + (1 if i < extra else 0)
                    row = self.views[d][g * self.cores_per_group + i]
                    row[0] = n
                    for k, item in enumerate(words[at : at + n]):
                        row[1 + 4 * k : 5 + 4 * k] = item
                    at += n
                any_items = any_items or bool(words)
        if not any_items:
            return
        ttnn.copy_host_to_device_tensor(self.list_host, self.list, cq_id=0)
        io = [self.list]
        for group in self.groups:
            io.extend(group["sources"])
        io.append(self.groups[0]["slot_spec"])
        fp.run_program(io, self.descriptor)

    def close(self) -> None:
        ttnn.deallocate(self.list)
