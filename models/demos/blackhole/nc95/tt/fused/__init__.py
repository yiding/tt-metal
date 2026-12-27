# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused kernels: a thin layer over ``ttnn.generic_op`` (adapted from qwen38_flash_next/ttnn/fused/program.py,
the parts nc95 needs; that file is unchanged).

A fused kernel is one program: kernel sources under ``tt/fused/<name>/kernels/*.cpp`` (paths relative to the
workspace root, which must be the CWD: ``runtime.require_kernel_root``), circular buffers, semaphores and per-core
runtime args described from Python.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import ttnn

TILE = 32
KERNEL_ROOT = "models/demos/blackhole/nc95/tt/fused"
REPO_ROOT = Path(__file__).resolve().parents[6]


def kernel_source(name: str, file: str) -> str:
    rel = f"{KERNEL_ROOT}/{name}/kernels/{file}"
    if not (REPO_ROOT / rel).is_file():
        raise FileNotFoundError(f"fused kernel source {rel} is absent under {REPO_ROOT}")
    return rel


@dataclass(frozen=True)
class CoreWork:
    core: ttnn.CoreCoord
    index: int


def grid_cores(mesh, count: int | None = None) -> list[CoreWork]:
    """The first ``count`` cores of the compute grid in column-major order (all when None)."""
    g = mesh.compute_with_storage_grid_size()
    return list(_grid_cores(g.y, g.x * g.y if count is None else min(count, g.x * g.y)))


@functools.lru_cache(maxsize=None)  # a few numbers of cores in a process; making 110 of them takes the host 25 us, and each launch asks
def _grid_cores(rows: int, n: int) -> tuple[CoreWork, ...]:
    return tuple(CoreWork(ttnn.CoreCoord(i // rows, i % rows), i) for i in range(n))


def core_ranges(work, mesh) -> ttnn.CoreRangeSet:
    """Column-major prefix of the grid as at most two CoreRanges."""
    g = mesh.compute_with_storage_grid_size()
    cols, rest = divmod(len(work), g.y)
    ranges = []
    if cols:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cols - 1, g.y - 1)))
    if rest:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(cols, 0), ttnn.CoreCoord(cols, rest - 1)))
    return ttnn.CoreRangeSet(ranges)


def accessor_args(tensor) -> list[int]:
    return list(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())


def cb(index: int, dtype, page_bytes: int, pages: int, cores) -> ttnn.CBDescriptor:
    return ttnn.CBDescriptor(
        total_size=pages * page_bytes,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _kernel(source, cores, ct_args, rt_args, defines, config, named):
    return ttnn.KernelDescriptor(
        kernel_source=source,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=[int(a) for a in ct_args],
        named_compile_time_args=[(str(k), int(v)) for k, v in dict(named).items()],
        defines=list(defines),
        runtime_args=[(c, [int(a) for a in args]) for c, args in rt_args],
        config=config,
    )


def reader(source, cores, ct_args, rt_args, defines=(), named=()):
    return _kernel(source, cores, ct_args, rt_args, defines, ttnn.ReaderConfigDescriptor(), named)


def writer(source, cores, ct_args, rt_args, defines=(), named=()):
    return _kernel(source, cores, ct_args, rt_args, defines, ttnn.WriterConfigDescriptor(), named)


CB_COUNT = 64


def compute(source, cores, ct_args=(), rt_args=(), defines=(), named=(), *, fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest=True, unpack_to_dest_fp32=(), full_sync=False):
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32_dest,
                                       dst_full_sync_en=full_sync, bfp8_pack_precise=False)
    if unpack_to_dest_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * CB_COUNT
        for i in unpack_to_dest_fp32:
            modes[int(i)] = ttnn.UnpackToDestMode.UnpackToDestFp32
        vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
            ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None)
        cfg.unpack_to_dest_mode = vector(modes) if vector else modes
    return _kernel(source, cores, ct_args, rt_args, defines, cfg, named)


def program(kernels, cbs=(), semaphores=()):
    return ttnn.ProgramDescriptor(kernels=list(kernels), semaphores=list(semaphores), cbs=list(cbs))


def allocate(shape, dtype, layout, mesh):
    return ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, mesh, ttnn.DRAM_MEMORY_CONFIG)


def run(io_tensors, descriptor):
    """generic_op over the mesh (the same program on every card); inputs first, outputs last; returns the last."""
    return ttnn.generic_op(list(io_tensors), descriptor)
