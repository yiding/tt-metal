# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mtp_mixer`` (D45): the MTP input mixer (``ttnn/mtp.py`` ``Qwen38TTNNMTPInput``) as fused programs, TP2.

The mixer is ``fc_embedding(rms(e)) + fc_hidden(rms(h))`` per branch, with ``e`` the embedding row(s) ``[1,1,R,1280]``
and ``h`` the hidden residual ``[1,4,R,1280]`` (hidden-sharded, local 1280 of 2560); the hidden RMS runs over all four
branches' 10240 values, its statistics in two 2560-wide chunks per device.  Both forms the drafter runs have the same
tiles: the 1-row form (``R = 1``, row 0 of each tile) and the 32-row form (``R = 32``).  Tile ``b * 40 + c`` of the
residual is branch ``b``'s local column tile ``c``, which is the flattened row's tile ``b * 40 + c`` as well.

Bitwise mode (the default) keeps the chain's arithmetic:

* **P1** (local, three cores): per RMS chunk (the embedding's 40 tiles, the hidden's tiles 0-79 and 80-159) the
  statistics tile of ``rmsnorm_pre_allgather.cpp`` (bf16 input, 32-bit dest): x*x on the FPU packed fp32, then the AVG
  row reduce (Fast) of the tiles in order on one core.  The readers also copy the raw input tiles, unchanged, into one
  bf16 staging tensor: tiles 0-39 the embedding, 40-199 the residual, 200-205 the three fp32 statistics tiles as two bf16
  pages each (their bytes).
* **one all-gather** of the staging tensor (dim 3): every device holds both devices' raw inputs and statistics.
* **P2**: every device normalises the full 2560-wide embedding and residual rows (rmsnorm_post_allgather_metal2's LLK
  sequence: AVG row reduce of the gathered statistics, + eps, rsqrt, x * rsqrt (column broadcast), * gamma (row
  broadcast)), then its 1280 local output columns of both column-parallel fc linears with the whole K in order per output
  tile in the 32-bit dest (the DRAM-sharded / interleaved linear's K order), packed bf16, and the bf16 add on a 16-bit
  dest (binary_ng's bf16 add).

Notes: ``2026-12-04 - q38fn d45 fused mtp input mixer``.
"""

from __future__ import annotations

import struct

import ttnn

from .. import program as fp

NAME = "mtp_mixer"
BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE = fp.TILE
TP = 2  # the only admitted width
BRANCHES = 4
HIDDEN = 2560
LOCAL_HIDDEN = HIDDEN // TP  # 1280
LOCAL_TILES = LOCAL_HIDDEN // TILE  # 40 local column tiles per row (embedding / one branch)
CHUNK_TILES = HIDDEN // TILE  # 80: one RMS chunk (2560 wide) of the flattened residual
CHUNKS = BRANCHES * LOCAL_TILES // CHUNK_TILES  # 2 hidden RMS chunks per device
EMBED_STAGE = 0  # staging tile of the embedding's first tile
RESIDUAL_STAGE = LOCAL_TILES  # 40
STATS_STAGE = RESIDUAL_STAGE + BRANCHES * LOCAL_TILES  # 200
STATS_TILES = 1 + CHUNKS  # 3 fp32 statistics tiles: embedding, hidden chunk 0, hidden chunk 1
STAGE_TILES = STATS_STAGE + 2 * STATS_TILES  # 206 bf16 pages per device
TILE_BF16 = fp.TILE_BYTES[BF16]
TILE_FP32 = fp.TILE_BYTES[FP32]
NONE_CB = 0xFF

READ_TILES = fp.kernel_source(NAME, "read_tiles.cpp")
WRITE_TILES = fp.kernel_source(NAME, "write_tiles.cpp")
STATS_COMPUTE = fp.kernel_source(NAME, "stats_compute.cpp")


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _expect(tensor, shape: tuple[int, ...], label: str) -> None:
    if (
        tuple(tensor.shape) != shape
        or tuple(tensor.padded_shape)[2] != TILE
        or tensor.dtype != BF16
        or tensor.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(
            f"mtp_mixer {label} must be TILE bfloat16 {shape} (one row tile), got {tensor.layout} {tensor.dtype} "
            f"{tuple(tensor.shape)} padded {tuple(tensor.padded_shape)}"
        )


def input_rows(embedding, residual) -> int:
    """The row count R (1 or 32) of a mixer call's ``[1,1,R,1280]`` embedding and ``[1,4,R,1280]`` residual."""

    rows = tuple(embedding.shape)[2]
    if rows not in (1, TILE):
        raise ValueError(f"mtp_mixer takes 1 or {TILE} rows, got {rows}")
    _expect(embedding, (1, 1, rows, LOCAL_HIDDEN), "embedding")
    _expect(residual, (1, BRANCHES, rows, LOCAL_HIDDEN), "residual")
    return rows


# ---------------------------------------------------------------- P1: statistics and staging


def _stats_jobs() -> list[tuple[int, object, int, int, int]]:
    """(core x, source, first source tile, tiles, staging tile of the copy) per RMS chunk; source 0 embedding, 1 residual."""

    jobs = [(0, 0, 0, LOCAL_TILES, EMBED_STAGE)]
    for chunk in range(CHUNKS):
        first = chunk * CHUNK_TILES
        jobs.append((1 + chunk, 1, first, CHUNK_TILES, RESIDUAL_STAGE + first))
    return jobs


def build_p1(embedding, residual, staging):
    """P1's program: three cores (0..2, 0), each one RMS chunk's statistics tile and its raw tiles' copy."""

    kernels, cbs = [], []
    for x, source, first, tiles, stage in _stats_jobs():
        tensor = (embedding, residual)[source]
        core = ttnn.CoreCoord(x, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        cbs += [
            fp.cb_descriptor(0, BF16, TILE_BF16, tiles, cores),
            fp.cb_descriptor(1, FP32, TILE_FP32, 1, cores),
            fp.cb_descriptor(2, FP32, TILE_FP32, tiles, cores),
            fp.cb_descriptor(16, FP32, TILE_FP32, 1, cores),
        ]
        kernels.append(
            fp.reader_kernel(
                READ_TILES,
                cores,
                [0, 1, 1, *fp.accessor_args(tensor), *fp.accessor_args(staging)],
                [(core, [tensor.buffer_address(), first, tiles, 8, _bits(1.0), staging.buffer_address(), stage])],
            )
        )
        kernels.append(fp.compute_kernel(STATS_COMPUTE, cores, [tiles], fp32_dest=True))
        stats_page = STATS_STAGE + 2 * (x)
        kernels.append(
            fp.writer_kernel(
                WRITE_TILES,
                cores,
                [16, 2, *fp.accessor_args(staging)],
                [(core, [staging.buffer_address(), stats_page, 1, 1])],
            )
        )
    return fp.program_descriptor(kernels, cbs=cbs)


def allocate_staging(mesh):
    return fp.allocate((1, 1, TILE, STAGE_TILES * TILE), BF16, ttnn.TILE_LAYOUT, mesh)


def p1(embedding, residual, staging=None):
    """Run P1: returns the local staging tensor ``[1,1,32,206*32]`` bf16 (per device; stamped hidden-sharded on dim 3)."""

    input_rows(embedding, residual)
    mesh = embedding.device()
    staging = allocate_staging(mesh) if staging is None else staging
    meta = fp.program_meta(NAME, "p1", outputs=((staging, 3),))
    return fp.run_program([embedding, residual, staging], build_p1(embedding, residual, staging), meta=meta)


__all__ = ["NAME", "STAGE_TILES", "STATS_STAGE", "build_p1", "input_rows", "p1"]
