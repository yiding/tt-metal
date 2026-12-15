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
from ..registry import BITWISE, ULP, FusedKernel, register
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.manifests import UnsupportedModelDims

NAME = "mtp_mixer"
BF16, FP32, BF8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE = fp.TILE
TP = 2  # the only admitted width
BRANCHES = DIMS.residual_branches
HIDDEN = DIMS.hidden_size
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


def stage_tiles(split: int = 1) -> int:
    """Staging pages per device: the 200 raw tiles, then 3 x ``split`` fp32 statistics tiles as page pairs."""

    return STATS_STAGE + 2 * STATS_TILES * split


def _stats_jobs(split: int = 1) -> list[tuple[int, int, int, int, int]]:
    """(statistics slot, source, first source tile, tiles, staging tile of the copy) per P1 core; source 0 embedding,
    1 residual.  Slot ``g * split + s`` is group g's (embedding, hidden chunk 0, 1) part s; split 1 (bitwise) reduces
    each group on one core, a fast-mode split > 1 reduces ``split`` consecutive parts whose partial sums the post's row
    reduce adds (a different order: not bitwise)."""

    groups = [(0, 0, LOCAL_TILES, EMBED_STAGE)]
    for chunk in range(CHUNKS):
        first = chunk * CHUNK_TILES
        groups.append((1, first, CHUNK_TILES, RESIDUAL_STAGE + first))
    jobs = []
    for g, (source, first, tiles, stage) in enumerate(groups):
        for s, (start, n) in enumerate(_split(tiles, split)):
            jobs.append((g * split + s, source, first + start, n, stage + start))
    return jobs


def build_p1(embedding, residual, staging, split: int = 1):
    """P1's program: one core per statistics slot (3 x split, row-major from (0, 0)), each its part's statistics tile and
    its raw tiles' copy."""

    kernels, cbs = [], []
    grid_x = embedding.device().compute_with_storage_grid_size().x
    for slot, source, first, tiles, stage in _stats_jobs(split):
        tensor = (embedding, residual)[source]
        core = ttnn.CoreCoord(slot % grid_x, slot // grid_x)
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
                [(core, [tensor.buffer_address(), first, tiles, _batch(tiles), _bits(1.0), staging.buffer_address(), stage])],
            )
        )
        kernels.append(fp.compute_kernel(STATS_COMPUTE, cores, [tiles], fp32_dest=True))
        stats_page = STATS_STAGE + 2 * slot
        kernels.append(
            fp.writer_kernel(
                WRITE_TILES,
                cores,
                [16, 2, *fp.accessor_args(staging)],
                [(core, [staging.buffer_address(), stats_page, 1, 1])],
            )
        )
    return fp.program_descriptor(kernels, cbs=cbs)


def _batch(tiles: int) -> int:
    return max(b for b in (1, 2, 4, 5, 8) if tiles % b == 0)


def allocate_staging(mesh, split: int = 1):
    return fp.allocate((1, 1, TILE, stage_tiles(split) * TILE), BF16, ttnn.TILE_LAYOUT, mesh)


def p1(embedding, residual, staging=None, split: int = 1):
    """Run P1: returns the local staging tensor ``[1,1,32,stage_tiles*32]`` bf16 (per device; stamped hidden-sharded on
    dim 3)."""

    input_rows(embedding, residual)
    mesh = embedding.device()
    staging = allocate_staging(mesh, split) if staging is None else staging
    meta = fp.program_meta(NAME, "p1", outputs=((staging, 3),))
    tensors = (embedding, residual, staging)
    key = ("mtp_mixer.p1", split, *(fp.tensor_key(t) for t in tensors))
    return fp.launch(key, lambda *args: build_p1(*args, split=split), tensors, meta=meta)


# ---------------------------------------------------------------- P2: normalise, project, add

NORM_READER = fp.kernel_source(NAME, "norm_reader.cpp")
NORM_COMPUTE = fp.kernel_source(NAME, "norm_compute.cpp")
NORM_WRITER = fp.kernel_source(NAME, "norm_writer.cpp")
MM_READER = fp.kernel_source(NAME, "mm_reader.cpp")
MM_COMPUTE = fp.kernel_source(NAME, "mm_compute.cpp")
MM_WRITER = fp.kernel_source(NAME, "mm_writer.cpp")
ADD_READER = fp.kernel_source(NAME, "add_reader.cpp")
ADD_COMPUTE = fp.kernel_source(NAME, "add_compute.cpp")
ADD_WRITER = fp.kernel_source(NAME, "add_writer.cpp")
NORM_PACK_READER = fp.kernel_source(NAME, "norm_pack_reader.cpp")
ADD_PACK_WRITER = fp.kernel_source(NAME, "add_pack_writer.cpp")

K_TILES = HIDDEN // TILE  # 80: the fc's K (the full 2560) in tiles
N_TILES = LOCAL_TILES  # 40 local output column tiles per device
GAMMA_SHAPE = (1, 1 + BRANCHES, 1, HIDDEN)  # embedding gamma, then each branch's hidden gamma (fp32, replicated)
EPS = 1e-6
NORM_BATCH = 4  # the post's block: 4 tiles fill the 32-bit dest (half sync)
WEIGHT_BATCH = 8
GRID_ROWS = 10  # the worker grid's rows (the norm cores take every row of their columns)
MM_WIDTH, ADD_WIDTH = 4, 2  # E / H matmul rectangles 4 x RECT_ROWS (one output column per core), add cores 2 x RECT_ROWS
ADD_COLUMNS = 2  # output columns per add core
# The matmul and add rectangles' rows: the local output columns over the rectangles' widths (first model: 40 / 4 = 10,
# the whole grid height).
RECT_ROWS = N_TILES // MM_WIDTH
if RECT_ROWS * MM_WIDTH != N_TILES or RECT_ROWS * ADD_WIDTH * ADD_COLUMNS != N_TILES or RECT_ROWS > GRID_ROWS:
    raise UnsupportedModelDims(
        f"mtp_mixer: {N_TILES} local output tiles do not fill {MM_WIDTH}- / {ADD_WIDTH}-column rectangles of at most "
        f"{GRID_ROWS} rows"
    )
SEM_E, SEM_H, SEM_ADD = 0, 1, 2
CB_ACT, CB_H, CB_E = 24, 26, 27
# The groups' RMS statistics in the gathered staging tensor (the first page of each fp32 tile's pair) and the post's
# reduce factor (logical width x devices): the embedding [dev0, dev1] over 1280 x 2, the hidden chunks [dev0 c0, dev0
# c1, dev1 c0, dev1 c1] over 2560 x 4.
def e_stats(split: int = 1) -> tuple[int, ...]:
    return tuple(d * stage_tiles(split) + STATS_STAGE + 2 * s for d in range(TP) for s in range(split))


def r_stats(split: int = 1) -> tuple[int, ...]:
    return tuple(
        d * stage_tiles(split) + STATS_STAGE + 2 * ((1 + c) * split + s)
        for d in range(TP)
        for c in range(CHUNKS)
        for s in range(split)
    )


E_STATS, R_STATS = e_stats(), r_stats()
E_REDUCE_FACTOR = LOCAL_HIDDEN * TP
R_REDUCE_FACTOR = CHUNK_TILES * TILE * TP * CHUNKS


def _one(core) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


def _rect(x0: int, width: int) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x0 + width - 1, RECT_ROWS - 1))]
    )


def _union(*sets) -> ttnn.CoreRangeSet:
    ranges = []
    for s in sets:
        ranges += list(s.ranges())
    return ttnn.CoreRangeSet(ranges)


def _split(count: int, parts: int) -> list[tuple[int, int]]:
    base, extra = divmod(count, parts)
    out, start = [], 0
    for i in range(parts):
        n = base + (1 if i < extra else 0)
        out.append((start, n))
        start += n
    return out


def norm_jobs(norm_cores: int, split: int = 1) -> list[tuple[str, int, int, int, int]]:
    """(group, first staging page, count, first gamma page, act CB tile) per norm core, E group first.

    The 400 tiles come in 40-tile blocks of consecutive staging pages (the embedding per device, each branch per device);
    each core takes a slice of one block: norm_cores // 5 cores (even) for the embedding's 2 blocks, the rest (a multiple
    of 8) for the hidden's 8."""

    e_cores = max(TP, (norm_cores // 5) // TP * TP)
    r_cores = (norm_cores - e_cores) // (BRANCHES * TP) * (BRANCHES * TP)
    if r_cores == 0:
        raise RuntimeError(f"mtp_mixer needs at least {TP + BRANCHES * TP} norm cores, the grid has {norm_cores}")
    jobs = []
    for d in range(TP):
        for start, n in _split(LOCAL_TILES, e_cores // TP):
            k = d * LOCAL_TILES + start
            jobs.append(("e", d * stage_tiles(split) + EMBED_STAGE + start, n, k, k))
    for b in range(BRANCHES):
        for d in range(TP):
            for start, n in _split(LOCAL_TILES, r_cores // (BRANCHES * TP)):
                k = d * LOCAL_TILES + start
                page = d * stage_tiles(split) + RESIDUAL_STAGE + b * LOCAL_TILES + start
                jobs.append(("r", page, n, (1 + b) * K_TILES + k, b * K_TILES + k))
    return jobs


_LAYOUTS = fp.MeshCache()


def layout(mesh) -> tuple[int, int, int, list[int]]:
    """(E rectangle x, H rectangle x, add x, norm columns): the two matmul rectangles on logical columns whose NoC x are
    contiguous (multicast targets; Blackhole's worker columns jump over the DRAM columns), the add columns next, every
    other column normalises."""

    cached = _LAYOUTS.get(mesh)
    if cached is None:
        grid = mesh.compute_with_storage_grid_size()
        if grid.y != GRID_ROWS:
            raise RuntimeError(f"mtp_mixer P2 wants a {GRID_ROWS}-row grid, got {grid.x}x{grid.y}")
        xs = [_noc(mesh, x, 0)[0] for x in range(grid.x)]
        free = list(range(grid.x))
        rects = []
        for _ in range(2):
            for start in free:
                span = list(range(start, start + MM_WIDTH))
                if all(x in free for x in span) and all(xs[x + 1] == xs[x] + 1 for x in span[:-1]):
                    rects.append(start)
                    free = [x for x in free if x not in span]
                    break
            else:
                raise RuntimeError(f"mtp_mixer P2: no NoC-contiguous {MM_WIDTH}-column rectangle left (NoC x {xs})")
        if len(free) < ADD_WIDTH + 1:
            raise RuntimeError(f"mtp_mixer P2: grid {grid.x}x{grid.y} leaves {len(free)} columns for add and norm cores")
        add_x = free[0]
        if free[1] != add_x + 1:
            raise RuntimeError(f"mtp_mixer P2: add columns {free[:2]} are not adjacent")
        cached = _LAYOUTS.put(mesh, (rects[0], rects[1], add_x, free[ADD_WIDTH:]))
    return cached


def _noc(mesh, x: int, y: int) -> tuple[int, int]:
    core = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    return int(core.x), int(core.y)


def _noc_rect(mesh, x0: int, width: int) -> list[int]:
    a, b = _noc(mesh, x0, 0), _noc(mesh, x0 + width - 1, RECT_ROWS - 1)
    rect = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
    if (rect[2] - rect[0] + 1) * (rect[3] - rect[1] + 1) != width * RECT_ROWS:
        raise RuntimeError(f"mtp_mixer P2: logical columns {x0}..{x0 + width - 1} are not a NoC rectangle: {rect}")
    return rect


def build_p2(gathered, gamma, fc_embedding, fc_hidden, output, *, fidelity, debug=None, split: int = 1):
    """P2's program on the full grid; ``debug`` = (normalised [1,5,32,2560] bf16, projected [1,5,32,1280] bf16) tensors
    the stage test reads (None in service)."""

    mesh = gathered.device()
    grid = mesh.compute_with_storage_grid_size()
    E_MM_X, H_MM_X, ADD_X, norm_columns = layout(mesh)
    norm_coords = [ttnn.CoreCoord(x, y) for x in norm_columns for y in range(GRID_ROWS)]
    jobs = norm_jobs(len(norm_coords), split)
    norm_coords = norm_coords[: len(jobs)]
    e_norm = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, j in zip(norm_coords, jobs) if j[0] == "e"])
    r_norm = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, j in zip(norm_coords, jobs) if j[0] == "r"])
    all_norm = _union(e_norm, r_norm)
    e_mm, h_mm, adders = _rect(E_MM_X, MM_WIDTH), _rect(H_MM_X, MM_WIDTH), _rect(ADD_X, ADD_WIDTH)
    everything = _union(all_norm, e_mm, h_mm, adders)
    dbg_norm, dbg_proj = debug if debug is not None else (output, output)
    flag = 1 if debug is not None else 0

    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, 2 * NORM_BATCH, all_norm),
        fp.cb_descriptor(1, FP32, TILE_FP32, len(r_stats(split)), all_norm),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, all_norm),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, all_norm),
        fp.cb_descriptor(4, FP32, TILE_FP32, 2 * NORM_BATCH, all_norm),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, all_norm),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, all_norm),
        fp.cb_descriptor(7, FP32, TILE_FP32, 2 * NORM_BATCH, all_norm),
        fp.cb_descriptor(16, BF16, TILE_BF16, 2 * NORM_BATCH, all_norm),
        # the multicast landing blocks: one address over the producers and the rectangle
        fp.cb_descriptor(CB_ACT, BF16, TILE_BF16, K_TILES, _union(e_norm, e_mm)),
        fp.cb_descriptor(CB_ACT, BF16, TILE_BF16, BRANCHES * K_TILES, _union(r_norm, h_mm)),
        fp.cb_descriptor(1, fc_embedding.dtype, fp.TILE_BYTES[fc_embedding.dtype], K_TILES, _union(e_mm, h_mm)),
        fp.cb_descriptor(16, BF16, TILE_BF16, BRANCHES, _union(e_mm, h_mm)),
        fp.cb_descriptor(CB_H, BF16, TILE_BF16, ADD_COLUMNS * BRANCHES, _union(h_mm, adders)),
        fp.cb_descriptor(CB_E, BF16, TILE_BF16, ADD_COLUMNS, _union(e_mm, adders)),
        fp.cb_descriptor(16, BF16, TILE_BF16, ADD_COLUMNS * BRANCHES, adders),
    ]
    semaphores = [fp.semaphore_descriptor(s, everything, 0) for s in (SEM_E, SEM_H, SEM_ADD)]
    kernels = []
    eps_bits = _bits(EPS)
    for group, cores, stats, factor in (
        ("e", e_norm, e_stats(split), E_REDUCE_FACTOR),
        ("r", r_norm, r_stats(split), R_REDUCE_FACTOR),
    ):
        mine = [(c, j) for c, j in zip(norm_coords, jobs) if j[0] == group]
        rect = _noc_rect(mesh, E_MM_X if group == "e" else H_MM_X, 4)
        kernels.append(
            fp.reader_kernel(
                NORM_READER,
                cores,
                [0, 1, 4, 2, 3, factor, len(stats), NORM_BATCH, *fp.accessor_args(gathered), *fp.accessor_args(gamma)],
                [
                    (c, [gathered.buffer_address(), gamma.buffer_address(), eps_bits, page, n, g, *stats])
                    for c, (_, page, n, g, _) in mine
                ],
            )
        )
        kernels.append(
            fp.compute_kernel(
                NORM_COMPUTE,
                cores,
                [len(stats), NORM_BATCH],
                [(c, [n]) for c, (_, _, n, _, _) in mine],
                fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest=True,
            )
        )
        kernels.append(
            fp.writer_kernel(
                NORM_WRITER,
                cores,
                [16, CB_ACT, SEM_E if group == "e" else SEM_H, NORM_BATCH, flag, *fp.accessor_args(dbg_norm)],
                [(c, [n, act, *rect, dbg_norm.buffer_address(), act if group == "e" else K_TILES + act]) for c, (_, _, n, _, act) in mine],
            )
        )
    e_senders = sum(1 for j in jobs if j[0] == "e")
    r_senders = len(jobs) - e_senders
    for which, rect_x, weight, m_tiles, senders, sem, add_cb in (
        ("e", E_MM_X, fc_embedding, 1, e_senders, SEM_E, CB_E),
        ("h", H_MM_X, fc_hidden, BRANCHES, r_senders, SEM_H, CB_H),
    ):
        cores = _rect(rect_x, 4)
        columns = [(ttnn.CoreCoord(rect_x + n // RECT_ROWS, n % RECT_ROWS), n) for n in range(N_TILES)]
        kernels.append(
            fp.reader_kernel(
                MM_READER,
                cores,
                [1, CB_ACT, m_tiles * K_TILES, sem, senders, K_TILES, WEIGHT_BATCH, N_TILES, *fp.accessor_args(weight)],
                [(c, [weight.buffer_address(), n]) for c, n in columns],
            )
        )
        kernels.append(
            fp.compute_kernel(MM_COMPUTE, cores, [K_TILES, m_tiles, WEIGHT_BATCH], fidelity=fidelity, fp32_dest=True)
        )
        runtime = []
        for c, n in columns:
            a = n // ADD_COLUMNS
            ax, ay = _noc(mesh, ADD_X + a // RECT_ROWS, a % RECT_ROWS)
            runtime.append(
                (c, [ax, ay, (n % ADD_COLUMNS) * m_tiles, dbg_proj.buffer_address(), n if which == "e" else N_TILES + n, N_TILES])
            )
        kernels.append(
            fp.writer_kernel(
                MM_WRITER,
                cores,
                [16, add_cb, SEM_ADD, m_tiles, flag, *fp.accessor_args(dbg_proj)],
                runtime,
            )
        )
    kernels.append(fp.reader_kernel(ADD_READER, adders, [CB_H, CB_E, ADD_COLUMNS * BRANCHES, ADD_COLUMNS, SEM_ADD, 2 * ADD_COLUMNS], []))
    kernels.append(fp.compute_kernel(ADD_COMPUTE, adders, [ADD_COLUMNS, BRANCHES], fp32_dest=False))
    kernels.append(
        fp.writer_kernel(
            ADD_WRITER,
            adders,
            [16, ADD_COLUMNS, BRANCHES, N_TILES, *fp.accessor_args(output)],
            [
                (ttnn.CoreCoord(ADD_X + a // RECT_ROWS, a % RECT_ROWS), [output.buffer_address(), a * ADD_COLUMNS])
                for a in range(N_TILES // ADD_COLUMNS)
            ],
        )
    )
    return fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores)


# ---------------------------------------------------------------- P2, packed rows form (MT1)
# With R <= PACK_SLOT live token rows (the draft's 1-row form, the verify tail's R = 5, a 2-lane batch draft) the four
# branches' rows share one tile: row b * PACK_SLOT + r = branch b's row r.  The hidden fc then runs M = 1 tile instead
# of BRANCHES, and the norm cores multicast K_TILES hidden tiles instead of BRANCHES * K_TILES (the multicast into the
# matmul rectangles is P2's critical path: ~11-24 GB/s into 40 cores, validation/mt1).  The embedding's row r is
# replicated into the four slots, so its fc output already lines up with the packed hidden rows for the add.  Every op
# is per row (the post's row reduce, rsqrt, the column-broadcast reciprocal, the matmul's rows, the add), and the
# hidden gamma becomes an eltwise product with a packed gamma tile (``build_packed_gamma``), which equals the row
# broadcast bitwise; so each live row is bitwise the unpacked program's.  The output's padding rows [R, 32) are zero.
PACK_SLOT = 8
PACK_OUT_BATCH = 64  # the norm writer's multicast block: a core's whole slice in one multicast (>= any core's count)
CB_RAW, CB_ADD_SCRATCH = 8, 17


def packed_rows(rows: int, live_rows: int | None, split: int = 1) -> int | None:
    """The packed form's live rows R for a call (``rows`` 1 or 32, ``live_rows`` the caller's live-row count of a
    32-row tile), or None for the unpacked program."""

    if split != 1:
        return None
    r = 1 if rows == 1 else live_rows
    if r is None or not 1 <= r <= PACK_SLOT or BRANCHES * PACK_SLOT != TILE:
        return None
    return r


def packed_norm_jobs(norm_cores: int) -> list[tuple[str, int, int]]:
    """(group, first K tile, count) per norm core: the embedding's K_TILES replicated tiles on half the cores, the
    hidden's K_TILES packed tiles on the rest."""

    e_cores = norm_cores // 2
    jobs = [("e", start, n) for start, n in _split(K_TILES, e_cores) if n]
    jobs += [("r", start, n) for start, n in _split(K_TILES, norm_cores - e_cores) if n]
    return jobs


def build_packed_gamma(gamma):
    """The hidden gamma as packed tiles, ``[1, 1, 32, 2560]`` fp32 (replicated): row b * PACK_SLOT + r = branch b's
    gamma row, for every r < PACK_SLOT.  Init only (a host copy of the replicated ``[1, 5, 1, 2560]`` gamma)."""

    import torch

    host = ttnn.to_torch(ttnn.get_device_tensors(gamma)[0]).float().reshape(1 + BRANCHES, -1)[:, :HIDDEN]
    packed = host[1:].repeat_interleave(PACK_SLOT, dim=0).reshape(1, 1, BRANCHES * PACK_SLOT, HIDDEN)
    mesh = gamma.device()
    out = ttnn.from_torch(
        packed,
        dtype=FP32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    out.update_tensor_topology(gamma.tensor_topology())
    return out


def build_p2_packed(gathered, gamma, gamma_packed, fc_embedding, fc_hidden, output, *, fidelity, live_rows: int):
    """P2's packed rows program (``live_rows`` R <= PACK_SLOT); same grid layout as :func:`build_p2`."""

    mesh = gathered.device()
    E_MM_X, H_MM_X, ADD_X, norm_columns = layout(mesh)
    norm_coords = [ttnn.CoreCoord(x, y) for x in norm_columns for y in range(GRID_ROWS)]
    jobs = packed_norm_jobs(len(norm_coords))
    norm_coords = norm_coords[: len(jobs)]
    if max(n for _, _, n in jobs) > PACK_OUT_BATCH:
        raise RuntimeError(f"mtp_mixer packed P2: a norm core takes more than {PACK_OUT_BATCH} tiles")
    e_norm = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, j in zip(norm_coords, jobs) if j[0] == "e"])
    r_norm = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, j in zip(norm_coords, jobs) if j[0] == "r"])
    all_norm = _union(e_norm, r_norm)
    e_mm, h_mm, adders = _rect(E_MM_X, MM_WIDTH), _rect(H_MM_X, MM_WIDTH), _rect(ADD_X, ADD_WIDTH)
    everything = _union(all_norm, e_mm, h_mm, adders)
    out_pages = max(n for _, _, n in jobs)
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, 2 * NORM_BATCH, all_norm),
        fp.cb_descriptor(1, FP32, TILE_FP32, len(r_stats()), all_norm),
        fp.cb_descriptor(2, BF16, TILE_BF16, 1, all_norm),
        fp.cb_descriptor(3, BF16, TILE_BF16, 1, all_norm),
        fp.cb_descriptor(4, FP32, TILE_FP32, 2 * NORM_BATCH, all_norm),
        fp.cb_descriptor(5, FP32, TILE_FP32, 1, all_norm),
        fp.cb_descriptor(6, FP32, TILE_FP32, 1, all_norm),
        fp.cb_descriptor(7, FP32, TILE_FP32, 2 * NORM_BATCH, all_norm),
        fp.cb_descriptor(CB_RAW, BF16, TILE_BF16, BRANCHES * NORM_BATCH, all_norm),
        fp.cb_descriptor(16, BF16, TILE_BF16, out_pages, all_norm),
        # the multicast landing blocks: one address over the producers and the rectangle (K_TILES tiles each now)
        fp.cb_descriptor(CB_ACT, BF16, TILE_BF16, K_TILES, _union(all_norm, e_mm, h_mm)),
        fp.cb_descriptor(1, fc_embedding.dtype, fp.TILE_BYTES[fc_embedding.dtype], K_TILES, _union(e_mm, h_mm)),
        fp.cb_descriptor(16, BF16, TILE_BF16, 1, _union(e_mm, h_mm)),
        fp.cb_descriptor(CB_H, BF16, TILE_BF16, ADD_COLUMNS, _union(h_mm, adders)),
        fp.cb_descriptor(CB_E, BF16, TILE_BF16, ADD_COLUMNS, _union(e_mm, adders)),
        fp.cb_descriptor(16, BF16, TILE_BF16, ADD_COLUMNS, adders),
        fp.cb_descriptor(CB_ADD_SCRATCH, BF16, TILE_BF16, BRANCHES, adders),
    ]
    semaphores = [fp.semaphore_descriptor(s, everything, 0) for s in (SEM_E, SEM_H, SEM_ADD)]
    kernels = []
    eps_bits = _bits(EPS)
    for group, cores, stats, factor, stage, mode, g_tensor, g_base in (
        ("e", e_norm, e_stats(), E_REDUCE_FACTOR, EMBED_STAGE, 0, gamma, 0),
        ("r", r_norm, r_stats(), R_REDUCE_FACTOR, RESIDUAL_STAGE, 1, gamma_packed, 0),
    ):
        mine = [(c, j) for c, j in zip(norm_coords, jobs) if j[0] == group]
        rect = _noc_rect(mesh, E_MM_X if group == "e" else H_MM_X, 4)
        kernels.append(
            fp.reader_kernel(
                NORM_PACK_READER,
                cores,
                [
                    0, 1, 4, 2, 3, factor, len(stats), NORM_BATCH, CB_RAW, live_rows, mode, LOCAL_TILES,
                    stage_tiles(), stage, 2 * NORM_BATCH, *fp.accessor_args(gathered), *fp.accessor_args(g_tensor),
                ],
                [
                    (c, [gathered.buffer_address(), g_tensor.buffer_address(), eps_bits, k, n, g_base + k, *stats])
                    for c, (_, k, n) in mine
                ],
            )
        )
        kernels.append(
            fp.compute_kernel(
                NORM_COMPUTE,
                cores,
                [len(stats), NORM_BATCH],
                [(c, [n]) for c, (_, _, n) in mine],
                defines=(("MTP_PK_ELTWISE", "1"),) if mode == 1 else (),
                fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest=True,
            )
        )
        kernels.append(
            fp.writer_kernel(
                NORM_WRITER,
                cores,
                [16, CB_ACT, SEM_E if group == "e" else SEM_H, PACK_OUT_BATCH, 0, *fp.accessor_args(output)],
                [(c, [n, k, *rect, output.buffer_address(), 0]) for c, (_, k, n) in mine],
            )
        )
    e_senders = sum(1 for j in jobs if j[0] == "e")
    r_senders = len(jobs) - e_senders
    for which, rect_x, weight, senders, sem, add_cb in (
        ("e", E_MM_X, fc_embedding, e_senders, SEM_E, CB_E),
        ("h", H_MM_X, fc_hidden, r_senders, SEM_H, CB_H),
    ):
        cores = _rect(rect_x, 4)
        columns = [(ttnn.CoreCoord(rect_x + n // RECT_ROWS, n % RECT_ROWS), n) for n in range(N_TILES)]
        kernels.append(
            fp.reader_kernel(
                MM_READER,
                cores,
                [1, CB_ACT, K_TILES, sem, senders, K_TILES, WEIGHT_BATCH, N_TILES, *fp.accessor_args(weight)],
                [(c, [weight.buffer_address(), n]) for c, n in columns],
            )
        )
        kernels.append(fp.compute_kernel(MM_COMPUTE, cores, [K_TILES, 1, WEIGHT_BATCH], fidelity=fidelity, fp32_dest=True))
        runtime = []
        for c, n in columns:
            a = n // ADD_COLUMNS
            ax, ay = _noc(mesh, ADD_X + a // RECT_ROWS, a % RECT_ROWS)
            runtime.append((c, [ax, ay, n % ADD_COLUMNS, output.buffer_address(), 0, N_TILES]))
        kernels.append(
            fp.writer_kernel(MM_WRITER, cores, [16, add_cb, SEM_ADD, 1, 0, *fp.accessor_args(output)], runtime)
        )
    kernels.append(fp.reader_kernel(ADD_READER, adders, [CB_H, CB_E, ADD_COLUMNS, ADD_COLUMNS, SEM_ADD, 2 * ADD_COLUMNS], []))
    kernels.append(fp.compute_kernel(ADD_COMPUTE, adders, [ADD_COLUMNS, 1], fp32_dest=False))
    kernels.append(
        fp.writer_kernel(
            ADD_PACK_WRITER,
            adders,
            [16, ADD_COLUMNS, BRANCHES, N_TILES, CB_ADD_SCRATCH, live_rows, *fp.accessor_args(output)],
            [
                (ttnn.CoreCoord(ADD_X + a // RECT_ROWS, a % RECT_ROWS), [output.buffer_address(), a * ADD_COLUMNS])
                for a in range(N_TILES // ADD_COLUMNS)
            ],
        )
    )
    return fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores)


def p2(
    gathered,
    gamma,
    fc_embedding,
    fc_hidden,
    rows: int,
    *,
    fidelity,
    debug=None,
    split: int = 1,
    gamma_packed=None,
    live_rows: int | None = None,
):
    """Run P2: the mixer output ``[1, 4, rows, 1280]`` bf16 (hidden-sharded) from the gathered staging tensor.  With
    ``gamma_packed`` (:func:`build_packed_gamma`) and at most PACK_SLOT live rows (``rows`` 1, or ``live_rows``) the
    packed rows program runs (MT1); the debug views keep the unpacked program."""

    mesh = gathered.device()
    output = fp.allocate((1, BRANCHES, rows, LOCAL_HIDDEN), BF16, ttnn.TILE_LAYOUT, mesh)
    meta = fp.program_meta(NAME, "p2", outputs=((output, 3),))
    packed = packed_rows(rows, live_rows, split) if gamma_packed is not None and debug is None else None
    if packed is not None:
        tensors = (gathered, gamma, gamma_packed, fc_embedding, fc_hidden, output)
        key = ("mtp_mixer.p2_packed", packed, str(fidelity), *(fp.tensor_key(t) for t in tensors))
        build = lambda g, ga, gp, fe, fh, o: build_p2_packed(  # noqa: E731
            g, ga, gp, fe, fh, o, fidelity=fidelity, live_rows=packed
        )
        return fp.launch(key, build, tensors, meta=meta)
    if debug is not None:
        descriptor = build_p2(gathered, gamma, fc_embedding, fc_hidden, output, fidelity=fidelity, debug=debug, split=split)
        return fp.run_program([gathered, gamma, fc_embedding, fc_hidden, *debug, output], descriptor, meta=meta)
    tensors = (gathered, gamma, fc_embedding, fc_hidden, output)
    key = ("mtp_mixer.p2", split, str(fidelity), *(fp.tensor_key(t) for t in tensors))
    build = lambda g, ga, fe, fh, o: build_p2(g, ga, fe, fh, o, fidelity=fidelity, split=split)  # noqa: E731
    return fp.launch(key, build, tensors, meta=meta)




# ---------------------------------------------------------------- the whole mixer


def build_gamma(embedding_norm_scale, hidden_norm_scale, all_gather):
    """The replicated fp32 gamma P2 reads, ``[1, 5, 1, 2560]``: the embedding's (``1 + w``), then each branch's hidden
    scale, from the mixer's hidden-sharded resident scales (``[1,1,1,1280]`` / ``[1,1,4,1280]``); data moves only."""

    e = all_gather(embedding_norm_scale, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    h = all_gather(hidden_norm_scale, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    h4 = ttnn.reshape(h, (1, BRANCHES, 1, HIDDEN))
    gamma = ttnn.concat([e, h4], dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gamma.update_tensor_topology(e.tensor_topology())
    for t in (e, h, h4):
        if t.buffer_address() != gamma.buffer_address():
            try:
                ttnn.deallocate(t)
            except RuntimeError:
                pass
    if tuple(gamma.shape) != GAMMA_SHAPE or gamma.dtype != FP32:
        raise RuntimeError(f"mtp_mixer gamma is {gamma.dtype} {tuple(gamma.shape)}, expected fp32 {GAMMA_SHAPE}")
    return gamma


def mix(
    embedding,
    residual,
    gamma,
    fc_embedding,
    fc_hidden,
    *,
    fidelity,
    all_gather,
    debug=None,
    split: int = 1,
    gamma_packed=None,
    live_rows: int | None = None,
):
    """The mixer output ``[1, 4, R, 1280]`` (R = 1 or 32): P1, the staging all-gather, P2.  ``split`` 1 is bitwise the
    chain; > 1 is the fast mode (each RMS group's statistics as ``split`` partial sums)."""

    rows = input_rows(embedding, residual)
    staging = p1(embedding, residual, split=split)
    gathered = all_gather(staging, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(staging)
    output = p2(
        gathered,
        gamma,
        fc_embedding,
        fc_hidden,
        rows,
        fidelity=fidelity,
        debug=debug,
        split=split,
        gamma_packed=gamma_packed,
        live_rows=live_rows,
    )
    ttnn.deallocate(gathered)
    return output


def _composed(*_args, **_kwargs):
    raise RuntimeError("mtp_mixer's composed chain is Qwen38TTNNMTPInput's own op sequence; mtp.py picks the form")


register(
    FusedKernel(
        name=NAME,
        replaces=(
            "the MTP input mixer's op sequence at TP2 (ttnn/mtp.py Qwen38TTNNMTPInput, the 1-row __call__ and the 32-row "
            "rows form): three pre-all-gathers, two statistics all-gathers, three posts, two activation all-gathers, "
            "the two fc linears, the add and their reshapes / slices / concats / permutes -> P1, one all-gather, P2"
        ),
        tolerance=BITWISE,
        fused=mix,
        composed=_composed,
    )
)
FAST_NAME = "mtp_mixer_fast"
FAST_SPLIT = 4  # the fast mode's partial statistics per RMS group (P1 on 12 cores)
register(
    FusedKernel(
        name=FAST_NAME,
        replaces=(
            "mtp_mixer's bitwise single-core statistics reduce per RMS group: FAST_SPLIT partial sums on as many cores, "
            "added by the post's row reduce (re-associated fp32 sums: the reciprocal moves by about an fp32 ulp, the "
            "bf16 outputs by a bf16 ulp in places); opt-in, needs mtp_mixer"
        ),
        tolerance=ULP,
        fused=mix,
        composed=_composed,
    )
)

__all__ = ["NAME", "STAGE_TILES", "STATS_STAGE", "build_gamma", "build_p1", "build_p2", "FAST_NAME", "FAST_SPLIT", "input_rows", "mix", "norm_jobs", "p1", "p2", "PACK_SLOT", "build_packed_gamma", "build_p2_packed", "packed_norm_jobs", "packed_rows", "PACKED_NAME"]
PACKED_NAME = "mtp_mixer_packed"
register(
    FusedKernel(
        name=PACKED_NAME,
        replaces=(
            "mtp_mixer P2's four branch tiles per hidden K tile when at most PACK_SLOT token rows are live (the 1-row "
            "draft step, the verify tail's rows, the 2-lane batch draft): the branches' rows packed into one tile, the "
            "hidden fc at M = 1 (bitwise the unpacked P2 on the live rows; padding rows zero); needs mtp_mixer"
        ),
        tolerance=BITWISE,
        fused=mix,
        composed=_composed,
    )
)
