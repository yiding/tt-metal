# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_pages``: the data-movement programs of the paged QSA pools (M4 W16b; ports of atupe's ``kv_page_scatter``,
``index_page_fill`` and ``pool_blocks`` to the Device 2.0 API with the TP-dependent KV row width).

Layout (one QSA layer, per device):

* KV pool ``[1, 1, NB * bs, W]`` BF16 ROW_MAJOR, ``W = KV_ROW_WIDTH`` (512 at TP2 / TP4, 1024 at TP1): block ``b`` =
  rows ``[b * bs, (b + 1) * bs)``;
* index pool ``[NB, 1, bs / 4, 128]`` BF16 TILE: block ``b`` = the tile ids ``[b * bs / 32, (b + 1) * bs / 32)``;
* page table int32 ROW_MAJOR ``[1, 1, 32, max_blocks]`` (``max_blocks`` a multiple of 16: 64-byte rows), row ``u`` =
  lane ``u``'s block ids (the B=1 chain fills every row with its request's ids); block 0 is vLLM's null block and takes
  padding writes.

Programs (eager or traced; block ids and positions on device where a trace needs them):

* :func:`kv_page_scatter`: a ROW_MAJOR KV slab into the pool from logical row ``P`` (device scalar or host int) in
  32-row groups, each group through the table: a slab that straddles a page boundary is split there (R11).
* :func:`index_page_fill`: TILE compressed index rows into the index pool from logical tile-row ``P / 128`` (device
  scalar), tile-row by tile-row through the table.
* :func:`copy_blocks` / :func:`zero_blocks`: whole-block copies and zero fills of both pools (vLLM ``copy_kv_cache_blocks``
  / ``zero_kv_cache_blocks``; eager, host block ids).
* :func:`state_to_block` / :func:`block_to_state`: raw bytes of a state tensor to or from one KV pool block (the
  MambaSpec boundary copies of W17; eager).

* :func:`paged_rows_composed`: logical token ids -> pool rows through one table row, sentinels kept (the composed
  chains' selection rows and the verify read row; one data-movement program, ``translate_rows``).

Composed reference: :func:`kv_page_scatter_composed` (``update_padded_kv_cache`` per 32-row group at host-translated
rows).  Not registered: no decode-chain program replaces a chain here.
"""

from __future__ import annotations

import math

import ttnn

from .. import program as fp

NAME = "qsa_pages"
SCATTER = fp.kernel_source(NAME, "scatter_rows.cpp")
FILL = fp.kernel_source(NAME, "fill_tiles.cpp")
COPY = fp.kernel_source(NAME, "copy_blocks.cpp")
STATE = fp.kernel_source(NAME, "state_copy.cpp")
TRANSLATE = fp.kernel_source(NAME, "translate_rows.cpp")

PAGE_TABLE_ROWS = 32
PAGE_TABLE_ALIGN = 16  # table entries per 64-byte DRAM word: every row starts aligned
MIN_PAGE_SIZE, MAX_PAGE_SIZE = 128, 4096  # one index block = page_size / 4 rows, a whole number of tiles
GROUP_ROWS = fp.TILE
INDEX_WIDTH = 128
INDEX_TILE_BYTES = 2048
INDEX_ROW_TILES = INDEX_WIDTH // fp.TILE
MASKED_ID = 0xFFFFFFFF
CORES = 8  # cores 0..7 of core row 0
TRANSLATE_GRID = 8  # paged_rows_composed: up to 8 x 8 cores, one row each per round
ZERO_SOURCE = 0xFFFFFFFF
MAX_PAIRS = 48  # block pairs per copy program (runtime arguments padded to this many)
SLACK = 128  # L1 alignment slack of the CB regions


def _cores(count: int = CORES) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(count - 1, 0))])


def page_shift(page_size: int) -> int:
    """log2 of a pool page size: a power of two in [128, 4096]."""

    if isinstance(page_size, bool) or type(page_size) is not int:
        raise TypeError(f"page_size must be an int, got {page_size!r}")
    if not MIN_PAGE_SIZE <= page_size <= MAX_PAGE_SIZE or page_size & (page_size - 1):
        raise ValueError(f"page_size must be a power of two in [{MIN_PAGE_SIZE}, {MAX_PAGE_SIZE}], got {page_size}")
    return page_size.bit_length() - 1


def page_table_entries(page_table, table_row: int = 0) -> int:
    """Validate the table (int32 ROW_MAJOR ``[1, 1, 32, max_blocks]``, max_blocks a multiple of 16) and return
    max_blocks."""

    shape = tuple(page_table.shape)
    if (
        len(shape) != 4
        or shape[:3] != (1, 1, PAGE_TABLE_ROWS)
        or shape[3] < PAGE_TABLE_ALIGN
        or shape[3] % PAGE_TABLE_ALIGN
        or page_table.dtype != ttnn.int32
        or page_table.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"page_table must be int32 ROW_MAJOR [1, 1, {PAGE_TABLE_ROWS}, a multiple of {PAGE_TABLE_ALIGN}], got "
            f"{page_table.layout} {page_table.dtype} {shape}"
        )
    if not 0 <= table_row < PAGE_TABLE_ROWS:
        raise ValueError(f"table_row must be in [0, {PAGE_TABLE_ROWS}), got {table_row}")
    return shape[3]


def kv_row_bytes(pool) -> int:
    """Bytes of one KV pool row (BF16 ROW_MAJOR ``[1, 1, rows, W]``)."""

    shape = tuple(pool.shape)
    if (
        len(shape) != 4
        or shape[:2] != (1, 1)
        or shape[3] % fp.TILE
        or pool.dtype != ttnn.bfloat16
        or pool.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"a KV pool or slab must be ROW_MAJOR bf16 [1, 1, rows, W], got {pool.layout} {shape}")
    return shape[3] * 2


def _check_position(position) -> None:
    if (
        tuple(position.shape) != (1, 1, 1, 1)
        or position.dtype != ttnn.uint32
        or position.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(
            f"position must be a UINT32 ROW_MAJOR [1, 1, 1, 1] scalar, got {position.dtype} {position.layout} "
            f"{tuple(position.shape)}"
        )


class _Topology:
    """A tensor's topology as it was when the launch was declared (``restamp_outputs`` reads ``tensor_topology()``
    after the launch, when generic_op has already stamped the output from a sharded input: copy_blocks' index pool,
    replicated, took the pair-grouped KV pool's dim-1 shard; M4 W14b)."""

    def __init__(self, tensor) -> None:
        self._topology = tensor.tensor_topology()

    def tensor_topology(self):
        return self._topology


def _meta(variant: str, *written):
    return fp.program_meta(NAME, variant, outputs=[(t, _Topology(t)) for t in written])


# ------------------------------------------------------------------------------------------------- kv_page_scatter


def kv_page_scatter(
    src,
    pool,
    page_table,
    *,
    rows: int,
    page_size: int,
    position=None,
    start: int = 0,
    table_row: int = 0,
    src_row0: int = 0,
):
    """Scatter ``src`` rows ``[src_row0, src_row0 + rows)`` (whole 32-row groups) into ``pool`` from logical row ``P``
    through row ``table_row`` of ``page_table``: logical row ``d`` lands at ``pt[table_row][d >> shift] * bs + (d &
    (bs - 1))``.  ``P`` is the device scalar ``position`` (UINT32 ``[1, 1, 1, 1]``, a multiple of 32; trace safe) or
    the host int ``start``.  Returns ``pool`` (updated in place).  The caller keeps ``P + rows`` inside the table's
    entries."""

    groups = -(-rows // GROUP_ROWS)
    if rows < 1 or src_row0 < 0 or src_row0 % GROUP_ROWS or src_row0 + groups * GROUP_ROWS > src.shape[2]:
        raise ValueError(f"rows {rows} from src_row0 {src_row0} (whole 32-row groups) exceed src {tuple(src.shape)}")
    if position is None and (start < 0 or start % GROUP_ROWS):
        raise ValueError(f"start must be a non-negative multiple of {GROUP_ROWS}, got {start}")
    tensors = (src, pool, page_table) + (() if position is None else (position,))
    key = ("kv_page_scatter", groups, page_size, table_row, *(fp.tensor_key(t) for t in tensors))
    build = lambda *args: _scatter_program(*args, groups=groups, page_size=page_size, table_row=table_row)  # noqa: E731
    scalars = (src_row0, int(start))
    io = [src, page_table, *([] if position is None else [position]), pool]
    return fp.launch(key, build, tensors, scalars, io=io, meta=_meta("kv_page_scatter", pool))


def _scatter_program(src, pool, page_table, *rest, groups: int, page_size: int, table_row: int):
    """kv_page_scatter's program; ``rest`` = ([position,] src_row0, start)."""

    position = rest[0] if len(rest) == 3 else None
    src_row0, start = rest[-2:]
    shift = page_shift(page_size)
    page_table_entries(page_table, table_row)
    row_bytes = kv_row_bytes(pool)
    if kv_row_bytes(src) != row_bytes:
        raise ValueError(f"src rows of {kv_row_bytes(src)} bytes do not match the pool's {row_bytes}")
    if tuple(pool.shape)[2] % page_size:
        raise ValueError(f"the pool's {tuple(pool.shape)[2]} rows are not a whole number of {page_size}-row pages")
    if position is not None:
        _check_position(position)
    cores = _cores()
    tensors = [src, pool, page_table] + ([] if position is None else [position])
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    base = [src.buffer_address(), pool.buffer_address(), page_table.buffer_address(), groups, table_row, shift]
    tail = [] if position is None else [position.buffer_address()]
    kernel = fp.reader_kernel(
        SCATTER,
        cores,
        compile_args,
        [
            (ttnn.CoreCoord(j, 0), [*base, page_size, j, CORES, src_row0, row_bytes, start, *tail])
            for j in range(CORES)
        ],
        defines=[] if position is None else [("DEVICE_POSITION", "1")],
    )
    table_bytes = tuple(page_table.shape)[3] * 4
    cb_bytes = GROUP_ROWS * row_bytes + table_bytes + 2 * SLACK
    cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, cores)]
    return fp.program_descriptor([kernel], cbs=cbs)


def host_page_row(page_table, table_row: int = 0) -> list[int]:
    """Row ``table_row`` of the device table as host ints (replica 0)."""

    import torch  # noqa: F401  (ttnn.to_torch returns a torch tensor)

    row = ttnn.to_torch(ttnn.get_device_tensors(page_table)[0])
    return [int(v) for v in row[0, 0, table_row, :]]


def physical_row(page_row, logical: int, page_size: int) -> int:
    """Pool row of logical row ``logical`` through one table row (host ints)."""

    shift = page_shift(page_size)
    return int(page_row[logical >> shift]) * page_size + (logical & (page_size - 1))


def kv_page_scatter_composed(
    src, pool, page_table, *, rows: int, page_size: int, start: int = 0, table_row: int = 0, src_row0: int = 0, page_row=None
):
    """The reference of :func:`kv_page_scatter` at a host start: per 32-row group a ``ttnn.slice`` of the source and
    ``update_padded_kv_cache`` of the slab at the group's host-translated pool row (the generic body's own cache
    write)."""

    import torch

    page_shift(page_size)
    width = tuple(pool.shape)[3]
    if page_row is None:
        page_row = host_page_row(page_table, table_row)
    mesh = src.device()

    def scalar(value: int):
        return ttnn.from_torch(
            torch.full((1, 1, 1, 1), value, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    zero = scalar(0)
    for g in range(-(-rows // GROUP_ROWS)):
        t0 = g * GROUP_ROWS
        slab = ttnn.slice(
            src, (0, 0, src_row0 + t0, 0), (1, 1, src_row0 + t0 + GROUP_ROWS, width), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        row_start = scalar(physical_row(page_row, start + t0, page_size))
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(pool, slab, zero, row_start, 0, 1, 0)
        ttnn.deallocate(slab)
        ttnn.deallocate(row_start)
    ttnn.deallocate(zero)
    return pool


# ------------------------------------------------------------------------------------------------- index_page_fill


def check_index_pool(pool, page_size: int) -> int:
    """The index pool's block count NB (TILE bf16 ``[NB, 1, page_size / 4, 128]``)."""

    page_shift(page_size)
    shape = tuple(pool.shape)
    if (
        len(shape) != 4
        or shape[1:] != (1, page_size // 4, INDEX_WIDTH)
        or pool.dtype != ttnn.bfloat16
        or pool.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(
            f"index pool must be TILE bf16 [NB, 1, {page_size // 4}, {INDEX_WIDTH}], got {pool.layout} {shape}"
        )
    return shape[0]


def index_page_fill(src, pool, page_table, position, *, page_size: int, table_row: int = 0):
    """Write ``src``'s tile-rows (TILE bf16 ``[1, 1, n * 32, 128]``) into the index pool from logical compressed
    tile-row ``P / 128`` (``position`` = the device token scalar P, a multiple of 128) through row ``table_row`` of
    ``page_table``; returns ``pool`` (updated in place)."""

    tensors = (src, pool, page_table, position)
    key = ("index_page_fill", page_size, table_row, *(fp.tensor_key(t) for t in tensors))
    build = lambda *args: _fill_program(*args, page_size=page_size, table_row=table_row)  # noqa: E731
    return fp.launch(
        key, build, tensors, io=[src, page_table, position, pool], meta=_meta("index_page_fill", pool)
    )


def _fill_program(src, pool, page_table, position, *, page_size: int, table_row: int):
    check_index_pool(pool, page_size)
    page_table_entries(page_table, table_row)
    _check_position(position)
    shape = tuple(src.shape)
    if (
        len(shape) != 4
        or shape[:2] != (1, 1)
        or shape[3] != INDEX_WIDTH
        or shape[2] < fp.TILE
        or shape[2] % fp.TILE
        or src.dtype != ttnn.bfloat16
        or src.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"src must be TILE bf16 [1, 1, n * {fp.TILE}, {INDEX_WIDTH}], got {src.layout} {shape}")
    tile_rows = shape[2] // fp.TILE
    tpb_shift = (page_size // 4 // fp.TILE).bit_length() - 1
    cores = _cores()
    tensors = (src, pool, page_table, position)
    kernel = fp.reader_kernel(
        FILL,
        cores,
        [a for t in tensors for a in fp.accessor_args(t)],
        [
            (ttnn.CoreCoord(j, 0), [*(t.buffer_address() for t in tensors), tile_rows, table_row, tpb_shift, j, CORES])
            for j in range(CORES)
        ],
    )
    cb_bytes = INDEX_ROW_TILES * INDEX_TILE_BYTES + tuple(page_table.shape)[3] * 4 + 3 * SLACK
    cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, cores)]
    return fp.program_descriptor([kernel], cbs=cbs)


# ------------------------------------------------------------------------------------------------- pool_blocks


def _in_dram_interleaved(tensor) -> bool:
    config = tensor.memory_config()
    return config.buffer_type == ttnn.BufferType.DRAM and config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def check_pools(kv_pool, index_pool, page_size: int) -> int:
    """The block count NB shared by one layer's KV and index pools."""

    page_shift(page_size)
    kv_row_bytes(kv_pool)
    rows = tuple(kv_pool.shape)[2]
    if rows % page_size:
        raise ValueError(f"the KV pool's {rows} rows are not a whole number of {page_size}-row blocks")
    blocks = rows // page_size
    if check_index_pool(index_pool, page_size) != blocks:
        raise ValueError(f"index pool has {tuple(index_pool.shape)[0]} blocks, the KV pool {blocks}")
    if not (_in_dram_interleaved(kv_pool) and _in_dram_interleaved(index_pool)):
        raise ValueError("the pools must be DRAM interleaved")
    return blocks


def _live_pairs(pairs, blocks: int) -> list[tuple[int, int]]:
    live = []
    for src, dst in pairs:
        src, dst = int(src), int(dst)
        if not 0 <= dst < blocks or not (src == ZERO_SOURCE or 0 <= src < blocks):
            raise ValueError(f"pair ({src}, {dst}) is outside the {blocks} blocks")
        if src != dst:
            live.append((src, dst))
    dsts = [dst for _, dst in live]
    if len(set(dsts)) != len(dsts):
        raise ValueError(f"the dst blocks must be distinct, got {dsts}")
    clash = set(dsts) & {src for src, _ in live if src != ZERO_SOURCE}
    if clash:
        raise ValueError(f"blocks {sorted(clash)} are both a dst and a src of another pair")
    return live


def _copy_program(kv_pool, index_pool, pairs: list[tuple[int, int]], shift: int, row_bytes: int):
    cores = _cores()
    tensors = (kv_pool, index_pool)
    flat = [v for pair in pairs for v in pair]
    flat += [0] * (2 * MAX_PAIRS - len(flat))  # fixed argument count: one program for every list length
    kernel = fp.reader_kernel(
        COPY,
        cores,
        [a for t in tensors for a in fp.accessor_args(t)],
        [
            (
                ttnn.CoreCoord(j, 0),
                [*(t.buffer_address() for t in tensors), len(pairs), shift, j, CORES, row_bytes, *flat],
            )
            for j in range(CORES)
        ],
    )
    unit_bytes = GROUP_ROWS * row_bytes + INDEX_TILE_BYTES
    cbs = [fp.cb_descriptor(0, ttnn.uint32, 2 * unit_bytes + SLACK, 1, cores)]
    return fp.run_program(
        [kv_pool, index_pool], fp.program_descriptor([kernel], cbs=cbs), meta=_meta("copy_blocks", kv_pool, index_pool)
    )


def copy_blocks(kv_pool, index_pool, pairs, *, page_size: int):
    """Copy block ``src`` to block ``dst`` in both pools for every ``(src, dst)`` of ``pairs`` (``src ==
    ZERO_SOURCE``: zero-fill ``dst``; ``src == dst``: skipped); returns ``kv_pool`` (both updated in place)."""

    shift = page_shift(page_size)
    blocks = check_pools(kv_pool, index_pool, page_size)
    live = _live_pairs(pairs, blocks)
    row_bytes = kv_row_bytes(kv_pool)
    for first in range(0, len(live), MAX_PAIRS):
        _copy_program(kv_pool, index_pool, live[first : first + MAX_PAIRS], shift, row_bytes)
    return kv_pool


def zero_blocks(kv_pool, index_pool, block_ids, *, page_size: int):
    """Zero-fill the blocks ``block_ids`` of both pools."""

    return copy_blocks(kv_pool, index_pool, [(ZERO_SOURCE, int(b)) for b in block_ids], page_size=page_size)


def _state_pages(state, batch_index: int | None, row_bytes: int) -> tuple[int, int, int]:
    """(page bytes, first page, total bytes) of the run: the whole tensor or batch row ``batch_index``."""

    if not _in_dram_interleaved(state):
        raise ValueError("the state tensor must be DRAM interleaved")
    shape = tuple(state.shape)
    if state.layout == ttnn.TILE_LAYOUT:
        if state.dtype not in fp.TILE_BYTES:
            raise ValueError(f"unsupported state dtype {state.dtype}")
        page_bytes = fp.TILE_BYTES[state.dtype]
        pages = math.prod(tuple(state.padded_shape)) // (fp.TILE * fp.TILE)
    else:
        if state.dtype not in fp.ELEMENT_BYTES:
            raise ValueError(f"unsupported state dtype {state.dtype}")
        page_bytes = shape[-1] * fp.ELEMENT_BYTES[state.dtype]
        pages = math.prod(shape[:-1])
    if not (page_bytes % row_bytes == 0 or (row_bytes % page_bytes == 0 and page_bytes % 64 == 0)):
        raise ValueError(f"the state page of {page_bytes} bytes must be a multiple of {row_bytes} or divide it (x64)")
    first = 0
    if batch_index is not None:
        if not 0 <= batch_index < shape[0] or pages % shape[0]:
            raise ValueError(f"batch index {batch_index} does not address a page run of {shape}")
        pages //= shape[0]
        first = batch_index * pages
    return page_bytes, first, pages * page_bytes


def _state_copy(state, kv_pool, block_id: int, page_size: int, byte_offset: int, batch_index, *, to_block: bool):
    shift = page_shift(page_size)
    row_bytes = kv_row_bytes(kv_pool)
    rows = tuple(kv_pool.shape)[2]
    if rows % page_size or not _in_dram_interleaved(kv_pool):
        raise ValueError(f"kv_pool must be DRAM interleaved with a whole number of {page_size}-row blocks")
    if not 0 <= block_id < rows // page_size:
        raise ValueError(f"block_id {block_id} is outside the {rows // page_size} blocks")
    if byte_offset < 0 or byte_offset % row_bytes:
        raise ValueError(f"byte_offset must be a non-negative multiple of {row_bytes}, got {byte_offset}")
    page_bytes, first_page, total = _state_pages(state, batch_index, row_bytes)
    if byte_offset + total > page_size * row_bytes:
        raise ValueError(f"{total} bytes at offset {byte_offset} do not fit the block of {page_size * row_bytes}")
    cores = _cores()
    tensors = (state, kv_pool)
    row0 = (block_id << shift) + byte_offset // row_bytes
    kernel = fp.reader_kernel(
        STATE,
        cores,
        [a for t in tensors for a in fp.accessor_args(t)],
        [
            (
                ttnn.CoreCoord(j, 0),
                [*(t.buffer_address() for t in tensors), total, first_page, page_bytes, row0, j, CORES, row_bytes],
            )
            for j in range(CORES)
        ],
        defines=[] if to_block else [("STATE_FROM_POOL", "1")],
    )
    cbs = [fp.cb_descriptor(0, ttnn.uint32, GROUP_ROWS * row_bytes + SLACK, 1, cores)]
    io, written = ([state, kv_pool], kv_pool) if to_block else ([kv_pool, state], state)
    variant = "state_to_block" if to_block else "block_to_state"
    return fp.run_program(io, fp.program_descriptor([kernel], cbs=cbs), meta=_meta(variant, written))


def state_to_block(src, kv_pool, block_id: int, *, page_size: int, byte_offset: int = 0, src_batch_index=None):
    """Copy the raw bytes of ``src`` (or of its batch row ``src_batch_index``) into KV pool block ``block_id`` from
    ``byte_offset``; returns ``kv_pool`` (updated in place)."""

    _state_copy(src, kv_pool, int(block_id), page_size, int(byte_offset), src_batch_index, to_block=True)
    return kv_pool


def block_to_state(kv_pool, dst, block_id: int, *, page_size: int, byte_offset: int = 0, dst_batch_index=None):
    """The reverse of :func:`state_to_block`; returns ``dst`` (updated in place)."""

    _state_copy(dst, kv_pool, int(block_id), page_size, int(byte_offset), dst_batch_index, to_block=False)
    return dst


# ------------------------------------------------------------------------------------------------- composed translation


def paged_rows_composed(values, page_table, page_size: int, *, table_row: int = 0, per_row: bool = False):
    """The paged mapping on uint32 ROW_MAJOR ``values`` ``[1, 1, rows, W]`` (logical token ids, 0xFFFFFFFF masked):
    ``pt[table_row][v >> shift] * bs + (v & (bs - 1))``, the sentinels kept, into a new tensor of the same shape.
    Every row reads table row ``table_row`` (the B=1 chain), or with ``per_row`` (M4 W14b, the lanes: row r = lane
    r, rows <= 32) table row r.  One data-movement program (``translate_rows``): the composed form (a gather of the
    table row along dim 3) hung the device on hardware (see the W16b lab note)."""

    shape = tuple(values.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or values.dtype != ttnn.uint32 or values.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"values must be uint32 ROW_MAJOR [1, 1, rows, W], got {values.dtype} {values.layout} {shape}")
    rows, width = shape[2], shape[3]
    blocks = page_table_entries(page_table, table_row)
    if per_row and rows > PAGE_TABLE_ROWS:
        raise ValueError(f"per-row translation takes at most {PAGE_TABLE_ROWS} rows, got {rows}")
    shift = page_shift(page_size)
    row_bytes = width * 4
    out = fp.allocate(shape, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, values.device())
    # one row per core up to TRANSLATE_GRID x TRANSLATE_GRID cores (the slabs' rows, M4 W16c: 8 cores took ~150 us on
    # the 32-row verify tile), whole core rows of the grid
    count = min(rows, TRANSLATE_GRID * TRANSLATE_GRID)
    grid_y = -(-count // TRANSLATE_GRID)
    grid_x = min(count, TRANSLATE_GRID)
    count = grid_x * grid_y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))])
    compile_args = [a for t in (values, page_table, out) for a in fp.accessor_args(t)]
    base = [values.buffer_address(), page_table.buffer_address(), out.buffer_address(), rows, table_row, shift]
    kernel = fp.reader_kernel(
        TRANSLATE,
        cores,
        compile_args,
        [
            (ttnn.CoreCoord(j % grid_x, j // grid_x), [*base, page_size, j, count, row_bytes, width])
            for j in range(count)
        ],
        defines=[("PER_ROW_TABLE", "1")] if per_row else [],
    )
    cb_bytes = row_bytes + blocks * 4 + 2 * SLACK
    cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, cores)]
    return fp.run_program(
        [values, page_table, out],
        fp.program_descriptor([kernel], cbs=cbs),
        meta=fp.program_meta(NAME, "paged_rows", outputs=[(out, values)]),
    )
