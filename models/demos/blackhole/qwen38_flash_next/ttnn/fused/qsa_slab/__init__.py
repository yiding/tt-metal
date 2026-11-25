# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_slab``: the prefill slab's position-derived QSA selection inputs (W33) as two data-movement programs.

Per QSA layer and slab the chain ran (profile 3: ~1.0 s of a 32k prompt's 15.7 s of kernel, ~40 programs a layer):

- ``derive_qsa_chunk_inputs``: 17 uint32 elementwise ops over ``[rows, 2080]`` templates for ``row_keep_bits`` /
  ``row_fill`` (they depend on the slab position only);
- ``_sparse_indices_slab``'s expansion of the top-k block ids: shift, ``repeat_interleave``, offsets add, sentinel
  concat, ``& keep``, ``| fill``, then (a paged state) ``qsa_pages.paged_rows_composed``'s translation;
- ``slab_block_mask`` per score block: broadcast ``ge``, typecast, multiply, untilize.

All of it is integer arithmetic on the position and the block ids (the masks: two bf16 constants), so the programs
compute the values directly on the RISC-V cores:

- ``select``: the sparse rows from the block ids and P (``chunk.kv_block_start``: P for a slab, P % 128 == 0), with
  the paged translation folded in (``PAGED``);
- ``block_mask``: one score block's mask rows from P.

Registry ``qsa_slab`` (BITWISE, default on, TP1 / TP2): the slab's chunk inputs then carry no ``row_keep_bits`` /
``row_fill``; ``QWEN38_FUSED_OFF=qsa_slab`` keeps the chain.
"""

from __future__ import annotations

import struct

import torch

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "qsa_slab"
BLOCK_TOPK = 512
SLOTS = 2080
SELECT = fp.kernel_source(NAME, "select.cpp")
MASK = fp.kernel_source(NAME, "mask.cpp")
SLACK = 128
SCORE_NAME = "qsa_slab_score"
SCORE_READER = fp.kernel_source(NAME, "score_reader.cpp")
# the pair add and the mask add, and the row writer, are qsa_block's score merge in its TP2 form
SCORE_COMPUTE = fp.kernel_source("qsa_block", "score_merge_compute.cpp")
SCORE_WRITER = fp.kernel_source("qsa_block", "score_merge_writer.cpp")
SCORE_DEFINES = [("SCORE_MERGE_DEVICES", "2"), ("SCORE_MERGE_PAIR_ADD", "1"), ("SCORE_MERGE_ROW_SPLIT", "1")]
SCORE_CHUNK = 1024
SCORE_TILE_ROWS = 32


def _bf16_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(torch.tensor(value, dtype=torch.bfloat16).float())))[0] >> 16


def _mask_bits(value: float) -> tuple[int, int]:
    """The chain's mask values as bf16 bits: ``typecast(b >= C) * value``, i.e. 0.0 x value and 1.0 x value. The
    device's 0.0 x value is +0.0 whatever the sign of value (0x0000, not IEEE's -0.0: tests/test_qsa_slab_device.py
    against the chain)."""

    return 0x0000, _bf16_bits(value)


def _grid(mesh):
    grid = mesh.compute_with_storage_grid_size()
    return grid.x, grid.y


def _expect_u32_rows(tensor, width, label):
    shape = tuple(tensor.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[3] != width:
        raise ValueError(f"qsa_slab {label} must be [1, 1, rows, {width}], got {shape}")
    if tensor.dtype != ttnn.uint32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"qsa_slab {label} must be uint32 ROW_MAJOR, got {tensor.dtype} {tensor.layout}")


def select(block_ids, position, page_table=None, page_size: int = 0):
    """The slab's sparse rows ``[1, 1, rows, 2080]`` uint32 ROW_MAJOR from its top-k block ids ``[1, 1, rows, 512]``
    and the slab position ``position`` (uint32 ``[1, 1, 1, 1]``); with ``page_table`` (int32 ROW_MAJOR ``[1, 1, 32,
    max_blocks]``, table row 0) and ``page_size`` the ids are pool rows."""

    rows = int(block_ids.shape[2])
    mesh = block_ids.device()
    out = fp.allocate((1, 1, rows, SLOTS), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    tensors = (block_ids, position, out) if page_table is None else (block_ids, position, out, page_table)
    key = ("qsa_slab.select", page_size if page_table is not None else None, *(fp.tensor_key(t) for t in tensors))
    io = [block_ids, position, out] if page_table is None else [block_ids, position, page_table, out]
    fp.launch(key, lambda *args: _select_program(*args, page_size=page_size), tensors, io=io)
    return out


def _select_program(block_ids, position, out, page_table=None, *, page_size: int = 0):
    _expect_u32_rows(block_ids, BLOCK_TOPK, "block ids")
    _expect_u32_rows(position, 1, "position")
    rows = int(block_ids.shape[2])
    mesh = block_ids.device()
    gx, gy = _grid(mesh)
    count = min(rows, gx * gy)  # core k takes rows k, k + count, ...
    cores = [ttnn.CoreCoord(k // gy, k % gy) for k in range(count)]
    core_set = fp.core_rectangle([fp.CoreWork(c, 0, 1) for c in cores], mesh)
    tensors = [block_ids, position, out]
    compile_args = [a for t in tensors for a in fp.accessor_args(t)]
    paged_args, defines, io = [], [], [block_ids, position]
    cb_bytes = 64 + 2 * BLOCK_TOPK * 4 + 2 * SLOTS * 4 + 3 * SLACK  # two ids / output row slots (select.cpp)
    if page_table is not None:
        from ..qsa_pages import page_shift, page_table_entries

        max_blocks = page_table_entries(page_table)
        compile_args += fp.accessor_args(page_table)
        paged_args = [page_table.buffer_address(), page_shift(page_size), page_size]
        defines = [("PAGED", "1")]
        cb_bytes += max_blocks * 4 + SLACK
        io.append(page_table)
    kernel = fp.reader_kernel(
        SELECT,
        core_set,
        compile_args,
        [
            (c, [block_ids.buffer_address(), position.buffer_address(), out.buffer_address(), rows, k, count, *paged_args])
            for k, c in enumerate(cores)
        ],
        defines=defines,
        named={"block_topk": BLOCK_TOPK, "slots": SLOTS},
    )
    cbs = [fp.cb_descriptor(0, ttnn.uint32, cb_bytes, 1, core_set)]
    return fp.program_descriptor([kernel], cbs=cbs)


def block_mask(position, start: int, rows: int, width: int, value: float):
    """The causal block mask of the ``rows``-row score block at slab row ``start``: bf16 ROW_MAJOR ``[1, 1, rows,
    width]``, block b of row j hidden (``value``) when ``b >= (P + start + j + 1) >> 2``."""

    if width % fp.TILE:
        raise ValueError(f"qsa_slab mask width must be whole tiles, got {width}")
    mesh = position.device()
    out = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    zero, hidden = _mask_bits(value)
    key = ("qsa_slab.block_mask", rows, width, hidden, fp.tensor_key(position), fp.tensor_key(out))
    build = lambda position, out, start: _block_mask_program(position, out, start, rows, width, zero, hidden)  # noqa: E731
    fp.launch(key, build, (position, out), (int(start),))
    return out


def _block_mask_program(position, out, start, rows: int, width: int, zero: int, hidden: int):
    _expect_u32_rows(position, 1, "position")
    mesh = position.device()
    work = fp.split_work(rows, mesh, cores=min(rows, 64))
    core_set = fp.core_rectangle(work, mesh)
    kernel = fp.reader_kernel(
        MASK,
        core_set,
        fp.accessor_args(position) + fp.accessor_args(out),
        [
            (w.core, [position.buffer_address(), out.buffer_address(), start, width, w.start, w.count, zero, hidden])
            for w in work
        ],
    )
    cbs = [fp.cb_descriptor(0, ttnn.bfloat16, 64 + width * 2 + 2 * SLACK, 1, core_set)]
    return fp.program_descriptor([kernel], cbs=cbs)


def score_work(chunks: int, rows: int, cores: int) -> list[tuple[int, int, int, int]]:
    """(first chunk, chunks, first row, rows) per core for ``chunks`` x ``rows`` chunk-rows over ``cores`` cores: the
    rows in ``g`` even groups, each group's chunks evenly over ``cores // g`` cores, ``g`` the one with the smallest
    per-core load (the most chunk-rows any core takes; ties to fewer groups). Each core covers a rectangle of chunks x
    rows, walked chunk-major as qsa_block's row-split merge walks it. Placement never changes the bits (elementwise)."""

    if chunks < 1 or rows < 1 or cores < 1:
        raise ValueError(f"score work needs chunks, rows and cores, got {chunks}, {rows}, {cores}")
    best = None
    for groups in range(1, min(rows, cores) + 1):
        per_group = min(chunks, cores // groups)
        load = -(-chunks // per_group) * -(-rows // groups)
        if best is None or load < best[0]:
            best = (load, groups, per_group)
    _, groups, per_group = best
    items = []
    row_base, row_extra = divmod(rows, groups)
    chunk_base, chunk_extra = divmod(chunks, per_group)
    first_row = 0
    for group in range(groups):
        count = row_base + (1 if group < row_extra else 0)
        first_chunk = 0
        for part in range(per_group):
            n = chunk_base + (1 if part < chunk_extra else 0)
            items.append((first_chunk, n, first_row, count))
            first_chunk += n
        first_row += count
    return items


def score_merge_admits(width: int) -> bool:
    """Whether a score block of ``width`` columns takes :func:`score_merge_slab`: whole 1024-column chunks."""

    return width >= SCORE_CHUNK and width % SCORE_CHUNK == 0


def _expect_partials(partials_a, partials_b, width: int) -> None:
    tiles = len(partials_a)
    if tiles < 1 or len(partials_b) != tiles:
        raise ValueError(f"score merge takes one A and one B output per query tile, got {tiles} and {len(partials_b)}")
    if not score_merge_admits(width):
        raise ValueError(f"qsa_slab score width must be whole {SCORE_CHUNK}-column chunks, got {width}")
    reference = tuple(partials_a[0].shape)
    for tensor in (*partials_a, *partials_b):
        shape = tuple(tensor.shape)
        if (
            shape != reference
            or len(shape) != 4
            or shape[:3] != (1, 1, SCORE_TILE_ROWS)
            or shape[3] < width
            or tensor.dtype != ttnn.bfloat16
            or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError(
                f"qsa_slab partial scores must be bf16 ROW_MAJOR [1, 1, 32, >= {width}] of one shape, got "
                f"{tensor.dtype} {tensor.layout} {shape} (first {reference})"
            )


def score_merge_slab(partials_a, partials_b, position, start: int, width: int, value: float):
    """One slab score block's masked scores ``[1, 1, 32 n, width]`` bf16 ROW_MAJOR (TP2, W39) from the indexer's
    per-tile outputs: ``partials_a[t]`` / ``partials_b[t]`` the index heads 0-1 / 2-3 scores of query tile t (bf16
    ROW_MAJOR ``[1, 1, 32, T]``, T >= width; columns past ``width`` never read), summed A + B with one BF16 rounding
    (``_sum_pair_by_gather``'s add of device 0's and device 1's partial rows), then the causal block mask of slab rows
    ``start`` .. added (:func:`block_mask`'s values; binary_ng's NearestEven SFPU add both times)."""

    tiles = len(partials_a)
    if tiles < 1 or len(partials_b) != tiles:
        raise ValueError(f"score merge takes one A and one B output per query tile, got {tiles} and {len(partials_b)}")
    _same_partials(partials_a, partials_b)
    rows = tiles * SCORE_TILE_ROWS
    mesh = position.device()
    out = fp.allocate((1, 1, rows, width), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    zero, hidden = _mask_bits(value)
    # the partials are one shape, dtype and layout (_same_partials): the first one's key stands for all of them
    key = ("qsa_slab.score_merge", tiles, width, hidden, *(fp.tensor_key(t) for t in (partials_a[0], position, out)))
    tensors = (*partials_a, *partials_b, position, out)

    def build(*args):
        a, b = args[:tiles], args[tiles : 2 * tiles]
        return _score_merge_program(a, b, *args[2 * tiles :], width=width, zero=zero, hidden=hidden)

    return fp.launch(key, build, tensors, (int(start),))


def _same_partials(partials_a, partials_b) -> None:
    """Every partial has the first one's shape, padded shape, dtype and layout (ttnn Shape compares by value, cheaply:
    the full check, :func:`_expect_partials`, runs once per plan)."""

    first = partials_a[0]
    shape, padded, dtype, layout = first.shape, first.padded_shape, first.dtype, first.layout
    for tensor in (*partials_a, *partials_b):
        if not (
            tensor.shape == shape and tensor.padded_shape == padded and tensor.dtype == dtype and tensor.layout == layout
        ):
            _expect_partials(partials_a, partials_b, int(shape[-1]))  # raises with the details
            raise ValueError("qsa_slab partial scores must share one shape, dtype and layout")


def _score_merge_program(partials_a, partials_b, position, out, start, *, width, zero, hidden):
    _expect_partials(partials_a, partials_b, width)
    _expect_u32_rows(position, 1, "position")
    tiles = len(partials_a)
    rows = tiles * SCORE_TILE_ROWS
    chunks = width // SCORE_CHUNK
    mesh = position.device()
    gx, gy = _grid(mesh)
    items = score_work(chunks, rows, gx * gy)
    work = [fp.CoreWork(ttnn.CoreCoord(i // gy, i % gy), c, n) for i, (c, n, _, _) in enumerate(items)]
    cores = fp.core_rectangle(work, mesh)
    page = SCORE_CHUNK * 2
    depth = 2
    cbs = [
        fp.cb_descriptor(cb, ttnn.bfloat16, page, pages * depth, cores)
        for cb, pages in ((0, 2), (1, 1), (2, 1), (3, 1), (16, 1))
    ]
    cbs.append(fp.cb_descriptor(4, ttnn.uint32, 64 + SLACK, 1, cores))
    addresses = [t.buffer_address() for t in partials_a] + [t.buffer_address() for t in partials_b]
    reader = fp.reader_kernel(
        SCORE_READER,
        cores,
        fp.accessor_args(partials_a[0]) + fp.accessor_args(position),
        [
            (w.core, [position.buffer_address(), start, hidden, zero, c, n, r, k, tiles, *addresses])
            for w, (c, n, r, k) in zip(work, items)
        ],
    )
    compute = fp.compute_kernel(
        SCORE_COMPUTE,
        cores,
        [],
        [(w.core, [k, n]) for w, (_, n, _, k) in zip(work, items)],
        SCORE_DEFINES,
        fp32_dest=False,
    )
    writer = fp.writer_kernel(
        SCORE_WRITER,
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), rows, c, n, r, k]) for w, (c, n, r, k) in zip(work, items)],
        SCORE_DEFINES,
    )
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def score_merge_slab_composed(partials_a, partials_b, position, start: int, width: int, value: float):
    """The chain :func:`score_merge_slab` stands for, on one device's view: each tile's partials cut to ``width`` and
    concatenated over the rows, the pair added (``_sum_pair_by_gather``'s add, device 0's half first), then
    :func:`block_mask`'s mask added."""

    _expect_partials(partials_a, partials_b, width)
    dram = ttnn.DRAM_MEMORY_CONFIG
    halves = []
    for partials in (partials_a, partials_b):
        cut = [ttnn.slice(t, (0, 0, 0, 0), (1, 1, SCORE_TILE_ROWS, width), memory_config=dram) for t in partials]
        halves.append(ttnn.concat(cut, dim=2, memory_config=dram))
        for t in cut:
            ttnn.deallocate(t)
    total = ttnn.add(halves[0], halves[1], memory_config=dram, fast_and_approximate_mode=False)
    mask = block_mask(position, start, len(partials_a) * SCORE_TILE_ROWS, width, value)
    out = ttnn.add(total, mask, memory_config=dram, fast_and_approximate_mode=False)
    for t in (*halves, total, mask):
        ttnn.deallocate(t)
    return out


def select_composed(block_ids, row_keep_bits, row_fill, block_offsets_rows, sentinel_pad_rows):
    """The chain's expansion (``_sparse_indices_slab`` before W33), without the paged translation."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    starts = ttnn.bitwise_left_shift(block_ids, 2, memory_config=dram)
    repeated = ttnn.repeat_interleave(starts, repeats=4, dim=3, memory_config=dram)
    ttnn.deallocate(starts)
    expanded = ttnn.add(repeated, block_offsets_rows, memory_config=dram)
    ttnn.deallocate(repeated)
    template = ttnn.concat([expanded, sentinel_pad_rows], dim=3, memory_config=dram)
    ttnn.deallocate(expanded)
    kept = ttnn.bitwise_and(template, row_keep_bits, memory_config=dram)
    ttnn.deallocate(template)
    out = ttnn.bitwise_or(kept, row_fill, memory_config=dram)
    ttnn.deallocate(kept)
    return out


register(
    FusedKernel(
        name=NAME,
        replaces="the slab's row_keep_bits / row_fill derivation (derive_qsa_chunk_inputs), its sparse-row expansion "
        "and paged translation (_sparse_indices_slab), and its per-layer block masks (slab_block_mask)",
        tolerance=BITWISE,
        fused=select,
        composed=select_composed,
        gate=None,
    )
)


register(
    FusedKernel(
        name=SCORE_NAME,
        replaces="the TP2 slab score block's per-tile score slices and concat, its pair sum (_sum_pair_by_gather: "
        "the score rows' all-gather, halves and add) and its block-mask add; the index query is all-gathered once per "
        "layer and both head pairs scored on each device (W39)",
        tolerance=BITWISE,
        fused=score_merge_slab,
        composed=score_merge_slab_composed,
        gate=None,
    )
)
