# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_select``: the block selection of a QSA verify or draft call as one program, in place of three:
``qsa_block.score_merge_live`` (both devices' halves of the block scores added, then the mask), the multi-core
``topk_large_indices`` (the 512 blocks with the largest scores of each row) and ``qsa_block.selection_row`` (4 tokens of
each block, the tokens after the last whole block, then 0xFFFFFFFF, all as pool rows). Its one reader is sparse_sdpa.

``QWEN38_QSA_SELECT_ONE=1`` turns it on; the default 0 keeps the three programs. Where :func:`plan` says no, the three
programs serve with the switch on too. The tokens and their order are the three programs' (BITWISE): the cores per row,
the deal of the 512-block chunks and the merge tree are the top-k's, so equal scores are ordered as there.

Each of a row's cores reads its chunks' scores, adds the halves in DST where it sorts them, and gives its survivors the
block numbers they have in the pool (a page holds whole chunks, so that is one addition per chunk). A binomial tree
merges the survivors; a row's first core makes the tokens on the SFPU and writes the row. The bound, mask, keep and fill
rows follow from the position, which every core reads from its device tensor, as the page table: nothing of a step is in
the program or its arguments, so a trace replays at any position. Design and measurements: notes/tensix, "2026-12-25 -
m9 qsa selection design" and "2026-12-26 - qsa selection in the model".
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping

import ttnn

from .. import program as fp
from .. import qsa_block

NAME = "qsa_select"
ENV = "QWEN38_QSA_SELECT_ONE"
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("reader", "writer", "compute")}
CHUNK = qsa_block.BLOCK_IDS  # 512 blocks: what a core sorts at once, and what a row keeps
CHUNK_TOKENS = 2048  # the tokens of a chunk
CHUNK_SHIFT = 11
SLOTS = qsa_block.SELECTION_WIDTH
MAX_BLOCKS = 65536  # the widest row tested (262144 tokens)
MAX_SPLITS = 64  # topk_large_indices' max_tree_splits: at most 6 children
MAX_CORE_CHUNKS = 16  # kernels' table buffer: one page address per chunk of a core
SURVIVOR_BYTES = 2 * fp.TILE_BYTES[ttnn.uint32]
# (name, dtype, page bytes, pages); common.h has the numbers
CBS = (
    ("cb_halves", ttnn.bfloat16, 2048, 4),  # a chunk's scores of both devices, twice
    ("cb_ids", ttnn.float32, 4 * CHUNK_TOKENS, 1),  # a row's 2048 tokens (raw words, as the op's index buffer)
    ("cb_meta", ttnn.uint32, 64, 1),  # the position, reader -> compute
    ("cb_meta_w", ttnn.uint32, 64, 1),  # the position, reader -> writer
    ("cb_landing", ttnn.uint32, SURVIVOR_BYTES // 2, 2),  # a child's survivor
    ("cb_send", ttnn.uint32, SURVIVOR_BYTES // 2, 2),  # this core's survivor
    ("cb_table", ttnn.uint32, 4 * MAX_CORE_CHUNKS, 1),  # what each chunk's block numbers gain
    ("cb_end", ttnn.uint32, 4 * (SLOTS - CHUNK_TOKENS), 1),  # a row's last 32 numbers
    ("cb_scratch", ttnn.uint32, 64 + 64 + 128, 1),  # reader: the position, up to two lines of the table
    ("cb_scratch_w", ttnn.uint32, 64 + 64, 1),  # writer: one line of the table
)


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    """The switch, read whenever a selection is issued (every launch captures its traces, so both forms can run in one
    process)."""

    value = (os.environ if environ is None else environ).get(ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {value!r}")
    return value == "1"


@dataclass(frozen=True)
class SelectPlan:
    rows: int
    blocks: int
    splits: int  # cores per row
    page_size: int


def plan(*, rows: int, blocks: int, requested: int | None, page_size: int | None, entries: int, grid):
    """The program's shape, or None where the three programs serve. ``requested`` is the top-k's ``num_row_splits``,
    ``entries`` the page table's width, ``page_size`` None for an unpaged cache."""

    if page_size is None or page_size < CHUNK_TOKENS or entries * page_size < blocks * qsa_block.COMPRESS_RATIO:
        return None  # smaller pages: a chunk has several, and one addition per chunk isn't enough
    if qsa_block.DEVICES != 2 or (CHUNK, qsa_block.COMPRESS_RATIO, SLOTS) != (512, 4, 2080):
        return None
    if requested is None or rows < 1 or blocks % qsa_block.SCORE_CHUNK or not CHUNK <= blocks <= MAX_BLOCKS:
        return None
    chunks = blocks // CHUNK
    splits = min(requested, MAX_SPLITS, grid.x * grid.y // rows, chunks)  # topk_large_indices' tree_splits
    if splits < 2 or -(-chunks // splits) > MAX_CORE_CHUNKS:
        return None  # one core per row has another order of equal scores; many rows give a core too many chunks
    return SelectPlan(rows, blocks, splits, page_size)


def tree(split: int, splits: int) -> tuple[int, list[int]]:
    """The parent of a row's core ``split`` and its children in the order they are merged, all cores at work."""

    low = split & -split if split else MAX_SPLITS
    return split & (split - 1) if split else 0, [
        split + (1 << b) for b in range(6) if 1 << b < low and split + (1 << b) < splits
    ]


def _expect(tensor, shape, dtype, label: str) -> None:
    if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(
            f"{label} must be {dtype} ROW_MAJOR {list(shape)}, got {tensor.dtype} {tensor.layout} {list(tensor.shape)}"
        )


def select_one_program(gathered, position, page_table, out, plan: SelectPlan):
    mesh = gathered.device()
    grid = mesh.compute_with_storage_grid_size()
    rows, splits = plan.rows, plan.splits
    order = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(rows * splits)]  # row r's cores: from r * splits
    noc = [mesh.worker_core_from_logical_core(core) for core in order]
    cores = fp.cells_to_ranges(order)
    work = []
    for i, core in enumerate(order):
        row, split = divmod(i, splits)
        parent, children = tree(split, splits)
        others = [noc[row * splits + s] for s in (parent, *children)]
        xy = [int(v) for c in others for v in (c.x, c.y)]
        work.append((core, [row, split, *xy, *[0] * (14 - len(xy))]))  # 2 + 2 + 2 * 6
    cbs = []
    for index, (name, dtype, page, pages) in enumerate(CBS):
        form = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        if name == "cb_ids":  # the untilized half tiles, as topk_large_indices sets it for 512
            form.face_geometry = ttnn.FaceGeometry(fp.FACE, 2)
        cbs.append(ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores, format_descriptors=[form]))
    named = {"rows": rows, "splits": splits, "width": plan.blocks, "page_shift": plan.page_size.bit_length() - 1}

    def kernel(make, name, tensors, **config):
        compile_args = [a for t in tensors for a in fp.accessor_args(t)]
        made = make(KERNELS[name], cores, compile_args, work, named=named, **config)
        made.common_runtime_args = [t.buffer_address() for t in tensors]
        return made

    return fp.program_descriptor(
        [
            kernel(fp.reader_kernel, "reader", (gathered, position, page_table)),
            kernel(fp.writer_kernel, "writer", (page_table, out)),
            kernel(fp.compute_kernel, "compute", (), fp32_dest=True, dst_full_sync=True, defines=_test_defines()),
        ],
        cbs=cbs,
        semaphores=[fp.semaphore_descriptor(i, cores) for i in range(2)],
    )


def _test_defines() -> list[tuple[str, str]]:
    """The simulator can't run topk_xl. There a device test leaves the sort out: blocks 0 to 511 are chosen."""

    return [("NO_SORT", "1")] if _NO_SORT else []


_NO_SORT = False  # tests only


def select_one(gathered, position, page_table, plan: SelectPlan):
    """The token rows ``[1, 1, rows, 2080]`` uint32 ROW_MAJOR (DRAM) of the positions P .. P + rows - 1.

    ``gathered`` is ``qsa_rows.gather_score_pages_live``'s (device d's row r chunk c of 1024 blocks at page ``d * rows *
    P + c * rows + r``), ``position`` P as uint32 ``[1, 1, 1, 1]``, ``page_table`` int32 ``[1, 1, 32, entries]``, of
    which row 0 is read."""

    from ..qsa_pages import page_table_entries

    pages = qsa_block.DEVICES * plan.rows * (plan.blocks // qsa_block.SCORE_CHUNK)
    _expect(gathered, (1, 1, pages, qsa_block.SCORE_CHUNK), ttnn.bfloat16, "gathered live score pages")
    _expect(position, (1, 1, 1, 1), ttnn.uint32, "the position")
    page_table_entries(page_table)  # validates the table
    out = fp.allocate((1, 1, plan.rows, SLOTS), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, gathered.device())
    return fp.run_program(
        [gathered, position, page_table, out], select_one_program(gathered, position, page_table, out, plan)
    )
