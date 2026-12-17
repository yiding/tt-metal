# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``greedy_tail``: the greedy epilogue's candidates and resolve as three data-movement programs around one gather.

``scan`` keeps each core's maximum of the local bf16 logits with its lowest id; ``merge`` on one core picks the local
maximum (lowest id on ties, as ttnn.argmax) and writes the candidate tensors and a packed fp32 row ``[value | id]``.
After one ``all_gather`` of the packed rows, ``resolve`` on one core takes the first maximum of ``value_d -
owner_tie_break[d]`` in owner order and writes ``id + lm_head_vocab_starts[owner]`` (fp32) into the token row. The RISC
integer / fp32 work rounds to nearest as the SFPU's fp32 ops do (BITWISE). Lanes (rows 1..32, row u = lane u) run the
same three programs over 64-byte packed rows; the MTP rows path keeps the chain.

TP geometry (``QWEN38_TP``): the local vocabulary is ``TP``-times wider than TP4's off TP4 (3880 / 7760 tiles at TP2 /
TP1); the one-row scan runs on ``SCAN_CORES`` = 40 x 4/TP cores (capped by the grid) so a core keeps about TP4's 49
tiles, and its staging is sized from the largest core's tile count (``scan_stage_pages``; TP4: 4 pages). The two
gathers go through ``contracts.TPCollectives`` (TP1: no collective).
"""

from __future__ import annotations

import struct
import zlib

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "greedy_tail"
TP_SIZE = tp_size_from_env()  # the process's TP width (registry.TP_ADMITTED says where the kernel serves)
CANDIDATE_ROW = "candidate_row"  # the sampling server's per-shard top-k row, folded into the scan and the merge
CANDIDATES = 32  # = embedding.SAMPLING_CANDIDATES_PER_DEVICE, the sampler's candidates per device
HEAD_GREEDY_FROM_ROWS = "mtp_head_greedy_from_rows"  # HT2: the split verify head's greedy ids from its candidate rows
TILE = fp.TILE
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("scan", "merge", "resolve", "rows_scan", "rows_merge", "rows_greedy")
}
CB_STAGE = 0
SCAN_CORES = 40 * 4 // TP_SIZE  # the one-row scan's cores (40 at TP4; capped by the compute grid)
LANE_SPLIT_ENV = "QWEN38_FUSED_GREEDY_TAIL_LANE_SPLIT"  # 0 runs the lanes' per-core all-rows scan
LANE_SPLIT_CORES = 128  # (row, tile-group) items over at most this many cores


def lane_split(environ=None) -> bool:
    import os

    return (os.environ if environ is None else environ).get(LANE_SPLIT_ENV, "1").strip() != "0"


SCAN_STAGE_PAGES = 4  # 49 tiles x 128 bytes of face rows + the 16-byte pair (+ the candidate list): TP4's staging
MERGE_STAGE_PAGES = 2  # zero tile + pairs + out
LIST_BYTES = 8 * CANDIDATES  # a core's candidate list: fp32 [values | ids]
RESOLVE_STAGE_PAGES = 3  # fp32 zero tile (4 KB) + three 64-byte reads
PACKED_LANES = 2  # the two-lane packed row [value | float(id)] (the composed chain's form; the kernels' rows == 1 path)
PACKED_LANES_ROWS = (
    16  # the 64-byte packed rows (the DRAM grain), [value | float(id) | zeros]: the lanes and the decode step
)
SCAN_ARGS = (
    "logits_addr",
    "pairs_addr",
    "first_tile",
    "tile_count",
    "core_index",
    "lists_addr",
    "row",
)  # lists: candidates; row: lane_split
MERGE_ARGS = (
    "pairs_addr",
    "zero_tile_addr",
    "values_addr",
    "indices_addr",
    "packed_addr",
    "lists_addr",
    "vocab_start_addr",
    "row_addr",
)
RESOLVE_ARGS = ("gathered_addr", "tie_break_addr", "vocab_starts_addr", "zero_tile_addr", "token_row_addr", "into_addr")
_ZERO_TILES = fp.MeshCache()


def _tp_all_gather(tensor, *, dim: int, memory_config):
    """``ttnn.all_gather`` over the TP axis (TP2 / TP4: the same call as before); TP1: a copy (no collective)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TPCollectives

    return TPCollectives().all_gather(tensor, dim=dim, memory_config=memory_config)


def _embedding():
    from models.demos.blackhole.qwen38_flash_next.ttnn import embedding

    return embedding


def prepare(mesh):
    """One zero bf16 tile and one zero fp32 tile ``[1,1,32,32]`` per mesh, uploaded once (before trace capture)."""

    import torch

    cached = _ZERO_TILES.get(mesh)
    if cached is None:
        zeros = torch.zeros(1, 1, TILE, TILE)
        value = tuple(
            ttnn.from_torch(
                zeros, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            for dtype in (ttnn.bfloat16, ttnn.float32)
        )
        cached = _ZERO_TILES.put(mesh, value)
    return cached


def _one_core(mesh):
    core = ttnn.CoreCoord(0, 0)
    return core, ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])


class LogitChunks:
    """D37 item 3a: the LM head's column chunks of one vocabulary shard in place of their concat.

    Each chunk is a one-row-tile DRAM interleaved bf16 TILE tensor ``[1,1,rows,width_c]`` (the chunk linears' outputs,
    in column order); ``scan`` and ``rows_scan`` read a core's tiles through (chunk, page) segments, so the 7.9 MB concat
    of the padded logits tile never runs. The values read are the concat's (a column copy), the tile ids global:
    bitwise. Shaped like the logits tensor for the hosts' checks (``shape``, ``dtype``, ``layout``)."""

    def __init__(self, tensors) -> None:
        tensors = tuple(tensors)
        if not tensors:
            raise ValueError("logit chunks need at least one chunk")
        first = tensors[0]
        rows = int(first.shape[2])
        for tensor in tensors:
            shape = tuple(int(v) for v in tensor.shape)
            if (
                len(shape) != 4
                or shape[:3] != (1, 1, rows)
                or shape[3] % TILE
                or tensor.dtype != ttnn.bfloat16
                or tensor.layout != ttnn.TILE_LAYOUT
                or tensor.memory_config().buffer_type != ttnn.BufferType.DRAM
                or tensor.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            ):
                raise ValueError(
                    f"logit chunks must be DRAM interleaved bf16 TILE [1,1,{rows},w], got {tensor.dtype} "
                    f"{tensor.layout} {shape}"
                )
        self.tensors = tensors
        self.tiles = tuple(int(t.shape[3]) // TILE for t in tensors)
        self.shape = (1, 1, rows, TILE * sum(self.tiles))
        self.dtype, self.layout = first.dtype, first.layout

    def device(self):
        return self.tensors[0].device()

    def tensor_topology(self):
        return self.tensors[0].tensor_topology()

    def segments(self, first: int, count: int) -> list[int]:
        """``[n, (addr, first page, pages) x n]`` covering global tiles ``first .. first + count - 1``."""

        out, start = [0], 0
        for tensor, tiles in zip(self.tensors, self.tiles):
            lo, hi = max(first, start), min(first + count, start + tiles)
            if lo < hi:
                out += [tensor.buffer_address(), lo - start, hi - lo]
                out[0] += 1
            start += tiles
        if sum(out[3::3]) != count:
            raise ValueError(f"tiles {first}..{first + count} are outside the {start} chunk tiles")
        return out


def _fused_head(logits):
    """The HT3 fused LM head form (``lm_head_topk.FusedHeadLogits``) of ``logits``, or None."""

    head = getattr(logits, "fused_head_form", None)
    return logits if head is not None else None


def _scan_source(logits):
    """``(accessor tensor, io tensors, segmented)`` of a logits tensor or :class:`LogitChunks`."""

    if isinstance(logits, LogitChunks):
        return logits.tensors[0], list(logits.tensors), True
    return logits, [logits], False


def _rows_of(logits) -> int:
    shape = tuple(int(v) for v in logits.shape)
    if len(shape) != 4 or shape[:2] != (1, 1) or logits.dtype != ttnn.bfloat16 or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"greedy_tail logits must be bf16 TILE [1,1,rows,vocab], got {logits.dtype} {logits.layout} {shape}"
        )
    if shape[3] % TILE:
        raise ValueError(f"greedy_tail logits width must be whole tiles, got {shape[3]}")
    return shape[2]


def scan_stage_pages(tiles_per_core: int, candidates: int = 0) -> int:
    """The one-row scan's staging in 2 KB pages: ``tiles_per_core`` x 128 bytes of face-row grains, the 16-byte pair at
    the next 16-byte boundary and (``candidates``) the core's list after it (scan.cpp's layout); at least TP4's 4."""

    need = ((128 * tiles_per_core + 15) & ~15) + 16 + 8 * candidates
    return max(SCAN_STAGE_PAGES, -(-need // 2048))


def merge_stage_pages(rows: int, cores: int, packed_lanes: int, candidates: int = 0) -> int:
    """The merge's staging for ``rows`` rows: the zero tile, the pairs rows, the packed rows and the indices row; with
    ``candidates`` the cores' lists, the vocab-start read and the shard row after them (merge.cpp's layout)."""

    if rows == 1 and packed_lanes == PACKED_LANES and not candidates:
        return MERGE_STAGE_PAGES
    pairs_bytes = ((16 * cores) + 63) & ~63
    if not candidates:
        return -(-(2048 + rows * pairs_bytes + rows * 4 * packed_lanes + 64) // 2048)
    lists = ((2048 + rows * pairs_bytes + rows * 4 * packed_lanes + 128) + 63) & ~63
    return -(-(lists + cores * 8 * candidates + 64 + 8 * candidates) // 2048)


def greedy_candidates(
    logits,
    *,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    packed_lanes: int = PACKED_LANES,
    candidates: int = 0,
    vocab_start=None,
) -> tuple:
    """``(local_values bf16 TILE [1,1,rows,1], local_indices uint32 [1,1,rows], packed fp32 ROW_MAJOR
    [1,1,rows,packed_lanes])`` of the ``rows`` valid rows; row r's lane of the value tile is (r, 0).

    With ``candidates`` (rows = 1) the same programs also return the shard's candidate row, fp32 ROW_MAJOR
    ``[1,1,1,2 * candidates]`` = [values | global ids], the ids rebased by ``vocab_start``."""

    rows = _rows_of(logits)
    if not 1 <= rows <= TILE:
        raise ValueError(f"greedy_tail candidates take 1..{TILE} rows (one row tile), got {rows}")
    if packed_lanes not in (PACKED_LANES, PACKED_LANES_ROWS):
        raise ValueError(f"packed_lanes must be {PACKED_LANES} or {PACKED_LANES_ROWS}, got {packed_lanes}")
    if candidates not in (0, CANDIDATES):
        raise ValueError(f"candidates is 0 or {CANDIDATES}, got {candidates}")
    if candidates and rows != 1:
        raise ValueError("the candidate row folds into the one-row scan (the decode step)")
    if candidates and vocab_start is None:
        raise ValueError("the candidate row needs the shard's vocab-start tile")
    mesh = logits.device()
    tiles = int(logits.shape[3]) // TILE
    zero_bf16, _zero_fp32 = prepare(mesh)
    head = _fused_head(logits)
    if head is not None:
        # HT3: the fused head's per-item row maxima (its items interleave id ranges: merge's id tie-break)
        if candidates:
            raise ValueError("the fused LM head's greedy pairs carry no candidate row")
        pairs = head.pairs()
        pairs_per_row = head.items
        defines = [("GT_ID_TIES", "1")]
    else:
        grid = mesh.compute_with_storage_grid_size()
        split = rows > 1 and lane_split()
        if split:
            # (row, tile group) items in linear core order: core r * G + g takes row r, tile group g
            groups = max(1, min(LANE_SPLIT_CORES // rows, tiles, grid.x * grid.y // rows))
            ranges = fp.split_work(tiles, mesh, cores=groups)
            cores = fp.split_work(rows * len(ranges), mesh, cores=rows * len(ranges))
            work = [
                fp.CoreWork(core=c.core, start=ranges[i % len(ranges)].start, count=ranges[i % len(ranges)].count)
                for i, c in enumerate(cores)
            ]
            item_row = [i // len(ranges) for i in range(len(work))]
            item_group = [i % len(ranges) for i in range(len(work))]
            pairs_per_row = len(ranges)
        else:
            work = fp.split_work(tiles, mesh, cores=min(SCAN_CORES, tiles, grid.x * grid.y))
            item_row = [0] * len(work)
            item_group = list(range(len(work)))
            pairs_per_row = len(work)
        grid = fp.core_rectangle(work, mesh)
        # 16 bytes per pair, the row padded to the 64-byte DRAM read grain
        pairs_lanes = -(-4 * pairs_per_row // 16) * 16
        pairs = fp.allocate((1, 1, rows, pairs_lanes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
        lists = row = None
        if candidates:
            lists = fp.allocate(
                (1, 1, len(work), 2 * candidates), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config
            )
            row = fp.allocate((1, 1, 1, 2 * candidates), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
        source, sources, segmented = _scan_source(logits)
        scan_tensors = [source, pairs] + ([lists] if candidates else [])
        defines = [("GT_CANDIDATE_ROW", "1")] if candidates else []  # the kernels' list / row branches (see scan.cpp)
        scan = fp.reader_kernel(
            KERNELS["scan"],
            grid,
            [a for t in scan_tensors for a in fp.accessor_args(t)],
            [
                (
                    w.core,
                    [source.buffer_address(), pairs.buffer_address(), w.start, w.count, item_group[i]]
                    + ([lists.buffer_address()] if candidates else [0])
                    + ([item_row[i]] if split else [0] if segmented else [])
                    + (logits.segments(w.start, w.count) if segmented else []),
                )
                for i, w in enumerate(work)
            ],
            defines=defines,
            named={
                "cb_stage": CB_STAGE,
                "lanes_per_tile": TILE,
                "rows": rows,
                "candidates": candidates,
                "lane_split": int(split),
                "segmented": int(segmented),
            },
        )
        scan_tensors = sources + scan_tensors[1:]
        if rows == 1:
            scan_pages = scan_stage_pages(max(w.count for w in work), candidates)
        elif split:
            scan_pages = -(
                -(128 * max(w.count for w in work) + 16) // 2048
            )  # 128 bytes per tile (its two grains) + the pair
        else:
            scan_pages = max(w.count for w in work) + 1  # one 2 KB slot per tile + the pairs
        fp.run_program(
            scan_tensors,
            fp.program_descriptor([scan], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, 2048, scan_pages, grid)]),
        )
    values = fp.allocate((1, 1, rows, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config)
    indices = fp.allocate((1, 1, rows), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    packed = fp.allocate((1, 1, rows, packed_lanes), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    core, one = _one_core(mesh)
    tensors = [pairs, zero_bf16, values, indices, packed] + ([lists, vocab_start, row] if candidates else [])
    cores = pairs_per_row  # the merge compares the pairs of each row: the tile groups (lane_split) or the scan cores
    merge = fp.reader_kernel(
        KERNELS["merge"],
        one,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(core, [t.buffer_address() for t in tensors])],
        defines=defines,
        named={
            "cb_stage": CB_STAGE,
            "cores": cores,
            "rows": rows,
            "packed_lanes": packed_lanes,
            "candidates": candidates,
        },
    )
    fp.run_program(
        tensors,
        fp.program_descriptor(
            [merge],
            cbs=[
                fp.cb_descriptor(
                    CB_STAGE, ttnn.bfloat16, 2048, merge_stage_pages(rows, cores, packed_lanes, candidates), one
                )
            ],
        ),
    )
    if head is None:
        ttnn.deallocate(pairs)
    if candidates:
        ttnn.deallocate(lists)
    for tensor in (values, indices, packed) + ((row,) if candidates else ()):
        tensor.update_tensor_topology(logits.tensor_topology())  # local partials, as the chain's argmax / max outputs
    return (values, indices, packed, row) if candidates else (values, indices, packed)


def greedy_candidates_composed(logits, *, memory_config=ttnn.DRAM_MEMORY_CONFIG) -> tuple:
    """The chain op for op; ``packed`` is built from its two outputs with the chain's widening ops for comparison."""

    rows = _rows_of(logits)
    row_major = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT)
    local_indices = ttnn.argmax(row_major, dim=-1, keepdim=False)
    ttnn.deallocate(row_major)
    columns = 32
    width = int(logits.shape[3])
    grid_rows = ((width + columns - 1) // columns + 31) // 32 * 32
    padded = ttnn.pad(logits, [(0, 0), (0, 0), (0, 0), (0, grid_rows * columns - width)], value=-1e30)
    grid = ttnn.reshape(padded, (1, rows, grid_rows, columns))
    partial = ttnn.max(grid, dim=-1)
    partial_rows = ttnn.reshape(partial, (1, 1, rows, grid_rows))
    local_values = ttnn.max(partial_rows, dim=-1, keepdim=True)
    for tensor in (padded, grid, partial, partial_rows):
        ttnn.deallocate(tensor)
    values_fp32 = ttnn.typecast(
        ttnn.to_layout(local_values, ttnn.ROW_MAJOR_LAYOUT), ttnn.float32, memory_config=memory_config
    )
    index_fp32 = ttnn.typecast(ttnn.reshape(local_indices, (1, 1, rows, 1)), ttnn.float32, memory_config=memory_config)
    packed = ttnn.concat([values_fp32, index_fp32], dim=3, memory_config=memory_config)
    ttnn.deallocate(values_fp32)
    ttnn.deallocate(index_fp32)
    return local_values, local_indices, packed


def resolve(gathered, tie_break, vocab_starts, *, into=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The token row (fp32 TILE ``[1,1,1,32]``, lane r = row r's global id, other lanes 0.0) from the gathered packed
    rows ``[1,1,rows,devices*stride]``; ``into`` (a resident TOKEN_ROW) receives the same tile from the same program.
    """

    embedding = _embedding()
    devices = int(tie_break.shape[3])
    shape = tuple(int(v) for v in gathered.shape)
    if into is not None and (
        tuple(into.shape) != embedding.TOKEN_ROW_SHAPE or into.dtype != ttnn.float32 or into.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"greedy_tail resolve copies into an fp32 TILE token row {embedding.TOKEN_ROW_SHAPE}")
    if (
        gathered.dtype != ttnn.float32
        or gathered.layout != ttnn.ROW_MAJOR_LAYOUT
        or len(shape) != 4
        or shape[:2] != (1, 1)
        or not 1 <= shape[2] <= TILE
        or shape[3] % devices
        or shape[3] // devices not in (PACKED_LANES, PACKED_LANES_ROWS)
    ):
        raise ValueError(
            f"greedy_tail resolve takes the fp32 ROW_MAJOR gathered packed rows [1,1,rows,{devices}*(2|16)], got {shape}"
        )
    rows, stride = shape[2], shape[3] // devices
    mesh = gathered.device()
    _zero_bf16, zero_fp32 = prepare(mesh)
    token_row = fp.allocate(embedding.TOKEN_ROW_SHAPE, ttnn.float32, ttnn.TILE_LAYOUT, mesh, memory_config)
    core, one = _one_core(mesh)
    tensors = [gathered, tie_break, vocab_starts, zero_fp32, token_row, token_row if into is None else into]
    kernel = fp.reader_kernel(
        KERNELS["resolve"],
        one,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(core, [t.buffer_address() for t in tensors])],
        named={
            "cb_stage": CB_STAGE,
            "devices": devices,
            "copy_into": 0 if into is None else 1,
            "rows": rows,
            "stride": stride,
        },
    )
    row_bytes = (devices * stride * 4 + 63) & ~63
    pages = RESOLVE_STAGE_PAGES if rows == 1 and stride == PACKED_LANES else -(-(4096 + rows * row_bytes + 128) // 4096)
    fp.run_program(
        tensors,
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.float32, 4096, pages, one)]),
    )
    token_row.update_tensor_topology(tie_break.tensor_topology())  # replicated, as the chain's token row
    return token_row


def resolve_composed(
    gathered_values, gathered_indices, tie_break, vocab_starts, unit_column, *, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """The chain's post-gather ops of ``resolve_greedy_on_device`` on the gathered bf16 TILE values ``[1,1,1,devices]`` and
    uint32 ROW_MAJOR indices ``[1,1,1,devices]``."""

    values_row_major = ttnn.to_layout(gathered_values, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    values_fp32 = ttnn.typecast(values_row_major, ttnn.float32, memory_config=memory_config)
    ranked = ttnn.subtract(values_fp32, tie_break, memory_config=memory_config)
    owner = ttnn.argmax(ranked, dim=-1, keepdim=True)
    index_fp32 = ttnn.typecast(gathered_indices, ttnn.float32, memory_config=memory_config)
    candidate_tokens = ttnn.add(index_fp32, vocab_starts, memory_config=memory_config)
    token = ttnn.gather(candidate_tokens, 3, owner, memory_config=memory_config)
    token_wide = ttnn.multiply(token, unit_column, memory_config=memory_config)
    token_row = ttnn.to_layout(token_wide, ttnn.TILE_LAYOUT, memory_config=memory_config)
    for tensor in (values_row_major, values_fp32, ranked, owner, index_fp32, candidate_tokens, token, token_wide):
        ttnn.deallocate(tensor)
    return token_row


def resolve_lanes_composed(
    gathered_values, gathered_indices, tie_break, vocab_starts, *, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """The lanes chain's post-gather ops on the gathered bf16 TILE values ``[1,1,rows,devices]`` and uint32 ROW_MAJOR
    indices ``[1,1,rows,devices]``."""

    embedding = _embedding()
    rows = int(gathered_values.shape[2])
    values_fp32 = ttnn.typecast(gathered_values, ttnn.float32, memory_config=memory_config)
    tie = ttnn.to_layout(tie_break, ttnn.TILE_LAYOUT, memory_config=memory_config)
    ranked_tile = ttnn.subtract(values_fp32, tie, memory_config=memory_config)
    ranked = ttnn.to_layout(ranked_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    owner = ttnn.argmax(ranked, dim=-1, keepdim=True)
    index_tile = ttnn.to_layout(gathered_indices, ttnn.TILE_LAYOUT, memory_config=memory_config)
    index_fp32 = ttnn.typecast(index_tile, ttnn.float32, memory_config=memory_config)
    starts = ttnn.to_layout(vocab_starts, ttnn.TILE_LAYOUT, memory_config=memory_config)
    candidate_tile = ttnn.add(index_fp32, starts, memory_config=memory_config)
    candidate_tokens = ttnn.to_layout(candidate_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    token_column = ttnn.gather(candidate_tokens, 3, owner, memory_config=memory_config)
    transients = [
        values_fp32,
        tie,
        ranked_tile,
        ranked,
        owner,
        index_tile,
        index_fp32,
        starts,
        candidate_tile,
        candidate_tokens,
    ]
    if rows < TILE:
        padded = ttnn.pad(token_column, [(0, 0), (0, 0), (0, TILE - rows), (0, 0)], value=0.0)
        transients.append(token_column)
        token_column = padded
    token_lanes = ttnn.reshape(token_column, embedding.TOKEN_ROW_SHAPE)
    token_row = ttnn.to_layout(token_lanes, ttnn.TILE_LAYOUT, memory_config=memory_config)
    for tensor in transients:
        ttnn.deallocate(tensor)
    ttnn.deallocate(token_lanes)
    return token_row


def greedy_candidates_lanes_fused(lm_head, logits):
    """``Qwen38TTNNLMHead.greedy_candidates_lanes`` on the fused programs, producing packed rows ``[1,1,rows,16]``."""

    embedding = _embedding()
    rows = lm_head._validate_logits(logits)
    values, indices, packed = greedy_candidates(logits.tensor, packed_lanes=PACKED_LANES_ROWS)
    for tensor, shape in (
        (indices, (1, 1, rows)),
        (values, (1, 1, rows, 1)),
        (packed, (1, 1, rows, PACKED_LANES_ROWS)),
    ):
        lm_head.mesh_contract.mark_local_partial(
            tensor, replicated_reference=lm_head.weights.replicated_anchor, expected_shape=shape
        )
    return embedding.Qwen38GreedyCandidates(
        local_indices=indices, local_values=values, rows=rows, vocab_ranges=lm_head.weights.vocab_ranges, packed=packed
    )


def resolve_greedy_lanes_on_device_fused(lm_head, candidates):
    """``Qwen38TTNNLMHead.resolve_greedy_lanes_on_device`` with one gather and the resolve program; candidates without
    a packed row take the chain."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    embedding = _embedding()
    if getattr(candidates, "packed", None) is None:
        return type(lm_head).resolve_greedy_lanes_on_device(lm_head, candidates)
    rows = embedding.require_lane_count(candidates.rows, label="greedy candidate rows")
    if candidates.vocab_ranges != lm_head.weights.vocab_ranges:
        raise ValueError("greedy candidates have different vocabulary ownership")
    if lm_head.collective_topology != ttnn.Topology.Linear:
        raise RuntimeError("on-device greedy resolve requires Linear topology")
    if tuple(int(v) for v in candidates.packed.shape) != (1, 1, rows, PACKED_LANES_ROWS):
        raise ValueError(f"lane greedy candidates need packed rows [1,1,{rows},{PACKED_LANES_ROWS}]")
    lm_head.mesh_contract.validate_tensor(candidates.packed, placement=TensorPlacement.LOCAL_PARTIAL)
    constants = lm_head.weights.token_row
    gathered = _tp_all_gather(candidates.packed, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    lm_head.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    token_row = resolve(gathered, constants.owner_tie_break, constants.lm_head_vocab_starts)
    ttnn.deallocate(gathered)
    lm_head.mesh_contract.validate_tensor(token_row, placement=TensorPlacement.REPLICATED)
    return token_row


def greedy_candidates_fused(lm_head, logits, *, values_by_gather: bool = False, candidate_row=None):
    """``Qwen38TTNNLMHead.greedy_candidates`` on the fused programs for one row; other rows keep the chain.

    With ``candidate_row`` the programs also produce the shard's candidate row (``shard_row``) for
    ``sampling_candidates_fused``."""

    embedding = _embedding()
    rows = lm_head._validate_logits(logits)
    fused_head = _fused_head(logits.tensor) is not None  # HT3: 1..4 rows, the head's pairs (merge's rows form)
    if rows != 1 and not fused_head:
        return type(lm_head).greedy_candidates(lm_head, logits, values_by_gather=values_by_gather)
    if fused_head and candidate_row is not None:
        raise ValueError("the fused LM head's greedy form carries no candidate row")
    # the 64-byte packed row: an 8-byte row would be padded to the 64-byte alignment and take all_gather's slower
    # composite path
    if candidate_row is None:
        values, indices, packed = greedy_candidates(logits.tensor, packed_lanes=PACKED_LANES_ROWS)
        row = None
    else:
        values, indices, packed, row = greedy_candidates(
            logits.tensor,
            packed_lanes=PACKED_LANES_ROWS,
            candidates=CANDIDATES,
            vocab_start=candidate_row.shard_vocab_start,
        )
    marked = [(indices, (1, 1, rows)), (values, (1, 1, rows, 1)), (packed, (1, 1, rows, PACKED_LANES_ROWS))]
    if row is not None:
        marked.append((row, (1, 1, 1, 2 * CANDIDATES)))
    for tensor, shape in marked:
        lm_head.mesh_contract.mark_local_partial(
            tensor, replicated_reference=lm_head.weights.replicated_anchor, expected_shape=shape
        )
    return embedding.Qwen38GreedyCandidates(
        local_indices=indices,
        local_values=values,
        rows=rows,
        vocab_ranges=lm_head.weights.vocab_ranges,
        packed=packed,
        shard_row=row,
    )


def sampling_candidates_fused(lm_head, logits, constants, *, into=None, candidates=None):
    """``Qwen38TTNNLMHead.sampling_candidates`` from the scan's shard row: one all_gather into the replicated candidate
    row, copied into ``into`` (``constants.readback_row`` by default). Callers without the scan's row take the chain."""

    embedding = _embedding()
    if candidates is None or getattr(candidates, "shard_row", None) is None:
        return type(lm_head).sampling_candidates(lm_head, logits, constants, into=into)
    rows = lm_head._validate_logits(logits)
    if rows != 1:
        raise ValueError(f"the scan's candidate row is the one-row step's, got {rows} rows")
    constants.validate(lm_head.mesh_contract)
    target = constants.readback_row if into is None else into
    row = _tp_all_gather(candidates.shard_row, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(candidates.shard_row)
    shape = tuple(int(v) for v in row.shape)
    if (
        shape != embedding.SAMPLING_CANDIDATE_ROW_SHAPE
        or row.dtype != ttnn.float32
        or row.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise RuntimeError(
            f"the gathered candidate row must be fp32 ROW_MAJOR {embedding.SAMPLING_CANDIDATE_ROW_SHAPE}, got {row.dtype} {row.layout} {shape}"
        )
    lm_head.mesh_contract.validate_tensor(row, placement=embedding.TensorPlacement.REPLICATED)
    ttnn.copy(row, target)
    return row


def _even_ranges(units: int, parts: int) -> list[tuple[int, int]]:
    base, extra = divmod(units, parts)
    ranges, start = [], 0
    for i in range(parts):
        count = base + (1 if i < extra else 0)
        ranges.append((start, count))
        start += count
    return ranges


ROWS_SCAN_RISCS = 2  # rows_scan runs on both data-movement RISCs of a core, one (row, tile group) item each


def rows_scan_groups(rows: int, tiles: int, grid_cores: int) -> int:
    """D32: the candidate rows' tile groups per row: the grid's data-movement RISCs shared by the rows (one (row, group)
    item each), at least one group and at most one tile per group."""

    return max(1, min(tiles, ROWS_SCAN_RISCS * grid_cores // rows))


def rows_scan_stage_pages(tiles_per_core: int, candidates: int = CANDIDATES) -> int:
    """rows_scan.cpp's staging in 2 KB pages: 128 bytes of face-row grains per tile, then the list at the next 64-byte
    boundary."""

    return -(-((((128 * tiles_per_core) + 63) & ~63) + 8 * candidates) // 2048)


def rows_merge_stage_pages(groups: int, candidates: int = CANDIDATES) -> int:
    """rows_merge.cpp's staging in 2 KB pages: the row's lists, the vocab-start read and the merged row."""

    return -(-((((groups * 8 * candidates) + 63) & ~63) + 64 + 8 * candidates) // 2048)


def key_runtime_arg_counts(descriptor, runtime_args) -> None:
    """Put rows_scan's per-core runtime-arg counts into ``descriptor``'s program cache key (``custom_program_hash``).

    generic_op's program hash counts the cores with runtime args but not each core's arg count, and a cache hit
    requires every core's count to equal the cached program's (``validate_cached_runtime_arg_counts``, a TT_FATAL
    "Runtime args size mismatch"). rows_scan's segmented form has 6 + 1 + 3 n args per core (n = the chunks its tile
    range spans), so two row counts with the same items, cores and stage pages (rows 1 / 2 at TP2 on 130 cores, 2 / 4
    at TP4) hashed equal with different counts. The key is the structural hash combined with every kernel's counts in
    core order; the kernels' compile-time args are unchanged, so no extra JIT builds. ``runtime_args``: per kernel, its
    (core, args) list."""

    if not isinstance(descriptor, ttnn.ProgramDescriptor):  # a plan's template (fp.ProgramPlan) keys itself
        return
    layout = zlib.crc32(
        struct.pack(f"<{sum(len(k) for k in runtime_args)}I", *(len(a) for k in runtime_args for _c, a in k))
    )
    base = ttnn.compute_program_descriptor_hash(descriptor)
    descriptor.custom_program_hash = (base ^ (layout * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF


def rows_scan_program(logits, lists, mesh, *, rows: int, candidates: int = CANDIDATES):
    """rows_scan's ProgramDescriptor for :func:`candidate_rows` (``lists`` the [1,1,rows*groups,2*candidates] output)."""

    source, _sources, segmented = _scan_source(logits)
    tiles = int(logits.shape[3]) // TILE
    grid = mesh.compute_with_storage_grid_size()
    groups = rows_scan_groups(rows, tiles, grid.x * grid.y)
    ranges = _even_ranges(tiles, groups)  # (first tile, count) per group, in id order
    items = rows * groups
    cores = fp.split_work(-(-items // ROWS_SCAN_RISCS), mesh, cores=-(-items // ROWS_SCAN_RISCS))
    pages = rows_scan_stage_pages(max(count for _, count in ranges))
    kernels, cbs, layout = [], [], []
    for risc, make in enumerate((fp.reader_kernel, fp.writer_kernel)):
        # item i runs on core i // 2, the reader RISC for even i and the writer RISC for odd i, each with its own CB
        mine = [(i, cores[i // ROWS_SCAN_RISCS]) for i in range(risc, items, ROWS_SCAN_RISCS)]
        if not mine:
            continue
        risc_grid = fp.core_set(core for _, core in mine)
        runtime_args = [
            (
                core.core,
                [
                    source.buffer_address(),
                    lists.buffer_address(),
                    ranges[i % groups][0],
                    ranges[i % groups][1],
                    i // groups,
                    i,
                ]
                + (logits.segments(*ranges[i % groups]) if segmented else []),
            )
            for i, core in mine
        ]
        kernels.append(
            make(
                KERNELS["rows_scan"],
                risc_grid,
                [a for t in (source, lists) for a in fp.accessor_args(t)],
                runtime_args,
                named={
                    "cb_stage": CB_STAGE + risc,
                    "lanes_per_tile": TILE,
                    "candidates": candidates,
                    "segmented": int(segmented),
                },
            )
        )
        cbs.append(fp.cb_descriptor(CB_STAGE + risc, ttnn.bfloat16, 2048, pages, risc_grid))
        layout.append(runtime_args)
    descriptor = fp.program_descriptor(kernels, cbs=cbs)
    key_runtime_arg_counts(descriptor, layout)
    return descriptor


def candidate_rows(logits, *, vocab_start, memory_config=ttnn.DRAM_MEMORY_CONFIG, candidates: int = CANDIDATES):
    """D32: each valid row's shard candidate row, fp32 ROW_MAJOR ``[1,1,rows,2 * candidates]`` = [values | global ids]
    (the chain's per-shard pack before its all_gather) from two data-movement programs: ``rows_scan`` keeps each (row,
    tile group) item's top ``candidates`` (two items per core, one on each data-movement RISC) and ``rows_merge`` (one
    core per row) merges a row's groups. Values are the
    chain's lane for lane; ids in (value desc, id asc) order, a tie across the ``candidates``-th place keeping the lowest
    ids (the one-row candidate row's rule)."""

    rows = _rows_of(logits)
    if not 1 <= rows <= TILE:
        raise ValueError(f"candidate rows take 1..{TILE} rows (one row tile), got {rows}")
    if candidates != CANDIDATES:
        raise ValueError(f"candidates is {CANDIDATES}, got {candidates}")
    mesh = logits.device()
    head = _fused_head(logits)
    if head is not None:
        # HT3: the fused head's per-item top-32 lists (interleaved id ranges: rows_merge's id tie-break)
        return _merge_rows(head.lists(), head.items, rows, vocab_start, memory_config, logits, id_ties=True)
    sources = _scan_source(logits)[1]
    tiles = int(logits.shape[3]) // TILE
    grid = mesh.compute_with_storage_grid_size()
    groups = rows_scan_groups(rows, tiles, grid.x * grid.y)
    lists = fp.allocate((1, 1, rows * groups, 2 * candidates), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    descriptor = rows_scan_program(logits, lists, mesh, rows=rows, candidates=candidates)
    fp.run_program([*sources, lists], descriptor)
    out = _merge_rows(lists, groups, rows, vocab_start, memory_config, logits)
    ttnn.deallocate(lists)
    return out


def _merge_rows(lists, groups, rows, vocab_start, memory_config, logits, *, id_ties: bool = False):
    """rows_merge (one core per row) of ``groups`` lists per row into the shard's candidate rows; ``id_ties``: equal
    values by the lowest id (the fused head's items interleave id ranges) instead of the group order."""

    candidates = CANDIDATES
    mesh = lists.device()
    out = fp.allocate((1, 1, rows, 2 * candidates), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    row_cores = fp.split_work(rows, mesh, cores=rows)
    merge_grid = fp.core_rectangle(row_cores, mesh)
    tensors = [lists, vocab_start, out]
    merge = fp.reader_kernel(
        KERNELS["rows_merge"],
        merge_grid,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(c.core, [t.buffer_address() for t in tensors] + [r]) for r, c in enumerate(row_cores)],
        defines=[("GT_ID_TIES", "1")] if id_ties else [],
        named={"cb_stage": CB_STAGE, "groups": groups, "candidates": candidates},
    )
    fp.run_program(
        tensors,
        fp.program_descriptor(
            [merge], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.bfloat16, 2048, rows_merge_stage_pages(groups), merge_grid)]
        ),
    )
    out.update_tensor_topology(logits.tensor_topology())  # local partials, as the chain's per-shard pack
    return out


def sampling_candidates_rows_fused(lm_head, logits, constants, *, into=None):
    """D32 (the split's ``fused_candidates``): ``Qwen38TTNNLMHead.sampling_candidates`` for 1..32 rows from
    :func:`candidate_rows` and the chain's one all_gather, copied into ``into`` (``constants.readback_row`` by
    default); returns the gathered replicated rows ``[1,1,rows,SAMPLING_CANDIDATE_ROW_SHAPE[3]]``."""

    embedding = _embedding()
    rows = lm_head._validate_logits(logits)
    if not 1 <= rows <= TILE:
        raise TypeError(f"sampling candidates require 1..{TILE}-row logits, got {rows} rows")
    if lm_head.collective_topology != ttnn.Topology.Linear:
        raise RuntimeError("sampling candidates require Linear topology")
    constants.validate(lm_head.mesh_contract)
    target = constants.readback_row if into is None else into
    row_shape = (1, 1, rows, embedding.SAMPLING_CANDIDATE_ROW_SHAPE[3])
    if (
        tuple(int(v) for v in target.shape) != row_shape
        or target.dtype != ttnn.float32
        or target.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise RuntimeError(f"sampling candidates readback must be fp32 ROW_MAJOR {row_shape}, got {target.shape}")
    shard = candidate_rows(logits.tensor, vocab_start=constants.shard_vocab_start)
    lm_head.mesh_contract.mark_local_partial(
        shard, replicated_reference=lm_head.weights.replicated_anchor, expected_shape=(1, 1, rows, 2 * CANDIDATES)
    )
    row = _tp_all_gather(shard, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(shard)
    shape = tuple(int(v) for v in row.shape)
    if shape != row_shape or row.dtype != ttnn.float32 or row.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise RuntimeError(
            f"the gathered candidate rows must be fp32 ROW_MAJOR {row_shape}, got {row.dtype} {row.layout} {shape}"
        )
    lm_head.mesh_contract.validate_tensor(row, placement=embedding.TensorPlacement.REPLICATED)
    ttnn.copy(row, target)
    return row


def sampling_candidates_chain(lm_head, logits, constants, *, into=None, candidates=None):
    """The chain: per shard ``ttnn.topk``, the typecasts, the rebase, the pack and its all_gather (``candidates`` unused)."""

    return type(lm_head).sampling_candidates(lm_head, logits, constants, into=into)


def resolve_greedy_on_device_fused(lm_head, candidates, *, into=None):
    """``Qwen38TTNNLMHead.resolve_greedy_on_device`` with one gather and the resolve program, which also writes
    ``into``; candidates without a packed row take the chain."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    embedding = _embedding()
    if getattr(candidates, "packed", None) is None:
        return type(lm_head).resolve_greedy_on_device(lm_head, candidates, into=into)
    if candidates.rows != 1:
        raise TypeError("on-device greedy resolve requires single-token Qwen38GreedyCandidates")
    if candidates.vocab_ranges != lm_head.weights.vocab_ranges:
        raise ValueError("greedy candidates have different vocabulary ownership")
    if lm_head.collective_topology != ttnn.Topology.Linear:
        raise RuntimeError("on-device greedy resolve requires Linear topology")
    lm_head.mesh_contract.validate_tensor(candidates.packed, placement=TensorPlacement.LOCAL_PARTIAL)
    constants = lm_head.weights.token_row
    gathered = _tp_all_gather(candidates.packed, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    lm_head.mesh_contract.validate_tensor(gathered, placement=TensorPlacement.REPLICATED)
    token_row = resolve(gathered, constants.owner_tie_break, constants.lm_head_vocab_starts, into=into)
    ttnn.deallocate(gathered)
    lm_head.mesh_contract.validate_tensor(token_row, placement=TensorPlacement.REPLICATED)
    return token_row


def rows_greedy(candidate_rows, tie_break, *, sentinel: int, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """HT2: the per-row global greedy ids from the gathered canonical candidate rows (fp32 ROW_MAJOR
    ``[1,1,rows,devices * 2 * CANDIDATES]``, each device's list [values | global ids] in (value desc, id asc) order with
    -0.0 as +0.0: :func:`candidate_rows` and its all_gather) as the fp32 ROW_MAJOR token row ``[1,1,1,32]``: lane r =
    row r's id, lanes past ``rows`` = ``sentinel``. One data-movement program on one core (``rows_greedy.cpp``).

    Each device's lane 0 is its local argmax with the lowest id (ttnn.argmax's first maximum, -0.0 == +0.0), so the
    owner rule (value - ``tie_break[d]``, the first maximum in owner order: ``resolve_greedy_rows_on_device``) gives
    the rows greedy chain's ids bitwise (sampler_tail's ``greedy_from_row`` argument, D37 item 2), and the sentinel
    lanes are the chain's concat with the sentinel tail."""

    shape = tuple(int(v) for v in candidate_rows.shape)
    devices = int(tie_break.shape[3])
    if (
        candidate_rows.dtype != ttnn.float32
        or candidate_rows.layout != ttnn.ROW_MAJOR_LAYOUT
        or len(shape) != 4
        or shape[:2] != (1, 1)
        or not 1 <= shape[2] <= TILE
        or shape[3] != devices * 2 * CANDIDATES
    ):
        raise ValueError(
            f"rows_greedy takes the gathered fp32 ROW_MAJOR candidate rows [1,1,1..32,{devices * 2 * CANDIDATES}], "
            f"got {candidate_rows.dtype} {candidate_rows.layout} {shape}"
        )
    if tie_break.dtype != ttnn.float32 or tie_break.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(
            f"rows_greedy's owner tie-break must be fp32 ROW_MAJOR, got {tie_break.dtype} {tie_break.layout}"
        )
    rows = shape[2]
    mesh = candidate_rows.device()
    lanes = fp.allocate((1, 1, 1, TILE), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    core, one = _one_core(mesh)
    tensors = [candidate_rows, tie_break, lanes]
    kernel = fp.reader_kernel(
        KERNELS["rows_greedy"],
        one,
        [a for t in tensors for a in fp.accessor_args(t)],
        [(core, [t.buffer_address() for t in tensors])],
        named={
            "cb_stage": CB_STAGE,
            "rows": rows,
            "devices": devices,
            "sentinel_bits": struct.unpack("<I", struct.pack("<f", float(sentinel)))[0],
        },
    )
    stage_bytes = TILE * 4 + 64 + rows * devices * 2 * CANDIDATES * 4
    fp.run_program(
        tensors,
        fp.program_descriptor([kernel], cbs=[fp.cb_descriptor(CB_STAGE, ttnn.float32, stage_bytes, 1, one)]),
    )
    lanes.update_tensor_topology(candidate_rows.tensor_topology())  # replicated, as the chain's token lanes
    return lanes


def head_greedy_from_rows_enabled(environ=None) -> bool:
    """HT2: whether a split verify head with canonical candidate rows takes its greedy ids from them
    (``QWEN38_FUSED_OFF`` naming ``mtp_head_greedy_from_rows`` keeps the rows greedy chain)."""

    import os

    from .. import registry

    return registry.enabled(HEAD_GREEDY_FROM_ROWS, os.environ if environ is None else environ)


def _rows_greedy_chain(*_args, **_kwargs):
    raise RuntimeError("mtp_head_greedy_from_rows is resolved once where a split is built, never dispatched")


def greedy_candidates_chain(lm_head, logits, *, values_by_gather: bool = False):
    return type(lm_head).greedy_candidates(lm_head, logits, values_by_gather=values_by_gather)


register(
    FusedKernel(
        name=NAME,
        replaces="greedy_candidates (9 programs) and resolve_greedy_on_device (15 programs) of the decode tail; the lanes' "
        "greedy_candidates_lanes and resolve_greedy_lanes_on_device (two gathers, tie-break, argmax, rebase, gather, pad, "
        "relayouts) as the same three programs over the lane rows and one gather",
        tolerance=BITWISE,
        fused=greedy_candidates_fused,
        composed=greedy_candidates_chain,
        gate=None,  # the device test is the component gate (tests/test_greedy_tail_tp_device: LM-head and tied logits)
    )
)
register(
    FusedKernel(
        name=CANDIDATE_ROW,
        replaces="the candidate row's per-shard ttnn.topk, two typecasts, the rebase add, the concat and its relayout "
        "(9 programs before the row's all_gather), folded into greedy_tail's scan and merge",
        tolerance=BITWISE,
        fused=sampling_candidates_fused,
        composed=sampling_candidates_chain,
        # values bitwise; ids the chain's up to ties (ttnn.topk leaves equal values unordered: a tie group inside the
        # row names the same ids in any order, the boundary group may name others) — tests/test_greedy_tail_tp_device
        gate=None,
    )
)
register(
    FusedKernel(
        name=HEAD_GREEDY_FROM_ROWS,
        replaces="the split verify head's rows greedy chain (the concat of the LM head's chunks, to_layout, argmax, the "
        "value gather, resolve_greedy_rows_on_device's gathers / tie-break / argmax / rebase / gather / transpose and "
        "the sentinel concat): the greedy ids from the head's canonical candidate rows (rows_greedy, one program), "
        "the retained logits kept as the LM head's chunks",
        tolerance=BITWISE,
        fused=_rows_greedy_chain,
        composed=_rows_greedy_chain,
        gate=None,  # tests/test_ht2_head_greedy_from_rows_device.py against the rows greedy chain over planted ties
    )
)
