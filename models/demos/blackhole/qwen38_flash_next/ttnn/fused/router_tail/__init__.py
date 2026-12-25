# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``router_tail``: the MoE router tail as one program.  fp32 logits ``[1, 1, rows, 512]`` (TILE, DRAM) -> ROW_MAJOR
bf16 scores and uint16 indices ``[1, 1, rows, top_k]`` (DRAM); the chain ``topk(k, largest, sorted) of the raw logits ->
v - v[:, :1] -> exp -> sum -> div -> typecast(bf16) -> to_layout(ROW_MAJOR) x2 -> typecast(uint16)``
(``topk_softmax_chain``, as ``Qwen38TTNNMoE._route`` issues it): the softmax runs over the k winners only. That is
the form of the models in ``TOPK_FIRST_MODELS``; every other model keeps the softmax-first chain ``softmax(numeric_stable)
-> topk(k, largest, sorted) -> sum -> div -> ...`` (``kernels/*_router_tail_softmax_first.cpp``, one lane core per sort
pass, no tree), unchanged.

``rows`` 1..32, one tile. The compute kernel issues each replaced op's instruction sequence on CBs of that op's data
format and unpack mode, so the values and the top-k tie order are the chain's (BITWISE). Against the reference's
softmax -> top-k -> renormalize (``norm_topk_prob``) only the rounding differs: softmax is monotonic, so the sort makes
the same comparisons and keeps the same tie order (TK1 stage 2, statistically gated). The top-k LLK sorts a tile's
32 token columns in four independent passes of eight tokens (``kernels/topk_lanes.h``); there is one core per pass
that holds a live token, and each core runs only its pass of every sort and writes only its tokens.

The data movement around the compute is bitwise neutral: the writer reads the second half of the logits tiles while
the reader reads the first; the reader transposes each probabilities tile in place (32-bit moves, live token rows
only, one ``cb_probs_ready`` token per tile) for the sort's 32-bit copy into DST, and builds the [token, k] values
tiles of the sum (zero padded) and the division from the sorted tile; the division and the bf16 typecast run on faces
0 and 2 only (every k < top_k the writer reads), and all of these stages are row-local or elementwise.

The tree on bf16 logits has a second program, the default (``QWEN38_ROUTER_TAIL_PACKED=0`` turns it off), see
``PACKED_ENV``.
"""

from __future__ import annotations

import os

import torch

import ttnn

from .. import placement
from .. import program as fp
from ..registry import BITWISE, FusedKernel, GateSpec, register
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.manifests import ACTIVE_MANIFEST

NAME = "router_tail"
EXPERTS = DIMS.num_experts
WIDTH_TILES = EXPERTS // fp.TILE
TOP_K = DIMS.top_k
STAGE_PAGES = 4  # 8 KB of bf16 tile pages for the writer's two 2 KB row stages plus alignment
# Per model: the top-k of the raw logits, then the softmax over the k winners, with the tree top-k (TK1 stage 2). The
# second model takes it together with FP32_LOGITS (FR1: on its bf16 logits alone the tree's tie rule moved its
# routing; on fp32 logits its KL to the fp32 reference drops 22%). Every other model runs the softmax-first chain and
# its kernels as before. Read when a program (or a chain) is built: an A/B attribute.
TOPK_FIRST_MODELS = frozenset({"qwen38-flash-next", "qwen4-35b-a3b"})
TOPK_FIRST = ACTIVE_MANIFEST.key in TOPK_FIRST_MODELS
# Per model: the router linear packs its fp32 dest as fp32 logits instead of bf16 (the same bf16 weights and
# activation), so the top-k ranks the fp32 sums: the bf16 rounding's exact ties (about 3 in 10 rows at the k-th
# boundary) are gone, and so is the tie-break rule's say in the routing. Every consumer reads the fp32 values as they
# read a widened bf16 logit: this program from the fp32 L1 width shard (the same NoC reads, 4 KB tiles), the long
# chunk's drain, the slab's and the row groups' chains. With TOPK_FIRST the tree sorts the raw fp32 logits (copied into
# DST bit for bit); the softmax-first chain unpacks them to SrcA for its FPU max and subtract (TF32: 10 mantissa bits).
# On for the second model (with TOPK_FIRST: the softmax-first chain would rank TF32 values); off, nothing changes.
# Read when an MoE instance is built: an A/B attribute.
FP32_LOGITS_MODELS: frozenset[str] = frozenset({"qwen4-35b-a3b"})
FP32_LOGITS = ACTIVE_MANIFEST.key in FP32_LOGITS_MODELS
KERNELS = {name: fp.kernel_source(NAME, f"{name}_router_tail.cpp") for name in ("reader", "compute", "writer")}
SOFTMAX_FIRST_KERNELS = {
    name: fp.kernel_source(NAME, f"{name}_router_tail_softmax_first.cpp") for name in ("reader", "compute", "writer")
}
LANES_HEADER = fp.kernel_source(NAME, "topk_lanes.h")
EXP_LIVE_HEADER = fp.kernel_source(NAME, "exp_live.h")
# The rectangle the top-k asks placement.free_rectangle for; the lane form takes its first row, so the top-k lands on
# the same cores standalone and hosted by the MoE dense composite.
RECTANGLE = (4, 5)
# The tree top-k: LEAVES cores per sort pass (one column of the rectangle), each sorting WIDTH_TILES / LEAVES logits
# tiles to its top 32; the column's first core (leaf 0) also merges the other leaves' top-32 tiles. Read when a program
# (or the composed chain) is built: 1 is the serial insertion chain on one core (an A/B attribute, not a setting).
LEAVES = 4
MAX_LEAVES = 4
PASSES = 4  # the LLK local sort's (face, col) passes; pass p = bit p of the compute kernel's pass_mask
# The eight token rows each sort pass covers: pass (face, col) = rows of face `face` with row parity `col`; from a
# device measurement. The four sets partition the tile; a change here moves rows between cores, not the arithmetic.
PASS_TOKENS: tuple[frozenset[int], ...] = tuple(
    frozenset(range(16 * face + col, 16 * face + 16, 2)) for face in range(2) for col in range(2)
)

# Circular buffers: (name, index, dtype, pages); names are the kernels' named compile-time args. The CBs of
# UNPACK_TO_DEST_FP32 unpack straight into the 32-bit dest as the chain's ops do; other fp32 CBs unpack to SrcA/B.
CBS = (
    ("cb_in0", 0, ttnn.float32, WIDTH_TILES),
    ("cb_max_scaler", 1, ttnn.float32, 1),
    ("cb_sum_scaler", 2, ttnn.float32, 1),
    ("cb_norm_scaler", 3, ttnn.float32, 1),
    ("cb_max", 4, ttnn.float32, 1),
    ("cb_exps", 5, ttnn.float32, WIDTH_TILES),
    ("cb_recip", 6, ttnn.float32, 1),
    ("cb_probs", 7, ttnn.float32, WIDTH_TILES),
    ("cb_index", 8, ttnn.uint32, WIDTH_TILES),
    ("cb_vals_t", 9, ttnn.float32, 1),
    ("cb_idx_t", 10, ttnn.uint32, 1),
    ("cb_vals", 11, ttnn.float32, 1),  # [token, k] values, zero padded, written by the reader -> the sum's input
    ("cb_probs_ready", 12, ttnn.uint16, WIDTH_TILES),  # token per probabilities tile: the reader transposed it
    ("cb_pad_div", 13, ttnn.float32, 1),  # [token, k] values for the division (the reader's transpose scratch before)
    ("cb_sums", 14, ttnn.float32, 1),  # row sums; the reader broadcasts column 0 in place -> the division's rhs
    ("cb_sums_ready", 15, ttnn.uint16, 1),  # token: the reader finished the broadcast
    ("cb_scores", 16, ttnn.bfloat16, 1),
    ("cb_stage", 17, ttnn.bfloat16, STAGE_PAGES),  # writer staging: 2 x 32 rows x 64 B, 64-B aligned inside
    ("cb_in_half", 18, ttnn.uint16, 1),  # token: the writer read the second half of the logits tiles into cb_in0
    ("cb_kvals", 19, ttnn.float32, 1),  # [token, k] sorted logits, padded with -1e30 (reader) -> the k-wide softmax
    ("cb_kmax", 20, ttnn.float32, 1),  # [token, k]: each row's largest logit in every column (reader)
    ("cb_leaf_v", 21, ttnn.float32, MAX_LEAVES - 1),  # merge core: the other leaves' sorted top-32 values (DST layout)
    ("cb_leaf_i", 22, ttnn.uint32, MAX_LEAVES - 1),  # merge core: their indices
)
TOKEN_CBS = ("cb_probs_ready", "cb_sums_ready", "cb_in_half")
TOKEN_PAGE_BYTES = 32
UNPACK_TO_DEST_FP32 = ("cb_probs", "cb_vals_t", "cb_vals", "cb_pad_div", "cb_sums", "cb_kvals", "cb_kmax", "cb_leaf_v")
CB_INDEX = {name: index for name, index, _dtype, _pages in CBS}
# The softmax-first form's CBs and unpack modes: CBS up to cb_in_half, the first five fp32 unpack CBs.
SOFTMAX_FIRST_CBS = CBS[: CB_INDEX["cb_in_half"] + 1]
SOFTMAX_FIRST_UNPACK_TO_DEST_FP32 = UNPACK_TO_DEST_FP32[:5]
# QWEN38_ROUTER_TAIL_PACKED, read whenever a program is built (every launch builds it, so both forms can run in one
# process):
# - "0": the programs above;
# - "1" (default): the packed form (kernels/packed_*) of the tree, standalone and hosted by moe_dense: the same cores,
#   comparisons and arithmetic, but the sort stays in the SFPU's registers and the softmax follows the last merge in DST;
# - "router_tail": the packed form in the standalone program only.
# It serves the tree on bf16 logits with the dims it is written for (``packed_serves``); everything else (fp32 logits,
# the softmax-first form, other tree shapes) takes its program above. Bitwise, but for a row whose largest logit is
# infinite: its scores are NaN here and infinite above.
PACKED_ENV = "QWEN38_ROUTER_TAIL_PACKED"
PACKED_USERS = {"0": (), "1": (NAME, "moe_dense"), "router_tail": (NAME,)}  # the programs that take the form
PACKED_KERNELS = {name: fp.kernel_source(NAME, f"packed_{name}.cpp") for name in ("reader", "compute", "writer")}
PACKED_EXPERTS, PACKED_TOP_K, PACKED_LEAVES = 512, 10, 4  # what packed_sfpu.h's softmax and the kernels' tree expect
# (names, dtype, pages): cb_top and cb_top2 are one tile of memory with a consumer each, the reader and the writer.
PACKED_CBS = (
    (("cb_first",), ttnn.bfloat16, 2),  # the logits tiles the reader reads
    (("cb_second",), ttnn.bfloat16, 2),  # the logits tiles the writer reads
    (("cb_sorted",), ttnn.uint32, 2),  # a leaf's top 32: values and indices
    (("cb_others",), ttnn.uint32, 2 * (PACKED_LEAVES - 1)),  # merge core: the other leaves' cb_sorted
    (("cb_top", "cb_top2"), ttnn.uint32, 1),  # [k, token]: the bf16 score in the upper half, the index in the lower one
    (("cb_scores",), ttnn.bfloat16, 1),  # rows staged for the NoC
    (("cb_which",), ttnn.uint16, 1),  # rows staged for the NoC
)
READER_ARGS = ("logits_addr", "index_addr", "tile_row", "rows_in_tile", "token_mask")
COMPUTE_ARGS = ("pass_mask", "token_mask")
WRITER_ARGS = ("scores_addr", "indices_addr", "tile_row", "rows_in_tile", "token_mask", "logits_addr")


def _compute_kernel_config(logits):
    return ttnn.init_device_compute_kernel_config(
        logits.device().arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _rows_of(logits) -> int:
    shape = tuple(int(v) for v in logits.shape)
    rows = shape[-2] if len(shape) == 4 else 0
    if len(shape) != 4 or shape[:2] != (1, 1) or shape[3] != EXPERTS or not 1 <= rows <= fp.TILE:
        raise ValueError(f"router tail logits must be [1, 1, rows (1..{fp.TILE}), {EXPERTS}], got {list(shape)}")
    if logits.dtype not in (ttnn.float32, ttnn.bfloat16) or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"router tail logits must be fp32 or bf16 TILE, got {logits.dtype} {logits.layout}")
    return rows


_INDEX_TEMPLATES = fp.MeshCache()
_POSITIONS = fp.MeshCache()


def tree_positions(mesh):
    """``[1, 1, 32, EXPERTS]`` uint32 TILE (DRAM): every row ``0 .. EXPERTS - 1``, the composed tree's leaf labels
    (``ttnn.topk``'s ``indices_tensor``); allocated with the index template (before any trace capture)."""

    cached = _POSITIONS.get(mesh)
    if cached is None:
        positions = torch.arange(EXPERTS, dtype=torch.int32).reshape(1, 1, 1, EXPERTS).expand(1, 1, fp.TILE, EXPERTS)
        value = ttnn.from_torch(
            positions.contiguous(),
            dtype=ttnn.uint32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        cached = _POSITIONS.put(mesh, value)
    return cached


def router_tail_prepare(mesh):
    """The pre-transposed index tiles the top-k sorts alongside the values: tile ``w`` holds ``w*32+k`` in row ``k``.

    One uint32 TILE tensor ``[1, 1, 32, 512]`` in DRAM, allocated once per mesh (call before trace capture)."""

    cached = _INDEX_TEMPLATES.get(mesh)
    if cached is None:
        placement.free_rectangle(mesh, *RECTANGLE)  # the placement's device reads, memoized before any capture
        k = torch.arange(fp.TILE, dtype=torch.int32).reshape(fp.TILE, 1)
        tile_base = (torch.arange(EXPERTS, dtype=torch.int32) // fp.TILE * fp.TILE).reshape(1, EXPERTS)
        template = (tile_base + k).reshape(1, 1, fp.TILE, EXPERTS)
        value = ttnn.from_torch(
            template, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        cached = _INDEX_TEMPLATES.put(mesh, value)
        if TOPK_FIRST:
            tree_positions(mesh)
    return cached


def lanes_plan(rows: int, pass_tokens=None) -> list[tuple[int, int]]:
    """``(pass_mask, token_mask)`` per core for ``rows`` live tokens: one core per sort pass holding a live token."""

    pass_tokens = PASS_TOKENS if pass_tokens is None else pass_tokens
    if not 1 <= rows <= fp.TILE:
        raise ValueError(f"router tail lanes: rows must be 1..{fp.TILE}, got {rows}")
    plan = []
    for p, tokens in enumerate(pass_tokens):
        owned = [t for t in range(rows) if t in tokens]
        if owned:
            plan.append((1 << p, sum(1 << t for t in owned)))
    return plan


def _core_plan(rows: int) -> list[tuple[int, int, int]]:
    """``(tile_row, pass_mask, token_mask)`` per core of the one tile."""

    return [(0, pass_mask, token_mask) for pass_mask, token_mask in lanes_plan(rows)]


def lane_cores(rectangle: "ttnn.CoreRange", count: int) -> list["ttnn.CoreCoord"]:
    """The ``count`` lane cores of the form: the first ``count`` cores of the rectangle's first row (each lane's merge
    core; its leaves are the ``LEAVES`` cores of that column, see ``tree_cores``)."""

    width = rectangle.end.x - rectangle.start.x + 1
    if not 1 <= count <= width:
        raise ValueError(f"router tail needs {count} lane cores, the rectangle is {width} wide")
    return [ttnn.CoreCoord(rectangle.start.x + i, rectangle.start.y) for i in range(count)]


def tree_cores(rectangle: "ttnn.CoreRange", count: int) -> list[list["ttnn.CoreCoord"]]:
    """Per lane, its ``LEAVES`` cores top to bottom (leaf 0, the merge core, first): the lane's column."""

    leaves = _leaves()
    height = rectangle.end.y - rectangle.start.y + 1
    if height < leaves:
        raise ValueError(f"router tail tree needs {leaves} rows, the rectangle is {height} tall")
    return [[ttnn.CoreCoord(c.x, c.y + l) for l in range(leaves)] for c in lane_cores(rectangle, count)]


def _leaves() -> int:
    if LEAVES not in (1, 2, 4) or LEAVES > MAX_LEAVES or WIDTH_TILES // LEAVES < 2:
        raise ValueError(f"router tail LEAVES must be 1, 2 or 4 with >= 2 tiles per leaf, got {LEAVES}")
    return LEAVES


def logits_shards(logits) -> tuple[int, list[int]] | None:
    """``(tiles_per_shard, [x0, y0, x1, y1, ...])`` when ``logits`` is the router linear's L1 width shard: the NoC
    coordinates of each shard's core in tile order (every shard at the buffer address); None for DRAM logits.

    The kernels read this shard by NoC address instead of through a TensorAccessor (which misreads its upper tiles)
    and so replace the fp32 drain: a bf16 logit unpacks exactly as its widened fp32 copy. An fp32 shard
    (``FP32_LOGITS``) is read the same way, in 4 KB tiles."""

    config = logits.memory_config()
    if config.buffer_type != ttnn.BufferType.L1:
        return None
    if config.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED or config.shard_spec is None:
        raise ValueError(f"router tail L1 logits must be width sharded, got {config}")
    spec = config.shard_spec
    height, width = (int(v) for v in spec.shape)
    if height != fp.TILE or width % fp.TILE:
        raise ValueError(f"router tail L1 logits shards must be one tile row of whole tiles, got {[height, width]}")
    tiles_per_shard = width // fp.TILE
    shards = -(-WIDTH_TILES // tiles_per_shard)
    cores = ttnn.corerange_to_cores(spec.grid, row_wise=spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    if len(cores) < shards:
        raise ValueError(f"router tail L1 logits: {shards} shards of {tiles_per_shard} tiles on {len(cores)} cores")
    from .. import gr_read  # the logical -> NoC map (a probe program, memoized per mesh)

    noc = gr_read.noc_map(logits.device())
    return tiles_per_shard, [value for core in cores[:shards] for value in noc[(core.x, core.y)]]


def packed_users_from_env() -> tuple[str, ...]:
    value = os.environ.get(PACKED_ENV, "").strip().lower() or "1"
    if value not in PACKED_USERS:
        raise ValueError(f"{PACKED_ENV} must be 0, 1 or router_tail, got {value!r}")
    return PACKED_USERS[value]


def packed_serves(logits, top_k: int, user: str = NAME) -> bool:
    """Whether the program ``user`` builds now takes the packed form: the switch asks for it and it is written for this
    model's tree (``PACKED_ENV``)."""

    return (
        user in packed_users_from_env()
        and TOPK_FIRST
        and logits.dtype == ttnn.bfloat16
        and (EXPERTS, top_k, _leaves()) == (PACKED_EXPERTS, PACKED_TOP_K, PACKED_LEAVES)
    )


def program_parts(
    logits, index_template, scores, indices, *, rows: int, top_k: int, rectangle=None, sem_base: int = 0, user=NAME
) -> tuple[list, list, list]:
    """``(kernels, cbs, semaphores)`` of the top-k program on the lane cores of ``rectangle``, for a hosting program.

    The standalone program is ``fp.program_descriptor(*program_parts(...))``. ``TOPK_FIRST``: the tree form, and
    ``sem_base`` is the id of its one semaphore (the leaves' count on each merge core); otherwise the softmax-first
    form on the rectangle's first row (``sem_base`` unused). ``user``: the hosting program's name, for ``PACKED_ENV``.
    """

    if packed_serves(logits, top_k, user):
        return _program_parts_packed(
            logits, scores, indices, rows=rows, top_k=top_k, rectangle=rectangle, sem_base=sem_base
        )
    form = _program_parts_topk_first if TOPK_FIRST else _program_parts_softmax_first
    return form(
        logits, index_template, scores, indices, rows=rows, top_k=top_k, rectangle=rectangle, sem_base=sem_base
    )


def _program_parts_topk_first(
    logits, index_template, scores, indices, *, rows: int, top_k: int, rectangle=None, sem_base: int = 0
) -> tuple[list, list, list]:
    """The tree form of ``program_parts``."""

    plan = _core_plan(rows)
    if rectangle is None:
        rectangle = placement.free_rectangle(logits.device(), *RECTANGLE)
    columns = tree_cores(rectangle, len(plan))
    first, last = columns[0][0], columns[-1][-1]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(first, last)])
    shards = logits_shards(logits)
    shard_args = [] if shards is None else [shards[0], *shards[1]]
    from .. import gr_read  # the logical -> NoC map (memoized per mesh)

    noc = gr_read.noc_map(logits.device())
    named = [(name, index) for name, index, _dtype, _pages in CBS] + [
        ("Wt", WIDTH_TILES),
        ("top_k", top_k),
        ("stage_pages", STAGE_PAGES),
        ("logits_sharded", int(shards is not None)),
        ("leaf_tiles", WIDTH_TILES // _leaves()),
        ("sem_id", sem_base),
    ]
    cbs = [
        fp.cb_descriptor(
            index,
            logits.dtype if name == "cb_in0" else dtype,
            TOKEN_PAGE_BYTES if name in TOKEN_CBS else fp.TILE_BYTES[logits.dtype if name == "cb_in0" else dtype],
            pages,
            grid,
        )
        for name, index, dtype, pages in CBS
    ]
    # (core, tile_row, rows_in_tile, pass_mask, token_mask, leaf, merge core)
    cores = [
        (core, tile_row, min(fp.TILE, rows - tile_row * fp.TILE), pass_mask, token_mask, leaf, column[0])
        for column, (tile_row, pass_mask, token_mask) in zip(columns, plan)
        for leaf, core in enumerate(column)
    ]

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64  # one per circular buffer of the runtime (64)
    for name in UNPACK_TO_DEST_FP32:
        modes[CB_INDEX[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if logits.dtype == ttnn.float32:  # fp32 logits copy into DST bit for bit (bf16 ones are exact through SrcA)
        modes[CB_INDEX["cb_in0"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config.unpack_to_dest_mode = modes

    def kernel(source, compile_time_args, runtime_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[int(a) for a in compile_time_args],
            named_compile_time_args=named,
            runtime_args=runtime_args,
            config=config,
        )

    merge_inputs = _leaves() - 1
    leaf_tiles = WIDTH_TILES // _leaves()
    reader = kernel(
        KERNELS["reader"],
        fp.accessor_args(logits) + fp.accessor_args(index_template),
        [
            (
                core,
                [
                    logits.buffer_address(),
                    index_template.buffer_address(),
                    t,
                    r,
                    m,
                    leaf * leaf_tiles,
                    leaf,
                    merge_inputs if leaf == 0 else 0,
                    *shard_args,
                ],
            )
            for core, t, r, _p, m, leaf, _merge in cores
        ],
        ttnn.ReaderConfigDescriptor(),
    )
    writer = kernel(
        KERNELS["writer"],
        fp.accessor_args(scores) + fp.accessor_args(indices) + fp.accessor_args(logits),
        [
            (
                core,
                [
                    scores.buffer_address(),
                    indices.buffer_address(),
                    t,
                    r,
                    m,
                    logits.buffer_address(),
                    leaf * leaf_tiles,
                    leaf,
                    *noc[(merge.x, merge.y)],
                    *shard_args,
                ],
            )
            for core, t, r, _p, m, leaf, merge in cores
        ],
        ttnn.WriterConfigDescriptor(),
    )
    compute = kernel(
        KERNELS["compute"],
        [],
        [(core, [p, m, merge_inputs if leaf == 0 else 0, int(leaf != 0)]) for core, _t, _r, p, m, leaf, _merge in cores],
        compute_config,
    )
    return [reader, writer, compute], cbs, [fp.semaphore_descriptor(sem_base, grid)]


def _program_parts_packed(
    logits, scores, indices, *, rows: int, top_k: int, rectangle=None, sem_base: int = 0
) -> tuple[list, list, list]:
    """The packed form of ``program_parts`` (``PACKED_ENV``) on the tree form's cores. It makes the index tiles itself,
    so it doesn't take the index template."""

    plan = lanes_plan(rows)
    if rectangle is None:
        rectangle = placement.free_rectangle(logits.device(), *RECTANGLE)
    columns = tree_cores(rectangle, len(plan))
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(columns[0][0], columns[-1][-1])])
    shards = logits_shards(logits)
    shard_args = [] if shards is None else [shards[0], *shards[1]]
    from .. import gr_read  # the logical -> NoC map (memoized per mesh)

    noc = gr_read.noc_map(logits.device())
    leaf_tiles = WIDTH_TILES // PACKED_LEAVES
    index = {name: i for i, name in enumerate(name for names, _dtype, _pages in PACKED_CBS for name in names)}
    named = dict(
        index,
        top_k=top_k,
        half=leaf_tiles // 2,
        others=PACKED_LEAVES - 1,
        logits_sharded=int(shards is not None),
        sem_id=sem_base,
    )
    cbs = [
        ttnn.CBDescriptor(
            total_size=pages * fp.TILE_BYTES[dtype],
            core_ranges=grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index[name], data_format=dtype, page_size=fp.TILE_BYTES[dtype])
                for name in names
            ],
        )
        for names, dtype, pages in PACKED_CBS
    ]
    # (core, [first logits tile, token_mask, leaf], the merge core's NoC x and y)
    cores = [
        (core, [leaf * leaf_tiles, token_mask, leaf], noc[(column[0].x, column[0].y)])
        for column, (_pass_mask, token_mask) in zip(columns, plan)
        for leaf, core in enumerate(column)
    ]
    reader = fp.reader_kernel(
        PACKED_KERNELS["reader"],
        grid,
        fp.accessor_args(logits) + fp.accessor_args(scores),
        [(c, [logits.buffer_address(), scores.buffer_address(), *role, *shard_args]) for c, role, _merge in cores],
        named=named,
    )
    writer = fp.writer_kernel(
        PACKED_KERNELS["writer"],
        grid,
        fp.accessor_args(logits) + fp.accessor_args(indices),
        [
            (c, [logits.buffer_address(), indices.buffer_address(), *role, *merge, *shard_args])
            for c, role, merge in cores
        ],
        named=named,
    )
    compute = fp.compute_kernel(
        PACKED_KERNELS["compute"], grid, [], [(c, role) for c, role, _merge in cores], named=named, fp32_dest=True
    )
    return [reader, writer, compute], cbs, [fp.semaphore_descriptor(sem_base, grid)]


def _program_parts_softmax_first(
    logits, index_template, scores, indices, *, rows: int, top_k: int, rectangle=None, sem_base: int = 0
) -> tuple[list, list, list]:
    """The softmax-first form of ``program_parts``: one lane core per sort pass; ``sem_base`` is unused."""

    plan = _core_plan(rows)
    if rectangle is None:
        rectangle = placement.free_rectangle(logits.device(), *RECTANGLE)
    cores = lane_cores(rectangle, len(plan))
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(cores[0], cores[-1])])
    shards = logits_shards(logits)
    shard_args = [] if shards is None else [shards[0], *shards[1]]
    named = [(name, index) for name, index, _dtype, _pages in SOFTMAX_FIRST_CBS] + [
        ("Wt", WIDTH_TILES),
        ("top_k", top_k),
        ("stage_pages", STAGE_PAGES),
        ("logits_sharded", int(shards is not None)),
    ]
    cbs = [
        fp.cb_descriptor(
            index,
            logits.dtype if name == "cb_in0" else dtype,
            TOKEN_PAGE_BYTES if name in TOKEN_CBS else fp.TILE_BYTES[logits.dtype if name == "cb_in0" else dtype],
            pages,
            grid,
        )
        for name, index, dtype, pages in SOFTMAX_FIRST_CBS
    ]

    def per_core(args_of):
        return [
            (core, args_of(tile_row, min(fp.TILE, rows - tile_row * fp.TILE), pass_mask, token_mask))
            for core, (tile_row, pass_mask, token_mask) in zip(cores, plan)
        ]

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64  # one per circular buffer of the runtime (64)
    for name in SOFTMAX_FIRST_UNPACK_TO_DEST_FP32:
        modes[CB_INDEX[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config.unpack_to_dest_mode = modes

    def kernel(source, compile_time_args, runtime_args, config):
        return ttnn.KernelDescriptor(
            kernel_source=source,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=[int(a) for a in compile_time_args],
            named_compile_time_args=named,
            runtime_args=runtime_args,
            config=config,
        )

    reader = kernel(
        SOFTMAX_FIRST_KERNELS["reader"],
        fp.accessor_args(logits) + fp.accessor_args(index_template),
        per_core(lambda t, r, _p, m: [logits.buffer_address(), index_template.buffer_address(), t, r, m, *shard_args]),
        ttnn.ReaderConfigDescriptor(),
    )
    writer = kernel(
        SOFTMAX_FIRST_KERNELS["writer"],
        fp.accessor_args(scores) + fp.accessor_args(indices) + fp.accessor_args(logits),
        per_core(
            lambda t, r, _p, m: [
                scores.buffer_address(),
                indices.buffer_address(),
                t,
                r,
                m,
                logits.buffer_address(),
                *shard_args,
            ]
        ),
        ttnn.WriterConfigDescriptor(),
    )
    compute = kernel(SOFTMAX_FIRST_KERNELS["compute"], [], per_core(lambda _t, _r, p, m: [p, m]), compute_config)
    del sem_base  # no program-local semaphores in this form
    return [reader, writer, compute], cbs, []


def router_tail_program(
    logits, index_template, scores, indices, *, rows: int, top_k: int, rectangle=None
) -> "ttnn.ProgramDescriptor":
    kernels, cbs, semaphores = program_parts(
        logits, index_template, scores, indices, rows=rows, top_k=top_k, rectangle=rectangle
    )
    return fp.program_descriptor(kernels, cbs=cbs, semaphores=semaphores)


def router_tail(logits, *, top_k: int = TOP_K, compute_kernel_config=None, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """``(scores, indices)`` ROW_MAJOR bf16 / uint16 ``[1, 1, rows, top_k]``; the chain's compute config is pinned.

    ``logits`` may be the fp32 tiles or the router linear's L1 shard, bf16 or (``FP32_LOGITS``) fp32: a bf16 value is
    exact in the 19-bit source registers the softmax unpacks fp32 into; the tree copies either into DST exactly."""

    rows = _rows_of(logits)
    mesh = logits.device()
    scores = fp.allocate((1, 1, rows, top_k), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    indices = fp.allocate((1, 1, rows, top_k), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, mesh, memory_config)
    return router_tail_into(logits, scores, indices, top_k=top_k)


def router_tail_into(logits, scores, indices, *, top_k: int = TOP_K):
    """``router_tail`` into pre-allocated ROW_MAJOR ``scores`` (bf16) and ``indices`` (uint16) in any memory layout."""

    rows = _rows_of(logits)
    if not 1 <= top_k <= 16:
        raise ValueError(f"router tail top_k must be 1..16 (one face of the sorted tile), got {top_k}")
    for name, tensor, dtype in (("scores", scores, ttnn.bfloat16), ("indices", indices, ttnn.uint16)):
        shape = tuple(int(v) for v in tensor.shape)
        if (
            shape[-2:] != (rows, top_k)
            or any(v != 1 for v in shape[:-2])
            or tensor.dtype != dtype
            or tensor.layout != ttnn.ROW_MAJOR_LAYOUT
        ):
            raise ValueError(
                f"router tail {name} output must be ROW_MAJOR {dtype} [.., {rows}, {top_k}], got {list(shape)} {tensor.dtype}"
            )
    index_template = router_tail_prepare(logits.device())
    fp.run_program(
        [logits, index_template, scores, indices],
        router_tail_program(logits, index_template, scores, indices, rows=rows, top_k=top_k),
    )
    return scores, indices


def topk_softmax_chain(
    logits, *, top_k: int, compute_kernel_config, memory_config=ttnn.L1_MEMORY_CONFIG, positions=None
):
    """``(normalized_fp32, indices)`` TILE: the top-k of the raw ``logits``, then the softmax over the k winners.

    ``topk(logits) -> v - v[:, :1] (binary_ng, fp32 SFPU) -> exp (precise) -> sum -> div``. Both models resolve
    ``norm_topk_prob=True``, so this is the reference's softmax -> top-k -> renormalize with other rounding: softmax is
    monotonic, so the sort makes the comparisons of the probabilities' sort, and the 512-wide exp and denominator are
    gone. With ``positions`` (``tree_positions``; rows <= 32) the top-k is the fused kernel's tree: ``LEAVES`` top-32
    sorts of a quarter of the experts each (labelled from ``positions``), then the top-k of their concatenation in leaf
    order (labelled with the leaves' indices), which is the insertion order of the fused merge. Without it (the long
    chunk and the slab) one top-k over the whole row."""

    rows = int(logits.shape[-2])
    if positions is None or _leaves() == 1:
        values, indices = ttnn.topk(logits, k=top_k, dim=-1, largest=True, sorted=True, memory_config=memory_config)
    else:
        width = EXPERTS // _leaves()
        leaf_values, leaf_indices = [], []
        for leaf in range(_leaves()):
            begin, end = [0, 0, 0, leaf * width], [1, 1, rows, (leaf + 1) * width]
            part = ttnn.slice(logits, begin, end, memory_config=memory_config)
            labels = ttnn.slice(positions, [0, 0, 0, leaf * width], [1, 1, rows, (leaf + 1) * width], memory_config=memory_config)
            v, i = ttnn.topk(
                part, k=fp.TILE, dim=-1, largest=True, sorted=True, memory_config=memory_config, indices_tensor=labels
            )
            ttnn.deallocate(part)
            ttnn.deallocate(labels)
            leaf_values.append(v)
            leaf_indices.append(i)
        merged_values = ttnn.concat(leaf_values, dim=-1, memory_config=memory_config)
        merged_indices = ttnn.concat(leaf_indices, dim=-1, memory_config=memory_config)
        for tensor in (*leaf_values, *leaf_indices):
            ttnn.deallocate(tensor)
        values, indices = ttnn.topk(
            merged_values,
            k=top_k,
            dim=-1,
            largest=True,
            sorted=True,
            memory_config=memory_config,
            indices_tensor=merged_indices,
        )
        ttnn.deallocate(merged_values)
        ttnn.deallocate(merged_indices)
    top = ttnn.slice(values, [0, 0, 0, 0], [1, 1, rows, 1], memory_config=memory_config)
    shifted = ttnn.subtract(values, top, memory_config=memory_config)
    ttnn.deallocate(values)
    ttnn.deallocate(top)
    exps = ttnn.exp(shifted, fast_and_approximate_mode=False, memory_config=memory_config)
    ttnn.deallocate(shifted)
    denominator = ttnn.sum(exps, dim=-1, keepdim=True, memory_config=memory_config, compute_kernel_config=compute_kernel_config)
    normalized_fp32 = ttnn.div(exps, denominator, memory_config=memory_config)
    ttnn.deallocate(exps)
    ttnn.deallocate(denominator)
    return normalized_fp32, indices


def router_tail_composed(
    logits, *, top_k: int = TOP_K, compute_kernel_config=None, memory_config=ttnn.DRAM_MEMORY_CONFIG
):
    """The composed chain, op for op as ``Qwen38TTNNMoE._route`` issues it for one row tile (per ``TOPK_FIRST``)."""

    _rows_of(logits)
    compute_config = _compute_kernel_config(logits) if compute_kernel_config is None else compute_kernel_config
    l1 = ttnn.L1_MEMORY_CONFIG
    if TOPK_FIRST:
        normalized_fp32, indices = topk_softmax_chain(
            logits,
            top_k=top_k,
            compute_kernel_config=compute_config,
            memory_config=l1,
            positions=tree_positions(logits.device()),
        )
    else:
        probabilities = ttnn.softmax(
            logits, dim=-1, numeric_stable=True, memory_config=l1, compute_kernel_config=compute_config
        )
        scores, indices = ttnn.topk(probabilities, k=top_k, dim=-1, largest=True, sorted=True, memory_config=l1)
        ttnn.deallocate(probabilities)
        denominator = ttnn.sum(scores, dim=-1, keepdim=True, memory_config=l1, compute_kernel_config=compute_config)
        normalized_fp32 = ttnn.div(scores, denominator, memory_config=l1)
        ttnn.deallocate(scores)
        ttnn.deallocate(denominator)
    normalized = ttnn.typecast(normalized_fp32, ttnn.bfloat16, memory_config=l1)
    ttnn.deallocate(normalized_fp32)
    scores_rm = ttnn.to_layout(normalized, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    indices_rm = ttnn.to_layout(indices, ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config)
    ttnn.deallocate(normalized)
    ttnn.deallocate(indices)
    if indices_rm.dtype != ttnn.uint16:
        converted = ttnn.typecast(indices_rm, ttnn.uint16, memory_config=memory_config)
        ttnn.deallocate(indices_rm)
        indices_rm = converted
    return scores_rm, indices_rm


def routing_table(result) -> torch.Tensor:
    """``[rows, 2 * top_k]`` fp32: the bf16 scores widened, then the indices; bitwise-comparable as fp32 bits."""

    scores, indices = result
    k = int(scores.shape[-1])
    return torch.cat(
        [ttnn.to_torch(scores).reshape(-1, k).float(), ttnn.to_torch(indices).reshape(-1, k).to(torch.int64).float()],
        dim=-1,
    )


def _gate_inputs(mesh, capture, positions, layer):
    index = [capture["positions"].index(p) for p in positions]
    logits = capture["router_logits"][index, layer].float().reshape(1, 1, len(positions), EXPERTS)
    return {
        "logits": ttnn.from_torch(
            logits, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    }


def _gate_reference(oracle, positions, layer):
    index = [oracle["positions"].index(p) for p in positions]
    scores = oracle["router_scores"][index, layer].to(torch.bfloat16).float()
    indices = oracle["router_indices"][index, layer].to(torch.int64).float()
    return torch.cat([scores, indices], dim=-1)


register(
    FusedKernel(
        name=NAME,
        replaces="topk, slice, subtract, exp, fill padding, sum, div, typecast bf16, to_layout x2, typecast uint16 (the router tail per layer)",
        tolerance=BITWISE,
        fused=router_tail,
        composed=router_tail_composed,
        gate=GateSpec(inputs=_gate_inputs, output=routing_table, reference=_gate_reference, layers=tuple(range(48))),
    )
)
