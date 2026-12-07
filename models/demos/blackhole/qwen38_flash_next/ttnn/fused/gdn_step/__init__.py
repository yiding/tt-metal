# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step``: one GDN decode step from the fused projection to the gated output, one program per layer.

Covers the conv ring slot write, the z/a/b slices, conv + SiLU, the head split, the decay and write gates, both l2
norms, the fp32 delta-rule state update, the read-out, the gated RMSNorm and the sigmoid gate. One core per (lane,
value head) item; the state stays fp32 and is updated in place. The 1-row body runs it at rows = 1 and the
batched-lanes body (``_forward_decode_lanes_fused`` in ttnn/gdn.py) at rows = B, lane u = state slot u and ring row u.
Rounding follows tt/gdn.py (the oracle), not the chain, so the tolerance class is COMPONENT; ``reference_step`` is the
kernel's arithmetic in torch.

The program is compiled for one device's head geometry (``gdn_geometry``: 12 value / 4 key heads at TP4, 24 / 8 at TP2,
48 / 16 at TP1), taken from the state's head count; the per-item arithmetic does not depend on it. The module's
constants are the process's width (``contracts.TP_SIZE``).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

import ttnn

from .. import gdn_geometry
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register
from ...contracts import TP_SIZE

NAME = "gdn_step"
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
COMPUTE = fp.kernel_source(NAME, "compute.cpp")

# The process's per-device geometry (TP4: 12 value / 4 key heads, projection 4160 = q|k|v 2560 | z 1536 | a 32 | b 32).
GEOMETRY = gdn_geometry.for_tp(TP_SIZE)
HEADS = GEOMETRY.value_heads
QK_HEADS = GEOMETRY.qk_heads
HEAD_DIM = gdn_geometry.HEAD_DIM
QK_WIDTH = GEOMETRY.qk_width
VALUE_WIDTH = GEOMETRY.value_width
QKV_WIDTH = GEOMETRY.qkv_width
A_COLUMN = GEOMETRY.a_column
B_COLUMN = GEOMETRY.b_column
PROJECTION_WIDTH = GEOMETRY.projection_width
STATE_TILES = 16
EPS = 1.0e-6
# The model's GDN heads, split 16/TP key and 48/TP value heads per device.
MODEL_QK_HEADS, MODEL_VALUE_HEADS = gdn_geometry.MODEL_QK_HEADS, gdn_geometry.MODEL_VALUE_HEADS
# The widths the step program is written for (its tile offsets and head counts are named compile-time args); the
# registry's TP_ADMITTED says where it is proven and serves.
KERNEL_TP = (1, 2, 4)

BF16, FP32 = ttnn.bfloat16, ttnn.float32
# (index, dtype, pages); indices must match the three kernels
CBS = (
    (0, BF16, 12),
    (1, BF16, 36),
    (2, BF16, 48),
    (3, BF16, 4),
    (4, BF16, 2),
    (5, FP32, 2),
    (6, BF16, 4),
    (7, FP32, 16),
    (8, BF16, 1),
    (9, FP32, 2),
    (10, BF16, 4),
    (11, BF16, 12),
    (12, BF16, 4),
    (13, BF16, 2),
    (14, BF16, 4),
    (15, FP32, 4),
    (16, FP32, 4),
    (17, FP32, 4),
    (18, FP32, 1),
    (19, FP32, 1),
    (20, FP32, 16),
    (21, FP32, 16),
    (22, FP32, 4),
    (23, FP32, 4),
    (26, BF16, 4),
    (27, FP32, 1),
)
CB_SNEW, CB_OUTS = 24, 25
# W32 value-column split: the parts' gathered read-out tiles (bf16, the whole head), filled by the parts' writers
CB_GATHER = 28
CB_OWN = 29  # this part's read-out tiles, packed by the compute for the writer to send
SPLITS = (4, 2, 1)
SPLIT_ENV = "QWEN38_GDN_STEP_SPLIT"
# fp32 CBs consumed only by copy_tile (exact unpack to DST); matmul, reduce and broadcast operands stay Default
FP32_COPY_CBS = (5, 7, 18, 19, 21, 22)
# D4: the q/k-core form's value cores compute sigmoid(z) ahead of the recurrence into a CB of their own (fp32, copied
# as cb_sig is)
CB_SIGZ = 30
QK_GATHER_SEM = 1  # the q/k-core form's split read-out gather (its semaphore 0 counts the q / k rows)
# D4 lane sharing (the q/k-core form at B > 1, split 1): a head's B value cores convolve and gate one share of its v / z
# tiles each (tile t on lane t % B) and send them to each other: own tiles (bf16 v, fp32 sigmoid(z)) in CBs 29 / 31,
# arrivals counted on semaphores 2 / 3
SHARE_V_SEM, SHARE_Z_SEM = 2, 3
CB_VOWN, CB_ZOWN = 29, 31
SHARE_ENV = "QWEN38_GDN_STEP_SHARE"
# the classic program's named args for the q/k form's gather / sharing (unused there)
NO_SHARE = {"gather_sem": 0, "share": 1, "share_v_sem": 0, "share_z_sem": 0}


def share_from_env() -> bool:
    """``QWEN38_GDN_STEP_SHARE=0`` keeps every lane's value core convolving and gating all its v / z tiles; default on."""

    value = os.environ.get(SHARE_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{SHARE_ENV} must be 0 or 1, got {value!r}")
QK_FP32_COPY_CBS = (*FP32_COPY_CBS, CB_SIGZ)


def constant_tiles(mesh, dt_bias, neg_exp_A):
    """Per device ``[1, 2H, 32, 32]`` fp32 for its H value heads (``[1, 24, 32, 32]`` at TP4): tiles 0..H-1 =
    dt_bias[h], H..2H-1 = neg_exp_A[h], each filling a tile.

    Full tiles keep the fp32 constants exact on the SFPU path (a broadcast through the source registers would
    truncate them to 19 bits)."""

    heads = int(dt_bias.shape[-1])

    def per_device(tensor):
        return [ttnn.to_torch(local).float().reshape(-1)[:heads] for local in ttnn.get_device_tensors(tensor)]

    host = torch.stack(
        [
            torch.cat(
                [
                    dt.view(heads, 1, 1).expand(heads, fp.TILE, fp.TILE),
                    na.view(heads, 1, 1).expand(heads, fp.TILE, fp.TILE),
                ]
            )
            for dt, na in zip(per_device(dt_bias), per_device(neg_exp_A))
        ]
    ).contiguous()
    return ttnn.from_torch(
        host,
        dtype=FP32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(None, 0)),
    )


def split_from_env() -> int | None:
    """``QWEN38_GDN_STEP_SPLIT`` = 1, 2 or 4 forces the value-column split (1 = the one-core-per-item program); unset
    or ``auto``: :func:`choose_split`."""

    value = os.environ.get(SPLIT_ENV, "").strip().lower()
    if value in ("", "auto"):
        return None
    if value not in ("1", "2", "4"):
        raise ValueError(f"{SPLIT_ENV} must be 1, 2, 4 or auto, got {value!r}")
    return int(value)


QK_ENV = "QWEN38_GDN_STEP_QK"


def qk_cores_from_env() -> bool:
    """``QWEN38_GDN_STEP_QK=0`` keeps every item's q/k work on its own core (the pre-W36 program); default on."""

    value = os.environ.get(QK_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{QK_ENV} must be 0 or 1, got {value!r}")


def qk_cores_fit(rows: int, heads: int, qk_heads: int, cores: int) -> bool:
    """The q/k-core form (W36) places one core per (lane, value head) and one per (qk head, q or k) (D4: one q/k core
    serves every lane, its tile holding all lanes' rows)."""

    return rows * heads + 2 * qk_heads <= cores


def choose_qk_split(rows: int, heads: int, qk_heads: int, cores: int) -> int:
    """D4: the q/k-core form's value-column split: 2 at one row where its 2 H value cores and 2 qk-head q/k cores fit
    (TP2: 48 + 16 of 110), else 1 (the value core's state update and gated norm halve; the gates and the read-out
    statistic stay whole on each part, as in W32's split)."""

    return 2 if rows == 1 and 2 * heads + 2 * qk_heads <= cores else 1


def choose_split(items: int, cores: int, rows: int = 1) -> int:
    """The default value-column split (W32, from the p150 bench ``validation/decode-fuse/bench``, TP2): one row's items
    over 2 parts when they fit one per core (TP2 24 items: 80.2 -> 77.9 us a call); otherwise 1. Split 4 measured
    slower (90.2 us: the conv, l2 norms and gates every part recomputes dominate, not the state columns), as did split 2
    at two rows (98.3 -> 104.8 us)."""

    return 2 if rows == 1 and items * 2 <= cores else 1


def run(
    projected,
    older,
    newest,
    taps,
    constants,
    norm,
    recurrent,
    out,
    *,
    split: int | None = None,
    qk: bool | None = None,
    qk_split: int | None = None,
):
    """The program on explicit tensors (local shapes, one tile row), for the H value heads of ``recurrent`` (the
    geometry, ``gdn_geometry.for_value_heads(H)``; TP4 shapes in brackets): ``projected`` [1,1,rows,P] bf16 (P =
    4160); ``older`` the three older ring slots and ``newest`` the slot this token lands in, [1,1,rows,QKV] bf16
    (2560); ``taps`` 4 x [1,1,1,QKV] bf16; ``constants`` from ``constant_tiles``; ``norm`` [1,1,1,128] bf16;
    ``recurrent`` [rows,H,128,128] fp32 (H = 12; updated in place); ``out`` [1,1,rows,128 H] bf16 (1536; any memory
    layout the TensorAccessor addresses).

    ``split`` (W32; default ``QWEN38_GDN_STEP_SPLIT`` or :func:`choose_split`): S > 1 runs each (lane, head) item on S
    cores, part p owning value-column tiles [p 4/S, (p + 1) 4/S): each part computes the conv, the l2 norms and the gates
    whole, the state update, read-out and gated output of its columns, and the parts gather the read-out tiles for the
    gated norm's statistic. Every output tile's arithmetic is the S = 1 program's (bitwise).

    ``qk`` (W36; default ``QWEN38_GDN_STEP_QK``, on): with no split asked for and when it fits the grid
    (:func:`qk_cores_fit`), the q/k-core form: each qk head's q and k conv + l2 norm run once, on two cores of their
    own (D4: once for all lanes, whose rows share the tile), and are sent to the cores of its value heads (3 per qk head
    and lane), which keep the v conv, the gates, the state update and the gated norm. Each value's arithmetic is the
    one-core program's (bitwise). ``qk_split`` (D4; default :func:`choose_qk_split`) splits its value cores' columns
    as ``split`` does (1 or 2)."""

    rows = fp.rows_of(projected)
    if len(tuple(recurrent.shape)) != 4 or recurrent.dtype != FP32:
        raise ValueError(f"gdn_step state must be [rows, H, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}")
    geometry = gdn_geometry.for_value_heads(recurrent.shape[1])
    heads = geometry.value_heads
    if fp.tile_width_of(projected) != geometry.projection_width:
        raise ValueError(
            f"gdn_step projection width must be {geometry.projection_width} for {heads} value heads, "
            f"got {projected.shape[-1]}"
        )
    if tuple(recurrent.shape) != (rows, heads, HEAD_DIM, HEAD_DIM):
        raise ValueError(
            f"gdn_step state must be [{rows}, {heads}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape} {recurrent.dtype}"
        )
    if len(older) != 3 or len(taps) != 4:
        raise ValueError("gdn_step takes three older ring slots and four taps")
    for slot in (*older, newest):
        if int(slot.shape[-1]) != geometry.qkv_width:
            raise ValueError(f"gdn_step ring slots must be {geometry.qkv_width} wide, got {slot.shape[-1]}")
    if int(constants.shape[1]) != 2 * heads:
        raise ValueError(f"gdn_step constants must hold {2 * heads} tiles, got {constants.shape}")
    mesh = projected.device()
    items = [(lane, head) for lane in range(rows) for head in range(heads)]
    grid = mesh.compute_with_storage_grid_size()
    if split is None:
        split = split_from_env()
    if split is None and qk is None:
        qk = qk_cores_from_env()
    if split is None and qk and qk_cores_fit(rows, heads, geometry.qk_heads, grid.x * grid.y):
        if qk_split is None:
            qk_split = choose_qk_split(rows, heads, geometry.qk_heads, grid.x * grid.y)
        if qk_split not in (1, 2) or rows * heads * qk_split + 2 * geometry.qk_heads > grid.x * grid.y:
            raise ValueError(f"gdn_step q/k-core split {qk_split} at {rows} rows on a {grid.x}x{grid.y} grid")
        share = rows if qk_split == 1 and rows > 1 and share_from_env() else 1
        _run_qk(geometry, rows, projected, older, newest, taps, constants, norm, recurrent, out, qk_split, share)
        return out
    if split is None:
        split = choose_split(len(items), grid.x * grid.y, rows)
    if split not in SPLITS or (split > 1 and len(items) * split > grid.x * grid.y):
        raise ValueError(f"gdn_step split {split} for {len(items)} items on a {grid.x}x{grid.y} grid")
    named = {**dict(geometry.named_args()), "split": split, "role": 0, **NO_SHARE}
    work = fp.split_work(len(items) * split, mesh)
    cores = fp.core_set(work)
    if split > 1:
        from .. import gr_read

        if any(w.count != 1 for w in work):
            raise RuntimeError(f"gdn_step split {split}: every core must take exactly one (item, part)")
        noc = gr_read.noc_map(mesh)
        # unit u = item u // split, part u % split; each part's writer needs every part's NoC coordinates
        coordinates = [noc[(w.core.x, w.core.y)] for w in work]

        def pairs(w):
            item, part = divmod(w.start, split)
            group = coordinates[item * split : (item + 1) * split]
            return [*items[item], part, *(value for xy in group for value in xy)]

        def compute_args(w):
            return [w.count, w.start % split]

    else:

        def pairs(w):
            return [value for item in items[w.start : w.start + w.count] for value in item]

        def compute_args(w):
            return [w.count]

    reader_cta = [rows]
    for tensor in (projected, *older, *taps, constants, norm, recurrent, newest):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        *(t.buffer_address() for t in older),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
        newest.buffer_address(),
    ]
    writer_cta = [rows, *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    writer_addrs = [recurrent.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1")]
    cbs = [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores) for index, dtype, pages in CBS]
    semaphores = []
    if split > 1:
        cbs.append(fp.cb_descriptor(CB_GATHER, BF16, fp.TILE_BYTES[BF16], 4, cores))
        cbs.append(fp.cb_descriptor(CB_OWN, BF16, fp.TILE_BYTES[BF16], 4 // split, cores))
        semaphores.append(fp.semaphore_descriptor(0, cores))
    # the new state is read back by the compute (CB_SNEW) and drained by the writer (CB_OUTS): one allocation
    cbs.append(
        ttnn.CBDescriptor(
            total_size=STATE_TILES * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEW, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )

    reader = fp.reader_kernel(
        READER, cores, reader_cta, [(w.core, [*reader_addrs, w.count, *pairs(w)]) for w in work], named=named
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *pairs(w)]) for w in work],
        defines=defines,
        named={"value_heads": heads, "qk_heads": geometry.qk_heads, "split": split, "role": 0, **NO_SHARE},
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [],
        [(w.core, compute_args(w)) for w in work],
        defines=defines,
        named={"split": split, "role": 0, "share": 1, "lane_rows": rows},
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, *older, *taps, constants, norm, recurrent, newest]
    fp.run_program([*io, out], fp.program_descriptor([reader, writer, compute], cbs, semaphores))
    return out


def _cbs(cores):
    cbs = [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores) for index, dtype, pages in CBS]
    cbs.append(fp.cb_descriptor(CB_SIGZ, FP32, fp.TILE_BYTES[FP32], 4, cores))
    # the new state is read back by the compute (CB_SNEW) and drained by the writer (CB_OUTS): one allocation
    cbs.append(
        ttnn.CBDescriptor(
            total_size=STATE_TILES * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEW, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    return cbs


# the logical columns [0, QK_BLOCK_COLUMNS) map to contiguous NoC columns on the harvested p150 (gr_read._rectangle)
QK_BLOCK_COLUMNS = 7


def _qk_blocks(mesh, noc, rows, heads, qk_heads, split):
    """D4: the q/k-core form's placement with each qk head's value cores on one NoC rectangle (its value heads across,
    its lanes x parts down), so its q / k cores multicast the rows once. Blocks fill logical columns
    [0, QK_BLOCK_COLUMNS) in bands; the q/k cores take the first free cores (x-major). Returns ({(lane, head, part):
    core}, q/k cores in (qk head, q | k) order, {qk head: NoC (x0, y0, x1, y1)}), or None when the blocks do not fit
    (then ``fp.split_work`` places the cores and the rows go out one by one)."""

    grid = mesh.compute_with_storage_grid_size()
    repeat, height = heads // qk_heads, rows * split
    across, bands = QK_BLOCK_COLUMNS // repeat, grid.y // height
    if across * bands < qk_heads:
        return None
    value_at, rectangles = {}, {}
    for group in range(qk_heads):
        x0, y0 = (group % across) * repeat, (group // across) * height
        for r in range(repeat):
            for j in range(height):
                lane, part = divmod(j, split)
                value_at[(lane, group * repeat + r, part)] = ttnn.CoreCoord(x0 + r, y0 + j)
        corners = [noc[(x0 + dx, y0 + dy)] for dx in range(repeat) for dy in range(height)]
        xs, ys = sorted({c[0] for c in corners}), sorted({c[1] for c in corners})
        if xs != list(range(xs[0], xs[0] + repeat)) or ys != list(range(ys[0], ys[0] + height)):
            return None  # not one NoC rectangle on this grid
        rectangles[group] = (xs[0], ys[0], xs[-1], ys[-1])
    used = {(c.x, c.y) for c in value_at.values()}
    free = [ttnn.CoreCoord(x, y) for x in range(grid.x) for y in range(grid.y) if (x, y) not in used]
    if len(free) < 2 * qk_heads:
        return None
    return value_at, free[: 2 * qk_heads], rectangles


def _run_qk(geometry, rows, projected, older, newest, taps, constants, norm, recurrent, out, split=1, share=1):
    """The q/k-core form (W36): value cores first (lane-major, one per (lane, value head)), then the q/k cores (one per
    (qk head, q | k), serving every lane). Every CB is declared on every core so a q/k core's cb_qrow / cb_krow base is
    its value cores' too; a q/k core's writer sends its 4 fp32 rows there and raises their semaphore 0 (two arrivals
    each).

    D4: a value core runs its gates while its v conv groups land (one batch of reads), then sigmoid(z) and the state
    decay before it waits for the q / k rows; a q/k core issues its four conv groups as one batch. Each step's
    arithmetic is unchanged (bitwise the W36 program).

    D4 lane sharing (``share`` = rows > 1, split 1): lane l's value core of a head convolves and gates only the
    value tiles t with t % rows == l (its own tiles, CBs 29 / 31) and NoC-writes them into every lane's cb_qkv /
    cb_sigz (semaphores SHARE_V_SEM / SHARE_Z_SEM), so the lanes split the per-head conv and sigmoid work; each tile
    is computed by the same LLK calls on the same inputs, so the bytes are the ones each lane computed before.

    D4 multicast placement (``_qk_blocks``): where each qk group's value cores fit one NoC rectangle, a q/k core
    multicasts its rows to the rectangle instead of unicasting to each value core; otherwise the cores are placed
    by ``split_work`` and the rows unicast."""

    from .. import gr_read

    heads, qk_heads = geometry.value_heads, geometry.qk_heads
    repeat = heads // qk_heads
    mesh = projected.device()
    # value unit (lane, head, part): split S > 1 runs a value head over S cores by value-column tiles (W32's split,
    # gathering the read-out on semaphore QK_GATHER_SEM)
    values = [(lane, head, part) for lane in range(rows) for head in range(heads) for part in range(split)]
    # D4: one q/k core per (qk head, q | k) for every lane (the conv and l2 norm are row-wise over the lanes' tile)
    qks = [(0, group, which) for group in range(qk_heads) for which in (0, 1)]
    noc = gr_read.noc_map(mesh)
    placed = _qk_blocks(mesh, noc, rows, heads, qk_heads, split)
    if placed is None:
        work = fp.split_work(len(values) + len(qks), mesh)
        if any(w.count != 1 for w in work):
            raise RuntimeError("gdn_step q/k cores: every core must take exactly one unit")
        value_list = [w.core for w in work[: len(values)]]
        qk_list = [w.core for w in work[len(values) :]]
        rectangles = None
    else:
        value_at, qk_list, rectangles = placed
        value_list = [value_at[unit] for unit in values]
    value_xy = {item: noc[(core.x, core.y)] for item, core in zip(values, value_list)}
    value_work = [fp.CoreWork(core, i, 1) for i, core in enumerate(value_list)]
    qk_work = [fp.CoreWork(core, len(values) + i, 1) for i, core in enumerate(qk_list)]
    every = fp.core_set([*value_work, *qk_work])
    value_cores, qk_cores = fp.core_set(value_work), fp.core_set(qk_work)

    reader_cta = [rows]
    for tensor in (projected, *older, *taps, constants, norm, recurrent, newest):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        *(t.buffer_address() for t in older),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
        newest.buffer_address(),
    ]
    writer_cta = [rows, *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    writer_addrs = [recurrent.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1")]
    geometry_named = dict(geometry.named_args())

    def qk_args(unit):
        lane, group, which = unit
        dests = [
            value_xy[(lane, group * repeat + r, part)]
            for lane in range(rows)
            for r in range(repeat)
            for part in range(split)
        ]
        mcast = [0, 0, 0, 0, 0] if rectangles is None else [1, *rectangles[group]]
        return [lane, group, which, len(dests), *(value for xy in dests for value in xy), *mcast]

    if share > 1 and (split != 1 or share != rows or share > HEAD_DIM // fp.TILE):
        raise ValueError(f"gdn_step lane sharing over {share} lanes needs split 1 and {rows} rows <= 4")

    def own_tiles(lane):
        return [t for t in range(HEAD_DIM // fp.TILE) if t % share == lane] if share > 1 else []

    def value_args(unit):
        lane, head, part = unit
        if share > 1:
            own = own_tiles(lane)
            lanes = [value_xy[(peer, head, 0)] for peer in range(share)]
            return [lane, head, len(own), *own, *[0] * (4 - len(own)), *(value for xy in lanes for value in xy)]
        if split == 1:
            return [lane, head]
        parts = [value_xy[(lane, head, p)] for p in range(split)]
        return [lane, head, part, *(value for xy in parts for value in xy)]

    kernels = []
    for role, role_work, units, args in (
        (1, value_work, values, value_args),
        (2, qk_work, qks, qk_args),
    ):
        role_split = split if role == 1 else 1
        role_named = {
            "gather_sem": QK_GATHER_SEM,
            "share": share if role == 1 else 1,
            "share_v_sem": SHARE_V_SEM,
            "share_z_sem": SHARE_Z_SEM,
        }
        role_cores = value_cores if role == 1 else qk_cores
        per_core = [(w.core, args(unit)) for w, unit in zip(role_work, units)]
        kernels.append(
            fp.reader_kernel(
                READER,
                role_cores,
                reader_cta,
                [(core, [*reader_addrs, 1, *a]) for core, a in per_core],
                named={**geometry_named, "split": role_split, "role": role, **role_named},
            )
        )
        kernels.append(
            fp.writer_kernel(
                WRITER,
                role_cores,
                writer_cta,
                [(core, [*writer_addrs, 1, *a]) for core, a in per_core],
                defines=defines,
                named={"value_heads": heads, "qk_heads": qk_heads, "split": role_split, "role": role, **role_named},
            )
        )
        kernels.append(
            fp.compute_kernel(
                COMPUTE,
                role_cores,
                [],
                [
                    (core, [1, unit[2], len(own_tiles(unit[0]))] if role == 1 else [1, 0, 0])
                    for (core, _), unit in zip(per_core, units)
                ],
                defines=defines,
                named={"split": role_split, "role": role, "share": role_named["share"], "lane_rows": rows},
                fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest=True,
                unpack_to_dest_fp32=QK_FP32_COPY_CBS,
            )
        )
    io = [projected, *older, *taps, constants, norm, recurrent, newest]
    semaphores = [fp.semaphore_descriptor(0, every)]
    cbs = _cbs(every)
    if split > 1:
        cbs.append(fp.cb_descriptor(CB_GATHER, BF16, fp.TILE_BYTES[BF16], 4, every))
        cbs.append(fp.cb_descriptor(CB_OWN, BF16, fp.TILE_BYTES[BF16], 4 // split, every))
        semaphores.append(fp.semaphore_descriptor(QK_GATHER_SEM, every))
    if share > 1:
        cbs.append(fp.cb_descriptor(CB_VOWN, BF16, fp.TILE_BYTES[BF16], 4, every))
        cbs.append(fp.cb_descriptor(CB_ZOWN, FP32, fp.TILE_BYTES[FP32], 4, every))
        semaphores += [fp.semaphore_descriptor(SHARE_V_SEM, every), fp.semaphore_descriptor(SHARE_Z_SEM, every)]
    fp.run_program([*io, out], fp.program_descriptor(kernels, cbs, semaphores))


def _constants(gdn):
    tiles = getattr(gdn, "_fused_gdn_step_constants", None)
    if tiles is None:
        tiles = constant_tiles(gdn.mesh_device, gdn.weights.dt_bias, gdn.weights.neg_exp_A)
        gdn._fused_gdn_step_constants = tiles
    return tiles


def gdn_step(gdn, projected, window, state):
    """The fused step at the chain site: ``projected`` from ``_project`` (one row) or ``_project_lanes_unsplit`` (B
    lane rows), ``window`` the conv ring (oldest first, the last slot receives this token), ``state`` the layer's GDN
    state at the same rows; returns the gated output in the out-projection's activation layout and updates
    ``state.recurrent`` and the newest slot in place."""

    rows = fp.rows_of(projected)
    out = fp.allocate(
        (1, 1, rows, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, gdn.out_proj_act_memory_config
    )
    run(
        projected, window[:3], window[3], gdn.weights.conv_taps, _constants(gdn), gdn.weights.norm, state.recurrent, out
    )
    ttnn.deallocate(projected)
    return out


def geometry_admitted(tp_size: int | None = None, kernel_tp=KERNEL_TP) -> bool:
    """Whether a 1 x ``tp_size`` mesh (the process's ``contracts.TP_SIZE`` when None) is a width the program is
    written for (``kernel_tp``: the step's ``KERNEL_TP``) and its head split is this module's ``GEOMETRY`` (the
    constants every caller sizes its tensors with). Where the program serves is the registry's ``TP_ADMITTED``."""

    tp_size = TP_SIZE if tp_size is None else tp_size
    if tp_size not in gdn_geometry.SUPPORTED_TP or tp_size not in kernel_tp:
        return False
    return gdn_geometry.for_tp(tp_size) == GEOMETRY


def lanes_admitted() -> bool:
    """Whether the batched-lanes body may bind the fused step: its rows > 1 form is the 1-row step's per-item program
    over (lane, value head) items (``split_work`` deals them over the grid, several per core when they outnumber it),
    so it binds wherever the 1-row step's geometry does (M4 W14a: TP2 / TP1 lanes; TP4 unchanged)."""

    return geometry_admitted()


def admits(gdn, projected, window, state) -> bool:
    """The fused step's input contract for one call, as ``run`` asserts it: a head geometry the program is written for
    (``geometry_admitted``), ``projected`` one row tile of the projection width, four ring slots, and the fp32
    recurrent state with one lane per row. Host fakes whose padded shape is their logical shape fail it and take the
    composed chain (``registry.resolve_admitted``)."""

    if not geometry_admitted():
        return False
    if not (fp.is_row_tile(projected) and fp.is_tile_width(projected, PROJECTION_WIDTH)):
        return False
    try:
        slots = len(window)
    except TypeError:
        return False
    recurrent = getattr(state, "recurrent", None)
    return (
        slots == 4
        and recurrent is not None
        and tuple(recurrent.shape) == (projected.shape[-2], HEADS, HEAD_DIM, HEAD_DIM)
        and recurrent.dtype == FP32
    )


def gdn_step_composed(gdn, projected, window, state):
    """The chain from the projection to the gated output (ttnn/gdn.py)."""

    z, a, b = gdn._split_projection(projected, window[3])
    conv = gdn._causal_conv_decode(window)
    q, k, v, beta, log_decay, producers = gdn._make_recurrent_inputs(conv, a, b)
    return gdn._gate(gdn._recurrent_decode(q, k, v, beta, log_decay, producers, state), z)


def reference_step(projected, older, taps, dt_bias, neg_exp_A, norm, state):
    """tt/gdn.py's arithmetic per lane on host tensors, for the H value heads of ``dt_bias`` (TP4 shapes):
    ``projected`` [rows, 4160] bf16, ``older`` 3 x [rows, 2560] bf16 (oldest first), ``taps`` 4 x [2560] bf16,
    ``dt_bias`` / ``neg_exp_A`` [H = 12] fp32, ``norm`` [128] bf16, ``state`` [rows, 12, 128, 128] fp32.  Returns
    (new_state fp32, gated [rows, 1536] bf16, conv [rows, 2560] bf16, o [rows, 12, 128] bf16, beta [rows, 12] bf16,
    decay [rows, 12] fp32)."""

    from models.demos.blackhole.qwen38_flash_next.reference import gated_delta_recurrent

    g = gdn_geometry.for_value_heads(dt_bias.reshape(-1).shape[0])
    heads, repeat = g.value_heads, g.value_heads // g.qk_heads
    rows = projected.shape[0]
    window = [*older, projected[:, : g.qkv_width]]
    conv = sum(w.float() * t.float() for w, t in zip(window, taps)).to(torch.bfloat16)
    conv = F.silu(conv)
    q = conv[:, : g.qk_width].reshape(rows, 1, g.qk_heads, HEAD_DIM).repeat_interleave(repeat, dim=2)
    k = conv[:, g.qk_width : 2 * g.qk_width].reshape(rows, 1, g.qk_heads, HEAD_DIM).repeat_interleave(repeat, dim=2)
    v = conv[:, 2 * g.qk_width :].reshape(rows, 1, heads, HEAD_DIM)
    z = projected[:, g.qkv_width : g.a_column].reshape(rows, 1, heads, HEAD_DIM)
    a = projected[:, g.a_column : g.a_column + heads].reshape(rows, 1, heads)
    b = projected[:, g.b_column : g.b_column + heads].reshape(rows, 1, heads)
    beta = b.sigmoid()
    log_decay = neg_exp_A.float() * F.softplus(a.float() + dt_bias.float())
    output, new_state = gated_delta_recurrent(q, k, v, log_decay, beta, state, l2_normalize_qk=True)
    normalized = output.float() * torch.rsqrt(output.float().square().mean(dim=-1, keepdim=True) + EPS)
    normalized = norm * normalized.to(output.dtype)
    gated = (normalized * torch.sigmoid(z.float())).to(output.dtype)
    return (
        new_state,
        gated.reshape(rows, g.value_width),
        conv,
        output.reshape(rows, heads, HEAD_DIM),
        beta[:, 0],
        log_decay[:, 0].exp(),
    )


register(
    FusedKernel(
        name=NAME,
        replaces="GDN decode programs 4-52: ring-slot slice, z/a/b slices, conv + SiLU, head split, gates, l2 norms, "
        "fp32 delta-rule update, read-out, gated RMSNorm, sigmoid gate (49 programs per layer); the same programs of "
        "the batched-lanes body on B rows (one item per (lane, value head))",
        tolerance=COMPONENT,
        fused=gdn_step,
        composed=gdn_step_composed,
        admits=admits,
        component_proof="the fused step's state and gated output against the CPU oracle on real inputs",
        # the audit capture holds no GDN recurrent state; checked by the real-input step probe against the oracle
        gate=None,
    )
)
