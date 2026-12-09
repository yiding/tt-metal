# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_rows_scan``: the MTP verify rows' GDN body as one program per layer.

The program is ``gdn_step``'s serial fp32 recurrence in a row loop over the k + 1 verify rows, with the same LLK calls,
rounding points and DST accumulation order, so it is bitwise ``rows`` sequential ``gdn_step`` calls. Besides the gated
tile it writes the prefix states ``prefix[a]`` (the state after ``a + 1`` rows, ``[rows, 12, 128, 128]`` fp32), so the
commit copies slot ``accepted`` into ``state.recurrent`` (``pick``) and ``forward_rows`` returns ``final_state=None``.
Admission is fixed when the rows state is allocated (``attach``).

The kernels are compiled for the process width's head geometry (``gdn_step.GEOMETRY``: 12 / 24 / 48 value heads at
TP4 / TP2 / TP1; named compile-time args); the single form puts one (value head, column block) item per core with
``SPLIT`` blocks per head where the grid holds them (TP4 48, TP2 96 items) and whole heads otherwise (TP1: 48 items).
The lanes form is TP4-only (lanes are refused at TP1 / TP2).
"""

from __future__ import annotations

import os

import torch

import ttnn

from .. import program as fp
from .. import gdn_rows_wrap as wrap
from .. import gdn_step
from .. import gr_read
from ..gdn_step import (
    A_COLUMN,
    B_COLUMN,
    HEAD_DIM,
    HEADS,
    PROJECTION_WIDTH,
    QKV_WIDTH,
    STATE_TILES,
    VALUE_WIDTH,
)
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "gdn_rows_scan"
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
COMPUTE = fp.kernel_source(NAME, "compute.cpp")
PICK = fp.kernel_source(NAME, "pick.cpp")
# dg11: B lanes' commits (pick + FIR history select) in one data-movement program
COMMIT_LANES = fp.kernel_source(NAME, "commit_lanes.cpp")
# the lanes form (one (value head, lane) item per core, the whole head per core, compute.cpp shared)
READER_LANES = fp.kernel_source(NAME, "reader_lanes.cpp")
WRITER_LANES = fp.kernel_source(NAME, "writer_lanes.cpp")
PICK_LANES = fp.kernel_source(NAME, "pick_lanes.cpp")
# G3: the q/k-core form (value cores + q/k cores; compute.cpp shared under the named `role`)
READER_QK = fp.kernel_source(NAME, "reader_qk.cpp")
WRITER_QK = fp.kernel_source(NAME, "writer_qk.cpp")

TILE = fp.TILE  # the verify tile: 32 rows
HT = HEAD_DIM // TILE  # 4 column tiles per head
HISTORY_ROWS = 3  # the FIR history rows before row 0
# State column blocks per value head: 1 = one head per core (12 items at TP4), 4 = one 32-column block per core (48
# items, the faster form on device); ``run(..., split=1)`` gives the head-per-core form, which ``run`` also takes when
# the grid cannot hold HEADS x SPLIT items (TP1: 192 > 110).
SPLIT = 4
# The most verify rows the fold admits (k + 1; the prefix states are rows x 786 KB per layer per device).
MAX_ROWS = 8
# The lanes form: B lanes x R rows (R = k + 1 <= MAX_ROWS) lane-major in one tile (B * R <= 32), one (value head,
# lane) item per core; prefix slot u * R + j is lane u after j + 1 rows.
MAX_LANES = 8
# The lanes form places one (value head, lane) item per core (``run_lanes`` raises otherwise), so the grid (~110 worker
# cores) caps the lanes by the head count per device: TP4 12 heads -> 8 (MAX_LANES), TP2 24 -> 4, TP1 48 -> 2.
MAX_LANES_BY_TP = {4: MAX_LANES, 2: 4, 1: 2}
# The layer's verify segment with the fold on: the all-gather, the projection linear, its S2I, the qkv landing slice,
# this program, the out-projection linear, the reduce-scatter; the commit: the pick, the history concat and its select
# matmul.
PROGRAMS_PER_LAYER = 7
COMMIT_PROGRAMS_PER_LAYER = 3

BF16, FP32 = ttnn.bfloat16, ttnn.float32

# Circular buffers of the scan program (index, dtype, pages), the indices shared with the three kernels; the state
# hand-off CB_SNEWC (30) / CB_OUTS (25) is one allocation under two indices (the compute reads the next row's state
# back, the writer drains it), at twice the item's state tiles so a row's pack overlaps the previous state's drain.
CB_STATE, CB_SNEW, CB_OUTS, CB_SNEWC, CB_OROWS, CB_OBF = 7, 24, 25, 30, 29, 31
# fp32 CBs consumed only by copy_tile (exact unpack to DST); matmul, reduce and broadcast operands stay Default
FP32_COPY_CBS = (5, 7, 18, 19, 21, 22, 30)
# G3's q/k-core form: a value core's own sigmoid(z) tiles (fp32, copied into the gated norm's last multiply as cb_sig)
CB_SIGZ = 28
QK_FP32_COPY_CBS = (*FP32_COPY_CBS, CB_SIGZ)
# semaphores of the q/k-core form: 0 the o exchange (as the single form), 1 the k rows / columns landed, 2 the q rows
QK_K_SEM, QK_Q_SEM = 1, 2
# G4: the q/k lanes form (B lanes' rows lane-major in one launch, each lane's own state, history and prefix tensors)
MAX_QK_LANES = 4
CB_LANEHIST = 32  # lanes 1 .. B-1's history tiles of the conv tile in flight (reader_qk.cpp)
QK_ENV = "QWEN38_GDN_ROWS_SCAN_QK"
QK_MERGE_ENV = "QWEN38_GDN_ROWS_SCAN_QK_MERGE"


def cb_table(rows: int, vbt: int, *, lanes: int = 1) -> tuple[tuple[int, object, int], ...]:
    """The plain CBs of the scan program for ``rows`` real rows and ``vbt`` state column tiles per item (``lanes``:
    G4's q/k lanes form, B lanes' rows, masks, gate tiles and states)."""

    nt = 2 * HT + vbt  # conv tiles per item: q, k, the item's v tiles
    st = HT * vbt  # state tiles per item
    tr = lanes * rows  # tile rows
    return (
        (0, BF16, nt),  # P: the projection's q|k|v tiles (conv slot 3)
        (1, BF16, 3 * nt),  # S: the three shifted slots per tile
        (2, BF16, 4 * nt),  # T: the four taps per tile
        (3, BF16, HT),  # Z
        (4, BF16, 2),  # AB: the a and b tiles (every row's gate scalars; the gates take all rows in one pass)
        (5, FP32, 2),  # DTNA
        (6, BF16, HT),  # W
        (7, FP32, lanes * st),  # STATE (S at pass start; every lane's)
        (8, BF16, tr),  # MASK: one-hot row masks
        (9, FP32, 2),  # SCALER
        (10, BF16, 4),  # CONVSUM
        (11, BF16, nt),  # QKV: silu(conv)
        (12, BF16, HT),  # SQ / NRMW
        (13, FP32, 2),  # GALL: beta_all / decay_all (compute -> reader, which replicates them per row)
        (14, BF16, HT),  # UNIT / NRM
        (15, FP32, HT),  # QROW
        (16, FP32, HT),  # KROW
        (17, FP32, HT),  # KCOL
        (18, FP32, tr),  # BETA: one tile per row
        (19, FP32, tr),  # DECAY: one tile per row
        (20, FP32, st),  # SDEC
        (21, FP32, st),  # SDECC
        (22, FP32, HT),  # VREAD / SIG
        (23, FP32, HT),  # DELTAB / SQO
        (24, FP32, st),  # SNEW (the o matmul's operand)
        (26, BF16, HT),  # OUTG
        (27, FP32, 1),  # RS
        (29, BF16, HT),  # OROWS: the assembled o rows (writer -> compute)
        (31, BF16, 2 * vbt),  # OBF: each row's o tiles (compute -> writer)
    )


def _release(*tensors) -> None:
    for tensor in tensors:
        if tensor is not None and tensor.is_allocated():
            ttnn.deallocate(tensor)


def _items(split: int) -> list[tuple[int, int]]:
    return [(head, vb) for head in range(HEADS) for vb in range(split)]


def default_split(mesh) -> int:
    """``SPLIT`` where the grid holds HEADS x SPLIT items (one per core), else 1 (one whole head per core)."""

    grid = mesh.compute_with_storage_grid_size()
    return SPLIT if HEADS * SPLIT <= grid.x * grid.y else 1


def _geometry_named() -> dict[str, int]:
    """The reader's named compile-time args: ``gdn_step``'s geometry (the process width's)."""

    return gdn_step.GEOMETRY.named_args()


def run(
    projected, history, taps, constants, norm, recurrent, prefix, out, *, split: int | None = None, qk: bool | None = None
):
    """The scan program on explicit tensors (local shapes).

    ``projected`` [1,1,32,4160] bf16 TILE (rows past the real ones finite); ``history`` [1,1,32,2560] bf16 (rows 0..2
    valid); ``taps`` 4 x [1,1,1,2560] bf16; ``constants`` from ``gdn_step.constant_tiles``; ``norm`` [1,1,1,128] bf16;
    ``recurrent`` [1,12,128,128] fp32 (read only); ``prefix`` [rows,12,128,128] fp32 (slot a = the state after a + 1
    rows); ``out`` [1,1,32,1536] bf16 (rows >= rows exact zeros). ``split`` overrides ``SPLIT``.

    ``qk`` (G3; default ``QWEN38_GDN_ROWS_SCAN_QK``, on): with the column-block split at TP2, the q/k-core form
    (:func:`run_qk`) where its placement fits the grid; bitwise this program."""

    rows = int(prefix.shape[0])
    split = default_split(projected.device()) if split is None else int(split)
    if split not in (1, 4):
        raise ValueError(f"{NAME} split is 1 (one head per core) or 4 (one column block per core), got {split}")
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"{NAME} admits 1..{MAX_ROWS} rows, got {rows}")
    if not fp.is_row_tile(projected) or fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"{NAME} projection must be one row tile of width {PROJECTION_WIDTH}, got {projected.shape}")
    if tuple(recurrent.shape) != (1, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(f"{NAME} state must be [1, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}")
    if tuple(prefix.shape) != (rows, HEADS, HEAD_DIM, HEAD_DIM) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} prefix states must be [rows, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {prefix.shape}"
        )
    if tuple(history.shape) != (1, 1, TILE, QKV_WIDTH) or history.dtype != BF16:
        raise ValueError(f"{NAME} history must be [1, 1, {TILE}, {QKV_WIDTH}] bf16, got {history.shape}")
    if len(taps) != 4:
        raise ValueError(f"{NAME} takes four conv taps")
    mesh = projected.device()
    if (qk_from_env() if qk is None else qk) and split == SPLIT and gdn_step.GEOMETRY.tp == 2:
        plan = qk_plan(mesh)
        if plan is not None:
            return run_qk(projected, history, taps, constants, norm, recurrent, prefix, out, plan)
    vbt = HT // split
    items = _items(split)
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)
    if len(work) != len(items):
        raise RuntimeError(f"{NAME} places one item per core; {len(items)} items got {len(work)} cores")

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    # The column-block form: the four cores of a head exchange their o-row tiles through L1, so each item's writer
    # takes its three peers' NoC coordinates (read from the mesh: the logical -> NoC map is not linear).
    peers_of = {}
    if split > 1:
        noc = gr_read.noc_map(mesh)
        core_of = {item: w.core for item, w in zip(items, work)}
        for head, vb in items:
            peers_of[(head, vb)] = [
                value
                for other in range(split)
                if other != vb
                for value in noc[(core_of[(head, other)].x, core_of[(head, other)].y)]
            ]

    def writer_args(w):
        return [value for item in items[w.start : w.start + w.count] for value in (*item, *peers_of.get(item, ()))]

    reader_cta = [rows, vbt]
    for tensor in (projected, history, *taps, constants, norm, recurrent):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        history.buffer_address(),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
    ]
    writer_cta = [rows, vbt, *fp.accessor_args(prefix), *fp.accessor_args(out)]
    writer_addrs = [prefix.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1")]
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)
        for index, dtype, pages in cb_table(rows, vbt)
    ]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=2 * HT * vbt * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEWC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    reader = fp.reader_kernel(
        READER,
        cores,
        reader_cta,
        [(w.core, [*reader_addrs, w.count, *pairs(w)]) for w in work],
        defines=defines,
        named=_geometry_named(),
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *writer_args(w)]) for w in work],
        defines=defines,
        named={"value_heads": HEADS},
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [rows, vbt],
        [(w.core, [w.count]) for w in work],
        defines=defines,
        named={"role": 0, "tile_rows": rows, "lanes": 1},
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, history, *taps, constants, norm, recurrent, prefix, out]
    meta = fp.program_meta(
        NAME,
        "verify_rows",
        # the gated tile head-sharded on dim 3 as the wrap stamps it, the prefix states on the heads (dim 1) as the
        # recurrent state is
        outputs=((out, 3), (prefix, 1)),
    )
    descriptor = fp.program_descriptor([reader, writer, compute], cbs, semaphores=[fp.semaphore_descriptor(0, cores)])
    fp.run_program(io, descriptor, meta=meta)
    return out


# ------------------------------------------------------------------------------------ G3: the q/k-core form


def qk_from_env() -> bool:
    """``QWEN38_GDN_ROWS_SCAN_QK=0`` keeps the single form (every core convolves and normalizes its q and k); default
    on."""

    value = os.environ.get(QK_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{QK_ENV} must be 0 or 1, got {value!r}")


def qk_merge_from_env() -> bool:
    """dg9: the q/k form's kernel, CB and semaphore core sets as few rectangles (default); ``QWEN38_GDN_ROWS_SCAN_QK_MERGE=0``
    keeps one CoreRange per core. Same cores, args and programs either way (bitwise); only the launch's dispatch
    differs."""

    value = os.environ.get(QK_MERGE_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{QK_MERGE_ENV} must be 0 or 1, got {value!r}")


class QKPlan:
    """The q/k-core form's placement: ``value_at[(head, block)]`` the value cores (logical (x, y)), ``qk`` a list of
    (logical core, qk head, which: 0 q, 1 k, 2 k then q), ``rectangles[group]`` the NoC rectangles (x0, y0, x1, y1,
    cores) that cover exactly the group's value cores, ``noc`` the logical -> NoC map."""

    __slots__ = ("value_at", "qk", "rectangles", "noc")

    def __init__(self, value_at, qk, rectangles, noc):
        self.value_at, self.qk, self.rectangles, self.noc = value_at, qk, rectangles, noc


def _noc_rectangle(noc, cells):
    """The NoC (x0, y0, x1, y1, n) of logical ``cells`` when their NoC images are exactly a rectangle, else None."""

    points = {tuple(noc[cell]) for cell in cells}
    xs, ys = sorted({x for x, _ in points}), sorted({y for _, y in points})
    if xs != list(range(xs[0], xs[-1] + 1)) or ys != list(range(ys[0], ys[-1] + 1)):
        return None
    if len(points) != len(xs) * len(ys) or len(points) != len(cells):
        return None
    return (xs[0], ys[0], xs[-1], ys[-1], len(points))


def qk_placement(noc, grid_x: int, grid_y: int, heads: int, qk_heads: int, split: int, budget: int = 200_000):
    """Pure placement search for the q/k-core form (no device): each qk group's ``heads // qk_heads x split`` value
    cores on logical rectangles whose NoC images are rectangles (one multicast each; a group takes one rectangle, or
    two halves where whole ones do not fit), then the q/k cores on the free cores: two per qk head (q, k) where they
    fit, else one doing k then q. Returns a QKPlan or None."""

    if heads % qk_heads:
        return None
    repeat = heads // qk_heads
    size = repeat * split
    cells_all = [(x, y) for y in range(grid_y) for x in range(grid_x)]
    if heads * split + qk_heads > len(cells_all):
        return None

    def candidates(n):
        out = []
        for w in range(1, n + 1):
            if n % w or w > grid_x or n // w > grid_y:
                continue
            h = n // w
            for y0 in range(grid_y - h + 1):
                for x0 in range(grid_x - w + 1):
                    cells = [(x0 + dx, y0 + dy) for dy in range(h) for dx in range(w)]
                    rect = _noc_rectangle(noc, cells)
                    if rect is not None:
                        out.append((frozenset(cells), rect))
        out.sort(key=lambda c: (min(y for _, y in c[0]), min(x for x, _ in c[0])))
        return out

    for pieces in (1, 2):
        if size % pieces:
            continue
        options = candidates(size // pieces)
        need = qk_heads * pieces
        chosen, used, nodes = [], set(), [0]

        def search(start):
            if len(chosen) == need:
                return True
            nodes[0] += 1
            if nodes[0] > budget:
                return False
            for i in range(start, len(options)):
                cells, rect = options[i]
                if cells & used:
                    continue
                chosen.append((cells, rect))
                used.update(cells)
                if search(i + 1):
                    return True
                used.difference_update(cells)
                chosen.pop()
            return False

        if not search(0):
            continue
        free = [cell for cell in cells_all if cell not in used]
        per_head = 2 if len(free) >= 2 * qk_heads else 1
        if len(free) < qk_heads * per_head:
            continue
        value_at, rectangles = {}, {}
        for group in range(qk_heads):
            group_cells = []
            rectangles[group] = []
            for cells, rect in chosen[group * pieces : (group + 1) * pieces]:
                group_cells.extend(sorted(cells, key=lambda c: (c[1], c[0])))
                rectangles[group].append(rect)
            units = [(group * repeat + r, b) for r in range(repeat) for b in range(split)]
            for unit, cell in zip(units, group_cells):
                value_at[unit] = cell
        qk = []
        for group in range(qk_heads):
            if per_head == 2:
                qk.append((free[2 * group + 1], group, 1))  # k
                qk.append((free[2 * group], group, 0))  # q
            else:
                qk.append((free[group], group, 2))  # k then q
        return QKPlan(value_at, qk, rectangles, noc)
    return None


_QK_PLANS: dict = {}


def qk_plan(mesh):
    """The process geometry's q/k-core placement on ``mesh`` (cached per mesh, as the NoC map), or None when it does not fit."""

    grid = mesh.compute_with_storage_grid_size()
    key = (id(mesh), HEADS, gdn_step.QK_HEADS)
    if key not in _QK_PLANS:
        noc = {cell: tuple(xy) for cell, xy in gr_read.noc_map(mesh).items()}
        _QK_PLANS[key] = qk_placement(noc, grid.x, grid.y, HEADS, gdn_step.QK_HEADS, SPLIT)
    return _QK_PLANS[key]


def run_qk(projected, history, taps, constants, norm, recurrent, prefix, out, plan):
    """G3: the scan program's q/k-core form (D4's gdn_step structure). Value cores (value head, column block) run
    their gates, own v conv, own sigmoid(z) and row 0's decay while their qk head's q/k core convolves and
    l2-normalizes k (and transposes it) and q, which it multicasts into the value cores' CBs (semaphores 1 / 2); the
    gated norm runs on each value core's own columns. Every tile's LLK sequence is the single form's, so the outputs
    are bitwise ``run``'s; same tensors and contract (``run`` validated them)."""

    return run_qk_lanes(projected, [history], taps, constants, norm, [recurrent], [prefix], out, plan)


def run_qk_lanes(projected, histories, taps, constants, norm, recurrents, prefixes, out, plan):
    """G4: the q/k-core form over B lanes in one launch. ``projected`` is lane-major (lane u's row r is tile row
    ``u * R + r``, R = the prefix slots; rows past ``B * R`` finite); lane u has its own ``histories[u]``,
    ``recurrents[u]`` and ``prefixes[u]`` (each the B=1 tensor). The conv, the l2 norms, the gates, sigmoid(z) and the
    gated norm run once over the whole tile (row-wise ops, lane u's first rows patched with its own history); each
    value core runs lane 0's recurrence then lane 1's ... from each lane's own state. ``out`` gets every lane's gated
    rows lane-major (rows past ``B * R`` exact zeros). Each row meets the B=1 program's LLK sequence on the same
    values, so lane u's prefix states and gated rows are bitwise its own ``run_qk``. B = 1 is ``run_qk``."""

    lanes = len(histories)
    if not (lanes == len(recurrents) == len(prefixes)) or not 1 <= lanes <= MAX_QK_LANES:
        raise ValueError(f"{NAME} q/k lanes form takes 1..{MAX_QK_LANES} lanes' histories, states and prefixes")
    history, recurrent, prefix = histories[0], recurrents[0], prefixes[0]
    rows = int(prefix.shape[0])
    if lanes * rows > TILE:
        raise ValueError(f"{NAME} q/k lanes form: {lanes} lanes x {rows} rows do not fit one tile")
    for u in range(1, lanes):
        for got, want, label in ((histories[u], history, "history"), (recurrents[u], recurrent, "state"), (prefixes[u], prefix, "prefix")):
            if tuple(got.shape) != tuple(want.shape) or got.dtype != want.dtype or fp.accessor_args(got) != fp.accessor_args(want):
                raise ValueError(f"{NAME} q/k lanes form: lane {u}'s {label} differs from lane 0's layout")
    vbt = HT // SPLIT
    noc = plan.noc
    value_units = _items(SPLIT)
    value_cores = [ttnn.CoreCoord(*plan.value_at[unit]) for unit in value_units]
    qk_cores = [ttnn.CoreCoord(*cell) for cell, _, _ in plan.qk]

    merge = qk_merge_from_env()
    # dg11: with B > 1 lanes the value cores' reader pushes the q rows as soon as they land (inside the B x R gate
    # fills) instead of after them; B = 1 keeps G3's order (QWEN38_GDN_LANES_BATCH=0: G4's order at every B)
    early_q = lanes > 1 and lanes_batch_from_env()

    def core_set(cores):
        # dg9: merged into rectangles (the same cores) unless QWEN38_GDN_ROWS_SCAN_QK_MERGE=0 (one range per core)
        return fp.cells_to_ranges(cores) if merge else ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    value_set, qk_set, every = core_set(value_cores), core_set(qk_cores), core_set([*value_cores, *qk_cores])
    repeat = HEADS // gdn_step.QK_HEADS

    reader_cta = [rows, vbt]
    for tensor in (projected, history, *taps, constants, norm, recurrent):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        history.buffer_address(),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
    ]
    writer_cta = [rows, vbt, *fp.accessor_args(prefix), *fp.accessor_args(out)]
    writer_addrs = [prefix.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1")]

    def peers(head, block):
        return [v for other in range(SPLIT) if other != block for v in noc[plan.value_at[(head, other)]]]

    def qk_writer_args(group, which):
        dests = [noc[plan.value_at[(group * repeat + r, b)]] for r in range(repeat) for b in range(SPLIT)]
        rects = plan.rectangles[group]
        return [which, len(dests), *(v for xy in dests for v in xy), len(rects), *(v for rect in rects for v in rect)]

    kernels = []
    for role, cores, per_core in (
        (1, value_set, list(zip(value_cores, value_units))),
        (2, qk_set, [(core, (group, which)) for core, (_, group, which) in zip(qk_cores, plan.qk)]),
    ):
        lane_reader_addrs = [t.buffer_address() for t in histories[1:]]
        if role == 1:
            lane_reader_addrs += [t.buffer_address() for t in recurrents[1:]]
        kernels.append(
            fp.reader_kernel(
                READER_QK,
                cores,
                reader_cta,
                [(core, [*reader_addrs, *unit, *lane_reader_addrs]) for core, unit in per_core],
                defines=defines,
                named={**_geometry_named(), "role": role, "lanes": lanes, "early_q": int(early_q)},
            )
        )
        kernels.append(
            fp.writer_kernel(
                WRITER_QK,
                cores,
                writer_cta,
                [
                    (
                        core,
                        [*writer_addrs, *unit, *peers(*unit), *(t.buffer_address() for t in prefixes[1:])]
                        if role == 1
                        else [*writer_addrs, *qk_writer_args(*unit)],
                    )
                    for core, unit in per_core
                ],
                defines=defines,
                named={"value_heads": HEADS, "role": role, "lanes": lanes},
            )
        )
        kernels.append(
            fp.compute_kernel(
                COMPUTE,
                cores,
                [rows, vbt],
                [(core, [1, unit[1]]) for core, unit in per_core],
                defines=defines,
                named={"role": role, "tile_rows": lanes * rows, "lanes": lanes if role == 1 else 1},
                fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest=True,
                unpack_to_dest_fp32=QK_FP32_COPY_CBS,
            )
        )
    # every CB on every core: the q/k cores write into the value cores' CBs at their own CB addresses
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, every)
        for index, dtype, pages in cb_table(rows, vbt, lanes=lanes)
    ]
    cbs.append(fp.cb_descriptor(CB_SIGZ, FP32, fp.TILE_BYTES[FP32], vbt, every))
    if lanes > 1:  # lanes 1 .. B-1's history tiles of a conv group (a q/k core's head_tiles tiles)
        cbs.append(fp.cb_descriptor(CB_LANEHIST, BF16, fp.TILE_BYTES[BF16], (lanes - 1) * HT, every))
    cbs.append(
        ttnn.CBDescriptor(
            total_size=2 * HT * vbt * fp.TILE_BYTES[FP32],
            core_ranges=every,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEWC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    semaphores = [fp.semaphore_descriptor(sem, every) for sem in (0, QK_K_SEM, QK_Q_SEM)]
    io = [projected, *histories, *taps, constants, norm, *recurrents, *prefixes, out]
    meta = fp.program_meta(
        NAME, "verify_rows" if lanes == 1 else "verify_rows_qk_lanes", outputs=((out, 3), *((p, 1) for p in prefixes))
    )
    fp.run_program(io, fp.program_descriptor(kernels, cbs, semaphores=semaphores), meta=meta)
    return out


def run_pick(accepted, prefix, recurrent):
    """The commit under the fold: ``recurrent[...] = prefix[accepted]`` for the pass's fp32 ``[1,1,1,1]`` device accept
    count (``0 <= accepted < rows``; the kernel clamps), one data-movement program on 48 cores."""

    rows = int(prefix.shape[0])
    if tuple(accepted.shape) != (1, 1, 1, 1) or accepted.dtype != FP32:
        raise ValueError(f"{NAME} pick needs the fp32 [1, 1, 1, 1] accept count, got {accepted.shape} {accepted.dtype}")
    if tuple(prefix.shape) != (rows, HEADS, HEAD_DIM, HEAD_DIM) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} prefix states must be [rows, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {prefix.shape}"
        )
    if tuple(recurrent.shape) != (1, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(f"{NAME} state must be [1, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}")
    mesh = prefix.device()
    items = [(head, col) for head in range(HEADS) for col in range(HT)]
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    cta = [rows, *fp.accessor_args(accepted), *fp.accessor_args(prefix), *fp.accessor_args(recurrent)]
    addrs = [accepted.buffer_address(), prefix.buffer_address(), recurrent.buffer_address()]
    cbs = [
        fp.cb_descriptor(0, FP32, fp.TILE_BYTES[FP32], 1, cores),
        fp.cb_descriptor(1, FP32, fp.TILE_BYTES[FP32], HT, cores),
    ]
    kernel = fp.reader_kernel(
        PICK, cores, cta, [(w.core, [*addrs, w.count, *pairs(w)]) for w in work], named={"value_heads": HEADS}
    )
    meta = fp.program_meta(
        NAME,
        "commit_pick",
        outputs=((recurrent, 1),),  # the state slot written in place: head-sharded on dim 1, as allocated
    )
    fp.run_program([accepted, prefix, recurrent], fp.program_descriptor([kernel], cbs), meta=meta)
    return recurrent


MAX_COMMIT_LANES = 4


def _commit_lanes_problem(accepted, prefixes, recurrents, histories, qkvs) -> str | None:
    lanes = len(accepted)
    if not (lanes == len(prefixes) == len(recurrents) == len(histories) == len(qkvs)) or not 1 <= lanes <= MAX_COMMIT_LANES:
        return f"{NAME} lanes commit takes 1..{MAX_COMMIT_LANES} lanes' accepts, prefixes, states, histories, qkv"
    rows = int(prefixes[0].shape[0])
    if not 1 <= rows <= TILE:
        return f"{NAME} lanes commit: {rows} prefix slots"
    shapes = (
        (accepted, (1, 1, 1, 1), FP32, "accept count"),
        (prefixes, (rows, HEADS, HEAD_DIM, HEAD_DIM), FP32, "prefix states"),
        (recurrents, (1, HEADS, HEAD_DIM, HEAD_DIM), FP32, "state"),
        (histories, (1, 1, TILE, QKV_WIDTH), BF16, "history"),
        (qkvs, (1, 1, TILE, QKV_WIDTH), BF16, "qkv rows"),
    )
    for tensors, shape, dtype, label in shapes:
        for u, tensor in enumerate(tensors):
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                return f"{NAME} lanes commit: lane {u}'s {label} must be {list(shape)} {dtype}, got {tensor.shape} {tensor.dtype}"
            tiled = tensor.layout == ttnn.TILE_LAYOUT or tensors is accepted  # the accept count: one fp32 page
            if not tiled or fp.accessor_args(tensor) != fp.accessor_args(tensors[0]):
                return f"{NAME} lanes commit: lane {u}'s {label} differs from lane 0's layout"
    return None


def admits_commit_lanes(accepted, prefixes, recurrents, histories, qkvs) -> bool:
    """Whether :func:`run_commit_lanes` takes these lanes' tensors (shapes, dtypes, tile layout, lane 0's layouts)."""

    return _commit_lanes_problem(accepted, prefixes, recurrents, histories, qkvs) is None


def run_commit_lanes(accepted, prefixes, recurrents, histories, qkvs):
    """dg11: B lanes' commits under the fold in one data-movement program. Lane u (its own B=1 tensors) gets
    ``recurrents[u] = prefixes[u][accepted[u]]`` (``run_pick``) and ``histories[u]`` rows 0..2 = window rows
    ``accepted[u] + 1 ..`` of ``[histories[u] rows 0..2 | qkvs[u]]``, rows 3..31 zero (gdn.py's
    ``_advance_history_rows``: the concat and the exact 0/1 select matmul). ``accepted[u]`` is lane u's fp32
    ``[1, 1, 1, 1]`` device accept count. Every lane's tensors must share lane 0's layouts."""

    problem = _commit_lanes_problem(accepted, prefixes, recurrents, histories, qkvs)
    if problem is not None:
        raise ValueError(problem)
    lanes, rows = len(accepted), int(prefixes[0].shape[0])
    mesh = prefixes[0].device()
    qkv_tiles = QKV_WIDTH // TILE
    items = []
    for u in range(lanes):
        items += [(u << 24) | index for index in range(HEADS * HT)]  # pick items (head * 4 + col)
        items += [(1 << 31) | (u << 24) | col for col in range(qkv_tiles)]  # history items
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)
    cta = [rows]
    for tensor in (accepted[0], prefixes[0], recurrents[0], histories[0], qkvs[0]):
        cta.extend(fp.accessor_args(tensor))
    lane_args = []
    for u in range(lanes):
        lane_args += [t.buffer_address() for t in (accepted[u], prefixes[u], recurrents[u], histories[u], qkvs[u])]
    cbs = [
        fp.cb_descriptor(0, FP32, fp.TILE_BYTES[FP32], 1, cores),
        fp.cb_descriptor(1, FP32, fp.TILE_BYTES[FP32], 2 * HT, cores),
    ]
    kernel = fp.reader_kernel(
        COMMIT_LANES,
        cores,
        cta,
        [(w.core, [*lane_args, w.count, *items[w.start : w.start + w.count]]) for w in work],
        named={"value_heads": HEADS, "lanes": lanes},
    )
    meta = fp.program_meta(
        NAME,
        "commit_lanes",
        outputs=(*((r, 1) for r in recurrents), *((h, 3) for h in histories)),  # written in place
    )
    io = [*accepted, *prefixes, *qkvs, *recurrents, *histories]
    fp.run_program(io, fp.program_descriptor([kernel], cbs), meta=meta)


# ------------------------------------------------------------------------------------------ the lanes form


def lanes_admitted(lanes: int, rows: int) -> bool:
    """Whether ``lanes`` x ``rows`` fits the lanes form: 1..MAX_LANES lanes (fewer at TP2 / TP1: ``MAX_LANES_BY_TP``,
    one item per core) of 1..MAX_ROWS rows in one tile."""

    cap = MAX_LANES_BY_TP.get(gdn_step.GEOMETRY.tp, MAX_LANES)
    return 1 <= lanes <= cap and 1 <= rows <= MAX_ROWS and lanes * rows <= TILE


def lanes_prefix_shape(lanes: int, rows: int) -> tuple[int, int, int, int]:
    return (lanes * rows, HEADS, HEAD_DIM, HEAD_DIM)


def prefix_states_bytes(rows: int, layers: int = 1) -> int:
    """The prefix states' bytes per device for ``rows`` slots (the lanes form: rows = B * R) over ``layers`` GDN
    layers: rows x 12 x 16 tile pages of 4 KiB per layer (786,432 B per slot)."""

    return layers * rows * HEADS * STATE_TILES * fp.TILE_BYTES[FP32]


def _lane_items(lanes: int) -> list[tuple[int, int]]:
    return [(head, lane) for lane in range(lanes) for head in range(HEADS)]


def run_lanes(projected, history, taps, constants, norm, recurrent, prefix, out, *, lanes: int, rows: int):
    """The scan program's lanes form on explicit tensors (local shapes); one (value head, lane) item per core.

    ``projected`` [1,1,32,4160] bf16 TILE is lane-major (tile row u * rows + j = lane u's row j; every row finite);
    ``history`` [1,lanes,32,2560] bf16 (rows 0..2 of every lane valid, the rest finite); ``recurrent``
    [lanes,12,128,128] fp32 (read only); ``prefix`` [lanes*rows,12,128,128] fp32 (slot u*rows + j = lane u's state
    after j + 1 rows); ``out`` [1,1,32,1536] bf16 (rows >= lanes*rows exact zeros). Other arguments as ``run``."""

    lanes, rows = int(lanes), int(rows)
    if not lanes_admitted(lanes, rows):
        raise ValueError(
            f"{NAME} lanes form admits 1..{MAX_LANES} lanes x 1..{MAX_ROWS} rows within one tile, got {lanes} x {rows}"
        )
    if not fp.is_row_tile(projected) or fp.tile_width_of(projected) != PROJECTION_WIDTH:
        raise ValueError(f"{NAME} projection must be one row tile of width {PROJECTION_WIDTH}, got {projected.shape}")
    if tuple(recurrent.shape) != (lanes, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes state must be [{lanes}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}"
        )
    if tuple(prefix.shape) != lanes_prefix_shape(lanes, rows) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes prefix states must be {lanes_prefix_shape(lanes, rows)} fp32, got {prefix.shape} {prefix.dtype}"
        )
    if tuple(history.shape) != (1, lanes, TILE, QKV_WIDTH) or history.dtype != BF16:
        raise ValueError(f"{NAME} lanes history must be [1, {lanes}, {TILE}, {QKV_WIDTH}] bf16, got {history.shape}")
    if len(taps) != 4:
        raise ValueError(f"{NAME} takes four conv taps")
    mesh = projected.device()
    vbt = HT  # the whole head per core
    items = _lane_items(lanes)
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)
    if len(work) != len(items):
        raise RuntimeError(f"{NAME} lanes form places one item per core; {len(items)} items got {len(work)} cores")

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    reader_cta = [rows, vbt, lanes]
    for tensor in (projected, history, *taps, constants, norm, recurrent):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        history.buffer_address(),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
    ]
    writer_cta = [rows, vbt, lanes, *fp.accessor_args(prefix), *fp.accessor_args(out)]
    writer_addrs = [prefix.buffer_address(), out.buffer_address()]
    defines = [("INP_FLOAT32", "1")]
    cbs = [
        fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores)
        for index, dtype, pages in cb_table(rows, vbt)
    ]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=2 * HT * vbt * fp.TILE_BYTES[FP32],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEWC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    reader = fp.reader_kernel(
        READER_LANES,
        cores,
        reader_cta,
        [(w.core, [*reader_addrs, w.count, *pairs(w)]) for w in work],
        defines=defines,
        named=_geometry_named(),
    )
    writer = fp.writer_kernel(
        WRITER_LANES,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *pairs(w)]) for w in work],
        defines=defines,
        named={"value_heads": HEADS},
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [rows, vbt],
        [(w.core, [w.count]) for w in work],
        defines=defines,
        named={"role": 0, "tile_rows": lanes * rows, "lanes": 1},
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, history, *taps, constants, norm, recurrent, prefix, out]
    meta = fp.program_meta(
        NAME,
        "verify_rows_lanes",
        outputs=((out, 3), (prefix, 1)),
    )
    descriptor = fp.program_descriptor([reader, writer, compute], cbs)
    fp.run_program(io, descriptor, meta=meta)
    return out


def run_pick_lanes(counts, prefix, recurrent, *, lanes: int, rows: int):
    """The lanes commit: ``recurrent[u] = prefix[u * rows + c_u - 1]`` for every lane with ``c_u >= 1``.

    ``c_u == 0`` keeps the lane's state. ``counts`` is the pass's fp32 TILE ``[1, lanes, 1, 1]`` committed-rows tensor,
    read on device (the kernel clamps to ``rows``)."""

    lanes, rows = int(lanes), int(rows)
    if not lanes_admitted(lanes, rows):
        raise ValueError(
            f"{NAME} lanes pick admits 1..{MAX_LANES} lanes x 1..{MAX_ROWS} rows within one tile, got {lanes} x {rows}"
        )
    if tuple(counts.shape) != (1, lanes, 1, 1) or counts.dtype != FP32 or counts.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"{NAME} lanes pick needs the fp32 TILE [1, {lanes}, 1, 1] committed counts, got {counts.shape} {counts.dtype}"
        )
    if tuple(prefix.shape) != lanes_prefix_shape(lanes, rows) or prefix.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes prefix states must be {lanes_prefix_shape(lanes, rows)} fp32, got {prefix.shape}"
        )
    if tuple(recurrent.shape) != (lanes, HEADS, HEAD_DIM, HEAD_DIM) or recurrent.dtype != FP32:
        raise ValueError(
            f"{NAME} lanes state must be [{lanes}, {HEADS}, {HEAD_DIM}, {HEAD_DIM}] fp32, got {recurrent.shape}"
        )
    mesh = prefix.device()
    items = [(lane, head, col) for lane in range(lanes) for head in range(HEADS) for col in range(HT)]
    work = fp.split_work(len(items), mesh)
    cores = fp.core_rectangle(work, mesh)

    def triples(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    cta = [rows, lanes, *fp.accessor_args(counts), *fp.accessor_args(prefix), *fp.accessor_args(recurrent)]
    addrs = [counts.buffer_address(), prefix.buffer_address(), recurrent.buffer_address()]
    cbs = [
        fp.cb_descriptor(0, FP32, fp.TILE_BYTES[FP32], lanes, cores),
        fp.cb_descriptor(1, FP32, fp.TILE_BYTES[FP32], HT, cores),
    ]
    kernel = fp.reader_kernel(
        PICK_LANES, cores, cta, [(w.core, [*addrs, w.count, *triples(w)]) for w in work], named={"value_heads": HEADS}
    )
    meta = fp.program_meta(
        NAME,
        "commit_pick_lanes",
        outputs=((recurrent, 1),),
    )
    fp.run_program([counts, prefix, recurrent], fp.program_descriptor([kernel], cbs), meta=meta)
    return recurrent


# ------------------------------------------------------------------------------- the per-layer buffers (the rows state)


class Buffers:
    """The fold's per-layer tensors, allocated with the rows state and freed with it.

    ``constants`` are gdn_step's dt_bias / neg_exp_A tiles from the layer's own cache, not owned here."""

    __slots__ = ("prefix", "constants", "gated_memory_config")

    def __init__(self, *, prefix, constants, gated_memory_config):
        self.prefix, self.constants, self.gated_memory_config = prefix, constants, gated_memory_config

    @property
    def rows(self) -> int:
        return int(self.prefix.shape[0])

    def deallocate(self) -> None:
        _release(self.prefix)


# The widths the fold's kernels are written for (their head geometry is named compile-time args); where the fold serves
# is the registry's TP_ADMITTED.
KERNEL_TP = (1, 2, 4)


def geometry_admitted() -> bool:
    """Whether the process's mesh is a width the fold's kernels are written for (``KERNEL_TP``) on ``gdn_step``'s
    geometry."""

    return gdn_step.geometry_admitted(kernel_tp=KERNEL_TP)


def qualifies(rows_state) -> bool:
    """Whether a rows state is the fold's form: the 32-row verify tile with its own body, up to MAX_ROWS real rows,
    device tensors, on the program's head geometry (the process width's). Shapes only."""

    if not geometry_admitted():
        return False
    constants = getattr(rows_state, "constants", None)
    if constants is None or not getattr(rows_state, "owns_body", True):
        return False
    if not callable(getattr(getattr(rows_state, "v", None), "buffer_address", None)):
        return False
    return getattr(constants, "tile_rows", 0) == TILE and 1 <= getattr(constants, "rows", 0) <= MAX_ROWS


def attach(gdn, rows_state, environ=None) -> Buffers | None:
    """Allocate the fold's buffers onto a new rows state; None when the fold is off or the state does not qualify.

    Called from ``allocate_rows_state`` before the wrap's ``attach``, so the form is fixed before the warm pass and the
    commit sees the same form as the forward pass."""

    environ = os.environ if environ is None else environ
    if not enabled(NAME, environ) or not qualifies(rows_state):
        return None
    mesh = gdn.mesh_device
    prefix = fp.allocate((rows_state.constants.rows, HEADS, HEAD_DIM, HEAD_DIM), FP32, ttnn.TILE_LAYOUT, mesh)
    fp.stamp_topology(prefix, rows_state.v, shard_dim=1)
    buffers = Buffers(
        prefix=prefix, constants=gdn_step._constants(gdn), gated_memory_config=gdn.out_proj_act_memory_config
    )
    rows_state.scan_buffers = buffers
    return buffers


def buffers_of(rows_state) -> Buffers | None:
    """The fold's buffers of a rows state, or None when it runs the wrap or the chain."""

    return getattr(rows_state, "scan_buffers", None)


def admitted_buffers(rows_state, state) -> Buffers | None:
    """The fold's buffers when the fold serves this (single-stream) rows state and GDN state: the forward body's
    admission (``admits``) on the same pair, else None. ``commit_rows`` / ``commit_rows_full`` select the pick here,
    so the commit takes the branch the forward pass took: buffers alone (attached, never written) never select it."""

    if is_lane_rows_state(rows_state) or not admits(None, None, rows_state, state):
        return None
    return buffers_of(rows_state)


class LaneBuffers:
    """The lanes form's per-layer tensors, allocated with the lane rows state and freed with it.

    ``prefix`` is ``[B * R, 12, 128, 128]`` fp32; ``constants`` are shared with the decode step, not owned here."""

    __slots__ = ("prefix", "constants", "gated_memory_config", "lanes", "rows")

    def __init__(self, *, prefix, constants, gated_memory_config, lanes: int, rows: int):
        self.prefix, self.constants, self.gated_memory_config = prefix, constants, gated_memory_config
        self.lanes, self.rows = int(lanes), int(rows)

    def deallocate(self) -> None:
        _release(self.prefix)


def qualifies_lanes(rows_state) -> bool:
    """Whether a lane rows state is the lanes fold's form: the 32-row lane-major verify tile within the admission,
    device tensors, on a head geometry the lanes step admits (``gdn_step.lanes_admitted``) within the per-TP lane cap
    (``lanes_admitted``). Shapes only."""

    if not (geometry_admitted() and gdn_step.lanes_admitted()):
        return False
    constants = getattr(rows_state, "constants", None)
    lane_constants = getattr(rows_state, "lane_constants", None)
    if constants is None or lane_constants is None:
        return False
    if not callable(getattr(getattr(rows_state, "v", None), "buffer_address", None)):
        return False
    lanes, rows = getattr(rows_state, "lanes", 0), getattr(constants, "rows", 0)
    if getattr(lane_constants, "lanes", None) != lanes or getattr(lane_constants, "rows", None) != rows:
        return False
    return getattr(constants, "tile_rows", 0) == TILE and lanes_admitted(lanes, rows)


def attach_lanes(gdn, rows_state, environ=None) -> LaneBuffers | None:
    """Allocate the lanes form's buffers onto a new lane rows state; None when the fold is off or the state does not
    qualify. Called from ``allocate_lane_rows_state``, so the form is fixed before the warm pass and the capture."""

    environ = os.environ if environ is None else environ
    if not enabled(NAME, environ) or not qualifies_lanes(rows_state):
        return None
    mesh = gdn.mesh_device
    lanes, rows = rows_state.lanes, rows_state.constants.rows
    prefix = fp.allocate(lanes_prefix_shape(lanes, rows), FP32, ttnn.TILE_LAYOUT, mesh)
    fp.stamp_topology(prefix, rows_state.v, shard_dim=1)
    buffers = LaneBuffers(
        prefix=prefix,
        constants=gdn_step._constants(gdn),
        gated_memory_config=gdn.out_proj_act_memory_config,
        lanes=lanes,
        rows=rows,
    )
    rows_state.scan_buffers = buffers
    return buffers


def lane_buffers_of(rows_state) -> LaneBuffers | None:
    """The lanes form's buffers of a lane rows state, or None when it runs the chain."""

    buffers = getattr(rows_state, "scan_buffers", None)
    return buffers if isinstance(buffers, LaneBuffers) else None


def admitted_lane_buffers(rows_state, state) -> LaneBuffers | None:
    """The lanes form's buffers when it serves this lane rows state and lane state (``admits_lanes``), else None;
    ``commit_rows_lanes`` selects the pick here."""

    if not admits_lanes(rows_state, state):
        return None
    return lane_buffers_of(rows_state)


# ---------------------------------------------------------------------------------------------- the bodies


def rows_body_scan(gdn, full_hidden, rows_state, state, *, full_tile: bool = False):
    """The folded body: projection linear and S2I, qkv landing, the scan program, then the out-projection.

    Returns ``(output, None)``: the state after all rows is prefix slot ``rows - 1``. A lane rows state with lanes
    buffers runs ``rows_body_scan_lanes``."""

    if lane_buffers_of(rows_state) is not None:
        return rows_body_scan_lanes(gdn, full_hidden, rows_state, state)
    buffers = buffers_of(rows_state)
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    gdn._land_rows_qkv(projected, rows_state)
    gated = fp.allocate((1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, buffers.gated_memory_config)
    run(
        projected,
        rows_state.history,
        gdn.weights.conv_taps,
        buffers.constants,
        gdn.weights.norm,
        state.recurrent,
        buffers.prefix,
        gated,
    )
    _release(projected)
    # the gated tile and the prefix states carry their placements from the launch (the program meta's outputs)
    output = gdn._out_proj_tile(gated, full_hidden)  # consumes the gated tile
    _release(full_hidden)
    return gdn._rows_output_tile(output, rows_state, full_tile=full_tile), None


SHARED_ENV = "QWEN38_GDN_ROWS_SHARED"


def shared_from_env(environ=None) -> bool:
    """``QWEN38_GDN_ROWS_SHARED=0`` keeps the B=2 batch's per-lane GDN rows bodies (a gather, an in-projection, an
    out-projection and a reduce-scatter per lane); default on (G2: one of each over the lane-major tile)."""

    value = (os.environ if environ is None else environ).get(SHARED_ENV, "1")
    if value in ("0", "1"):
        return value == "1"
    raise ValueError(f"{SHARED_ENV} must be 0 or 1, got {value!r}")


def admits_shared(lanes) -> bool:
    """Whether every lane's ``(state, rows_state)`` runs the fold on the 32-row verify tile with one row count: the
    shared body's contract (each lane's scan as its B=1 forward pass would run it)."""

    if not lanes:
        return False
    rows = None
    for state, rows_state in lanes:
        if admitted_buffers(rows_state, state) is None:
            return False
        if rows is None:
            rows = rows_state.constants.rows
        elif rows_state.constants.rows != rows:
            return False
    return True


LANES_BATCH_ENV = "QWEN38_GDN_LANES_BATCH"


def lanes_batch_from_env(environ=None) -> bool:
    """``QWEN38_GDN_LANES_BATCH=0`` turns dg11 off: the q/k lanes launch's reader pushes the q rows after every
    lane's gate fills (G4's order) and the batch commit runs each lane's pick and history select (B=1's ops);
    default on. B=1 passes are the same programs either way."""

    value = (os.environ if environ is None else environ).get(LANES_BATCH_ENV, "1")
    if value in ("0", "1"):
        return value == "1"
    raise ValueError(f"{LANES_BATCH_ENV} must be 0 or 1, got {value!r}")


LANES_QK_ENV = "QWEN38_GDN_ROWS_LANES_QK"


def lanes_qk_from_env(environ=None) -> bool:
    """``QWEN38_GDN_ROWS_LANES_QK=0`` keeps G2's per-lane scans in the shared body (each lane's rows extracted, the
    gated tiles merged); default on (G4: one q/k lanes launch on the lane-major projection)."""

    value = (os.environ if environ is None else environ).get(LANES_QK_ENV, "1")
    if value in ("0", "1"):
        return value == "1"
    raise ValueError(f"{LANES_QK_ENV} must be 0 or 1, got {value!r}")


def shared_qk_plan(mesh, lanes: int, rows: int):
    """The q/k-core placement when the shared body runs the lanes in one q/k launch (G4): the q/k form serves (TP2,
    the column-block split, the placement fits), the lanes fit one tile and ``QWEN38_GDN_ROWS_LANES_QK`` is on."""

    if not lanes_qk_from_env() or not qk_from_env() or gdn_step.GEOMETRY.tp != 2:
        return None
    if not 2 <= lanes <= MAX_QK_LANES or lanes * rows > TILE or default_split(mesh) != SPLIT:
        return None
    return qk_plan(mesh)


def _rows_body_scan_shared_qk(gdn, full_hidden, projected, lanes, plan, *, extract):
    """G4's shared body after the projection: each lane's q|k|v rows into its own ``rows_state.qkv`` (the commit's FIR
    history reads them: the exact extract on the q|k|v columns), one q/k lanes launch on the lane-major projection
    into the out-projection's activation shard, then the out-projection and its reduce-scatter."""

    first = lanes[0][1]
    tile_rows = first.constants.tile_rows
    qkv = ttnn.slice(projected, (0, 0, 0, 0), (1, 1, tile_rows, QKV_WIDTH), memory_config=ttnn.L1_MEMORY_CONFIG)
    qkv.update_tensor_topology(projected.tensor_topology())
    for u, (_, rows_state) in enumerate(lanes):
        extract(qkv, u, output_tensor=rows_state.qkv)
    _release(qkv)
    gated = fp.allocate(
        (1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, first.scan_buffers.gated_memory_config
    )
    run_qk_lanes(
        projected,
        [rows_state.history for _, rows_state in lanes],
        gdn.weights.conv_taps,
        first.scan_buffers.constants,
        gdn.weights.norm,
        [state.recurrent for state, _ in lanes],
        [buffers_of(rows_state).prefix for _, rows_state in lanes],
        gated,
        plan,
    )
    _release(projected)
    output = gdn._out_proj_tile(gated, full_hidden)  # consumes the gated tile
    _release(full_hidden)
    return output


def rows_body_scan_shared(gdn, full_hidden, lanes, *, extract, merge):
    """The B lanes' folded bodies around one projection and one out-projection (G2).

    ``full_hidden`` is the gathered lane-major ``[1,1,32,H]`` tile (row ``u*R + j`` = lane u's row j, the rest zero);
    ``lanes`` the lanes' ``(state, rows_state)``. The projection runs once on that tile; ``extract(projected, u)``
    moves lane u's rows to rows ``0 .. R-1`` of a tile of their own (an exact 0/1 selection), which is the B=1
    projection of the lane's rows bitwise (the decode matmul is row-independent and both tiles run the same 32-row
    program). Each lane lands its q|k|v and runs its own scan into its own gated tile (rows past R exact zeros, as
    in the B=1 pass); ``merge(tiles)`` stacks the lanes' rows back lane-major and the out-projection and its
    reduce-scatter run once. Returns the lane-major ``[1,1,32,640]`` output tile (consumes ``full_hidden``)."""

    first = lanes[0][1]
    projected = gdn._project_rows_linear(full_hidden, first)
    plan = shared_qk_plan(projected.device(), len(lanes), first.constants.rows)
    if plan is not None:
        return _rows_body_scan_shared_qk(gdn, full_hidden, projected, lanes, plan, extract=extract)
    gated_tiles = []
    try:
        for u, (state, rows_state) in enumerate(lanes):
            buffers = buffers_of(rows_state)
            own = extract(projected, u)
            gdn._land_rows_qkv(own, rows_state)
            gated = fp.allocate((1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, ttnn.L1_MEMORY_CONFIG)
            gated_tiles.append(gated)
            run(
                own,
                rows_state.history,
                gdn.weights.conv_taps,
                buffers.constants,
                gdn.weights.norm,
                state.recurrent,
                buffers.prefix,
                gated,
            )
            _release(own)
        _release(projected)
        projected = None
        merged = merge(gated_tiles)
    finally:
        _release(projected, *gated_tiles)
    sharded = ttnn.to_memory_config(merged, first.scan_buffers.gated_memory_config)
    sharded.update_tensor_topology(merged.tensor_topology())
    _release(merged)
    output = gdn._out_proj_tile(sharded, full_hidden)  # consumes the gated tile
    _release(full_hidden)
    return output


def rows_body_fallback(gdn, full_hidden, rows_state, state, *, full_tile: bool = False):
    """Where the fold does not serve: the layer's wrap-or-chain body, or the lanes chain on a lane rows state."""

    if is_lane_rows_state(rows_state):
        return gdn._rows_body_lanes_chain(full_hidden, rows_state, state)
    return gdn._rows_body_wrap()(gdn, full_hidden, rows_state, state, full_tile=full_tile)


def is_lane_rows_state(rows_state) -> bool:
    """Whether ``rows_state`` is the lane rows form: it carries a lane count and the lane constants."""

    return getattr(rows_state, "lane_constants", None) is not None and getattr(rows_state, "lanes", None) is not None


def admits(gdn, full_hidden, rows_state, state, *, full_tile: bool = False) -> bool:
    """The fold's input contract: the rows state carries the fold's buffers and the state is the single-lane fp32
    recurrent tensor; a lane rows state uses ``admits_lanes``. Shapes only."""

    if is_lane_rows_state(rows_state):
        return admits_lanes(rows_state, state)
    if buffers_of(rows_state) is None or not qualifies(rows_state):
        return False
    recurrent = getattr(state, "recurrent", None)
    if recurrent is None:
        return False
    try:
        return tuple(recurrent.shape) == (1, HEADS, HEAD_DIM, HEAD_DIM) and recurrent.dtype == FP32
    except (AttributeError, TypeError):
        return False


def commit(gdn, rows_state, buffers, state, selectors) -> None:
    """The commit under the fold: prefix slot ``accepted`` into ``state.recurrent`` by the pick program.  The accept
    count is the pass's device scalar the selectors were built from."""

    accepted = getattr(selectors, "accepted", None)
    if accepted is None:
        raise RuntimeError(
            f"the {NAME} commit needs the pass's accept count on its selectors (build_rows_selectors sets it)"
        )
    run_pick(accepted, buffers.prefix, state.recurrent)


def commit_all_rows(buffers, state) -> None:
    """Every row committed (``commit_rows_full`` under the fold): prefix slot ``rows - 1`` into ``state.recurrent``."""

    rows = buffers.rows
    landed = ttnn.slice(
        buffers.prefix, (rows - 1, 0, 0, 0), (rows, HEADS, HEAD_DIM, HEAD_DIM), output_tensor=state.recurrent
    )
    if landed is not None and landed.buffer_address() != state.recurrent.buffer_address():
        raise RuntimeError(f"{NAME} committed-state slice did not land in the recurrent state")


def admits_lanes(rows_state, state) -> bool:
    """The lanes form's input contract: the lane rows state carries the lanes buffers and the state is the
    ``[B, 12, 128, 128]`` fp32 lane recurrent tensor."""

    buffers = lane_buffers_of(rows_state)
    if buffers is None or not qualifies_lanes(rows_state):
        return False
    recurrent = getattr(state, "recurrent", None)
    if recurrent is None:
        return False
    try:
        return tuple(recurrent.shape) == (buffers.lanes, HEADS, HEAD_DIM, HEAD_DIM) and recurrent.dtype == FP32
    except (AttributeError, TypeError):
        return False


def rows_body_scan_lanes(gdn, full_hidden, rows_state, state):
    """The folded lane body: projection linear and S2I, q|k|v landing and per-lane expand, the lanes scan program, then
    the out-projection. Returns ``(output, None)``: lane u's final state is prefix slot ``u * R + R - 1``.

    The state must be the lane state the buffers were attached for; anything else raises (a wiring error)."""

    buffers = lane_buffers_of(rows_state)
    if buffers is None or not admits_lanes(rows_state, state):
        raise RuntimeError(
            f"{NAME} lanes body called on a state outside its contract (lanes {getattr(rows_state, 'lanes', None)})"
        )
    projected = gdn._project_rows_linear(full_hidden, rows_state)
    gdn._land_rows_qkv(projected, rows_state)
    gdn._select_rows(
        rows_state.lane_constants.expand_select,
        rows_state.qkv,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        label="GDN lane rows expand",
        output_tensor=rows_state.qkv_lanes,
    )
    gated = fp.allocate((1, 1, TILE, VALUE_WIDTH), BF16, ttnn.TILE_LAYOUT, gdn.mesh_device, buffers.gated_memory_config)
    run_lanes(
        projected,
        rows_state.history,
        gdn.weights.conv_taps,
        buffers.constants,
        gdn.weights.norm,
        state.recurrent,
        buffers.prefix,
        gated,
        lanes=buffers.lanes,
        rows=buffers.rows,
    )
    _release(projected)
    output = gdn._out_proj_tile(gated, full_hidden)  # consumes the gated tile
    _release(full_hidden)
    return output, None


def commit_lanes(gdn, rows_state, buffers, state, selectors) -> None:
    """The lanes commit under the fold: lane u's prefix slot ``u * R + c_u - 1`` into ``state.recurrent[u]``.

    ``c_u == 0`` keeps the lane's state; the counts come from ``build_rows_selectors_lanes``."""

    counts = getattr(selectors, "committed_counts", None)
    if counts is None:
        raise RuntimeError(
            f"the {NAME} lanes commit needs the per-lane committed counts on its selectors "
            "(build_rows_selectors_lanes sets committed_counts)"
        )
    run_pick_lanes(counts, buffers.prefix, state.recurrent, lanes=buffers.lanes, rows=buffers.rows)


# ---------------------------------------------------------------------------------------------- the reference


def reference_rows(projected, history, taps, dt_bias, neg_exp_A, norm, state, rows: int):
    """The program in torch: ``rows`` sequential ``gdn_step.reference_step`` calls with the FIR ring emulated from the
    history rows.  ``projected`` [32, 4160] bf16 (rows >= ``rows`` unused),
    ``history`` [32, 2560] bf16 (rows 0..2), ``taps`` 4 x [2560] bf16, ``dt_bias`` / ``neg_exp_A`` [12] fp32, ``norm``
    [128] bf16, ``state`` [12, 128, 128] fp32.  Returns (prefix [rows, 12, 128, 128] fp32: slot a = the state after
    a + 1 rows; gated [rows, 1536] bf16)."""

    window = torch.cat([history[:HISTORY_ROWS], projected[:, :QKV_WIDTH]], dim=0)  # rows before row 0, then the rows
    current = state.unsqueeze(0)
    states, gated_rows = [], []
    for row in range(rows):
        older = [window[row + i : row + i + 1] for i in range(HISTORY_ROWS)]
        current, gated, *_ = gdn_step.reference_step(
            projected[row : row + 1], older, taps, dt_bias, neg_exp_A, norm, current
        )
        states.append(current[0])
        gated_rows.append(gated[0])
    return torch.stack(states), torch.stack(gated_rows)


def reference_rows_lanes(projected, history, taps, dt_bias, neg_exp_A, norm, state, lanes: int, rows: int):
    """The lanes form's claim in torch: per lane, ``reference_rows`` on that lane's rows (tile rows u*rows .. u*rows +
    rows - 1 of the lane-major ``projected`` [32, 4160]), its history ``history[u]`` [32, 2560] (rows 0..2) and its
    state ``state[u]`` [12, 128, 128].  Returns (prefix [lanes*rows, 12, 128, 128] fp32: slot u*rows + j = lane u
    after j + 1 rows; gated [lanes*rows, 1536] bf16)."""

    states, gated_rows = [], []
    for lane in range(lanes):
        lane_tile = torch.zeros_like(projected)
        lane_tile[:rows] = projected[lane * rows : (lane + 1) * rows]
        prefix, gated = reference_rows(lane_tile, history[lane], taps, dt_bias, neg_exp_A, norm, state[lane], rows)
        states.append(prefix)
        gated_rows.append(gated)
    return torch.cat(states), torch.cat(gated_rows)


register(
    FusedKernel(
        name=NAME,
        replaces="the GDN verify-rows body between the projection's sharded-to-interleaved and the out-projection "
        "matmul (the wrap's gdn_pre_rows, the public chunk_gated_delta_rule, post_cast and post_norm, or the composed "
        "chain) as one serial-recurrence program with every prefix state, and the commit's masked recurrence re-run "
        "as one prefix-state pick",
        tolerance=COMPONENT,
        fused=rows_body_scan,
        composed=rows_body_fallback,
        admits=admits,
        # COMPONENT against the wrap's chunk form; component_proof records the gate run against the CPU oracle.
        component_proof="per-row state and gated output against the CPU oracle; bitwise the fused step run row by row",
        gate=None,
    )
)
