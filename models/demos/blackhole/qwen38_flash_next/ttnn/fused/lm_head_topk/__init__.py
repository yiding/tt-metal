# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``lm_head_topk`` (HT3): the LM head's column-chunk linears in one program, the served multi-core DRAM-sharded
pipeline's arithmetic (tt-metal's ``reader_dram_sharded_multicore.cpp`` / ``bmm_dram_sharded_multicore.cpp``: one tile
row, one K group, fp32 Dest, two weight streams, rotated K blocks), every output tile bit for bit the chunk linear's.

Each of the 48 (worker, pass) items keeps a running per-row maximum (greedy) or top 32 (sampled) of its output tiles
on the data-movement RISC that consumes them, between its weight issues; the merges then read 48 short results per
row instead of the logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "lm_head_topk"
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("stream", "compute")}
TILE = fp.TILE
DEPTH = 3  # weight blocks in flight per stream (the served op's Blackhole depth)
X_LOOKAHEAD = 6
DST_TILES = 8
PASSES = 2
OUT_SLOTS = 3  # out CB slots per pass (chunks of output buffering)
CB_X, CB_W0, CB_W1, CB_OUT0, CB_OUT1, CB_STAGE0, CB_STAGE1 = 0, 1, 2, 3, 4, 5, 6
MODE_TILES, MODE_PAIRS, MODE_LISTS = 0, 1, 2  # the stream kernel's OUT_MODE
CANDIDATES = 32
MAX_ROWS = 4  # stage 1: the one-row and batch heads (rows 1..4)
# a RISC's result staging: the lists (256 bytes a row), then the pairs (16 bytes a row)
STAGE_BYTES = -(-(8 * CANDIDATES * MAX_ROWS + 16 * MAX_ROWS) // 64) * 64
DRAM_ALIGNMENT = 64
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}


def bank_adjacent_workers(mesh, cores_per_bank: int, num_banks: int) -> list[list[tuple[int, int]]]:
    """tt-metal's ``dram_sharded_helpers::get_dram_bank_adjacent_workers`` (NOC_0): per round, per bank, the closest
    free worker to the bank's optimal reader by (manhattan distance, |dy|), the first in row-major order on ties."""

    anchors = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0, ttnn.MeshCoordinate(0, 0))
    anchors = (
        [(int(anchors[b].x), int(anchors[b].y)) for b in sorted(anchors)]
        if isinstance(anchors, dict)
        else [(int(a.x), int(a.y)) for a in anchors]
    )
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    taken: set[tuple[int, int]] = set()
    cores: list[list[tuple[int, int]]] = [[] for _ in range(num_banks)]
    for _ in range(cores_per_bank):
        for bank in range(num_banks):
            ax, ay = anchors[bank]
            best, best_key = None, None
            for y in range(gy):
                for x in range(gx):
                    if (x, y) in taken:
                        continue
                    key = (abs(x - ax) + abs(y - ay), abs(y - ay))
                    if best_key is None or key < best_key:
                        best_key, best = key, (x, y)
            taken.add(best)
            cores[bank].append(best)
    return cores


@dataclass(frozen=True)
class HeadGeometry:
    kt: int  # K tiles
    kb: int  # K tiles per streamed block (the chunk linears' in0_block_w)
    cn: int  # workers per bank
    banks: int
    nbt: tuple[int, ...]  # per chunk: the bank shard width (tiles)
    nt: tuple[int, ...]  # per chunk: the chunk width (tiles)
    toff: tuple[int, ...]  # per chunk: its first column tile in the concatenated row
    ncpmax: int
    w_tile_bytes: int
    w_dtype: object

    @property
    def nblk(self) -> int:
        return math.ceil(self.kt / self.kb)


def head_geometry(weights, program_configs) -> HeadGeometry:
    kbs = {int(pc.in0_block_w) for pc in program_configs}
    workers = {int(pc.num_workers_per_dram_bank) for pc in program_configs}
    if len(kbs) != 1 or len(workers) != 1 or not all(bool(pc.use_multicore_pipeline) for pc in program_configs):
        raise ValueError("lm_head_topk needs one K block and the multi-core pipeline on every chunk")
    nbt, nt, toff, offset = [], [], [], 0
    kt = None
    for weight in weights:
        spec = weight.memory_config().shard_spec
        k, width = int(weight.shape[2]), int(weight.shape[3])
        if kt is None:
            kt = k // TILE
        if k // TILE != kt or spec.shape[0] != k:
            raise ValueError("lm_head_topk: every chunk's bank shard holds the whole K")
        nbt.append(int(spec.shape[1]) // TILE)
        nt.append(width // TILE)
        toff.append(offset)
        offset += width // TILE
    (kb,) = kbs
    (cn,) = workers
    banks = 8
    ncmax = max(math.ceil(n / cn) for n in nbt)
    passes = {math.ceil(math.ceil(n / cn) / DST_TILES) for n in nbt}
    if passes != {PASSES} or min(n // cn for n in nbt) < PASSES:
        raise ValueError(f"lm_head_topk runs two column passes per chunk, the chunks need {passes}")
    if any(w > banks * n for w, n in zip(nt, nbt)):
        raise ValueError("lm_head_topk: a chunk is wider than its bank shards")
    dtype = weights[0].dtype
    if any(w.dtype != dtype for w in weights):
        raise ValueError("lm_head_topk: the chunks differ in dtype")
    ncpmax = math.ceil(ncmax / PASSES)
    w_tile = math.ceil(_TILE_BYTES[dtype] / DRAM_ALIGNMENT) * DRAM_ALIGNMENT
    return HeadGeometry(kt, kb, cn, banks, tuple(nbt), tuple(nt), tuple(toff), ncpmax, w_tile, dtype)


def _join(values) -> str:
    return ",".join(str(int(v)) for v in values)


def items(geometry: HeadGeometry) -> int:
    """(work item, pass) pairs: one running top-k per data-movement RISC of each worker."""

    return geometry.banks * geometry.cn * PASSES


def build(x, weights, out, geometry: HeadGeometry, fidelity, mesh, *, mode: int, rows: int, pairs=None):
    """The head program on activation ``x`` (the chunk linears' L1 width-sharded input), ``rows`` live rows:
    ``mode`` MODE_TILES writes the logits into ``out`` (DRAM interleaved bf16 TILE [1, 1, rows, sum widths]: the
    bitwise check of the matmul); MODE_PAIRS each item's per-row (value, local id) maximum into ``out`` (fp32 ROW_MAJOR
    pairs rows [1, 1, rows, 4 * items], merge.cpp's input); MODE_LISTS each item's per-row top 32 into ``out`` (fp32
    ROW_MAJOR [1, 1, rows * items, 64], page r * items + item, rows_merge.cpp's input) and their entry 0 into
    ``pairs`` (MODE_PAIRS' form)."""

    g = geometry
    if not 1 <= rows <= (TILE if mode == MODE_TILES else MAX_ROWS):
        raise ValueError(f"lm_head_topk takes 1..{MAX_ROWS} rows, got {rows}")
    cores = bank_adjacent_workers(mesh, g.cn, g.banks)
    work = [(cores[bank][cn], bank * g.cn + cn) for bank in range(g.banks) for cn in range(g.cn)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c, _ in work])
    xspec = x.memory_config().shard_spec
    x_cores = ttnn.corerange_to_cores(xspec.grid, None, True)
    xc = []
    for c in x_cores:
        v = mesh.worker_core_from_logical_core(c)
        xc.append((int(v.y) << 16) | int(v.x))
    sw = int(xspec.shape[1]) // TILE
    common = {
        "KT": g.kt,
        "KB": g.kb,
        "CN": g.cn,
        "NGRP": g.banks * g.cn,
        "CHUNKS": len(weights),
        "NCPMAX": g.ncpmax,
    }
    defines = [("LMH_NBT", _join(g.nbt)), ("LMH_NT", _join(g.nt)), ("LMH_TOFF", _join(g.toff))]
    if (pairs is not None) != (mode == MODE_LISTS):
        raise ValueError("the lists form also writes the pairs; the other forms do not")
    ct = fp.accessor_args(weights[0]) + fp.accessor_args(out) + (fp.accessor_args(pairs) if pairs is not None else [])
    pairs_addr = pairs.buffer_address() if pairs is not None else 0
    kernels = []
    for par in (0, 1):
        named = dict(
            common,
            D=DEPTH,
            WT=g.w_tile_bytes,
            PAR=par,
            XT=2048,
            SW=sw,
            XL=X_LOOKAHEAD,
            OT=2048,
            ROWS=rows,
            ITEMS=items(g),
            cb_x=CB_X,
            cb_w=CB_W1 if par else CB_W0,
            cb_out=CB_OUT1 if par else CB_OUT0,
            cb_stage=CB_STAGE1 if par else CB_STAGE0,
        )
        rt = [
            (
                ttnn.CoreCoord(*c),
                [wi, x.buffer_address(), out.buffer_address(), pairs_addr, *[w.buffer_address() for w in weights]],
            )
            for c, wi in work
        ]
        config = ttnn.DataMovementConfigDescriptor()
        config.processor = ttnn.DataMovementProcessor.RISCV_0 if par else ttnn.DataMovementProcessor.RISCV_1
        config.noc = ttnn.NOC.NOC_1 if par else ttnn.NOC.NOC_0
        kernels.append(
            fp._kernel(
                KERNELS["stream"],
                core_set,
                ct,
                rt,
                defines + [("PAR_IS_1", str(par)), ("LMH_XC", _join(xc)), ("OUT_MODE", str(mode))],
                config,
                named,
            )
        )
    kernels.append(
        fp.compute_kernel(
            KERNELS["compute"],
            core_set,
            [],
            [(ttnn.CoreCoord(*c), [wi]) for c, wi in work],
            defines=[("LMH_NBT", _join(g.nbt))],
            named=dict(common, cb_x=CB_X, cb_w0=CB_W0, cb_w1=CB_W1, cb_out0=CB_OUT0, cb_out1=CB_OUT1),
            fidelity=fidelity,
            fp32_dest=True,
            dst_full_sync=True,
        )
    )
    bts = g.kb * g.ncpmax
    cbs = [
        fp.cb_descriptor(CB_X, ttnn.bfloat16, 2048, g.nblk * g.kb, core_set),
        fp.cb_descriptor(CB_W0, g.w_dtype, g.w_tile_bytes, DEPTH * bts, core_set),
        fp.cb_descriptor(CB_W1, g.w_dtype, g.w_tile_bytes, DEPTH * bts, core_set),
        fp.cb_descriptor(CB_OUT0, ttnn.bfloat16, 2048, OUT_SLOTS * g.ncpmax, core_set),
        fp.cb_descriptor(CB_OUT1, ttnn.bfloat16, 2048, OUT_SLOTS * g.ncpmax, core_set),
        fp.cb_descriptor(CB_STAGE0, ttnn.float32, STAGE_BYTES, 1, core_set),
        fp.cb_descriptor(CB_STAGE1, ttnn.float32, STAGE_BYTES, 1, core_set),
    ]
    return fp.program_descriptor(kernels, cbs=cbs)


def run(x, weights, out, geometry, fidelity, mesh, *, mode: int, rows: int, pairs=None):
    io = [x, *weights] + ([pairs] if pairs is not None else []) + [out]
    return fp.run_program(io, build(x, weights, out, geometry, fidelity, mesh, mode=mode, rows=rows, pairs=pairs))


def pairs_lanes(geometry: HeadGeometry) -> int:
    """The pairs row's fp32 lanes: 16 bytes per item, padded to the 64-byte DRAM grain (merge.cpp's pairs_bytes)."""

    return -(-4 * items(geometry) // 16) * 16


# ---------------------------------------------------------------- the served form


class FusedHeadLogits:
    """HT3: the LM head of ``rows`` (1..4) hidden rows as one program, in place of :class:`greedy_tail.LogitChunks`
    (``Qwen38TTNNLMHead.logit_chunks`` with ``lm_head_topk`` on): the logits are never written; the reader asks for
    the form it merges — :meth:`pairs` (greedy_tail ``greedy_candidates``: merge.cpp under GT_ID_TIES) or
    :meth:`lists` (``candidate_rows``: rows_merge.cpp under GT_ID_TIES) — and the head runs then, once per form.
    Holds the chunk linears' L1 width-sharded activation until :meth:`release`. Shaped like the logits for the hosts'
    checks (``shape``, ``dtype``, ``layout``)."""

    fused_head_form = True  # greedy_tail._fused_head's marker

    def __init__(self, lm_head, hidden_ws, rows: int, local_vocab: int) -> None:
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError(f"the fused LM head takes 1..{MAX_ROWS} rows, got {rows}")
        self.lm_head, self.hidden_ws, self.rows = lm_head, hidden_ws, rows
        self.shape = (1, 1, rows, local_vocab)
        self.dtype, self.layout = ttnn.bfloat16, ttnn.TILE_LAYOUT
        self.items = items(lm_head.fused_head_geometry)
        self._forms: dict[int, object] = {}
        self.prefer_lists = False  # set by a reader of both forms (the batch's sampled drafts' greedy + candidates)

    def device(self):
        return self.hidden_ws.device()

    def tensor_topology(self):
        return self.lm_head.weights.lm_head_chunks[0].tensor_topology()

    def _run(self, mode: int) -> None:
        mesh = self.device()
        head = self.lm_head
        g = head.fused_head_geometry
        pairs = fp.allocate((1, 1, self.rows, pairs_lanes(g)), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh)
        lists = None
        if mode == MODE_LISTS:
            lists = fp.allocate(
                (1, 1, self.rows * self.items, 2 * CANDIDATES), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh
            )
        launch(
            self.hidden_ws,
            head.weights.lm_head_chunks,
            lists if lists is not None else pairs,
            g,
            head.fused_head_fidelity,
            mode=mode,
            rows=self.rows,
            pairs=pairs if lists is not None else None,
        )
        self._forms[MODE_PAIRS] = pairs
        if lists is not None:
            self._forms[MODE_LISTS] = lists

    def pairs(self):
        """fp32 ROW_MAJOR ``[1, 1, rows, pairs_lanes]``: item i's (value fp32 bits, local id) row maximum at lane 4 i.
        With ``prefer_lists`` (a reader that also asks for the lists) the head runs its lists form, which writes both.
        """

        if MODE_PAIRS not in self._forms:
            self._run(MODE_LISTS if self.prefer_lists else MODE_PAIRS)
        return self._forms[MODE_PAIRS]

    def lists(self):
        """fp32 ROW_MAJOR ``[1, 1, rows * items, 64]``: page r * items + i = item i's row-r top 32 [values | local
        ids]."""

        if MODE_LISTS not in self._forms:
            if MODE_PAIRS in self._forms:
                ttnn.deallocate(self._forms.pop(MODE_PAIRS))
            self._run(MODE_LISTS)
        return self._forms[MODE_LISTS]

    def buffers(self) -> tuple:
        """The live device tensors (its forms and its input), for a holder that frees them itself."""

        return (*self._forms.values(), *(() if self.hidden_ws is None else (self.hidden_ws,)))

    def release(self) -> None:
        for out in self._forms.values():
            ttnn.deallocate(out)
        self._forms.clear()
        if self.hidden_ws is not None:
            ttnn.deallocate(self.hidden_ws)
            self.hidden_ws = None


def launch(x, weights, out, geometry: HeadGeometry, fidelity, *, mode: int, rows: int, pairs=None):
    """:func:`build`'s program through a launch plan (built once per mode, rows, layouts and fidelity)."""

    tensors = [x, *weights] + ([pairs] if pairs is not None else []) + [out]
    key = (
        NAME,
        mode,
        rows,
        str(fidelity),
        len(weights),
        fp.tensor_key(x),
        fp.tensor_key(out),
        *(fp.tensor_key(w) for w in weights),
    )

    def make(x_, *rest):
        *weights_, out_ = rest
        pairs_ = None
        if pairs is not None:
            *weights_, pairs_ = weights_
        return build(x_, weights_, out_, geometry, fidelity, x.device(), mode=mode, rows=rows, pairs=pairs_)

    return fp.launch(key, make, tensors)


# The lists form's per-item running top 32 hides behind the weight stream while the stream's waits outlast it: bf8 at
# every row count, bf4 up to 2 rows (HT3 micro, trace-timed: bf4 lists 417 / 466 / 581 us at rows 1 / 2 / 4 vs the
# served chunks + scans 546 / 551 / 571); past that a candidate reader keeps the served head.
LISTS_MAX_ROWS = {"bf8": MAX_ROWS, "bf4": 2}


def serves(geometry: HeadGeometry | None, rows: int, *, lists: bool) -> bool:
    """Whether the fused head takes a ``rows``-row head whose reader merges the pairs (``lists`` False) or also the
    candidate lists."""

    if geometry is None or not 1 <= rows <= MAX_ROWS:
        return False
    if not lists:
        return True
    return rows <= LISTS_MAX_ROWS["bf4" if geometry.w_dtype == ttnn.bfloat4_b else "bf8"]


def supported(weights, program_configs) -> HeadGeometry | None:
    """The head's geometry when its chunk linears run the multi-core pipeline this program ports, else None."""

    try:
        return head_geometry(weights, program_configs)
    except (ValueError, AttributeError, KeyError):
        return None


def _composed(*_args, **_kwargs):
    raise RuntimeError("lm_head_topk is bound once where the LM head is built, never dispatched")


register(
    FusedKernel(
        name=NAME,
        replaces="the 1..4-row LM head's 16 chunk linears, their DRAM copies and greedy_tail's scans (scan / rows_scan "
        "over the chunks): one program whose data-movement RISCs keep each item's running row maximum or top 32 "
        "between their weight issues; merge / rows_merge then take the items' results by (value desc, id asc)",
        tolerance=BITWISE,
        fused=_composed,
        composed=_composed,
        gate=None,  # tests/test_ht3_fused_head_device.py: logits, pairs and lists bitwise the chunk linears' scans
    )
)
