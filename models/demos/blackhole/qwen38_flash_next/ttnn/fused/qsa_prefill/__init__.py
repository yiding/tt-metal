# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``qsa_prefill``: the TP2 prefill QSA layer's glue around its projections as fused programs (T9).

Lab note [[2026-11-26 - q38fn t9 qsa glue]]. Per QSA layer and 2048-row slab the chain ran ~90 glue programs (profile
of 521efb7c: ~2.0 ms per 2048 rows per layer of "other glue"). The programs here stand in for named pieces of that
chain, each bitwise against it (the same arithmetic in the same order; the layout moves are copies):

- ``gate_rows``: the output gate after sparse_sdpa (``_sparse_value_attention_rows``: the gate's head slices and
  concat in ``_main_projection_rows``, ``_local_attention_heads``' slice, the tilize, sigmoid, multiply, the six head
  slices and their concat) as one program reading the gate straight from the qg projection rows. It writes into a
  caller's ``[1, 1, R, 3072]`` row group output at a tile-row base, so a row group's passes land in one tensor for one
  out-projection.

Registry ``qsa_prefill_gate`` (BITWISE, TP2): ``QWEN38_FUSED_OFF=qsa_prefill_gate`` keeps the chain.
"""

from __future__ import annotations

import ttnn

from .. import program as fp
from ..registry import BITWISE, FusedKernel, register

NAME = "qsa_prefill"
GATE_NAME = "qsa_prefill_gate"
GATE_READER = fp.kernel_source(NAME, "gate_reader.cpp")
GATE_COMPUTE = fp.kernel_source(NAME, "gate_compute.cpp")
GATE_WRITER = fp.kernel_source(NAME, "gate_writer.cpp")
BF16 = ttnn.bfloat16
HEAD_DIM = 256
HEAD_TILES = HEAD_DIM // fp.TILE
TILE_BF16 = fp.TILE_BYTES[BF16]


def _local_heads() -> int:
    from ...qsa import QUERY_HEADS_PER_DEVICE

    return QUERY_HEADS_PER_DEVICE


def gate_admits(attention, qg, rows: int) -> bool:
    """Whether :func:`gate_rows` serves: one local K/V head (TP2: sparse_sdpa's output holds the one group's V
    columns), ROW_MAJOR bf16 attention ``[1, H >= heads, >= rows, 256]``, qg bf16 TILE ``[1, 1, >= rows, 2 * heads *
    256]``, whole tile rows."""

    from ...qsa import LOCAL_KV_HEADS

    heads = _local_heads()
    a, q = tuple(attention.shape), tuple(qg.shape)
    return (
        LOCAL_KV_HEADS == 1
        and rows > 0
        and rows % fp.TILE == 0
        and len(a) == 4
        and a[0] == 1
        and a[1] >= heads
        and a[3] == HEAD_DIM
        and attention.dtype == BF16
        and attention.layout == ttnn.ROW_MAJOR_LAYOUT
        and len(q) == 4
        and q[:2] == (1, 1)
        and q[3] == 2 * heads * HEAD_DIM
        and qg.dtype == BF16
        and qg.layout == ttnn.TILE_LAYOUT
    )


def gate_rows(attention, qg, out=None, *, rows: int | None = None, qg_row: int = 0, attention_row: int = 0,
              out_row: int = 0):
    """sigmoid(gate) x attention of the local heads for ``rows`` rows: attention rows ``attention_row ..`` of
    sparse_sdpa's ROW_MAJOR ``[1, H, A, 256]`` output (head h of the one local group: its V columns), gate columns 256
    .. 511 of head h's 512 in qg rows ``qg_row ..`` of ``[1, 1, Q, 2 heads 256]`` bf16 TILE, into rows ``out_row ..``
    of ``out`` ``[1, 1, O, heads 256]`` bf16 TILE (head-major; allocated with ``rows`` rows when None). Row offsets are
    whole tiles. Returns ``out``."""

    heads = _local_heads()
    rows = int(attention.shape[2]) if rows is None else int(rows)
    if not gate_admits(attention, qg, rows):
        raise ValueError(
            f"{GATE_NAME}: attention {tuple(attention.shape)} {attention.layout}, qg {tuple(qg.shape)} not admitted"
        )
    for label, row, limit in (("qg", qg_row, qg.shape[2]), ("attention", attention_row, attention.shape[2])):
        if row % fp.TILE or row + rows > int(limit):
            raise ValueError(f"{GATE_NAME}: {label} rows {row} .. {row + rows} outside its {limit} rows")
    mesh = qg.device()
    if out is None:
        out = fp.allocate((1, 1, rows, heads * HEAD_DIM), BF16, ttnn.TILE_LAYOUT, mesh)
    o = tuple(out.shape)
    if (
        len(o) != 4
        or o[:2] != (1, 1)
        or o[3] != heads * HEAD_DIM
        or out_row % fp.TILE
        or out_row + rows > o[2]
        or out.dtype != BF16
        or out.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"{GATE_NAME}: output {o} cannot take rows {out_row} .. {out_row + rows}")
    tensors = (attention, qg, out)
    key = ("qsa_prefill.gate_rows", rows, heads, *(fp.tensor_key(t) for t in tensors))
    scalars = (qg_row // fp.TILE, attention_row, out_row // fp.TILE)

    def build(attention, qg, out, qg_base, attention_base, out_base):
        return _gate_program(attention, qg, out, qg_base, attention_base, out_base, rows=rows, heads=heads)

    meta = fp.program_meta(GATE_NAME, "gate_rows", outputs=((out, 3),))
    fp.launch(key, build, tensors, scalars, meta=meta)
    return out


def _gate_program(attention, qg, out, qg_base, attention_base, out_base, *, rows: int, heads: int):
    mesh = qg.device()
    items = rows // fp.TILE * heads
    work = fp.split_work(items, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = {
        "heads": heads,
        "qg_row_tiles": int(qg.shape[3]) // fp.TILE,
        "attention_rows": int(attention.shape[2]),
    }
    reader = fp.reader_kernel(
        GATE_READER,
        cores,
        [*fp.accessor_args(attention), *fp.accessor_args(qg)],
        [
            (w.core, [attention.buffer_address(), qg.buffer_address(), w.start, w.count, qg_base, attention_base])
            for w in work
        ],
        named=named,
    )
    compute = fp.compute_kernel(GATE_COMPUTE, cores, [], [(w.core, [w.count]) for w in work], fp32_dest=True)
    writer = fp.writer_kernel(
        GATE_WRITER,
        cores,
        fp.accessor_args(out),
        [(w.core, [out.buffer_address(), w.start, w.count, out_base]) for w in work],
        named={"heads": heads},
    )
    cbs = [
        fp.cb_descriptor(0, BF16, TILE_BF16, 2 * HEAD_TILES, cores),
        fp.cb_descriptor(1, BF16, TILE_BF16, HEAD_TILES, cores),
        fp.cb_descriptor(2, BF16, TILE_BF16, HEAD_TILES, cores),
        fp.cb_descriptor(3, BF16, TILE_BF16, 2 * HEAD_TILES, cores),
        fp.cb_descriptor(16, BF16, TILE_BF16, 2 * HEAD_TILES, cores),
    ]
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def gate_rows_composed(attention, qg, *, rows: int | None = None):
    """The chain ``gate_rows`` stands for, on its own rows (ttnn/qsa.py: the gate head slices and concat of
    ``_main_projection_rows``, then ``_sparse_value_attention_rows`` after sparse_sdpa with one local K/V head)."""

    heads = _local_heads()
    rows = int(attention.shape[2]) if rows is None else int(rows)
    dram = ttnn.DRAM_MEMORY_CONFIG
    gate_heads = [
        ttnn.slice(qg, (0, 0, 0, h * 2 * HEAD_DIM + HEAD_DIM), (1, 1, rows, (h + 1) * 2 * HEAD_DIM), memory_config=dram)
        for h in range(heads)
    ]
    gate = ttnn.concat(gate_heads, dim=1, memory_config=dram)
    local = ttnn.slice(attention, (0, 0, 0, 0), (1, heads, rows, HEAD_DIM), memory_config=dram)
    local_tiled = ttnn.to_layout(local, ttnn.TILE_LAYOUT, memory_config=dram)
    activated = ttnn.sigmoid(gate, memory_config=dram)
    gated = ttnn.mul(local_tiled, activated, memory_config=dram)
    parts = [ttnn.slice(gated, (0, h, 0, 0), (1, h + 1, rows, HEAD_DIM), memory_config=dram) for h in range(heads)]
    out = ttnn.concat(parts, dim=3, memory_config=dram)
    for t in (*gate_heads, gate, local, local_tiled, activated, gated, *parts):
        ttnn.deallocate(t)
    return out


register(
    FusedKernel(
        name=GATE_NAME,
        replaces="the TP2 prefill slab's QSA output gate (the gate's head slices and concat, the local heads' slice, "
        "tilize, sigmoid, multiply, the head slices and their concat: ~28 programs per slab and layer) as one program "
        "reading the gate from the qg projection rows",
        tolerance=BITWISE,
        fused=gate_rows,
        composed=gate_rows_composed,
        gate=None,
    )
)


__all__ = ["GATE_NAME", "gate_admits", "gate_rows", "gate_rows_composed"]
