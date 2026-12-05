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

- ``qk_tail_rows``: the query and key tails between the projections and sparse_sdpa / the KV write (the twelve query
  head slices and their concat, the q / k rms_norm, the partial RoPE of both, ``_sparse_query``'s concat, untilize and
  head pad, the [v | k] concat and its untilize) as two programs: N (fp32 dest, the rms_norm mirror) normalizes each
  head's row tile, keeps its two RoPE tiles in a scratch and writes the untilized pass-through columns and the zero
  parts; R (16-bit dest, the rotary_embedding_hf mirror) rotates the kept tiles and writes their 64 columns. Out: the
  ROW_MAJOR sparse query ``[1, H, rows, 512]`` and the ROW_MAJOR packed ``[v | k]`` slab ``[1, 1, rows, 512]`` the
  cache write takes.

- ``qsa_prefill_row_group``: a row group's QSA attention (``Qwen38TTNNQSA.forward_row_group_generic``) with the
  hidden gather (the GR read's fabric gather when it ran one), the index / qg / [k | v] linears, the out-projection and
  its reduce-scatter once over the group's rows; per pass the index tail, cache writes, sparse indices, the two programs
  above at the pass's row offsets and sparse_sdpa. Needs both programs above.

Registries ``qsa_prefill_gate``, ``qsa_prefill_qk_tail`` and ``qsa_prefill_row_group`` (BITWISE, TP2):
``QWEN38_FUSED_OFF=<name>`` keeps the chain.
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
QK_NAME = "qsa_prefill_qk_tail"
ROW_GROUP_NAME = "qsa_prefill_row_group"
QK = {
    role: fp.kernel_source(NAME, f"qk_{role}.cpp")
    for role in ("norm_reader", "norm_compute", "norm_writer", "rope_reader", "rope_compute", "rope_writer")
}
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_FP32 = fp.TILE_BYTES[FP32]
ROPE_DIM = 64
ROPE_TILES = ROPE_DIM // fp.TILE
KV_ROW = 2 * 256  # the packed [v | k] row of one local K/V head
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


# ------------------------------------------------------------------------------------------------- qk_tail_rows (N + R)
QK_KINDS_BASE = 14  # per row tile at 12 local heads: 12 query heads, the key, the value; then the zero heads
REFERENCE_LOCAL_HEADS = 12  # qk_cbs.h's default ``QK_LOCAL_HEADS``


def _qk_defines() -> tuple[tuple[str, str], ...]:
    """The qk_tail kernels' head-count define: none at the 12 local heads the header defaults to (the programs are
    then the reference ones), ``QK_LOCAL_HEADS`` otherwise."""

    heads = _local_heads()
    return () if heads == REFERENCE_LOCAL_HEADS else (("QK_LOCAL_HEADS", str(heads)),)


def _tile_tensor(t, width: int) -> bool:
    s = tuple(t.shape)
    return len(s) == 4 and s[:2] == (1, 1) and s[3] == width and t.dtype == BF16 and t.layout == ttnn.TILE_LAYOUT


def qk_tail_admits(qg, kv, q_gamma, k_gamma, cos, sin, rows: int, sparse_heads: int) -> bool:
    """Whether :func:`qk_tail_rows` serves: one local K/V head, bf16 TILE qg ``[1, 1, >= rows, 2 heads 256]``, [k | v]
    ``[1, 1, >= rows, 512]``, cos / sin ``[1, 1, >= rows, 64]``, the norm weights bf16 TILE ``[1, 1, 1, 256]``, whole
    tile rows and 16 or 32 sparse heads."""

    from ...qsa import LOCAL_KV_HEADS

    heads = _local_heads()
    return (
        LOCAL_KV_HEADS == 1
        and 1 <= heads <= sparse_heads
        and rows > 0
        and rows % fp.TILE == 0
        and sparse_heads in (16, 32)
        and _tile_tensor(qg, 2 * heads * HEAD_DIM)
        and _tile_tensor(kv, KV_ROW)
        and _tile_tensor(cos, ROPE_DIM)
        and _tile_tensor(sin, ROPE_DIM)
        and all(
            tuple(g.shape) == (1, 1, 1, HEAD_DIM) and g.dtype == BF16 and g.layout == ttnn.TILE_LAYOUT
            for g in (q_gamma, k_gamma)
        )
        and all(int(t.shape[2]) >= rows for t in (qg, kv, cos, sin))
    )


def qk_tail_rows(
    qg,
    kv,
    q_gamma,
    k_gamma,
    cos,
    sin,
    *,
    rows: int,
    sparse_heads: int,
    eps: float,
    slab=None,
    qg_row: int = 0,
    kv_row: int = 0,
    rope_row: int = 0,
    slab_row: int = 0,
):
    """The query / key tails of ``rows`` rows: qg rows ``qg_row ..``, [k | v] rows ``kv_row ..``, cos / sin rows
    ``rope_row ..`` -> (the ROW_MAJOR sparse query ``[1, sparse_heads, rows, 512]``, ``slab``), the packed ``[v | k]``
    ROW_MAJOR ``[1, 1, S, 512]`` rows ``slab_row ..`` written (allocated with ``rows`` rows when None). Row offsets are
    whole tiles."""

    if not qk_tail_admits(qg, kv, q_gamma, k_gamma, cos, sin, rows, sparse_heads):
        raise ValueError(f"{QK_NAME}: qg {tuple(qg.shape)}, kv {tuple(kv.shape)}, rows {rows} not admitted")
    for label, row, t in (("qg", qg_row, qg), ("kv", kv_row, kv), ("rope", rope_row, cos), ("rope", rope_row, sin)):
        if row % fp.TILE or row + rows > int(t.shape[2]):
            raise ValueError(f"{QK_NAME}: {label} rows {row} .. {row + rows} outside its {t.shape[2]} rows")
    mesh = qg.device()
    heads = _local_heads()
    if slab is None:
        slab = fp.allocate((1, 1, rows, KV_ROW), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    s = tuple(slab.shape)
    if (
        len(s) != 4
        or s[:2] != (1, 1)
        or s[3] != KV_ROW
        or slab_row % fp.TILE
        or slab_row + rows > s[2]
        or slab.dtype != BF16
        or slab.layout != ttnn.ROW_MAJOR_LAYOUT
    ):
        raise ValueError(f"{QK_NAME}: slab {s} cannot take rows {slab_row} .. {slab_row + rows}")
    query = fp.allocate((1, sparse_heads, rows, KV_ROW), BF16, ttnn.ROW_MAJOR_LAYOUT, mesh)
    scratch = fp.allocate((1, heads + 1, rows, ROPE_DIM), BF16, ttnn.TILE_LAYOUT, mesh)
    kinds = sparse_heads + 2  # the local query heads, the key, the value, then the sparse query's zero heads
    eps_bits = _float_bits(eps)

    tensors = (qg, kv, q_gamma, k_gamma, query, slab, scratch)
    key = ("qsa_prefill.qk_norm", rows, kinds, eps_bits, *(fp.tensor_key(t) for t in tensors))

    def build_norm(qg, kv, q_gamma, k_gamma, query, slab, scratch, qg_base, kv_base, slab_base):
        return _qk_norm_program(
            qg, kv, q_gamma, k_gamma, query, slab, scratch, qg_base, kv_base, slab_base, rows=rows, kinds=kinds,
            eps_bits=eps_bits,
        )

    meta = fp.program_meta(QK_NAME, "qk_norm", outputs=((query, 1), (slab, 1), (scratch, 1)))
    fp.launch(key, build_norm, tensors, (qg_row // fp.TILE, kv_row // fp.TILE, slab_row // fp.TILE), meta=meta)

    tensors = (scratch, cos, sin, query, slab)
    key = ("qsa_prefill.qk_rope", rows, *(fp.tensor_key(t) for t in tensors))

    def build_rope(scratch, cos, sin, query, slab, rope_base, slab_base):
        return _qk_rope_program(scratch, cos, sin, query, slab, rope_base, slab_base, rows=rows)

    meta = fp.program_meta(QK_NAME, "qk_rope", outputs=((query, 1), (slab, 1)))
    fp.launch(key, build_rope, tensors, (rope_row // fp.TILE, slab_row // fp.TILE), meta=meta)
    ttnn.deallocate(scratch)
    return query, slab


def _float_bits(value: float) -> int:
    import struct

    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _qk_norm_program(qg, kv, q_gamma, k_gamma, query, slab, scratch, qg_base, kv_base, slab_base, *, rows, kinds,
                     eps_bits):
    mesh = qg.device()
    work = fp.split_work(rows // fp.TILE * kinds, mesh)
    cores = fp.core_rectangle(work, mesh)
    reader = fp.reader_kernel(
        QK["norm_reader"],
        cores,
        [*fp.accessor_args(qg), *fp.accessor_args(kv), *fp.accessor_args(q_gamma), *fp.accessor_args(k_gamma)],
        [
            (
                w.core,
                [
                    qg.buffer_address(),
                    kv.buffer_address(),
                    q_gamma.buffer_address(),
                    k_gamma.buffer_address(),
                    w.start,
                    w.count,
                    qg_base,
                    kv_base,
                ],
            )
            for w in work
        ],
        defines=_qk_defines(),
        named={"kinds": kinds, "qg_row_tiles": int(qg.shape[3]) // fp.TILE, "eps_bits": eps_bits},
    )
    compute = fp.compute_kernel(
        QK["norm_compute"], cores, [], [(w.core, [w.start, w.count]) for w in work], defines=_qk_defines(),
        named={"kinds": kinds},
        fp32_dest=True,
    )
    writer = fp.writer_kernel(
        QK["norm_writer"],
        cores,
        [*fp.accessor_args(query), *fp.accessor_args(slab), *fp.accessor_args(scratch)],
        [
            (
                w.core,
                [
                    query.buffer_address(),
                    slab.buffer_address(),
                    scratch.buffer_address(),
                    w.start,
                    w.count,
                    rows,
                    slab_base,
                ],
            )
            for w in work
        ],
        defines=_qk_defines(),
        named={"kinds": kinds},
    )
    pages = (
        (0, BF16, 2 * HEAD_TILES),
        (1, BF16, 1),
        (2, BF16, 1),
        (3, BF16, HEAD_TILES),
        (4, FP32, HEAD_TILES),
        (5, FP32, 1),
        (6, FP32, 1),
        (7, FP32, 8),
        (9, BF16, HEAD_TILES),
        (16, BF16, HEAD_TILES),
        (17, BF16, 2 * ROPE_TILES),
        (18, BF16, 2 * (HEAD_TILES - ROPE_TILES)),
        (19, BF16, 2 * HEAD_TILES),
    )
    cbs = [fp.cb_descriptor(i, dtype, fp.TILE_BYTES[dtype], n, cores) for i, dtype, n in pages]
    cbs.append(fp.cb_descriptor(20, BF16, 2 * KV_ROW, 1, cores))
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def _qk_rope_program(scratch, cos, sin, query, slab, rope_base, slab_base, *, rows):
    mesh = scratch.device()
    kinds = _local_heads() + 1
    work = fp.split_work(rows // fp.TILE * kinds, mesh)
    cores = fp.core_rectangle(work, mesh)
    reader = fp.reader_kernel(
        QK["rope_reader"],
        cores,
        [*fp.accessor_args(scratch), *fp.accessor_args(cos), *fp.accessor_args(sin)],
        [
            (
                w.core,
                [scratch.buffer_address(), cos.buffer_address(), sin.buffer_address(), w.start, w.count, rows,
                 rope_base],
            )
            for w in work
        ],
        defines=_qk_defines(),
        named={"kinds": kinds},
    )
    compute = fp.compute_kernel(
        QK["rope_compute"], cores, [], [(w.core, [w.count]) for w in work], defines=_qk_defines()
    )
    writer = fp.writer_kernel(
        QK["rope_writer"],
        cores,
        [*fp.accessor_args(query), *fp.accessor_args(slab)],
        [(w.core, [query.buffer_address(), slab.buffer_address(), w.start, w.count, rows, slab_base]) for w in work],
        defines=_qk_defines(),
        named={"kinds": kinds},
    )
    pages = ((0, 2 * ROPE_TILES), (1, 2 * ROPE_TILES), (2, 2 * ROPE_TILES), (3, 2 * ROPE_TILES), (4, 1), (5, 1),
             (6, 1), (7, 1), (16, ROPE_TILES), (18, 2 * ROPE_TILES))
    cbs = [fp.cb_descriptor(i, BF16, TILE_BF16, n, cores) for i, n in pages]
    return fp.program_descriptor([reader, compute, writer], cbs=cbs)


def qk_tail_rows_composed(qg, kv, q_gamma, k_gamma, cos, sin, *, rows: int, sparse_heads: int, eps: float,
                          compute_config):
    """The chain ``qk_tail_rows`` stands for (ttnn/qsa.py ``_main_projection_rows``' query heads, rms_norm and RoPE,
    ``_fused_kv_rows``' slices, ``_normed_rotated_keys``, ``_sparse_query`` with one local K/V head, and
    ``_write_packed_kv_chunk``'s [v | k] concat and untilize) on rows 0 .. rows - 1 of each input."""

    from models.demos.blackhole.qwen36.tt.attention.rope_tp import apply_partial_rope_prefill

    heads = _local_heads()
    dram = ttnn.DRAM_MEMORY_CONFIG
    owned = []

    def keep(t):
        owned.append(t)
        return t

    q_heads = [
        keep(ttnn.slice(qg, (0, 0, 0, h * 2 * HEAD_DIM), (1, 1, rows, h * 2 * HEAD_DIM + HEAD_DIM), memory_config=dram))
        for h in range(heads)
    ]
    q = keep(ttnn.concat(q_heads, dim=1, memory_config=dram))
    q_norm = keep(ttnn.rms_norm(q, epsilon=eps, weight=q_gamma, memory_config=dram, compute_kernel_config=compute_config))
    q_rot = keep(apply_partial_rope_prefill(q_norm, cos, sin, heads, ROPE_DIM))
    k = keep(ttnn.slice(kv, (0, 0, 0, 0), (1, 1, rows, HEAD_DIM), memory_config=dram))
    v = keep(ttnn.slice(kv, (0, 0, 0, HEAD_DIM), (1, 1, rows, 2 * HEAD_DIM), memory_config=dram))
    k_norm = keep(ttnn.rms_norm(k, epsilon=eps, weight=k_gamma, memory_config=dram, compute_kernel_config=compute_config))
    k_rot = keep(apply_partial_rope_prefill(k_norm, cos, sin, 1, ROPE_DIM))
    zero = keep(ttnn.zeros((1, heads, rows, HEAD_DIM), BF16, ttnn.TILE_LAYOUT, device=qg.device(), memory_config=dram))
    sq_tiled = keep(ttnn.concat([zero, q_rot], dim=3, memory_config=dram))
    sq_rm = keep(ttnn.to_layout(sq_tiled, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram))
    query = ttnn.pad(sq_rm, [(0, 0), (0, sparse_heads - heads), (0, 0), (0, 0)], 0.0, memory_config=dram)
    packed = keep(ttnn.concat([v, k_rot], dim=3, memory_config=dram))
    slab = ttnn.to_layout(packed, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    for t in owned:
        if t.is_allocated():
            ttnn.deallocate(t)
    return query, slab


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


register(
    FusedKernel(
        name=QK_NAME,
        replaces="the TP2 prefill slab's query and key tails (the query head slices and concat, the q / k rms_norm and "
        "partial RoPE, the sparse query's concat, untilize and head pad, the [v | k] concat and untilize: ~30 programs "
        "per slab and layer) as two programs",
        tolerance=BITWISE,
        fused=qk_tail_rows,
        composed=qk_tail_rows_composed,
        gate=None,
    )
)


def row_group_body(module, attention_input, state, passes):
    """The fused form: ``module.forward_row_group_generic`` (``passes`` as there)."""

    return module.forward_row_group_generic(attention_input, state, passes)


def row_group_body_per_pass(module, attention_input, state, passes):
    """The composed form: ``forward_chunk_generic`` per pass on its rows of the group, the outputs concatenated (the
    layer's per-pass row-group loop)."""

    dram = ttnn.DRAM_MEMORY_CONFIG
    width = int(attention_input.shape[3])
    outputs = []
    try:
        for chunk_state, chunk_factory, constants, rope_rows, start in passes:
            piece = ttnn.slice(attention_input, (0, 0, start, 0), (1, 1, start + constants.rows, width), memory_config=dram)
            chunk = chunk_factory()
            try:
                outputs.append(
                    module.forward_chunk_generic(
                        piece,
                        state,
                        chunk_state,
                        cos=rope_rows.cos,
                        sin=rope_rows.sin,
                        block_start_cos=rope_rows.block_start_cos,
                        block_start_sin=rope_rows.block_start_sin,
                        chunk=chunk,
                        constants=constants,
                    )
                )
            finally:
                chunk.deallocate()
                ttnn.deallocate(piece)
        return ttnn.concat(outputs, dim=2, memory_config=dram)
    finally:
        for t in outputs:
            ttnn.deallocate(t)


register(
    FusedKernel(
        name=ROW_GROUP_NAME,
        replaces="the per-pass QSA attention inside a row group (the hidden all-gather, the index / qg / [k | v] linears "
        "with the qg weight copy, row blocks and concat, the out weight copy, out-projection, typecasts and "
        "reduce-scatter per pass, the pass input slices and the output concat) with those over the row group and the "
        "fused tails / gate at row offsets per pass",
        tolerance=BITWISE,
        fused=row_group_body,
        composed=row_group_body_per_pass,
        gate=None,
    )
)


__all__ = [
    "GATE_NAME",
    "ROW_GROUP_NAME",
    "QK_NAME",
    "gate_admits",
    "gate_rows",
    "gate_rows_composed",
    "qk_tail_admits",
    "qk_tail_rows",
    "qk_tail_rows_composed",
]
