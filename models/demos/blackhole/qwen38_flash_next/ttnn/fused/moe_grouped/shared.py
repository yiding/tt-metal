# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""T10 ``shared_rows``: the row-group shared expert's eltwise glue as one program.

Replaces, between the ``[gate | up | scalar | 0]`` linear and the down linear of ``Qwen38TTNNMoE._shared_partial_slab``
(the merged-weight form, TP1 / TP2), the three ``ttnn.slice`` copies, ``ttnn.silu(gate)``, ``ttnn.mul(silu, up)`` and
``ttnn.sigmoid(scalar)``: per row tile it reads the gate / up / scalar tiles in place and issues the replaced ops'
instruction sequences (``kernels/shared_compute.cpp``, those of ``fused/shared_expert``'s decode form) in 16-bit dest,
so the intermediate and the gate are the chain's bit for bit. Outputs: the intermediate ``[1, 1, R, 32 * gate_tiles]``
and the sigmoid gate ``[1, 1, R, 1]`` (column 0 of each tile is the gate; the padding columns hold the sigmoid of the
linear's zero columns and are never read), bf16 TILE DRAM."""

from __future__ import annotations

import ttnn

from .. import program as fp

NAME = "moe_grouped"
BF16 = ttnn.bfloat16
TILE_BYTES = fp.TILE_BYTES[BF16]
KERNELS = {name: fp.kernel_source(NAME, f"shared_{name}.cpp") for name in ("reader", "compute", "writer")}
CBS = (  # (name, index, pages)
    ("cb_gate", 0, 2),
    ("cb_up", 1, 2),
    ("cb_silu", 2, 1),
    ("cb_scalar", 3, 1),
    ("cb_sig", 4, 1),
    ("cb_inter", 16, 2),
)


def shared_rows_program(gate_up, inter, sig, *, gate_tiles: int):
    mesh = gate_up.device()
    rows = int(gate_up.shape[-2])
    work = fp.split_work(rows // fp.TILE, mesh)
    cores = fp.core_rectangle(work, mesh)
    named = [(name, index) for name, index, _ in CBS] + [("gate_tiles", gate_tiles)]
    cbs = [fp.cb_descriptor(index, BF16, TILE_BYTES, pages, cores) for _n, index, pages in CBS]
    reader = fp.reader_kernel(
        KERNELS["reader"],
        cores,
        fp.accessor_args(gate_up),
        [(w.core, [gate_up.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        cores,
        [*fp.accessor_args(inter), *fp.accessor_args(sig)],
        [(w.core, [inter.buffer_address(), sig.buffer_address(), w.start, w.count]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        cores,
        [],
        [(w.core, [w.count]) for w in work],
        named=named,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=False,
    )
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def admits(gate_up, gate_tiles: int) -> bool:
    shape = tuple(int(v) for v in gate_up.shape)
    return (
        len(shape) == 4
        and shape[:2] == (1, 1)
        and shape[2] % fp.TILE == 0
        and shape[3] == (2 * gate_tiles + 1) * fp.TILE
        and gate_up.dtype == BF16
        and gate_up.layout == ttnn.TILE_LAYOUT
        and not gate_up.memory_config().is_sharded()
    )


def shared_rows(gate_up, *, gate_tiles: int):
    """(intermediate ``silu(gate) * up`` ``[1, 1, R, 32 * gate_tiles]``, gate ``sigmoid(scalar)`` ``[1, 1, R, 1]``)
    of the row group's ``[1, 1, R, (2 * gate_tiles + 1) * 32]`` bf16 TILE ``[gate | up | scalar | 0]`` linear output."""

    if not admits(gate_up, gate_tiles):
        raise ValueError(f"shared_rows takes bf16 TILE [1, 1, R, {(2 * gate_tiles + 1) * fp.TILE}], got {gate_up.shape}")
    mesh = gate_up.device()
    rows = int(gate_up.shape[-2])
    inter = fp.allocate((1, 1, rows, gate_tiles * fp.TILE), BF16, ttnn.TILE_LAYOUT, mesh)
    sig = fp.allocate((1, 1, rows, 1), BF16, ttnn.TILE_LAYOUT, mesh)
    tensors = (gate_up, inter, sig)
    key = ("moe_grouped.shared_rows", gate_tiles, *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *ts: shared_rows_program(*ts, gate_tiles=gate_tiles), tensors)
    return inter, sig
