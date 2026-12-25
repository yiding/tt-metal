# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_write``: the gated-residual write as one program.

``residual [1, 4, rows, H/TP] + block_output [1, 1, rows, H/TP] * injection [1, 1, rows, 4]`` (bf16 TILE; 640 wide at
TP4), bitwise equal to the ``reshape / permute -> multiply -> add`` chain of ``Qwen38TTNNGatedResidual.write`` /
``write_rows``. Rows 1..32 (one tile row), or any whole number of tile rows (the 128-row chunk, the prefill slabs:
the ``GR_WRITE_ROWS`` form, W26). One output tile per core at TP4 (80 tiles); at TP2 / TP1 the 160 / 320 tiles split
over the compute grid (the kernels loop over a core's units), and the reader reads the injection tile once per core
instead of once per unit (``staged``; the TP4 program is unchanged). The rows form runs ``row_tiles x 80`` units (TP4)
in row-major order over the grid, staged, re-reading the injection tile when a core's run enters the next tile row;
every output tile is the one-row program's arithmetic on that tile.

``QWEN38_GR_WRITE_PACKED`` (default off) has two other forms for the MTP verify / batch passes at TP2, see ``FORMS``.
"""

from __future__ import annotations

import functools
import os

import ttnn

from models.demos.blackhole.qwen38_flash_next.config import DIMS, tp_size_from_env

from .. import program as fp
from ..registry import BITWISE, FusedKernel, GateSpec, register

NAME = "gr_write"
TP_SIZE = tp_size_from_env()  # the process's TP width (registry.TP_ADMITTED says where the kernel serves)
BRANCHES = DIMS.residual_branches
HIDDEN = DIMS.hidden_size
LOCAL_HIDDEN = HIDDEN // TP_SIZE  # 640 at TP4
HIDDEN_TILES = LOCAL_HIDDEN // fp.TILE  # 20 at TP4
UNITS = BRANCHES * HIDDEN_TILES  # 80 output tiles at TP4
KERNELS = {name: fp.kernel_source(NAME, f"{name}.cpp") for name in ("reader", "compute", "writer")}
CBS = (("cb_block", 0), ("cb_res", 1), ("cb_coef", 2), ("cb_upd", 3), ("cb_out", 16))
CB_PAGES = 2
CB_INDEX = dict(CBS)
NAMED = dict(CBS, hidden_tiles=HIDDEN_TILES, branches=BRANCHES)
# A core with more than one unit stages the injection tile (cb_injection, one page) and fills each coefficient page
# from it: all cores re-reading DRAM page 0 per unit made TP1's write 18.0 us against the chain's 13.1; staged 10.2
# (TP2: 10.2 -> 8.7, chain 12.2; hardware, trace replay, lab note "q38fn fused dense").
STAGED_DEFINE = "GR_WRITE_STAGED_INJECTION"
CB_INJECTION = 4
READER_ARGS = ("block_addr", "residual_addr", "injection_addr", "first_unit", "units")
WRITER_ARGS = ("out_addr", "first_unit", "units")
COMPUTE_ARGS = ("units",)

# QWEN38_GR_WRITE_PACKED, read at every launch (part of the plan key, so both forms can run in one process):
# - "0" (default): the program below;
# - "1": the packed form (kernels/packed_*.cpp): the halves (rows 0..15) of two branches in one tile, so 80 cores compute
#   one tile each instead of 110 cores one or two; 256 bytes of the injection for up to 8 live rows, 512 up to 16; the
#   product added from DST. Rows 16..31 of the result are written as 0.
# - "injection": the program below, reading only those bytes of the injection. Bitwise in every row, for any operands.
# Both serve only at TP2 on one tile row under ``fp.live_rows_hint`` with at most 16 live rows (``form_of``); everything
# else takes the program below. The hint is required because the packed form does not pass the operands' rows 16..31 on:
# they are 0 in the hinted passes, and may be stale without the hint (the MTP-off decode, the --lanes chain).
PACKED_ENV = "QWEN38_GR_WRITE_PACKED"
PLAIN, PACKED, INJECTION = "", "packed", "injection"
FORMS = {"": PLAIN, "0": PLAIN, "1": PACKED, "injection": INJECTION}
PACKED_KERNELS = {name: fp.kernel_source(NAME, f"packed_{name}.cpp") for name in ("reader", "compute", "writer")}
PACKED_UNITS = UNITS // 2  # two branches of one column: 80 at TP2
PACKED_CBS = (("cb_block", 0), ("cb_res", 1), ("cb_coef", 2), ("cb_injection", CB_INJECTION), ("cb_zero", 5), ("cb_out", 16))
INJECTION_ROWS_DEFINE = "GR_WRITE_INJECTION_ROWS"


def form_from_env() -> str:
    value = os.environ.get(PACKED_ENV, "0").strip().lower()
    if value not in FORMS:
        raise ValueError(f"{PACKED_ENV} must be 0, 1 or injection, got {value!r}")
    return FORMS[value]


def form_of(residual) -> str:
    """The form this launch takes: ``PLAIN`` unless the switch asks for another one and it serves here."""

    form = form_from_env()
    if form == PLAIN or TP_SIZE != 2 or not fp.live_rows_hinted() or not fp.live_rows_defines(residual):
        return PLAIN  # live_rows_defines is empty above 16 live rows and for more than one tile row
    if form == PACKED:
        grid = residual.device().compute_with_storage_grid_size()
        if grid.x * grid.y < PACKED_UNITS:
            return PLAIN
    return form


def injection_rows_of(residual) -> int:
    """The rows of the injection the row-limited product may read (it runs over 4 rows at a time): 8 or 16."""

    ((_define, live),) = fp.live_rows_defines(residual)
    return 8 if int(live) <= 8 else 16


def _expect(tensor, shape: tuple[int, ...], label: str) -> None:
    got = tuple(int(v) for v in tensor.shape)
    if got != shape or tensor.dtype != ttnn.bfloat16 or tensor.layout != ttnn.TILE_LAYOUT:
        raise ValueError(
            f"gr_write {label} must be bf16 TILE {list(shape)}, got {tensor.dtype} {tensor.layout} {list(got)}"
        )


ROWS_DEFINE = "GR_WRITE_ROWS"


def rows_of(block_output, residual, injection) -> int:
    """The valid rows of the three operands, whose shapes must agree: 1..32 (one tile row), or a whole number of tile
    rows (the rows form)."""

    rows = int(residual.shape[2])
    one_row = 1 <= rows <= fp.TILE and int(residual.padded_shape[2]) == fp.TILE
    if not one_row and not (rows > fp.TILE and rows % fp.TILE == 0):
        raise ValueError(
            f"gr_write takes one tile row (1..{fp.TILE} rows) or whole tile rows, got {rows} padded "
            f"{int(residual.padded_shape[2])}"
        )
    _expect(residual, (1, BRANCHES, rows, LOCAL_HIDDEN), "residual")
    _expect(block_output, (1, 1, rows, LOCAL_HIDDEN), "block output")
    _expect(injection, (1, 1, rows, BRANCHES), "injection")
    return rows


def staged(work) -> bool:
    """Whether the reader stages the injection tile: some core has more than one unit (TP2 / TP1 on the 110-core
    grid; TP4's 80 units are one per core, so its program has no staging define, CB or named args)."""

    return max(w.count for w in work) > 1


def row_tiles_of(residual) -> int:
    """1 for the one-tile-row form, else the operand's tile rows (the rows form)."""

    rows = int(residual.shape[2])
    return 1 if rows <= fp.TILE else rows // fp.TILE


def packed_program(block_output, residual, injection, output) -> "ttnn.ProgramDescriptor":
    """The packed form (``PACKED_ENV``): one unit, two branches of a hidden column, on each of 80 cores."""

    work = fp.split_work(PACKED_UNITS, residual.device(), cores=PACKED_UNITS)
    grid = fp.core_rectangle(work, residual.device())
    named = dict(PACKED_CBS, hidden_tiles=HIDDEN_TILES, branches=BRANCHES, injection_rows=injection_rows_of(residual))
    operands = (block_output, residual, injection)
    reader = fp.reader_kernel(
        PACKED_KERNELS["reader"],
        grid,
        [word for t in operands for word in fp.accessor_args(t)],
        [(w.core, [*(t.buffer_address() for t in operands), w.start]) for w in work],
        named=named,
    )
    writer = fp.writer_kernel(
        PACKED_KERNELS["writer"],
        grid,
        fp.accessor_args(output),
        [(w.core, [output.buffer_address(), w.start]) for w in work],
        named=named,
    )
    compute = fp.compute_kernel(PACKED_KERNELS["compute"], grid, [], named=named, fp32_dest=False)
    tile_bytes = fp.TILE_BYTES[ttnn.bfloat16]
    cbs = [fp.cb_descriptor(index, ttnn.bfloat16, tile_bytes, 1, grid) for _name, index in PACKED_CBS]
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def gr_write_program(
    block_output, residual, injection, output, *, cores: int, form: str = PLAIN
) -> "ttnn.ProgramDescriptor":
    if form == PACKED:
        return packed_program(block_output, residual, injection, output)
    row_tiles = row_tiles_of(residual)
    work = fp.split_work(UNITS * row_tiles, residual.device(), cores=cores)
    grid = fp.core_rectangle(work, residual.device())
    tile_bytes = fp.TILE_BYTES[ttnn.bfloat16]
    cbs = [fp.cb_descriptor(index, ttnn.bfloat16, tile_bytes, CB_PAGES, grid) for _name, index in CBS]
    named, reader_named, reader_defines, writer_defines = NAMED, NAMED, (), ()
    if row_tiles > 1:
        named = dict(NAMED, row_tiles=row_tiles)
        writer_defines = ((ROWS_DEFINE, "1"),)
    if staged(work) or row_tiles > 1:
        cbs.append(fp.cb_descriptor(CB_INJECTION, ttnn.bfloat16, tile_bytes, 1, grid))
        reader_named = dict(named, cb_injection=CB_INJECTION, coef_pages=CB_PAGES)
        reader_defines = ((STAGED_DEFINE, "1"), *writer_defines)
    if form == INJECTION:
        reader_defines = (*reader_defines, (INJECTION_ROWS_DEFINE, str(injection_rows_of(residual))))
    reader = fp.reader_kernel(
        KERNELS["reader"],
        grid,
        fp.accessor_args(block_output) + fp.accessor_args(residual) + fp.accessor_args(injection),
        [
            (
                w.core,
                [
                    block_output.buffer_address(),
                    residual.buffer_address(),
                    injection.buffer_address(),
                    w.start,
                    w.count,
                ],
            )
            for w in work
        ],
        defines=reader_defines,
        named=reader_named,
    )
    writer = fp.writer_kernel(
        KERNELS["writer"],
        grid,
        fp.accessor_args(output),
        [(w.core, [output.buffer_address(), w.start, w.count]) for w in work],
        defines=writer_defines,
        named=named,
    )
    compute = fp.compute_kernel(
        KERNELS["compute"],
        grid,
        [],
        [(w.core, [w.count]) for w in work],
        named=NAMED,
        fp32_dest=False,
        defines=fp.live_rows_defines(residual),  # the update multiply over the valid rows (one tile row, <= 16)
    )
    return fp.program_descriptor([reader, writer, compute], cbs=cbs)


def gr_write(block_output, residual, injection, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The new residual ``[1, 4, rows, 640]`` bf16 TILE."""

    rows = rows_of(block_output, residual, injection)
    mesh = residual.device()
    output = fp.allocate((1, BRANCHES, rows, LOCAL_HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, memory_config)
    grid = mesh.compute_with_storage_grid_size()
    cores = min(UNITS * row_tiles_of(residual), grid.x * grid.y)
    tensors = (block_output, residual, injection, output)
    # the live rows (fp.live_rows_hint) select the compute define: part of the plan
    form = form_of(residual)
    key = ("gr_write", cores, form, fp.live_rows_defines(residual), *(fp.tensor_key(t) for t in tensors))
    fp.launch(key, lambda *args: gr_write_program(*args, cores=cores, form=form), tensors)
    output.update_tensor_topology(residual.tensor_topology())  # generic_op leaves the allocation's placement
    return output


def gr_write_composed(block_output, residual, injection, *, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """The unfused chain: ``write`` (one scalar per branch tile) at rows = 1, ``write_rows`` (one column) above."""

    rows = rows_of(block_output, residual, injection)
    if rows == 1:
        coefficient = ttnn.reshape(injection, (1, BRANCHES, 1, 1))
    else:
        coefficient = ttnn.permute(injection, (0, 3, 2, 1), memory_config=memory_config)
    update = ttnn.multiply(block_output, coefficient, memory_config=memory_config)
    ttnn.deallocate(coefficient)
    output = ttnn.add(residual, update, memory_config=memory_config)
    ttnn.deallocate(update)
    return output


def write_fused(module, block_output, state):
    """``Qwen38TTNNGatedResidual.write`` on the fused program (the module's checks around ``gr_write``)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    module._validate_block(block_output)
    module._validate_residual(state.residual)
    module.mesh_contract.validate_tensor(state.injection, placement=TensorPlacement.REPLICATED)
    output = gr_write(block_output, state.residual, state.injection)
    module._validate_residual(output)
    return output


ROWS_FORM = True  # the rows form (more than one tile row) serves; False keeps those on the chain (tests flip it)


def write_rows_fused(module, block_rows, state):
    """``Qwen38TTNNGatedResidual.write_rows`` on the fused program: one tile row, or whole tile rows (the 128-row chunk
    and the prefill slabs) while ``ROWS_FORM`` holds; anything else keeps the chain."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    rows = int(state.residual.shape[2])
    if rows > fp.TILE and (rows % fp.TILE or not ROWS_FORM):
        return type(module).write_rows(module, block_rows, state)
    module.mesh_contract.validate_tensor(state.injection, placement=TensorPlacement.REPLICATED)
    output = gr_write(block_rows, state.residual, state.injection)
    module.mesh_contract.validate_tensor(output, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    return output


@functools.lru_cache(maxsize=None)
def _oracle(layer: int):
    """The CPU GR oracle of layer ``layer``'s attention block from the checkpoint at ``QWEN38_CHECKPOINT``."""

    root = os.environ.get("QWEN38_CHECKPOINT")
    if not root:
        raise RuntimeError("the gr_write gate computes the injection with the CPU oracle: set QWEN38_CHECKPOINT")
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
    from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidual, Qwen38GatedResidualWeights

    checkpoint = Qwen38Checkpoint(root)
    placement = Qwen38Placement(checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3))
    weights = Qwen38GatedResidualWeights.from_checkpoint(checkpoint, placement, layer_index=layer, block="attn")
    return Qwen38GatedResidual(weights)


def _gate_inputs(mesh, capture, positions, layer):
    """Device slice 0 of layer ``layer``'s attention write: captured residual and attention output, oracle injection."""

    import torch

    index = [capture["positions"].index(p) for p in positions]
    rows = len(positions)
    residual = capture["residual"][index, layer - 1].to(torch.bfloat16).reshape(rows, HIDDEN * BRANCHES)
    block = capture["attn_out"][index, layer].to(torch.bfloat16).reshape(rows, HIDDEN)
    _block_input, state = _oracle(layer).read(residual)

    def upload(host):
        return ttnn.from_torch(
            host.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    branches = residual.reshape(rows, BRANCHES, HIDDEN)[:, :, :LOCAL_HIDDEN].permute(1, 0, 2)
    return {
        "block_output": upload(block[:, :LOCAL_HIDDEN].reshape(1, 1, rows, LOCAL_HIDDEN)),
        "residual": upload(branches.reshape(1, BRANCHES, rows, LOCAL_HIDDEN)),
        "injection": upload(state.injection.to(torch.bfloat16).reshape(1, 1, rows, BRANCHES)),
    }


def _gate_output(result):
    """``[rows, 4 * 640]`` (branch-major) host bf16."""

    return ttnn.to_torch(result).permute(0, 2, 1, 3).reshape(-1, BRANCHES * LOCAL_HIDDEN)


register(
    FusedKernel(
        name=NAME,
        replaces="reshape or permute, multiply, add (the 3-program GR write; 96 writes per step)",
        tolerance=BITWISE,
        fused=gr_write,
        composed=gr_write_composed,
        gate=GateSpec(inputs=_gate_inputs, output=_gate_output, reference=None, layers=tuple(range(1, 48))),
    )
)
