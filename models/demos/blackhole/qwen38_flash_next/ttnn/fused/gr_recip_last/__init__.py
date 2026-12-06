# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gr_recip_last``: the GR read's front with the rsqrt applied last, as one program on ``gr_fold``'s line transports.

The norm cores multicast u_b = bf16(x_b * gamma_b/4) right after the stats, so the workers' down matmul (one dest tile
per residual stream) runs while the stats exchange is in flight; they then multicast recip_b = rsqrt(mean_b + eps)
(bitwise the chain's) and the workers form P = sum_b P_b * recip_b. The matmul has no spill and the gate's operand
bf16(u_b * recip_b) one bf16 rounding where the chain has two (``docs/NUMERICS.md``), hence COMPONENT class. Needs
``gr_read``; ``QWEN38_FUSED_OFF=gr_recip_last`` restores ``gr_read_fused``.

TP geometry: ``gr_fold``'s line (TP4's four devices, TP2's two) and ``gr_read``'s local widths (20 / 40 hidden tiles a
branch at TP4 / TP2); off TP4 the transports' scratch CBs and the two CBs shared by the norm cores and the workers are
placed first, so the norm cores' and the workers' own CBs stack side by side (the model's L1 buffers fit above them).
TP1 has no line (``gr_read`` serves).

TP2 runs the split front (``SPLIT``, ``_split_program``): each branch's down projection on its own
``PARTIAL_TILES / 2`` x 2 rectangle of workers (6 x 2, 48 in all, at the first model; 5 x 2 at the second; one output
column tile each, ``branch_reader.cpp`` / ``down_branch_compute.cpp``), the branch-0
worker of each column folding the four scaled products in branch order, so the outputs stay bitwise the 12-worker
program's; the norm core's BRISC reads the residual and only gamma's row 0 (``norm_writer.cpp``, the u phase
broadcasts it, ``GR_GAMMA_ROW``) on NOC_0 while the weight streams use NOC_1. About 51 -> 26 us a call on device.
TP4 keeps the 12-worker program (``_program``).
"""

from __future__ import annotations

import ttnn

from .. import gr_fold, gr_read
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, register

NAME = "gr_recip_last"
TP_SIZE = gr_fold.TP_SIZE
STATS_U_RECIP = fp.kernel_source(NAME, "stats_u_recip_compute.cpp")
DOWN_STREAMS = fp.kernel_source(NAME, "down_streams_compute.cpp")
MCAST_READER2 = fp.kernel_source(NAME, "mcast_reader2.cpp")
MCAST_WRITER3 = fp.kernel_source(NAME, "mcast_writer3.cpp")
KERNELS = {
    "stats_u_recip_compute": STATS_U_RECIP,
    "down_streams_compute": DOWN_STREAMS,
    "mcast_reader2": MCAST_READER2,
    "mcast_writer3": MCAST_WRITER3,
}
RECIP_READY = 6  # program-local semaphore on the workers: the four recip tiles landed
# the norm cores' CBs: gr_read.normalize_down's 0-7 (0 residual, 1 gathered stats, 2 scaler, 3 eps, 4 gamma, 5 var,
# 6 recip, 7 the kept u) plus these
CB_U = 16  # u row, the multicast source (bf16, 20)
CB_NOUT = 18  # normalized' for the gate (bf16, 20)
CB_RECIP_OUT = 19  # the recip tile for the workers (fp32, 1)
CB_SSCALER, CB_X2, CB_SOUT, CB_SSCRATCH = gr_fold.FRONT_STATS_CBS  # 20-23: the stats phase's
# the workers' CBs: gr_read.normalize_down's 8 (u row landing), 9 (weight column), 10 (interm), 17 (out) plus these
CB_IN0, CB_W, CB_INTERM, CB_OUT = 8, 9, 10, 17
CB_RECIP_W = 12  # the four recip tiles landing (fp32)
CB_PROD = 13  # the four scaled partials (fp32)
CB_ZERO = 14  # the fold's zero tile (fp32)
WEIGHT_BATCH = 8  # weight tiles per push, as gr_read.normalize_down
U_BLOCK = 4  # tiles per fp32 dest block on the norm cores
# TP2's split front (_split_program): the down projection over 4 x 12 branch workers instead of 12
BRANCH_READER = fp.kernel_source(NAME, "branch_reader.cpp")
DOWN_BRANCH = fp.kernel_source(NAME, "down_branch_compute.cpp")
NORM_WRITER = fp.kernel_source(NAME, "norm_writer.cpp")
KERNELS.update({"branch_reader": BRANCH_READER, "down_branch_compute": DOWN_BRANCH, "norm_writer": NORM_WRITER})
SPLIT = TP_SIZE == 2  # TP4 keeps its validated 12-worker program (_program)
# one branch's workers: one per partial tile, gr_read's down rectangle (6 x 2 at the first model, 5 x 2 at the second)
SPLIT_WIDTH, SPLIT_HEIGHT = gr_read.DOWN_COLUMNS, 2
CB_REMOTE = 15  # the fold worker's landing CB for the other branches' scaled partials (fp32, branches - 1)
PROD_READY = 7  # program-local semaphore on the fold workers: the other branches' products landed
RESIDUAL_BATCH = 8  # residual tiles per read barrier on the norm cores
# D4 gr_write_front: the previous GR's write (ttnn/fused/gr_write's reader and compute, verbatim) on write cores of the
# same program, each unit's new residual tile NoC-written into its branch's norm core (CB 0) as well as to DRAM.
WRITE_LAND_WRITER = fp.kernel_source(NAME, "write_land_writer.cpp")
WRITE_LAND_READER = fp.kernel_source(NAME, "write_land_reader.cpp")  # gr_write's staged reader, reads batched
KERNELS.update({"write_land_writer": WRITE_LAND_WRITER, "write_land_reader": WRITE_LAND_READER})
# logical x0, y0, width, height: one core per local hidden column (5 x 8 = 40 at the first model, 4 x 8 at the second),
# clear of the front (x < SPLIT_WIDTH <= 6, row 8, the transports at x 6 / 7 of row 0)
WRITE_CORES = (6, 1, gr_read.HIDDEN_TILES // 8, 8)
if SPLIT and (SPLIT_WIDTH * SPLIT_HEIGHT != gr_read.PARTIAL_TILES or gr_read.HIDDEN_TILES % 8 or SPLIT_WIDTH > 6):
    raise ValueError(
        f"gr_recip_last layout: {gr_read.PARTIAL_TILES} partial tiles on {SPLIT_WIDTH} x {SPLIT_HEIGHT} workers a "
        f"branch, {gr_read.HIDDEN_TILES} local hidden tiles on 8-row write columns"
    )
WRITE_UNITS_PER_CORE = 4  # one hidden column, all four branches (gr_write's unit order)
RESIDUAL_LANDED = 8  # program semaphore on the norm cores: the new residual tiles landed (one per tile)
# the write cores' CBs: gr_write's (named compile-time args, so its kernels run unchanged) above the front's indices
WRITE_CBS = {"cb_block": 24, "cb_res": 25, "cb_coef": 26, "cb_upd": 27, "cb_out": 28}
WRITE_CB_INJECTION = 29


def _mcast_reader2(cores, streams, runtime, *, recv, recv2, zero_cb=gr_read.NONE_CB):
    """``recv`` / ``recv2`` = (cb, tiles, senders, semaphore id); streams: [(tensor, cb)] (<= 2); runtime: per core ->
    stream arg lists."""

    compile_args = [*recv, *recv2, len(streams), *[cb for _, cb in streams], *[0] * (2 - len(streams)), zero_cb]
    for slot in range(2):
        compile_args += fp.accessor_args(streams[min(slot, len(streams) - 1)][0])
    return fp.reader_kernel(
        MCAST_READER2,
        cores,
        compile_args,
        [(core, [a for args in stream_args for a in args]) for core, stream_args in runtime],
    )


def stats_recip_down_gather(residual, norm_scale, down_inject, *, links: int | None = None):
    """The front as one program on normalize_down's cores and gr_fold's transports.

    Returns ``(gathered_stats, normalized', gathered_partials)`` in the chain's gathered shapes and pages."""

    rows = gr_read.residual_rows(residual)
    gr_read._expect(
        norm_scale, (1, gr_read.BRANCHES, fp.TILE, gr_read.LOCAL_HIDDEN), gr_read.FP32, "GR norm_scale rows"
    )
    gr_read._expect(down_inject, (1, 1, gr_read.FLAT_WIDTH, gr_read.PARTIAL_WIDTH), gr_read.BF16, "GR down_inject")
    mesh = residual.device()
    transports = gr_fold.TRANSPORT["partials"]
    links = min(len(transports), gr_fold.line(mesh).links) if links is None else links
    transports = transports[:links]
    gathered_stats = fp.allocate((1, gr_read.BRANCHES, rows, fp.TILE * TP_SIZE), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
    # low_rank_gate's inputs where its pipelined form reads them best (gr_read.gate_input_memory: L1 at TP2)
    normalized = fp.allocate(
        (1, 1, rows, gr_read.FLAT_WIDTH), gr_read.BF16, ttnn.TILE_LAYOUT, mesh, gr_read.gate_input_memory("normalized")
    )
    gathered = fp.allocate(
        (TP_SIZE, 1, rows, gr_read.PARTIAL_WIDTH),
        gr_read.FP32,
        ttnn.TILE_LAYOUT,
        mesh,
        gr_read.gate_input_memory("partials"),
    )
    if SPLIT:
        program = _split_program(residual, norm_scale, down_inject, gathered_stats, normalized, gathered, links)
    else:
        program = _program(residual, norm_scale, down_inject, gathered_stats, normalized, gathered, links)
    meta = fp.program_meta(
        NAME,
        "stats_recip_down_gather",
        outputs=((gathered_stats, None), (normalized, 3), (gathered, None)),
    )
    fp.run_program([residual, norm_scale, down_inject, gathered_stats, normalized, gathered], program, meta=meta)
    return gathered_stats, normalized, gathered


def write_stats_recip_down_gather(
    block_output, old_residual, injection, new_residual, norm_scale, down_inject, *, links=None
):
    """D4 gr_write_front: the previous GR's write ``new_residual = old_residual + bf16(block_output * injection)``
    (``ttnn/fused/gr_write``'s kernels, bitwise its program) and the front on ``new_residual`` as ONE program (TP2's
    split front only): the write cores hand each new residual tile to its norm core over the NoC as they write it to
    ``new_residual`` (pre-allocated, DRAM). Returns ``(gathered_stats, normalized', gathered_partials)``."""

    from .. import gr_write as gw

    if not SPLIT:
        raise RuntimeError("gr_write_front runs on TP2's split front only")
    rows = gw.rows_of(block_output, old_residual, injection)
    if rows > fp.TILE:
        raise ValueError(f"gr_write_front takes one tile row, got {rows} rows")
    gw._expect(new_residual, tuple(int(v) for v in old_residual.shape), "new residual")
    gr_read._expect(
        norm_scale, (1, gr_read.BRANCHES, fp.TILE, gr_read.LOCAL_HIDDEN), gr_read.FP32, "GR norm_scale rows"
    )
    gr_read._expect(down_inject, (1, 1, gr_read.FLAT_WIDTH, gr_read.PARTIAL_WIDTH), gr_read.BF16, "GR down_inject")
    mesh = new_residual.device()
    transports = gr_fold.TRANSPORT["partials"]
    links = min(len(transports), gr_fold.line(mesh).links) if links is None else links
    gathered_stats = fp.allocate((1, gr_read.BRANCHES, rows, fp.TILE * TP_SIZE), gr_read.BF16, ttnn.TILE_LAYOUT, mesh)
    normalized = fp.allocate(
        (1, 1, rows, gr_read.FLAT_WIDTH), gr_read.BF16, ttnn.TILE_LAYOUT, mesh, gr_read.gate_input_memory("normalized")
    )
    gathered = fp.allocate(
        (TP_SIZE, 1, rows, gr_read.PARTIAL_WIDTH),
        gr_read.FP32,
        ttnn.TILE_LAYOUT,
        mesh,
        gr_read.gate_input_memory("partials"),
    )
    program = _split_program(
        new_residual,
        norm_scale,
        down_inject,
        gathered_stats,
        normalized,
        gathered,
        links,
        write=(block_output, old_residual, injection, new_residual),
    )
    meta = fp.program_meta(
        NAME,
        "write_stats_recip_down_gather",
        outputs=((new_residual, old_residual), (gathered_stats, None), (normalized, 3), (gathered, None)),
    )
    io = [block_output, old_residual, injection, norm_scale, down_inject, new_residual, gathered_stats, normalized]
    fp.run_program([*io, gathered], program, meta=meta)
    return gathered_stats, normalized, gathered


WRITE_FRONT_ENV = "QWEN38_GR_WRITE_FRONT"


def write_front_enabled(environ=None) -> bool:
    """``QWEN38_GR_WRITE_FRONT=1`` runs the write and the read's front as one program at TP2 (default off: two).

    Off by default because it is not faster: bitwise the two programs, but on TP2 p150 x2 the one program takes
    ~35 us against gr_write 8.5 + the front 23-24.5 (D4 profile, lab note "q38fn d4 gr gdn step"). The write runs on
    the 40 cores the front leaves free (4 units each, against gr_write's 110 cores) with its DRAM reads behind the
    front's weight streams, and the front's critical path (stats gather, recip, down, partials gather) barely shortens
    without the residual read."""

    import os

    value = (os.environ if environ is None else environ).get(WRITE_FRONT_ENV, "0").strip().lower()
    if value in ("1", "on", "true", "yes", ""):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{WRITE_FRONT_ENV} must be 0 or 1, got {value!r}")


def write_read_admits(write_module, read_module, block_output, state) -> bool:
    """Whether :func:`gr_write_read` serves this write + read pair: TP2's split front, the switch on, the write
    module on ``gr_write`` and the read module on this front, and one tile row of residual."""

    if not (SPLIT and write_front_enabled()):
        return False
    from .. import gr_write as gw

    if getattr(write_module, "_write_fused", None) is not gw.gr_write:
        return False
    if getattr(read_module, "_read_fused", None) is not gr_read_recip_last:
        return False
    residual = state.residual
    shape, padded = tuple(residual.shape), tuple(residual.padded_shape)
    return len(shape) == 4 and 1 <= shape[2] <= fp.TILE and padded[2] == fp.TILE and fp.is_row_tile(block_output)


def gr_write_read(write_module, read_module, block_output, state):
    """``write_module.write(block_output, state)`` then ``read_module.read`` of the written residual, the write and
    the read's front as one program (:func:`write_stats_recip_down_gather`), then ``low_rank_gate``. Returns
    ``(residual, block_input, read_state)``, bitwise the two calls'."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TensorPlacement

    write_module.mesh_contract.validate_tensor(state.injection, placement=TensorPlacement.REPLICATED)
    write_module.mesh_contract.validate_tensor(state.residual, placement=TensorPlacement.HIDDEN_SHARDED, shard_dim=3)
    residual = fp.allocate(
        tuple(int(v) for v in state.residual.shape),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        state.residual.device(),
        ttnn.DRAM_MEMORY_CONFIG,
    )
    residual.update_tensor_topology(state.residual.tensor_topology())

    def front(_residual, gamma_rows, down_inject):
        gathered_stats, normalized, gathered_partials = write_stats_recip_down_gather(
            block_output, state.residual, state.injection, residual, gamma_rows, down_inject
        )
        ttnn.deallocate(gathered_stats)
        return normalized, gathered_partials

    block_input, read_state = gr_read.gr_read_fused(read_module, residual, read_front=front)
    return residual, block_input, read_state


def _program(residual, norm_scale, down_inject, gathered_stats, normalized, gathered, links):
    """TP4's validated layout: one down worker per output column tile (twelve at the first model), each over all four
    branches."""

    mesh = residual.device()
    transports = gr_fold.TRANSPORT["partials"][:links]
    n_tiles = gr_read._tiles_wide(down_inject)
    workers, producers, rect = gr_read._rectangle(mesh, SPLIT_WIDTH, SPLIT_HEIGHT, rows_above=gr_read.BRANCHES)
    if any(c in transports for c in workers + producers):
        raise RuntimeError(f"the transport cores {transports} overlap the front's cores")
    noc = gr_read.noc_map(mesh)
    w_set, p_set = gr_read._core_set(workers), gr_read._core_set(producers)
    pw_set = gr_read._core_set(workers + producers)
    ps_set = gr_read._core_set(producers + list(transports))
    wt_set = gr_read._core_set(workers + list(transports))
    T_BF16, T_FP32, HT, ST, FT, PT = (
        gr_read.TILE_BF16,
        gr_read.TILE_FP32,
        gr_read.HIDDEN_TILES,
        gr_read.STATS_TILES,
        gr_read.FLAT_TILES,
        gr_read.PARTIAL_TILES,
    )
    B = gr_read.BRANCHES
    cb_specs = [
        (0, gr_read.BF16, T_BF16, HT, p_set),
        (1, gr_read.BF16, T_BF16, ST, p_set),
        (2, gr_read.BF16, T_BF16, 1, p_set),
        (3, gr_read.BF16, T_BF16, 1, p_set),
        (4, gr_read.FP32, T_FP32, HT, p_set),
        (5, gr_read.FP32, T_FP32, 1, p_set),
        (6, gr_read.FP32, T_FP32, 1, p_set),
        (7, gr_read.BF16, T_BF16, HT, p_set),
        (CB_U, gr_read.BF16, T_BF16, HT, p_set),
        (CB_NOUT, gr_read.BF16, T_BF16, HT, p_set),
        (CB_RECIP_OUT, gr_read.FP32, T_FP32, 1, p_set),
        (CB_SSCALER, gr_read.FP32, T_FP32, 1, p_set),
        (CB_X2, gr_read.FP32, T_FP32, HT, p_set),
        (CB_SOUT, gr_read.BF16, T_BF16, 1, p_set),
        (CB_SSCRATCH, gr_read.BF16, T_BF16, B, ps_set),
        (CB_IN0, gr_read.BF16, T_BF16, FT, pw_set),  # the u row lands here (one address on every core)
        (CB_RECIP_W, gr_read.FP32, T_FP32, B, pw_set),  # the recip tiles land here
        (CB_W, gr_read.BF16, T_BF16, FT, w_set),
        (CB_INTERM, gr_read.FP32, T_FP32, B, w_set),
        (CB_PROD, gr_read.FP32, T_FP32, B, w_set),
        (CB_ZERO, gr_read.FP32, T_FP32, 1, w_set),
        (CB_OUT, gr_read.FP32, T_FP32, 1, w_set),
        (gr_fold.PARTIALS_SCRATCH_CB, gr_read.FP32, T_FP32, PT, wt_set),
    ]
    if TP_SIZE != 4:
        # The CBs take their addresses in list order (one address per CB over its cores, above every CB already placed
        # on any of them). In the TP4 order the norm cores' CBs (TP2: 40 local tiles a branch, ~746 KB) come first, so
        # the u row's CB_IN0 and the recip's CB_RECIP_W (one address on the norm cores and the workers) and then the
        # workers' own CBs (CB_W: 160 tiles) stack above them: ~1.45 MB, which in the model clashes with its L1
        # buffers (and the transports' scratch, last, ended above the L1-small region). First the transports' two
        # scratch CBs, then the two shared CBs, then the rest in order: the norm cores' and the workers' own CBs
        # each stack on the shared ones (~1.14 MB). Addresses only; TP4 keeps its validated order (its CBs fit).
        shared_first = (CB_SSCRATCH, gr_fold.PARTIALS_SCRATCH_CB, CB_IN0, CB_RECIP_W)
        cb_specs = sorted(cb_specs, key=lambda spec: shared_first.index(spec[0]) if spec[0] in shared_first else 4)
    cbs = [fp.cb_descriptor(*spec) for spec in cb_specs]
    # the norm core's reader: the residual once (the stats and u phases share it), gamma, then the gathered stats once
    # the stats transport and the core's own writer signalled (the gate: links + 1)
    reader = gr_read._reader(
        p_set,
        [(residual, 0), (norm_scale, 4), (gathered_stats, 1)],
        [(gr_read.CONST_SCALER, CB_SSCALER), (gr_read.CONST_SCALER, 2), (gr_read.CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [
                        gr_read._stream(residual, 1, HT, b * HT, 1, 0, 4),
                        gr_read._stream(norm_scale, 1, HT, b * HT, 1, 0, 4),
                        gr_read._stream(gathered_stats, 1, ST, b * ST, 1, 0, ST),
                    ],
                    [gr_read._bits(1.0), gr_read.AVG_SCALER_BITS, gr_read._bits(gr_read.EPS)],
                ),
            )
            for b, core in enumerate(producers)
        ],
        gate=(2, gr_fold.FRONT_STATS_READY, links + 1),
    )
    compute = fp.compute_kernel(
        STATS_U_RECIP,
        p_set,
        [HT, ST, U_BLOCK, CB_U, CB_SSCALER, CB_X2, CB_SOUT, CB_RECIP_OUT, CB_NOUT],
        fp32_dest=True,
    )
    receiver = _mcast_reader2(
        w_set,
        [(down_inject, CB_W)],
        [(core, [gr_read._stream(down_inject, 1, FT, w, n_tiles, 0, WEIGHT_BATCH)]) for w, core in enumerate(workers)],
        recv=(CB_IN0, FT, B, 0),
        recv2=(CB_RECIP_W, B, B, RECIP_READY),
        zero_cb=CB_ZERO,
    )
    down = fp.compute_kernel(
        DOWN_STREAMS,
        w_set,
        [FT, WEIGHT_BATCH, HT, CB_IN0, CB_W, CB_INTERM, CB_RECIP_W, CB_PROD, CB_ZERO, CB_OUT, B],
        fp32_dest=True,
    )
    p_go, p_scratch, p_done = gr_fold.PARTIALS_SEMAPHORES
    s_scratch = gr_fold.FRONT_STATS_SCRATCH_SEM
    accessors = (
        fp.accessor_args(gathered_stats)
        + fp.accessor_args(gathered_stats)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
    )

    def kernels(rank):
        # the norm cores' three-phase writer: A = the stats tile into transport core (b % links)'s scratch slot
        # b // links and the device's own page 4b + rank, then the core's own gate signal; B = the u row into the
        # workers' CB at tile offset b * HT; C = the recip tile into the workers' recip CB at offset b, and the
        # normalized' row written to the normalized tensor (pages b * HT ..) as the phase's extra stream
        runtime = []
        for b, core in enumerate(producers):
            x, y = noc[(transports[b % links].x, transports[b % links].y)]
            phase_a = [b // links, x, y, x, y, gathered_stats.buffer_address(), b * TP_SIZE + rank, 1, 0, 0, 0, 1, 1]
            phase_b = [b * HT, *rect, 0, 0, 0, 0, 0, 0, 1, 1]
            phase_c = [b, *rect, 0, 0, 0, normalized.buffer_address(), HT, b * HT, 1, 4]
            runtime.append((core, phase_a + phase_b + phase_c + list(noc[(core.x, core.y)])))
        writer3 = fp.writer_kernel(
            MCAST_WRITER3,
            p_set,
            [CB_SOUT, CB_SSCRATCH, 1, 1, gr_read.NONE_CB, s_scratch]
            + [CB_U, CB_IN0, HT, 0, gr_read.NONE_CB, 0]
            + [CB_RECIP_OUT, CB_RECIP_W, 1, 0, CB_NOUT, RECIP_READY]
            + [gr_fold.FRONT_STATS_READY]
            + accessors,
            runtime,
        )
        # the workers' writer: the partial tile into transport core (w % links)'s partials scratch slot w // links and
        # the device's own page 12 * rank + w
        runtime = []
        for w, core in enumerate(workers):
            x, y = noc[(transports[w % links].x, transports[w % links].y)]
            runtime.append((core, (w // links, (x, y, x, y), (PT * rank + w, 1), (0, 0, 1, 1))))
        writer = gr_read._mcast_writer(
            w_set,
            runtime,
            src_cb=CB_OUT,
            dst_cb=gr_fold.PARTIALS_SCRATCH_CB,
            tiles=1,
            tiles_tensor=gathered,
            sem=p_scratch,
        )
        return [reader, compute, writer3, receiver, down, writer]

    semaphores = (
        [fp.semaphore_descriptor(0, pw_set)]
        + [fp.semaphore_descriptor(sem, wt_set) for sem in gr_fold.PARTIALS_SEMAPHORES]
        + [
            fp.semaphore_descriptor(s_scratch, ps_set),
            fp.semaphore_descriptor(gr_fold.FRONT_STATS_READY, p_set),
            fp.semaphore_descriptor(RECIP_READY, pw_set),
        ]
    )
    phases = [
        gr_fold.Transport(
            gathered_stats,
            gathered_stats,
            CB_SSCRATCH,
            B,
            gr_fold.SOURCE_PRODUCERS,
            "stats",
            transports,
            semaphore_ids=(p_go, s_scratch, p_done),
            consumers=tuple(noc[(c.x, c.y)] for c in producers),
            consumer_sem=gr_fold.FRONT_STATS_READY,
        ),
        gr_fold.Transport(
            gathered,
            gathered,
            gr_fold.PARTIALS_SCRATCH_CB,
            PT,
            gr_fold.SOURCE_PRODUCERS,
            "partials",
            transports,
            semaphore_ids=gr_fold.PARTIALS_SEMAPHORES,
            page_strides=(1, PT),
        ),
    ]
    return gr_fold.transport_mesh_program(mesh, phases, semaphores=semaphores, cbs=cbs, kernels=kernels, links=links)


def _branch_rectangles(mesh):
    """TP2's split layout: branch b's workers (twelve at the first model) on the logical rectangle [0, SPLIT_WIDTH) x
    [2b, 2b + 2) (column tile t =
    x-major index t), the norm cores on row 2 * BRANCHES (x < BRANCHES), clear of the transports (x 6, 7 on row 0).
    Returns (workers per branch, norm cores, NoC rectangle per branch)."""

    width, height, branches = SPLIT_WIDTH, SPLIT_HEIGHT, gr_read.BRANCHES
    grid = mesh.compute_with_storage_grid_size()
    if grid.x < width or grid.y < branches * height + 1:
        raise RuntimeError(f"compute grid {grid.x}x{grid.y} cannot hold the split front's {branches} rectangles")
    noc = gr_read.noc_map(mesh)
    workers, rects = [], []
    for b in range(branches):
        cores = [ttnn.CoreCoord(x, b * height + y) for x in range(width) for y in range(height)]
        xs = sorted({noc[(c.x, c.y)][0] for c in cores})
        ys = sorted({noc[(c.x, c.y)][1] for c in cores})
        if xs != list(range(xs[0], xs[0] + width)) or ys != list(range(ys[0], ys[0] + height)):
            raise RuntimeError(f"branch {b}'s workers are not a contiguous NoC rectangle: x {xs} y {ys}")
        workers.append(cores)
        rects.append((xs[0], ys[0], xs[-1], ys[-1]))
    producers = [ttnn.CoreCoord(b, branches * height) for b in range(branches)]
    return workers, producers, rects


def _range_set(x0, y0, x1, y1) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _write_cores(mesh, units: int):
    """The gr_write_front write cores (``WRITE_CORES``), one per ``WRITE_UNITS_PER_CORE`` units, x-major."""

    x0, y0, width, height = WRITE_CORES
    grid = mesh.compute_with_storage_grid_size()
    if grid.x < x0 + width or grid.y < y0 + height or width * height * WRITE_UNITS_PER_CORE != units:
        raise RuntimeError(f"compute grid {grid.x}x{grid.y} cannot hold gr_write_front's {units} write units")
    return [ttnn.CoreCoord(x, y) for x in range(x0, x0 + width) for y in range(y0, y0 + height)]


def _write_kernels(mesh, write, producers):
    """The write cores' three kernels: ``write_land_reader.cpp`` (gr_write's staged reader with every unit's reads
    behind one barrier), gr_write's compute (named CB ids remapped to ``WRITE_CBS``) and ``write_land_writer.cpp``
    (every unit's writes behind one barrier); returns (cores, core set, kernels, cbs)."""

    from .. import gr_write as gw

    block_output, old_residual, injection, new_residual = write
    units = gw.UNITS
    cores = _write_cores(mesh, units)
    core_set = gr_read._core_set(cores)
    noc = gr_read.noc_map(mesh)
    norm_xy = [v for c in producers for v in noc[(c.x, c.y)]]
    named = dict(WRITE_CBS, hidden_tiles=gw.HIDDEN_TILES, branches=gw.BRANCHES)
    tile_bytes = fp.TILE_BYTES[ttnn.bfloat16]
    # every unit's pages at once: the reader issues all its reads behind one barrier, the writer all its writes
    pages = WRITE_UNITS_PER_CORE
    cbs = [fp.cb_descriptor(index, ttnn.bfloat16, tile_bytes, pages, core_set) for index in WRITE_CBS.values()]
    cbs.append(fp.cb_descriptor(WRITE_CB_INJECTION, ttnn.bfloat16, tile_bytes, 1, core_set))
    work = [(core, w * WRITE_UNITS_PER_CORE) for w, core in enumerate(cores)]
    reader = fp.reader_kernel(
        WRITE_LAND_READER,
        core_set,
        fp.accessor_args(block_output) + fp.accessor_args(old_residual) + fp.accessor_args(injection),
        [
            (
                core,
                [
                    block_output.buffer_address(),
                    old_residual.buffer_address(),
                    injection.buffer_address(),
                    first,
                    WRITE_UNITS_PER_CORE,
                ],
            )
            for core, first in work
        ],
        named=dict(named, cb_injection=WRITE_CB_INJECTION),
    )
    compute = fp.compute_kernel(
        gw.KERNELS["compute"],
        core_set,
        [],
        [(core, [WRITE_UNITS_PER_CORE]) for core, _ in work],
        named=dict(named),
        fp32_dest=False,
    )
    writer = fp.writer_kernel(
        WRITE_LAND_WRITER,
        core_set,
        fp.accessor_args(new_residual),
        [(core, [new_residual.buffer_address(), first, WRITE_UNITS_PER_CORE, *norm_xy]) for core, first in work],
        named={
            "cb_out": WRITE_CBS["cb_out"],
            "cb_land": 0,
            "hidden_tiles": gw.HIDDEN_TILES,
            "branches": gw.BRANCHES,
            "land_semaphore": RESIDUAL_LANDED,
        },
    )
    return cores, core_set, [reader, compute, writer], cbs


def _split_program(residual, norm_scale, down_inject, gathered_stats, normalized, gathered, links, write=None):
    """TP2's layout: the down projection split by branch over 4 x 12 workers (one per branch and output column tile:
    a quarter of the K rows, the weight column and the matmul each), the branch-0 worker of a column folding the four
    scaled partials in branch order; the norm cores read the residual and gamma on their BRISC's NoC (the workers'
    weight streams load the other), and only row 0 of the gamma tiles.

    The arithmetic is the 12-worker program's tile for tile, so the outputs are bitwise equal: each branch's dest
    tile accumulates the same K tiles in the same order, the scale and the fold are the same LLK calls on the same
    fp32 tiles, and u = x * gamma/4 broadcasts gamma's row 0 over rows that are equal (mul_tiles_bcast_rows). Only
    the placement and the transfers change.

    ``write`` (D4, gr_write_front): ``(block_output, old_residual, injection, new_residual)``, the previous GR's write
    on write cores of this program (``_write_kernels``); ``residual`` is then the new residual, which the norm cores
    receive from the write cores instead of reading it."""

    mesh = residual.device()
    transports = gr_fold.TRANSPORT["partials"][:links]
    n_tiles = gr_read._tiles_wide(down_inject)
    branch_workers, producers, rects = _branch_rectangles(mesh)
    B, HT, ST, PT = gr_read.BRANCHES, gr_read.HIDDEN_TILES, gr_read.STATS_TILES, gr_read.PARTIAL_TILES
    if len(branch_workers[0]) != PT:
        raise RuntimeError(f"a branch rectangle holds {len(branch_workers[0])} workers, not one per partial tile ({PT})")
    folds = branch_workers[0]
    if any(c in transports for ws in branch_workers for c in ws + producers):
        raise RuntimeError(f"the transport cores {transports} overlap the front's cores")
    noc = gr_read.noc_map(mesh)
    height = B * SPLIT_HEIGHT
    w_set = _range_set(0, 0, SPLIT_WIDTH - 1, height - 1)  # every worker
    f_set = _range_set(0, 0, SPLIT_WIDTH - 1, SPLIT_HEIGHT - 1)  # the fold workers (branch 0)
    s_set = _range_set(0, SPLIT_HEIGHT, SPLIT_WIDTH - 1, height - 1)  # the senders (branches 1..3)
    p_set = gr_read._core_set(producers)
    pw_set = w_set.merge(p_set)
    ps_set = gr_read._core_set(producers + list(transports))
    ft_set = f_set.merge(gr_read._core_set(list(transports)))
    if write is not None:
        write_cores, write_set, write_kernels, write_cbs = _write_kernels(mesh, write, producers)
        if any(c in transports or c in producers for c in write_cores) or any(
            c in ws for ws in branch_workers for c in write_cores
        ):
            raise RuntimeError("gr_write_front's write cores overlap the front's cores")
        land_set = p_set.merge(write_set)  # CB 0 / RESIDUAL_LANDED: one address on the norm and write cores
    else:
        write_kernels, write_cbs, land_set = [], [], p_set
    T_BF16, T_FP32 = gr_read.TILE_BF16, gr_read.TILE_FP32
    BF16, FP32 = gr_read.BF16, gr_read.FP32
    # Addresses in list order (one per CB over its cores, above every CB already placed on any of them): first the
    # CBs spanning two groups (transport scratch, the u row and recip landing), then the norm cores' and the workers'
    # own, which stack side by side.
    cb_specs = [
        (CB_SSCRATCH, BF16, T_BF16, B, ps_set),
        (gr_fold.PARTIALS_SCRATCH_CB, FP32, T_FP32, PT, ft_set),
        (CB_IN0, BF16, T_BF16, HT, pw_set),  # the branch's u row lands here
        (CB_RECIP_W, FP32, T_FP32, 1, pw_set),  # the branch's recip tile lands here
        (0, BF16, T_BF16, HT, land_set),  # gr_write_front: the write cores' tiles land here
        (1, BF16, T_BF16, ST, p_set),
        (2, BF16, T_BF16, 1, p_set),
        (3, BF16, T_BF16, 1, p_set),
        (4, FP32, T_FP32, HT, p_set),
        (5, FP32, T_FP32, 1, p_set),
        (6, FP32, T_FP32, 1, p_set),
        (7, BF16, T_BF16, HT, p_set),
        (CB_U, BF16, T_BF16, HT, p_set),
        (CB_NOUT, BF16, T_BF16, HT, p_set),
        (CB_RECIP_OUT, FP32, T_FP32, 1, p_set),
        (CB_SSCALER, FP32, T_FP32, 1, p_set),
        (CB_X2, FP32, T_FP32, HT, p_set),
        (CB_SOUT, BF16, T_BF16, 1, p_set),
        (CB_REMOTE, FP32, T_FP32, B - 1, w_set),  # the other branches' products land here (fold workers)
        (CB_W, BF16, T_BF16, HT, w_set),
        (CB_INTERM, FP32, T_FP32, 1, w_set),
        (CB_PROD, FP32, T_FP32, 1, w_set),
        (CB_ZERO, FP32, T_FP32, 1, f_set),
        (CB_OUT, FP32, T_FP32, 1, f_set),
    ]
    cbs = [fp.cb_descriptor(*spec) for spec in cb_specs] + write_cbs
    # the norm core's reader: the constants, then the gathered stats once the stats transport and the core's own
    # writer signalled (the gate: links + 1); the residual and gamma come through the core's writer (norm_writer.cpp)
    reader = gr_read._reader(
        p_set,
        [(gathered_stats, 1)],
        [(gr_read.CONST_SCALER, CB_SSCALER), (gr_read.CONST_SCALER, 2), (gr_read.CONST_COL_SCALAR, 3)],
        [
            (
                core,
                (
                    [gr_read._stream(gathered_stats, 1, ST, b * ST, 1, 0, ST)],
                    [gr_read._bits(1.0), gr_read.AVG_SCALER_BITS, gr_read._bits(gr_read.EPS)],
                ),
            )
            for b, core in enumerate(producers)
        ],
        gate=(0, gr_fold.FRONT_STATS_READY, links + 1),
    )
    compute = fp.compute_kernel(
        STATS_U_RECIP,
        p_set,
        [HT, ST, U_BLOCK, CB_U, CB_SSCALER, CB_X2, CB_SOUT, CB_RECIP_OUT, CB_NOUT],
        defines=[("GR_GAMMA_ROW", "1")],
        fp32_dest=True,
    )

    def branch_reader(cores, fold):
        return fp.reader_kernel(
            BRANCH_READER,
            cores,
            [CB_IN0, HT, 0, CB_RECIP_W, RECIP_READY]
            + ([CB_REMOTE, B - 1, PROD_READY, CB_ZERO] if fold else [gr_read.NONE_CB, 0, 0, gr_read.NONE_CB])
            + [CB_W]
            + fp.accessor_args(down_inject),
            [
                # worker (b, t): the branch's K rows b * HT .. of output column tile t
                (core, [down_inject.buffer_address(), HT, b * HT * n_tiles + t, n_tiles, WEIGHT_BATCH])
                for b, ws in enumerate(branch_workers)
                if (b == 0) == fold
                for t, core in enumerate(ws)
            ],
        )

    def branch_compute(cores, fold):
        return fp.compute_kernel(
            DOWN_BRANCH,
            cores,
            [HT, WEIGHT_BATCH, CB_IN0, CB_W, CB_INTERM, CB_RECIP_W, CB_PROD, CB_REMOTE, CB_ZERO, CB_OUT, int(fold), B - 1],
            fp32_dest=True,
        )

    # the senders' writer: the scaled partial into the column's fold worker's remote CB at slot b - 1
    # (gr_read/kernels/mcast_writer.cpp onto one core, without the tiles tensor and the extra stream)
    sender_runtime = []
    for b, ws in enumerate(branch_workers[1:], start=1):
        for t, core in enumerate(ws):
            x, y = noc[(folds[t].x, folds[t].y)]
            sender_runtime.append((core, [b - 1, x, y, x, y] + [0] * 8))
    senders = fp.writer_kernel(
        gr_read.MCAST_WRITER,
        s_set,
        [CB_PROD, CB_REMOTE, 1, 0, gr_read.NONE_CB, PROD_READY] + fp.accessor_args(gathered) * 2,
        sender_runtime,
    )
    p_go, p_scratch, p_done = gr_fold.PARTIALS_SEMAPHORES
    s_scratch = gr_fold.FRONT_STATS_SCRATCH_SEM
    accessors = (
        fp.accessor_args(gathered_stats)
        + fp.accessor_args(gathered_stats)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(normalized)
        + fp.accessor_args(residual)
        + fp.accessor_args(norm_scale)
    )

    def kernels(rank):
        # the norm cores' writer (norm_writer.cpp): the residual and gamma reads, then the 12-worker program's three
        # phases: A = the stats tile into the transport, B = the branch's u row into its workers' CB, C = the recip
        # tile into its workers' recip CB and the normalized' row to the normalized tensor (pages b * HT ..)
        runtime = []
        for b, core in enumerate(producers):
            x, y = noc[(transports[b % links].x, transports[b % links].y)]
            phase_a = [b // links, x, y, x, y, gathered_stats.buffer_address(), b * TP_SIZE + rank, 1, 0, 0, 0, 1, 1]
            phase_b = [0, *rects[b], 0, 0, 0, 0, 0, 0, 1, 1]
            phase_c = [0, *rects[b], 0, 0, 0, normalized.buffer_address(), HT, b * HT, 1, 4]
            reads = [residual.buffer_address(), HT, b * HT, RESIDUAL_BATCH, norm_scale.buffer_address(), HT, b * HT]
            runtime.append((core, phase_a + phase_b + phase_c + list(noc[(core.x, core.y)]) + reads))
        norm_writer = fp.writer_kernel(
            NORM_WRITER,
            p_set,
            [CB_SOUT, CB_SSCRATCH, 1, 1, gr_read.NONE_CB, s_scratch]
            + [CB_U, CB_IN0, HT, 0, gr_read.NONE_CB, 0]
            + [CB_RECIP_OUT, CB_RECIP_W, 1, 0, CB_NOUT, RECIP_READY]
            + [gr_fold.FRONT_STATS_READY, 0, 4]
            + accessors,
            runtime,
            defines=[("GR_RESIDUAL_LANDS", str(RESIDUAL_LANDED))] if write is not None else (),
        )
        # the fold workers' writer: the partial tile into transport core (t % links)'s partials scratch slot t // links
        # and the device's own page 12 * rank + t
        runtime = []
        for t, core in enumerate(folds):
            x, y = noc[(transports[t % links].x, transports[t % links].y)]
            runtime.append((core, (t // links, (x, y, x, y), (PT * rank + t, 1), (0, 0, 1, 1))))
        writer = gr_read._mcast_writer(
            f_set,
            runtime,
            src_cb=CB_OUT,
            dst_cb=gr_fold.PARTIALS_SCRATCH_CB,
            tiles=1,
            tiles_tensor=gathered,
            sem=p_scratch,
        )
        return [
            reader,
            compute,
            norm_writer,
            branch_reader(f_set, True),
            branch_reader(s_set, False),
            branch_compute(f_set, True),
            branch_compute(s_set, False),
            writer,
            senders,
            *write_kernels,
        ]

    semaphores = (
        [fp.semaphore_descriptor(0, pw_set)]
        + [fp.semaphore_descriptor(sem, ft_set) for sem in gr_fold.PARTIALS_SEMAPHORES]
        + [
            fp.semaphore_descriptor(s_scratch, ps_set),
            fp.semaphore_descriptor(gr_fold.FRONT_STATS_READY, p_set),
            fp.semaphore_descriptor(RECIP_READY, pw_set),
            fp.semaphore_descriptor(PROD_READY, w_set),
        ]
        + ([fp.semaphore_descriptor(RESIDUAL_LANDED, land_set)] if write is not None else [])
    )
    phases = [
        gr_fold.Transport(
            gathered_stats,
            gathered_stats,
            CB_SSCRATCH,
            B,
            gr_fold.SOURCE_PRODUCERS,
            "stats",
            transports,
            semaphore_ids=(p_go, s_scratch, p_done),
            consumers=tuple(noc[(c.x, c.y)] for c in producers),
            consumer_sem=gr_fold.FRONT_STATS_READY,
        ),
        gr_fold.Transport(
            gathered,
            gathered,
            gr_fold.PARTIALS_SCRATCH_CB,
            PT,
            gr_fold.SOURCE_PRODUCERS,
            "partials",
            transports,
            semaphore_ids=gr_fold.PARTIALS_SEMAPHORES,
            page_strides=(1, PT),
        ),
    ]
    return gr_fold.transport_mesh_program(mesh, phases, semaphores=semaphores, cbs=cbs, kernels=kernels, links=links)


def read_front(residual, gamma_rows, down_inject):
    """``gr_read_fused``'s ``read_front`` hook: the front above; the gathered stats stay internal."""

    gathered_stats, normalized, gathered_partials = stats_recip_down_gather(residual, gamma_rows, down_inject)
    ttnn.deallocate(gathered_stats)
    return normalized, gathered_partials


def gr_read_recip_last(module, residual):
    """``gr_read``'s read with this front (two programs per read: the front and ``low_rank_gate``)."""

    return gr_read.gr_read_fused(module, residual, read_front=read_front)


register(
    FusedKernel(
        name=NAME,
        replaces="gr_read's stats, all_gather, normalize_down and all_gather_async as ONE program on the line "
        "transports with the rsqrt applied after the down projection, so the u multicast and the matmul run under the "
        "stats round trip; COMPONENT class, on by default, resolved by the GR module when gr_read is on",
        tolerance=COMPONENT,
        fused=gr_read_recip_last,
        composed=gr_read.gr_read_fused,
        gate=None,  # needs the TP line; tests/test_gr_recip_last_tp_device.py (and the mesh replica against the oracle)
        component_proof="the mesh replica's block input against the CPU oracle on captured residual rows",
    )
)
