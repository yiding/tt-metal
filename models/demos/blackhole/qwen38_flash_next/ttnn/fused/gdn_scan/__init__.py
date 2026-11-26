# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_scan`` (T4b, P6): the fused chunk recurrence (``chunk_gdn_fused``) ported into the model directory, with
``post_cast`` fused into its receivers.

The core op's fused program (ttnn/cpp/.../chunk_gated_delta_rule/device/chunk_gdn_fused_program_factory.cpp) is one
program of two disjoint core sets: PRODUCER cores compute every (head, chunk)'s seven state-independent
intermediates (the WY inverse etc.) and hand them over the NoC to the head's NV RECEIVER cores, which carry the
recurrent state in L1 (their CBs) through all the chunks of the call and write the head's V-slice of o and of the final
state. This module builds the same ``ProgramDescriptor`` from Python (``generic_op``) on copies of its kernels
(``kernels/``: the op's files, byte for byte, but for the two marked edits below), with the geometry, placement and
producer map from the op's own host functions (``chunk_gdn_fused_geometry`` / ``_placement`` / ``_pool_home_producers``,
which the op's factory calls too). So for the same inputs the program is the op's, core for core and arg for arg.

The one change (``o_bf16``, the default): the receivers emit ``o`` as bf16 instead of fp32, i.e. ``post_cast`` runs
inside the scan. ``post_cast`` is ``ttnn.typecast(fp32 -> bf16)``: the fp32 o tile unpacked exactly into a 32-bit DEST,
``calculate_typecast_fp32_to_fp16b`` (RNE, low 16 bits cleared), a bf16 pack. The receiver has that same fp32 value in
its DEST right after the o matmuls (the core op packs it to an fp32 CB from there, losslessly), so running the same
SFPU typecast on it before a bf16 pack gives the same bits (kernels/compute/chunk_gdn_math.hpp, ``GDN_O_BF16``). The
writer writes whatever tile size its CB has (unchanged). Nothing else in the recurrence changes: the state never
passes through the cast.

The second change, the per-chunk state decay (``QWEN38_GDN_SCAN_DECAY``). W48 found that the op decayed the fp32 state as
the matmul ``(dl*I) @ S``; the FPU reads fp32 matmul operands with a 10-bit mantissa truncated toward zero, so dl and S
both lost up to 2^-10 every 32 rows, a systematic extra decay that compounds with depth (at 32k the recurrent output
was ~0.09 relative off an fp64 reference, the state of long-memory heads down to ~0.76x). Three forms:

- ``sfpu`` (the default, W49): the core op's current decay, verbatim. The producers hand over dl as exact fp32; the
  receivers unpack S straight into DEST as fp32 (an unpack-to-DEST view CB on the state's memory), scale it by dl on
  the SFPU and accumulate the ``k_dec_t @ v_new`` products onto it (``GDN_SFPU_DECAY``). Exact, and as fast as the
  matmul. Bitwise the core op (``chunk_gdn_fused`` + ``post_cast``) once the op carries the same fix.
- ``split`` (W48): ``dl*I`` built exactly on the producers (``dl_tile_exact``) and applied on the receivers as
  bf16-exact hi parts plus remainders of dl and S (``GDN_SPLIT_DECAY``): error ~0.002, flat over the depth, ~2.8x the
  scan time.
- ``matmul``: the op's old ``(dl*I) @ S`` arithmetic (bitwise the op before the fix).

tests/test_gdn_scan_device.py holds the port bitwise to the core op under the default and every form to an fp64
serial recurrence. TP2 / TP1 shapes; the caller (``gdn_body.span_body``) runs it once per span of passes.
"""

from __future__ import annotations

import os
import struct

import ttnn

from .. import program as fp

NAME = "gdn_scan"
TILE = 32
BF16, FP32 = ttnn.bfloat16, ttnn.float32
_T = ttnn._ttnn.operations.transformer

KERNELS = {
    "prep_reader": fp.kernel_source(NAME, "dataflow/reader_chunk_gdn_prep.cpp"),
    "prep_compute": fp.kernel_source(NAME, "compute/chunk_gdn_prep.cpp"),
    "fused_writer": fp.kernel_source(NAME, "dataflow/writer_chunk_gdn_fused.cpp"),
    "receiver_reader": fp.kernel_source(NAME, "dataflow/reader_chunk_gdn_scan.cpp"),
    "scan_compute": fp.kernel_source(NAME, "compute/chunk_gdn_scan.cpp"),
    "scan_writer": fp.kernel_source(NAME, "dataflow/writer_chunk_gdn_scan.cpp"),
}

# chunk_gdn_handoff.hpp
CB_TINV, CB_VBETA, CB_NKD, CB_QDECAY, CB_INTRA, CB_DL, CB_KDEC_T, CB_U = 13, 14, 18, 19, 20, 22, 24, 17
MASK_TILES = 3
SEM_READY, SEM_INIT, SEM_VALID, MAX_SEMAPHORES = 0, 1, 2, 16
HANDOFF_TAG = 0x47444E00 | 1
# the factory's fcb:: plan (producer-only, receiver-only and shared indices)
CB_Q, CB_K, CB_V, CB_G, CB_BETA, CB_EYE, CB_TRIL, CB_ONES = 0, 1, 2, 3, 4, 5, 6, 7
CB_S, CB_DECAY, CB_DECAY_EXP, CB_DECAYFAC, CB_LMASK, CB_KBETA = 8, 9, 10, 11, 12, 15
CB_VNEW, CB_OUT, CB_KDEC, CB_S2, CB_OINTER, CB_SUPD, CB_STMP, CB_FINAL = 11, 16, 16, 21, 23, 25, 26, 27
CB_SCR1, CB_SCR2, CB_SCR3, CB_S3 = 28, 29, 30, 31
# kickoff staggering (cycles), as the factory
PRODUCER_KICKOFF_STAGGER = 4050
RECEIVER_KICKOFF_WAIT = 5400
QK_EPS = 1e-6


# How the receivers apply the per-chunk state decay (module docstring): "sfpu" (W49, the default; the core op's form),
# "split" (W48) or "matmul" (the op's old arithmetic).
DECAY_ENV = "QWEN38_GDN_SCAN_DECAY"
DECAY_MODES = ("sfpu", "split", "matmul")
DEFAULT_DECAY = "sfpu"
# the split's receiver-only CBs (producer-only indices on the producer cores): S_lo ping-pong, dl hi / lo
CB_LO2, CB_LO3, CB_DLHI, CB_DLLO = 0, 1, 2, 3
# the sfpu decay's unpack-to-DEST view of the state (chunk_gdn_handoff.hpp kCbStateView): a second index on the
# receivers' cb_S memory (the producers' stmp index on the producer cores)
CB_SVIEW = 26


def decay_mode(environ=None) -> str:
    environ = os.environ if environ is None else environ
    raw = str(environ.get(DECAY_ENV, DEFAULT_DECAY)).strip().lower() or DEFAULT_DECAY
    if raw in ("core", "off", "0"):
        raw = "matmul"
    if raw not in DECAY_MODES:
        raise ValueError(f"{DECAY_ENV} must be one of {', '.join(DECAY_MODES)}, got {raw!r}")
    return raw


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


class Geometry:
    """The op's resolved fused geometry for (grid, BH, NC, Vt) with nothing pinned (``chunk_gdn_device_operation.cpp``'s
    attrs resolution): receivers per head, producers (per head, or the pool size), placement, hand-off depth and the
    pool extras' share, plus the core map."""

    __slots__ = ("nv", "np", "placement", "nbuf", "num", "den", "nph", "nx", "receivers", "producers")

    def __init__(self, grid_x: int, grid_y: int, heads: int, chunks: int, v_tiles: int, fixed_nv=0, fixed_nbuf=0):
        nv, np_, placement, nbuf, _t_fused, _t_phased, _pays, extra_num = _T.chunk_gdn_fused_geometry(
            grid_x, grid_y, heads, chunks, v_tiles, fixed_nv=int(fixed_nv), fixed_nbuf=int(fixed_nbuf)
        )
        if nv < 1:
            raise ValueError(f"no fused chunk_gdn geometry fits {heads} heads on a {grid_x}x{grid_y} grid")
        self.nv, self.np, self.nbuf = int(nv), int(np_), int(nbuf)
        self.num, self.den = 0, 1
        if placement == 2:
            self.placement = 2
            self.nph = int(_T.chunk_gdn_fused_pool_home_producers(grid_x, grid_y, heads, self.nv, self.np))
            self.nx = self.np - heads * self.nph if self.nph >= 1 else 0
            if self.nx >= 1:
                self.num, self.den = int(extra_num), self.np
        else:
            row_local = _T.chunk_gdn_fused_row_local_feasible(grid_x, grid_y, heads, self.nv, self.np)
            self.placement = 1 if row_local else 0
            self.nph, self.nx = self.np, 0
        receivers, producers = _T.chunk_gdn_fused_placement(grid_x, grid_y, heads, self.nv, self.np, self.placement)
        self.receivers = [ttnn.CoreCoord(int(x), int(y)) for x, y in receivers]
        self.producers = [ttnn.CoreCoord(int(x), int(y)) for x, y in producers]


def _rectangles(cores) -> list[tuple[int, int, int, int]]:
    """Logical cores as few (x0, y0, x1, y1) rectangles: per row the runs of consecutive columns, then runs with the
    same columns on consecutive rows merged (what the op's CoreRangeSet(Span<CoreCoord>) does, near enough: the
    rectangles only decide how the dispatcher multicasts the binaries)."""

    rows: dict[int, list[int]] = {}
    for core in cores:
        rows.setdefault(int(core.y), []).append(int(core.x))
    runs = []
    for y in sorted(rows):
        xs = sorted(set(rows[y]))
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            runs.append([start, y, prev, y])
            if x is not None:
                start = prev = x
    merged: list[list[int]] = []
    for run in runs:
        for rect in merged:
            if rect[0] == run[0] and rect[2] == run[2] and rect[3] + 1 == run[1]:
                rect[3] = run[3]
                break
        else:
            merged.append(run)
    return [tuple(r) for r in merged]


def _core_set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)) for x0, y0, x1, y1 in _rectangles(cores)]
    )


def run(
    q_c, k_c, v, g, beta, eye, tril, ones, masks, initial_state, o, final_state, *, scale: float, o_bf16=True, nv=0, nbuf=0,
    decay=None,
):
    """One fused scan launch: ``q_c`` / ``k_c`` ``[H, NC, 32, 128]`` bf16 (q scaled, both normalized), ``v`` the flat
    token-major ``[1, T, H * 128]`` bf16 view, ``g`` / ``beta`` ``[1, T, H]`` fp32, the four chunk constant tiles,
    ``initial_state`` ``[H, 128, 128]`` fp32. Outputs (pre-allocated): ``o`` ``[H, NC, 32, 128]`` (bf16 with
    ``o_bf16``: the post_cast bits; else fp32) and ``final_state`` ``[H, 128, 128]`` fp32, which may be
    ``initial_state`` itself (each receiver reads its V-slice of the initial state once at its start and writes the
    same slice of the final state at its end). ``nv`` / ``nbuf`` pin the receivers per head / the hand-off depth in the
    op's geometry model (0: the model's pick, what the op runs): scheduling only, the arithmetic per tile is the same.
    ``decay``: "sfpu" / "split" / "matmul" (None: ``QWEN38_GDN_SCAN_DECAY``, default sfpu)."""

    heads, chunks, chunk_rows, key_dim = (int(d) for d in q_c.shape)
    if chunk_rows != TILE:
        raise ValueError(f"gdn_scan takes 32-row chunks, got {q_c.shape}")
    rows = chunks * TILE
    val_dim = int(v.shape[-1]) // heads
    if tuple(v.shape) != (1, rows, heads * val_dim) or tuple(g.shape) != (1, rows, heads):
        raise ValueError(f"gdn_scan v / g must be [1, {rows}, H*V] / [1, {rows}, H], got {v.shape} / {g.shape}")
    o_dtype = BF16 if o_bf16 else FP32
    if tuple(o.shape) != (heads, chunks, TILE, val_dim) or o.dtype != o_dtype:
        raise ValueError(f"gdn_scan o must be {o_dtype} [{heads}, {chunks}, 32, {val_dim}], got {o.dtype} {o.shape}")
    Vt = val_dim // TILE
    tensors = (q_c, k_c, v, g, beta, initial_state, o, final_state)
    accessors = tuple(tuple(fp.accessor_args(t)) for t in tensors)
    key = ("gdn_scan", heads, chunks, key_dim // TILE, Vt, bool(o_bf16), _bits(scale), g.dtype, beta.dtype, accessors)
    decay = decay_mode() if decay is None else decay_mode({DECAY_ENV: decay})
    key += (int(nv), int(nbuf), decay)
    io = [q_c, k_c, v, g, beta, eye, tril, ones, masks, initial_state, o]
    if final_state.buffer_address() != initial_state.buffer_address():
        io.append(final_state)

    def build(*args):
        return _program(
            *args, heads=heads, chunks=chunks, Kt=key_dim // TILE, Vt=Vt, o_bf16=o_bf16, scale=scale,
            g_dtype=g.dtype, beta_dtype=beta.dtype, accessors=accessors, fixed_nv=nv, fixed_nbuf=nbuf, decay=decay,
        )

    fp.launch(key, build, tensors, io=io)
    return o, final_state


def _program(
    q_c, k_c, v, g, beta, initial_state, o, final_state, *, heads, chunks, Kt, Vt, o_bf16, scale, g_dtype, beta_dtype,
    accessors, fixed_nv, fixed_nbuf, decay="sfpu"
):
    """The program (the geometry from the op's host oracles, the CBs, semaphores, compile-time args, the producer /
    head tables and the per-core runtime args); built once per key by ``fp.launch``, which writes the addresses of a
    launch into it."""

    mesh = q_c.device()
    Ct = 1
    rows = chunks * TILE
    o_dtype = BF16 if o_bf16 else FP32
    split, sfpu = decay == "split", decay == "sfpu"
    acc_q, acc_k, acc_v, acc_g, acc_beta, acc_s0, acc_o, acc_final = (list(a) for a in accessors)
    grid = mesh.compute_with_storage_grid_size()
    geo = Geometry(grid.x, grid.y, heads, chunks, Vt, fixed_nv, fixed_nbuf)
    NV, nbuf = geo.nv, geo.nbuf
    Vtl = Vt // NV
    rcv_cores, prod_cores = geo.receivers, geo.producers
    P = len(prod_cores)
    rcv_set, prod_set = _core_set(rcv_cores), _core_set(prod_cores)
    union_set = _core_set([*rcv_cores, *prod_cores])

    cc, ck, cv, kc = Ct * Ct, Ct * Kt, Ct * Vt, Kt * Ct
    cvl, kvl = Ct * Vtl, Kt * Vtl
    fp32_tile = fp.TILE_BYTES[FP32]
    cbs = []

    def add(on, index, tiles, nb=1, dtype=FP32):
        size = fp.TILE_BYTES[dtype]
        cbs.append(fp.cb_descriptor(index, dtype, size, tiles * nb, on))

    # (1) the hand-off CBs on the union (same address on both sides), in the factory's order
    add(union_set, CB_VBETA, cv, nbuf)
    add(union_set, CB_NKD, ck, nbuf)
    add(union_set, CB_QDECAY, ck, nbuf)
    add(union_set, CB_INTRA, cc, nbuf)
    add(union_set, CB_KDEC_T, kc, nbuf)
    add(union_set, CB_DL, 1, nbuf)
    add(union_set, CB_TINV, cc, nbuf)
    add(union_set, CB_U, MASK_TILES + 1)
    credit_off = MASK_TILES * fp32_tile
    # (2) producer CBs
    add(prod_set, CB_Q, ck, 2, BF16)
    add(prod_set, CB_K, ck, 2, BF16)
    add(prod_set, CB_V, cv, 2, BF16)
    add(prod_set, CB_G, Ct, 2)
    add(prod_set, CB_BETA, Ct, 2)
    add(prod_set, CB_EYE, cc)
    add(prod_set, CB_TRIL, cc)
    add(prod_set, CB_ONES, cc)
    add(prod_set, CB_S, 1)
    add(prod_set, CB_DECAY, Ct)
    add(prod_set, CB_DECAY_EXP, Ct)
    add(prod_set, CB_DECAYFAC, Ct if sfpu else Ct + 1)  # + dl as its last tile, unless dl has its own CB
    add(prod_set, CB_LMASK, cc)
    add(prod_set, CB_KBETA, ck)
    add(prod_set, CB_KDEC, ck)
    add(prod_set, CB_S2, 1)
    add(prod_set, CB_OINTER, 1)
    add(prod_set, CB_SUPD, ck)
    add(prod_set, CB_STMP, ck)
    add(prod_set, CB_FINAL, 1)
    add(prod_set, CB_SCR1, Ct)
    add(prod_set, CB_SCR2, 1)
    add(prod_set, CB_SCR3, cc)
    add(prod_set, CB_S3, 1)
    # (3) receiver CBs (o: bf16 with the fused cast)
    if sfpu:  # cb_S with the view as a second index on its memory (the op's gdn_add_state_view)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=kvl * fp32_tile,
                core_ranges=rcv_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=index, data_format=FP32, page_size=fp32_tile)
                    for index in (CB_S, CB_SVIEW)
                ],
            )
        )
    else:
        add(rcv_set, CB_S, kvl)
    add(rcv_set, CB_VNEW, cvl)
    add(rcv_set, CB_OUT, cvl, 2, o_dtype)
    add(rcv_set, CB_S2, kvl)
    add(rcv_set, CB_OINTER, cvl)
    add(rcv_set, CB_FINAL, kvl)
    add(rcv_set, CB_EYE, 1)
    add(rcv_set, CB_S3, kvl)
    if split:
        add(rcv_set, CB_LO2, kvl)
        add(rcv_set, CB_LO3, kvl)
        add(rcv_set, CB_DLHI, 1)
        add(rcv_set, CB_DLLO, 1)

    if SEM_VALID + nbuf > MAX_SEMAPHORES:
        raise ValueError(f"gdn_scan: hand-off depth {nbuf} needs too many semaphores")
    semaphores = [fp.semaphore_descriptor(i, union_set, 0) for i in range(SEM_VALID + nbuf)]

    prep_reader_ct = [Ct, Kt, Vt]
    for acc in (acc_q, acc_k, acc_v, acc_g, acc_beta):
        prep_reader_ct.extend(acc)
    prep_reader_ct += [1, 0]  # v flat, q/k head-major
    prep_compute_ct = [Ct, Kt, Vt, 0, _bits(scale), _bits(QK_EPS)]
    fused_writer_ct = [Ct, Kt, Vt, SEM_VALID, SEM_INIT, nbuf, NV, CB_U, credit_off, 1, 0, HANDOFF_TAG]
    ct_scan = [Ct, Kt, Vtl, Vt]
    receiver_ct = [*ct_scan, *acc_s0]
    receiver_ct += [SEM_READY, SEM_VALID, SEM_INIT, CB_U, credit_off, nbuf, HANDOFF_TAG]
    scan_writer_ct = [*ct_scan, *acc_o, *acc_final]

    def xy(core) -> int:
        virtual = mesh.worker_core_from_logical_core(core)
        if virtual.x >= 256 or virtual.y >= 256:
            raise ValueError(f"gdn_scan: virtual core {virtual} does not pack into a byte")
        return int(virtual.x) | (int(virtual.y) << 8)

    head_words = 1 + (NV + 1) // 2
    producer_table = [0] * ((P + 1) // 2)
    for p, core in enumerate(prod_cores):
        producer_table[p // 2] |= xy(core) << (16 * (p % 2))
    items, _owner = _T.chunk_gdn_fused_item_map(heads, chunks, geo.nph, geo.nx, geo.num, geo.den)
    if len(items) != P or sum(len(i) for i in items) != heads * chunks:
        raise RuntimeError("gdn_scan: the producer map does not cover the items exactly once")
    mask_words = (heads + 31) // 32
    head_mask = [[0] * mask_words for _ in range(P)]
    n_init = [0] * heads
    for p, plist in enumerate(items):
        for h, _c in plist:
            if not (head_mask[p][h // 32] >> (h % 32)) & 1:
                head_mask[p][h // 32] |= 1 << (h % 32)
                n_init[h] += 1

    head_table = [0] * (heads * head_words)
    receiver_args, scan_compute_args, scan_writer_args = [], [], []
    for h in range(heads):
        mine = rcv_cores[h * NV : (h + 1) * NV]
        x0, y0 = min(c.x for c in mine), min(c.y for c in mine)
        x1, y1 = max(c.x for c in mine), max(c.y for c in mine)
        if (x1 - x0 + 1) * (y1 - y0 + 1) != NV:
            raise RuntimeError(f"gdn_scan: head {h} receivers are not a dense rectangle")
        # the fused writer runs on NOC_1 (Blackhole's writer NoC): its multicast goes bottom-right -> top-left
        start, end = ttnn.CoreCoord(x1, y1), ttnn.CoreCoord(x0, y0)
        head_table[h * head_words] = xy(start) | (xy(end) << 16)
        for vb, core in enumerate(mine):
            head_table[h * head_words + 1 + vb // 2] |= xy(core) << (16 * (vb % 2))
        for vb, core in enumerate(mine):
            receiver_args.append(
                (
                    core,
                    [
                        h,
                        vb,
                        chunks,
                        0,  # initial state address (launch)
                        n_init[h],
                        RECEIVER_KICKOFF_WAIT,
                        heads,
                        geo.nph,
                        geo.nx,
                        geo.num,
                        geo.den,
                        0,
                    ],
                )
            )
            scan_compute_args.append((core, [chunks]))
            scan_writer_args.append((core, [h, vb, chunks, 0, 0]))

    g_tile, beta_tile = fp.TILE_BYTES[g_dtype], fp.TILE_BYTES[beta_dtype]
    prep_reader_args, prep_compute_args, fused_writer_args = [], [], []
    for p, core in enumerate(prod_cores):
        count = len(items[p])
        first_chunk = items[p][0][1] if count else 0
        prep_reader_args.append(
            (
                core,
                [
                    p,
                    count,
                    0,  # q_c, k_c, v, g, beta addresses (launch)
                    0,
                    0,
                    0,
                    0,
                    chunks,
                    heads,
                    heads,
                    heads,
                    first_chunk * PRODUCER_KICKOFF_STAGGER,
                    geo.nph,
                    geo.nx,
                    geo.num,
                    geo.den,
                    rows,
                    g_tile,
                    beta_tile,
                    0,
                ],
            )
        )
        prep_compute_args.append((core, [count]))
        fused_writer_args.append(
            (core, [p, count, heads, chunks, geo.nph, geo.nx, geo.num, geo.den, *head_mask[p]])
        )

    compute_config = dict(fidelity=ttnn.MathFidelity.HiFi4, fp32_dest=True, approx=False)
    prep_defines = [("GDN_HOIST_RECONFIG", "1"), ("GDN_TINV_SFPU", "1")]  # AUTO on Blackhole at chunk 32
    compute_kernel = lambda src, cores, ct, args, defines: fp.compute_kernel(  # noqa: E731
        src, cores, ct, args, defines, **compute_config
    )
    inputs = [t.buffer_address() for t in (q_c, k_c, v, g, beta)]
    s0, o_addr, final = initial_state.buffer_address(), o.buffer_address(), final_state.buffer_address()
    prep_reader_args = [(core, [*a[:2], *inputs, *a[7:]]) for core, a in prep_reader_args]
    receiver_args = [(core, [*a[:3], s0, *a[4:]]) for core, a in receiver_args]
    scan_writer_args = [(core, [*a[:3], o_addr, final]) for core, a in scan_writer_args]
    if split:
        prep_defines.append(("GDN_EXACT_DL", "1"))  # dl*I to ~2^-19 (the producer's cb_final holds the exact dl)
    if sfpu:
        prep_defines.append(("GDN_SFPU_DECAY", "1"))  # dl as its own exact fp32 tile
    prep_compute = fp.compute_kernel(
        KERNELS["prep_compute"],
        prod_set,
        prep_compute_ct,
        prep_compute_args,
        prep_defines,
        **compute_config,
        unpack_to_dest_fp32=(CB_FINAL,) if split else (),
    )
    fused_writer = fp.writer_kernel(KERNELS["fused_writer"], prod_set, fused_writer_ct, fused_writer_args)
    fused_writer.common_runtime_args = head_table
    scan_defines = [("GDN_O_BF16", "1")] if o_bf16 else []
    if split:
        scan_defines.append(("GDN_SPLIT_DECAY", "1"))
    if sfpu:
        scan_defines.append(("GDN_SFPU_DECAY", "1"))
    scan_compute = fp.compute_kernel(
        KERNELS["scan_compute"],
        rcv_set,
        ct_scan,
        scan_compute_args,
        scan_defines,
        **compute_config,
        unpack_to_dest_fp32=(CB_DL,) if split else (CB_SVIEW,) if sfpu else (),
    )
    # the op builds the prep reader with -Os (kernel-config size under the watcher); KernelBuildOptLevel has no
    # Python binding, so it keeps the default here (a data-movement kernel: no arithmetic)
    receiver = fp.reader_kernel(
        KERNELS["receiver_reader"],
        rcv_set,
        receiver_ct,
        receiver_args,
        defines=[("GDN_FUSED_RECEIVER", "1")],
    )
    receiver.common_runtime_args = producer_table
    kernels = [
        fp.reader_kernel(
            KERNELS["prep_reader"],
            prod_set,
            prep_reader_ct,
            prep_reader_args,
            defines=[("GDN_FUSED_PRODUCER", "1")],
        ),
        prep_compute,
        fused_writer,
        receiver,
        scan_compute,
        fp.writer_kernel(KERNELS["scan_writer"], rcv_set, scan_writer_ct, scan_writer_args),
    ]
    return fp.program_descriptor(kernels, cbs, semaphores)
