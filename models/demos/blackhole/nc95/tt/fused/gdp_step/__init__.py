# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fused GDP decode / verify step (N5a): one program per GDP layer call with 1..8 rows.

Inputs (per card, H heads, C = H*(128 + 3*128 + 3*64) conv channels):
  P      bf16 [1, 1, rows, C + 64H]   the qkv | z projection (ops.linear output)
  db     bf16 [1, 1, rows, 32*dbt]    decay (H) | beta (3H) logits
  win    bf16 [1, 1, 3, C]            conv window (rows 0..2 = the last three conv inputs), updated in place
  taps   4 x bf16 [1, 1, 1, C]        depthwise conv taps
  gc     fp32 [1, 1, 32, 64]          tile 0: dt_bias at the decay columns (rows replicated), tile 1: -exp(A_log)
  o_norm fp32 [1, 1, 1, 64H]
  S      fp32 [1, H, 128, 64]         state S^T (dk rows, dv columns), updated in place
Outputs: out bf16 [1, 1, rows, 64H] (the gated RMS norm, wo's input); with `snap` / `hist` (a verify): snap fp32
[R >= rows, H, 128, 64] (state after each row) and hist bf16 [1, 1, R + 3, C] (rows 0..rows+2 = window | rows).
NC95_GDP_STEP_RUST=1 (default 0): the kernel in safe Rust (rust.py, kernels/step.rs) for the served form.
One value head per core, or (N19, NC95_GDP_DVS=2, default) per two cores, one dv tile each (compute.cpp has the math).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused.gdp_step import rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/gdp_step/kernels"
READER, COMPUTE, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "compute", "writer"))
BF16, FP32 = ttnn.bfloat16, ttnn.float32
MAX_ROWS = 8
# N19: each head's dv tiles over DVS cores (kernels/cbs.h Split; 1 = one core per head, 2 = one dv tile per core);
# bitwise either way. GDP_DEBUG diagnostics need 1.
DVS = int(os.environ.get("NC95_GDP_DVS", "2"))
# N47 (kernels/gdp_qk_once.h): each head's q / k prologue once per dv pair, the halves exchanging their normalised
# rows (bitwise). NC95_GDP_QKW=xfer (default) | none (each half does all 16 q / k tiles, the N19 form). Needs dvs 2.


# Window padding (2026-12-25, padding audit): the writer zeroes the scratch tile's rows 3..31 before the window write,
# so the window tensor's tile padding is zero rather than L1 leftovers (writer only, kernels/writer.cpp
# GDP_WIN_PAD_ZERO). Bitwise on every live row (win_pad_check); no environment switch. WIN_PAD_ZERO = False only for
# the check tools (the 916bb15e writer).
WIN_PAD_ZERO = True


# padding audit check builds only (NC95_GDP_LEAK_TEST): the address the planted leak reads its zero line from, chosen
# once per buffer type at the first build and fixed (every call and every trace recording reads the same address):
# the middle of the largest free block of DRAM (2) or L1 (3), bank 0: tensors take DRAM bottom-up, program binaries
# top-down (the top page was taken by the leak build's own binary on the simulator, leaksim 21:55), L1 buffers
# top-down and circular buffers from the bottom. Nothing is allocated there: it is free memory, which only a fill
# reaches (the gate records, per fill, that it was free and filled).
LEAK_ADDR = {}


_OFFSET = {}


def table_offset(mesh, buffer_type) -> int:
    """get_memory_view's block table lists bank-relative addresses, Tensor.buffer_address() absolute ones: the offset,
    from one scratch tile's new table block (as tt/residency.table_offset; the scratch is freed again)"""
    key = (id(mesh), str(buffer_type))
    if key not in _OFFSET:
        def used():
            v = ttnn.get_memory_view(mesh, buffer_type)
            return {(int(b["address"]), int(b["size"])) for b in v.block_table if b.get("allocated") == "yes"}

        mc = ttnn.DRAM_MEMORY_CONFIG if buffer_type == ttnn.BufferType.DRAM else ttnn.L1_MEMORY_CONFIG
        before = used()
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, mc)
        new = sorted(used() - before)
        addr = int(ttnn.get_device_tensors(t)[0].buffer_address())
        ttnn.deallocate(t)
        if len(new) != 1:
            raise RuntimeError(f"gdp_step: table offset: {len(new)} new blocks for one scratch tile")
        _OFFSET[key] = addr - new[0][0]
    return _OFFSET[key]


def free_blocks(mesh, buffer_type) -> list:
    """the allocator's free blocks [(address, size)] (bytes per bank; TABLE addresses, see table_offset) of one buffer
    type, ascending"""
    v = ttnn.get_memory_view(mesh, buffer_type)
    out = [(int(b["address"]), int(b["size"])) for b in v.block_table if b.get("allocated") == "no"]
    return sorted(out)


def leak_addr(mesh, mode: str) -> int:
    """the planted leak's fixed absolute address (see LEAK_ADDR; the table address + table_offset)"""
    if mode not in LEAK_ADDR:
        page = 2048
        bt = ttnn.BufferType.DRAM if mode == "2" else ttnn.BufferType.L1
        a, n = max(free_blocks(mesh, bt), key=lambda b: b[1])
        addr = (a + n // 2) // page * page
        assert addr >= a and addr + page <= a + n, (mode, a, n, addr)
        bt = ttnn.BufferType.DRAM if mode == "2" else ttnn.BufferType.L1
        off = table_offset(mesh, bt)
        assert any(b <= addr and addr + page <= b + m for b, m in free_blocks(mesh, bt))
        LEAK_ADDR[mode] = addr + off
        print(f"nc95 gdp_step: planted leak {mode} reads {'DRAM' if mode == '2' else 'L1'} bank 0 at {addr + off:#x}"
              f" (table {addr:#x}, offset {off:#x}; free block {a:#x} + {n})", flush=True)
    return LEAK_ADDR[mode]


def pad_defines() -> list:
    return [("GDP_WIN_PAD_ZERO", "1")] if WIN_PAD_ZERO else []


def qk_split() -> bool:
    v = os.environ.get("NC95_GDP_QKW", "xfer")
    if v not in ("xfer", "none"):
        raise ValueError(f"NC95_GDP_QKW={v!r}: xfer (default) or none")
    return v == "xfer"


def cb_table(rows: int, dbt: int, dvs: int = 1):
    """(index, dtype, pages) of every CB (kernels/cbs.h) for a dv split of dvs cores per head."""
    dvl = 2 // dvs
    ct, stl = 16 + 3 * dvl, 4 * dvl
    return (
        (0, BF16, ct),  # P
        (1, BF16, 3 * ct),  # SLOT
        (2, BF16, 4 * ct),  # TAP
        (3, BF16, dvl),  # Z
        (4, BF16, dbt),  # DB
        (5, FP32, 2),  # GC
        (6, FP32, dvl),  # W
        (7, FP32, stl),  # STATE
        (8, BF16, rows),  # MASK
        (9, FP32, 1),  # ONE
        (10, BF16, ct),  # X3
        (11, FP32, 4),  # QC
        (12, FP32, 12),  # KC
        (13, FP32, 3 * dvl),  # V
        (14, FP32, 1),  # SQH
        (15, FP32, 1),  # SQL
        (16, BF16, 1),  # ZERO
        (18, FP32, 1),  # RSF
        (19, FP32, 4),  # QH
        (20, FP32, 4),  # QL
        (21, FP32, 12),  # KH
        (22, FP32, 12),  # KL
        (23, FP32, 12),  # KTH
        (24, FP32, 12),  # KTL
        (25, FP32, 1 + dbt),  # GALL
        (26, FP32, stl),  # SA
        (27, FP32, stl),  # SB
        (28, FP32, stl),  # SH
        (29, FP32, stl),  # SL
        (30, FP32, dvl),  # VREAD
        (31, FP32, dvl),  # DH
        (32, FP32, dvl),  # DL
        (33, FP32, 2 * dvl),  # OACC
        (34, FP32, 2),  # G (both halves' g tiles)
        (35, FP32, dvl),  # WF
        (36, FP32, 2 * stl),  # OUTS
        (37, BF16, dvl),  # OUT
        (38, BF16, ct),  # WSCR
    ) + (((40, FP32, dvl),) if dvs == 2 else ())  # GX


# CBs unpacked to DST as exact fp32 by copy_tile (never FPU operands)
FP32_COPY_CBS = (5, 7, 11, 12, 13, 18, 25, 26, 27, 30, 33, 34, 35)


def cores_for(heads: int, grid=None):
    """core of program slot h: 8 wide (the N13 layout, unchanged while it fits the grid's rows: B <= 3 lanes x 12 heads
    x dvs 2 = 72 cores on 9 rows); wider programs (N54 S3b: B=4 is 96 cores, which 8 wide would put on rows up to 11)
    lay out over the full grid width. grid: the compute grid (x, y); None = the 8-wide layout unchecked."""
    w = 8
    if grid is not None:
        gx, gy = int(grid.x), int(grid.y)
        assert heads <= gx * gy, f"gdp_step: {heads} cores > the {gx} x {gy} grid"
        if -(-heads // 8) > gy:
            w = gx
    return [ttnn.CoreCoord(h % w, h // w) for h in range(heads)]


def _lanes(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def run(P, db, win, taps, gc, o_norm, S, *, heads: int, rows: int, snap=None, hist=None, out=None, shard=None,
        fold=None):
    """One fused GDP step over `rows` rows; returns out. `snap` and `hist` together make it a verify.

    N13 lanes mode: win, S (and snap, hist) given as lists of B per-lane states; P / db then hold B x rows rows
    (lane-major: lane l = rows l*rows..), lane l's heads run on their own cores (B x heads cores) against lane l's
    state and write output rows l*rows.. . Per lane the arithmetic is the B=1 program's on the same rows (bitwise).

    shard (N29): an L1 width-sharded memory config (wo's DRAM-sharded activation layout): the output tiles are also
    written there; returns (out, shard tensor).

    fold (N29, verify only): (abuf, words): the commit of the previous verify folded into this one. Lane l's accepted
    row is abuf word words[l] (tt/fused/spec_ctl); when it is < rows - 1 the state is read from snapshot a and the
    window from history rows a+1..a+3 (what gdp_commit would have written first; the history is the previous verify's,
    same rows). Exact."""
    mesh = P.device()
    wins, Ss = _lanes(win), _lanes(S)
    B = len(wins)
    assert 1 <= rows <= MAX_ROWS and len(Ss) == B
    assert B == 1 or B * rows <= 16, (B, rows)  # lanes' rows inside the top faces (reader / writer row moves)
    verify = snap is not None
    assert (hist is not None) == verify
    snaps, hists = (_lanes(snap), _lanes(hist)) if verify else (Ss, wins)
    if fold is not None:
        assert verify and len(fold[1]) == B, (verify, fold)
        for sn, hi in zip(snaps, hists):
            assert int(tuple(sn.shape)[0]) == rows and int(tuple(hi.shape)[-2]) == rows + 3, (sn.shape, hi.shape, rows)
    assert len(snaps) == B and len(hists) == B
    H, dk, dv, nh = heads, 128, 64, 3
    nq, nk, nv = H * dk, H * nh * dk, H * nh * dv
    C = nq + nk + nv
    dbt = int(tuple(db.padded_shape)[-1]) // 32
    assert int(tuple(P.shape)[-2]) == B * rows, (P.shape, B, rows)
    if out is None:
        out = fp.allocate([1, 1, B * rows, H * dv], BF16, ttnn.TILE_LAYOUT, mesh)
    sh_rt, sht = [0, 1, 0], None
    if shard is not None:
        from models.demos.blackhole.nc95.tt.fused import resid as _r

        spec = shard.shard_spec
        sw = int(spec.shape[1])
        assert shard.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and int(spec.shape[0]) == 32 and sw % 32 == 0
        scs = [c for rg in spec.grid.ranges() for c in _r._range_cores(rg)]
        assert len(scs) * sw == H * 64, (len(scs), sw, H)
        sht = fp.allocate([1, 1, B * rows, H * 64], BF16, ttnn.TILE_LAYOUT, mesh, shard)
        nmap = _r.noc_coords(mesh)
        sh_rt = [sht.buffer_address(), sw // 32, len(scs)] + [v for c in scs for v in nmap[(c.x, c.y)]]
    debug = os.environ.get("NC95_GDP_DEBUG") == "1"
    dvs = 1 if debug else DVS
    cores = cores_for(B * H * dvs, mesh.compute_with_storage_grid_size())
    if rust.select(dvs=dvs, split=qk_split() and dvs == 2, win_pad_zero=WIN_PAD_ZERO):
        desc = rust.program(P, db, wins, taps, gc, o_norm, Ss, heads=H, rows=rows, snaps=snaps, hists=hists, out=out,
                            shard=sht, fold=fold, verify=verify, cores=cores, mesh=mesh)
        return _launch(P, db, wins, taps, gc, o_norm, Ss, snaps, hists, verify, fold, out, sht, desc)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    def cols(h):
        return h * 4, nq // 32 + h * 12, (nq + nk) // 32 + h * 6, C // 32 + h * 2

    r_cta = [rows, dbt, H, dvs]
    for t in (P, wins[0], *taps, db, gc, o_norm, Ss[0], snaps[0], hists[0]):
        r_cta += fp.accessor_args(t)
    r_cta.append(int(fold is not None))
    w_cta = [rows, H, int(verify), dvs]
    for t in (wins[0], Ss[0], snaps[0], hists[0], out):
        w_cta += fp.accessor_args(t)
    w_cta.append(sh_rt[2])  # N29: the shard core count (the runtime-arg count differs: its own program)

    def r_addr(l):
        return [P.buffer_address(), wins[l].buffer_address(), *(t.buffer_address() for t in taps), db.buffer_address(),
                gc.buffer_address(), o_norm.buffer_address(), Ss[l].buffer_address()]

    def w_addr(l):
        return [wins[l].buffer_address(), Ss[l].buffer_address(), snaps[l].buffer_address(), hists[l].buffer_address(),
                out.buffer_address()]

    # core i: (lane, head, dv half), i = (lane * H + head) * dvs + half
    lhd = [(i // (H * dvs), (i // dvs) % H, i % dvs) for i in range(B * H * dvs)]
    defines = [("INP_FLOAT32", "1")]
    if os.environ.get("NC95_GDP_SPLIT_MASK"):
        defines.append(("GDP_SPLIT_MASK", os.environ["NC95_GDP_SPLIT_MASK"]))
    if debug:
        defines.append(("GDP_DEBUG", "1"))
    if os.environ.get("NC95_GDP_ZONES") == "1":  # DP12 measurement only: compute profiler zones (kernels/gdp_zone.h)
        defines.append(("GDP_ZONES", "1"))
    if os.environ.get("NC95_GDP_READ_ZONES") == "1":  # rb1 measurement only: per-group read ids + zones (reader.cpp)
        defines.append(("GDP_READ_ZONES", "1"))
    if os.environ.get("NC95_GDP_POISON_GALL") == "1":  # N44 check build only: the gate tiles no core reads -> NaN
        defines.append(("GDP_POISON_GALL", "1"))
    leak = os.environ.get("NC95_GDP_LEAK_TEST", "0")  # padding audit check builds only: a planted leak (reader.cpp)
    leak_at = None
    if leak in ("1", "2", "3"):  # 1: the zero line keeps L1 leftovers; 2 / 3: read from free DRAM / L1 (leak_addr)
        defines.append(("GDP_LEAK_TEST", leak))
        if leak in ("2", "3"):
            leak_at = leak_addr(mesh, leak)
    elif leak != "0":
        raise ValueError(f"NC95_GDP_LEAK_TEST={leak!r}: 0, 1, 2 or 3")
    split = qk_split() and dvs == 2  # N47
    if split:
        defines.append(("GDP_QK_SPLIT", "1"))
    noc = None
    if B > 1 or dvs > 1:
        from models.demos.blackhole.nc95.tt.fused import resid

        noc = resid.noc_coords(mesh)

    def xy(l, h, d):  # (noc0 x, y, noc1 x, y) of core (lane, head, half)
        c = cores[(l * H + h) * dvs + d]
        return noc[(c.x, c.y)]

    zero4 = (0, 0, 0, 0)

    def fold_rt(l, h, d):  # N29: abuf, word, R, snap, hist; the other half's core
        f = [fold[0].buffer_address(), int(fold[1][l]), rows] if fold is not None else [0, 0, 0]
        return f + [snaps[l].buffer_address(), hists[l].buffer_address(), *(xy(l, h, 1 - d) if dvs > 1 else zero4)]

    reader = fp.reader_kernel(READER, crs, r_cta,
                              [(c, [*r_addr(l), h, *cols(h), l * rows, d, *fold_rt(l, h, d),
                                    *([leak_at] if leak_at is not None else [])])
                               for (l, h, d), c in zip(lhd, cores)],
                              defines)
    writer = fp.writer_kernel(
        WRITER, crs, w_cta,
        [(c, [*w_addr(l), h, *cols(h)[:3], l * rows, B, *(xy(0, h, d) if B > 1 else zero4), d,
              *(xy(l, h, 1 - d) if dvs > 1 else zero4), *sh_rt]) for (l, h, d), c in zip(lhd, cores)],
        defines + pad_defines())
    compute = fp.compute_kernel(COMPUTE, crs, [rows, dbt, H, dvs], [(c, [h, d]) for (l, h, d), c in zip(lhd, cores)],
                                defines=defines, fp32_dest=True, unpack_to_dest_fp32=FP32_COPY_CBS)
    cbs = [fp.cb_descriptor(i, dt, fp.TILE_BYTES[dt], n, crs) for i, dt, n in cb_table(rows, dbt, dvs)]
    sems = []
    if B > 1:  # lanes mode: the lane-0 cores' receive buffer for the other lanes' output rows + its arrival count
        cbs.append(fp.cb_descriptor(39, BF16, fp.TILE_BYTES[BF16], 2 // dvs, crs))
    if B > 1 or dvs > 1:  # semaphore 0: lanes arrivals; semaphore 1: the dv halves' g hand-off
        sems += [fp.semaphore_descriptor(i, crs) for i in (0, 1, 2)]  # 2 (N29): half 1's window reads landed
    if split:  # N47: semaphore 3 (the other half's q / k rows landed), CB 41 (the compute's token)
        sems.append(fp.semaphore_descriptor(3, crs))
        cbs.append(fp.cb_descriptor(41, BF16, fp.TILE_BYTES[BF16], 1, crs))
    desc = fp.program_descriptor([reader, writer, compute], cbs, sems)
    return _launch(P, db, wins, taps, gc, o_norm, Ss, snaps, hists, verify, fold, out, sht, desc)


def _launch(P, db, wins, taps, gc, o_norm, Ss, snaps, hists, verify, fold, out, sht, desc):
    io = [P, db, *wins, *taps, gc, o_norm, *Ss] + ([*snaps, *hists] if verify else []) + ([fold[0]] if fold is not None else []) + [out] + ([sht] if sht is not None else [])
    fp.run_program(io, desc)
    out.update_tensor_topology(P.tensor_topology())
    if sht is not None:
        sht.update_tensor_topology(P.tensor_topology())
        return out, sht
    return out
