# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 head sample (N23): the device draw of tt/sampling.py over the LM head's logits, one program per card.

rows(...)      MODE 0: one draw per logit row (plain decode, the prefill's first token, verify rows, drafts), plus the
               row's S, the drawn token's weight and (verify) the weight of the row's draft; drafts can also copy
               their logit row into the draft-law cache (qcache) for a later residual.
residual(...)  MODE 1: per lane, the residual draw max(0, p - q) at the lane's first rejected row (abuf).

Output per card fp32 [1, 1, O, 16] (face 0; integers as fp32): col 1 token (global), 2/3 S lo24 / hi, 4/5 W(token),
6/7 W(probe). The caller all-gathers it on dim 0; the card merge (pick a card by S) is spec_ctl's or the host's
(`sampling.merge_cards`). Inputs read on the device: lane params `sp` (sampling.SamplingParams.words per lane), the
gathered greedy pairs (row maxima), the draft list (+ pick counter, word 31), int32 position tensors per lane.

With `sample` in NC95_SAMPLER_RUST the kernels are kernels/rows.rs and kernels/residual.rs (rust.py), with the same tile. Rows that
are copied into the qcache stay with the C++ kernel.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KDIR = "models/demos/blackhole/nc95/tt/fused/head_sample/kernels"
READER, WRITER = (f"{KDIR}/{n}.cpp" for n in ("reader", "writer"))
FP32 = ttnn.float32
CORES = int(os.environ.get("NC95_SAMPLE_CORES", "64"))
BATCH = int(os.environ.get("NC95_SAMPLE_BATCH", "8"))
COLS = 16
# I3 stage A, both on by default (bitwise the same integers either way); off = the pre-I3 kernel, line for line:
#   NC95_SAMPLE_LIST=0: the draw rescans the slice instead of walking the kept (column, weight) pairs of the first pass
#     (up to NC95_SAMPLE_LIST_CAP per row and core; past a full list it rescans from the last listed column)
#   NC95_SCAN_LOOP=0: no block prefilter in the scans (kernels/samp_scan.h); the same switch turns head_argmax's off
LIST = os.environ.get("NC95_SAMPLE_LIST", "1") != "0"
LIST_CAP = int(os.environ.get("NC95_SAMPLE_LIST_CAP", "64"))
LOOP = os.environ.get("NC95_SCAN_LOOP", "1") != "0"
ZONES = os.environ.get("NC95_SAMPLE_ZONES", "0") != "0"  # measurement only


def _defines():
    d = [("SAMP_LIST", str(LIST_CAP))] if LIST else []
    d += [("SAMP_LOOP", "1")] if LOOP else []
    return d + ([("SAMP_ZONES", "1")] if ZONES else [])


def _run(mode, lg, pair, sp, drafts, vocab_ar, pos, *, T, B, R, K, domk=0, posm=0, probe=0, qc=None, qcw=0, abuf=None,
         qbuf=None, stats=None, cores=None, qbase=0):
    mesh = lg.device()
    Vc = int(tuple(lg.shape)[-1])
    tp = int(tuple(pair.shape)[0])
    G = Vc // 32
    grid = mesh.compute_with_storage_grid_size()
    N = min(cores or CORES, G, grid.x * grid.y)
    V = T if mode == 0 else 2 * B
    O = T if mode == 0 else B
    assert V <= 16 and O <= 16 and len(pos) == B, (V, O, len(pos), B)
    out = fp.allocate([1, 1, O, COLS], FP32, ttnn.TILE_LAYOUT, mesh)
    why = "rows copied into the qcache" if qcw else "not one draft for each row but the last" if mode == 1 and K != R - 1 else None
    if sampler_rust.select("sample", why):
        from models.demos.blackhole.nc95.tt.fused.head_sample import rust

        assert qbase + B * K <= 8, (qbase, B, K)
        small = (lg, pair, sp, drafts, vocab_ar, pos, out)
        if mode == 0:
            made = rust.rows(*small, B=B, R=R, K=K, chains=bool(domk), probe=bool(probe), cores=N)
        else:
            made = rust.residual(*small, B=B, R=R, qc=qc, abuf=abuf, qbuf=qbuf, stats=stats, cores=N, qbase=qbase)
        fp.run_program(*made)
        out.update_tensor_topology(lg.tensor_topology())
        return out
    cs = resid.cores_for(mesh, N)
    noc = resid.noc_coords(mesh)
    qct = qc if qc is not None else lg
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])
    per, extra = divmod(G, N)
    owner = noc[(cs[0].x, cs[0].y)]
    dummy = sp
    small = [sp.buffer_address(), pair.buffer_address(), drafts.buffer_address(), vocab_ar.buffer_address(),
             (abuf if abuf is not None else dummy).buffer_address(), (qbuf if qbuf is not None else dummy).buffer_address(), (stats if stats is not None else dummy).buffer_address()]
    small += [p.buffer_address() for p in pos]
    small += [int(qbase)]  # N45b: first draft-law slot / qcache row (a lane's B=1 decoder: lane * K)
    assert qbase + B * K <= 8, (qbase, B, K)  # qbuf holds 8 slots (qcache rows stay in face 0)
    r_rt, w_rt, g0 = [], [], 0
    maxng = per + (1 if extra else 0)
    for i, c in enumerate(cs):
        ng = per + (1 if i < extra else 0)
        r_rt.append((c, [lg.buffer_address(), qct.buffer_address(), (abuf if abuf is not None else dummy).buffer_address(), g0, ng,
                         int(qbase)]))
        w_rt.append((c, [out.buffer_address(), qct.buffer_address(), g0, ng, i, *owner, 0] + small))
        g0 += ng
    Bt = min(BATCH, maxng)
    reader = fp.reader_kernel(READER, crs, [mode, T, B, R, K, Bt] + fp.accessor_args(lg) + fp.accessor_args(qct), r_rt)
    ct = [mode, T, B, R, K, Bt, N, tp, Vc, domk, posm, probe, qcw]
    writer = fp.writer_kernel(WRITER, crs, ct + fp.accessor_args(out) + fp.accessor_args(qct), w_rt,
                              defines=_defines())
    O8 = 8 * O * 4
    cbs = [fp.cb_descriptor(0, FP32, V * 128, maxng, crs), fp.cb_descriptor(1, FP32, O8, N, crs),
           fp.cb_descriptor(2, FP32, 4096, 1, crs), fp.cb_descriptor(4, FP32, 1280 + 2 * tp * 1024, 1, crs),
           fp.cb_descriptor(5, FP32, 128, 1, crs)]
    if LIST:
        cbs.append(fp.cb_descriptor(6, FP32, LIST_CAP * 8 * O, 1, crs))
    io = [lg, pair, sp, drafts, vocab_ar, *pos, out]
    for t in (qc, abuf, qbuf, stats):
        if t is not None:
            io.append(t)
    fp.run_program(io, fp.program_descriptor([reader, writer], cbs, [fp.semaphore_descriptor(0, crs)]))
    out.update_tensor_topology(lg.tensor_topology())
    return out


def rows(lg, pair, sp, drafts, vocab_ar, pos, *, B, R, K, draft=False, probe=False, qc=None, cores=None, qbase=0):
    """MODE 0 over lg fp32 [1, 1, T, Vc] (T = B * R rows, lane-major). pos[l]: lane l's int32 position tensor (verify /
    plain: the row-0 position p_l, row r decides the token at p_l + r + 1; draft: the chain position, the token at
    +1 for pick 0 and +2 after). draft: draft domain + chain positions; qc: copy rows into qcache (drafts)."""
    T = int(tuple(lg.shape)[-2])
    assert T == B * R, (T, B, R)
    return _run(0, lg, pair, sp, drafts, vocab_ar, pos, T=T, B=B, R=R, K=K, domk=int(draft), posm=int(draft),
                probe=int(probe), qc=qc, qcw=int(qc is not None), cores=cores, qbase=qbase)


def residual(lg, pair, sp, drafts, vocab_ar, pos, *, B, R, K, qc, abuf, qbuf, stats, cores=None, qbase=0):
    """MODE 1: lg = the verify logits [1, 1, B*R, Vc], pair / stats = the verify's gathered pairs / stats."""
    return _run(1, lg, pair, sp, drafts, vocab_ar, pos, T=int(tuple(lg.shape)[-2]), B=B, R=R, K=K, qc=qc, abuf=abuf,
                qbuf=qbuf, stats=stats, cores=cores, qbase=qbase)
