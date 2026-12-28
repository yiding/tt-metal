# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 head sample (N23): the device draw of tt/sampling.py over the LM head's logits, one program per card.

rows(...)      one draw per logit row (plain decode, the prefill's first token, verify rows, drafts), plus the
               row's S, the drawn token's weight and (verify) the weight of the row's draft; drafts can also copy
               their logit row into the draft-law cache (qcache) for a later residual.
residual(...)  per lane, the residual draw max(0, p - q) at the lane's first rejected row (abuf).

Output per card fp32 [1, 1, O, 16] (face 0; integers as fp32): col 1 token (global), 2/3 S lo24 / hi, 4/5 W(token),
6/7 W(probe). The caller all-gathers it on dim 0; the card merge (pick a card by S) is spec_ctl's or the host's
(`sampling.merge_cards`). Inputs read on the device: lane params `sp` (sampling.SamplingParams.words per lane), the
gathered greedy pairs (row maxima), the draft list (+ pick counter, word 31), int32 position tensors per lane.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused.head_sample import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

FP32 = ttnn.float32
CORES = int(os.environ.get("NC95_SAMPLE_CORES", "64"))
COLS = 16


def _run(residual: bool, lg, pair, sp, drafts, vocab_ar, pos, *, B, R, K, draft=False, probe=False, qc=None, abuf=None, qbuf=None, stats=None, cores=None, qbase=0):
    mesh = lg.device()
    T, Vc = (int(v) for v in tuple(lg.shape)[-2:])
    grid = mesh.compute_with_storage_grid_size()
    N = min(cores or CORES, Vc // 32, grid.x * grid.y)
    V, O = (2 * B, B) if residual else (T, T)  # rows a core reads, rows of the output
    assert V <= 16 and O <= 16 and len(pos) == B, (V, O, len(pos), B)
    assert qbase + B * K <= 8, (qbase, B, K)  # qbuf holds 8 slots (qcache rows stay in face 0)
    refuse("head_sample", f"{K} drafts for {R} rows, not one for each but the last" if residual and K != R - 1 else None)
    out = fp.allocate([1, 1, O, COLS], FP32, ttnn.TILE_LAYOUT, mesh)
    given = (lg, pair, sp, drafts, vocab_ar, pos, out)
    if residual:
        made = rust.residual(*given, B=B, R=R, qc=qc, abuf=abuf, qbuf=qbuf, stats=stats, cores=N, qbase=qbase)
    else:
        made = rust.rows(*given, B=B, R=R, K=K, chains=draft, probe=probe, qc=qc, cores=N, qbase=qbase)
    fp.run_program(*made)
    out.update_tensor_topology(lg.tensor_topology())
    return out


def rows(lg, pair, sp, drafts, vocab_ar, pos, *, B, R, K, draft=False, probe=False, qc=None, cores=None, qbase=0):
    """lg fp32 [1, 1, T, Vc] (T = B * R rows, lane-major). pos[l]: lane l's int32 position tensor (verify /
    plain: the row-0 position p_l, row r decides the token at p_l + r + 1; draft: the chain position, the token at
    +1 for pick 0 and +2 after). draft: draft domain + chain positions; qc: copy rows into qcache (drafts)."""
    T = int(tuple(lg.shape)[-2])
    assert T == B * R, (T, B, R)
    return _run(False, lg, pair, sp, drafts, vocab_ar, pos, B=B, R=R, K=K, draft=bool(draft), probe=bool(probe), qc=qc, cores=cores, qbase=qbase)


def residual(lg, pair, sp, drafts, vocab_ar, pos, *, B, R, K, qc, abuf, qbuf, stats, cores=None, qbase=0):
    """lg = the verify logits [1, 1, B*R, Vc], pair / stats = the verify's gathered pairs / stats."""
    return _run(True, lg, pair, sp, drafts, vocab_ar, pos, B=B, R=R, K=K, qc=qc, abuf=abuf, qbuf=qbuf, stats=stats, cores=cores, qbase=qbase)
