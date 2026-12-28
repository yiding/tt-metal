# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 indexed experts (N6c): MoELayer.experts_slots as one program that reads only this card's routed experts.

    h_s = bf16(lat[t(s)] @ w1[e_s]); h_s = bf16(relu(16 tanh(h_s / 16))^2)        (bitwise the composed chain's h)
    acc[t] = sum_j ws[s] * (h_s @ w2[e_s]),  s = t*k + j, valid slots only (ws != 0)

The composed indexed sparse_matmul runs every slot, off-card slots as local expert 0 with weight 0 (10 experts' weights
per call); here a slot with weight 0 reads nothing, and (N20) the slots of one expert share one weight read. Cores: A = HT / nA cores own nA hidden columns each (w1, relu^2), and
send each relu^2'd compact column (row s = slot s) to the LT cores of its k quarter; B = LT * Q cores own (output column
m, k quarter q) (w2 over KQ = HT / Q k tiles); the q > 0 cores send their weighted partial to the q = 0 core of m,
which sums the quarters in order and writes the output. The A cores are B cores 0..NA-1.

lat bf16 [1, 1, T, L] (T <= MAX_ROWS), ids uint16 row-major [1, 1, 1, S], ws fp32 [1, 1, S, 1] (moe_route), w1 bfp4
[1, E, L, H], w2 bfp4 [1, E, H, L] (xlayout.Banked: w1 one-column units, w2 (column, k quarter) units). Returns fp32 [1, 1, T, L] (this card's experts; the tile's
padding rows T..31 are written as zeros).

H 2048: this card has half of the hidden columns of every expert, so ids and ws are the same on both cards and the result is this half's
part of the sum. Then w2's units are (column, half), and two cores read a half of each.
"""

from __future__ import annotations

import ttnn

from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.nc95.tt.fused.experts_idx import rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

FP32 = ttnn.float32
Q = rust.WHOLE // rust.PIECE  # w2's layout: pieces of a column (k quarters); with half experts HALF // PIECE
MAX_ROWS = rust.MAX_ROWS


def run(lat, ids, ws, w1, w2, k: int, clamp: float, rows_out: bool = False, gather: bool = False):
    """rows_out (N39): the output as row-major fp32 [1, 1, T, L] live rows (an all-reduce input, tt/fused/ar_rows).
    gather (N49 / B1 stage 2, TP2, with rows_out): the TP2 all-gather rides in this program (tt/fused/line_gather):
    returns the gathered [2, 1, T, L] row-major, byte for byte ttnn.all_gather(dim 0)'s of the rows_out output."""
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    mesh = lat.device()
    T, L = (int(v) for v in tuple(lat.shape)[-2:])
    H = int(tuple(w1.shape)[-1])
    refuse("experts_idx", rust.unsupported(banked=isinstance(w1, XL.Banked) and isinstance(w2, XL.Banked), rows=T, k=k, L=L, H=H))
    assert tuple(w2.shape)[-2:] == (H, L), (tuple(w1.shape), tuple(w2.shape))
    wide = H // 32
    assert (w1.layout.BW, w1.layout.KS, w1.layout.order, w2.layout.BW, w2.layout.KS, w2.layout.order) == (1, 1, 0, 1, wide // rust.PIECE, 0), (w1.layout, w2.layout)
    N = L // 32 * rust.QUARTERS
    cs = rust.ordered(resid.cores_for(mesh, N), wide)
    assert not gather or rows_out, "gather: the rows form"
    if not gather:
        out = fp.allocate([1, 1, T, L], FP32, ttnn.ROW_MAJOR_LAYOUT if rows_out else ttnn.TILE_LAYOUT, mesh)
        io = dict(latent=lat, w1=w1.t, w2=w2.t, ids=ids, weights=ws, staging=out, out=out)
        fp.run_program([lat, w1.t, w2.t, ids, ws, out], rust.program(io, cs, rust.LINES if rows_out else rust.TILE, clamp, wide=wide))
        out.update_tensor_topology(lat.tensor_topology())
        return out
    from models.demos.blackhole.nc95.tt.fused import line_gather as LG

    assert T <= LG.MAX_ROWS, T
    GH = LG.link_bytes(L)
    assert GH % 128 == 0, GH  # an owner's column tile (128 bytes of a row) never straddles the links
    links = LG.transport_cores(mesh, exclude=cs)
    per_link = [sum(1 for m in range(L // 32) if (m * 128) // GH == lk) for lk in range(LG.LINKS)]
    staging = ttnn.allocate_tensor_on_device(ttnn.Shape([LG.LINKS * T, GH // 4]), FP32, ttnn.ROW_MAJOR_LAYOUT,
                                             mesh, LG.staging_config(links, T, GH))
    out = fp.allocate([2, 1, T, L], FP32, ttnn.ROW_MAJOR_LAYOUT, mesh)
    io = dict(latent=lat, w1=w1.t, w2=w2.t, ids=ids, weights=ws, staging=staging, out=out)

    def build(rank, connections):
        d = rust.program(io, cs, rust.GATHER, clamp, wide=wide, rank=rank, links=links, ready_sem=LG.READY_SEM)
        snd = LG.sender_kernels(mesh, rank, links, staging, out, T=T, H=GH, producers=per_link, connections=connections)
        return fp.program_descriptor([*d.kernels, *snd], list(d.cbs), list(d.semaphores))

    LG.launch(build, [lat, w1.t, w2.t, ids, ws, staging, out],
              ("experts_idx.gather.rust", T, L, k, N, wide, tuple((c.x, c.y) for c in cs)))
    ttnn.deallocate(staging)  # in queue order: the next program to take these L1 bytes runs after this one
    out.update_tensor_topology(lat.tensor_topology())
    return out
