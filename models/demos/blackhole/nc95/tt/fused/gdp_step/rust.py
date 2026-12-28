# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The GDP step's program (kernels/step.rs, safe Rust). The recurrence is another order of the reference's sums (kernels/stages.rs), so
the results are not bit-identical to it; tools/gdp_rust_check.py compares them with float64."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "step.rs")
PROGRAMS = rust_kept.Programs()


def constants(*, rows: int, lanes: int, heads: int, logits: int, verify: bool, fold: bool, shard: bool) -> dict:
    return dict(ROWS=rows, LANES=lanes, HEADS=heads, LOGITS=logits, VERIFY=int(verify), FOLD=int(fold), SHARD=int(shard))


def core_args(kernel, at, *, lanes: int, heads: int, rows: int, words, lane: int) -> list:
    """[(slot, arguments)] of a lane's cores. at(lane, head, half): the core on the NoC. Slots: as gdp_step's cores."""
    out = []
    for h in range(heads):
        both = [at(lane, h, 0), at(lane, h, 1)]
        for d in range(2):
            if lanes == 1:
                role = kernel.Role.Alone()
            elif lane == 0:
                role = kernel.Role.First()
            else:
                role = kernel.Role.Other([(0, 1, lane - 1, [at(0, h, d)])])
            out.append(((lane * heads + h) * 2 + d,
                        kernel.Args(head=h, half=d, row0=lane * rows, lane=words[lane],
                                    halves=[(0, 4, 4 * d, both)], gated=[(0, 1, d, both)], role=role)))
    return out


def program(P, db, wins, taps, gc, o_norm, Ss, *, heads: int, rows: int, snaps, hists, out, shard, fold, verify: bool,
            cores, mesh):
    """The ProgramDescriptor: one part per lane, as the lanes have other tensors for their states."""
    rust = helper()
    B = len(wins)
    kernel = kernel_of(rust, SOURCE, **constants(rows=rows, lanes=B, heads=heads, logits=int(tuple(db.padded_shape)[-1]) // 32,
                                                  verify=verify, fold=fold is not None, shard=shard is not None))

    def at(lane, h, d):
        c = mesh.worker_core_from_logical_core(cores[(lane * heads + h) * 2 + d])
        return (c.x, c.y)

    words = [int(w) for w in fold[1]] if fold is not None else [0] * B
    tensors = [dict(projected=P, window=wins[lane], **{f"tap{i}": t for i, t in enumerate(taps)}, logits=db,
                    constants=gc, weight=o_norm, state=Ss[lane], states=snaps[lane], history=hists[lane],
                    accepted=fold[0] if fold is not None else None, out=out, shard=shard if shard is not None else out)
               for lane in range(B)]

    def of_lanes():
        return [[((cores[i].x, cores[i].y), a) for i, a in core_args(kernel, at, lanes=B, heads=heads, rows=rows, words=words, lane=lane)] for lane in range(B)]

    def parts(*of):
        return [kernel.part(tensors[lane], of[lane] if of else None, defines=[("INP_FLOAT32", "1")],
                            compute=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)) for lane in range(B)]

    # The cores follow from the lanes, the heads and the mesh.
    return PROGRAMS.program(rust, mesh, (SOURCE, *kernel.constants.values(), *words), parts, of_lanes)
