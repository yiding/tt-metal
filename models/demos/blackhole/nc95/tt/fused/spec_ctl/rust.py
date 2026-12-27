# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""spec_ctl in safe Rust (kernels/ctl.rs), with `ctl` in NC95_SAMPLER_RUST (sampler_rust.py): the same numbers in all tensors.

One program for accept, pick and advance, as in C++. The three are numbers of the call.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import sampler_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ctl.rs")


def program(c, step: int, pair, moves):
    """(all tensors, the ProgramDescriptor). c: the Ctl. step: the kernel's ACCEPT 0, PICK 1, ADVANCE 2. moves: a pick moves the chains on"""
    ids = [c.idx_d, c.idx_c, c.idx_v] if c.emb else [None] * 3
    tensors = dict(pairs=pair, drafts=c.drafts, accepted=c.abuf, record=c.rec, position=c.p_i, chosen=c.onehot, chain=c.cpos_i, chain_tile=c.cpos_f,
                   draft_ids=ids[:1], chain_ids=ids[1:2], verify_ids=ids[2:],
                   next=[t for v in c.vpos_i for t in v] if c.emb else [None] * (c.B * c.R), next_tile=c.vpos_f if c.emb else [None] * c.B)
    constants = dict(LANES=c.B, ROWS=c.R, CARDS=int(tuple(pair.shape)[0]), EMBEDS=int(c.emb))
    made = sampler_rust.one_core(KERNEL, constants, tensors, dict(step=step, moves=bool(moves)), c.core, c.mesh)
    return sampler_rust.flat(tensors), made
