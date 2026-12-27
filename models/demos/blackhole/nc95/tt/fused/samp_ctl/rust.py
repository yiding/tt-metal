# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""samp_ctl in safe Rust (kernels/ctl.rs), with `ctl` in NC95_SAMPLER_RUST (sampler_rust.py): the same numbers in all tensors.

One program for accept, pick and final, as in C++. The three are numbers of the call.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import sampler_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "ctl.rs")


def program(s, step: int, drawn, more):
    """(all tensors, the ProgramDescriptor). s: the SampCtl. step: the kernel's ACCEPT 0, PICK 1, FINAL 2. more: the pairs for a pick, the
    residual's rows for the final token, else None"""
    c = s.ctl
    ids = [c.idx_d, c.idx_c, c.idx_v] if c.emb else [None] * 3
    tensors = dict(drawn=drawn, more=[more], params=s.sp, laws=s.qbuf, drafts=c.drafts, accepted=c.abuf, record=c.rec, position=c.p_i, chosen=c.onehot,
                   chain=c.cpos_i, chain_tile=c.cpos_f, draft_ids=ids[:1], chain_ids=ids[1:2], verify_ids=ids[2:])
    constants = dict(LANES=c.B, ROWS=c.R, CARDS=s.tp, EMBEDS=int(c.emb))
    made = sampler_rust.one_core(KERNEL, constants, tensors, dict(step=step, first_law=int(s.qbase)), s.core, s.mesh)
    return sampler_rust.flat(tensors), made
