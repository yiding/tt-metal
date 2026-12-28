# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What the sampler's kernels in safe Rust share: head_argmax, spec_ctl, samp_ctl, head_sample, head_unshard and logit_mask."""

from __future__ import annotations

from models.demos.blackhole.nc95.tt.fused import rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

PROGRAMS = rust_kept.Programs()  # one_core's


def one_core(source, constants: dict, tensors: dict, shared: dict, core, mesh):
    """The ProgramDescriptor of a kernel on one core without arguments of its own. The tensors' addresses and `shared` change from call
    to call; one program is kept for all else."""
    rust = helper()
    k = kernel_of(rust, source, **constants)
    return PROGRAMS.program(rust, mesh, (source, *k.constants.values(), core.x, core.y), lambda of=None: [k.part(tensors, of, shared=shared)], lambda: ([((core.x, core.y), {})],))


def flat(tensors: dict) -> list:
    """The tensors of a kernel for generic_op, those of lists too, without the absent ones"""
    return [t for x in tensors.values() for t in (x if isinstance(x, list) else [x]) if t is not None]
