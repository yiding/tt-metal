# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_argmax's program (kernels/argmax.rs, safe Rust).

One program for each number of rows. It is kept and used again: from call to call only the tensors' addresses change.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import resid, rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "argmax.rs")
PROGRAMS = rust_kept.Programs()


def program(lg, vocab_ar, out, cores: int):
    """The ProgramDescriptor. cores: at most one for each tile of the logits' row. The first one merges, too."""
    rust, mesh, rows = helper(), lg.device(), int(tuple(lg.shape)[-2])
    k = kernel_of(rust, KERNEL, ROWS=rows, CORES=cores)
    tensors = dict(logits=lg, tokens=vocab_ar, out=out)

    def of_cores():
        at = resid.cores_for(mesh, cores)
        c = mesh.worker_core_from_logical_core(at[0])
        merger = [(c.x, c.y)]
        return ([((c.x, c.y), k.Args(core=i, to=[(0, 1, i, merger)], merges=i == 0)) for i, c in enumerate(at)],)

    return PROGRAMS.program(rust, mesh, (KERNEL, *k.constants.values()), lambda of=None: [k.part(tensors, of)], of_cores)
