# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_argmax in safe Rust (kernels/argmax.rs), with `argmax` in NC95_SAMPLER_RUST (sampler_rust.py): the same output tile.

One program for each number of rows, as in C++. It is kept and used again: from call to call only the tensors' addresses change.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import resid, rust_kept, sampler_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "argmax.rs")
PROGRAMS = rust_kept.Programs()


def program(lg, vocab_ar, out, cores: int):
    """The ProgramDescriptor. cores: at most one for each tile of the logits' row. The first one merges, too."""
    rust, mesh, rows = sampler_rust.helper(), lg.device(), int(tuple(lg.shape)[-2])
    k = rust.kernel(KERNEL, ROWS=rows, CORES=cores)
    tensors = dict(logits=lg, tokens=vocab_ar, out=out)

    def of_cores():
        at = resid.cores_for(mesh, cores)
        c = mesh.worker_core_from_logical_core(at[0])
        merger = [(c.x, c.y)]
        return ([((c.x, c.y), k.Args(core=i, to=[(0, 1, i, merger)], merges=i == 0)) for i, c in enumerate(at)],)

    return PROGRAMS.program(rust, mesh, (KERNEL, *k.constants.values()), lambda of=None: [k.part(tensors, of)], of_cores)
