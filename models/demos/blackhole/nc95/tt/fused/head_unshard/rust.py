# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_unshard in safe Rust (kernels/unshard.rs), with `unshard` in NC95_SAMPLER_RUST (sampler_rust.py): the same rows of the logits.

One program for each number of rows and of chunks, as in C++. It is kept and used again with other tensors and other places of the chunks.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import head_unshard, rust_kept, sampler_rust

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "unshard.rs")
PROGRAMS = rust_kept.Programs()


def program(ys, starts, lg):
    rust = sampler_rust.helper()
    k = rust.kernel(KERNEL, ROWS=int(tuple(lg.shape)[-2]), CHUNKS=len(ys))
    tensors, shared = dict(ys=list(ys), logits=lg), dict(start=[int(s) for s in starts])

    def cores():
        at, per, tiles = head_unshard.shard_layout(ys[0])  # follows from the layout of the chunks, so another one is another program
        return ([((c.x, c.y), k.Args(shard=i)) for i, c in enumerate(at[: -(-tiles // per)])],)

    return PROGRAMS.program(rust, lg.device(), (KERNEL, *k.constants.values()), lambda of=None: [k.part(tensors, of, shared=shared)], cores)
