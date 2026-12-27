# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_unshard in safe Rust (kernels/unshard.rs), with `unshard` in NC95_SAMPLER_RUST (sampler_rust.py): the same rows of the logits.

One program for each number of rows and of chunks, as in C++. It is kept and used again with other tensors and other places of the chunks.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import head_unshard, sampler_rust
from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "unshard.rs")


def program(ys, starts, lg):
    rust = sampler_rust.helper()
    k = rust.kernel(KERNEL, ROWS=int(tuple(lg.shape)[-2]), CHUNKS=len(ys))
    tensors, shared = dict(ys=list(ys), logits=lg), dict(start=[int(s) for s in starts])
    # The library's checks, in each call: the chunks have one layout, and no shard is the logits
    compiled, common = rust.safe_program.tensor_args(k.KERNEL, tensors, shared)

    def build():
        cores, per, tiles = head_unshard.shard_layout(ys[0])
        return rust.fused([k.part(tensors, [((c.x, c.y), k.Args(shard=i)) for i, c in enumerate(cores[: -(-tiles // per)])], shared=shared)])

    return planned(build, (KERNEL, *k.constants.values(), *compiled), [common], lg.device())
