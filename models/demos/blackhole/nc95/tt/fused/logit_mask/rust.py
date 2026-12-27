# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""logit_mask in safe Rust (kernels/mask.rs), with `mask` in NC95_SAMPLER_RUST (sampler_rust.py): the same logits.

All sets lie one after the other in one tensor, and the index has a set's number instead of its address, NONE for a row without one:
a kernel in safe Rust can't use an address from memory. store() puts a new set there. Which layout there is tt/grammar.MaskTable decides
when it is made.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust
from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
MASK, STORE = (os.path.join(KERNELS, f"{n}.rs") for n in ("mask", "store"))
NONE = 0xFFFFFFFF


def program(lg, idx, sets, cores: int):
    rust, mesh = sampler_rust.helper(), lg.device()
    rows, columns = (int(v) for v in tuple(lg.shape)[-2:])
    k = rust.kernel(MASK, ROWS=rows, CORES=cores, TILES=columns // 32 // cores)
    tensors = dict(logits=lg, index=idx, sets=sets)
    compiled, common = rust.safe_program.tensor_args(k.KERNEL, tensors)  # the library's checks of the tensors, in each call
    build = lambda: rust.fused([k.part(tensors, [((c.x, c.y), k.Args(core=i)) for i, c in enumerate(resid.cores_for(mesh, cores))])])  # noqa: E731
    return planned(build, (MASK, *k.constants.values(), *compiled), [common], mesh)


def store(new, sets, slot: int, pages: int):
    """The program that puts the set in `new` to place `slot`. It allocates nothing after its first call, so it can run between recorded steps."""
    mesh = sets.device()
    return sampler_rust.one_core(STORE, dict(PAGES=pages), dict(new=new, sets=sets), dict(set=int(slot)), resid.cores_for(mesh, 1)[0], mesh)
