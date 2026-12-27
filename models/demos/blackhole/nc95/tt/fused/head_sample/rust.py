# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""head_sample in safe Rust (kernels/rows.rs, kernels/residual.rs), with `sample` in NC95_SAMPLER_RUST (sampler_rust.py): the same output tile.

One program for each shape and number of cores, as in C++. It is kept and used again: from call to call only the tensors' addresses change.
"""

from __future__ import annotations

import os

from models.demos.blackhole.nc95.tt.fused import resid, sampler_rust
from models.demos.blackhole.nc95.tt.fused.moe_route.rust import planned

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
ROWS, RESIDUAL = (os.path.join(KERNELS, f"{n}.rs") for n in ("rows", "residual"))


def _sizes(lg, pair, lanes: int, rows: int, cores: int) -> dict:
    return dict(LANES=lanes, ROWS=rows, CARDS=int(tuple(pair.shape)[0]), COLUMNS=int(tuple(lg.shape)[-1]), CORES=cores)


def _program(source, constants: dict, tensors: dict, shared: dict, cores: int, mesh):
    """(all tensors, the ProgramDescriptor). The first core merges, too."""
    rust = sampler_rust.helper()
    k = rust.kernel(source, **constants)

    def build():
        at = resid.cores_for(mesh, cores)
        c = mesh.worker_core_from_logical_core(at[0])
        merger = [(c.x, c.y)]
        return rust.fused([k.part(tensors, [((c.x, c.y), k.Args(core=i, to=[(0, 1, i, merger)], merges=i == 0)) for i, c in enumerate(at)], shared=shared)])

    compiled, common = rust.safe_program.tensor_args(k.KERNEL, tensors, shared)  # the library's checks of the tensors, in each call
    return sampler_rust.flat(tensors), planned(build, (source, *k.constants.values(), *compiled), [common], mesh)


def rows(lg, pair, sp, drafts, vocab_ar, pos, out, *, B, R, K, chains: bool, probe: bool, qc, cores: int, qbase: int):
    """qc: where the rows of drafts are kept, or None"""
    constants = _sizes(lg, pair, B, R, cores) | dict(DRAFTS=K, PROBES=int(probe), CHAINS=int(chains), KEEPS=int(qc is not None))
    tensors = dict(logits=lg, pairs=pair, params=sp, drafts=drafts, tokens=vocab_ar, position=list(pos), out=out, laws=[qc])
    return _program(ROWS, constants, tensors, dict(first_law=int(qbase)), cores, lg.device())


def residual(lg, pair, sp, drafts, vocab_ar, pos, out, *, B, R, qc, abuf, qbuf, stats, cores: int, qbase: int):
    tensors = dict(logits=lg, laws=qc, params=sp, accepted=abuf, slots=qbuf, pairs=pair, stats=stats, drafts=drafts, tokens=vocab_ar, position=list(pos), out=out)
    return _program(RESIDUAL, _sizes(lg, pair, B, R, cores), tensors, dict(first_law=int(qbase)), cores, lg.device())
