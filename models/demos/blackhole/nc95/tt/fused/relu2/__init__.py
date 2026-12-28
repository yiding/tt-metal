# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95's clamped relu^2 (N6a): bf16(relu(16 tanh(x / 16))^2) as one program, kernels/relu2.rs in safe Rust, for steps and prompts:
the numbers of rows and columns are run-time arguments. The bits are those of Ops.bf16(Ops.relu2(x)), 7 programs. Rows of the last tiles
behind x's own are 0. x: bf16 in tiles, [1, 1, rows, hidden]."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt.fused import small_rust
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "relu2.rs")
LIMIT = 16.0  # moe_grouped/kernels/relu_square.rs
CORES, PROMPT_CORES = 64, 110  # a step: as fast as with 128 (N6a)


def unsupported(x, clamp: float, shard) -> str | None:
    """What there is no kernel for, or None"""
    if clamp != LIMIT:
        return f"the limit {clamp}"
    shape = tuple(x.padded_shape)
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or any(v != 1 for v in shape[:-2]):
        return f"{x.dtype}, {x.layout}, {shape}"
    if shard is None:
        return None
    if shape[-2] != 32 or shard.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED or int(shard.shard_spec.shape[0]) != 32:
        return f"a shard for {shape}"
    return None


def run(x, clamp: float, *, shard=None, cores: int = CORES):
    """The output, in DRAM. shard (N29): the memory config of a DRAM-sharded matmul's activation; then the output is also written there, and
    this returns (the output, the tensor in L1)."""
    refuse("relu2", unsupported(x, clamp, shard))
    mesh, shape = x.device(), list(tuple(x.shape))
    out = fp.allocate(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh)
    here = None if shard is None else fp.allocate(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, shard)
    columns, rows = int(tuple(x.padded_shape)[-1]) // 32, shape[-2]
    grid = mesh.compute_with_storage_grid_size()
    n, width = min(cores, columns * -(-rows // 32), int(grid.x) * int(grid.y)), int(grid.x)
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    program = small_rust.program(KERNEL, dict(SHARD=int(here is not None)), dict(x=x, out=out, shard=here), dict(cores=n, columns=columns, rows=rows),
                                 (n, width), lambda: [((i % width, i // width), dict(core=i)) for i in range(n)], mesh, compute)
    fp.run_program([x, out] + ([] if here is None else [here]), program)
    out.update_tensor_topology(x.tensor_topology())
    if here is None:
        return out
    here.update_tensor_topology(x.tensor_topology())
    return out, here


def run_rows(x, clamp: float):
    """The same for the rows of a prompt, on more cores"""
    return run(x, clamp, cores=PROMPT_CORES)
