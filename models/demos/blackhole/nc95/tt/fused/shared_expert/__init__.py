# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MoE layer's shared expert of a step as one program, y = relu(16 tanh(x sw1 / 16))^2 sw2, kernels/shared_expert.rs in safe Rust. Why it has this form: note "2027-01-01 - nc95 shared expert as one program".

x [1, 1, T <= 16, 3072]: bf16 in its width shard in L1. The weights: bf8 in the width shards of tt/dsmm.py's plans. The output: fp32 in the L1 width shard that ttnn's matmul with sw2 gives, its rows from T on are 0. T is a
number at run time, so there is one program for all steps.

In L1, for the time of a call: the middle result in the shards of `middle_config`, and the buffers of the programs on `COLUMNS` and `SENDERS`. tt-metal compares a program's buffers with the tensors in L1 when it is launched or
recorded, not when a recording is replayed. So nothing of a step may stay in L1 behind its recordings: tt/segments.py looks at that when it records."""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import dsmm
from models.demos.blackhole.nc95.tt.fused import linears, rust_kept
from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper, kernel_of, refuse
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
KERNEL, SPREAD = os.path.join(KERNELS, "shared_expert.rs"), os.path.join(KERNELS, "spread.rs")
PROGRAMS = rust_kept.Programs()
K, H, N = 3072, 2048, 3072  # as in the kernel
LIMIT, MAX_ROWS = 16.0, 16  # moe_grouped/kernels/relu_square.rs; the rows of a tile's upper half
READERS, COLUMNS = 4, (0, 1, 6, 7)  # cores of a bank, and the grid's columns with all cores, below the row with x
# The cores that send the middle result on, and the grid's columns for which each does. On NoC 1, which goes to the left and up (and round), (2, 5) reaches columns 0 and 1 without the others, and those in
# row 0 stay in their own column. So no two of the multicasts meet. 6 and 7 are next to each other, but not in the numbers of the NoC, so they can't be one rectangle.
SENDERS = {(2, 5): (0, 1), (6, 0): (6,), (7, 0): (7,)}
DONE = 1  # a semaphore: kernels/middle.rs


def sender_cores() -> list:
    """in the order of the middle result's shards"""
    return [(int(c.x), int(c.y)) for c in ttnn.corerange_to_cores(_senders(), row_wise=True)]


def _senders():
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in SENDERS])


def middle_config():
    """All of the middle result in the L1 of each sender"""
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(_senders(), (32, H), ttnn.ShardOrientation.ROW_MAJOR))


def cores(mesh, k, spread) -> tuple:
    """[((x, y), arguments)] of both kernels: the cores nearest to their banks, and those that make two rectangles of them, without a job; then those of spread.rs"""
    rust, grid = helper(), mesh.compute_with_storage_grid_size()
    ports = [(int(c.x), int(c.y)) for c in mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    free = [(x, y) for x in COLUMNS for y in range(1, int(grid.y))]
    (at,) = linears._nearest(ports, [linears.Form(H // 32, N // 32, 12, READERS, 8, {})], free)
    noc = lambda c: (lambda v: (v.x, v.y))(mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)))  # noqa: E731
    out = []
    for i, (c, bank, reader) in enumerate(at):
        # The channel: with ttnn's choice one core gets most of its bank, and the others end the first product 3 us later. Core i has columns 2 i, 2 i + 1 of sw1 and 3 i to 3 i + 2 of sw2
        out.append((c, dict(job=k.Job(bank=bank, column1=2 * reader, column2=3 * reader, channel=(bank + reader) % 4, page=3 * i, first=2 * i, turn=i % 8, x_channel=i % 4, **{f"done{n}": noc(c) for n, c in enumerate(sender_cores())}))))
    out += [(c, dict(job=None)) for c in free if c not in {c for c, _, _ in at}]
    senders = []
    for shard, c_ in enumerate(sender_cores()):
        to = [noc(c) for c in free if c[0] in SENDERS[c_]]
        senders.append((c_, dict(shard=shard, done=len(at), to=(to, [(*min(to), *max(to), len(to))]))))
    return out, senders


def unsupported(x, weights, plans, clamp: float) -> str | None:
    """What there is no kernel for, or None"""
    shape = tuple(x.shape)
    if clamp != LIMIT:
        return f"the limit {clamp}"
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or shape[:-2] != (1, 1) or not 1 <= shape[-2] <= MAX_ROWS or shape[-1] != K:
        return f"x: {x.dtype}, {x.layout}, {shape}"
    if x.memory_config() != dsmm.act_config(K, 8):
        return f"x in {x.memory_config()}"
    for w, plan, size in zip(weights, plans, ((K, H), (H, N)), strict=True):
        if plan is None or plan.spread or (plan.k, plan.n) != size or w.dtype != ttnn.bfloat8_b or w.memory_config() != plan.weight_memory_config():
            return f"a weight {w.dtype} with the plan {plan}"
    return None


def run(x, weights, plans, clamp: float):
    """weights: sw1 and sw2, plans: theirs of tt/dsmm.py. x stays the caller's"""
    refuse("shared_expert", unsupported(x, weights, plans, clamp))
    rust, mesh, rows, (sw1, sw2) = helper(), x.device(), int(tuple(x.shape)[-2]), weights
    k, s = kernel_of(rust, KERNEL), kernel_of(rust, SPREAD)
    out = fp.allocate([1, 1, rows, N], ttnn.float32, ttnn.TILE_LAYOUT, mesh, dsmm.act_config(N, 8))
    mid = fp.allocate([1, 1, 32 * len(SENDERS), H], ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, middle_config())
    compute = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    part = lambda a=None, b=None: [k.part(dict(x=x, w1=sw1, w2=sw2, mid=mid, out=out), a, compute=compute, shared=dict(rows=rows)), s.part(dict(mid=mid), b)]  # noqa: E731
    every = [(x, y) for x in COLUMNS for y in range(1, int(mesh.compute_with_storage_grid_size().y))]
    fp.run_program([x, sw1, sw2, mid, out], PROGRAMS.program(rust, mesh, (KERNEL,), part, lambda: cores(mesh, k, s), {DONE: [*every, *SENDERS]}))
    ttnn.deallocate(mid)
    out.update_tensor_topology(x.tensor_topology())
    return out
