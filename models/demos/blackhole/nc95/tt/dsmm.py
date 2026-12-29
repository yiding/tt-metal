# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 DRAM-sharded decode linears (N8 item 2).

A decode linear ([T <= 32 rows] x [K, N] weight) streams its weight from DRAM at ~120-370 GB/s with the interleaved
auto program; tt-metal's DRAM-sharded program (weight width-sharded over the 8 DRAM banks, each bank's shard read by
the worker cores next to it) reaches ~300-470 GB/s. This module keeps the nc95 weights in that layout (relaid on the
device at load: the weight cache keeps its interleaved host tensors, so its key and every other model's cache are
unchanged) and runs:

    x (DRAM interleaved) -> L1 width shard over `cores` -> DRAM-sharded matmul -> L1 width-sharded out -> DRAM

Rows > 32 (prefill) multiply an interleaved copy of the weight, released after (the 2D-multicast program admits a
sharded in1 but reads it wrong; q38fn decode_matmul.prefill_linear does the same).

Variants: "r<R>w<W>" = single-pass program, R readers per DRAM bank, K block W tiles; "p<C>k<KB>" = the multi-core
pipeline (use_multicore_pipeline) on C cores per bank, K block KB.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import ttnn

TILE = 32
BANKS = 8
DRAM = ttnn.DRAM_MEMORY_CONFIG


@dataclass(frozen=True)
class Plan:
    k: int
    n: int
    cores: int  # activation (and output) width-shard cores
    variant: str
    spread: bool = False  # only for tt/fused/linears: the weight is interleaved, so all banks have a part of it, see `spread`

    @property
    def readers(self) -> int:
        m = re.fullmatch(r"r(\d+)w(\d+)|p(\d+)k(\d+)", self.variant)
        assert m, self.variant
        return int(m.group(1) or m.group(3))

    @property
    def pipeline(self) -> bool:
        return self.variant.startswith("p")

    @property
    def bank_tiles(self) -> int:
        n_tiles = math.ceil(self.n / TILE)
        r = 1 if self.pipeline else self.readers
        return math.ceil(n_tiles / (BANKS * r)) * r

    def weight_memory_config(self):
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))})
        spec = ttnn.ShardSpec(grid, (self.k, self.bank_tiles * TILE), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)

    def activation_memory_config(self):
        c = self.cores
        grid = ttnn.CoreGrid(x=c, y=1) if c <= 8 else ttnn.CoreGrid(x=8, y=c // 8)
        assert c <= 8 or c % 8 == 0, c
        assert self.k % (TILE * c) == 0, (self.k, c)
        return ttnn.create_sharded_memory_config((TILE, self.k // c), grid, ttnn.ShardStrategy.WIDTH,
                                                 ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)

    def program_config(self):
        m = re.fullmatch(r"r(\d+)w(\d+)|p(\d+)k(\d+)", self.variant)
        per_core_n = math.ceil(self.n / (TILE * self.cores))
        if m.group(1):
            r, w = int(m.group(1)), int(m.group(2))
            extra = {} if r == 1 else {"num_workers_per_dram_bank": r}
        else:
            r, w = int(m.group(3)), int(m.group(4))
            extra = {"num_workers_per_dram_bank": r, "use_multicore_pipeline": True}
        return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=w, per_core_M=1, per_core_N=per_core_n, fused_activation=None, **extra)


# Per-card decode linears of a TP2 step, (K, N, weight dtype) -> (activation cores, variant), from the N8 HiFi4
# bench (tools/n8_ds_bench.py). NC95_DS_LINEAR=0 keeps every weight interleaved (the N6c/N7 path).
ENABLED = os.environ.get("NC95_DS_LINEAR", "1") != "0"
PLANS: dict[tuple[int, int, str], Plan] = {}


def set_plans(rows):
    PLANS.clear()
    for k, n, dt, cores, variant, *more in rows:  # more: spread
        PLANS[(k, n, dt)] = Plan(k, n, cores, variant, *more)


set_plans([
    # N8 HiFi4 card bench (validation/nc95-n8/ds_r1.json, ds_r4.json; full chain incl. the shard/unshard copies):
    # the fastest single-pass variant unless the pipeline is > 2 us faster (bf16 outputs of single-pass programs
    # are bitwise the interleaved program's on most shapes; the pipeline re-associates K)
    (3072, 9216, "bf8", 8, "r3w6"),    # gdp qkvz       82.3 -> 75.1 us (p3k4 72.6, not bitwise)
    (3072, 64, "bf16", 8, "r1w12"),    # gdp decay|beta 37.3 -> 12.3 (bitwise; p3k4 8.9 is not)
    (768, 3072, "bf8", 8, "r3w12"),    # gdp wo, moe up 21.1 -> 13.2
    (3072, 2688, "bf8", 8, "r3w12"),   # dsa qkv        63.6 -> 29.8 (bitwise)
    (3072, 512, "bf8", 8, "r2w12"),    # dsa indexer q  43.2 -> 13.6 (bitwise)
    (3072, 32, "bf16", 8, "r1w12", True),  # dsa indexer w  26.5 -> 12.3 (bitwise); interleaved since it is read with dsa qkv in one program (tt/fused/linears)
    (2048, 3072, "bf8", 8, "r3w8"),    # dsa wo, moe sw2 48.5 -> 23.5
    (3072, 512, "bf16", 8, "r2w12"),   # moe gate       43.8 -> 13.8
    (3072, 768, "bf8", 8, "r3w12"),    # moe down       43.3 -> 14.3 (bitwise)
    (3072, 2048, "bf8", 8, "p3k4"),    # moe shared w1  55.7 -> 24.7 (r2w12 27.6)
    (3072, 6144, "bf8", 8, "r3w6"),    # dense ffn w1   70.8 -> 52.8 (bitwise)
    (6144, 3072, "bf8", 16, "r3w12"),  # dense ffn w2, mtp linear 136.1 -> 52.2
])


def dtype_tag(dtype) -> str:
    return {ttnn.bfloat8_b: "bf8", ttnn.bfloat16: "bf16", ttnn.bfloat4_b: "bf4", ttnn.float32: "fp32"}[dtype]


class Registry:
    """id(weight) -> (weight, Plan) for the weights relaid by `relayout` (the weight is kept alive with its plan)."""

    def __init__(self):
        self.by_id: dict[int, tuple[object, Plan]] = {}

    def relayout(self, W: dict, names) -> list[str]:
        """Move W[name] (DRAM interleaved, [.., K, N]) to its plan's DRAM width-sharded layout, in place in W."""
        done = []
        for name in names:
            w = W[name]
            k, n = (int(s) for s in tuple(w.shape)[-2:])
            plan = PLANS.get((k, n, dtype_tag(w.dtype)))
            if plan is None:
                continue
            ws = spread(w, plan) if plan.spread else ttnn.to_memory_config(w, plan.weight_memory_config())
            ttnn.deallocate(w)
            W[name] = ws
            self.by_id[id(ws)] = (ws, plan)
            done.append(name)
        return done

    def plan(self, w):
        e = self.by_id.get(id(w))
        return e[1] if e is not None and e[0] is w else None


def spread(w, plan: Plan):
    """w, DRAM interleaved [.., K, N], for a plan with `spread`: interleaved, with so many rows of zeros behind it that each bank gives as much room as for the plan's width shards. DRAM is
    given out at the same address in all banks, so a weight in the first bank only takes that room in the others too, and everything behind it stays where it is."""
    k, n = plan.k // TILE, math.ceil(plan.n / TILE)
    rows = plan.bank_tiles * BANKS // n * k
    assert plan.bank_tiles * BANKS % n == 0, plan
    return ttnn.pad(w, [(0, rows * TILE - plan.k), (0, 0)], 0.0)  # its last two dimensions: the model's weights have no others


def act_config(k: int, cores: int):
    """the activation (L1 width-shard) memory config of every plan with this K and core count"""
    return Plan(k, TILE, cores, "r1w1").activation_memory_config()


# N29: producers (tt/fused/resid) write a linear input straight into its activation shard (NC95_DS_PRODUCER_SHARD=0:
# the shard_x copy per input, as before)
PRODUCER_SHARD = os.environ.get("NC95_DS_PRODUCER_SHARD", "1") != "0"


def shard_x(x, plan: Plan):
    return ttnn.to_memory_config(x, plan.activation_memory_config())


def linear(x, w, plan: Plan, *, dtype, ck, xs=None, rows=False):
    """x bf16 [1, 1, T, K] DRAM interleaved (T <= 32) -> [1, 1, T, N] DRAM interleaved. xs: x already in the plan's
    activation shard (shared by two linears of the same input). rows (N39, fp32, T <= 16): the output as row-major
    live rows (tt/fused/ar_rows.unshard in place of the to_memory_config unshard) for an all-reduce; with N49's
    line_gather admitted (TP2, NC95_AR_FUSED): the gathered [2, 1, T, N] rows, the all-gather inside the unshard."""
    assert not plan.spread, f"{plan}: ttnn's matmul reads width shards, only tt/fused/linears reads this weight for a step"
    own = xs is None
    if own:
        xs = shard_x(x, plan)
    y = ttnn.matmul(xs, w, program_config=plan.program_config(), memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                    dtype=dtype, compute_kernel_config=ck)
    if own:
        ttnn.deallocate(xs)
    if rows:
        from models.demos.blackhole.nc95.tt import runtime as R
        from models.demos.blackhole.nc95.tt.fused import ar_rows, line_gather

        assert dtype == ttnn.float32 and int(tuple(y.shape)[-1]) == plan.n, (dtype, tuple(y.shape), plan.n)
        # N49 / B1: with line_gather admitted the TP2 all-gather rides in the unshard (Ops.all_reduce passes it through)
        out = ar_rows.unshard(y, gather=line_gather.admit(int(tuple(y.shape)[-2]), R.tp()))
        ttnn.deallocate(y)
        return out
    out = ttnn.to_memory_config(y, DRAM)
    ttnn.deallocate(y)
    if int(tuple(out.shape)[-1]) != plan.n:
        T = int(tuple(out.shape)[-2])
        out = ttnn.slice(out, [0, 0, 0, 0], [1, 1, T, plan.n])
    return out


def weight_rows(w, k: int):
    """A DRAM interleaved copy of the weight w for a matmul with x [.., K = k]; the caller frees it. Of a weight with rows of zeros behind its own (`spread`) only the first k rows, which are whole
    tiles: nothing behind them is read, so it doesn't matter what is there."""
    *more, rows, n = (int(s) for s in tuple(w.shape))
    if rows == k:
        return ttnn.to_memory_config(w, DRAM)
    assert rows > k and k % TILE == 0, (tuple(w.shape), k)
    return ttnn.slice(w, [0] * len(more) + [0, 0], [*more, k, n], memory_config=DRAM)


def prefill_linear(x, w, *, dtype, ck):
    wi = weight_rows(w, int(tuple(x.shape)[-1]))
    try:
        from models.demos.blackhole.nc95.tt import mmcfg

        return ttnn.matmul(x, wi, dtype=dtype, memory_config=DRAM, compute_kernel_config=ck,
                           program_config=mmcfg.linear_config(x, wi))  # N32: in0_block_w independent of the rows
    finally:
        ttnn.deallocate(wi)
