# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Latent MoE (512 experts, top-10, latent 768, clamped relu^2) + shared expert, and the dense FFN, composed in ttnn.

Router (replicated, fp32): logits = xs @ gate (bf16 x bf16, fp32 accumulate), scores = sigmoid, keys = scores + bias,
10th largest key via `ttnn.topk` -> mask keys >= it -> weights = scores * mask, renormalised x 3.16. Each card keeps
its 256 experts' columns (`mesh_partition`). Routed experts: `ttnn.sparse_matmul` over the card's bfp4_b experts
(sparsity = union of the experts any row of the chunk routes to), clamped relu^2, a-sparse second matmul (fp32 out),
weighted sum over experts at the latent (fp32). Routed and shared parts are combined before one exact fp32
all-reduce: card partial = shared_partial + routed_partial, routed_partial = (latent partial -> all-reduce -> norm ->
up) is replicated after its own latent all-reduce, so it enters the final sum as routed / tp.
"""

from __future__ import annotations

import math
import os

import torch
import ttnn

from models.demos.blackhole.nc95.tt.ops import DRAM, Ops

EXPERT_CHUNK = int(os.environ.get("NC95_EXPERT_CHUNK", "64"))  # rows per sparse_matmul pair: [1, 256, 64, 4096] intermediate = 134 MB bf16 (268 MB fp32) per card


def _sparse_cfg(m, n):
    """qwen36 tt/moe/decode.py `_build_sparse_matmul_config` (largest divisor of n tiles on an 8x8 grid)."""
    n_tiles = int(math.ceil(n / 32))
    best, bx, by = 1, 1, 1
    for cores in range(1, min(65, n_tiles + 1)):
        if n_tiles % cores:
            continue
        for cy in range(1, 9):
            if cores % cy == 0:
                cx = cores // cy
                if cx <= 8 and cores > best:
                    best, bx, by = cores, cx, cy
                    break
    per_n = n_tiles // best
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(bx, by), in0_block_w=1, out_subblock_h=1, out_subblock_w=1,
        out_block_h=1, out_block_w=per_n, per_core_M=(max(32, m) + 31) // 32, per_core_N=per_n, fuse_batch=False,
        fused_activation=None, mcast_in0=True,
    )


def _vec(mesh, x):
    return ttnn.from_torch(
        x.float().reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM,
    )


class MoELayer:
    def __init__(self, ops: Ops, W: dict, name: str, ck, prefix: str, d, expert_ck="hifi4"):
        self.ops, self.d = ops, d
        self.E = d.n_experts // ops.tp
        self.k = d.topk_experts
        self.scale = d.routed_scale
        g = (W[name + s] for s in (".gate", ".down", ".up", ".sw1", ".sw2", ".w1", ".w2"))
        self.gate, self.down, self.up, self.sw1, self.sw2, self.w1, self.w2 = g
        self.bias = _vec(ops.mesh, ck.f32(prefix + "router_biases"))
        self.lnorm = _vec(ops.mesh, ck.f32(prefix + "routed_expert_norm.weight"))
        self.eck = ops.ck[expert_ck]
        self.cfg = {}

    def route(self, xs):
        """Dense routing weights [1, 1, T, 512] fp32 (zeros off the top-10)."""
        ops = self.ops
        logits = ttnn.matmul(ops.bf16(xs), self.gate, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.ck["hifi4"])
        scores = ttnn.sigmoid(logits)
        keys = ttnn.add(scores, self.bias)
        vals, _ = ttnn.topk(keys, self.k, dim=-1, largest=True, sorted=True)
        T = int(tuple(keys.shape)[-2])
        thr = ttnn.slice(vals, [0, 0, 0, self.k - 1], [1, 1, T, self.k])
        w = ttnn.multiply(scores, ttnn.ge(keys, thr))
        w = ttnn.multiply(w, ttnn.reciprocal(ops.sum_last(w)))
        return ttnn.multiply(w, self.scale)

    def experts(self, lat, rl):
        """lat bf16 [1, 1, c, 768], rl fp32 [1, 1, c, E_local] -> fp32 [1, 1, c, 768] (this card's experts)."""
        c = int(tuple(lat.shape)[-2])
        E, H, L = self.E, self.d.expert_hidden, self.d.latent
        if c not in self.cfg:
            self.cfg[c] = (_sparse_cfg(c, H), _sparse_cfg(c, L))
        c1, c2 = self.cfg[c]
        union = ttnn.max(rl, dim=2, keepdim=True) if c > 1 else rl  # [1, 1, 1, E]
        sp = ttnn.to_layout(ttnn.typecast(ttnn.gt(union, 0.0), ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        h = ttnn.sparse_matmul(lat, self.w1, sparsity=sp, nnz=None, output_tile=ttnn.Tile([32, 32]), program_config=c1,
                               compute_kernel_config=self.eck, dtype=ttnn.bfloat16, memory_config=DRAM)
        h = ttnn.reshape(h, (1, E, c, H))
        h = self.ops.bf16(Ops.relu2(h, self.d.relu2_clamp))
        o = ttnn.sparse_matmul(h, self.w2, sparsity=sp, nnz=None, output_tile=ttnn.Tile([32, 32]), program_config=c2,
                               is_input_a_sparse=True, compute_kernel_config=self.eck, dtype=ttnn.float32, memory_config=DRAM)
        ttnn.deallocate(h)
        o = ttnn.reshape(o, (1, E, c, L))
        wr = ttnn.permute(rl, (0, 3, 2, 1))  # [1, E, c, 1]
        o = ttnn.multiply(o, wr)
        return ttnn.sum(o, dim=1, keepdim=True, compute_kernel_config=self.ops.ck["hifi4"])

    def __call__(self, xs, xf, return_routing=False):
        """xs: shortcut read, xf: ffn read (bf16 [1, 1, T, 3072]). Returns fp32 [1, 1, T, 3072] (all-reduced)."""
        ops = self.ops
        T = int(tuple(xs.shape)[-2])
        routing = self.route(xs)
        rl = ops.partition(routing, dim=-1)  # [1, 1, T, E_local]
        lat = ops.linear(xs, self.down)  # bf16 [1, 1, T, 768]
        parts = []
        for c0 in range(0, T, EXPERT_CHUNK):
            c1 = min(T, c0 + EXPERT_CHUNK)
            if c0 == 0 and c1 == T:
                parts.append(self.experts(lat, rl))
            else:
                parts.append(self.experts(ttnn.slice(lat, [0, 0, c0, 0], [1, 1, c1, self.d.latent]),
                                          ttnn.slice(rl, [0, 0, c0, 0], [1, 1, c1, self.E])))
        acc = parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2)
        acc = ops.all_reduce(acc)  # [1, 1, T, 768] fp32, all experts
        acc = ops.f32(ops.bf16(acc))  # reference rounding point r(acc) before the latent norm
        routed = ops.linear(ops.rms(acc, self.lnorm), self.up, dtype=ttnn.float32)  # replicated
        sh = ops.bf16(Ops.relu2(ops.linear(xf, self.sw1), self.d.relu2_clamp))
        part = ops.linear(sh, self.sw2, dtype=ttnn.float32)
        if ops.tp > 1:
            part = ttnn.add(part, ttnn.multiply(routed, 1.0 / ops.tp))
            out = ops.all_reduce(part)
        else:
            out = ttnn.add(part, routed)
        return (out, routing) if return_routing else out


class DenseFFN:
    def __init__(self, ops: Ops, W: dict, name: str, d):
        self.ops, self.d = ops, d
        self.w1, self.w2 = W[name + ".w1"], W[name + ".w2"]

    def __call__(self, xf):
        ops = self.ops
        h = ops.bf16(Ops.relu2(ops.linear(xf, self.w1), self.d.relu2_clamp))
        return ops.all_reduce(ops.linear(h, self.w2, dtype=ttnn.float32))
