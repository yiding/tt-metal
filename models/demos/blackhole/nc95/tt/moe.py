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

SMALL_ROWS = int(os.environ.get("NC95_MOE_SMALL_ROWS", "0"))
INDEXED_ROWS = int(os.environ.get("NC95_MOE_INDEXED_ROWS", "32"))  # calls with fewer rows: indexed (gather) sparse_matmul
EXPERT_CHUNK = int(os.environ.get("NC95_EXPERT_CHUNK", "64"))  # rows per sparse_matmul pair: [1, 256, 64, 4096] intermediate = 134 MB bf16 (268 MB fp32) per card


IDX_BW = tuple(int(x) for x in os.environ.get("NC95_MOE_IDX_BW", "24,32").split(","))  # indexed in0_block_w (w1, w2)


def _sparse_cfg(m, n, in0_block_w=1):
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
        compute_with_storage_grid_size=ttnn.CoreCoord(bx, by), in0_block_w=in0_block_w, out_subblock_h=1, out_subblock_w=1,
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
        mesh = ops.mesh
        tp = ops.tp
        self.card_off = ttnn.from_torch(  # this card's first global expert id
            torch.tensor([float(c * self.E) for c in range(tp)]).view(tp, 1, 1, 1), dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None,
            memory_config=DRAM)
        self.ar_all = _vec(mesh, torch.arange(d.n_experts, dtype=torch.float32))  # [1, 1, 1, 512] global ids
        # indexed mode requires a sparsity operand but does not read it; allocated here (before any trace capture)
        self._spd = ttnn.from_torch(torch.ones(1, 1, 1, self.E, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))

    def route(self, xs, want_idx=False):
        """Dense routing weights [1, 1, T, 512] fp32 (zeros off the top-10); with want_idx also the top-10 expert ids
        (topk indices, [1, 1, T, 10])."""
        ops = self.ops
        logits = ttnn.matmul(ops.bf16(xs), self.gate, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.ck["hifi4"])
        scores = ttnn.sigmoid(logits)
        keys = ttnn.add(scores, self.bias)
        vals, idx = ttnn.topk(keys, self.k, dim=-1, largest=True, sorted=True)
        T = int(tuple(keys.shape)[-2])
        thr = ttnn.slice(vals, [0, 0, 0, self.k - 1], [1, 1, T, self.k])
        w = ttnn.multiply(scores, ttnn.ge(keys, thr))
        w = ttnn.multiply(w, ttnn.reciprocal(ops.sum_last(w)))
        w = ttnn.multiply(w, self.scale)
        return (w, idx) if want_idx else w

    def experts(self, lat, rl):
        """lat bf16 [1, 1, c, 768], rl fp32 [1, 1, c, E_local] -> fp32 [1, 1, c, 768] (this card's experts)."""
        c = int(tuple(lat.shape)[-2])
        if c < SMALL_ROWS:
            return self.experts_small(lat, rl)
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

    def experts_small(self, lat, rl):
        """experts() for a few rows (decode / verify): the sparse_matmul batch layout [1, E, c, *] pads every expert's
        c rows to a 32-row tile, so the elementwise relu^2 and the routing-weighted sum run on [1, 1, E*c, *] views
        instead (32/c x fewer tiles). Same values; the expert sum is a row reduction (fp32) instead of a dim-1 sum."""
        c = int(tuple(lat.shape)[-2])
        E, H, L = self.E, self.d.expert_hidden, self.d.latent
        if c not in self.cfg:
            self.cfg[c] = (_sparse_cfg(c, H), _sparse_cfg(c, L))
        c1, c2 = self.cfg[c]
        union = ttnn.max(rl, dim=2, keepdim=True) if c > 1 else rl  # [1, 1, 1, E]
        sp = ttnn.to_layout(ttnn.typecast(ttnn.gt(union, 0.0), ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        h = ttnn.sparse_matmul(lat, self.w1, sparsity=sp, nnz=None, output_tile=ttnn.Tile([32, 32]), program_config=c1,
                               compute_kernel_config=self.eck, dtype=ttnn.bfloat16, memory_config=DRAM)
        h = ttnn.reshape(h, (1, 1, E * c, H))
        h = self.ops.bf16(Ops.relu2(h, self.d.relu2_clamp))
        h = ttnn.reshape(h, (1, E, c, H))
        o = ttnn.sparse_matmul(h, self.w2, sparsity=sp, nnz=None, output_tile=ttnn.Tile([32, 32]), program_config=c2,
                               is_input_a_sparse=True, compute_kernel_config=self.eck, dtype=ttnn.float32, memory_config=DRAM)
        ttnn.deallocate(h)
        o = ttnn.reshape(o, (1, 1, E * c, L))
        wr = ttnn.reshape(ttnn.permute(rl, (0, 1, 3, 2)), (1, 1, E * c, 1))  # row e*c + t
        o = ttnn.multiply(o, wr)
        if c == 1:
            return ttnn.sum(o, dim=2, keepdim=True, compute_kernel_config=self.ops.ck["hifi4"])
        o = ttnn.reshape(o, (1, E, c, L))
        return ttnn.sum(o, dim=1, keepdim=True, compute_kernel_config=self.ops.ck["hifi4"])

    def experts_indexed(self, lat, routing, idx):
        """Few rows (decode / verify): `sparse_matmul` in indexed (gather) mode over the k*c (row, rank) slots, so only
        the routed experts' weights are read and the intermediates are [1, k*c, 1, *]. Slot s = t*k + j computes row t
        with expert idx[t, j] when that expert is on this card, else a dummy local expert 0 with weight 0.
        lat bf16 [1, 1, c, 768], routing fp32 [1, 1, c, 512] (dense global weights), idx = topk ids [1, 1, c, k].
        Returns fp32 [1, 1, c, 768] (this card's experts). Same products as experts(); the expert sum is a slot sum."""
        ops = self.ops
        c = int(tuple(lat.shape)[-2])
        k, E, H, L = self.k, self.E, self.d.expert_hidden, self.d.latent
        S = k * c
        key = ("idx", c, IDX_BW)
        if key not in self.cfg:
            self.cfg[key] = (_sparse_cfg(1, H, IDX_BW[0]), _sparse_cfg(1, L, IDX_BW[1]))
        c1, c2 = self.cfg[key]
        gid = ttnn.reshape(ttnn.typecast(idx, ttnn.float32), (1, 1, S, 1))  # global id per slot
        loc = ttnn.subtract(gid, self.card_off)
        valid = ttnn.multiply(ttnn.ge(loc, 0.0), ttnn.lt(loc, float(E)))
        ids = ttnn.multiply(loc, valid)  # remote slots -> local expert 0
        ids = ttnn.to_layout(ttnn.typecast(ttnn.reshape(ids, (1, 1, 1, S)), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        rrep = routing if c == 1 else ttnn.repeat_interleave(routing, k, dim=2)  # [1, 1, S, 512]
        w = ops.sum_last(ttnn.multiply(ttnn.eq(self.ar_all, gid), rrep))  # routing weight of the slot's expert
        w = ttnn.reshape(ttnn.multiply(w, valid), (1, S, 1, 1))
        if c == 1:
            a = ttnn.repeat(ttnn.reshape(lat, (1, 1, 1, L)), (1, S, 1, 1))
        else:
            a = ttnn.repeat_interleave(ttnn.reshape(lat, (1, c, 1, L)), k, dim=1)  # [1, S, 1, 768]
        sp = self._spd
        h = ttnn.sparse_matmul(a, self.w1, sparsity=sp, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                               program_config=c1, compute_kernel_config=self.eck, dtype=ttnn.bfloat16, memory_config=DRAM)
        h = ttnn.reshape(h, (1, S, 1, H))
        h = self.ops.bf16(Ops.relu2(h, self.d.relu2_clamp))
        o = ttnn.sparse_matmul(h, self.w2, sparsity=sp, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                               program_config=c2, compute_kernel_config=self.eck, dtype=ttnn.float32, memory_config=DRAM)
        ttnn.deallocate(h)
        o = ttnn.multiply(ttnn.reshape(o, (1, S, 1, L)), w)
        o = ttnn.reshape(o, (1, 1, S, L))
        if c == 1:
            return ttnn.sum(o, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"])
        o = ttnn.reshape(o, (1, c, k, L))
        return ttnn.reshape(ttnn.sum(o, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"]), (1, 1, c, L))

    def __call__(self, xs, xf, return_routing=False):
        """xs: shortcut read, xf: ffn read (bf16 [1, 1, T, 3072]). Returns fp32 [1, 1, T, 3072] (all-reduced)."""
        ops = self.ops
        T = int(tuple(xs.shape)[-2])
        if T < INDEXED_ROWS:
            routing, idx = self.route(xs, want_idx=True)
            lat = ops.linear(xs, self.down)
            acc = ops.all_reduce(self.experts_indexed(lat, routing, idx))
            return self._tail(acc, xf, routing, return_routing)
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
        return self._tail(acc, xf, routing, return_routing)

    def _tail(self, acc, xf, routing, return_routing):
        ops = self.ops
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
