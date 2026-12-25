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

from models.demos.blackhole.nc95.tt.fused import ar_rows
from models.demos.blackhole.nc95.tt.ops import DRAM, Ops
from models.demos.blackhole.nc95.tt.runtime import card_tensors

SMALL_ROWS = int(os.environ.get("NC95_MOE_SMALL_ROWS", "0"))
INDEXED_ROWS = int(os.environ.get("NC95_MOE_INDEXED_ROWS", "32"))  # calls with fewer rows: indexed (gather) sparse_matmul
EXPERT_CHUNK = int(os.environ.get("NC95_EXPERT_CHUNK", "64"))  # rows per sparse_matmul pair: [1, 256, 64, 4096] intermediate = 134 MB bf16 (268 MB fp32) per card


GROUPED_ROWS = int(os.environ.get("NC95_MOE_GROUPED_ROWS", "1"))  # non-indexed calls with at least this many rows (0 = never): expert-grouped
GROUP_M = int(os.environ.get("NC95_MOE_GROUP_M", "32"))  # rows per expert bucket in the grouped path
GROUP_BW = tuple(int(x) for x in os.environ.get("NC95_MOE_GROUP_BW", "8,8").split(","))  # grouped in0_block_w (w1, w2)
IDX_FLAT = os.environ.get("NC95_MOE_IDX_FLAT", "1") == "1"  # indexed path: elementwise on [1, 1, S, *] views (bitwise, p8_flat)
# N7: the grouped (prefill) expert matmuls' fidelity; bfp4_b weights have 3 mantissa bits, so HiFi3's phases already
# cover the products: HiFi3 = HiFi4 bit for bit on the simulator (tools/n7_sparse_fid_probe.py). Default stays hifi4 until
# the card check.
GROUP_CK = os.environ.get("NC95_MOE_GROUP_CK", "hifi4")
# N7 #2: the grouped (prefill) path as the fused moe_grouped kernels (device dispatch, fused gate/relu^2/down GEMM,
# fp32 combine; tt/fused/moe_grouped). 0 = the composed experts_grouped below. Default on since N7.
FUSED_GROUPED = os.environ.get("NC95_MOE_FUSED", "1") == "1"
IDX_BW = tuple(int(x) for x in os.environ.get("NC95_MOE_IDX_BW", "24,32").split(","))  # indexed in0_block_w (w1, w2)
# indexed calls (<= 16 rows): the router tail (sigmoid .. renorm x scale) and the slot glue (ids, slot weights) as one
# program (tt/fused/moe_route, N6a); 0 = the composed ops
ROUTE_FUSED = os.environ.get("NC95_MOE_ROUTE_FUSED", "1") != "0"
# calls with <= 16 rows: clamped relu^2 (+ bf16), the indexed slot sum and the latent norm as single programs
# (tt/fused/relu2, slot_sum, resid.norm; N6a item 3); 0 = the composed ops
SMALL_FUSED = os.environ.get("NC95_MOE_SMALL_FUSED", "1") != "0"
FUSED_ROWS = 16
# calls with <= 8 rows: the indexed experts (sparse_matmul pair + relu2 + slot sum) as one program that reads only the
# valid on-card slots' experts (tt/fused/experts_idx, N6c); 0 = the composed chain above
EXPERTS_FUSED = os.environ.get("NC95_MOE_EXPERTS_FUSED", "1") != "0"
# N16: routed expert weights relaid at load into the banked layout (tt/fused/xlayout: w1 one-column units, w2 (column,
# k quarter) units, each one contiguous run in one DRAM bank) that experts_idx and moe_grouped read with one NoC read
# per unit; the interleaved cache tensors are freed. Needs both fused expert paths (the composed sparse_matmul paths
# read the interleaved layout): indexed calls of 9..16 rows run experts_idx in 8-row pieces (rows are independent),
# indexed calls of 17..25 rows take the fused grouped path. 0 = interleaved (as before).
BANKED = os.environ.get("NC95_XBANKED", "1") != "0"
# N18: the MoE all-reduce adds folded into the neighbouring fused programs (same fp32 add order, bitwise): the latent
# all-reduce's card sum into the latent norm (resid.norm of the gathered parts), and the tail's part_c + routed / tp
# into the residual write (resid.ZParts). 0 = slice + add / multiply + add programs as before.
AR_FOLD = os.environ.get("NC95_MOE_AR_FOLD", "1") != "0"


# N26 item 2: prefill rows (> 16) of the shared expert / dense FFN relu^2 through the fused program too (rows mode:
# the same per-element SFPU sequence, bitwise); 0 = the composed ops for prefill
RELU2_ROWS = os.environ.get("NC95_RELU2_ROWS", "1") != "0"

# N38 window order (q38fn M5 C1: "the hit compute sits after the shared expert"): in a cached layer's device window
# the shared expert (and its gather) runs first, so the experts op's launch is dispatched while the shared expert
# runs instead of right after the expert cut's drain (profile p6: a 69 us gap before it). Independent programs,
# bitwise either way; 0 = the S4 order (experts first) for the A/B.
CACHED_SHARED_FIRST = os.environ.get("NC95_EXPERT_CACHE_SHARED_FIRST", "1") != "0"

# N38 A: in a cached layer of the fused decode block (model._fused_block) the router, the latent down and the record
# run before the mixer (they read the block input xs, as the mixer does), the expert cut follows them, and the device
# window is the mixer + its residual write + the cached experts; after the resume cut: + host_lat, the shared expert
# (which then hides resid.run's launch), the latent norm / up. Same programs, independent of each other: bitwise.
# Default on since job 3b (12-25, 14 cached layers: +470 / +521 us per step against the cache off, rows1 / rows3, vs
# +856 / +952 without A; tokens and cache decisions identical); 0 = the mixer first (the A/B and old order).
CACHED_PRE_MIXER = os.environ.get("NC95_EXPERT_CACHE_PRE_MIXER", "1") != "0"


def _relu2_bf16(ops, x, clamp, w_next=None):
    """Ops.bf16(Ops.relu2(x, clamp)) of a bf16 linear output. w_next (N29): the DS weight the result feeds: its
    activation shard is written by the relu2 program too (attached to the output, ops.ds_attach)."""
    if x.dtype == ttnn.bfloat16 and x.layout == ttnn.TILE_LAYOUT:
        rows = int(tuple(x.shape)[-2])
        if SMALL_FUSED and rows <= FUSED_ROWS:
            from models.demos.blackhole.nc95.tt.fused import relu2

            cfg = ops.ds_cfg(w_next, rows) if w_next is not None else None
            if cfg is not None and all(v == 1 for v in tuple(x.padded_shape)[:-2]) and tuple(x.padded_shape)[-2] == 32:
                return ops.ds_out(relu2.run(x, clamp, shard=cfg), w_next)
            return relu2.run(x, clamp)
        if RELU2_ROWS and rows > FUSED_ROWS and all(v == 1 for v in tuple(x.shape)[:-2]):
            from models.demos.blackhole.nc95.tt.fused import relu2

            return relu2.run_rows(x, clamp)
    return ops.bf16(Ops.relu2(x, clamp))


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
    _pre = None  # N38 A: an open pre() (route before the mixer) awaiting its post()

    WEIGHTS = (".gate", ".down", ".up", ".sw1", ".sw2", ".w1", ".w2")

    def __init__(self, ops: Ops, W: dict, name: str, ck, prefix: str, d, expert_ck="hifi4", streamed: bool = False):
        self.ops, self.d = ops, d
        self.E = d.n_experts // ops.tp
        self.k = d.topk_experts
        self.scale = d.routed_scale
        # every weight must be loaded, except a streamed cached layer's full experts (N38 S5: model.py leaves exactly
        # those out, expert_cache.streamed_blocks); checked here so a missing weight fails at load, naming the layer
        need = [s for s in self.WEIGHTS if not (streamed and s in (".w1", ".w2"))]
        missing = [name + s for s in need if W.get(name + s) is None]
        if missing:
            raise ValueError(f"{name}: weights not loaded: {missing}" + (" (a streamed cached layer)" if streamed else ""))
        if streamed and any(W.get(name + s) is not None for s in (".w1", ".w2")):
            raise ValueError(f"{name}: a streamed cached layer must not hold its full expert weights on the device")
        g = (W.get(name + s) for s in self.WEIGHTS)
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
        if ROUTE_FUSED:
            from models.demos.blackhole.nc95.tt.fused import moe_route

            self._route_fused = moe_route
            self.bias_rep = moe_route.replicate_rows(ck.f32(prefix + "router_biases"), mesh)
            self.card_off_u = moe_route.card_offsets(mesh, tp, self.E)
        if SMALL_FUSED:
            from models.demos.blackhole.nc95.tt.fused import resid

            self.lnorm_rep = resid.replicate_rows(ck.f32(prefix + "routed_expert_norm.weight"), mesh)
        # N38 expert cache (tt/cache_path.CachePath sets them on the cached layers; None: the cache off / resident)
        self.cache, self.cache_row, self.cache_layer = None, None, None
        self.banked = BANKED and EXPERTS_FUSED and FUSED_GROUPED and ROUTE_FUSED
        # N38 S5: a streamed cached layer has no full weights on the device (tt/stream: the prefill's bank buffers)
        self.streamed = self.w1 is None
        if self.streamed and not self.banked:
            raise ValueError(f"{name}: streamed expert weights need the banked fused paths")
        if self.banked and not self.streamed:
            from models.demos.blackhole.nc95.tt.fused import experts_idx, xlayout

            b1 = xlayout.Banked(*xlayout.relayout(self.w1, 1, 1, 0))
            b2 = xlayout.Banked(*xlayout.relayout(self.w2, 1, experts_idx.Q, 0))
            ttnn.deallocate(self.w1)
            ttnn.deallocate(self.w2)
            self.w1 = W[name + ".w1"] = b1
            self.w2 = W[name + ".w2"] = b2

    def route(self, xs, want_idx=False):
        """Dense routing weights [1, 1, T, 512] fp32 (zeros off the top-10); with want_idx also the top-10 expert ids
        (topk indices, [1, 1, T, 10])."""
        ops = self.ops
        logits = ops.linear(xs, self.gate, dtype=ttnn.float32, ck=ops.ck["hifi4"], xs=getattr(self, "_xsh", None))
        scores = ttnn.sigmoid(logits)
        keys = ttnn.add(scores, self.bias)
        vals, idx = ttnn.topk(keys, self.k, dim=-1, largest=True, sorted=True)
        T = int(tuple(keys.shape)[-2])
        thr = ttnn.slice(vals, [0, 0, 0, self.k - 1], [1, 1, T, self.k])
        w = ttnn.multiply(scores, ttnn.ge(keys, thr))
        w = ttnn.multiply(w, ttnn.reciprocal(ops.sum_last(w)))
        w = ttnn.multiply(w, self.scale)
        return (w, idx) if want_idx else w

    def route_slots(self, xs, dense=True):
        """route() + experts_indexed's slot glue in one program (indexed calls, <= 16 rows): (dense weights, local
        expert ids uint16 [1, 1, 1, k*T], slot weights fp32 [1, 1, k*T, 1]). dense=False (N40): the dense weights
        may be skipped (None); only return_routing reads them."""
        ops = self.ops
        logits = ops.linear(xs, self.gate, dtype=ttnn.float32, ck=ops.ck["hifi4"], xs=getattr(self, "_xsh", None))
        return self._route_fused.run(logits, self.bias_rep, self.card_off_u, k=self.k, e_local=self.E, scale=self.scale,
                                     dense=dense)

    def experts(self, lat, rl):
        """lat bf16 [1, 1, c, 768], rl fp32 [1, 1, c, E_local] -> fp32 [1, 1, c, 768] (this card's experts)."""
        assert not self.banked, "composed experts read the interleaved layout (NC95_XBANKED=0)"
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
        k, E = self.k, self.E
        S = k * c
        gid = ttnn.reshape(ttnn.typecast(idx, ttnn.float32), (1, 1, S, 1))  # global id per slot
        loc = ttnn.subtract(gid, self.card_off)
        valid = ttnn.multiply(ttnn.ge(loc, 0.0), ttnn.lt(loc, float(E)))
        ids = ttnn.multiply(loc, valid)  # remote slots -> local expert 0
        ids = ttnn.to_layout(ttnn.typecast(ttnn.reshape(ids, (1, 1, 1, S)), ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)
        rrep = routing if c == 1 else ttnn.repeat_interleave(routing, k, dim=2)  # [1, 1, S, 512]
        w = ops.sum_last(ttnn.multiply(ttnn.eq(self.ar_all, gid), rrep))  # routing weight of the slot's expert
        w = ttnn.multiply(w, valid)  # [1, 1, S, 1]
        return self.experts_slots(lat, ids, w)

    def experts_slots(self, lat, ids, w, rows=False, weights=None):
        """experts_indexed after the slot glue: ids uint16 row-major [1, 1, 1, S] (local ids), w fp32 [1, 1, S, 1].
        rows (N39): row-major fp32 live rows when the fused experts program runs (else TILE). weights (N38): the
        (w1, w2) to read instead of the layer's (a cached layer's K-slot pair; ids are then slots)."""
        ops = self.ops
        w1, w2 = (self.w1, self.w2) if weights is None else weights
        assert weights is None or self.banked, "slot weights are banked"
        c = int(tuple(lat.shape)[-2])
        k, H, L = self.k, self.d.expert_hidden, self.d.latent
        S = k * c
        key = ("idx", c, IDX_BW)
        if key not in self.cfg:
            self.cfg[key] = (_sparse_cfg(1, H, IDX_BW[0]), _sparse_cfg(1, L, IDX_BW[1]))
        c1, c2 = self.cfg[key]
        if EXPERTS_FUSED and c <= 8:
            from models.demos.blackhole.nc95.tt.fused import experts_idx

            from models.demos.blackhole.nc95.tt.fused import line_gather

            # N49 / B1 stage 2: the TP2 all-gather inside the experts program (Ops.all_reduce passes it through)
            gather = bool(rows) and line_gather.XIDX and line_gather.admit(c, ops.tp)
            return experts_idx.run(lat, ids, w, w1, w2, k, self.d.relu2_clamp, rows_out=rows, gather=gather)
        if self.banked:  # 9..16 rows: experts_idx on 8-row pieces (each row only reads its own k slots)
            from models.demos.blackhole.nc95.tt.fused import experts_idx

            outs = []
            for r0 in range(0, c, 8):
                r1 = min(c, r0 + 8)
                lp = ttnn.slice(lat, [0, 0, r0, 0], [1, 1, r1, L])
                ip = ttnn.slice(ids, [0, 0, 0, r0 * k], [1, 1, 1, r1 * k])
                wp = ttnn.slice(w, [0, 0, r0 * k, 0], [1, 1, r1 * k, 1])
                outs.append(experts_idx.run(lp, ip, wp, w1, w2, k, self.d.relu2_clamp))
                for t in (lp, ip, wp):
                    ttnn.deallocate(t)
            out = ttnn.concat(outs, dim=2)
            for t in outs:
                ttnn.deallocate(t)
            return out
        if SMALL_FUSED and c <= FUSED_ROWS:
            from models.demos.blackhole.nc95.tt.fused import relu2, slot_sum

            if c == 1:
                a = ttnn.repeat(ttnn.reshape(lat, (1, 1, 1, L)), (1, S, 1, 1))
            else:
                a = ttnn.repeat_interleave(ttnn.reshape(lat, (1, c, 1, L)), k, dim=1)  # [1, S, 1, 768]
            sp = self._spd
            h = ttnn.sparse_matmul(a, self.w1, sparsity=sp, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                                   program_config=c1, compute_kernel_config=self.eck, dtype=ttnn.bfloat16, memory_config=DRAM)
            h = relu2.run(ttnn.reshape(h, (1, S, 1, H)), self.d.relu2_clamp, gather=True)
            o = ttnn.sparse_matmul(h, self.w2, sparsity=sp, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                                   program_config=c2, compute_kernel_config=self.eck, dtype=ttnn.float32, memory_config=DRAM)
            ttnn.deallocate(h)
            return slot_sum.run(ttnn.reshape(o, (1, S, 1, L)), w, k)
        if not IDX_FLAT:
            w = ttnn.reshape(w, (1, S, 1, 1))
        if c == 1:
            a = ttnn.repeat(ttnn.reshape(lat, (1, 1, 1, L)), (1, S, 1, 1))
        else:
            a = ttnn.repeat_interleave(ttnn.reshape(lat, (1, c, 1, L)), k, dim=1)  # [1, S, 1, 768]
        sp = self._spd
        h = ttnn.sparse_matmul(a, self.w1, sparsity=sp, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                               program_config=c1, compute_kernel_config=self.eck, dtype=ttnn.bfloat16, memory_config=DRAM)
        if IDX_FLAT:  # elementwise on [1, 1, S, H] (each slot's row is not padded to a 32-row tile)
            h = ttnn.reshape(self.ops.bf16(Ops.relu2(ttnn.reshape(h, (1, 1, S, H)), self.d.relu2_clamp)), (1, S, 1, H))
        else:
            h = ttnn.reshape(h, (1, S, 1, H))
            h = self.ops.bf16(Ops.relu2(h, self.d.relu2_clamp))
        o = ttnn.sparse_matmul(h, self.w2, sparsity=sp, indices=ids, is_input_a_sparse=True, is_input_b_sparse=True,
                               program_config=c2, compute_kernel_config=self.eck, dtype=ttnn.float32, memory_config=DRAM)
        ttnn.deallocate(h)
        if IDX_FLAT:
            o = ttnn.multiply(ttnn.reshape(o, (1, 1, S, L)), w)
        else:
            o = ttnn.multiply(ttnn.reshape(o, (1, S, 1, L)), w)
            o = ttnn.reshape(o, (1, 1, S, L))
        if c == 1:
            return ttnn.sum(o, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"])
        o = ttnn.reshape(o, (1, c, k, L))
        return ttnn.reshape(ttnn.sum(o, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"]), (1, 1, c, L))

    def group_plan(self, ids, T):
        """Host bucket plan of the grouped path. ids: global top-k ids, long [T, k]. Per card: the card's (row, rank)
        slots sorted by local expert into buckets of GROUP_M rows (one expert each). Returns (NB, gather [tp, NB*M]
        token row per bucket row (pad: row 0), bucket expert [tp, NB] (pad: expert 0), combine [tp, T*k] bucket row of
        slot t*k+j (NB*M = zero row when the expert is on the other card))."""
        k, E, M, tp = self.k, self.E, GROUP_M, self.ops.tp
        plans = []
        for c in range(tp):
            loc = ids - c * E
            ok = (loc >= 0) & (loc < E)
            flat = torch.nonzero(ok.reshape(-1)).squeeze(1)  # slot ids t*k+j, local experts only
            e = loc.reshape(-1)[flat]
            order = torch.argsort(e, stable=True)
            flat, e = flat[order], e[order]
            cnt = torch.bincount(e, minlength=E)
            nb = (cnt + M - 1) // M
            bstart = torch.cumsum(nb, 0) - nb  # first bucket of each expert
            first = torch.cumsum(cnt, 0) - cnt  # first sorted slot of each expert
            rank = torch.arange(len(e)) - first[e]
            row = bstart[e] * M + rank
            plans.append((int(nb.sum()), flat, e, row, nb))
        NB = max(16, -(-max(p[0] for p in plans) // 16) * 16)
        gather = torch.zeros(tp, NB * M, dtype=torch.int32)
        bexp = torch.zeros(tp, NB, dtype=torch.int32)
        comb = torch.full((tp, T * k), NB * M, dtype=torch.int32)
        for c, (n, flat, e, row, nb) in enumerate(plans):
            gather[c, row] = (flat // k).int()
            bexp[c, :n] = torch.repeat_interleave(torch.arange(E), nb).int()
            comb[c, flat] = row.int()
        return NB, gather, bexp, comb

    def experts_grouped(self, lat, routing, idx, real=None):
        """Many rows (prefill): the card's routed (row, rank) slots are grouped by expert on the host (from the top-k
        ids) into buckets of GROUP_M rows; the bucket rows are gathered (`ttnn.embedding`), both expert matmuls run in
        sparse_matmul indexed mode over the NB buckets (each reads its expert once), and every slot's output row is
        gathered back (fp32 as bf16 hi + lo halves) and weighted-summed over the k ranks. lat bf16 [1, 1, T, 768],
        routing fp32 [1, 1, T, 512], idx [1, 1, T, k]. Returns fp32 [1, 1, T, 768] (this card's experts)."""
        ops, mesh = self.ops, self.ops.mesh
        if FUSED_GROUPED:
            return self.experts_fused(lat, routing, idx, real=real)
        T = int(tuple(lat.shape)[-2])
        k, H, L, M, tp = self.k, self.d.expert_hidden, self.d.latent, GROUP_M, ops.tp
        ids = card_tensors(idx)[0].reshape(-1)[: T * k].reshape(T, k).long()
        NB, gather, bexp, comb = self.group_plan(ids, T)
        shard = ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None
        up = lambda t, dt, lay: ttnn.from_torch(t, dtype=dt, layout=lay, device=mesh, mesh_mapper=shard)
        g_idx = up(gather, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        # sparse_matmul indexed mode takes at most E (the card's expert count) ids per call
        chunks = [(b0, min(NB, b0 + self.E)) for b0 in range(0, NB, self.E)]
        b_idx = [up(bexp[:, b0:b1].reshape(tp, 1, 1, b1 - b0).contiguous(), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
                 for b0, b1 in chunks]
        c_idx = up(comb, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        key = ("grp", M, GROUP_BW)
        if key not in self.cfg:
            self.cfg[key] = (_sparse_cfg(M, H, GROUP_BW[0]), _sparse_cfg(M, L, GROUP_BW[1]))
        c1, c2 = self.cfg[key]
        gck = ops.ck[GROUP_CK]
        lat_rm = ttnn.to_layout(ttnn.reshape(lat, (T, L)), ttnn.ROW_MAJOR_LAYOUT)
        a = ttnn.embedding(g_idx, lat_rm, layout=ttnn.TILE_LAYOUT, memory_config=DRAM)  # [1, NB*M, 768]
        a = ttnn.reshape(a, (1, NB, M, L))
        outs = []
        for (b0, b1), bi in zip(chunks, b_idx):
            ac = a if len(chunks) == 1 else ttnn.slice(a, [0, b0, 0, 0], [1, b1, M, L])
            h = ttnn.sparse_matmul(ac, self.w1, sparsity=self._spd, indices=bi, is_input_a_sparse=True,
                                   is_input_b_sparse=True, program_config=c1, compute_kernel_config=gck,
                                   dtype=ttnn.bfloat16, memory_config=DRAM)
            h = ttnn.reshape(h, (1, b1 - b0, M, H))
            h = ops.bf16(Ops.relu2(h, self.d.relu2_clamp))
            o = ttnn.sparse_matmul(h, self.w2, sparsity=self._spd, indices=bi, is_input_a_sparse=True,
                                   is_input_b_sparse=True, program_config=c2, compute_kernel_config=gck,
                                   dtype=ttnn.float32, memory_config=DRAM)
            ttnn.deallocate(h)
            outs.append(ttnn.reshape(o, ((b1 - b0) * M, L)))
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=0)
        o = ttnn.concat([o, ttnn.zeros((32, L), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh)], dim=0)
        hi = ttnn.typecast(o, ttnn.bfloat16)
        lo = ttnn.typecast(ttnn.subtract(o, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
        ttnn.deallocate(o)
        g = None
        for part in (hi, lo):
            v = ttnn.typecast(ttnn.embedding(c_idx, ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT), layout=ttnn.TILE_LAYOUT,
                                             memory_config=DRAM), ttnn.float32)  # [1, T*k, 768]
            g = v if g is None else ttnn.add(g, v)
        gid = ttnn.reshape(ttnn.typecast(idx, ttnn.float32), (1, 1, T * k, 1))
        w = ops.sum_last(ttnn.multiply(ttnn.eq(self.ar_all, gid), ttnn.repeat_interleave(routing, k, dim=2)))  # [1, 1, T*k, 1]
        o = ttnn.multiply(ttnn.reshape(g, (1, 1, T * k, L)), w)
        o = ttnn.reshape(o, (1, T, k, L))
        return ttnn.reshape(ttnn.sum(o, dim=2, keepdim=True, compute_kernel_config=ops.ck["hifi4"]), (1, 1, T, L))

    def experts_fused(self, lat, routing, idx, real=None):
        """experts_grouped as the fused moe_grouped kernels (N7 #2): no host sync on the top-k ids. Same inputs and
        output (fp32 [1, 1, T, 768], this card's experts)."""
        from models.demos.blackhole.nc95.tt.fused import moe_grouped as MG

        rl = self.ops.partition(routing, dim=-1)  # [1, 1, T, E_local] fp32
        if not self.streamed:
            return MG.routed(lat, idx, rl, self.owner(), self.w1, self.w2, clamp=self.d.relu2_clamp, real=real)
        w1, w2 = self.cache.stream_weights(self)  # N38 S5: queue 0 waits for this layer's upload
        out = MG.routed(lat, idx, rl, self.owner(), w1, w2, clamp=self.d.relu2_clamp, real=real)
        self.cache.stream_done(self)  # the buffer is free behind this layer's experts: the next upload into it
        return out

    def owner(self):
        """the fused experts' owner mask, uint16 [1, 512] per card (1 on the card's experts); made once (N52: at serving
        open via NC95Device.make_constants, so the first prompt allocates nothing that outlives it)"""
        owner = getattr(self, "_mg_owner", None)
        if owner is None:
            ops = self.ops
            own = torch.zeros(ops.tp, self.d.n_experts, dtype=torch.int32)
            for c in range(ops.tp):
                own[c, c * self.E : (c + 1) * self.E] = 1
            owner = ttnn.from_torch(own, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=ops.mesh,
                                    mesh_mapper=ttnn.ShardTensorToMesh(ops.mesh, dim=0) if ops.tp > 1 else None)
            self._mg_owner = owner
        return owner

    def __call__(self, xs, xf, return_routing=False, parts=False, real=None):
        """xs: shortcut read, xf: ffn read (bf16 [1, 1, T, 3072]). Returns fp32 [1, 1, T, 3072] (all-reduced).
        real (N32): of a fixed row form's T rows only the first `real` are routed through the grouped experts (pad
        rows: router and shared expert only; their routed part is 0)."""
        ops = self.ops
        T = int(tuple(xs.shape)[-2])
        indexed = T < INDEXED_ROWS and T * self.k <= self.E
        if self.banked and T > 16:
            indexed = False  # the banked layout has no composed indexed path: the fused grouped one
        if indexed:  # indexed mode: at most E ids per call
            if self.cached_call(T):
                assert self._pre is None, "MoELayer: a pre() without its post()"
                return self._call_cached(xs, xf, return_routing, parts)
            if ROUTE_FUSED and T <= 16:
                self._xsh = ops.ds_shard(xs, self.gate, self.down)  # one activation shard for gate and down (or None)
                try:
                    routing, ids, w = self.route_slots(xs, dense=return_routing)
                    lat = ops.linear(xs, self.down, xs=self._xsh)
                finally:
                    if self._xsh is not None:
                        ttnn.deallocate(self._xsh)
                    self._xsh = None
                fold = AR_FOLD and SMALL_FUSED and ops.tp > 1  # the latent norm sums the gathered parts
                acc = ops.all_reduce(self.experts_slots(lat, ids, w, rows=fold and ar_rows.admit(T, ops.tp)), parts=fold)
                return self._tail(acc, xf, routing, return_routing, parts)
            routing, idx = self.route(xs, want_idx=True)
            lat = ops.linear(xs, self.down)
            acc = ops.all_reduce(self.experts_indexed(lat, routing, idx))
            return self._tail(acc, xf, routing, return_routing, parts)
        if GROUPED_ROWS and T >= GROUPED_ROWS:
            routing, idx = self.route(xs, want_idx=True)
            lat = ops.linear(xs, self.down)
            acc = ops.all_reduce(self.experts_grouped(lat, routing, idx, real=real))
            return self._tail(acc, xf, routing, return_routing, parts)
        routing = self.route(xs)
        rl = ops.partition(routing, dim=-1)  # [1, 1, T, E_local]
        lat = ops.linear(xs, self.down)  # bf16 [1, 1, T, 768]
        chunks = []
        for c0 in range(0, T, EXPERT_CHUNK):
            c1 = min(T, c0 + EXPERT_CHUNK)
            if c0 == 0 and c1 == T:
                chunks.append(self.experts(lat, rl))
            else:
                chunks.append(self.experts(ttnn.slice(lat, [0, 0, c0, 0], [1, 1, c1, self.d.latent]),
                                          ttnn.slice(rl, [0, 0, c0, 0], [1, 1, c1, self.E])))
        acc = chunks[0] if len(chunks) == 1 else ttnn.concat(chunks, dim=2)
        acc = ops.all_reduce(acc)  # [1, 1, T, 768] fp32, all experts
        return self._tail(acc, xf, routing, return_routing, parts)

    def cached_call(self, T: int) -> bool:
        """The cached path's condition (``__call__``'s, and model._fused_block's choice of pre / post)."""
        indexed = T < INDEXED_ROWS and T * self.k <= self.E and not (self.banked and T > 16)
        return bool(indexed and self.cache is not None and ROUTE_FUSED and T <= 16)

    def _pre_route(self, xs, return_routing):
        ops, cache = self.ops, self.cache
        T = int(tuple(xs.shape)[-2])
        self._xsh = ops.ds_shard(xs, self.gate, self.down)
        try:
            lat = ops.linear(xs, self.down, xs=self._xsh)
            logits = ops.linear(xs, self.gate, dtype=ttnn.float32, ck=ops.ck["hifi4"], xs=self._xsh)
            routing, ids, w = self._route_fused.run(logits, self.bias_rep, self.card_off_u, k=self.k, e_local=self.E,
                                                    scale=self.scale, dense=return_routing,
                                                    remap=cache.remap(self, T, lat))
        finally:
            if self._xsh is not None:
                ttnn.deallocate(self._xsh)
            self._xsh = None
        cache.cut(self, T)
        return T, lat, routing, ids, w

    def pre(self, xs):
        """N38 A, before the block's mixer: down, gate, the remapped route + record, the expert cut. The caller must
        call :meth:`post` (or :meth:`abort_pre` on an exception) before anything else of this layer."""
        assert self._pre is None, "MoELayer.pre twice without post"
        T = int(tuple(xs.shape)[-2])
        assert self.cached_call(T), T
        self._pre = self._pre_route(xs, False)
        return self._pre

    def abort_pre(self) -> None:
        self._pre = None

    def post(self, xf, pre, parts=False):
        """N38 A, after the mixer's residual write: the cached experts (the window's end), the resume cut, + host_lat,
        the shared expert, the latent norm / up, the combine."""
        assert pre is not None and pre is self._pre, "MoELayer.post without its pre"
        self._pre = None
        ops, cache = self.ops, self.cache
        T, lat, routing, ids, w = pre
        fold = AR_FOLD and SMALL_FUSED and ops.tp > 1
        rows = fold and ar_rows.admit(T, ops.tp)
        zfold = self._zfold(parts, T)
        acc = self.experts_slots(lat, ids, w, rows=rows, weights=cache.weights(self))
        cache.resume(self, T)
        acc = ttnn.add(acc, cache.host_lat(T, acc))
        part = self._shared(xf, zfold)
        pg = ops.all_reduce(part, parts=True) if zfold else None
        routed = self._routed(ops.all_reduce(acc, parts=fold))
        return self._combine(part, routed, zfold, parts, pg)

    def _call_cached(self, xs, xf, return_routing, parts):
        """N38: the indexed fused path of a cached layer (tt/cache_path): down before the route (the remapped route
        records lat), the expert cut after it, the cached experts and the shared expert in the device window, the resume
        cut, the host's miss sum (host_lat, in the experts output's layout: N39 rows or TILE) added before the latent
        all-reduce. Same ops as the resident path but the add (probe: + 0.0) and the order (down / gate; in the window the
        shared expert before the cached experts, CACHED_SHARED_FIRST: independent programs)."""
        ops, cache = self.ops, self.cache
        T, lat, routing, ids, w = self._pre_route(xs, return_routing)
        fold = AR_FOLD and SMALL_FUSED and ops.tp > 1  # the latent norm sums the gathered parts
        rows = fold and ar_rows.admit(T, ops.tp)
        zfold = self._zfold(parts, T)
        if CACHED_SHARED_FIRST:
            part = self._shared(xf, zfold)
            pg = ops.all_reduce(part, parts=True) if zfold else None
            acc = self.experts_slots(lat, ids, w, rows=rows, weights=cache.weights(self))
        else:
            acc = self.experts_slots(lat, ids, w, rows=rows, weights=cache.weights(self))
            part = self._shared(xf, zfold)
            pg = ops.all_reduce(part, parts=True) if zfold else None
        cache.resume(self, T)
        acc = ttnn.add(acc, cache.host_lat(T, acc))  # N49 gathered parts: host_lat is too (cache_path)
        routed = self._routed(ops.all_reduce(acc, parts=fold))
        out = self._combine(part, routed, zfold, parts, pg)
        return (out, routing) if return_routing else out

    def _routed(self, acc):
        ops = self.ops
        T = int(tuple(acc.shape)[-2])
        if SMALL_FUSED and T <= FUSED_ROWS:
            from models.demos.blackhole.nc95.tt.fused import resid

            # bf16(rms(bf16(acc))); acc may be the gathered parts [tp, 1, T, 768] (summed in card order inside)
            xn = resid.norm(acc, self.lnorm_rep, shard=ops.ds_cfg(self.up, T))  # N29: + up's activation shard
            return ops.linear(ops.ds_out(xn, self.up), self.up, dtype=ttnn.float32)
        acc = ops.f32(ops.bf16(acc))  # reference rounding point r(acc) before the latent norm
        return ops.linear(ops.rms(acc, self.lnorm), self.up, dtype=ttnn.float32)  # replicated

    def _zfold(self, parts, T):
        """the shared expert's partial goes to the residual write as gathered parts (resid.ZParts)"""
        return self.ops.tp > 1 and parts and AR_FOLD and T <= FUSED_ROWS

    def _shared(self, xf, zfold):
        ops = self.ops
        sh = _relu2_bf16(ops, ops.linear(xf, self.sw1), self.d.relu2_clamp, self.sw2)
        return ops.linear_ar(sh, self.sw2, parts=zfold)  # N39: row-major live rows when gathered for the residual write

    def _tail(self, acc, xf, routing, return_routing, parts=False):
        T = int(tuple(acc.shape)[-2])
        routed = self._routed(acc)
        zfold = self._zfold(parts, T)
        out = self._combine(self._shared(xf, zfold), routed, zfold, parts)
        return (out, routing) if return_routing else out

    def _combine(self, part, routed, zfold, parts, pg=None):
        """pg: part's all-gathered parts when the caller already ran that all-reduce (the cached path's window)."""
        ops = self.ops
        if zfold:
            from models.demos.blackhole.nc95.tt.fused import resid

            if pg is None:
                pg = ops.all_reduce(part, parts=True)
            out = resid.ZParts(pg, routed, 1.0 / ops.tp)  # summed in the residual write
        elif ops.tp > 1:
            part = ttnn.add(part, ttnn.multiply(routed, 1.0 / ops.tp))
            out = ops.all_reduce(part, parts=parts)
        else:
            out = ttnn.add(part, routed)
        return out


class DenseFFN:
    def __init__(self, ops: Ops, W: dict, name: str, d):
        self.ops, self.d = ops, d
        self.w1, self.w2 = W[name + ".w1"], W[name + ".w2"]

    def __call__(self, xf, parts=False):
        ops = self.ops
        h = _relu2_bf16(ops, ops.linear(xf, self.w1), self.d.relu2_clamp, self.w2)
        return ops.all_reduce(ops.linear_ar(h, self.w2, parts=parts), parts=parts)
