# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSA mixer (sparse MQA: 16 q heads x 256, one NoPE KV head, indexer top-2048) as a composed ttnn chain.

Card c owns q heads 8c..8c+7; K, V and the indexer (q, k, weights) are computed on every card (one KV head), and the
KV caches K [1, 1, Smax, 256], V, IK [1, 1, Smax, 128] (bf16) are replicated. wo is row parallel + all-reduce.

Attention per query chunk (<= 128 rows; keys padded to a multiple of 32 and masked):
    scores = q K^T / 16 (fp32 accumulate) + mask;  mask = causal, and, when a row has more than 2048 causal keys,
    the indexer top-2048: score_i = sum_h relu(qi_h . ik) * w_h (fp32), threshold = the 2048th largest causal score
    (`ttnn.sort`, exact fp32), keep keys >= threshold (ties at the threshold may keep a few more than 2048).
Rows with <= 2048 causal keys keep all of them (the 2048th largest is -inf), which is the reference's dense case.
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.ops import DRAM, Ops

NEG = float("-inf")


def ceil32(n):
    return (n + 31) // 32 * 32


class DSALayer:
    def __init__(self, ops: Ops, W: dict, name: str, ck, prefix: str, d, max_ctx: int):
        self.ops, self.d = ops, d
        self.Hq = d.att_heads // ops.tp
        self.hd, self.ihd, self.ih = d.att_head_dim, d.idx_head_dim, d.idx_heads
        self.topk = d.idx_topk
        self.max_ctx = ceil32(max_ctx)
        self.wqkv, self.iwq, self.iwp, self.wo = (W[name + s] for s in (".wqkv", ".iwq", ".iwp", ".wo"))
        mesh = ops.mesh

        def rep(x):
            return ttnn.from_torch(
                x.float().reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM,
            )

        a = prefix + "indexer."
        self.iq_w, self.iq_b = rep(ck.f32(a + "q_input_norm.weight")), rep(ck.f32(a + "q_input_norm.bias"))
        self.ik_w, self.ik_b = rep(ck.f32(a + "k_norm.weight")), rep(ck.f32(a + "k_norm.bias"))
        self.idx_eps = d.idx_eps
        self.w_scale = d.idx_head_dim**-0.5 * d.idx_heads**-0.5

    def new_state(self):
        mesh = self.ops.mesh

        def z(w):
            return ttnn.from_torch(
                torch.zeros(1, 1, self.max_ctx, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM,
            )

        return {"k": z(self.hd), "v": z(self.hd), "ik": z(self.ihd)}

    # ------------------------------------------------------------------------------------------------ projections
    def project(self, x):
        """q [1, 1, T, Hq*256] bf16, k/v [1, 1, T, 256] bf16, qi [1, 1, T, 512] bf16, ki [1, 1, T, 128] bf16,
        wts [1, 1, T, 4] fp32 (scaled)."""
        ops = self.ops
        T = int(tuple(x.shape)[-2])
        nq = self.Hq * self.hd
        P = ops.linear(x, self.wqkv)  # [1, 1, T, nq + 256 + 256 + 128]
        q = ttnn.slice(P, [0, 0, 0, 0], [1, 1, T, nq])
        k = ttnn.slice(P, [0, 0, 0, nq], [1, 1, T, nq + self.hd])
        v = ttnn.slice(P, [0, 0, 0, nq + self.hd], [1, 1, T, nq + 2 * self.hd])
        ikr = ttnn.slice(P, [0, 0, 0, nq + 2 * self.hd], [1, 1, T, nq + 2 * self.hd + self.ihd])
        ttnn.deallocate(P)
        qi = ops.linear(ops.layer_norm(x, self.iq_w, self.iq_b, self.idx_eps), self.iwq)
        ki = ops.bf16(ops.layer_norm(ikr, self.ik_w, self.ik_b, self.idx_eps))
        w = ops.f32(ops.linear(x, self.iwp))
        wts = ttnn.multiply(ttnn.slice(w, [0, 0, 0, 0], [1, 1, T, self.ih]), self.w_scale)
        return q, k, v, qi, ki, wts

    def write_cache(self, st, pos, k, v, ki):
        T = int(tuple(k.shape)[-2])
        for name, x in (("k", k), ("v", v), ("ik", ki)):
            if T == 1:
                ttnn.update_cache(st[name], x, pos)
            else:
                assert pos % 32 == 0, f"prefill chunks start tile-aligned (pos {pos})"
                ttnn.fill_cache(st[name], x, 0, update_idx=pos)

    # ------------------------------------------------------------------------------------------------ attention
    def attend(self, q, qi, wts, st, qpos0, nkeys, masks):
        """One query chunk: q [1, 1, c, Hq*256], qi [1, 1, c, 512], wts [1, 1, c, 4]; queries at positions
        qpos0..qpos0+c-1 attend causally over cache rows < nkeys. masks: MaskCache. Returns bf16 [1, 1, c, Hq*256]."""
        ops = self.ops
        c = int(tuple(q.shape)[-2])
        Sp = ceil32(nkeys)
        K = ttnn.slice(st["k"], [0, 0, 0, 0], [1, 1, Sp, self.hd])
        V = ttnn.slice(st["v"], [0, 0, 0, 0], [1, 1, Sp, self.hd])
        qh = ttnn.permute(ttnn.reshape(q, (1, c, self.Hq, self.hd)), (0, 2, 1, 3))  # [1, Hq, c, 256]
        sc = ttnn.matmul(qh, K, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
        sc = ttnn.multiply(sc, self.hd**-0.5)
        mask = masks.causal(qpos0, c, Sp)  # [1, 1, c, Sp] fp32 0 / -inf
        if qpos0 + c > self.topk:  # some row has more than topk causal keys: indexer selection
            IK = ttnn.slice(st["ik"], [0, 0, 0, 0], [1, 1, Sp, self.ihd])
            qih = ttnn.permute(ttnn.reshape(qi, (1, c, self.ih, self.ihd)), (0, 2, 1, 3))  # [1, 4, c, 128]
            isc = ttnn.matmul(qih, IK, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
            wh = ttnn.reshape(ttnn.permute(ttnn.reshape(wts, (1, c, self.ih, 1)), (0, 2, 1, 3)), (1, self.ih, c, 1))
            isc = ttnn.sum(ttnn.multiply(ttnn.relu(isc), wh), dim=1, keepdim=True, compute_kernel_config=ops.ck["hifi4"])
            isc = ttnn.add(isc, mask)  # [1, 1, c, Sp], -inf outside the causal keys
            srt, _ = ttnn.sort(isc, dim=-1, descending=True)
            thr = ttnn.slice(srt, [0, 0, 0, self.topk - 1], [1, 1, c, self.topk])
            ttnn.deallocate(srt)
            keep = ttnn.ge(isc, thr)  # 1.0 / 0.0
            sel = ttnn.where(keep, mask, NEG)
            sc = ttnn.add(sc, sel)
        else:
            sc = ttnn.add(sc, mask)
        p = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=ops.ck["hifi4"])
        o = ttnn.matmul(p, V, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)  # [1, Hq, c, 256]
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, c, self.Hq * self.hd))
        return ops.bf16(o)

    def __call__(self, x, st, pos, masks, chunk=128):
        """x bf16 [1, 1, T, 3072] at positions pos..pos+T-1 (cache rows < pos already written)."""
        ops = self.ops
        T = int(tuple(x.shape)[-2])
        q, k, v, qi, ki, wts = self.project(x)
        self.write_cache(st, pos, k, v, ki)
        outs = []
        for c0 in range(0, T, chunk):
            c1 = min(T, c0 + chunk)
            sl = lambda t: t if (c0 == 0 and c1 == T) else ttnn.slice(t, [0, 0, c0, 0], [1, 1, c1, int(tuple(t.shape)[-1])])  # noqa: E731
            outs.append(self.attend(sl(q), sl(qi), sl(wts), st, pos + c0, pos + c1, masks))
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        out = ops.linear(o, self.wo, dtype=ttnn.float32)
        return ops.all_reduce(out)


class MaskCache:
    """Additive causal masks [1, 1, c, Sp] (0 where key <= query position, -inf elsewhere incl. key padding),
    built on the host and uploaded once per (qpos0, c, Sp) within a forward pass (shared by all DSA layers)."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.cache = {}

    def causal(self, qpos0, c, Sp):
        key = (qpos0, c, Sp)
        m = self.cache.get(key)
        if m is None:
            qp = torch.arange(qpos0, qpos0 + c).view(c, 1)
            kp = torch.arange(Sp).view(1, Sp)
            mt = torch.where(kp <= qp, 0.0, NEG).view(1, 1, c, Sp)
            m = ttnn.from_torch(mt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM)
            self.cache[key] = m
        return m

    def clear(self):
        self.cache.clear()
