# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GDP mixer (gated delta product, 3 householders) as a composed ttnn chain; card c owns heads 12c..12c+11.

Projections and the causal conv run over all T rows at once; the recurrence runs token by token on the fp32 state
[1, H, 64, 128] (v rows, k columns) with multiply + sum only (fp32 exact; fp32 matmul would be TF32-limited):
    S *= exp(g_t);  for i in 0..2: u = beta_ti (v_ti - S k_ti);  S += u k_ti^T;   o_t = S q_t
Per-token operands are laid out so one leading-dim slice yields each of them: q [T, H, 1, 128], k [3T, H, 1, 128]
(row 3t+i), v [3T, H, 64, 1], beta [3T, H, 1, 1], eg [T, H, 1, 1].
"""

from __future__ import annotations

import torch
import ttnn

from models.demos.blackhole.nc95.tt.ops import DRAM, Ops


class GDPLayer:
    def __init__(self, ops: Ops, W: dict, name: str, ck, prefix: str, d):
        """W: device matrices (wqkvz, wdb, wo); ck: Checkpoint for the vectors; prefix 'layers.<i>.attention.'."""
        self.ops, self.d = ops, d
        tp = ops.tp
        self.H = d.gdp_heads // tp
        H, dk, dv, nh = self.H, d.gdp_dk, d.gdp_dv, d.householders
        self.dk, self.dv, self.nh = dk, dv, nh
        self.nq, self.nk, self.nv = H * dk, H * nh * dk, H * nh * dv
        self.C = self.nq + self.nk + self.nv
        self.wqkvz, self.wdb, self.wo = W[name + ".wqkvz"], W[name + ".wdb"], W[name + ".wo"]
        mesh = ops.mesh

        def per_card(fn):
            return torch.stack([fn(c) for c in range(tp)])  # [tp, ...] sharded on dim 0

        def sh(x):
            return ttnn.from_torch(
                x.float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None, memory_config=DRAM,
            )

        conv = torch.cat([ck.f32(prefix + "q_conv1d.weight"), ck.f32(prefix + "k_conv1d.weight"), ck.f32(prefix + "v_conv1d.weight")])
        nq, nk, nv = d.gdp_heads * dk, d.gdp_heads * nh * dk, d.gdp_heads * nh * dv

        def conv_card(c):
            q = conv[c * self.nq : (c + 1) * self.nq]
            k = conv[nq + c * self.nk : nq + (c + 1) * self.nk]
            v = conv[nq + nk + c * self.nv : nq + nk + (c + 1) * self.nv]
            return torch.cat([q, k, v]).t().reshape(4, 1, 1, self.C)  # tap j: [1, 1, C]

        taps = per_card(conv_card)  # [tp, 4, 1, 1, C]
        self.taps = [sh(taps[:, j].reshape(tp, 1, 1, self.C)) for j in range(4)]  # each [1, 1, 1, C] per card
        A = torch.exp(ck.f32(prefix + "decay.A_log"))
        dt = ck.f32(prefix + "decay.dt_bias")
        self.negA = sh(per_card(lambda c: -A[c * H : (c + 1) * H]).reshape(tp, 1, 1, H))
        self.dt_bias = sh(per_card(lambda c: dt[c * H : (c + 1) * H]).reshape(tp, 1, 1, H))
        onw = ck.f32(prefix + "o_norm.weight")
        self.o_norm = sh(per_card(lambda c: onw[c * H * dv : (c + 1) * H * dv]).reshape(tp, 1, 1, H * dv))

    # ------------------------------------------------------------------------------------------------ state
    def new_state(self):
        mesh = self.ops.mesh
        z = lambda shape: ttnn.from_torch(  # noqa: E731
            torch.zeros(shape), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM,
        )
        return {"S": z((1, self.H, self.dv, self.dk)), "conv": [z((1, 1, 1, self.C)) for _ in range(3)]}

    # ------------------------------------------------------------------------------------------------ forward
    def __call__(self, x, st):
        """x: bf16 [1, 1, T, 3072] (normed mixer read). Returns the fp32 all-reduced output [1, 1, T, 3072]."""
        ops = self.ops
        T = int(tuple(x.shape)[-2])
        H, dk, dv, nh, C = self.H, self.dk, self.dv, self.nh, self.C
        P = ops.linear(x, self.wqkvz)  # bf16 [1, 1, T, C + H*dv]
        db = ops.f32(ops.linear(x, self.wdb))  # [1, 1, T, 64]: decay(H) | beta(3H) | pad
        qkv = ops.f32(ttnn.slice(P, [0, 0, 0, 0], [1, 1, T, C]))
        z = ops.f32(ttnn.slice(P, [0, 0, 0, C], [1, 1, T, C + H * dv]))
        ttnn.deallocate(P)

        # causal depthwise conv (k=4) with the carried last-3 inputs, then silu
        s0, s1, s2 = st["conv"]
        if T == 1:
            y = ttnn.multiply(s0, self.taps[0])
            y = ttnn.add(y, ttnn.multiply(s1, self.taps[1]))
            y = ttnn.add(y, ttnn.multiply(s2, self.taps[2]))
            y = ttnn.add(y, ttnn.multiply(qkv, self.taps[3]))
            st["conv"] = [s1, s2, qkv]
        else:
            xc = ttnn.concat([s0, s1, s2, qkv], dim=2)  # [1, 1, 3 + T, C]
            y = None
            for j in range(4):
                term = ttnn.multiply(ttnn.slice(xc, [0, 0, j, 0], [1, 1, j + T, C]), self.taps[j])
                y = term if y is None else ttnn.add(y, term)
            st["conv"] = [ttnn.slice(xc, [0, 0, T + j, 0], [1, 1, T + j + 1, C]) for j in range(3)]
            ttnn.deallocate(xc)
        y = ttnn.silu(y)

        # gates over all rows: eg = exp(-A softplus(decay + dt_bias)), beta = sigmoid(beta logit)
        eg_all = ttnn.exp(ttnn.multiply(ttnn.softplus(ttnn.add(ttnn.slice(db, [0, 0, 0, 0], [1, 1, T, H]), self.dt_bias)), self.negA))
        beta_all = ttnn.sigmoid(ttnn.slice(db, [0, 0, 0, H], [1, 1, T, H + H * nh]))  # (t, h, i)
        S = st["S"]
        outs = []
        for c0 in range(0, T, self.CHUNK):
            c1 = min(T, c0 + self.CHUNK)
            S, o = self._recur(S, y, eg_all, beta_all, c0, c1)
            outs.append(o)
        st["S"] = S
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)  # [1, 1, T*H, dv]

        # RMSNormGated (group dv, silu gate, norm after gating), then wo (row parallel) + all-reduce
        gz = ttnn.multiply(o, ttnn.silu(ttnn.reshape(z, (1, 1, T * H, dv))))
        on = ttnn.reshape(ops.rms(gz, None), (1, 1, T, H * dv))
        on = ttnn.multiply(on, self.o_norm)
        out = ops.linear(on, self.wo, dtype=ttnn.float32)
        return ops.all_reduce(out)

    CHUNK = 128  # tokens per per-token-layout chunk (the [3c, H, 1, 128] tile-padded layouts are 32x their data)

    def _recur(self, S, y, eg_all, beta_all, c0, c1):
        """Recurrence over tokens c0..c1-1 of the conv output y [1, 1, T, C]. Returns (S, o [1, 1, n*H, dv])."""
        ops = self.ops
        H, dk, dv, nh, C = self.H, self.dk, self.dv, self.nh, self.C
        n = c1 - c0
        q = ops.l2norm(ttnn.reshape(ttnn.slice(y, [0, 0, c0, 0], [1, 1, c1, self.nq]), (1, 1, n * H, dk)))
        q = ttnn.reshape(ttnn.multiply(q, dk**-0.5), (n, H, 1, dk))
        k = ops.l2norm(ttnn.reshape(ttnn.slice(y, [0, 0, c0, self.nq], [1, 1, c1, self.nq + self.nk]), (1, 1, n * H * nh, dk)))
        k = ttnn.reshape(ttnn.permute(ttnn.reshape(k, (n, H, nh, dk)), (0, 2, 1, 3)), (n * nh, H, 1, dk))
        v = ttnn.slice(y, [0, 0, c0, self.nq + self.nk], [1, 1, c1, C])
        v = ttnn.reshape(ttnn.permute(ttnn.reshape(v, (n, H, nh, dv)), (0, 2, 1, 3)), (n * nh, H, dv, 1))
        eg = ttnn.reshape(ttnn.slice(eg_all, [0, 0, c0, 0], [1, 1, c1, H]), (n, H, 1, 1))
        beta = ttnn.slice(beta_all, [0, 0, c0, 0], [1, 1, c1, H * nh])
        beta = ttnn.reshape(ttnn.permute(ttnn.reshape(beta, (n, H, nh, 1)), (0, 2, 1, 3)), (n * nh, H, 1, 1))
        outs = []
        for t in range(n):
            if n == 1:
                qt, et = q, eg
            else:
                qt = ttnn.slice(q, [t, 0, 0, 0], [t + 1, H, 1, dk])
                et = ttnn.slice(eg, [t, 0, 0, 0], [t + 1, H, 1, 1])
            S = ttnn.multiply(S, et)
            for i in range(nh):
                r = t * nh + i
                if n == 1 and nh == 1:
                    kt, vt, bt = k, v, beta
                else:
                    kt = ttnn.slice(k, [r, 0, 0, 0], [r + 1, H, 1, dk])
                    vt = ttnn.slice(v, [r, 0, 0, 0], [r + 1, H, dv, 1])
                    bt = ttnn.slice(beta, [r, 0, 0, 0], [r + 1, H, 1, 1])
                sk = ops.sum_last(ttnn.multiply(S, kt))  # [1, H, dv, 1]
                u = ttnn.multiply(ttnn.subtract(vt, sk), bt)
                S = ttnn.add(S, ttnn.multiply(u, kt))
            outs.append(ops.sum_last(ttnn.multiply(S, qt)))  # [1, H, dv, 1]
        o = outs[0] if n == 1 else _concat0(outs)  # [n, H, dv, 1]
        return S, ttnn.reshape(o, (1, 1, n * H, dv))


def _concat0(xs, group=64):
    """Concatenate many [1, ...] tensors along dim 0 in groups (bounded op arity)."""
    while len(xs) > 1:
        xs = [ttnn.concat(xs[i : i + group], dim=0) if len(xs[i : i + group]) > 1 else xs[i] for i in range(0, len(xs), group)]
    return xs[0]
