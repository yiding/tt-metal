# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Composed ttnn building blocks for nc95 (no fused kernels, no core-op changes).

Precision rules (measured on the simulator, see the N3 note):
- fp32 elementwise ops and `ttnn.sum` are exact fp32 (SFPU); fp32 `ttnn.matmul` is TF32-limited (1.5e-3 relative),
  so fp32 state math is done with multiply + sum, never matmul;
- `ttnn.rms_norm` loses ~1e-2 absolute even on fp32 input: norms are composed (sum of squares, rsqrt, multiply);
- `ttnn.reduce_scatter` (hence the composed all-reduce) sums fp32 at ~bf16 precision: the TP all-reduce here is an
  exact fp32 all-gather on a new leading dim + a local fp32 sum;
- fp32 -> bf16 `typecast` rounds to nearest even, like the oracle's bf16 rounding points.
Residual streams and every reduction stay fp32; matmul inputs are bf16 (as the bf16 reference rounds them).
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt.head import ChunkedHead

DRAM = ttnn.DRAM_MEMORY_CONFIG


# N27: ttnn.all_gather allocates two global semaphores (L1_SMALL, every worker core) per program-cache entry, i.e. per
# distinct input shape, and holds them while the entry lives. Prefill chunk tails of every length would add a set per
# length and CCL call site until L1_SMALL is full (N23: OOM after ~95 distinct prompt lengths). Calls with more than
# CCL_ROW_FREE rows are therefore gathered with their rows zero-padded to a bucket (powers of two from 32 to 256, then
# multiples of 256) and sliced back: bitwise the same rows, a bounded set of gather shapes (~11 row buckets per call
# site for chunks up to 2048 rows). Decode / verify rows (<= 16) are gathered unpadded. "0" = unpadded (the N23 leak).
CCL_ROW_BUCKETS = os.environ.get("NC95_CCL_ROW_BUCKETS", "1") != "0"
CCL_ROW_FREE = 16


def ccl_rows(T: int) -> int:
    """the row bucket of a T-row gather (T itself up to CCL_ROW_FREE)"""
    if T <= CCL_ROW_FREE or not CCL_ROW_BUCKETS:
        return T
    if T <= 256:
        b = 32
        while b < T:
            b *= 2
        return b
    return (T + 255) // 256 * 256


def pad_rows(x, Tp: int):
    """x [..., T, N] TILE zero-padded to Tp rows. The rows T..Tp-1 are zeros, not x's tile-padding contents: x's
    implicit tile padding is zeroed first (in place; a pad that stays within x's last tile row returns x's buffer)."""
    shape = list(tuple(x.shape))
    if shape[-2] % 32:
        ttnn.fill_implicit_tile_padding(x, 0.0)
    return ttnn.pad(x, [(0, 0)] * (len(shape) - 2) + [(0, Tp - shape[-2]), (0, 0)], 0.0)


class Ops:
    def __init__(self, mesh):
        self.mesh = mesh
        self.tp = R.tp()
        self.cc = R.collectives()
        self.ck = R.compute_configs(mesh)
        self.mm_ck = self.ck["hifi4"]
        from models.demos.blackhole.nc95.tt import dsmm

        self.ds = dsmm.Registry()
        self._ds_att = {}  # N29 producer-written activation shards (ds_attach)
        self._outs_att = {}  # outs_attach
        if self.tp == 2:
            from models.demos.blackhole.nc95.tt.fused import line_gather

            line_gather.prepare(mesh)  # N49 / B1: the fused gathers' global semaphores, made before any capture

    # ------------------------------------------------------------------------------------------- dtype
    @staticmethod
    def bf16(x):
        return x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, ttnn.bfloat16)

    @staticmethod
    def f32(x):
        return x if x.dtype == ttnn.float32 else ttnn.typecast(x, ttnn.float32)

    # ------------------------------------------------------------------------------------------- linear
    def linear(self, x, w, dtype=ttnn.bfloat16, ck=None, xs=None, rows=False):
        """x @ w. A weight relaid DRAM-sharded (tt/dsmm.py) runs the DRAM-sharded program for T <= 32 rows (xs: x
        already in its activation shard, from ds_shard) and an interleaved copy of the weight for longer inputs.
        rows (N39, via linear_ar only): the DS output unsharded as row-major fp32 live rows (tt/fused/ar_rows)."""
        if isinstance(w, ChunkedHead):  # the LM head in chunks of columns (tt/head.py)
            assert not rows
            own = self.ds_take(x, w.plan) if self._ds_att else None  # its shard, written by the producer of x (ds_attach)
            if own is None:
                return w(self.bf16(x), dtype, ck or self.mm_ck)
            try:
                return w(x, dtype, ck or self.mm_ck, xs=own)
            finally:
                ttnn.deallocate(own)
        plan = self.ds.plan(w)
        if plan is None:
            assert not rows
            from models.demos.blackhole.nc95.tt import mmcfg

            xb = self.bf16(x)
            pc = mmcfg.linear_config(xb, w) if int(tuple(x.shape)[-2]) > 32 else None  # N32: prefill rows, see mmcfg
            return ttnn.matmul(xb, w, dtype=dtype, memory_config=DRAM, compute_kernel_config=ck or self.mm_ck, program_config=pc)
        from models.demos.blackhole.nc95.tt import dsmm

        if int(tuple(x.shape)[-2]) <= 32:
            if xs is None:  # N29: x's activation shard written by its producer (ds_attach): use it once, then free
                own = self.ds_take(x, plan)
                if own is not None:
                    try:
                        return dsmm.linear(x, w, plan, dtype=dtype, ck=ck or self.mm_ck, xs=own, rows=rows)
                    finally:
                        ttnn.deallocate(own)
            return dsmm.linear(self.bf16(x), w, plan, dtype=dtype, ck=ck or self.mm_ck, xs=xs, rows=rows)
        assert not rows
        return dsmm.prefill_linear(self.bf16(x), w, dtype=dtype, ck=ck or self.mm_ck)

    def linear_ar(self, x, w, parts=False):
        """fp32 x @ w, the TP partial of an all-reduce. parts (the gathered parts go to resid.run) and N39's rows form
        admitted (tt/fused/ar_rows: TP2, T <= 16, a DRAM-sharded weight): row-major live rows, already gathered by the
        unshard (N49, `ar_rows.pages(2, T, N)`), else TILE. The input side is linear's (N29: a producer-written activation
        shard is taken), only the output unshard differs."""
        from models.demos.blackhole.nc95.tt.fused import ar_rows

        T = int(tuple(x.shape)[-2])
        rows = bool(parts) and self.ds.plan(w) is not None and ar_rows.admit(T, self.tp)
        return self.linear(x, w, dtype=ttnn.float32, rows=rows)

    def ds_shard(self, x, *ws):
        """x in the activation shard every one of ws (DRAM-sharded weights of the same K) reads, or None (one of them
        is interleaved, the plans' shards differ, or T > 32). The caller passes it as xs= and deallocates it."""
        plans = [self.ds.plan(w) for w in ws]
        if any(p is None for p in plans) or int(tuple(x.shape)[-2]) > 32:
            return None
        if len({(p.k, p.cores) for p in plans}) != 1:
            return None
        own = self.ds_take(x, plans[0])
        if own is not None:
            return own
        from models.demos.blackhole.nc95.tt import dsmm

        return dsmm.shard_x(self.bf16(x), plans[0])

    # N29: activation shards written by the producer of x (tt/fused/resid shards=), so the DS linears of x skip
    # shard_x (a to_memory_config program per linear input). Keyed by id(x) with x kept alive in the entry.
    def ds_attach(self, x, xs, k: int, cores: int):
        self._ds_att[id(x)] = (x, xs, k, cores)
        return x

    def ds_take(self, x, plan):
        """the attached shard of x for plan (removed from the table; the caller frees it), or None"""
        e = self._ds_att.get(id(x))
        if e is None or e[0] is not x or (e[2], e[3]) != (plan.k, plan.cores) or x.dtype != ttnn.bfloat16:
            return None
        del self._ds_att[id(x)]
        return e[1]

    def ds_cfg(self, w, rows: int):
        """the activation shard config of DS weight w for a producer to write (None: interleaved weight, > 16 rows, or
        NC95_DS_PRODUCER_SHARD=0)"""
        from models.demos.blackhole.nc95.tt import dsmm

        plan = self.ds.plan(w)
        if plan is None or not dsmm.PRODUCER_SHARD or rows > 16:
            return None
        return dsmm.act_config(plan.k, plan.cores)

    def ds_out(self, o, w):
        """a producer's (dram, shard) result -> dram with the shard attached for w's plan; anything else unchanged"""
        if isinstance(o, tuple):
            plan = self.ds.plan(w)
            return self.ds_attach(o[0], o[1], plan.k, plan.cores)
        return o

    # The outputs of linears that ran in the program that made their x (tt/fused/linears/joined.py). Keyed as the shards.
    def outs_attach(self, x, outs):
        self._outs_att[id(x)] = (x, outs)

    def outs_take(self, x):
        """the outputs that are attached to x (removed from the table; the caller frees them), or None"""
        e = self._outs_att.get(id(x))
        if e is None or e[0] is not x:
            return None
        del self._outs_att[id(x)]
        return e[1]

    def ds_drop(self):
        """free every attached shard and output nobody took (end of a forward)"""
        for _, outs in self._outs_att.values():
            for t in outs:
                ttnn.deallocate(t)
        self._outs_att.clear()
        for _, xs, _, _ in self._ds_att.values():
            ttnn.deallocate(xs)
        self._ds_att.clear()

    # ------------------------------------------------------------------------------------------- collectives
    def all_reduce(self, x, parts=False):
        """Exact fp32 sum over the TP cards of a [1, 1, T, N] partial (all-gather on dim 0 + local sum). parts=True
        stops after the all-gather: [tp, 1, T, N] for a consumer that sums the parts itself in card order (the fused
        residual write, N6a)."""
        if x.layout == ttnn.ROW_MAJOR_LAYOUT:  # N39 rows form (tt/fused/ar_rows): already gathered inside its producer (line_gather)
            assert parts and int(tuple(x.shape)[0]) == self.tp > 1 and x.dtype == ttnn.float32, (parts, self.tp, x.shape, x.dtype)
            return x
        x = self.f32(x)
        if self.tp == 1:
            return x
        shape = list(tuple(x.shape))
        T = shape[-2]
        Tp = ccl_rows(T)
        if Tp != T:  # N27: gather a bounded set of shapes (module CCL_ROW_BUCKETS)
            xp = pad_rows(x, Tp)
            g = self.cc.all_gather(xp, dim=0, memory_config=DRAM)
            if xp.buffer_address() != x.buffer_address():
                ttnn.deallocate(xp)
        else:
            g = self.cc.all_gather(x, dim=0, memory_config=DRAM)
        shape = list(tuple(g.shape))
        if Tp != T:
            shape[-2] = T
        if parts:
            if Tp == T:
                return g
            gs = ttnn.slice(g, [0] * len(shape), shape)
            ttnn.deallocate(g)
            return gs
        parts = [ttnn.slice(g, [c] + [0] * (len(shape) - 1), [c + 1] + shape[1:]) for c in range(self.tp)]
        ttnn.deallocate(g)
        out = parts[0]
        for p in parts[1:]:  # elementwise fp32 add (exact); ttnn.sum over dim 0 tile-pads the reduced dim 32x
            out = ttnn.add(out, p)
        return out

    def partition(self, x, dim=-1):
        if self.tp == 1:
            return x
        return self.cc.mesh_partition(x, dim=dim if dim >= 0 else len(tuple(x.shape)) + dim, memory_config=DRAM)

    # ------------------------------------------------------------------------------------------- norms
    def sum_last(self, x):
        return ttnn.sum(x, dim=-1, keepdim=True, compute_kernel_config=self.ck["hifi4"])

    def rms(self, x, w, eps=1e-5):
        """x * rsqrt(mean(x^2) + eps) * w in fp32 (w: fp32 [1, 1, 1, D] or None)."""
        x = self.f32(x)
        n = int(tuple(x.shape)[-1])
        ss = self.sum_last(ttnn.multiply(x, x))
        rs = ttnn.rsqrt(ttnn.add(ttnn.multiply(ss, 1.0 / n), eps))
        y = ttnn.multiply(x, rs)
        return ttnn.multiply(y, w) if w is not None else y

    def layer_norm(self, x, w, b, eps):
        x = self.f32(x)
        n = int(tuple(x.shape)[-1])
        mu = ttnn.multiply(self.sum_last(x), 1.0 / n)
        xc = ttnn.subtract(x, mu)
        var = ttnn.multiply(self.sum_last(ttnn.multiply(xc, xc)), 1.0 / n)
        y = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, eps)))
        return ttnn.add(ttnn.multiply(y, w), b)

    def l2norm(self, x, eps=1e-6):
        return ttnn.multiply(x, ttnn.rsqrt(ttnn.add(self.sum_last(ttnn.multiply(x, x)), eps)))

    # ------------------------------------------------------------------------------------------- activations
    @staticmethod
    def relu2(x, clamp=16.0):
        """relu(16 tanh(x / 16))^2 in fp32."""
        x = Ops.f32(x)
        t = ttnn.tanh(ttnn.multiply(x, 1.0 / clamp))
        r = ttnn.relu(ttnn.multiply(t, clamp))
        return ttnn.multiply(r, r)

    # ------------------------------------------------------------------------------------------- wide residual
    # The 3 residual streams are one fp32 tensor [1, 3, T, D]; the per-block static read/retain/write factors are
    # device vectors [1, 3, 1, 1] (built once), so a read is 2 ops + the norm and a write is 3 ops.
    def factors(self, f):
        import torch

        return ttnn.from_torch(
            torch.tensor([float(v) for v in f], dtype=torch.float32).view(1, -1, 1, 1), dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT, device=self.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM,
        )

    def read(self, S, f, norm_w):
        """bf16( rms( bf16( sum_s f_s * S_s ) ) ): the bf16 reference's rounding points; streams fp32."""
        sh = tuple(S.shape)
        if sh[2] >= 32:
            # prefill: ttnn.sum over dim 1 of [1, 3, T, D] costs ~0.75 ms at T=1024 (pprof2); explicit fp32 adds in
            # stream order instead (same terms, not bitwise to the reduction)
            mix = None
            for s_ in range(sh[1]):
                t = ttnn.multiply(ttnn.slice(S, [0, s_, 0, 0], [1, s_ + 1, sh[2], sh[3]]), ttnn.slice(f, [0, s_, 0, 0], [1, s_ + 1, 1, 1]))
                mix = t if mix is None else ttnn.add(mix, t)
        else:
            mix = ttnn.sum(ttnn.multiply(S, f), dim=1, keepdim=True)
        mix = self.f32(self.bf16(mix))
        return self.bf16(self.rms(mix, norm_w))

    @staticmethod
    def write(S, ret, w, y):
        """S_s * ret_s + y * write_s per stream (fp32; the streams are not rounded to bf16)."""
        return ttnn.add(ttnn.multiply(S, ret), ttnn.multiply(Ops.f32(y), w))
