# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Latent MoE (512 experts, top-10, latent 768, clamped relu^2) + shared expert, and the dense FFN.

Router (replicated, fp32): logits = xs @ gate (bf16 x bf16, fp32 accumulate; up to 32 rows in one program with the down
linear, tt/fused/linears), scores = sigmoid, keys = scores + bias, 10th largest key -> weights = scores of the ten, renormalised x 3.16. Each card has half of the hidden columns of every
expert, so every card computes all routed experts, each its half of an expert's sum at the latent (fp32): calls of up to 16 rows
with experts_idx (tt/fused/experts_idx), longer ones with moe_grouped; with an expert cache and few rows, the experts that are in it
(tt/short_pass). The cards' sums are added by the latent all-reduce.
Routed and shared parts are combined before one exact fp32 all-reduce: card partial = shared_partial + routed_partial,
routed_partial = (latent partial -> all-reduce -> norm -> up) is replicated after its own latent all-reduce, so it enters the
final sum as routed / tp.
"""

from __future__ import annotations

import os

import ttnn

from models.demos.blackhole.nc95.tt import banked_host as BH
from models.demos.blackhole.nc95.tt import dsmm
from models.demos.blackhole.nc95.tt.fused import ar_rows, experts_idx, linears, moe_grouped, moe_route, resid, shared_expert, xlayout
from models.demos.blackhole.nc95.tt.ops import DRAM, Ops

# calls with <= 16 rows: the latent norm (resid.norm) and the dense FFN's clamped relu^2 (+ bf16, tt/fused/relu2) as single
# programs (N6a item 3); 0 = the composed ops. The shared expert is one program either way (tt/fused/shared_expert)
SMALL_FUSED = os.environ.get("NC95_MOE_SMALL_FUSED", "1") != "0"
FUSED_ROWS = 16
# N18: the MoE all-reduce adds folded into the neighbouring fused programs (same fp32 add order, bitwise): the latent
# all-reduce's card sum into the latent norm (resid.norm of the gathered parts), and the tail's part_c + routed / tp
# into the residual write (resid.ZParts). 0 = slice + add / multiply + add programs as before.
AR_FOLD = os.environ.get("NC95_MOE_AR_FOLD", "1") != "0"


# N38 window order (q38fn M5 C1: "the hit compute sits after the shared expert"): in a cached layer's device window
# the shared expert (and its gather) runs first, so the experts op's launch is dispatched while the shared expert
# runs instead of right after the expert cut's drain (profile p6: a 69 us gap before it). Independent programs,
# bitwise either way; 0 = the S4 order (experts first) for the A/B.
CACHED_SHARED_FIRST = os.environ.get("NC95_EXPERT_CACHE_SHARED_FIRST", "1") != "0"

# N38 A: in a cached layer of the fused decode block (model._fused_block) the router, the latent down and the record
# run before the mixer (they read the block input xs, as the mixer does), the expert cut follows them, and the device
# window is the mixer + its residual write + the cached experts; after the resume cut: the shared expert, then the latent
# norm, which adds host_lat, and up. In front of the cut the shared expert made each recording 2.3 to 3 us longer (29 Dec).
# Same programs, independent of each other: bitwise.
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
        if rows > FUSED_ROWS and all(v == 1 for v in tuple(x.shape)[:-2]):
            from models.demos.blackhole.nc95.tt.fused import relu2

            return relu2.run_rows(x, clamp)
    return ops.bf16(Ops.relu2(x, clamp))


def _vec(mesh, x):
    return ttnn.from_torch(
        x.float().reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM,
    )


class MoELayer:
    _pre = None  # N38 A: an open pre() (route before the mixer) awaiting its post()

    WEIGHTS = (".gate", ".down", ".up", ".sw1", ".sw2", ".w1", ".w2")

    def __init__(self, ops: Ops, W: dict, name: str, ck, prefix: str, d, streamed: bool = False):
        self.ops, self.d = ops, d
        if ops.tp != 2:
            raise ValueError(f"{name}: experts need two cards, each has half of every expert (this mesh has {ops.tp})")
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
        self.bias_rep = moe_route.replicate_rows(ck.f32(prefix + "router_biases"), ops.mesh)
        if SMALL_FUSED:
            self.lnorm_rep = resid.replicate_rows(ck.f32(prefix + "routed_expert_norm.weight"), ops.mesh)
        # N38 expert cache (tt/cache_path.CachePath sets them on the cached layers; None: the cache off / resident)
        self.cache, self.cache_row, self.cache_layer = None, None, None
        # The files have whole experts, 256 for each card. At load the cards exchange halves, which are relaid into the banked layout
        # (tt/fused/xlayout: w1 one-column units, w2 (column, k quarter) units, each one contiguous run in one DRAM bank) that experts_idx
        # and moe_grouped read; the tensors as loaded are freed.
        # N38 S5: a streamed cached layer has no full weights on the device (tt/stream: the prefill's bank buffers)
        self.streamed = self.w1 is None
        if not self.streamed:
            self.w1 = W[name + ".w1"] = self._halves(self.w1, "w1")
            self.w2 = W[name + ".w2"] = self._halves(self.w2, "w2")

    def _halves(self, w, kind):
        """[1, 256, ...] whole experts per card (consumed) -> this card's hidden columns of all 512, banked. Tiles are moved, never changed."""
        cc, lay = self.ops.cc, BH.half_layout(kind)  # the format is w's
        every = cc.all_gather(w, dim=1, memory_config=DRAM)
        ttnn.deallocate(w)
        half = cc.mesh_partition(every, dim=3 if kind == "w1" else 2, memory_config=DRAM)
        ttnn.deallocate(every)
        out = xlayout.Banked(*xlayout.relayout(half, lay.BW, lay.KS, lay.order))
        ttnn.deallocate(half)
        return out

    def _down_gate(self, xs):
        """The two linears of the MoE's input: the experts' input lat, bf16 [1, 1, T, 768], and the router's logits, fp32 [1, 1, T, 512]"""
        ops, weights = self.ops, [self.down, self.gate]
        shard = ops.ds_shard(xs, *weights)
        if shard is None:  # weights that aren't DRAM-sharded
            return ops.linear(xs, self.down), ops.linear(xs, self.gate, dtype=ttnn.float32, ck=ops.ck["hifi4"])
        lat, logits = linears.run(shard, weights, [ops.ds.plan(w) for w in weights], [ttnn.bfloat16, ttnn.float32])
        ttnn.deallocate(shard)
        return lat, logits

    def route(self, logits):
        """Dense routing weights [1, 1, T, 512] fp32 (zeros off the top-10) and the top-10 expert ids (topk indices, [1, 1, T, 10])."""
        ops = self.ops
        scores = ttnn.sigmoid(logits)
        keys = ttnn.add(scores, self.bias)
        vals, idx = ttnn.topk(keys, self.k, dim=-1, largest=True, sorted=True)
        T = int(tuple(keys.shape)[-2])
        thr = ttnn.slice(vals, [0, 0, 0, self.k - 1], [1, 1, T, self.k])
        w = ttnn.multiply(scores, ttnn.ge(keys, thr))
        w = ttnn.multiply(w, ttnn.reciprocal(ops.sum_last(w)))
        return ttnn.multiply(w, self.scale), idx

    def route_slots(self, logits):
        """The route of up to 16 rows as one program (tt/fused/moe_route): (expert ids uint16 [1, 1, 1, k*T], slot weights fp32
        [1, 1, k*T, 1]), the slots of row t from t*k on."""
        return moe_route.run(logits, self.bias_rep, k=self.k, scale=self.scale)

    def experts_slots(self, lat, ids, w, rows=False, weights=None):
        """The routed experts of up to 16 rows. lat bf16 [1, 1, c, 768]; ids uint16 row-major [1, 1, 1, S], w fp32 [1, 1, S, 1]: the
        slots. Returns fp32 [1, 1, c, 768], this card's part of the sum. rows (N39): row-major fp32 live rows, of up to
        experts_idx.MAX_ROWS rows (else TILE), with the all-gather inside (N49): the parts of both cards. weights (N38):
        the (w1, w2) to read instead of the layer's (a cached layer's slot pair; ids are then slots)."""
        w1, w2 = (self.w1, self.w2) if weights is None else weights
        c, k, clamp = int(tuple(lat.shape)[-2]), self.k, self.d.relu2_clamp
        if c <= experts_idx.MAX_ROWS:
            return experts_idx.run(lat, ids, w, w1, w2, k, clamp, rows_out=rows, gather=rows)
        outs = []  # 13..16 rows: pieces of 8 (each row only reads its own k slots)
        for r0 in range(0, c, 8):
            r1 = min(c, r0 + 8)
            lp = ttnn.slice(lat, [0, 0, r0, 0], [1, 1, r1, self.d.latent])
            ip = ttnn.slice(ids, [0, 0, 0, r0 * k], [1, 1, 1, r1 * k])
            wp = ttnn.slice(w, [0, 0, r0 * k, 0], [1, 1, r1 * k, 1])
            outs.append(experts_idx.run(lp, ip, wp, w1, w2, k, clamp))
            for t in (lp, ip, wp):
                ttnn.deallocate(t)
        out = ttnn.concat(outs, dim=2)
        for t in outs:
            ttnn.deallocate(t)
        return out

    def experts_grouped(self, lat, routing, idx, real=None, front=0, beside=None):
        """The routed experts of a prompt's rows with the moe_grouped kernels (N7 #2). lat bf16 [1, 1, T, 768], routing fp32
        [1, 1, T, 512], idx [1, 1, T, k]. Returns fp32 [1, 1, T, 768], this card's part of the sum. front, beside: only of a short pass (tt/short_pass); the
        rows in front of the first that counts, which are 0 then, and what to launch before the host computes."""
        short = self.short()
        if short is not None:
            T = int(tuple(lat.shape)[-2])
            layer = short.layer(self, front, T if real is None else real, T)
            layer.beside = beside
            return moe_grouped.routed(lat, idx, routing, *self.cache.weights(self), clamp=self.d.relu2_clamp, real=real, cached=layer)
        w1, w2 = self.cache.stream_weights(self) if self.streamed else (self.w1, self.w2)  # N38 S5: queue 0 waits for the upload
        out = moe_grouped.routed(lat, idx, routing, w1, w2, clamp=self.d.relu2_clamp, real=real)
        if self.streamed:
            self.cache.stream_done(self)  # the buffer is free behind this layer's experts: the next upload into it
        return out

    def short(self):
        """The short way (tt/short_pass) if this layer's prompt pass takes it, or None"""
        short = getattr(self.cache, "short", None) if self.streamed else None
        return short if short is not None and short.on else None

    def __call__(self, xs, xf, parts=False, real=None, front=0):
        """xs: shortcut read, xf: ffn read (bf16 [1, 1, T, 3072]). Returns fp32 [1, 1, T, 3072] (all-reduced).
        real (N32): of a fixed row form's T rows only the first `real` are routed through the grouped experts (pad
        rows: router and shared expert only; their routed part is 0). front: rows before the first new one, whose output nobody reads."""
        ops = self.ops
        T = int(tuple(xs.shape)[-2])
        if T > FUSED_ROWS:
            if T > 32:  # a prompt's lat only after the route's temporaries, for the memory
                routing, idx = self.route(ops.linear(xs, self.gate, dtype=ttnn.float32, ck=ops.ck["hifi4"]))
                lat = ops.linear(xs, self.down)
            else:
                lat, logits = self._down_gate(xs)
                routing, idx = self.route(logits)
            if self.short() is not None:
                part = []
                acc = self.experts_grouped(lat, routing, idx, real=real, front=front, beside=lambda: part.append(self._shared(xf, False)))
                return self._combine(*part, self._routed(ops.all_reduce(acc)), False, parts)
            return self._tail(ops.all_reduce(self.experts_grouped(lat, routing, idx, real=real)), xf, parts)
        if self.cached_call(T):
            assert self._pre is None, "MoELayer: a pre() without its post()"
            return self._call_cached(xs, xf, parts)
        lat, logits = self._down_gate(xs)
        ids, w = self.route_slots(logits)
        fold = AR_FOLD and SMALL_FUSED  # the latent norm sums the gathered parts
        acc = ops.all_reduce(self.experts_slots(lat, ids, w, rows=fold and ar_rows.admit(T, ops.tp)), parts=fold)
        return self._tail(acc, xf, parts)

    def cached_call(self, T: int) -> bool:
        """The cached path's condition (``__call__``'s, and model._fused_block's choice of pre / post)."""
        return self.cache is not None and T <= FUSED_ROWS

    def _pre_route(self, xs):
        cache = self.cache
        T = int(tuple(xs.shape)[-2])
        lat, logits = self._down_gate(xs)
        ids, w = moe_route.run(logits, self.bias_rep, k=self.k, scale=self.scale, remap=cache.remap(self, T, lat))
        cache.cut(self, T)
        return T, lat, ids, w

    def pre(self, xs):
        """N38 A, before the block's mixer: down, gate, the remapped route + record, the expert cut. The caller must
        call :meth:`post` (or :meth:`abort_pre` on an exception) before anything else of this layer."""
        assert self._pre is None, "MoELayer.pre twice without post"
        T = int(tuple(xs.shape)[-2])
        assert self.cached_call(T), T
        self._pre = self._pre_route(xs)
        return self._pre

    def abort_pre(self) -> None:
        self._pre = None

    def post(self, xf, pre, parts=False):
        """N38 A, after the mixer's residual write: the cached experts (the window's end), the resume cut, the shared
        expert, the latent norm with host_lat / up, the combine."""
        assert pre is not None and pre is self._pre, "MoELayer.post without its pre"
        self._pre = None
        ops, cache = self.ops, self.cache
        T, lat, ids, w = pre
        fold = AR_FOLD and SMALL_FUSED
        rows = fold and ar_rows.admit(T, ops.tp)
        zfold = self._zfold(parts, T)
        acc = self.experts_slots(lat, ids, w, rows=rows, weights=cache.weights(self))
        cache.resume(self, T)
        part = self._shared(xf, zfold)
        pg = ops.all_reduce(part, parts=True) if zfold else None
        routed = self._routed_with(acc, cache.host_lat(T, acc), fold)
        return self._combine(part, routed, zfold, parts, pg)

    def _call_cached(self, xs, xf, parts):
        """N38: the indexed fused path of a cached layer (tt/cache_path): down before the route (the remapped route
        records lat), the expert cut after it, the cached experts and the shared expert in the device window, the resume
        cut, the host's miss sum (host_lat, in the experts output's layout: N39 rows or TILE) added before the latent
        all-reduce, by the latent norm in the rows form. Same ops as the resident path but this sum (probe: + 0.0) and
        the order (down / gate; in the window the shared expert before the cached experts, CACHED_SHARED_FIRST: independent programs)."""
        ops, cache = self.ops, self.cache
        T, lat, ids, w = self._pre_route(xs)
        fold = AR_FOLD and SMALL_FUSED  # the latent norm sums the gathered parts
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
        routed = self._routed_with(acc, cache.host_lat(T, acc), fold)
        return self._combine(part, routed, zfold, parts, pg)

    def _routed_with(self, acc, host, fold):
        """_routed of the experts' output plus the host's miss sum in the same form. The rows form, always gathered (experts_idx up to 12
        rows, only asked for with fold): the latent norm adds host's part 0 itself. TILE, this card's part: ttnn.add before the all-reduce."""
        if ar_rows.is_rows(acc):
            return self._routed(acc, host)
        return self._routed(self.ops.all_reduce(ttnn.add(acc, host), parts=fold))

    def _routed(self, acc, host=None):
        ops = self.ops
        T = int(tuple(acc.shape)[-2])
        if SMALL_FUSED and T <= FUSED_ROWS:
            # bf16(rms(bf16(acc))); acc may be the gathered parts [tp, 1, T, 768] (summed in card order inside)
            xn = resid.norm(acc, self.lnorm_rep, shard=ops.ds_cfg(self.up, T), extra=host)  # N29: + up's activation shard
            return ops.linear(ops.ds_out(xn, self.up), self.up, dtype=ttnn.float32)
        assert host is None, "only the fused norm adds the host's part"
        acc = ops.f32(ops.bf16(acc))  # reference rounding point r(acc) before the latent norm
        return ops.linear(ops.rms(acc, self.lnorm), self.up, dtype=ttnn.float32)  # replicated

    def _zfold(self, parts, T):
        """the shared expert's partial goes to the residual write as gathered parts (resid.ZParts)"""
        return parts and AR_FOLD and T <= FUSED_ROWS

    def _shared(self, xf, zfold):
        """The shared expert, fp32 [1, 1, T, 3072], this card's part. zfold: gathered, as row-major live rows (N39)"""
        ops, T = self.ops, int(tuple(xf.shape)[-2])
        if T <= FUSED_ROWS:  # one program (tt/fused/shared_expert)
            weights = [self.sw1, self.sw2]
            plans, x = [ops.ds.plan(w) for w in weights], ops.ds_shard(xf, self.sw1)
            y = shared_expert.run(xf if x is None else x, weights, plans, self.d.relu2_clamp)  # without a shard it says what is missing
            ttnn.deallocate(x)
            return dsmm.to_dram(y, self.d.dim, rows=bool(zfold) and ar_rows.admit(T, ops.tp))
        sh = _relu2_bf16(ops, ops.linear(xf, self.sw1), self.d.relu2_clamp, self.sw2)
        return ops.linear_ar(sh, self.sw2, parts=zfold)

    def _tail(self, acc, xf, parts=False):
        T = int(tuple(acc.shape)[-2])
        routed = self._routed(acc)
        zfold = self._zfold(parts, T)
        return self._combine(self._shared(xf, zfold), routed, zfold, parts)

    def _combine(self, part, routed, zfold, parts, pg=None):
        """pg: part's all-gathered parts when the caller already ran that all-reduce (the cached path's window)."""
        ops = self.ops
        if zfold:
            if pg is None:
                pg = ops.all_reduce(part, parts=True)
            out = resid.ZParts(pg, routed, 1.0 / ops.tp)  # summed in the residual write
        else:
            part = ttnn.add(part, ttnn.multiply(routed, 1.0 / ops.tp))
            out = ops.all_reduce(part, parts=parts)
        return out


class DenseFFN:
    def __init__(self, ops: Ops, W: dict, name: str, d):
        self.ops, self.d = ops, d
        self.w1, self.w2 = W[name + ".w1"], W[name + ".w2"]

    def __call__(self, xf, parts=False):
        ops = self.ops
        h = _relu2_bf16(ops, ops.linear(xf, self.w1), self.d.relu2_clamp, self.w2)
        return ops.all_reduce(ops.linear_ar(h, self.w2, parts=parts), parts=parts)
