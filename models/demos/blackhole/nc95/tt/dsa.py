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

Decode / verify rows (DevPos) with a key bucket Sp > 2048 take the N5b selection path by default (`NC95_DSA_SELECT`,
1 = on, 0 = the composed sort path above): `dsa_select.score` (fused indexer score, bf16 rows, live-position bound),
`topk_large_indices` (the 2048 indices), `dsa_select.gather` (the selected K / V rows + sentinel mask), then the same
fp32 attention chain over the 2048 gathered keys of each row (`attend_selected`).
"""

from __future__ import annotations

import os

import torch
import ttnn

from models.demos.blackhole.nc95.tt.ops import DRAM, Ops

NEG = float("-inf")
SELECT = os.environ.get("NC95_DSA_SELECT", "1") != "0"
# N52: the select path's key width read at run time (fewer decode traces). 0 = off: the score kernel and top-k are
# compiled per key bucket Sp (today). 1 = every bucket > topk is one trace key: the score tensor is ceil2048(smax)
# wide and the score kernel computes the step's bucket on the device from DevPos.rt (a base position tensor + rows),
# then writes ceil2048(that) as the top-k search length (bitwise mode 0: same search length, same active top-k splits
# and merge tree). 2 = as 1 and every decode / verify DevPos takes the select path, also at <= topk keys (one key for
# every length; the top-k's -inf picks are sentinels the attention masks; not bitwise the dense path). Default 2 (user
# 12-25, after N38 + N54; m2.sh ctx1k host step at least -0.24 ms plain, -0.20 spec, -0.34 B=2; replay -0.24 / -0.81 /
# -1.47; gates passed; reference epoch R3).
RT_WIDTH = int(os.environ.get("NC95_DSA_RT_WIDTH", "2"))
assert RT_WIDTH in (0, 1, 2), ("NC95_DSA_RT_WIDTH", RT_WIDTH)
# N7: prefill rows (host int positions) through indexer_score_dsa + topk_large_indices + sparse_sdpa (core ops) when
# some row of the call has more than topk causal keys (`prefill_select`); 0 = the composed masked-dense chunks.
# Default 1 since N7 (card gates 12-19: N1-corpus TF vs N4 s6 KL ratio 1.016 [0.994, 1.040]).
# NC95_DSA_PREFILL_SELECT=2 (default since N33) also routes calls whose rows all have <= topk keys through it: every
# prefill row takes the same attention path whatever its position or the pass it is in (seg 2048 vs 8192 bitwise, qD
# d_segdiff_s2; N34 continuation chunks = cold prefill), and 8-22 ms faster than the dense first segment at 1k-32k
# (qD d_t_*); =1: the composed masked-dense chunks while every row of the call has <= topk keys (debug);
# =3: the same selection, attention in the decode form (N5b dsa_select.gather of each row's 2048 K / V rows + the fp32
# composed chain of `attend_selected`) instead of sparse_sdpa (whose running max / sum / output are bf16 CBs: ~2% rel
# output error on the simulator vs fp32, against ~0.2% for one bf16 rounding).
PREFILL_SELECT = int(os.environ.get("NC95_DSA_PREFILL_SELECT", "2"))
# N11: decode / verify cache writes (DevPos rows) as one fused program for k, v and ik (tt/fused/kv_write; exact)
# N11 item 3: the indexer's q-input / k LayerNorms of decode / verify rows (<= 16) as one fused program each
LN_FUSED = os.environ.get("NC95_LN_FUSED", "1") != "0"
KV_WRITE_FUSED = os.environ.get("NC95_KV_WRITE_FUSED", "1") != "0"
PREFILL_GATHER_ROWS = int(os.environ.get("NC95_DSA_PREFILL_GATHER_ROWS", "64"))  # rows per gather (2 MB of K+V per row)
PREFILL_SCORE_MB = int(os.environ.get("NC95_DSA_PREFILL_SCORE_MB", "128"))  # bf16 score block bound (rows x keys x 2)
PREFILL_TOPK_SPLITS = int(os.environ.get("NC95_DSA_PREFILL_TOPK_SPLITS", "0"))  # topk num_row_splits (0 = off)
PREFILL_STAGE_KB = int(os.environ.get("NC95_DSA_PREFILL_STAGE_KB", "1152"))  # sparse_sdpa L1 KV staging per core (0 = off)
SPARSE_HEADS = 16  # sparse_sdpa's 16-head (16x32 tile) program; the card's 8 heads are padded to 16
# N30: one persistent packed cache kvp = [V | K] bf16 ROW_MAJOR [1, 1, Smax, 512] (1 KB per key) replaces the tile K / V
# caches past the first 2048 keys: the decode select path gathers 1 KB per key (dsa_select.gather_packed) instead of
# 32 x 64 B, prefill's sparse_sdpa reads it directly (no kv_pack copy per chunk). The small tile K / V caches of the
# first 2048 keys stay for the dense paths (decode / prefill with <= 2048 keys: bitwise the old layout).
# 0 = the old layout (tile K / V of Smax rows).
KVP = os.environ.get("NC95_DSA_KVP", "1") != "0"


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
        if LN_FUSED:  # N11 item 3: the weights / biases replicated on the 32 rows of a tile row (tt/fused/ln)
            from models.demos.blackhole.nc95.tt.fused import resid

            self.iq_wr, self.iq_br = (resid.replicate_rows(ck.f32(a + n), mesh) for n in ("q_input_norm.weight", "q_input_norm.bias"))
            self.ik_wr, self.ik_br = (resid.replicate_rows(ck.f32(a + n), mesh) for n in ("k_norm.weight", "k_norm.bias"))
        self.w_scale = d.idx_head_dim**-0.5 * d.idx_heads**-0.5

    def new_state(self, paged=None):
        """paged (N54): (Pools, state index, PageView): the lane's caches are views of the shared pools (kvp, ik) and the
        lane's table row; the small dense K / V stay per lane."""
        mesh = self.ops.mesh

        def z(w, rows=None):
            return ttnn.from_torch(
                torch.zeros(1, 1, rows or self.max_ctx, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), memory_config=DRAM,
            )

        if not KVP:
            return {"k": z(self.hd), "v": z(self.hd), "ik": z(self.ihd)}
        small = min(self.max_ctx, self.topk)
        if paged is not None:
            pools, i, pv = paged
            assert pv.rows == self.max_ctx, (pv.rows, self.max_ctx)
            return {"kvp": pools.kvp[i], "ik": pools.ik[i], "k": z(self.hd, small), "v": z(self.hd, small),
                    "pv": pv, "ikb": pools.ik_blocks(i)}
        # kvp: allocated in place, then zeroed by a host write into it. from_torch(..., device=) of a row-major
        # tensor stages it through a device buffer of the same size that is freed afterwards, which left a hole of
        # the cache's size below each kvp (262k: -0.37 GB largest free block after state).
        kvp = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.max_ctx, 2 * self.hd]), ttnn.bfloat16,
                                             ttnn.ROW_MAJOR_LAYOUT, mesh, DRAM)
        host = ttnn.from_torch(torch.zeros(1, 1, self.max_ctx, 2 * self.hd), dtype=ttnn.bfloat16,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(host, kvp)
        return {"kvp": kvp, "k": z(self.hd, small), "v": z(self.hd, small), "ik": z(self.ihd)}

    # ------------------------------------------------------------------------------------------------ projections
    def project(self, x):
        """q [1, 1, T, Hq*256] bf16, k/v [1, 1, T, 256] bf16, qi [1, 1, T, 512] bf16, ki [1, 1, T, 128] bf16,
        wts [1, 1, T, 4] fp32 (scaled)."""
        ops = self.ops
        T = int(tuple(x.shape)[-2])
        nq = self.Hq * self.hd
        xs = ops.ds_shard(x, self.wqkv, self.iwp)  # one activation shard for both DRAM-sharded linears (or None)
        P = ops.linear(x, self.wqkv, xs=xs)  # [1, 1, T, nq + 256 + 256 + 128]
        q = ttnn.slice(P, [0, 0, 0, 0], [1, 1, T, nq])
        k = ttnn.slice(P, [0, 0, 0, nq], [1, 1, T, nq + self.hd])
        v = ttnn.slice(P, [0, 0, 0, nq + self.hd], [1, 1, T, nq + 2 * self.hd])
        ikr = ttnn.slice(P, [0, 0, 0, nq + 2 * self.hd], [1, 1, T, nq + 2 * self.hd + self.ihd])
        ttnn.deallocate(P)
        if LN_FUSED and T <= 16:
            from models.demos.blackhole.nc95.tt.fused import ln

            qi = ops.linear(ops.ds_out(ln.run(x, self.iq_wr, self.iq_br, self.idx_eps, shard=ops.ds_cfg(self.iwq, T)), self.iwq),
                           self.iwq)
            ki = ln.run(ikr, self.ik_wr, self.ik_br, self.idx_eps)
        else:
            qi = ops.linear(ops.layer_norm(x, self.iq_w, self.iq_b, self.idx_eps), self.iwq)
            ki = ops.bf16(ops.layer_norm(ikr, self.ik_w, self.ik_b, self.idx_eps))
        w = ops.f32(ops.linear(x, self.iwp, xs=xs))
        if xs is not None:
            ttnn.deallocate(xs)
        wts = ttnn.multiply(ttnn.slice(w, [0, 0, 0, 0], [1, 1, T, self.ih]), self.w_scale)
        return q, k, v, qi, ki, wts

    def write_cache(self, st, pos, k, v, ki):
        """pos: int (prefill chunk at a tile-aligned start, or one row via update_cache) or DevPos (rows at the
        device-side positions, one paged_update_cache per row; trace-safe)."""
        T = int(tuple(k.shape)[-2])
        if isinstance(pos, DevPos) and KV_WRITE_FUSED:
            from models.demos.blackhole.nc95.tt.fused import kv_write

            kv_write.run(self._write_pairs(st, k, v, ki), pos.i32[0])
            return
        if "kvp" in st:
            assert not isinstance(pos, DevPos), "the packed cache takes decode rows through kv_write only"
            self._write_rows_kvp(st, pos, k, v, ki)
            return
        if isinstance(pos, DevPos):
            for name, x in (("k", k), ("v", v), ("ik", ki)):
                w = int(tuple(x.shape)[-1])
                for r in range(T):
                    xr = x if T == 1 else ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, w])
                    xs = ttnn.to_memory_config(xr, _row_shard(w))
                    ttnn.experimental.paged_update_cache(st[name], xs, update_idxs_tensor=pos.i32[r])
                    ttnn.deallocate(xs)
            return
        rmask = getattr(pos, "rowmask", None)  # N32: a fixed row form's pad rows -> zero cache rows (>= P stay 0)
        front = getattr(pos, "front", 0)
        for name, x in (("k", k), ("v", v), ("ik", ki)):
            if rmask is not None:
                # padding audit: a bf16 multiply gives 0 * NaN / inf = 0 (FPU, or the LLK's 16-bit-dest rule); an fp32 one
                # is the IEEE SFPU product (NaN), which would carry a pad row's non-finite value into the cache
                assert x.dtype == ttnn.bfloat16 and rmask.dtype == ttnn.bfloat16, (name, x.dtype, rmask.dtype)
                x = ttnn.multiply(x, rmask)  # x * 1.0 / 0.0: real rows exact
            if front:  # N34: a continuation's front rows are history: the fill rewrites them with the cache's values
                from models.demos.blackhole.nc95.tt.fused import kv_write

                assert rmask is not None and T > 1
                kv_write.keep_front(x, st[name], pos, front)
            if T == 1:
                ttnn.update_cache(st[name], x, pos)
            else:
                assert pos % 32 == 0, f"prefill chunks start tile-aligned (pos {pos})"
                if T % 32 and PAD_ZERO:
                    # N25: fill_cache writes whole tiles, so cache rows pos+T..(next tile) get the projections of the
                    # input's tile padding rows; this chunk's attention reads them as masked keys / values, and a
                    # non-finite one passes the mask (0 * NaN). Zero them (exact for real rows: they only ever met
                    # those rows as masked terms).
                    ttnn.fill_implicit_tile_padding(x, 0.0)
                ttnn.fill_cache(st[name], x, 0, update_idx=pos)
            if rmask is not None:
                ttnn.deallocate(x)  # N33 rule: the masked copy dies at its cache write

    def _write_pairs(self, st, k, v, ki):
        """kv_write pairs: the old layout's three tile caches, or (N30) the same three with small tile K / V (rows
        below their length only; the kernel skips the rest) + both halves of the packed row."""
        if "kvp" not in st:
            return [(k, st["k"]), (v, st["v"]), (ki, st["ik"])]
        pv = st.get("pv")
        if pv is not None:  # N54: the pools through the lane's table row; the small K / V stay flat
            return [(k, st["k"]), (v, st["v"]), (ki, st["ik"], None, pv), (v, st["kvp"], 0, pv), (k, st["kvp"], 2 * self.hd, pv)]
        return [(k, st["k"]), (v, st["v"]), (ki, st["ik"]), (v, st["kvp"], 0), (k, st["kvp"], 2 * self.hd)]

    def _write_rows_kvp(self, st, pos, k, v, ki):
        """Prefill rows pos..pos+T-1 (host position, tile-aligned for T > 1) with the packed cache: ik as before
        (fill_cache / update_cache, N25 pad zeroing), the small tile K / V for the rows below their length (the old
        layout's writes there), and the T real rows into kvp (kv_write.chunk_rows; no padding rows are written)."""
        from models.demos.blackhole.nc95.tt.fused import kv_write

        T = int(tuple(k.shape)[-2])
        small = int(tuple(st["k"].shape)[-2])
        rmask = getattr(pos, "rowmask", None)  # N32: a fixed row form's pad rows (see write_cache)
        front = getattr(pos, "front", 0)  # N34: a continuation's front rows (history: kept)
        assert not front or (rmask is not None and T > 1), front
        pv = st.get("pv")  # N54: ik / kvp are the lane's pool views
        if pv is not None and T == 1:
            raise ValueError("nc95 paged: prefill rows come in fixed forms (>= 32 rows); a 1-row prefill is not paged")
        if T == 1:
            ttnn.update_cache(st["ik"], ki, pos)
            if pos < small:
                ttnn.update_cache(st["k"], k, pos)
                ttnn.update_cache(st["v"], v, pos)
        else:
            assert pos % 32 == 0, f"prefill chunks start tile-aligned (pos {pos})"
            names = [("ik", ki)] + ([("k", k), ("v", v)] if pos < small else [])
            for name, x in names:
                if rmask is not None:  # padding audit: bf16 only (see write_cache)
                    assert x.dtype == ttnn.bfloat16 and rmask.dtype == ttnn.bfloat16, (name, x.dtype, rmask.dtype)
                xm = ttnn.multiply(x, rmask) if rmask is not None else None  # N32: pad rows -> zero rows
                x = x if xm is None else xm
                if front:
                    kv_write.keep_front(x, st[name], pos, front, **({"pv": pv} if pv is not None and name == "ik" else {}))
                if name == "ik" and pv is not None:
                    # N54: the fill's whole tiles through the lane's table (tile_rows = fill_cache's tiles)
                    if int(tuple(x.shape)[-2]) % 32 and PAD_ZERO:
                        ttnn.fill_implicit_tile_padding(x, 0.0)  # N25 (see write_cache)
                    kv_write.tile_rows(x, st["ik"], pos, int(tuple(x.padded_shape)[-2]), pv=pv)
                elif name != "ik" and pos + T > small:
                    # the rows below the small cache's end, whole tiles (small - pos: a multiple of 32). N35: a row
                    # writer with runtime position and row count; slice + fill_cache was one program per start
                    kv_write.tile_rows(x, st[name], pos, small - pos)
                else:
                    if int(tuple(x.shape)[-2]) % 32 and PAD_ZERO:
                        ttnn.fill_implicit_tile_padding(x, 0.0)  # N25 (see write_cache)
                    ttnn.fill_cache(st[name], x, 0, update_idx=pos)
                if xm is not None:
                    ttnn.deallocate(xm)
        # N32: only a fixed form's real rows go to the packed cache (T is a runtime arg: one program per form)
        kv_write.chunk_rows(k, v, st["kvp"], pos, T if rmask is None else pos.nreal, lo=front, **({"pv": pv} if pv is not None else {}))

    @staticmethod
    def smax(st) -> int:
        """Cache length of a DSA layer state (the index-key cache has every row in both layouts; N54: a paged state's
        lane rows)."""
        pv = st.get("pv")
        return pv.rows if pv is not None else int(tuple(st["ik"].shape)[-2])

    # ------------------------------------------------------------------------------------------------ attention
    def attend(self, q, qi, wts, st, Sp, mask, use_index, dev=False):
        """One query chunk: q [1, 1, c, Hq*256], qi [1, 1, c, 512], wts [1, 1, c, 4]; keys = cache rows < Sp (a
        multiple of 32), mask [1, 1, c, Sp] fp32 0 / -inf (causal incl. padding). use_index: some row may have more
        than topk causal keys (rows with fewer keep all: their topk-th largest is -inf). dev: decode / verify rows (Sp a
        key bucket): the PV matmul on one core per output tile (tt/attn_mm, N30 1b). Returns bf16 [1, 1, c, Hq*256]."""
        ops = self.ops
        c = int(tuple(q.shape)[-2])
        small = int(tuple(st["k"].shape)[-2])
        assert Sp <= small + (0 if dev else PV_TAIL), ("dense attention past the K / V tile caches", Sp, small)
        full = Sp == small
        K, V = (st[n] if full else _key_rows(st[n], Sp) for n in ("k", "v"))
        qh = ttnn.permute(ttnn.reshape(q, (1, c, self.Hq, self.hd)), (0, 2, 1, 3))  # [1, Hq, c, 256]
        from models.demos.blackhole.nc95.tt import mmcfg

        # N32: prefill chunks pin the K association (mmcfg): scores w 2 at every key width / row count, PV w 1
        sc = ttnn.matmul(qh, K, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck,
                         program_config=None if dev else mmcfg.score_config(qh, Sp))
        sc = ttnn.multiply(sc, self.hd**-0.5)
        if use_index:  # indexer selection
            assert "pv" not in st, "nc95 paged: the masked dense indexer form reads the flat index-key cache"
            IK = st["ik"] if Sp == int(tuple(st["ik"].shape)[-2]) else _key_rows(st["ik"], Sp)
            qih = ttnn.permute(ttnn.reshape(qi, (1, c, self.ih, self.ihd)), (0, 2, 1, 3))  # [1, 4, c, 128]
            isc = ttnn.matmul(qih, IK, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck,
                              program_config=None if dev else mmcfg.score_config(qih, Sp))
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
        if dev and Sp <= attn_mm_max_keys():
            from models.demos.blackhole.nc95.tt import attn_mm

            o = attn_mm.pv(p, V, ops.mm_ck)  # [1, Hq, c, 256], bitwise the default program
        else:
            o = ttnn.matmul(p, V, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck,
                            program_config=None if dev else mmcfg.pv_config(p, V))  # [1, Hq, c, 256]
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, c, self.Hq * self.hd))
        return ops.bf16(o)

    def attend_selected(self, q, qi, wts, st, dp):
        """Decode / verify rows (DevPos, Sp > 2048): fused indexer score + top-k + gather, then softmax attention over
        each row's 2048 selected keys (fp32 scores and output as `attend`; the key order is the top-k's, so only the
        accumulation order differs from the masked dense form). Rows with fewer causal keys keep all of them (the
        top-k's -inf sentinels are masked)."""
        from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

        ops = self.ops
        c = int(tuple(q.shape)[-2])
        scores, bound = DS.score(ops.bf16(qi), ops.f32(wts), st["ik"], dp.pos_f, dp.Sp, rt=dp.rt if RT_WIDTH else None,
                                 pv=st.get("pv"))  # N54: a paged state's index keys through the lane's table row
        from models.demos.blackhole.nc95.tt.fused.dsa_select import rust as select_rust

        chosen = select_rust.pool_rows([scores], [dp.i32[0]], [st.get("pv")], [(0, c, [0])])  # NC95_DSA_SELECT_RUST
        idx = DS.topk(scores, bound) if chosen is None else chosen[0]
        ttnn.deallocate(scores)
        if chosen is None and "pv" in st:  # N54: logical ids -> pool rows (order and sentinels kept)
            from models.demos.blackhole.nc95.tt.fused import page_rows

            page_rows.translate(idx, st["pv"])
        if fused_attn_applies(st, c):  # N43: q_rows + sparse_sdpa (key splits) + o_rows (not bitwise the chain below)
            from models.demos.blackhole.nc95.tt.fused import sparse_attend

            o = sparse_attend.attend(ops.bf16(q), idx, st["kvp"], self.Hq)
            ttnn.deallocate(idx)
            return o
        kg, vg, kmask = DS.gather_packed(idx, st["kvp"]) if "kvp" in st else DS.gather(idx, st["k"], st["v"])
        ttnn.deallocate(idx)
        qb = ttnn.reshape(q, (1, c, self.Hq, self.hd))  # [1, R, Hq, 256]
        sc = ttnn.matmul(qb, kg, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
        sc = ttnn.add(ttnn.multiply(sc, self.hd**-0.5), kmask)  # [1, R, Hq, 2048]
        p = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=ops.ck["hifi4"])
        o = ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)  # [1, R, Hq, 256]
        for t in (kg, vg, kmask):
            ttnn.deallocate(t)
        return ops.bf16(ttnn.reshape(o, (1, 1, c, self.Hq * self.hd)))

    def lanes_attend(self, q, k, v, qi, ki, wts, sts, lp):
        """N13 lanes: rows lane-major (lane l = rows l*R..l*R+R-1); sts = the lanes' cache states, lp = LanePos (one
        DevPos of R rows per lane, each with its own key bucket). Lane l's rows go to its own caches at its own position
        (one kv_write program for all lanes) and attend over its own cache with the B=1 chain on its row slice, so every
        lane computes exactly its B=1 rows. Returns bf16 [1, 1, B*R, Hq*256]."""
        B, R = len(lp.lanes), lp.rows
        if KV_WRITE_FUSED:
            from models.demos.blackhole.nc95.tt.fused import kv_write

            kv_write.run_lanes([(self._write_pairs(s, k, v, ki), dp.i32[0], l * R)
                                for l, (s, dp) in enumerate(zip(sts, lp.lanes))], R)
        else:
            assert "kvp" not in sts[0], "the packed cache takes decode rows through kv_write only"
            for l, (s, dp) in enumerate(zip(sts, lp.lanes)):
                for name, x in (("k", k), ("v", v), ("ik", ki)):
                    w = int(tuple(x.shape)[-1])
                    for r in range(R):
                        xs = ttnn.to_memory_config(ttnn.slice(x, [0, 0, l * R + r, 0], [1, 1, l * R + r + 1, w]), _row_shard(w))
                        ttnn.experimental.paged_update_cache(s[name], xs, update_idxs_tensor=dp.i32[r])
                        ttnn.deallocate(xs)
        if lane_rows_applies(sts, lp, self.topk):
            return self.lanes_attend_rows(q, qi, wts, sts, lp)
        outs = []
        for l, (s, dp) in enumerate(zip(sts, lp.lanes)):
            sl = lambda t: ttnn.slice(t, [0, 0, l * R, 0], [1, 1, (l + 1) * R, int(tuple(t.shape)[-1])])  # noqa: E731
            if selects(dp, self.topk):
                outs.append(self.attend_selected(sl(q), sl(qi), sl(wts), s, dp))
            else:
                outs.append(self.attend(sl(q), sl(qi), sl(wts), s, dp.Sp, dp.mask, dp.Sp > self.topk, dev=True))
        return outs[0] if B == 1 else ttnn.concat(outs, dim=2)

    def lanes_attend_rows(self, q, qi, wts, sts, lp):
        """DSL1: lanes_attend's select path on the shared pool without row slices: each lane's score reads its rows of
        the lane-major qi / wts by offset, its top-k ids are translated to pool rows, and tt/fused/sparse_attend's
        attend_lanes packs every lane's q in one program, runs one sparse_sdpa per call and unpacks every call's
        output into the step's rows in one program (no concat). DSL2: lanes share sparse_sdpa calls
        (sparse_attend.call_plan: 2 verify lanes of 3 rows, or up to 6 draft lanes of 1 row, per call, each row at SPLITS
        key splits); a shared call's ids are the lanes' translated ids in one tensor. Each lane's rows are bitwise its
        attend_selected on a slice (the fused form). Returns bf16 [1, 1, B*R, Hq*256]."""
        from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
        from models.demos.blackhole.nc95.tt.fused import page_rows, sparse_attend

        ops = self.ops
        R = lp.rows
        qb, qib, wf = ops.bf16(q), ops.bf16(qi), ops.f32(wts)
        plan = sparse_attend.call_plan(len(lp.lanes), R)  # DSL2: lanes sharing a sparse_sdpa call
        scored = None
        if score_lanes_applies(sts, lp):  # DS3: every lane's score in one program
            scored = DS.score_lanes(qib, wf, sts[0]["ik"], [(lp.lanes[l].pos_f, lp.lanes[l].rt, sts[l]["pv"], l * R, R)
                                                            for l in range(len(lp.lanes))])
        from models.demos.blackhole.nc95.tt.fused.dsa_select import rust as select_rust

        idxs = None
        if select_rust.enabled():  # NC95_DSA_SELECT_RUST: every lane's selection in one program
            if scored is None:
                scored = [DS.score(qib, wf, s["ik"], dp.pos_f, dp.Sp, rt=dp.rt if RT_WIDTH else None, pv=s["pv"], row0=l * R, rows=R)
                          for l, (s, dp) in enumerate(zip(sts, lp.lanes))]
            idxs = select_rust.pool_rows([s for s, _ in scored], [dp.i32[0] for dp in lp.lanes], [s["pv"] for s in sts], plan)
            if idxs is not None:
                for s, _ in scored:
                    ttnn.deallocate(s)
        else:
            select_rust.RAN["cpp"] += 1
        chosen, idxs = idxs is not None, idxs or []
        for row0, rows, lanes in () if chosen else plan:
            shared = None
            if len(lanes) > 1:
                shared = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, DS.TOPK]), ttnn.uint32,
                                                        ttnn.ROW_MAJOR_LAYOUT, q.device(), ttnn.DRAM_MEMORY_CONFIG)
            for l in lanes:
                s, dp = sts[l], lp.lanes[l]
                if scored is not None:
                    scores, bound = scored[l]
                else:
                    scores, bound = DS.score(qib, wf, s["ik"], dp.pos_f, dp.Sp, rt=dp.rt if RT_WIDTH else None,
                                             pv=s["pv"], row0=l * R, rows=R)
                idx = DS.topk(scores, bound)
                ttnn.deallocate(scores)
                if shared is None:
                    page_rows.translate(idx, s["pv"])
                else:  # the lane's pool rows straight into its rows of the call's ids
                    page_rows.translate(idx, s["pv"], out=shared, out_row0=l * R - row0)
                    ttnn.deallocate(idx)
            idxs.append(idx if shared is None else shared)
        o = sparse_attend.attend_lanes(qb, idxs, sts[0]["kvp"], self.Hq, [(r0, n) for r0, n, _ in plan])
        for idx in idxs:
            ttnn.deallocate(idx)
        return o

    _pf_cks = None

    def _prefill_cks(self):
        """(indexer, sparse_sdpa) compute configs: the indexer LLK takes bf16 DEST half-sync only (HiFi4 products);
        sparse_sdpa runs HiFi4 with fp32 DEST (q38fn's prefill configs)."""
        if DSALayer._pf_cks is None:
            arch = self.ops.mesh.arch()
            mk = lambda fp32: ttnn.init_device_compute_kernel_config(  # noqa: E731
                arch, math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=fp32,
                packer_l1_acc=False)
            DSALayer._pf_cks = (mk(False), mk(True))
        return DSALayer._pf_cks

    def _sparse_inputs(self, q, st, W, Tp):
        """sparse_sdpa operands: the packed [V | K] row-major copy of cache rows < W [1, 1, W, 512] and the query
        [0 | q_h] padded to 16 heads, row-major [1, 16, Tp, 512]."""
        Hq, hd = self.Hq, self.hd
        if "kvp" in st:  # N30: the persistent packed cache itself (rows >= W are never selected or staged)
            if GLUE and q.dtype == ttnn.bfloat16 and Hq <= SPARSE_HEADS:
                from models.demos.blackhole.nc95.tt.fused import dsa_glue

                return st["kvp"], dsa_glue.q_pack(q, Hq)
            qh = ttnn.permute(ttnn.reshape(q, (1, Tp, Hq, hd)), (0, 2, 1, 3))
            qh = ttnn.concat([ttnn.zeros_like(qh), qh], dim=-1)
            if Hq < SPARSE_HEADS:
                qh = ttnn.pad(qh, [(0, 0), (0, SPARSE_HEADS - Hq), (0, 0), (0, 0)], 0.0)
            return st["kvp"], ttnn.to_layout(qh, ttnn.ROW_MAJOR_LAYOUT)
        if GLUE and q.dtype == ttnn.bfloat16 and st["k"].dtype == ttnn.bfloat16 and Hq <= SPARSE_HEADS:
            from models.demos.blackhole.nc95.tt.fused import dsa_glue

            return dsa_glue.kv_pack(st["k"], st["v"], W), dsa_glue.q_pack(q, Hq)
        sl = lambda t: ttnn.slice(t, [0, 0, 0, 0], [1, 1, W, hd]) if int(tuple(t.shape)[-2]) != W else t  # noqa: E731
        kv = ttnn.to_layout(ttnn.concat([sl(st["v"]), sl(st["k"])], dim=-1), ttnn.ROW_MAJOR_LAYOUT)
        qh = ttnn.permute(ttnn.reshape(q, (1, Tp, Hq, hd)), (0, 2, 1, 3))  # [1, Hq, Tp, 256]
        qh = ttnn.concat([ttnn.zeros_like(qh), qh], dim=-1)  # [0 | q]: the packed row's V columns are skipped
        if Hq < SPARSE_HEADS:
            qh = ttnn.pad(qh, [(0, 0), (0, SPARSE_HEADS - Hq), (0, 0), (0, 0)], 0.0)
        return kv, ttnn.to_layout(qh, ttnn.ROW_MAJOR_LAYOUT)

    def _gather_attend(self, q, idx, st, r0, r1):
        """Rows r0..r1-1 of the (padded) query q [1, 1, Tp, Hq*256] over their selected keys (idx uint32 RM
        [1, 1, r1-r0, 2048]) in the decode form: dsa_select.gather + fp32 scores / softmax / p V (attend_selected's
        chain), PREFILL_GATHER_ROWS rows per gather. Returns [1, 1, r1-r0, Hq*256]."""
        from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

        ops, Hq, hd = self.ops, self.Hq, self.hd
        outs = []
        for g0 in range(r0, r1, PREFILL_GATHER_ROWS):
            g1 = min(r1, g0 + PREFILL_GATHER_ROWS)
            c = g1 - g0
            ig = idx if (g0, g1) == (r0, r1) else ttnn.slice(idx, [0, 0, g0 - r0, 0], [1, 1, g1 - r0, self.topk])
            kg, vg, kmask = DS.gather_packed(ig, st["kvp"]) if "kvp" in st else DS.gather(ig, st["k"], st["v"])
            qb = ttnn.reshape(ttnn.slice(q, [0, 0, g0, 0], [1, 1, g1, Hq * hd]), (1, c, Hq, hd))
            sc = ttnn.matmul(qb, kg, transpose_b=True, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
            sc = ttnn.add(ttnn.multiply(sc, hd**-0.5), kmask)  # [1, c, Hq, 2048]
            p = ttnn.softmax(sc, dim=-1, numeric_stable=True, compute_kernel_config=ops.ck["hifi4"])
            o = ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DRAM, compute_kernel_config=ops.mm_ck)
            for t in (kg, vg, kmask, sc, p):
                ttnn.deallocate(t)
            outs.append(ttnn.reshape(o, (1, 1, c, Hq * hd)))
        return outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)

    def prefill_select(self, q, qi, wts, st, pos, blocks=None, warm_rb=None):
        """Prefill rows pos..pos+T-1 (host positions; their K / V / IK rows already written) through core ops:
        `indexer_score_dsa` (sum_h relu(qi_h . ik) w_h, bf16 out, -inf past each row's position),
        `topk_large_indices` (the 2048 largest bf16 scores per row; -inf -> sentinel, so rows with <= 2048 causal keys
        keep all of them) and `sparse_sdpa` over a packed [V | K] row-major copy of the cache rows (q = [0 | q_h],
        qk_start_dim 256, the card's heads padded to 16). Replaces the masked-dense attention whose fp32 [Hq, c, Sp]
        chains and `ttnn.sort` grow with the context. Same selection rule as decode's N5b path (bf16 top-2048), but the
        scores come from the indexer LLK (bf16 DEST) instead of the fp32 score: ties / near-threshold keys may differ.
        PREFILL_SELECT == 3 replaces sparse_sdpa with the decode form (`_gather_attend`). Returns bf16 [1, 1, T, Hq*256].
        blocks (N52 targeted warm, serving.warm_prefill): run only the first `blocks` row blocks and return None (the
        width-dependent programs of a pass; the rest of the pass's programs do not depend on the width). warm_rb (a set,
        with blocks): the row-block slices of qi / wts / qh key on their start / end rows (SliceDeviceOperation), so the
        slices of every other row block run once per block size rb (the first call with that rb adds it to the set)."""
        ops = self.ops
        T = int(tuple(q.shape)[-2])
        Tp = ceil32(T)
        smax = self.smax(st)
        real = getattr(pos, "nreal", None)
        kv_end = pos + (T if real is None else real)
        gran = getattr(pos, "gran", None)
        if gran:  # N32: fixed widths: the tail of a pass rounds up to the pass granule (only masked extra keys)
            W = max(self.topk, min(smax, -(-(pos + Tp) // gran) * gran))
        else:
            W = max(self.topk, prefill_keys(pos + Tp, smax))  # key slice width (bucketed: few compiled shapes)
        assert W <= smax, (W, smax)
        Hq, hd = self.Hq, self.hd
        ick, sck = self._prefill_cks()
        if Tp != T:
            pad = lambda t: ttnn.pad(t, [(0, 0), (0, 0), (0, Tp - T), (0, 0)], 0.0)  # noqa: E731
            q, qi, wts = pad(q), pad(qi), pad(wts)
        sl = lambda t, w: t if int(tuple(t.shape)[-2]) == w else ttnn.slice(t, [0, 0, 0, 0], [1, 1, w, int(tuple(t.shape)[-1])])  # noqa: E731
        pv = st.get("pv")
        IK = sl(st["ik"], W) if pv is None else st["ikb"]  # N54: the pool's block view (indexer page-table mode)
        pg = {} if pv is None else dict(page_table=pv.table, paged_block_rows=pv.bs, paged_user_rows=W,
                                        cache_batch_idx=pv.lane)
        kv = qh = None
        if PREFILL_SELECT != 3:
            kv, qh = self._sparse_inputs(q, st, W, Tp)
        stage = {}
        if PREFILL_STAGE_KB > 0 and Tp >= 32 and kv is not None:
            g = ops.mesh.compute_with_storage_grid_size()
            stage = {"kv_l1_stage_rows": (PREFILL_STAGE_KB * 1024 // (2 * 2 * hd)) * int(g.x) * int(g.y),
                     "kv_valid_rows": kv_end}
            if "kvp" in st:  # the op stages min(rows, kv length): cap at the old W-row copy's length -> the same program
                stage["kv_l1_stage_rows"] = min(stage["kv_l1_stage_rows"], W)
            if pv is not None:  # N54: the window ends at the pool row after the last valid key (a hint: bitwise either way)
                stage["kv_valid_rows"] = pv.pool.row(pv.lane, kv_end - 1) + 1
        rb = max(32, min(Tp, (PREFILL_SCORE_MB << 20) // (2 * W) // 32 * 32))
        if gran:  # N32: power-of-two row blocks (they divide the row forms: few block shapes per width)
            rw = max(32, (PREFILL_SCORE_MB << 20) // (2 * W))
            rb = min(Tp, 1 << (rw.bit_length() - 1))
        outs = []
        glue_out = None
        if GLUE and PREFILL_SELECT != 3 and qh.layout == ttnn.ROW_MAJOR_LAYOUT and q.dtype == ttnn.bfloat16:
            from models.demos.blackhole.nc95.tt import fused as F
            from models.demos.blackhole.nc95.tt.fused import dsa_glue

            glue_out = F.allocate((1, 1, Tp, Hq * hd), ttnn.bfloat16, ttnn.TILE_LAYOUT, ops.mesh)
        for r0 in range(0, Tp, rb)[:blocks]:
            r1 = min(Tp, r0 + rb)
            n = r1 - r0
            qib = ttnn.slice(qi, [0, 0, r0, 0], [1, 1, r1, self.ih * self.ihd]) if (r0, r1) != (0, Tp) else qi
            qib = ttnn.permute(ttnn.reshape(qib, (1, n, self.ih, self.ihd)), (0, 2, 1, 3))  # [1, 4, n, 128]
            wb = ttnn.slice(wts, [0, 0, r0, 0], [1, 1, r1, self.ih]) if (r0, r1) != (0, Tp) else wts
            sc = ttnn.experimental.indexer_score_dsa(qib, IK, ops.bf16(wb), chunk_start_idx=pos + r0,
                                                     compute_kernel_config=ick, seq_shard_axes=[0], **pg)  # [1, 1, n, W]
            vl = max(self.topk, ceil32(min(kv_end, pos + r1)))
            kw = {"num_row_splits": PREFILL_TOPK_SPLITS} if PREFILL_TOPK_SPLITS > 1 else {}
            idx = ttnn.experimental.topk_large_indices(sc, k=self.topk, valid_length=vl if vl < W else None, **kw)
            ttnn.deallocate(sc)
            if pv is not None:  # N54: logical ids -> pool rows
                from models.demos.blackhole.nc95.tt.fused import page_rows

                page_rows.translate(idx, pv)
            if PREFILL_SELECT == 3:
                outs.append(self._gather_attend(q, idx, st, r0, r1))
                ttnn.deallocate(idx)
                continue
            qb = qh if (r0, r1) == (0, Tp) else ttnn.slice(qh, [0, 0, r0, 0], [1, SPARSE_HEADS, r1, 2 * hd])
            o = ttnn.transformer.sparse_sdpa(qb, kv, idx, hd, kv_format=ttnn.transformer.SparseKVFormat.BF16,
                                             scale=hd**-0.5, k_chunk_size=32, compute_kernel_config=sck,
                                             qk_start_dim=hd, **stage)  # [1, 16, n, 256] RM
            ttnn.deallocate(idx)
            if glue_out is not None:  # N26: heads < Hq of the row-major o straight into the TILE output rows r0..
                dsa_glue.o_unpack(o, glue_out, r0, Hq)
                ttnn.deallocate(o)
                continue
            if Hq < SPARSE_HEADS:
                o = ttnn.slice(o, [0, 0, 0, 0], [1, Hq, n, hd])
            outs.append(o)
        if kv is not None and "kvp" not in st:
            ttnn.deallocate(kv)
        if blocks is not None and warm_rb is not None and rb not in warm_rb:  # (warm) the other blocks' row slices
            warm_rb.add(rb)
            for r0 in range(0, Tp, rb)[blocks:]:
                r1 = min(Tp, r0 + rb)
                ttnn.deallocate(ttnn.slice(qi, [0, 0, r0, 0], [1, 1, r1, self.ih * self.ihd]))
                ttnn.deallocate(ttnn.slice(wts, [0, 0, r0, 0], [1, 1, r1, self.ih]))
                if qh is not None:
                    ttnn.deallocate(ttnn.slice(qh, [0, 0, r0, 0], [1, SPARSE_HEADS, r1, 2 * hd]))
        if blocks is not None:  # (warm) the outputs are not read
            own_ik = IK is not st.get("ik") and IK is not st.get("ikb")  # a slice made here (never a cache / pool view)
            for t in [glue_out, qh if glue_out is not None else None, IK if own_ik else None] + outs:
                if t is not None:
                    ttnn.deallocate(t)
            return None
        if glue_out is not None:
            ttnn.deallocate(qh)
            glue_out.update_tensor_topology(q.tensor_topology())
            o = glue_out if Tp == T else ttnn.slice(glue_out, [0, 0, 0, 0], [1, 1, T, Hq * hd])
            return o if o.dtype == ttnn.bfloat16 else ops.bf16(o)
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        if PREFILL_SELECT == 3:  # [1, 1, Tp, Hq*256] already
            return ops.bf16(o if Tp == T else ttnn.slice(o, [0, 0, 0, 0], [1, 1, T, Hq * hd]))
        o = ttnn.to_layout(o, ttnn.TILE_LAYOUT)  # [1, Hq, Tp, 256]
        o = ttnn.reshape(ttnn.permute(o, (0, 2, 1, 3)), (1, 1, Tp, Hq * hd))
        if Tp != T:
            o = ttnn.slice(o, [0, 0, 0, 0], [1, 1, T, Hq * hd])
        return ops.bf16(o)

    def __call__(self, x, st, pos, masks, chunk=128, parts=False):
        """x bf16 [1, 1, T, 3072] at positions pos..pos+T-1 (cache rows < pos already written). pos: int (host masks
        from `masks`) or DevPos (device positions + mask; all T rows in one chunk)."""
        ops = self.ops
        T = int(tuple(x.shape)[-2])
        q, k, v, qi, ki, wts = self.project(x)
        if isinstance(pos, LanePos):  # N13 lanes: one projection for every lane's rows, cache write + attention per lane
            o = self.lanes_attend(q, k, v, qi, ki, wts, st, pos)
            out = ops.linear_ar(o, self.wo, parts=parts)
            return ops.all_reduce(out, parts=parts)
        self.write_cache(st, pos, k, v, ki)
        if isinstance(pos, DevPos) and selects(pos, self.topk):
            o = self.attend_selected(q, qi, wts, st, pos)
        elif isinstance(pos, DevPos):
            o = self.attend(q, qi, wts, st, pos.Sp, pos.mask, pos.Sp > self.topk, dev=True)
        elif PREFILL_SELECT and (pos + T > self.topk or PREFILL_SELECT >= 2) and self.smax(st) >= self.topk:
            o = self.prefill_select(q, qi, wts, st, pos)
        else:
            outs = []
            # N34: a fixed-form pass that does not start at 0 (a continuation) attends over a fixed key width (the
            # small K / V caches' rows: <= topk keys here), so its programs do not follow the start; masks are values
            cont = pos > 0 and getattr(pos, "gran", None) is not None and pos + T <= dense_cont_keys(st, self.topk)
            for c0 in range(0, T, chunk):
                c1 = min(T, c0 + chunk)
                sl = lambda t: t if (c0 == 0 and c1 == T) else ttnn.slice(t, [0, 0, c0, 0], [1, 1, c1, int(tuple(t.shape)[-1])])  # noqa: E731
                # N32: one masked key tile past the chunk's keys (dense_keys), so every row's last PV block is zero;
                # N34: a continuation at the fixed width dense_cont_keys (+ that tile)
                Sp = dense_keys(dense_cont_keys(st, self.topk) if cont else pos + c1, self.smax(st))
                outs.append(self.attend(sl(q), sl(qi), sl(wts), st, Sp, masks.causal(pos + c0, c1 - c0, Sp), pos + c1 > self.topk))
            o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        out = ops.linear_ar(o, self.wo, parts=parts)
        return ops.all_reduce(out, parts=parts)


# N25: zero the tile padding rows of a prefill chunk's k / v / index keys before the whole-tile cache fill
PAD_ZERO = os.environ.get("NC95_DSA_PAD_ZERO", "1") != "0"
# N26: the prefill select path's layout glue around sparse_sdpa as single programs (tt/fused/dsa_glue: q pack, kv pack,
# o unpack; exact copies, bitwise); 0 = the composed reshape / permute / concat / pad / to_layout chains
GLUE = os.environ.get("NC95_DSA_GLUE", "1") != "0"
PREFILL_KEY_STEP = int(os.environ.get("NC95_PREFILL_KEY_STEP", "2048"))


# N43: decode / verify / draft / chain / lanes rows of the select path (Sp > 2048) through one sparse_sdpa call per DSA
# layer (tt/fused/sparse_attend: q38fn's decode form, key splits fixed for every row count) instead of gather + the fp32
# composed chain. NOT bitwise (approximate exp, bf16 score / state tiles: ~2% relative attention error vs fp64, the
# chain ~0.25%); accepted on reply rows against the CPU oracle (KL ratio 1.004-1.032 at 9k / 32k keys, tokens per
# speculative step unchanged). On by default; NC95_DSA_FUSED_ATTN=0 = the chain, the outputs before N43.
FUSED_ATTN = os.environ.get("NC95_DSA_FUSED_ATTN", "1") != "0"


def fused_attn_applies(st, rows: int) -> bool:
    """The fused form serves a select-path call of `rows` rows on the packed cache (rows <= sparse_attend.ROWS_MAX)."""
    from models.demos.blackhole.nc95.tt.fused import sparse_attend

    return FUSED_ATTN and "kvp" in st and rows <= sparse_attend.ROWS_MAX


def lane_rows_applies(sts, lp, topk: int) -> bool:
    """DSL1 (sparse_attend.LANE_ROWS): a lanes step of >= 2 lanes whose every lane takes the fused select path on the
    shared paged pool (one kvp pool tensor for every lane: N54). Anything else keeps the per-lane slices (pool off is
    unchanged)."""
    from models.demos.blackhole.nc95.tt.fused import sparse_attend

    B, R = len(lp.lanes), lp.rows
    if not (sparse_attend.LANE_ROWS and B >= 2 and B * R <= 16):
        return False
    if not all("pv" in s and fused_attn_applies(s, R) and selects(dp, topk) for s, dp in zip(sts, lp.lanes)):
        return False
    return all(s["kvp"] is sts[0]["kvp"] and s["ik"] is sts[0]["ik"] for s in sts)


def score_lanes_applies(sts, lp) -> bool:
    """DS3 (dsa_select.SCORE_LANES): inside lanes_attend_rows, every lane's score in one program when each lane has the
    run-time width (N52) with the same (add, smax), one page table and at most LANES_MAX lanes. Else one score call per
    lane (as after DSL1)."""
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    if not (DS.SCORE_LANES and RT_WIDTH and 2 <= len(lp.lanes) <= DS.LANES_MAX):
        return False
    rts = [dp.rt for dp in lp.lanes]
    if any(rt is None for rt in rts) or any(tuple(rt[1:]) != tuple(rts[0][1:]) for rt in rts):
        return False
    t0 = sts[0]["pv"].table
    return all(s["pv"].table is t0 for s in sts)


def attn_mm_max_keys() -> int:
    """The dense PV's multi-core program is checked bitwise for key buckets 256..2048 (tools/n30_pv_config_check)."""
    return 2048


# N32: the dense prefill attention's key width gets one masked key tile past prefill_keys. ttnn's matmul program
# (bmm_large_block_zm_fused_bias_activation, packer L1 accumulation) sums K blocks 0..n-2 in L1 and reloads that sum
# into Dest for the last block, so a row's bits depend on whether its last nonzero key tile is the program's last
# block. With in0_block_w 1 (tt/mmcfg.pv_spec) and a zero last block for every row, a row's PV is the same at every key
# width (a fixed row form's wider Sp, the dynamic path's ceil32). 0 = off (and NC95_MM_PIN=0 turns it off too).
PV_TAIL = 32 if os.environ.get("NC95_PV_TAIL", "1") != "0" else 0


def dense_keys(nkeys: int, smax: int) -> int:
    from models.demos.blackhole.nc95.tt import mmcfg

    return prefill_keys(nkeys, smax) + (PV_TAIL if mmcfg.PIN else 0)


def _key_rows(cache, n: int):
    """The first n rows of a [1, 1, rows, w] key cache; zero rows past its end (the dense PV's masked tail tile)."""
    rows, w = int(tuple(cache.shape)[-2]), int(tuple(cache.shape)[-1])
    if n <= rows:
        return ttnn.slice(cache, [0, 0, 0, 0], [1, 1, n, w])
    z = ttnn.zeros([1, 1, n - rows, w], dtype=cache.dtype, layout=ttnn.TILE_LAYOUT, device=cache.device(),
                   memory_config=DRAM)
    out = ttnn.concat([cache, z], dim=2)
    ttnn.deallocate(z)
    return out


def prefill_keys(nkeys: int, smax: int) -> int:
    """Key width of a prefill chunk: up to PREFILL_KEY_STEP keys the tile-padded count; beyond, a multiple of
    PREFILL_KEY_STEP (capped at the cache), so a long prompt compiles a few attention shapes instead of one per
    128-row chunk (32k: 16 instead of 256). The extra keys are masked."""
    if nkeys <= PREFILL_KEY_STEP:
        return ceil32(nkeys)
    return min(smax, -(-nkeys // PREFILL_KEY_STEP) * PREFILL_KEY_STEP)


_SHARDS = {}


def _row_shard(w):
    """One-tile-row height shard on one core: paged_update_cache's input layout."""
    if w not in _SHARDS:
        _SHARDS[w] = ttnn.create_sharded_memory_config((32, w), ttnn.CoreGrid(y=1, x=1), ttnn.ShardStrategy.HEIGHT,
                                                       ttnn.ShardOrientation.ROW_MAJOR, use_height_and_width_as_shard_shape=True)
    return _SHARDS[w]


class PrefillPos(int):
    """N32: the host position of a fixed-row-form prefill pass (an int: every int-position path is unchanged) with the
    pass's real rows (`nreal`; rows past it are pad rows), the DSA key-width granule (`gran`) and the device row mask
    [1, 1, T, 1] bf16 (1 on real rows; `rowmask`, None when every row is real).
    N34: `front` rows before the first token (a continuation from pos + front, off the tile grid): history already in
    the state and caches (GDP identity rows, cache rows kept); `nreal` counts them (the real rows are front..nreal-1)."""

    def __new__(cls, pos, real, gran, rowmask=None, front=0):
        o = super().__new__(cls, pos)
        o.nreal, o.gran, o.rowmask = int(real), int(gran), rowmask  # (not "real": int.real is the value)
        o.front = int(front)
        assert 0 <= o.front < 32 and (o.front == 0 or (o.nreal > o.front and rowmask is not None)), (front, real)
        return o


def dense_cont_keys(st, topk: int) -> int:
    """N34: the key width of a continuation pass's dense attention chunks (every key < topk): the small K / V caches'
    rows (min(max_ctx, topk); the K / V caches' when they are not split)."""
    return min(topk, int(tuple(st["k"].shape)[-2]))


class DevPos:
    """Device-side positions of T consecutive query rows (decode / verify; trace-safe): i32 = T int32 [1] tensors
    (row r's cache index), mask [1, 1, T, Sp] fp32 (0 where key <= the row's position, -inf elsewhere), Sp = the key
    bucket (multiple of 32; keys >= Sp are not read), pos_f = the row positions fp32 [1, 1, T, 1] (or None).
    rt (N52, RT_WIDTH): (base fp32 position tile, add, smax): the select path's bucket is bucket(base row 0 + add,
    smax) computed on the device; Sp then only picks the path (and is the trace key's class)."""

    def __init__(self, i32, mask, Sp, pos_f=None, rt=None):
        self.i32, self.mask, self.Sp, self.pos_f, self.rt = i32, mask, Sp, pos_f, rt


def selects(dp, topk: int) -> bool:
    """a decode / verify DevPos takes the select path (N5b): Sp > topk, or (RT_WIDTH 2) any run-time width DevPos"""
    if not SELECT or dp.pos_f is None:
        return False
    return dp.Sp > topk or (RT_WIDTH >= 2 and dp.rt is not None and dp.rt[2] > topk)


class LanePos:
    """N13: the positions of a lanes step: lanes = one DevPos of `rows` consecutive rows per lane (each lane at its own
    position and key bucket); the step's input rows are lane-major (lane l = rows l*rows..)."""

    def __init__(self, lanes, rows):
        self.lanes, self.rows = list(lanes), rows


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
