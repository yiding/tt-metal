# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 fixed-shape serving open (N32): warm every program the serving paths can run, then forbid program-cache
misses until close (a miss throws: "program cache miss occurred, but cache misses are forbidden").

    m = NC95Device(mesh, max_ctx=...); states = [m.new_state() ...]; decoders = [SpecDecoder(m, st), Decoder(m, st)]
    info = open_serving(m, states, decoders)            # after every state / decoder / lane buffer is allocated

What is warmed (the fixed-form prefill: every pass is one of `prefill_forms(seg)`, pad rows never reach state):
  prefill  every row form at position 0 on the block cover (NC95Device.block_cover: one block per program signature),
           the drafter pass, the last-row picks, the greedy head, the device first-token draw, the host-fallback logits;
  DSA      every (form, key width) a pass can meet (widths round up to dsa_gran(seg)), on one target DSA layer and
           the drafter's DSA layer (zero rows; the select path's programs only depend on (form, width));
  decode   every key bucket of every given decoder (Decoder: greedy / device-sampled / host-fallback logits;
           SpecDecoder: start, greedy and sampled steps; lane decoders: the same per lane-bucket tuple (Sp, .., Sp),
           the lane programs factor per lane) and a LaneDriver's lone-lane B=1 decoders.
Sampling parameters are device values (never in a program key); the host top_p / top_k fallback reads the head
logits (the greedy head's linear) and draws on the host. Values written to the states are junk: every state is
reset after the warm-up (KV rows past a sequence's position are masked / rewritten before they are read).
"""

from __future__ import annotations

import contextlib
import os
import time

import torch
import ttnn

from models.demos.blackhole.nc95.tt import model as M
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt.decode import MIN_BUCKET, Decoder, SpecDecoder, bucket, step_bucket
from models.demos.blackhole.nc95.tt.dsa import PREFILL_SELECT, PrefillPos
from models.demos.blackhole.nc95.tt.lanes import LaneDecoder, LaneDriver, LaneSpecDecoder
from models.demos.blackhole.nc95.tt.sampling import RECOMMENDED, SamplingParams

# 1 = warm the prefill forms on every block (forward_x) instead of the block cover (A/B of the cover)
WARM_FULL = os.environ.get("NC95_WARM_FULL", "0") == "1"
WARM_TOKEN = 13  # any token id: the warm-up's values are never read
HOST_PARAMS = SamplingParams(temperature=1.0, top_p=0.9, seed=1)  # top_p < 1: the host fallback
DEV_PARAMS = SamplingParams(temperature=RECOMMENDED.temperature, min_p=RECOMMENDED.min_p, seed=1)


def buckets(smax: int, rows: int) -> list[int]:
    """the key buckets bucket(p + rows, smax) of every position p in 0..smax-rows (N52: their trace-key classes
    step_bucket, each once: with NC95_DSA_RT_WIDTH every select bucket is one class, warmed at its top position)"""
    out, b = [], MIN_BUCKET
    while True:
        out.append(min(b, smax))
        if b >= smax:
            break
        b *= 2
    out = [s for s in out if s >= rows]
    return list(dict.fromkeys(step_bucket(s, smax) for s in out))


def snap(mesh) -> dict:
    """program-cache entries and the allocated DRAM / L1_SMALL bytes per card (banks x per bank)"""
    ttnn.synchronize_device(mesh)
    out = {"entries": int(mesh.num_program_cache_entries())}
    for name, bt in (("dram", ttnn.BufferType.DRAM), ("l1_small", ttnn.BufferType.L1_SMALL)):
        v = ttnn.get_memory_view(mesh, bt)
        out[name + "_bytes"] = int(v.num_banks) * int(v.total_bytes_allocated_per_bank)
    return out


def ring_record(mesh) -> dict:
    """N41: the kernel-config ring of this mesh: the knob it was opened with (None: opened elsewhere, e.g. by the vLLM
    plugin from its tt config) and the worker L1 bank size the allocator reports (64 KiB smaller with the +64 ring)."""
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
    return {"kernel_config_extra_kib": getattr(mesh, "nc95_kernel_config_extra_kib", None),
            "l1_bank_bytes": int(v.total_bytes_per_bank), "l1_banks": int(v.num_banks)}


def _dsa_layer(m):
    for bi, L in sorted(m.layers.items()):
        if L["kind"] == "dsa":
            return bi, L["mixer"]
    return None, None


# N34: prefills may continue a state from any position (prefix reuse): the warm covers every pass of plan_continue
# (any tile-aligned start, every form that fits); 0 = the cold plans only (prefill from 0)
CONTINUE = os.environ.get("NC95_PREFILL_CONTINUE", "1") != "0"


def serve_passes(m, seg: int, continuation: bool | None = None) -> set:
    """every (start, form) pass any prefill of at most m.max_ctx tokens can run (plan_prefill: full passes from 0 by
    seg, forms that fit the cache rows, the greedy split of a tail that would pass the cache end). continuation
    (default CONTINUE, N34): also every pass of a continuation from any position (plan_continue: a first pass at any
    tile-aligned start on any form that fits, then the cold plan's grid passes)."""
    room, forms = m.cache_rows(), M.prefill_forms(seg)
    if CONTINUE if continuation is None else continuation:
        return {(a, F) for a in range(0, room, 32) for F in forms if a + F <= room}
    passes = set()
    for a in range(0, room, seg):
        for F in forms:
            if a + F <= room:
                passes.add((a, F))
    for a0 in range(max(0, room - 2 * seg) // seg * seg, room, seg):  # the tails split near the cache end
        for n in range(1, min(seg, room - a0) + 1):
            passes.update((a0 + a, F) for a, _, F in M.plan_prefill(n, seg, room - a0, forms))
    return passes


def serve_forms(m, seg: int, continuation: bool | None = None) -> list[int]:
    """the row forms a prefill at this model's max_ctx can run (forms past the cache rows never occur)"""
    return sorted({F for _, F in serve_passes(m, seg, continuation)})


def dsa_combos(m, st, seg: int, continuation: bool | None = None) -> dict:
    """{(form, key width): pass start} for every select-path pass any prefill on this model can run (serve_passes)"""
    bi, layer = _dsa_layer(m)
    if layer is None:
        return {}
    smax = layer.smax(st["layers"][bi])  # the index-key cache length (N30: K / V tile caches may be shorter)
    gran, topk = M.dsa_gran(seg), layer.topk
    out = {}
    for a, F in sorted(serve_passes(m, seg, continuation)):
        if not (PREFILL_SELECT and (a + F > topk or PREFILL_SELECT >= 2) and smax >= topk):
            continue  # the composed dense chunks (position 0 only): warmed by the form passes
        W = max(topk, min(smax, -(-(a + F) // gran) * gran))
        out.setdefault((F, W), a)
    return out


WARM_BLOCKS = 1  # N52 targeted warm: row blocks of a (form, width) pass run per combo (tests: the program set)


def warm_dsa_widths(m, st, seg: int, combos, mtp: bool, full: bool = False):
    """every (form F, key width W) of the select path (dsa_combos). Targeted (default; q38fn W25's design): per form,
    the DSA layers' projections once, then per width only the width-dependent part, `prefill_select(..., blocks=
    WARM_BLOCKS, warm_rb=...)`: the IK slice (non-paged), indexer_score_dsa, topk_large_indices, sparse_sdpa (its
    stage rows follow W) and o_unpack for one row block, plus the qi / wts / qh row slices of every row block once per
    (form, block size) (slice keys on its start / end: wp D, 12-25). A width whose programs all ran before, for another
    form or layer (DSALayer.select_programs), is left out: most of them, as the programs follow the block's rows and the width, and
    most forms share their blocks. Ops in the block loop whose key does not hold r0:
    indexer_score_dsa (chunk_start_idx excluded), topk_large_indices (valid_length value excluded), sparse_sdpa
    (kv_valid_rows excluded), o_unpack / page_rows.translate (r0 / ids in runtime args; generic_op hashes no values).
    Every other program of the pass (cache write, q_pack, wo, all-reduce) does not depend on W: each form's whole layer
    runs once, at its first width. full=True: today's warm (the whole layer per combo), kept
    for the program-set test."""
    bi, layer = _dsa_layer(m)
    gran = M.dsa_gran(seg)
    pp = M.RESID_FOLD

    def whole(F, W, a):
        pos = PrefillPos(a, F, gran)
        x = ttnn.from_torch(torch.zeros(1, 1, F, m.d.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=m.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        ttnn.deallocate(layer(x, st["layers"][bi], pos, m.masks, parts=pp))
        if mtp:
            ttnn.deallocate(m.mtp["dsa"](x, st["mtp"], pos, m.masks))
        m.masks.clear()
        ttnn.deallocate(x)

    if full:
        for (F, W), a in sorted(combos.items()):
            whole(F, W, a)
        return
    targets = [(layer, st["layers"][bi])] + ([(m.mtp["dsa"], st["mtp"])] if mtp else [])
    forms = {}
    for (F, W), a in sorted(combos.items()):
        forms.setdefault(F, []).append((W, a))
    ran = set()  # the keys of the programs that ran

    def new(L, ls, F, a) -> bool:
        keys = set(L.select_programs(ls, PrefillPos(a, F, gran), F))
        if keys <= ran:
            return False
        ran.update(keys)
        return True

    for F, widths in sorted(forms.items()):
        whole(F, *widths[0])  # the form's whole layer once, at its first width
        for L, ls in targets:
            new(L, ls, F, widths[0][1])
        todo = [(L, ls, [a for _, a in widths[1:] if new(L, ls, F, a)]) for L, ls in targets]
        if not any(starts for _, _, starts in todo):
            continue
        x = ttnn.from_torch(torch.zeros(1, 1, F, m.d.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        for L, ls, starts in todo:
            if not starts:
                continue
            q, k, v, qi, ki, wts = L.project(x)
            for t in (k, v, ki):
                ttnn.deallocate(t)
            done = set()  # the block sizes whose row slices ran (the whole layer at widths[0] ran its own)
            for a in starts:
                L.prefill_select(q, qi, wts, ls, PrefillPos(a, F, gran), blocks=WARM_BLOCKS, warm_rb=done)
            for t in (q, qi, wts):
                ttnn.deallocate(t)
        ttnn.deallocate(x)


def warm_prefill(m, st, seg: int, info: dict, full_widths: bool = False):
    """every row form at 0 (block cover + drafter + picks + heads), then every (form, width) of the DSA layers
    (warm_dsa_widths: targeted, or the whole layer per combo with full_widths)"""
    from models.demos.blackhole.nc95.tt.fused import row_pick

    mtp = "mtp" in st and m.mtp is not None
    t0 = time.time()
    forms = serve_forms(m, seg)
    for F in forms:
        n = F - 1  # pad rows present: the row-mask programs
        m.reset_state(st)
        pos = m.pass_pos(0, n, F, seg)
        x = m.embed([WARM_TOKEN] * F)
        h = m.forward_x(x, st, pos, own_x=True) if WARM_FULL else m.warm_forward(x, st, pos, own_x=True)
        m.masks.clear()
        hl = row_pick.run(h, n - 1)
        R.card_tensors(m.head_top1(hl, m.vocab_ar))
        m.sample_first(hl, DEV_PARAMS, F)
        m.sample_first(hl, HOST_PARAMS, F)
        ttnn.deallocate(hl)
        if mtp:
            g = m.mtp_x(m.embed([WARM_TOKEN] * F), h, st, pos, own_e=True)
            m.masks.clear()
            ttnn.deallocate(row_pick.run(g, n - 1))
            ttnn.deallocate(g)
        ttnn.deallocate(h)
    info["short_forms"] = warm_short(m)
    ttnn.synchronize_device(m.mesh)
    info["forms"] = list(forms)
    info["forms_s"] = round(time.time() - t0, 2)
    t0 = time.time()
    combos = dsa_combos(m, st, seg)
    bi, layer = _dsa_layer(m)
    pp = M.RESID_FOLD
    warm_dsa_widths(m, st, seg, combos, mtp, full=full_widths)
    ttnn.synchronize_device(m.mesh)
    info["dsa_widths"] = sorted({W for _, W in combos})
    info["dsa_combos"] = len(combos)
    # N34: a continuation's dense passes (a > 0, a + F <= topk): one key width (dsa.dense_cont_keys) per chunk rows,
    # with front rows (kv_write.keep_front on the tile caches, the packed rows from `lo`)
    dense = dense_cont_passes(m, st, seg)
    for a, F in dense:
        pos = PrefillPos(a, F, M.dsa_gran(seg), m.row_mask(F, F, 1), 1)
        x = ttnn.from_torch(torch.zeros(1, 1, F, m.d.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        ttnn.deallocate(layer(x, st["layers"][bi], pos, m.masks, parts=pp))
        if mtp:
            ttnn.deallocate(m.mtp["dsa"](x, st["mtp"], pos, m.masks))
        m.masks.clear()
        ttnn.deallocate(x)
    ttnn.synchronize_device(m.mesh)
    info["dsa_dense_cont"] = [F for _, F in dense]
    info["keep_front_warm"] = warm_keep_front(m, st, mtp)
    info["small_rows_warm"] = warm_small_rows(m, st, mtp)
    info["dsa_s"] = round(time.time() - t0, 2)


def warm_short(m) -> list:
    """the prompt passes without uploads (tt/short_pass): their programs are those of an expert cache's layer, which the block cover needn't have. One of these layers
    with each of their forms; the numbers are junk"""
    path = getattr(m, "cache_path", None)
    if path is None or not path.short.forms or not path.layers:
        return []
    layer = path.layers[min(path.layers)]
    for F in sorted(path.short.forms):
        assert path.prompt_begin([(F, 0, min(F - 1, path.short.limit))]) is None and path.short.on, F
        x = ttnn.from_torch(torch.zeros(1, 1, F, m.d.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        ttnn.deallocate(layer(x, x, parts=False, real=min(F - 1, path.short.limit)))
        ttnn.deallocate(x)
    path.short.on = False
    path.short.reset()
    return sorted(path.short.forms)


def keep_front_caches(m, st, mtp: bool) -> dict:
    """{W: one DSA tile cache of that width}: the caches a continuation pass's front rows are kept from
    (kv_write.keep_front in DSA.write_cache / _write_rows_kvp: k, v, ik of every DSA layer and of the drafter)"""
    sts = [st["layers"][bi] for bi, L in sorted(m.layers.items()) if L["kind"] == "dsa"]
    if mtp:
        sts.append(st["mtp"])
    out = {}
    for s in sts:
        for name in ("k", "v", "ik"):
            if name == "ik" and isinstance(s, dict) and "pv" in s:
                continue  # N54: a paged pool's front rows take the PAGED form (paged_keep_front)
            c = s.get(name) if isinstance(s, dict) else None
            if c is not None:
                out.setdefault(int(tuple(c.padded_shape)[-1]), c)
    return out


def warm_keep_front(m, st, mtp: bool) -> list:
    """N35: kv_write.keep_front once per cache width when continuations run (CONTINUE). Under NC95_DSA_PREFILL_SELECT=2
    (default) every continuation pass takes the select path, whose warm (dsa_combos) has no front rows, and
    dense_cont_passes is empty, so nothing else runs it (n35_ops_check post2 ops_b1: a GenericOp miss at the first
    off-grid continuation). Its program depends on the width only (pos and front are runtime args, the accessors are
    DRAM interleaved bf16 tiles); x is a scratch tile row, the cache is only read. Returns the widths warmed."""
    if not CONTINUE or _dsa_layer(m)[0] is None:
        return []
    from models.demos.blackhole.nc95.tt.fused import kv_write

    out = []
    for W, cache in sorted(keep_front_caches(m, st, mtp).items()):
        x = ttnn.from_torch(torch.zeros(1, 1, 32, W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        kv_write.keep_front(x, cache, 0, 1)
        ttnn.deallocate(x)
        out.append(W)
    pk = paged_keep_front(m, st, mtp)
    if pk is not None:  # N54: the index-key pool's PAGED keep_front (one program: the table row is a runtime arg)
        ik, pv = pk
        W = int(tuple(ik.padded_shape)[-1])
        x = ttnn.from_torch(torch.zeros(1, 1, 32, W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        kv_write.keep_front(x, ik, 0, 1, pv=pv)
        ttnn.deallocate(x)
        out.append(f"{W}p")
    ttnn.synchronize_device(m.mesh)
    return out


def warm_small_rows(m, st, mtp: bool) -> list:
    """kv_write.tile_rows once per width of the small tile K / V caches (flat also with a paged pool): a pass that starts
    below their last row and ends past it writes them with it (DSA._write_rows_kvp). The forms warmed at position 0
    reach it only if one of them has more rows than these caches (2048): the default segment (8192) does, a segment of
    2048 or less doesn't, and its first continuation across row 2048 was a program-cache miss (n34_card_gate fronts,
    --seg 2048, 2026-12-27). One program per width, for every position and row count. Writes a zero tile row at row 0
    (the open resets the states). Returns the widths."""
    from models.demos.blackhole.nc95.tt.fused import kv_write

    sts = [st["layers"][bi] for bi, L in sorted(m.layers.items()) if L["kind"] == "dsa"] + ([st["mtp"]] if mtp else [])
    caches = {}
    for s in sts:
        if isinstance(s, dict) and "kvp" in s:  # (without the packed rows K / V span the whole context: fill_cache only)
            for name in ("k", "v"):
                caches.setdefault(int(tuple(s[name].padded_shape)[-1]), s[name])
    for W, cache in sorted(caches.items()):
        x = ttnn.from_torch(torch.zeros(1, 1, 32, W), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)
        kv_write.tile_rows(x, cache, 0, 32)
        ttnn.deallocate(x)
    if caches:
        ttnn.synchronize_device(m.mesh)
    return sorted(caches)


def paged_keep_front(m, st, mtp: bool):
    """N54: (ik pool, PageView) of the first paged DSA state, or None (flat caches)"""
    sts = [st["layers"][bi] for bi, L in sorted(m.layers.items()) if L["kind"] == "dsa"] + ([st["mtp"]] if mtp else [])
    return next(((s["ik"], s["pv"]) for s in sts if isinstance(s, dict) and "pv" in s), None)


def dense_cont_passes(m, st, seg: int, continuation: bool | None = None) -> list:
    """N34: one (start, form) per distinct dense attention chunk of a continuation pass (a > 0, a + F <= topk: the
    composed chunks of min(F, 128) rows at the fixed key width), at the smallest such start"""
    bi, layer = _dsa_layer(m)
    if layer is None or not (CONTINUE if continuation is None else continuation):
        return []
    topk, out, seen = layer.topk, [], set()
    lim = min(topk, m.cache_rows())
    for F in sorted(serve_forms(m, seg, continuation)):
        c = min(F, 128)
        if 32 + F <= lim and not (PREFILL_SELECT >= 2) and c not in seen:
            seen.add(c)
            out.append((32, F))
    return out


class _Eager:
    """a decoder's units run eagerly (no capture) while warming; its host-side step state is reset after"""

    def __init__(self, d):
        self.d = d

    def __enter__(self):
        self.old = self.d.use_trace
        self.d.use_trace = False
        return self.d

    def __exit__(self, *exc):
        d = self.d
        d.use_trace = self.old
        for k, v in (("_dev_next", None), ("_dev_kind", "g"), ("warm", False), ("cur", None), ("_s_ran", False)):
            if hasattr(d, k):
                setattr(d, k, v)
        if getattr(d, "sctl", None) is not None:
            d.sctl.invalidate()
        if isinstance(getattr(d, "stats", None), dict) and "steps" in d.stats:
            d.stats = {k: (0 if k == "steps" else []) for k in d.stats}
        return False


def _g0(m):
    return ttnn.from_torch(torch.zeros(1, 1, 1, m.d.dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(m.mesh), memory_config=M.DRAM)


UNIT_S = {}  # N52: warm_decoder's wall per decoder type and unit kind (s, summed over classes; open_serving's info)


def spec_warm_pos(d, Sp: int) -> int:
    """N52 (12-25, T1's PoolError): the host position at which the open warms / records a speculative decoder's key class
    Sp. A step at p writes spec_rows_ahead(k) rows past p (target, drafter and chain rows: 2k for k >= 1), more than its
    R = k + 1 verify rows, so p = Sp - max(R, spec_rows_ahead(k)): the step's last row is Sp - 1 (at Sp = smax: inside
    the lane and the table's width). Checked to be the key class of Sp - R (the old warm position) in every mode."""
    from models.demos.blackhole.nc95.tt.paged_pool import spec_rows_ahead

    p = Sp - max(d.R, spec_rows_ahead(d.k))
    if p < 0 or step_bucket(p + d.R, d.smax) != step_bucket(Sp, d.smax):
        raise RuntimeError(f"nc95: no warm position for {type(d).__name__} key class {Sp} (smax {d.smax}, R {d.R}, "
                           f"k {d.k}): p {p} keys class {step_bucket(max(p, 0) + d.R, d.smax)}")
    return p


def warm_decoder(m, d, sampled: bool = True) -> int:
    """every key bucket of decoder `d` (eager units); returns the steps run. Records the wall of each unit kind
    (UNIT_S; print-only, N52 open-time split)."""
    tok, n = WARM_TOKEN, 0
    u = UNIT_S.setdefault(type(d).__name__, {})

    def t(kind, fn, *args, **kw):
        t0 = time.time()
        r = fn(*args, **kw)
        u[kind] = round(u.get(kind, 0.0) + time.time() - t0, 3)
        return r

    with _Eager(d):
        if isinstance(d, SpecDecoder):
            g0 = _g0(m)
            for Sp in buckets(d.smax, d.R):
                p = spec_warm_pos(d, Sp)
                drafts = t("start", d.start, g0, p)
                if not d.dev:  # host-accept path: every commit variant (SpecDecoder's own warm-up)
                    for b in range(d.k):
                        t("commit", d._commit_all, b, full=True)
                # N52 kind merge: on the device accept path greedy and sampled steps are one unit ("step_s"; the
                # sampling words are run-time data), so one step warms both; host accept: the greedy units
                _, drafts = t("greedy", d.step, tok, drafts, p)
                if sampled and d.dev:
                    t("sampled", d.step, tok, drafts, p, params=DEV_PARAMS)
                n += 1
        elif isinstance(d, Decoder):
            for Sp in buckets(d.smax, d.rows):
                p = Sp - d.rows
                t("greedy", d.step, [tok] * d.rows, p)
                if sampled and d.samp is not None:
                    t("sampled", d.step, [tok], p, params=DEV_PARAMS)
                    t("host_logits", d.step, [tok], p, params=HOST_PARAMS)
                n += 1
        elif isinstance(d, LaneSpecDecoder):
            for Sp in buckets(d.smax, d.R):
                ps = [spec_warm_pos(d, Sp)] * d.B
                _, drafts = t("greedy", d.step, [tok] * d.B, [[tok] * d.k for _ in range(d.B)], ps)
                if sampled and d.dev:  # (one unit since the N52 kind merge; the sampled words once)
                    t("sampled", d.step, [tok] * d.B, drafts, ps, params=[DEV_PARAMS] * d.B)
                n += 1
        elif isinstance(d, LaneDecoder):
            for Sp in buckets(d.smax, 1):
                ps = [Sp - 1] * d.B
                t("greedy", d.step, [tok] * d.B, ps)
                if sampled:
                    t("sampled", d.step, [tok] * d.B, ps, params=[DEV_PARAMS] * d.B)
                n += 1
        else:
            raise TypeError(f"open_serving: unknown decoder {type(d).__name__}")
    return n


def warm_masks(m, decoders) -> list:
    """N53: with a mask table open, the mask program once per verify row count of the speculative decoders, with a set (its
    hash holds neither the index nor an address); then the table is sealed: a step of another row count is an error"""
    if m.mask_table is None:
        return []
    rows = sorted({d.R * getattr(d, "B", 1) for d in decoders if isinstance(d, (SpecDecoder, LaneSpecDecoder)) and d.dev})
    for T in rows:
        m.mask_table.warm(T)
    m.mask_table.sealed = True
    return rows


def record_resident(m, decoders) -> dict:
    """N52 (NC95_TRACE_RESIDENT=1, called by open_serving with m.serving set, after every program ran and the
    embedding table is at its served address): capture the traces every sampled reply replays, so no reply pays a
    capture. Per decoder (a live count: each lane's SpecDecoder, the LaneSpecDecoder of all lanes): the sampled step
    unit ("step_s", Sp) and, for a SpecDecoder, the chain unit of start() ("chain_h", Sp). Only when the run-time width
    maps every position to one key class (NC95_DSA_RT_WIDTH=2: buckets() == [smax]); else nothing (first use, LRU).
    Greedy, plain (Decoder / LaneDecoder) and logprobs keys stay first-use.

    Driven through the decoders' own calls (start, sampled step), as a reply does: start (eager), sampled step
    (eager), start (captures chain_h), sampled step (captures step_s). Each capture site runs the unit eagerly before
    capturing (`_exec`), so every key costs one extra eager unit (~25-35 ms) over a capture-only recording; capture
    does not execute the commands and warm_decoder already ran every program, so capture-only would be sound, but it
    needs a branch in decode.SpecDecoder._exec and lanes._Traced._exec for ~0.03 s per key (one or two keys per live
    count in mode 2). At spec_warm_pos (the step's rows end inside the lane); on a shared pool the caller runs it inside
    warm_blocks. The states are reset by the caller. Returns {decoder: {"keys": [...], "s": wall}}.

    An entry (SpecDecoder, "chain") records the chain unit only (N54 S3b packed lanes, N52's key plan: lanes 1..3's
    start(); they never step alone): start (eager), sampled step (eager: no step key captured), start (captures
    chain_h)."""
    from models.demos.blackhole.nc95.tt import residency as RS

    out = {}
    for i, item in enumerate(decoders):
        d, only = item if isinstance(item, tuple) else (item, None)
        name = f"{i}:{type(d).__name__}" + ("" if only is None else f":{only}")
        if only not in (None, "chain") or (only == "chain" and not isinstance(d, SpecDecoder)):
            raise ValueError(f"record_resident: entry {name} ({only!r}: 'chain' takes a SpecDecoder)")
        if not isinstance(d, (SpecDecoder, LaneSpecDecoder)) or not d.dev or not d.use_trace:
            continue
        cls = buckets(d.smax, d.R)
        if len(cls) != 1:
            out[name] = {"keys": [], "skipped": f"{len(cls)} key classes (NC95_DSA_RT_WIDTH=2 records at open)"}
            continue
        t0 = time.time()
        n0 = RS.state(m).stats["captures"]
        p, tok = spec_warm_pos(d, cls[0]), WARM_TOKEN
        if isinstance(d, SpecDecoder):
            drafts = d.start(_g0(m), p)
            _, drafts = d.step(tok, drafts, p, params=DEV_PARAMS)
            drafts = d.start(_g0(m), p)
            if only is None:
                d.step(tok, drafts, p, params=DEV_PARAMS)
        else:
            ps = [p] * d.B
            drafts = [[tok] * d.k for _ in range(d.B)]
            _, drafts = d.step([tok] * d.B, drafts, ps, params=[DEV_PARAMS] * d.B)
            d.step([tok] * d.B, drafts, ps, params=[DEV_PARAMS] * d.B)
        ttnn.synchronize_device(m.mesh)
        for k, v in (("_dev_next", None), ("_dev_kind", "g"), ("_s_ran", False)):  # host step state (not the traces)
            if hasattr(d, k):
                setattr(d, k, v)
        if getattr(d, "sctl", None) is not None:
            d.sctl.invalidate()
        if isinstance(getattr(d, "stats", None), dict) and "steps" in d.stats:
            d.stats = {k: (0 if k == "steps" else []) for k in d.stats}
        out[name] = {"keys": [str(k) for k in d.traces], "captures": RS.state(m).stats["captures"] - n0,
                     "s": round(time.time() - t0, 3)}
    return out


# N38 (12-25): the open allocates ~0.222 GB per card from the free space (program binaries, constants, staging, the
# decode warm; target-configuration probe run 3); the table stays in place only if the largest block keeps the pass
# need above this reserve
KEEP_TABLE_RESERVE_GB = 0.3


def keep_table(m, seg: int, emb, later_gb: float = 0.0) -> dict:
    """N38 (12-25): keep the device embedding table where it is through the open (no release before the warm, no
    place_embedding, no released-budget measure) when trace residency is on (a prefill never evicts it then) and the
    largest free block with the table resident holds the pass need + KEEP_TABLE_RESERVE_GB. Moving it otherwise leaves
    its old spot as a second hole that the warm's allocations partly fill (probe run 3: 1.059 + 0.71 GB, largest
    1.059 with the table resident). later_gb: what will be placed there after the warm (the draft passes' head), so not
    free for a pass. Returns the decision record (open_serving's info["table_kept"])."""
    from models.demos.blackhole.nc95.tt import residency as RS

    rec = {"kept": False, "resident": bool(RS.RESIDENT), "reserve_gb": KEEP_TABLE_RESERVE_GB}
    if emb is None or not emb.resident:
        rec["why"] = "no resident table"
        return rec
    if not RS.RESIDENT:
        rec["why"] = "trace residency off (a prefill may evict the table: keep the merging placement)"
    need_gb = M.prefill_need_mb(min(seg, m.cache_rows())) / 1e3 + later_gb
    largest = R.dram_view(m.mesh)["largest_free_gb"]
    rec.update(largest_before_gb=round(largest, 4), need_gb=round(need_gb, 4))
    if "why" in rec:
        pass
    elif largest < need_gb + KEEP_TABLE_RESERVE_GB:
        rec["why"] = "largest block below need + reserve"
    else:
        rec["kept"], rec["why"] = True, "residency on and room"
    print(f"nc95: embedding table {'kept in place' if rec['kept'] else 'moved'} through the open ({rec['why']}): "
          f"largest {rec['largest_before_gb']} GB, need {rec['need_gb']} + reserve {KEEP_TABLE_RESERVE_GB} GB", flush=True)
    return rec


ROW_BYTES = 11520  # DRAM per cache row per card, every state of a lane (N54, measured; n33 opens: ~11.8 KB)


def draft_text(m, begin: str) -> str:
    """begin + what the draft passes' LM head takes on a card, for messages about memory; "" if m's sizes aren't known"""
    from models.demos.blackhole.nc95.tt import draft_head

    if getattr(m, "d", None) is None:
        return ""
    return f"{begin}{draft_head.bank_bytes(m) * draft_head.BANKS / 1e6:.1f} MB per card"


def table_fits(m, need: int, view: dict) -> None:
    """refuse an open whose embedding table has no free block, with what was asked and what would fit (r3 b2_res,
    12-25: 2 x 131072 with the 192 MB resident trace region left a 737.7 MB block for the 805.3 MB table), instead of
    the allocator's raw out-of-memory error. need: the table's bytes per card; view: R.dram_view. Runs only where the
    table is placed (place_embedding with the table released): an open that keeps it in place (N38 keep_table) never
    asks."""
    nb = max(1, int(view.get("banks") or 1))
    largest = view["largest_free_gb"] * 1e9
    if -(-need // nb) * nb <= largest:
        return
    short = need - largest
    lanes = max(1, int(getattr(m, "lanes", 1) or 1))
    rows = -(-int(short) // (ROW_BYTES * lanes) // 1024) * 1024 + 1024  # per lane, whole 1024s, plus one for slack
    ctx = max(0, int(m.max_ctx) - rows)
    res = os.environ.get("NC95_TRACE_RESIDENT", "0") == "1"
    raise RuntimeError(
        f"nc95: the open does not fit: max_ctx {m.max_ctx} x {lanes} lane(s) with a {R.TRACE_MB} MB trace region per "
        f"card ({'NC95_TRACE_RESIDENT=1' if res else 'NC95_TRACE_MB / default'}) leaves a largest free DRAM block of "
        f"{largest / 1e6:.1f} MB, and the embedding table needs {need / 1e6:.1f} MB ({short / 1e6:.1f} MB short; free "
        f"{view['free_gb'] * 1e3:.1f} MB in all{draft_text(m, '; behind it the LM head of the draft passes takes another ')}). It "
        f"would fit with a context of at most ~{ctx} per lane (each 1024 rows per lane free "
        f"~{ROW_BYTES * 1024 * lanes / 1e6:.1f} MB per card), with the expert cache on (N38: "
        f"fewer resident experts){', or with the trace residency off (64 MB region)' if res else ''}.")


def place_embedding(m, info: dict | None = None):
    """(N32 / N33) allocate the device embedding table as the last large buffer: after the states, decoder / lane
    buffers and every persistent tensor and program of the first prefills (the prefill warm), so an eviction of the
    table (N33: multi-segment prefills) leaves a hole that merges with the top free block. Only the decode warm's
    kernel binaries (KBs) are allocated after it. Records whether a release would merge (largest free block grows by
    the table)."""
    emb = m.emb_dev
    if not emb.resident and hasattr(emb, "V"):  # (a table without its dims, e.g. a test's stand-in: not sized)
        table_fits(m, emb.V * (emb.D // emb.tp) * 2, R.dram_view(m.mesh))
    emb.upload()
    if info is None:
        return
    v0 = R.dram_view(m.mesh)
    emb.release()
    v1 = R.dram_view(m.mesh)
    emb.upload()
    tb = v1["free_gb"] - v0["free_gb"]
    info["emb_table_gb"] = round(tb, 4)
    info["emb_release_largest_gain_gb"] = round(v1["largest_free_gb"] - v0["largest_free_gb"], 4)
    info["emb_merges_top"] = abs((v1["largest_free_gb"] - v0["largest_free_gb"]) - tb) < 1e-3


def prefill_margin(m, seg: int, info: dict, released: dict | None) -> None:
    """(N33) the fixed segment's fit is proven by the open itself (the form-`seg` warm runs the pass's peak with the
    device embedding released; an OOM there fails the open, see warm_prefill); recorded here: the margin of the
    estimated peak (model.prefill_need_mb) under the free DRAM with the table released / resident. Measured at the
    open, before the first served cycle's one-time ~17 MB per card (2x131k qD soak: ~109 small non-tensor blocks per
    bank, most likely program binaries in the top-down region plus small runtime buffers; the layout is static
    after it)."""
    need = M.prefill_need_mb(min(seg, m.cache_rows()))
    dv = R.dram_view(m.mesh)
    rel = released or dv
    info["fit"] = {"seg": seg, "need_mb": round(need, 1),
                   "free_released_mb": round(rel["free_gb"] * 1e3, 1),
                   "largest_released_mb": round(rel["largest_free_gb"] * 1e3, 1),
                   "margin_released_mb": round(rel["free_gb"] * 1e3 - need, 1),
                   "free_resident_mb": round(dv["free_gb"] * 1e3, 1),
                   "largest_resident_mb": round(dv["largest_free_gb"] * 1e3, 1)}
    f = info["fit"]
    print(f"nc95: prefill fit seg {seg}: need ~{f['need_mb']} MB, free with the table released {f['free_released_mb']} MB "
          f"(largest {f['largest_released_mb']}), margin {f['margin_released_mb']} MB; table resident: free "
          f"{f['free_resident_mb']} (largest {f['largest_resident_mb']})", flush=True)


def warm_rollback(m, states) -> int:
    """N35: the prefix cache's overshoot rollback (tt/prefix_cache.DeviceOps.rollback -> tt/decode.commit_gdp, the
    host-row gdp_commit program) once per lane state that holds verify snapshots. The program hash covers the kernels,
    core ranges and argument counts, not a or the buffer addresses (generic_op compute_program_descriptor_hash), so
    one row per lane warms every row. Returns the programs run."""
    from models.demos.blackhole.nc95.tt.decode import COMMIT_FUSED, commit_gdp
    from models.demos.blackhole.nc95.tt.prefix_store import gdp_states

    n = 0
    for st in states:
        sts = gdp_states(m, st)
        if not (COMMIT_FUSED and sts and all(s.get("fused") and "snap" in s for s in sts)):
            continue
        commit_gdp(sts, 0, full=True)
        n += 1
    return n


def open_kv_staging(m, states) -> dict:
    """N48: allocate (once) and warm the prefix cache's row-range staging pair (tt/prefix_store.RowStaging) for the lane
    states' DSA caches; records the DRAM free / largest free block before and after. A no-op record when
    NC95_PREFIX_KV_ROWS=0 or the caches are not packed (no kvp)."""
    from models.demos.blackhole.nc95.tt import prefix_store as PS

    sts = PS.dsa_states(m, states[0])
    if not PS.KV_ROWS or not sts or "kvp" not in sts[0]:
        return {"on": False}
    if getattr(m, "kv_staging", None) is None:
        v0 = R.dram_view(m.mesh)
        m.kv_staging = PS.RowStaging(m.mesh, len(sts), int(tuple(sts[0]["kvp"].shape)[-1]))
        v1 = R.dram_view(m.mesh)
        m.kv_staging.warm()
        rec = {"on": True, "chunk": m.kv_staging.chunk, "states": m.kv_staging.n,
               "mb_per_card": round(m.kv_staging.nbytes_device() / 1e6, 2),
               "free_gb": [round(v0["free_gb"], 4), round(v1["free_gb"], 4)],
               "largest_free_gb": [round(v0["largest_free_gb"], 4), round(v1["largest_free_gb"], 4)]}
        m.kv_staging_info = rec
        print("nc95: prefix KV staging", rec, flush=True)
    return m.kv_staging_info


@contextlib.contextmanager
def warm_blocks(m, states, info: dict | None = None):
    """N54 S2: the open's warm on a shared pool (m.paged_shared_blocks). The warm calls layers and ops at host
    positions deep into the context (warm_prefill's DSA combos and dense continuations, keep_front) without the
    pool's hand-out, and runs every decoder at every key bucket on every lane at once; the pool may hold fewer rows
    than lanes x max_ctx (one lane at full depth fits by construction). So during the warm every lane's table row maps
    the SAME lane_rows of blocks (the pool's first ones: the warm's rows are junk, as any freed block's; programs do
    not depend on the table's contents) and the model's kv_grow / kv_finish / kv_idle / kv_busy are no-ops
    (m._kv_warm). After it, the pool is put back exactly as it was (empty lanes, the initial free order, its
    counters) and the table flushed; info["warm_blocks"] records it. A no-op on flat caches and S1 pools."""
    P = getattr(m, "_pools", None)
    if not getattr(m, "paged_shared_blocks", None) or P is None:
        yield
        return
    import copy

    from models.demos.blackhole.nc95.tt.paged_pool import PoolError

    pool = P.pool
    # a re-open on used states (n23_bench: one open per arm on the same states): open_serving resets every state it
    # is given after the warm, so those lanes' streams end here (kv_finish, rows None: no point, no idle mark). Refused:
    # points or pending copies (history a prefix cache or a later attach may still refer to), lanes of states not
    # being opened, and a used lane while a prefix cache's idle-release hook is attached (m.kv_idle_release: the
    # cache's lane records would still name the lane's rows; forget / reset the lane through the cache first).
    held = sorted(pool.lanes)
    mine = {st["lane"]: st for st in states if isinstance(st, dict) and "lane" in st}
    if pool.points or pool.copies or any(lane not in mine for lane in held):
        raise PoolError(f"nc95 paged: the serving open's warm needs an empty pool (lanes {held}, points "
                        f"{len(pool.points)}, copies {len(pool.copies)}; only the opened states' lanes {sorted(mine)} "
                        "may hold blocks: they are reset)")
    if held and getattr(m, "kv_idle_release", None) is not None:
        raise PoolError(f"nc95 paged: the serving open's warm on used lanes {held} with a prefix cache attached "
                        "(m.kv_idle_release): forget / reset those lanes through the cache before the open")
    for lane in held:
        m.kv_finish(mine[lane])
    if pool.lanes or pool.idle or any(lane in pool.base for lane in held):
        raise PoolError(f"nc95 paged: the warm's release left lanes {sorted(pool.lanes)} idle {sorted(pool.idle)}")
    saved = {k: copy.deepcopy(v) for k, v in vars(pool).items() if not callable(v)}
    width = pool.width_blocks
    if len(pool.free) < width:
        raise PoolError(f"nc95 paged: the pool's {len(pool.free)} blocks cannot cover one lane's {width} "
                        f"({pool.lane_rows} rows)")
    ids = pool.free[:width]
    lanes = sorted({st["lane"] for st in states if isinstance(st, dict) and "lane" in st})
    for lane in lanes:
        pool.lanes[lane] = list(ids)
        pool.base[lane] = 0
        pool.gen[lane] = pool.gen.get(lane, 0) + 1
    pool.free = pool.free[width:]
    pool.dirty = True
    P.sync()
    m._kv_warm = True
    try:
        yield
    finally:
        m._kv_warm = False
        for k, v in saved.items():
            setattr(pool, k, v)
        pool.dirty = True
        P.sync()
        if info is not None:
            info["warm_blocks"] = {"lanes": lanes, "blocks": width, "pool_free": len(pool.free), "released": held}


def warm_swaps(m, states) -> dict:
    """N54 S3b: the lane swap's programs (model.swap_lane_states: one copy program per tensor shape, both ways and one
    way), run once on states 0 and 1 while misses are allowed. Inside warm_blocks (the pool's table rows are not
    touched); the caller resets the states afterwards."""
    if len(states) < 2:
        return {}
    t = time.time()
    n = m.swap_lane_states(states[0], states[1])
    n += m.swap_lane_states(states[0], states[1], one_way=True)
    ttnn.synchronize_device(m.mesh)
    return {"copies": n, "tensors": len(m.lane_tensors(states[0])), "s": round(time.time() - t, 3)}


def open_serving(m, states, decoders=(), seg: int | None = None, sampled: bool = True, forbid: bool = True,
                 rollback: bool = False, record=None, swaps: bool = False) -> dict:
    """Warm every serving program of model `m` for `states` (the sequence states, all allocated) and `decoders`
    (Decoder / SpecDecoder / LaneDecoder / LaneSpecDecoder / LaneDriver), reset the states, then (forbid) make any
    later program-cache miss an error. seg: the prefill pass rows (default m.prefill_seg(): call after every buffer
    is allocated). rollback (N35: a prefix cache will run): also the overshoot rollback's program (warm_rollback).
    record (N52, NC95_TRACE_RESIDENT=1 only): the decoders whose sampled step traces are captured at the open
    (record_resident; default: the spec decoders of `decoders`). swaps (N54 S3b packed lanes): also the lane swap's
    copy programs (warm_swaps).
    Returns the open record (times, program entries, DRAM / L1_SMALL use of the warmed programs)."""
    from models.demos.blackhole.nc95.tt import draft_head
    from models.demos.blackhole.nc95.tt import residency as RS

    t0 = time.time()
    print("nc95: seconds of the load:", ", ".join(f"{k} {s:.1f}" for k, s in getattr(m, "load_parts", {}).items()), flush=True)
    states, decoders = list(states), list(decoders)
    seg = M.check_seg(seg or m.prefill_seg())
    m.serve_seg = seg
    m.release_traces()
    for F in serve_forms(m, seg):  # the per-form row masks and the host-draw buffers: allocated before any capture
        m.row_mask(F, 0)
    if M.JOIN and m.lanes > 1:
        m.join_masks(serve_forms(m, seg), seg)  # SP1: a group's equal forms
    m.samp_host()
    consts = m.make_constants()  # N52: before the warm and the fit check (and while the embedding table is resident)
    for d in decoders:  # the plain decoders' host-draw logits tiles (fixed buffers, not trace outputs)
        for x in ([d.one[0], d.multi] if isinstance(d, LaneDriver) else [d]):
            if hasattr(x, "host_logits_buf") and x.samp is not None:
                x.host_logits_buf()
    emb = getattr(m, "emb_dev", None)  # the 0.8 GB device embedding table (spec decoders): placed after the prefill warm
    drafts = any(isinstance(x, (SpecDecoder, LaneSpecDecoder)) for d in decoders for x in ([d.one[0], d.multi] if isinstance(d, LaneDriver) else [d]))
    draft_mb = draft_head.bank_bytes(m) * draft_head.BANKS / 1e6 if drafts and m.draft_head is None else 0.0  # placed after the warm
    keep = keep_table(m, seg, emb, draft_mb / 1e3)  # N38 (12-25): with residency and room, the table stays where it is
    if emb is not None and not keep["kept"]:
        emb.release()
    elif keep["kept"]:  # the warm's prefills see a resident budget (model._budgets would release the table to measure)
        m._budget_mb = (M.PREFILL_SEG_FRAC * keep["largest_before_gb"] * 1e3,) * 2
    if rollback:  # N48: the prefix cache's row-range staging pair, before the warm (the prefill fit and budgets see it)
        info_kv = open_kv_staging(m, states)
    info = {"seg": seg, "max_ctx": m.max_ctx, "lanes": m.lanes, "before": snap(m.mesh), "constants": consts,
            "table_kept": keep}
    if rollback:
        info["kv_staging"] = info_kv
    with warm_blocks(m, states, info):  # N54 S2: the warm's deep host positions on a shared pool
        try:  # N33: the form-seg warm with the table released is the fit proof of the fixed segment
            warm_prefill(m, states[0], seg, info)
        except RuntimeError as e:
            if "Out of Memory" not in str(e):
                raise
            how = "resident (kept in place)" if keep["kept"] else "released"
            raise RuntimeError(f"nc95: prefill segment {seg} does not fit at max_ctx {m.max_ctx} x {m.lanes} lane(s): the "
                               f"serving warm ran out of DRAM with the embedding table {how} ({snap(m.mesh)}"
                               f"{draft_text(m, '; with drafts, their LM head needs another ') if draft_mb else ''}). "
                               "A smaller segment needs less: NC95_PREFILL_SEG=4096 or auto") from e
        info["after_prefill"] = snap(m.mesh)
        info["dram_after_prefill_warm"] = R.dram_view(m.mesh)
        if emb is not None and not keep["kept"]:
            place_embedding(m, info)
        t1 = time.time()
        flat = []
        for d in decoders:
            if isinstance(d, LaneDriver):
                flat += [d.one[0], d.multi]
            else:
                flat.append(d)
        UNIT_S.clear()
        cp = getattr(m, "cache_path", None)  # N38: the warm-up steps are not traffic (no boundary, no observation)
        with (cp.suspend() if cp is not None else contextlib.nullcontext()):
            info["decode_steps"] = {type(d).__name__: warm_decoder(m, d, sampled) for d in flat}
            info["mask_rows"] = warm_masks(m, flat)
        from models.demos.blackhole.nc95.tt import dsa as _dsa

        info["rt_width"], info["trace_resident"] = _dsa.RT_WIDTH, RS.RESIDENT  # N52: what this open ran with
        info["decode_s"] = round(time.time() - t1, 2)
        info["decode_unit_s"] = {k: dict(v) for k, v in UNIT_S.items()}
        if rollback:
            t2 = time.time()
            info["rollback_warm"] = warm_rollback(m, states)
            info["rollback_warm_s"] = round(time.time() - t2, 3)
        if swaps:
            info["swap_warm"] = warm_swaps(m, states)
        m.release_traces()
        for st in states:
            m.reset_state(st)
        m.masks.clear()
    info["after"] = snap(m.mesh)
    if draft_mb:  # before the budgets are worked out and the steps are recorded. A table that prompts evict gives its room, too
        evicted = 0.0 if emb is None or keep["kept"] else info.get("emb_table_gb", 0.0) * 1e3
        info["draft_head"] = draft_head.place(m, max(0.0, M.prefill_need_mb(min(seg, m.cache_rows())) - evicted))
    b, e = info["before"], info["after"]
    info["programs"] = e["entries"] - b["entries"]
    # (the table was released before "before" and placed after the warm; kept: it was in both)
    tbl = 0.0 if keep["kept"] else info.get("emb_table_gb", 0.0) * 1e9
    info["program_dram_mb"] = round((e["dram_bytes"] - b["dram_bytes"] - tbl) / 1e6, 2)
    info["program_l1_small_kb"] = round((e["l1_small_bytes"] - b["l1_small_bytes"]) / 1e3, 2)
    dv = R.dram_view(m.mesh)
    info["dram_free_gb"], info["dram_largest_free_gb"] = round(dv["free_gb"], 4), round(dv["largest_free_gb"], 4)
    v1 = None
    if emb is not None and keep["kept"]:  # N38: no move, no released view; both budgets are the resident one
        info["emb_moved_end"] = False
        m._budget_mb = (M.PREFILL_SEG_FRAC * dv["largest_free_gb"] * 1e3,) * 2
        info["budget_mb"] = [round(x, 1) for x in m._budget_mb]
    elif emb is not None:  # the decode warm's binaries: still merging?
        emb.release()
        v1 = R.dram_view(m.mesh)
        emb.upload()
        if emb.moved:  # (N33) the decode warm's traces read the old address
            m.release_traces()
        info["emb_moved_end"] = emb.moved
        info["emb_merges_top_end"] = abs((v1["largest_free_gb"] - dv["largest_free_gb"]) - info["emb_table_gb"]) < 1e-3
        # N33: the prefill budgets with the table resident / released (model._prefill_evicts)
        m._budget_mb = (M.PREFILL_SEG_FRAC * dv["largest_free_gb"] * 1e3, M.PREFILL_SEG_FRAC * v1["largest_free_gb"] * 1e3)
        info["budget_mb"] = [round(x, 1) for x in m._budget_mb]
    if RS.RESIDENT:  # N52: record at open (after the table's served address is final, before the fit record)
        t3 = time.time()
        m.serving = info  # residency active: the policy releases inside the decoders' first calls are skipped
        rec_blocks = {}
        try:
            # N52 (12-25, T1): on a shared pool the recording runs as the warm does (warm_blocks: every lane's table row
            # on the same lane_rows of blocks, kv_grow a no-op), not on handed-out blocks (each lane at its deepest
            # class would hold a full lane until the reset: 4 x 262k on a 524k pool ran dry at the third lane). The
            # captured units read the table by address at every dispatch (kv_write, dsa_select, page_rows take
            # paged.Pools.table, rewritten in place by TableMirror), so the traces
            # follow the served table after warm_blocks restores it.
            with warm_blocks(m, states, rec_blocks):
                with (cp.suspend() if cp is not None else contextlib.nullcontext()):  # N38: not traffic either
                    info["record"] = record_resident(m, flat if record is None else record)
                for st in states:
                    m.reset_state(st)
                m.masks.clear()
            if "warm_blocks" in rec_blocks:
                info["record_blocks"] = rec_blocks["warm_blocks"]
        finally:
            m.serving = None
        info["record_s"] = round(time.time() - t3, 2)
        info["record_trace_mb"] = round(RS.region_mb(m.mesh)[0], 2)
    keep["largest_after_gb"] = round(R.dram_view(m.mesh)["largest_free_gb"], 4)
    prefill_margin(m, seg, info, v1)
    if forbid:
        m.mesh.set_program_cache_misses_allowed(False)
    info["forbidden"] = bool(forbid)
    info.update(ring_record(m.mesh))
    info["open_s"] = round(time.time() - t0, 2)
    m.serving = info
    if RS.RESIDENT:  # N52: the table offset (freeable blocks) found now; the first section's entry is the opened layout
        RS.table_offset(m.mesh)
        RS.state(m).ref = RS.snapshot(m.mesh)
        RS.opened(m)
    print("nc95: serving open", {k: v for k, v in info.items() if k not in ("before", "after", "after_prefill")}, flush=True)
    return info


def close_serving(m):
    """allow misses again (tools that run other shapes / allocate other decoders after a served section)"""
    m.mesh.set_program_cache_misses_allowed(True)
    m.serving = None
