# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit (XI1 half, 2026-12-25): planted non-finite / huge values in every non-live place an op can see must
leave its live outputs bitwise unchanged. One device; simulator first.

Per case: one clean run, then one run per plant v in {NaN, +inf, 3e38}: the non-live places get v, and the live outputs
must equal the clean run's bit for bit (`planted_ok`). A control run plants v into ONE live input element and must
change the live outputs (`control_detects`): it shows that the comparison can see a leak.
Non-live places, per case:
  xidx    experts_idx (tile form and rows form): lat tile padding rows, ws tile padding (rows >= S, columns 1..31), every
          free L1 byte (CB leftovers: the kernels' unwritten CB rows)
  route   moe_route: logits tile padding rows, free L1
  attend  sparse_attend (the default fused decode attention): q tile padding rows, every kvp row that no live index
          selects (rows past each row's keys, pool row 0 = the null block), free L1; idx rows end in sentinels
  chain   the composed attention (dsa_select.gather_packed in its three modes, or dsa_select.gather on tile caches, + fp32
          scores / softmax / p V; used when the fused form does not apply): as attend. Sentinel rows used to read cache
          row 0 (the null block in the pool): fixed 12-25, the gathers write zero rows
  score   dsa_select.score: qi / wts tile padding rows, index-key cache rows past every row's position, free L1
  argmax  head_argmax: logit tile padding rows, free L1
  mask    logit_mask through grammar.MaskTable (row 1 unmasked): logit tile padding rows, free L1
  pick    the drafter's accepted-row pick (decode.pick_row: sum over rows of g * onehot) at 1-4 lanes x R 1 / 3: per
          lane l, every row of g but lane l's own picked row (other lanes' picked rows included, rejected drafts) and g's
          tile padding rows; lane l's pick is compared. At 1 x 1 only padding exists (`padding_only`). --pick-old: the
          former fp32 product (the SFPU's IEEE 0 * NaN = NaN), which this case must catch at every shape with > 1 row
Isolation cases (`*_iso`): one row group (a lane, or a row) is the victim: its own inputs get the plant, plus every
non-live place no other group reads; the other groups' outputs must stay bitwise clean and the victim's must move (the
control). This closes the union hole: a place live for one reader is never planted in the plain cases, so a leak from
one lane's (or row's) data into another's needs these.
  xidx_iso   experts_idx rows (tile / rows form) at 2 and 4 lanes x 3 rows: the victim lane's lat rows and slot weights
  attend_iso fused sparse_attend at 3 and 6 rows (6 = 2 lanes x 3): the victim row's q row and every kvp row no other row
             selects (its own keys included); chain_iso: the composed gathers at 3 rows, the same planting
  score_iso  dsa_select.score at 3 rows: the victim row's qi / wts rows and every ik row past the other rows' positions
  paged_iso  the paged pool at 4 lanes (steps of 1-4 lanes): the victim lane's prompt and decode inputs (all its rows,
             so its pool rows hold the plant); the other lanes' prefill / decode outputs and top-k ids are compared
  paged   the default DSA paths on the paged pool (N54), through DSALayer: each lane's prompt (fixed row form, pad rows
          masked) written by write_cache and attended by prefill_select (indexer_score_dsa, top-k, sparse_sdpa), then
          decode steps at R 1 / 3 over 1-4 lanes (kv_write, then attend_selected or lanes_attend). Planted: the whole
          pool (kvp and ik: block 0 = the null block, free blocks, each lane's rows past its end) and the lanes' small
          K / V before any write, the pad rows of every k / v / ki / q / qi / wts input. Compared: prefill rows < n,
          every decode output, and the top-k ids of every call (a planted score must not take a place). Lane prompts
          --lens (default 1, 45, 700, 2100: the first token, a length off the tile grid, many sentinels, > 2048 keys).
          On the simulator the top-k is a host torch top-k (ttsim lacks the op's SFPCONFIG mode; a NaN score would be
          chosen first there, so a leak cannot hide). --fused-attn 0 / --prefill-select 3: the composed fallbacks.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DISABLE_SFPLOADMACRO=1 \\
        python models/demos/blackhole/nc95/tools/pad_audit_xi.py --cases xidx route --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R

PLANTS = {"nan": float("nan"), "inf": float("inf"), "big": 3e38}
CASES = ("xidx", "route", "attend", "chain", "score", "argmax", "mask", "pick", "paged", "xidx_iso", "attend_iso",
         "chain_iso", "score_iso", "paged_iso")
TOPK, HD, HQ, SENT = 2048, 256, 8, 0xFFFFFFFF


def bits(t: torch.Tensor) -> torch.Tensor:
    """an exact bit view of a tensor (bf16 / fp32 / ints) for bitwise comparison"""
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.float64:
        return t.view(torch.int64)
    return t


def same(a, b) -> bool:
    return all(torch.equal(bits(x), bits(y)) for x, y in zip(a, b)) and len(a) == len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=CASES)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 12], help="xidx rows")
    ap.add_argument("--plants", nargs="*", default=list(PLANTS), choices=list(PLANTS))
    ap.add_argument("--smax", type=int, default=4096)
    ap.add_argument("--vocab", type=int, default=32768, help="argmax / mask: logit columns")
    ap.add_argument("--seed", type=int, default=25)
    ap.add_argument("--save", help="torch.save the clean runs' live outputs (a bitwise check across builds)")
    ap.add_argument("--out")
    ap.add_argument("--pick-old", action="store_true", help="pick: the former fp32 product")
    ap.add_argument("--lens", type=int, nargs="*", default=[1, 45, 700, 2100], help="paged: lane prompt lengths (1-4)")
    ap.add_argument("--fused-attn", type=int, default=None, help="paged: dsa.FUSED_ATTN (default: as set)")
    ap.add_argument("--prefill-select", type=int, default=None, help="paged: dsa.PREFILL_SELECT (default: as set)")
    ap.add_argument("--banked", action="store_true",
                    help="xidx, xidx_iso: the weights in the served banked layout (the Rust kernels serve only that one)")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    DR = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DR)
    rm = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,  # noqa: E731
                                                     memory_config=DR)
    host = lambda t: ttnn.to_torch(t)  # noqa: E731

    def dirty_l1(v):
        """fill the free L1 with v and free it again: CB space a kernel does not write then holds v (N12)"""
        held, rows_ = [], 2048
        while rows_ >= 32:
            try:
                held.append(ttnn.full([1, 1, rows_, 1024], v, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG))
            except Exception:  # noqa: BLE001 - L1 full at this size: try a smaller one
                rows_ //= 2
        ttnn.synchronize_device(mesh)
        for t in held:
            ttnn.deallocate(t)

    def expert_layout(w1, w2):
        if not a.banked:
            return w1, w2
        from models.demos.blackhole.nc95.tt.fused import experts_idx
        from models.demos.blackhole.nc95.tt.fused import xlayout as XL

        return XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))

    def pad_fill(t, v):
        ttnn.fill_implicit_tile_padding(t, v)

    def check(name, run, n_plant, extra=None):
        """run(plant, control) -> live outputs (list of torch tensors). plant: None or a value."""
        clean = run(None, False)
        saved[json.dumps([name, extra or {}])] = clean
        r = {"case": name, **(extra or {}), "planted_ok": {}, "control_detects": {}}
        for p in a.plants:
            v = PLANTS[p]
            got = run(v, False)
            r["planted_ok"][p] = same(got, clean)
            if not r["planted_ok"][p]:  # which outputs moved (index into the case's output list), and how
                r.setdefault("moved", {})[p] = [
                    {"i": i, "n": int((bits(x) != bits(y)).sum()) if x.shape == y.shape else -1,
                     "nonfinite": int((~torch.isfinite(x)).sum()) if x.is_floating_point() else None}
                    for i, (x, y) in enumerate(zip(got, clean)) if x.shape != y.shape or not torch.equal(bits(x), bits(y))]
            r["control_detects"][p] = not same(run(v, True), clean)
        r["ok"] = all(r["planted_ok"].values()) and all(r["control_detects"].values())
        print(json.dumps(r), flush=True)
        res.append(r)

    def check_iso(name, run, victims, extra=None):
        """run(plant, victim) -> [(group, tensor)]; group None = shared by every group. Each victim's plant must leave
        every other group's (and the shared) outputs bitwise clean, and must move the victim's own (the control)."""
        clean = run(None, None)
        r = {"case": name, **(extra or {}), "victims": list(victims), "planted_ok": {}, "control_detects": {}}
        for p in a.plants:
            v = PLANTS[p]
            ok = mv = True
            for vic in victims:
                got = run(v, vic)
                assert [x for x, _ in got] == [x for x, _ in clean]
                others = [(x, y) for (gx, x), (_, y) in zip(got, clean) if gx != vic]
                mine = [(x, y) for (gx, x), (_, y) in zip(got, clean) if gx == vic]
                o_ok = bool(others) and all(x.shape == y.shape and torch.equal(bits(x), bits(y)) for x, y in others)
                if not o_ok:
                    r.setdefault("moved", {}).setdefault(p, []).append(
                        {"victim": vic, "groups": sorted({str(gx) for (gx, x), (_, y) in zip(got, clean)
                                                          if gx != vic and not torch.equal(bits(x), bits(y))})})
                ok &= o_ok
                mv &= any(not torch.equal(bits(x), bits(y)) for x, y in mine)
            r["planted_ok"][p], r["control_detects"][p] = ok, mv
        r["ok"] = all(r["planted_ok"].values()) and all(r["control_detects"].values())
        print(json.dumps(r), flush=True)
        res.append(r)

    res, saved = [], {}
    try:
        if "xidx" in a.cases:
            from models.demos.blackhole.nc95.tt.fused import experts_idx

            k, H, L, clamp, E = 10, 4096, 768, 16.0, 8
            w1 = ttnn.from_torch(torch.randn(1, E, L, H, generator=g) * 0.05, dtype=ttnn.bfloat4_b, **kw)
            w2 = ttnn.from_torch(torch.randn(1, E, H, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b, **kw)
            w1, w2 = expert_layout(w1, w2)
            for T in a.rows:
                S = k * T
                lat_h = torch.randn(1, 1, T, L, generator=g)
                ids_h = torch.randint(0, E, (S,), generator=g)
                ws_h = torch.rand(S, generator=g) + 0.05
                off = torch.rand(S, generator=g) < 0.5
                off[0] = False  # row 0's first slot is valid (the control plants lat row 0)
                ids_h[off], ws_h[off] = 0, 0
                for rows_out in (False, True):
                    def run(v, control, T=T, rows_out=rows_out, lat_h=lat_h, ids_h=ids_h, ws_h=ws_h, S=S):
                        lh = lat_h.clone()
                        if control:
                            lh[0, 0, 0, 5] = v
                        lat = ttnn.from_torch(lh, dtype=ttnn.bfloat16, **kw)
                        ids = rm(ids_h.view(1, 1, 1, S).to(torch.int32), ttnn.uint16)
                        ws = ttnn.from_torch(ws_h.view(1, 1, S, 1), dtype=ttnn.float32, **kw)
                        if v is not None and not control:
                            pad_fill(lat, v)
                            pad_fill(ws, v)
                        dirty_l1(0.0 if v is None or control else v)
                        out = experts_idx.run(lat, ids, ws, w1, w2, k, clamp, rows_out=rows_out)
                        o = host(out).reshape(T, L).float()
                        return [o]
                    check("xidx", run, 3, {"rows": T, "rows_out": rows_out})

        if "xidx_iso" in a.cases:
            from models.demos.blackhole.nc95.tt.fused import experts_idx

            k, H, L, clamp, E = 10, 4096, 768, 16.0, 8
            w1 = ttnn.from_torch(torch.randn(1, E, L, H, generator=g) * 0.05, dtype=ttnn.bfloat4_b, **kw)
            w2 = ttnn.from_torch(torch.randn(1, E, H, L, generator=g) * 0.02, dtype=ttnn.bfloat4_b, **kw)
            w1, w2 = expert_layout(w1, w2)
            for Bn, Rr in ((2, 3), (4, 3)):
                T, S = Bn * Rr, k * Bn * Rr
                lat_h = torch.randn(1, 1, T, L, generator=g)
                ids_h = torch.randint(0, E, (S,), generator=g)  # lanes share experts (dedup across lanes)
                ws_h = torch.rand(S, generator=g) + 0.05
                off = torch.rand(S, generator=g) < 0.3
                ids_h[off], ws_h[off] = 0, 0
                for rows_out in (False, True):
                    def run(v, vic, T=T, Rr=Rr, Bn=Bn, rows_out=rows_out, lat_h=lat_h, ids_h=ids_h, ws_h=ws_h, S=S):
                        lh, wh = lat_h.clone(), ws_h.clone()
                        if vic is not None:
                            lh[0, 0, vic * Rr:(vic + 1) * Rr] = v
                            wh[vic * Rr * k:(vic + 1) * Rr * k][wh[vic * Rr * k:(vic + 1) * Rr * k] != 0] = v
                        lat = ttnn.from_torch(lh, dtype=ttnn.bfloat16, **kw)
                        ids = rm(ids_h.view(1, 1, 1, S).to(torch.int32), ttnn.uint16)
                        ws = ttnn.from_torch(wh.view(1, 1, S, 1), dtype=ttnn.float32, **kw)
                        o = host(experts_idx.run(lat, ids, ws, w1, w2, k, clamp, rows_out=rows_out)).reshape(T, L).float()
                        return [(l, o[l * Rr:(l + 1) * Rr].contiguous()) for l in range(Bn)]
                    check_iso("xidx_iso", run, list(range(Bn)), {"lanes": Bn, "rows": Rr, "rows_out": rows_out})

        if "route" in a.cases:
            from models.demos.blackhole.nc95.tt.fused import moe_route as MR

            EA, k, e_local = 512, 10, 256
            bias = MR.replicate_rows(torch.randn(EA, generator=g) * 0.1, mesh)
            off = MR.card_offsets(mesh, 1, e_local)
            for T in (1, 3, 12):
                lg_h = torch.randn(1, 1, T, EA, generator=g) * 2

                def run(v, control, T=T, lg_h=lg_h):
                    lh = lg_h.clone()
                    if control:  # all of row 0's logits (one planted logit need not be picked: group-limited routing,
                        lh[0, 0, 0, :] = v  # and this card's ids / ws hold its own experts only)
                    lg = ttnn.from_torch(lh, dtype=ttnn.float32, **kw)
                    if v is not None and not control:
                        pad_fill(lg, v)
                    dirty_l1(0.0 if v is None or control else v)
                    w, ids, ws = MR.run(lg, bias, off, k=k, e_local=e_local, scale=2.5)
                    return [host(w).reshape(T, EA).float(), host(ids).reshape(-1).to(torch.int32),
                            host(ws).reshape(-1).float()]
                check("route", run, 3, {"rows": T})

        if any(c in a.cases for c in ("attend", "chain", "attend_iso", "chain_iso")):
            from models.demos.blackhole.nc95.tt.fused import dsa_select as DS
            from models.demos.blackhole.nc95.tt.fused import sparse_attend as SA

            ck = R.compute_configs(mesh)["hifi4"]
            kv_h = torch.randn(a.smax, 2 * HD, generator=g).bfloat16()
            for Rr in (1, 3, 6):
                q_h = (torch.randn(Rr, HQ * HD, generator=g) * 2).bfloat16()
                # row r: positions 1..p_r, live keys 1..p_r (row 0 = the null block in the pool: never selected here),
                # fewer than TOPK for every row but the last, so sentinel tails occur
                idx = torch.full((Rr, TOPK), SENT, dtype=torch.int64)
                live = set()
                for r in range(Rr):
                    p = [700, 1500, 2600, 300, 2100, 1100][r]
                    sel = torch.randperm(p, generator=g)[: min(p, TOPK)] + 1
                    idx[r, : len(sel)] = sel
                    live |= set(sel.tolist())
                dead = torch.tensor(sorted(set(range(a.smax)) - live))
                ctl_row = int(idx[0, 0])

                def run(v, control, chain=None, Rr=Rr, q_h=q_h, idx=idx, dead=dead, ctl_row=ctl_row):
                    kv = kv_h.clone()
                    if v is not None and not control:
                        kv[dead] = v
                    if control:
                        kv[ctl_row, HD + 3] = v  # a K value of a selected key
                    kvp = rm(kv.view(1, 1, a.smax, 2 * HD))
                    it = rm((idx & 0xFFFFFFFF).view(1, 1, Rr, TOPK), ttnn.uint32)
                    qt = ttnn.from_torch(q_h.view(1, 1, Rr, HQ * HD), dtype=ttnn.bfloat16, **kw)
                    if v is not None and not control:
                        pad_fill(qt, v)
                    dirty_l1(0.0 if v is None or control else v)
                    if not chain:
                        return [host(SA.attend(qt, it, kvp, HQ)).reshape(Rr, HQ * HD)]
                    if chain == "tiles":  # the tile-layout K / V caches (dsa_select.gather)
                        kt = ttnn.from_torch(kv[:, HD:].reshape(1, 1, a.smax, HD), dtype=ttnn.bfloat16, **kw)
                        vt = ttnn.from_torch(kv[:, :HD].reshape(1, 1, a.smax, HD), dtype=ttnn.bfloat16, **kw)
                        kg, vg, km = DS.gather(it, kt, vt)
                    else:
                        kg, vg, km = DS.gather_packed(it, kvp, mode=chain)
                    sc = ttnn.matmul(ttnn.reshape(qt, (1, Rr, HQ, HD)), kg, transpose_b=True, dtype=ttnn.float32,
                                     memory_config=DR, compute_kernel_config=ck)
                    p = ttnn.softmax(ttnn.add(ttnn.multiply(sc, HD**-0.5), km), dim=-1, numeric_stable=True,
                                     compute_kernel_config=ck)
                    o = ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DR, compute_kernel_config=ck)
                    return [host(o).reshape(Rr, HQ * HD).float()]
                def run_iso(v, vic, chain=None, Rr=Rr, q_h=q_h, idx=idx):
                    kv, qh = kv_h.clone(), q_h.clone()
                    if vic is not None:  # every kvp row no other row selects (the victim's own keys included)
                        others = set()
                        for r in range(Rr):
                            if r != vic:
                                others |= set(int(i) for i in idx[r] if i != SENT)
                        kv[torch.tensor(sorted(set(range(a.smax)) - others))] = v
                        qh[vic] = v
                    kvp = rm(kv.view(1, 1, a.smax, 2 * HD))
                    it = rm((idx & 0xFFFFFFFF).view(1, 1, Rr, TOPK), ttnn.uint32)
                    qt = ttnn.from_torch(qh.view(1, 1, Rr, HQ * HD), dtype=ttnn.bfloat16, **kw)
                    if not chain:
                        o = host(SA.attend(qt, it, kvp, HQ)).reshape(Rr, HQ * HD).float()
                    else:
                        if chain == "tiles":
                            kt = ttnn.from_torch(kv[:, HD:].reshape(1, 1, a.smax, HD), dtype=ttnn.bfloat16, **kw)
                            vt = ttnn.from_torch(kv[:, :HD].reshape(1, 1, a.smax, HD), dtype=ttnn.bfloat16, **kw)
                            kg, vg, km = DS.gather(it, kt, vt)
                        else:
                            kg, vg, km = DS.gather_packed(it, kvp, mode=chain)
                        sc = ttnn.matmul(ttnn.reshape(qt, (1, Rr, HQ, HD)), kg, transpose_b=True, dtype=ttnn.float32,
                                         memory_config=DR, compute_kernel_config=ck)
                        p = ttnn.softmax(ttnn.add(ttnn.multiply(sc, HD**-0.5), km), dim=-1, numeric_stable=True,
                                         compute_kernel_config=ck)
                        o = host(ttnn.matmul(p, vg, dtype=ttnn.float32, memory_config=DR,
                                             compute_kernel_config=ck)).reshape(Rr, HQ * HD).float()
                    return [(r, o[r].contiguous()) for r in range(Rr)]
                if "attend_iso" in a.cases and Rr >= 3:
                    check_iso("attend_iso", run_iso, list(range(Rr)), {"rows": Rr})
                if "chain_iso" in a.cases and Rr == 3:
                    for mode in ("split", "copy", "tilize", "tiles"):
                        check_iso("chain_iso", lambda v, c, run_iso=run_iso, mode=mode: run_iso(v, c, chain=mode),
                                  list(range(Rr)), {"rows": Rr, "gather": mode})
                if "attend" in a.cases:
                    check("attend", run, 3, {"rows": Rr})
                if "chain" in a.cases and Rr <= 3:
                    for mode in ("split", "copy", "tilize", "tiles"):
                        check("chain", lambda v, c, run=run, mode=mode: run(v, c, chain=mode), 3, {"rows": Rr, "gather": mode})

        if "score" in a.cases or "score_iso" in a.cases:
            from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

            ik_h = torch.randn(a.smax, 128, generator=g).bfloat16()
            for Rr in (1, 3):
                pos = [900, 2400, 1700][:Rr]
                qi_h = torch.randn(1, 1, Rr, 512, generator=g).bfloat16()
                wt_h = torch.rand(1, 1, Rr, 4, generator=g) + 0.1
                Sp = 4096 if max(pos) >= 2048 else 2048

                def run(v, control, Rr=Rr, pos=pos, qi_h=qi_h, wt_h=wt_h, Sp=Sp):
                    ik = ik_h.clone()
                    if v is not None and not control:
                        ik[max(pos) + 1:] = v  # past every row's position (keys between two rows' positions are live)
                    if control:
                        ik[3, 9] = v
                    ikt = ttnn.from_torch(ik.view(1, 1, a.smax, 128), dtype=ttnn.bfloat16, **kw)
                    qi = ttnn.from_torch(qi_h, dtype=ttnn.bfloat16, **kw)
                    wt = ttnn.from_torch(wt_h, dtype=ttnn.float32, **kw)
                    pf = ttnn.from_torch(torch.tensor(pos, dtype=torch.float32).view(1, 1, Rr, 1), dtype=ttnn.float32, **kw)
                    if v is not None and not control:
                        for t in (qi, wt, pf):
                            pad_fill(t, v)
                    dirty_l1(0.0 if v is None or control else v)
                    sc, bound = DS.score(qi, wt, ikt, pf, Sp)
                    s = host(sc).reshape(Rr, -1)
                    # live = each row's keys <= its position; the rest is -inf by the position compare
                    out = [s[r, : pos[r] + 1].contiguous() for r in range(Rr)]
                    out.append(torch.tensor([bool((s[r, pos[r] + 1:] == float("-inf")).all()) for r in range(Rr)]))
                    return out + [host(bound).reshape(-1).to(torch.int64)]
                if "score" in a.cases:
                    check("score", run, 3, {"rows": Rr})

                def run_iso(v, vic, Rr=Rr, pos=pos, qi_h=qi_h, wt_h=wt_h, Sp=Sp):
                    ik, qh, wh = ik_h.clone(), qi_h.clone(), wt_h.clone()
                    if vic is not None:
                        ik[max(pp for r, pp in enumerate(pos) if r != vic) + 1:] = v  # dead for every other row
                        qh[0, 0, vic], wh[0, 0, vic] = v, v
                    ikt = ttnn.from_torch(ik.view(1, 1, a.smax, 128), dtype=ttnn.bfloat16, **kw)
                    qi = ttnn.from_torch(qh, dtype=ttnn.bfloat16, **kw)
                    wt = ttnn.from_torch(wh, dtype=ttnn.float32, **kw)
                    pf = ttnn.from_torch(torch.tensor(pos, dtype=torch.float32).view(1, 1, Rr, 1), dtype=ttnn.float32, **kw)
                    sc, bound = DS.score(qi, wt, ikt, pf, Sp)
                    s_ = host(sc).reshape(Rr, -1)
                    out = [(r, s_[r, : pos[r] + 1].contiguous()) for r in range(Rr)]
                    out += [(r, torch.tensor([bool((s_[r, pos[r] + 1:] == float("-inf")).all())])) for r in range(Rr)]
                    return out + [(None, host(bound).reshape(-1).to(torch.int64))]
                if "score_iso" in a.cases and Rr >= 3:
                    check_iso("score_iso", run_iso, list(range(Rr)), {"rows": Rr})

        if "argmax" in a.cases or "mask" in a.cases:
            V = a.vocab
            vocab_ar = ttnn.from_torch(torch.arange(V, dtype=torch.float32).view(1, 1, 1, V), dtype=ttnn.float32, **kw)
            for T in (1, 3, 12):
                lg_h = torch.randn(1, 1, T, V, generator=g)
                lg_h[0, 0, :, 11] = 9.0  # a clear maximum per row, so the control (plant NaN / inf there) is visible

                def mk(v, control, T=T, lg_h=lg_h):
                    lh = lg_h.clone()
                    if control:
                        lh[0, 0, 0, 11] = -v if v == v else v  # NaN stays NaN; inf / big become the row minimum
                    lg = ttnn.from_torch(lh, dtype=ttnn.float32, **kw)
                    if v is not None and not control:
                        pad_fill(lg, v)
                    dirty_l1(0.0 if v is None or control else v)
                    return lg

                if "argmax" in a.cases:
                    from models.demos.blackhole.nc95.tt.fused import head_argmax as HA

                    def run(v, control, T=T, mk=mk):
                        return [host(HA.run(mk(v, control), vocab_ar)).reshape(T, -1).float()]
                    check("argmax", run, 3, {"rows": T})
                if "mask" in a.cases:
                    import numpy as np

                    from models.demos.blackhole.nc95.tt import grammar as GR

                    if "tab" not in locals():
                        tab = GR.MaskTable(mesh, V, 1, slots=max(12, T))
                    tab.warm(T)
                    rng = np.random.default_rng(a.seed)
                    allow = []
                    for r in range(T):
                        b = rng.random(V) < 0.5
                        b[11] = True  # the planted maximum stays allowed
                        allow.append(None if r == 1 else np.packbits(b, bitorder="little").view(np.int32).copy())

                    def run(v, control, T=T, mk=mk, allow=allow):
                        lg = mk(v, control)
                        tab.set_rows(allow)
                        tab.apply(lg)
                        return [host(lg).reshape(T, V).float()]
                    check("mask", run, 3, {"rows": T})

        if "pick" in a.cases:
            from models.demos.blackhole.nc95.tt.decode import pick_row

            def old_pick(g, oh):
                s_ = ttnn.sum(ttnn.multiply(ttnn.typecast(g, ttnn.float32), oh), dim=2, keepdim=True)
                return ttnn.typecast(s_, ttnn.bfloat16)

            pick = old_pick if a.pick_old else pick_row
            Dm = 3072
            for Bn, Rr in ((1, 1), (1, 3), (2, 3), (4, 3), (4, 1)):
                n = Bn * Rr
                g_h = torch.randn(1, 1, n, Dm, generator=g).bfloat16()
                acc = [int(torch.randint(0, Rr, (1,), generator=g)) for _ in range(Bn)]

                def pick_l(gh, l, padv=None, n=n, Rr=Rr, acc=acc):
                    gt = ttnn.from_torch(gh, dtype=ttnn.bfloat16, **kw)
                    if padv is not None:
                        pad_fill(gt, padv)
                    oh = torch.zeros(1, 1, n, 1)
                    oh[0, 0, l * Rr + acc[l], 0] = 1.0
                    return host(pick(gt, ttnn.from_torch(oh, dtype=ttnn.float32, **kw))).reshape(-1)

                # per lane l: every row but lane l's own picked row is planted (other lanes' picked rows included),
                # plus the tile padding; lane l's pick must stay clean. Control: lane l's own row planted.
                clean = [pick_l(g_h, l) for l in range(Bn)]
                saved[json.dumps(["pick", {"lanes": Bn, "rows": Rr, "old": a.pick_old}])] = clean
                r_ = {"case": "pick", "lanes": Bn, "rows": Rr, "old": a.pick_old, "padding_only": n == 1,
                      "planted_ok": {}, "control_detects": {}}
                for pn in a.plants:
                    v = PLANTS[pn]
                    okp, det = True, True
                    for l in range(Bn):
                        own = l * Rr + acc[l]
                        gh = g_h.clone()
                        for r in range(n):
                            if r != own:
                                gh[0, 0, r] = v
                        okp &= torch.equal(bits(pick_l(gh, l, v)), bits(clean[l]))
                        gc = g_h.clone()
                        gc[0, 0, own, 5] = v
                        det &= not torch.equal(bits(pick_l(gc, l)), bits(clean[l]))
                    r_["planted_ok"][pn], r_["control_detects"][pn] = okp, det
                r_["ok"] = all(r_["planted_ok"].values()) and all(r_["control_detects"].values())
                print(json.dumps(r_), flush=True)
                res.append(r_)

        if "paged" in a.cases or "paged_iso" in a.cases:
            import os

            from models.demos.blackhole.nc95.tt import dsa as D
            from models.demos.blackhole.nc95.tt import paged as P
            from models.demos.blackhole.nc95.tt.ops import Ops

            if a.fused_attn is not None:
                D.FUSED_ATTN = bool(a.fused_attn)
            if a.prefill_select is not None:
                D.PREFILL_SELECT = a.prefill_select
            real_tk = ttnn.experimental.topk_large_indices
            ids_log = []

            def first(t):
                return ttnn.to_torch(ttnn.get_device_tensors(t)[0])

            def host_tk(x, k, valid_length=None, valid_length_tensor=None, **kw):
                s = first(x).float()
                sh = tuple(s.shape)
                s = s.reshape(-1, sh[-1])
                n = valid_length or (int(first(valid_length_tensor).reshape(-1)[0]) if valid_length_tensor is not None
                                     else sh[-1])
                vals, i = torch.topk(s[:, :n], k, dim=-1, sorted=True)  # NaN counts as the largest: a leak shows
                i = torch.where(torch.isneginf(vals), torch.tensor(-1), i).to(torch.int32)
                return ttnn.from_torch(i.view(*sh[:-1], k), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                       memory_config=DR)

            def logged_tk(*args, **kw):
                ids = (host_tk if os.environ.get("TT_METAL_SIMULATOR") else real_tk)(*args, **kw)
                ids_log.append(first(ids).to(torch.int64))
                return ids

            ttnn.experimental.topk_large_indices = logged_tk
            lay = D.DSALayer.__new__(D.DSALayer)
            S, bs, IH = a.smax, 64, 128
            lay.ops, lay.Hq, lay.hd, lay.ihd, lay.ih, lay.topk, lay.max_ctx = Ops(mesh), HQ, HD, IH, 4, TOPK, S
            lens = a.lens
            B = len(lens)
            assert 1 <= B <= 4 and max(lens) + 16 <= S
            gin = torch.Generator().manual_seed(a.seed + 1)
            # each lane's prompt as fixed-form passes (pad rows past the real ones): rows [0, 2048) written only (a
            # chunked prompt's earlier pass, cheap on the simulator), the last pass written and attended
            passes = [[(0, min(n, 2048), n <= 2048)] + ([(2048, n - 2048, True)] if n > 2048 else []) for n in lens]

            def inputs(F):
                return {nm: torch.randn(1, 1, F, w, generator=gin) * sc for nm, w, sc in
                        (("k", HD, 1.0), ("v", HD, 1.0), ("ki", IH, 1.0), ("q", HQ * HD, 1.0), ("qi", 512, 1.0),
                         ("wts", 4, 0.05))}
            pre = [[inputs((nc // 32 + 1) * 32) for _, nc, _ in ps] for ps in passes]
            steps = [(Bn, Rr) for Bn in range(1, B + 1) for Rr in (1, 3)]
            dec = {st_: {nm: torch.randn(1, 1, st_[0] * st_[1], w, generator=gin) * sc for nm, w, sc in
                         (("k", HD, 1.0), ("v", HD, 1.0), ("ki", IH, 1.0), ("q", HQ * HD, 1.0), ("qi", 512, 1.0),
                          ("wts", 4, 0.05))} for st_ in steps}

            def put(x, v, n=None, dt=ttnn.bfloat16):
                x = x.clone()
                if v is not None and n is not None:
                    x[0, 0, n:] = v  # the pad rows
                t = ttnn.from_torch(x, dtype=dt, **kw)
                if v is not None:
                    pad_fill(t, v)
                return t

            def run_t(v, control, vic=None):
                """tagged outputs [(lane, tensor)]: prefill rows, decode rows per lane, then every top-k call's ids.
                vic: an isolation run (only lane vic's inputs, all their rows, get v; the pool is not planted)."""
                ids_log.clear()
                ids_tag = []
                pool = P.BlockPool(B * (S // bs) + 9, bs, order=a.seed)  # 8 free blocks besides the lanes' and block 0
                for l in range(B):
                    pool.assign(l, S)
                pools = P.Pools(mesh, 1, 2 * HD, IH, pool, S)
                pools.sync()
                pv_ = None if control or vic is not None else v

                def lane_in(x, l, rows=None):  # isolation: every row of lane l's input (rows: its rows of a step)
                    if vic is None or l != vic and rows is None:
                        return x
                    x = x.clone()
                    if rows is None:
                        x[:] = v
                    elif rows[0] < x.shape[2]:
                        x[0, 0, rows[0]:rows[1]] = v
                    return x
                if pv_ is not None:  # the whole pool before any write: null block, free blocks, rows past every end
                    NR = pool.nblocks * bs
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1, NR, 2 * HD), pv_), dtype=ttnn.bfloat16,
                                                                    layout=ttnn.ROW_MAJOR_LAYOUT), pools.kvp[0])
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.full((1, 1, NR, IH), pv_), dtype=ttnn.bfloat16,
                                                                    layout=ttnn.TILE_LAYOUT), pools.ik[0])
                sts = []
                for l in range(B):
                    st = lay.new_state(paged=(pools, 0, pools.view(l)))
                    if pv_ is not None:
                        for nm in ("k", "v"):
                            sh = tuple(st[nm].shape)
                            st[nm] = ttnn.from_torch(torch.full(sh, pv_), dtype=ttnn.bfloat16, **kw)
                    sts.append(st)
                out = []
                for l, ps in enumerate(passes):
                    for (p0, nc, att), x in zip(ps, pre[l]):
                        F = (nc // 32 + 1) * 32
                        x = {nm: lane_in(t, l) for nm, t in x.items()}
                        kk = x["k"].clone()
                        if control and l == B - 1 and att:
                            kk[0, 0, nc // 2, 3] = v  # one live key value of the last lane's attended pass
                        m = ttnn.from_torch((torch.arange(F) < nc).float().view(1, 1, F, 1), dtype=ttnn.bfloat16, **kw)
                        pos = D.PrefillPos(p0, nc, 8192, m)
                        lay.write_cache(sts[l], pos, put(kk, pv_, nc), put(x["v"], pv_, nc), put(x["ki"], pv_, nc))
                        if att:
                            k0 = len(ids_log)
                            o = lay.prefill_select(put(x["q"], pv_, nc), put(x["qi"], pv_, nc),
                                                   put(x["wts"], pv_, nc, ttnn.float32), sts[l], pos)
                            out.append((l, first(o)[0, 0, :nc].float()))
                            # the pass's top-k ids: live rows only (a pad row's selection is its own business)
                            got = torch.cat([t.reshape(-1, TOPK) for t in ids_log[k0:]], 0)[:nc]
                            ids_log[k0:] = [got]
                            ids_tag.append(l)
                p = list(lens)
                for Bn, Rr in steps:
                    x = dec[(Bn, Rr)]
                    dps = []
                    for l in range(Bn):
                        i32 = [ttnn.from_torch(torch.tensor([p[l] + r], dtype=torch.int32), dtype=ttnn.int32, device=mesh)
                               for r in range(Rr)]
                        pf = ttnn.from_torch(torch.arange(p[l], p[l] + Rr, dtype=torch.float32).view(1, 1, Rr, 1),
                                             dtype=ttnn.float32, **kw)
                        dps.append(D.DevPos(i32, None, S, pos_f=pf, rt=(pf, Rr, S)))
                    if vic is not None and vic < Bn:
                        x = {nm: lane_in(t, vic, (vic * Rr, (vic + 1) * Rr)) for nm, t in x.items()}
                    k0 = len(ids_log)
                    args = [put(x[nm], pv_, Bn * Rr, ttnn.float32 if nm == "wts" else ttnn.bfloat16)
                            for nm in ("q", "k", "v", "qi", "ki", "wts")]
                    q, k, vv, qi, ki, wts = args
                    if Bn == 1:
                        lay.write_cache(sts[0], dps[0], k, vv, ki)
                        o = lay.attend_selected(q, qi, wts, sts[0], dps[0])
                    else:
                        o = lay.lanes_attend(q, k, vv, qi, ki, wts, sts[:Bn], D.LanePos(dps, Rr))
                    od = first(o)[0, 0, : Bn * Rr].float()
                    out += [(l, od[l * Rr:(l + 1) * Rr].contiguous()) for l in range(Bn)]
                    assert len(ids_log) - k0 == Bn, (len(ids_log) - k0, Bn)  # one top-k call per lane, lane order
                    ids_tag.extend(range(Bn))
                    p = [pp + Rr if l < Bn else pp for l, pp in enumerate(p)]
                assert len(ids_tag) == len(ids_log)
                return out + [(l, i.reshape(-1)) for l, i in zip(ids_tag, ids_log)]

            try:
                cfg = {"lens": lens, "fused_attn": D.FUSED_ATTN, "prefill_select": D.PREFILL_SELECT}
                if "paged" in a.cases:
                    check("paged", lambda v, c: [t for _, t in run_t(v, c)], 3, cfg)
                if "paged_iso" in a.cases:
                    check_iso("paged_iso", lambda v, vic: run_t(v, False, vic), [l for l in (0, 1, 3) if l < B], cfg)
            finally:
                ttnn.experimental.topk_large_indices = real_tk
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(saved, a.save)
    bad = [r for r in res if not r.get("ok", True)]
    print("cases", len(res), "not ok", len(bad))


if __name__ == "__main__":
    main()
