# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 check (simulator or card): DSA prefill select path (`DSALayer.prefill_select`: indexer_score_dsa +
topk_large_indices + sparse_sdpa) against the composed masked-dense path (`DSALayer.attend`) and an fp32 CPU reference,
on random caches / queries. Small top-k keeps the simulator affordable (selection is active once rows have more causal
keys than topk).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n7_dsa_prefill_check.py \
        --smax 1024 --topk 256 --cases 512:64 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def cpu_ref(q, qi, wts, K, V, IK, pos, topk, hq, hd):
    """fp32 reference: per row the topk largest fp32 indexer scores among causal keys (all if fewer), softmax
    attention over them. q [T, hq*hd], qi [T, 4*128], wts [T, 4], K/V [S, hd], IK [S, 128]. Returns (out [T, hq*hd],
    selected index sets)."""
    T = q.shape[0]
    out = torch.zeros(T, hq * hd)
    sets = []
    for t in range(T):
        p = pos + t
        isc = (torch.einsum("hd,sd->hs", qi[t].float().view(4, 128), IK[: p + 1].float()).relu() * wts[t].float().view(4, 1)).sum(0)
        sel = torch.topk(isc, min(topk, p + 1)).indices if p + 1 > topk else torch.arange(p + 1)
        sets.append(set(sel.tolist()))
        k, v = K[sel].float(), V[sel].float()
        s = torch.einsum("hd,sd->hs", q[t].float().view(hq, hd), k) * hd**-0.5
        out[t] = (s.softmax(-1) @ v).reshape(-1)
    return out, sets


def host_topk(ttnn, mesh):
    """Simulator stand-in for topk_large_indices (its LLK uses SFPCONFIG instr_mod1=8, which ttsim lacks): torch top-k
    of the bf16 scores per row over the first valid_length columns, descending, -inf -> 0xFFFFFFFF sentinel. Ties are
    broken by torch (the card op's merge order may keep a different subset of tied keys)."""

    def topk(x, k, valid_length=None, **kw):
        s = R.to_host(x, mesh)
        sh = tuple(s.shape)
        s = s.reshape(-1, sh[-1])
        if valid_length is not None:
            s = s[:, :valid_length]
        v, i = torch.topk(s, k, dim=-1, sorted=True)
        i = torch.where(torch.isinf(v) & (v < 0), torch.tensor(-1), i).to(torch.int32)  # -1 = 0xFFFFFFFF
        return R.upload(mesh, i.view(*sh[:-1], k), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    return topk


def cpu_attend_sets(q, K, V, sets, hq, hd):
    """fp32 attention of each row over a given key set (isolates the attention numerics from the selection)."""
    out = torch.zeros(q.shape[0], hq * hd)
    for t, st in enumerate(sets):
        sel = torch.tensor(sorted(st))
        s = torch.einsum("hd,sd->hs", q[t].float().view(hq, hd), K[sel].float()) * hd**-0.5
        out[t] = (s.softmax(-1) @ V[sel].float()).reshape(-1)
    return out


def u32(t):
    """uint32 device tensor -> int64 torch (no float round trip: 0xFFFFFFFF is not an fp32 value)."""
    import ttnn

    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.int64) & 0xFFFFFFFF


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--cases", nargs="+", default=["512:64"], help="pos:T")
    ap.add_argument("--no-composed", action="store_true")
    ap.add_argument("--mode", type=int, default=1, help="NC95_DSA_PREFILL_SELECT form: 1 sparse_sdpa, 3 gather + fp32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.ops import Ops

    base_topk = host_topk(ttnn, mesh) if mesh.nc95_mode == "sim" else ttnn.experimental.topk_large_indices
    recorded = []

    def rec_topk(*args, **kw):  # keep the model's own selections (rows of every call, in order)
        out = base_topk(*args, **kw)
        recorded.append(u32(out))
        return out

    ttnn.experimental.topk_large_indices = rec_topk
    D.PREFILL_SELECT = a.mode
    hd, S = 256, a.smax
    lay = D.DSALayer.__new__(D.DSALayer)
    lay.ops, lay.Hq, lay.hd, lay.ihd, lay.ih, lay.topk = Ops(mesh), a.hq, hd, 128, 4, a.topk
    g = torch.Generator().manual_seed(0)
    K = torch.randn(S, hd, generator=g).bfloat16()
    V = torch.randn(S, hd, generator=g).bfloat16()
    IK = torch.randn(S, 128, generator=g).bfloat16()
    up = lambda x, dt=ttnn.bfloat16: R.upload(mesh, x, dtype=dt)  # noqa: E731
    st = {"k": up(K.view(1, 1, S, hd)), "v": up(V.view(1, 1, S, hd)), "ik": up(IK.view(1, 1, S, 128))}
    masks = D.MaskCache(mesh)
    res = []
    try:
        for case in a.cases:
            pos, T = (int(x) for x in case.split(":"))
            q = (torch.randn(T, a.hq * hd, generator=g)).bfloat16()
            qi = (torch.randn(T, 512, generator=g) * 0.2).bfloat16()
            wts = torch.randn(T, 4, generator=g) * 0.05
            wts_b = wts.bfloat16().float()  # the select path feeds the indexer bf16 weights
            qd, qid, wd = up(q.view(1, 1, T, -1)), up(qi.view(1, 1, T, -1)), up(wts.view(1, 1, T, 4), ttnn.float32)
            t0 = time.time()
            recorded.clear()
            o_sel = R.to_host(lay.prefill_select(qd, qid, wd, st, pos), mesh).view(T, -1)
            model_idx = torch.cat([x.reshape(-1, a.topk) for x in recorded])[:T]
            model_sets = [set(int(i) for i in r.tolist() if 0 <= i < S) for r in model_idx]
            t_sel = time.time() - t0
            ref, sets = cpu_ref(q, qi, wts, K, V, IK, pos, a.topk, a.hq, hd)
            ref_b, sets_b = cpu_ref(q, qi, wts_b, K, V, IK, pos, a.topk, a.hq, hd)
            # device selection sets (same ops as prefill_select)
            Tp = D.ceil32(T)
            W = max(a.topk, D.prefill_keys(pos + Tp, S))
            qip = torch.zeros(Tp, 512, dtype=torch.bfloat16)
            qip[:T] = qi
            wp = torch.zeros(Tp, 4)
            wp[:T] = wts
            qib = up(qip.view(1, Tp, 4, 128).permute(0, 2, 1, 3).contiguous())
            sc = ttnn.experimental.indexer_score_dsa(qib, ttnn.slice(st["ik"], [0, 0, 0, 0], [1, 1, W, 128]),
                                                     up(wp.view(1, 1, Tp, 4)), chunk_start_idx=pos,
                                                     compute_kernel_config=lay._prefill_cks()[0], seq_shard_axes=[0])
            sc_h = R.to_host(sc, mesh).view(Tp, W)[:T]
            idx = u32(ttnn.experimental.topk_large_indices(sc, k=a.topk)).view(Tp, a.topk)[:T]
            dev_sets = [set(int(i) for i in r.tolist() if 0 <= i < S) for r in idx]
            ov = [len(d & s) for d, s in zip(dev_sets, sets)]
            ov_b = [len(d & s) for d, s in zip(dev_sets, sets_b)]
            want = [min(a.topk, pos + t + 1) for t in range(T)]
            ref_d = cpu_attend_sets(q, K, V, model_sets, a.hq, hd)  # the attention numerics alone
            rel_d = ((o_sel - ref_d).norm() / ref_d.norm()).item()
            rows_rel = ((o_sel - ref_d).norm(dim=-1) / ref_d.norm(dim=-1)).tolist()
            head_rel = ((o_sel - ref_d).view(T, a.hq, hd).norm(dim=-1) / ref_d.view(T, a.hq, hd).norm(dim=-1)).mean(0).tolist()
            # indexer score error vs fp32 (finite, causal)
            fin = torch.isfinite(sc_h)
            isc_ref = torch.stack([(torch.einsum("hd,sd->hs", qi[t].float().view(4, 128), IK[:W].float()).relu()
                                    * wts_b[t].view(4, 1)).sum(0) for t in range(T)])
            serr = (sc_h[fin] - isc_ref[fin]).abs().max().item()
            srel = ((sc_h[fin] - isc_ref[fin]).abs() / isc_ref[fin].abs().clamp_min(1e-3)).median().item()
            causal_ok = bool(all(fin[t, : pos + t + 1].all() and not fin[t, pos + t + 1 :].any() for t in range(T)))
            r = {"pos": pos, "T": T, "W": W, "select_s": round(t_sel, 1), "pcc_sel_ref": pcc(o_sel, ref),
                 "pcc_sel_refb": pcc(o_sel, ref_b), "maxabs_sel_refb": (o_sel - ref_b).abs().max().item(),
                 "pcc_sel_refdevsets": pcc(o_sel, ref_d), "rel_sel_refdevsets": rel_d,
                 "maxabs_sel_refdevsets": (o_sel - ref_d).abs().max().item(),
                 "rows_rel": [round(x, 4) for x in rows_rel], "head_rel": [round(x, 4) for x in head_rel], "sizes_ok": all(len(d) == w for d, w in zip(dev_sets, want)),
                 "overlap_mean": sum(ov) / T, "overlap_min": min(ov), "overlap_b_mean": sum(ov_b) / T,
                 "overlap_b_min": min(ov_b), "want_min": min(want), "score_maxabs": serr, "score_med_rel": srel,
                 "score_causal_ok": causal_ok}
            if not a.no_composed:
                t0 = time.time()
                outs = []
                for c0 in range(0, T, 128):
                    c1 = min(T, c0 + 128)
                    s_ = lambda x: x if (c0, c1) == (0, T) else ttnn.slice(x, [0, 0, c0, 0], [1, 1, c1, int(tuple(x.shape)[-1])])  # noqa: E731
                    Sp = D.prefill_keys(pos + c1, S)
                    outs.append(lay.attend(s_(qd), s_(qid), ttnn.multiply(s_(wd), 1.0), st, Sp, masks.causal(pos + c0, c1 - c0, Sp),
                                           pos + c1 > a.topk))
                o_c = R.to_host(outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2), mesh).view(T, -1)
                masks.clear()
                r.update({"composed_s": round(time.time() - t0, 1), "pcc_comp_ref": pcc(o_c, ref),
                          "pcc_sel_comp": pcc(o_sel, o_c), "maxabs_sel_comp": (o_sel - o_c).abs().max().item(),
                          "maxabs_comp_ref": (o_c - ref).abs().max().item()})
            print(json.dumps(r), flush=True)
            res.append(r)
    finally:
        json.dump({"args": vars(a), "results": res}, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
