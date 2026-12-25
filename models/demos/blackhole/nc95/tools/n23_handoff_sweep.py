# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23: first decode row after a prefill vs the prefill of one more token, swept over the prefill length P.

Per P: prefill(src[:P]) then one eager one-row decode step of src[P] at position P (the first decode row: reads the
prefill's KV rows 0..P-1 / GDP state / conv window) -> logits row d; prefill(src[:P+1]) -> its last row p.
Records KL(p || d) on the raw rows, the min_p 0.005 filtered TV, max / rms logit difference, argmax agreement.
With --state: the handoff pieces after prefill(src[:P]) (A) vs prefill(src[:P-1]) + one decode step of src[P-1] (B):
per GDP layer the recurrent state S and the conv window (max abs / rel L2 difference), per DSA layer the K / V / index-key
rows P-8..P-1 (max abs difference per row).

    tools/n23_handoff_sweep.py --src corpus:long --p0 150 --p1 400 --out sweep.json
"""

import argparse
import json
import math
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def law(lg, min_p=0.005):
    l = lg.double()
    l = torch.where(l < l.max() + math.log(min_p), torch.tensor(float("-inf"), dtype=l.dtype), l)
    return torch.softmax(l, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="*", default=["corpus:long", "bench:ctx8k"])
    ap.add_argument("--p0", type=int, default=150)
    ap.add_argument("--p1", type=int, default=400)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--extra", type=int, nargs="*", default=[2100, 2500, 3001, 3555], help="more P (select path > 2048)")
    ap.add_argument("--state", action="store_true")
    ap.add_argument("--ps", type=int, nargs="*", default=None, help="explicit P list (overrides --p0/--p1/--extra)")
    ap.add_argument("--residues", type=int, nargs="*", default=None, help="keep only P with P %% 32 in these")
    ap.add_argument("--save-rows", help="torch file: {(src, P): {'dec', 'pre', 'toks'}} for the CPU comparison")
    ap.add_argument("--leak", type=int, default=0, help="only: prefill(src[:P]) for this many distinct P (L1_SMALL check)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    srcs = {}
    for sname in a.src:
        kind, cid = sname.split(":")
        path = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json" if kind == "bench" else "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
        srcs[sname] = [int(t) for t in {c["id"]: c for c in json.load(open(path))}[cid]["tokens"]]
    Ps = list(range(a.p0, a.p1 + 1, a.step))
    if a.residues is not None:
        Ps = [P for P in Ps if P % 32 in a.residues]
    Ps = (Ps + list(a.extra)) if a.ps is None else list(a.ps)
    out = {"args": vars(a), "load_start": load_avg(), "rows": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, bucket
    from models.demos.blackhole.nc95.tt.model import NC95Device

    t_all = time.time()
    try:
        m = NC95Device(mesh, max_ctx=(max(Ps) + 64 + 1023) // 1024 * 1024, load_mtp=False, load_head=True)
        st = m.new_state(mtp=False)
        od = Decoder(m, st, use_trace=False)

        def host(t):
            return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

        def snap(P):
            g, kv = {}, {}
            for bi, L in m.layers.items():
                ls = st["layers"][bi]
                if L["kind"] == "gdp":
                    g[bi] = (host(ls["S"]), host(ls["win"]) if "win" in ls else torch.cat([host(c) for c in ls["conv"]], -2))
                elif L["kind"] == "dsa":
                    kv[bi] = {k: host(ttnn.slice(ls[k], [0, 0, P - 8, 0], [1, 1, P + 8, int(ls[k].shape[-1])])).reshape(16, -1)
                              for k in ("k", "v", "ik")}
            return g, kv

        def state_cmp(src, P):
            m.reset_state(st)
            m.prefill(src[:P], st, mtp=False)
            A = snap(P)
            m.reset_state(st)
            m.prefill(src[: P - 1], st, mtp=False)
            od.inp.set(m.emb[torch.tensor([src[P - 1]])].float(), P - 1)
            o, _ = od._run(bucket(P, od.smax), "h")
            ttnn.deallocate(o)
            B = snap(P)
            gd = {}
            for bi in A[0]:
                (sa, wa), (sb, wb) = A[0][bi], B[0][bi]
                gd[bi] = {"S_max": float((sa - sb).abs().max()), "S_rel": float((sa - sb).norm() / max(sa.norm(), 1e-30)),
                          "win_max": float((wa - wb).abs().max()), "win_rel": float((wa - wb).norm() / max(wa.norm(), 1e-30))}
            kd, pad, padb = {}, {}, {}
            for bi in A[1]:
                kd[bi] = {k: [round(float(x), 4) for x in (A[1][bi][k][:8] - B[1][bi][k][:8]).abs().max(-1).values] for k in ("k", "v", "ik")}
                pad[bi] = {k: [round(float(x), 4) for x in A[1][bi][k][8:].abs().max(-1).values] for k in ("k", "v", "ik")}
                padb[bi] = {k: [round(float(x), 4) for x in B[1][bi][k][8:].abs().max(-1).values] for k in ("k", "v", "ik")}
            worst = max(gd.values(), key=lambda x: x["S_rel"]) if gd else {}
            return {"gdp_S_rel_max": max(x["S_rel"] for x in gd.values()), "gdp_win_rel_max": max(x["win_rel"] for x in gd.values()),
                    "gdp_S_rel_first": next(iter(gd.values()))["S_rel"], "gdp": gd, "kv_rows_maxdiff": kd,
                    "kv_last_row_max": max(max(v[k][-1] for k in v) for v in kd.values()),
                    "kv_prev_rows_max": max(max(max(v[k][:-1]) for k in v) for v in kd.values()), "worst_gdp": worst,
                    "pad_rows_absmax_after_prefill": pad,  # rows P..P+7 of K / V / index keys after prefill(src[:P])
                    "pad_rows_absmax_after_prefill_m1_decode": padb,  # the same rows after prefill(src[:P-1]) + decode
                    "pad_absmax": max(max(max(v[k]) for k in v) for v in pad.values()),
                    "pad_absmax_m1_decode": max(max(max(v[k]) for k in v) for v in padb.values())}

        if a.leak:
            src = next(iter(srcs.values()))
            for i, P in enumerate(range(a.p0, a.p0 + a.leak)):
                m.reset_state(st)
                m.prefill(src[:P], st, mtp=False)
                print(json.dumps({"leak_prefill": i + 1, "P": P}), flush=True)
            out["leak_ok"] = a.leak
            return

        saved = {}
        for sname, src in srcs.items():
          for P in Ps:
            if P + 1 > len(src):
                continue
            m.reset_state(st)
            m.prefill(src[:P], st, mtp=False)
            od.inp.set(m.emb[torch.tensor([src[P]])].float(), P)
            Sp = bucket(P + 1, od.smax)
            mk = host(od.inp.devpos(od.key_ar, Sp, mask=True).mask).reshape(-1)[:Sp]
            mask_info = {"Sp": Sp, "valid_keys": int((mk == 0).sum()), "last_valid": int((mk == 0).nonzero().max()),
                         "nonfinite_other": int((~torch.isfinite(mk)).sum())}
            o, _ = od._run(Sp, "h")
            d = R.to_host(o, mesh, dim=-1).reshape(-1).double()
            ttnn.deallocate(o)
            m.reset_state(st)
            for c0 in range(0, P + 1, 2048):  # prefill segments (tile-aligned starts), as NC95Device.prefill
                h = m.forward(src[c0 : min(P + 1, c0 + 2048)], st)
                if c0 + 2048 >= P + 1:
                    p = m.logits(ttnn.slice(h, [0, 0, P - c0, 0], [1, 1, P - c0 + 1, m.d.dim])).reshape(-1).double()
                ttnn.deallocate(h)
            lp, ld = p.log_softmax(-1), d.log_softmax(-1)
            r = {"src": sname, "P": P, "P_mod32": P % 32, "mask": mask_info, "kl_pre_dec": float((lp.exp() * (lp - ld)).sum()),
                 "tv_filtered": 0.5 * float((law(p) - law(d)).abs().sum()), "max_abs": float((p - d).abs().max()),
                 "rms": float((p - d).pow(2).mean().sqrt()), "argmax_same": int(p.argmax()) == int(d.argmax())}
            if a.save_rows:
                saved[(sname, P)] = {"dec": d.float(), "pre": p.float(), "toks": src[: P + 1]}
            if a.state:
                r["state"] = state_cmp(src, P)
            out["rows"].append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "state"} |
                             ({"state": {k: v for k, v in r["state"].items() if k in ("gdp_S_rel_max", "gdp_win_rel_max",
                                                                                     "kv_last_row_max", "kv_prev_rows_max",
                                                                                     "pad_absmax", "pad_absmax_m1_decode")}}
                              if a.state else {})), flush=True)
        if a.save_rows:
            torch.save(saved, a.save_rows)
    finally:
        R.close_mesh(mesh)
    out["wall_s"], out["load_end"] = time.time() - t_all, load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
